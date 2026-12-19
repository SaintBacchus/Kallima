use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::ops::Bound;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use tantivy::collector::{DocSetCollector, TopDocs};
use tantivy::directory::error::{DeleteError, OpenReadError, OpenWriteError};
use tantivy::directory::{AntiCallToken, Directory, FileHandle, TerminatingWrite, WatchCallback, WatchHandle, WritePtr};
use tantivy::query::{AllQuery, BooleanQuery, Occur, Query, RangeQuery, TermQuery};
use tantivy::schema::{
    Field, IndexRecordOption, JsonObjectOptions, Schema, TextFieldIndexing, TextOptions, Value,
    FAST, INDEXED, STORED, STRING,
};
use tantivy::tokenizer::WhitespaceTokenizer;
use tantivy::{Index, IndexReader, IndexWriter, ReloadPolicy, TantivyDocument, Term};

use crate::error::{KallimaError, Result};
use crate::index::spi::{
    BuildBudget, DocFilterSet, FullTextBackend, FullTextReader, IndexArtifact,
};
use crate::types::{tokenize_bilingual, AttrValue, Document, Filter, TextHit};

const TOKENIZER_NAME: &str = "kallima_ws";
const SPLIT_MAGIC: &[u8; 4] = b"KSPL";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TantivyPackaging {
    /// Standard Tantivy directory archived into a zstd-compressed tar file.
    /// Cold open decompresses/unpacks to a local cache directory before mmap.
    TarZst,
    /// Quickwit-style single immutable Split file with a footer offset table.
    /// Cold open maps the single file directly via a custom `Directory` (zero untar!).
    SingleFileSplit,
}

impl TantivyPackaging {
    pub fn engine_id(self) -> &'static str {
        match self {
            TantivyPackaging::TarZst => "tantivy-tar-zst-v1",
            TantivyPackaging::SingleFileSplit => "tantivy-split-v1",
        }
    }
}

pub struct TantivyBackend {
    packaging: TantivyPackaging,
}

impl TantivyBackend {
    pub fn new(packaging: TantivyPackaging) -> Self {
        Self { packaging }
    }
}

struct Fields {
    doc_id: Field,
    body: Field,
    expires_at_ms: Field,
    attrs: Field,
}

fn build_schema() -> (Schema, Fields) {
    let mut sb = Schema::builder();
    let doc_id = sb.add_text_field("doc_id", STRING | STORED | FAST);
    let body_indexing = TextFieldIndexing::default()
        .set_tokenizer(TOKENIZER_NAME)
        .set_index_option(IndexRecordOption::WithFreqsAndPositions);
    let body = sb.add_text_field(
        "body",
        TextOptions::default().set_indexing_options(body_indexing),
    );
    let expires_at_ms = sb.add_i64_field("expires_at_ms", INDEXED | FAST);
    let json_opts = JsonObjectOptions::default()
        .set_indexing_options(
            TextFieldIndexing::default()
                .set_tokenizer("raw")
                .set_index_option(IndexRecordOption::Basic),
        )
        .set_fast(None);
    let attrs = sb.add_json_field("attrs", json_opts);
    let schema = sb.build();
    (
        schema,
        Fields {
            doc_id,
            body,
            expires_at_ms,
            attrs,
        },
    )
}

fn resolve_fields(schema: &Schema) -> Result<Fields> {
    let get = |name: &str| {
        schema.get_field(name).map_err(|e| {
            KallimaError::CorruptArtifact(format!("missing tantivy field {name}: {e}"))
        })
    };
    Ok(Fields {
        doc_id: get("doc_id")?,
        body: get("body")?,
        expires_at_ms: get("expires_at_ms")?,
        attrs: get("attrs")?,
    })
}

fn build_tantivy_dir(
    engine_id: &'static str,
    docs: &[Document],
    work_dir: &Path,
    budget: &BuildBudget,
) -> Result<()> {
    fs::create_dir_all(work_dir)?;
    let (schema, fields) = build_schema();
    let index = Index::create_in_dir(work_dir, schema).map_err(|e| KallimaError::Backend {
        engine: engine_id,
        message: e.to_string(),
    })?;
    index
        .tokenizers()
        .register(TOKENIZER_NAME, WhitespaceTokenizer::default());

    // Strictly cap writer memory & thread count for 2C2G safety.
    let writer_budget = budget.writer_memory_bytes.max(15 * 1024 * 1024);
    let mut writer: IndexWriter = index
        .writer_with_num_threads(budget.num_threads.max(1), writer_budget)
        .map_err(|e| KallimaError::Backend {
            engine: engine_id,
            message: e.to_string(),
        })?;

    for doc in docs {
        let mut tdoc = TantivyDocument::new();
        tdoc.add_text(fields.doc_id, &doc.id);
        if let Some(ref text) = doc.text {
            let tokenized = tokenize_bilingual(text).join(" ");
            tdoc.add_text(fields.body, &tokenized);
        }
        let exp = doc.expires_at_ms.unwrap_or(i64::MAX);
        tdoc.add_i64(fields.expires_at_ms, exp);

        if !doc.attributes.is_empty() {
            let mut obj = BTreeMap::new();
            for (k, v) in &doc.attributes {
                obj.insert(present_key(k), tantivy::schema::OwnedValue::Bool(true));
                match v {
                    AttrValue::StringList(items) => {
                        let arr = items
                            .iter()
                            .map(|s| tantivy::schema::OwnedValue::Str(s.clone()))
                            .collect();
                        obj.insert(
                            list_elem_key(k),
                            tantivy::schema::OwnedValue::Array(arr),
                        );
                        obj.insert(
                            list_exact_key(k),
                            tantivy::schema::OwnedValue::Str(
                                serde_json::to_string(items).unwrap_or_default(),
                            ),
                        );
                    }
                    scalar => {
                        obj.insert(k.clone(), attr_to_owned_value(scalar));
                    }
                }
            }
            tdoc.add_object(fields.attrs, obj);
        }
        writer
            .add_document(tdoc)
            .map_err(|e| KallimaError::Backend {
                engine: engine_id,
                message: e.to_string(),
            })?;
    }

    writer.commit().map_err(|e| KallimaError::Backend {
        engine: engine_id,
        message: e.to_string(),
    })?;

    // Merge into a single clean segment for minimal cold-start files and fastest read.
    let seg_ids = index
        .searchable_segment_ids()
        .map_err(|e| KallimaError::Backend {
            engine: engine_id,
            message: e.to_string(),
        })?;
    if seg_ids.len() > 1 {
        let _ = writer.merge(&seg_ids).wait();
    }
    writer
        .wait_merging_threads()
        .map_err(|e| KallimaError::Backend {
            engine: engine_id,
            message: e.to_string(),
        })?;
    Ok(())
}

#[inline]
fn present_key(field: &str) -> String {
    format!("{field}__kallima_present__")
}

#[inline]
fn list_elem_key(field: &str) -> String {
    format!("{field}__kallima_list__")
}

#[inline]
fn list_exact_key(field: &str) -> String {
    format!("{field}__kallima_list_eq__")
}

fn attr_to_owned_value(v: &AttrValue) -> tantivy::schema::OwnedValue {
    match v {
        AttrValue::Bool(b) => tantivy::schema::OwnedValue::Bool(*b),
        AttrValue::I64(i) => tantivy::schema::OwnedValue::I64(*i),
        AttrValue::F64(f) => tantivy::schema::OwnedValue::F64(*f),
        AttrValue::String(s) => tantivy::schema::OwnedValue::Str(s.clone()),
        AttrValue::StringList(items) => tantivy::schema::OwnedValue::Str(
            serde_json::to_string(items).unwrap_or_default(),
        ),
    }
}

impl FullTextBackend for TantivyBackend {
    fn engine_id(&self) -> &'static str {
        self.packaging.engine_id()
    }

    fn build(
        &self,
        docs: &[Document],
        output_path: &Path,
        budget: &BuildBudget,
    ) -> Result<IndexArtifact> {
        if let Some(parent) = output_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp_dir = output_path.with_extension("tantivy_build_tmp");
        if tmp_dir.exists() {
            fs::remove_dir_all(&tmp_dir)?;
        }

        let build_res = build_tantivy_dir(self.engine_id(), docs, &tmp_dir, budget);
        if let Err(e) = build_res {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(e);
        }

        match self.packaging {
            TantivyPackaging::TarZst => {
                pack_dir_tar_zst(&tmp_dir, output_path)?;
            }
            TantivyPackaging::SingleFileSplit => {
                pack_dir_split_file(&tmp_dir, output_path)?;
            }
        }
        let _ = fs::remove_dir_all(&tmp_dir);

        let size_bytes = fs::metadata(output_path)?.len();
        Ok(IndexArtifact {
            engine_id: self.engine_id().to_string(),
            path: output_path.to_path_buf(),
            size_bytes,
            doc_count: docs.len(),
        })
    }

    fn open(&self, artifact_path: &Path) -> Result<Box<dyn FullTextReader>> {
        let engine_id = self.engine_id();
        let (index, unpacked_dir) = match self.packaging {
            TantivyPackaging::TarZst => {
                // Simulate real cold open: extract tar.zst to a sibling directory and open.
                let extract_dir = artifact_path.with_extension("unpacked");
                if extract_dir.exists() {
                    fs::remove_dir_all(&extract_dir)?;
                }
                unpack_tar_zst(artifact_path, &extract_dir)?;
                let idx = Index::open_in_dir(&extract_dir).map_err(|e| KallimaError::Backend {
                    engine: engine_id,
                    message: e.to_string(),
                })?;
                (idx, Some(extract_dir))
            }
            TantivyPackaging::SingleFileSplit => {
                let split_dir = SplitDirectory::open(artifact_path)?;
                let idx = Index::open(split_dir).map_err(|e| KallimaError::Backend {
                    engine: engine_id,
                    message: e.to_string(),
                })?;
                (idx, None)
            }
        };

        index
            .tokenizers()
            .register(TOKENIZER_NAME, WhitespaceTokenizer::default());

        let fields = resolve_fields(&index.schema())?;
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()
            .map_err(|e| KallimaError::Backend {
                engine: engine_id,
                message: e.to_string(),
            })?;

        Ok(Box::new(TantivyReader {
            engine_id,
            reader,
            fields,
            _unpacked_dir: unpacked_dir,
        }))
    }
}

pub struct TantivyReader {
    engine_id: &'static str,
    reader: IndexReader,
    fields: Fields,
    _unpacked_dir: Option<PathBuf>,
}

impl TantivyReader {
    fn build_ttl_and_filter_query(&self, filter: Option<&Filter>, now_ms: i64) -> Box<dyn Query> {
        let ttl_q: Box<dyn Query> = Box::new(RangeQuery::new_i64_bounds(
            "expires_at_ms".to_string(),
            Bound::Excluded(now_ms),
            Bound::Unbounded,
        ));

        match filter {
            None => ttl_q,
            Some(f) => {
                let fq = filter_to_tantivy_query(f, self.fields.attrs);
                Box::new(BooleanQuery::new(vec![
                    (Occur::Must, ttl_q),
                    (Occur::Must, fq),
                ]))
            }
        }
    }
}

impl FullTextReader for TantivyReader {
    fn engine_id(&self) -> &'static str {
        self.engine_id
    }

    fn search_bm25(
        &self,
        query: &str,
        filter: Option<&Filter>,
        now_ms: i64,
        top_k: usize,
    ) -> Result<Vec<TextHit>> {
        if top_k == 0 {
            return Ok(Vec::new());
        }
        let tokens = tokenize_bilingual(query);
        if tokens.is_empty() {
            return Ok(Vec::new());
        }

        let term_clauses: Vec<(Occur, Box<dyn Query>)> = tokens
            .into_iter()
            .map(|tok| {
                let term = Term::from_field_text(self.fields.body, &tok);
                let q: Box<dyn Query> =
                    Box::new(TermQuery::new(term, IndexRecordOption::WithFreqs));
                (Occur::Should, q)
            })
            .collect();
        let text_q: Box<dyn Query> = Box::new(BooleanQuery::new(term_clauses));
        let gate_q = self.build_ttl_and_filter_query(filter, now_ms);

        let full_q = BooleanQuery::new(vec![
            (Occur::Must, text_q),
            (Occur::Must, gate_q),
        ]);

        let searcher = self.reader.searcher();
        let top_docs = searcher
            .search(&full_q, &TopDocs::with_limit(top_k))
            .map_err(|e| KallimaError::Backend {
                engine: self.engine_id,
                message: e.to_string(),
            })?;

        let mut hits = Vec::with_capacity(top_docs.len());
        for (score, doc_addr) in top_docs {
            let doc: TantivyDocument =
                searcher
                    .doc(doc_addr)
                    .map_err(|e| KallimaError::Backend {
                        engine: self.engine_id,
                        message: e.to_string(),
                    })?;
            if let Some(id) = doc.get_first(self.fields.doc_id).and_then(|v| v.as_str()) {
                hits.push(TextHit {
                    doc_id: id.to_string(),
                    score,
                });
            }
        }
        Ok(hits)
    }

    fn evaluate_filter(&self, filter: Option<&Filter>, now_ms: i64) -> Result<DocFilterSet> {
        let gate_q = self.build_ttl_and_filter_query(filter, now_ms);
        let searcher = self.reader.searcher();
        let doc_addrs = searcher
            .search(&*gate_q, &DocSetCollector)
            .map_err(|e| KallimaError::Backend {
                engine: self.engine_id,
                message: e.to_string(),
            })?;

        let mut allow = HashSet::with_capacity(doc_addrs.len());
        for addr in doc_addrs {
            let doc: TantivyDocument =
                searcher.doc(addr).map_err(|e| KallimaError::Backend {
                    engine: self.engine_id,
                    message: e.to_string(),
                })?;
            if let Some(id) = doc.get_first(self.fields.doc_id).and_then(|v| v.as_str()) {
                allow.insert(id.to_string());
            }
        }
        Ok(DocFilterSet::Allow(allow))
    }
}

fn json_term(attrs_field: Field, field: &str, value: &AttrValue) -> Term {
    let mut term = Term::from_field_bytes(attrs_field, &[]);
    term.clear_with_type(tantivy::schema::Type::Json);
    let target_key = match value {
        AttrValue::StringList(_) => list_exact_key(field),
        _ => field.to_string(),
    };
    term.append_path(target_key.as_bytes());
    term.add_json_path_separator();
    term.set_json_path_end();
    match value {
        AttrValue::Bool(b) => {
            let inner = Term::from_field_bool(attrs_field, *b);
            term.append_bytes(&[tantivy::schema::Type::Bool.to_code()]);
            term.append_bytes(inner.serialized_value_bytes());
        }
        AttrValue::I64(i) => {
            let inner = Term::from_field_i64(attrs_field, *i);
            term.append_bytes(&[tantivy::schema::Type::I64.to_code()]);
            term.append_bytes(inner.serialized_value_bytes());
        }
        AttrValue::F64(f) => {
            let inner = Term::from_field_f64(attrs_field, *f);
            term.append_bytes(&[tantivy::schema::Type::F64.to_code()]);
            term.append_bytes(inner.serialized_value_bytes());
        }
        AttrValue::String(s) => {
            term.append_bytes(&[tantivy::schema::Type::Str.to_code()]);
            term.append_bytes(s.as_bytes());
        }
        AttrValue::StringList(items) => {
            let canonical = serde_json::to_string(items).unwrap_or_default();
            term.append_bytes(&[tantivy::schema::Type::Str.to_code()]);
            term.append_bytes(canonical.as_bytes());
        }
    }
    term
}

fn list_elem_term(attrs_field: Field, field: &str, elem: &str) -> Term {
    let key = list_elem_key(field);
    let mut term = Term::from_field_bytes(attrs_field, &[]);
    term.clear_with_type(tantivy::schema::Type::Json);
    term.append_path(key.as_bytes());
    term.add_json_path_separator();
    term.set_json_path_end();
    term.append_bytes(&[tantivy::schema::Type::Str.to_code()]);
    term.append_bytes(elem.as_bytes());
    term
}

fn filter_to_tantivy_query(filter: &Filter, attrs_field: Field) -> Box<dyn Query> {
    match filter {
        Filter::Eq { field, value } => {
            let term = json_term(attrs_field, field, value);
            Box::new(TermQuery::new(term, IndexRecordOption::Basic))
        }
        Filter::Ne { field, value } => {
            let pres_term = json_term(attrs_field, &present_key(field), &AttrValue::Bool(true));
            let pres_q: Box<dyn Query> =
                Box::new(TermQuery::new(pres_term, IndexRecordOption::Basic));
            let eq_q = filter_to_tantivy_query(
                &Filter::Eq {
                    field: field.clone(),
                    value: value.clone(),
                },
                attrs_field,
            );
            Box::new(BooleanQuery::new(vec![
                (Occur::Must, pres_q),
                (Occur::MustNot, eq_q),
            ]))
        }
        Filter::Gt { field, value } => {
            range_query_json(attrs_field, field, Bound::Excluded(value), Bound::Unbounded)
        }
        Filter::Gte { field, value } => {
            range_query_json(attrs_field, field, Bound::Included(value), Bound::Unbounded)
        }
        Filter::Lt { field, value } => {
            range_query_json(attrs_field, field, Bound::Unbounded, Bound::Excluded(value))
        }
        Filter::Lte { field, value } => {
            range_query_json(attrs_field, field, Bound::Unbounded, Bound::Included(value))
        }
        Filter::In { field, values } => {
            let clauses: Vec<(Occur, Box<dyn Query>)> = values
                .iter()
                .map(|v| {
                    let term = json_term(attrs_field, field, v);
                    let q: Box<dyn Query> =
                        Box::new(TermQuery::new(term, IndexRecordOption::Basic));
                    (Occur::Should, q)
                })
                .collect();
            Box::new(BooleanQuery::new(clauses))
        }
        Filter::Contains { field, value } => {
            let term = list_elem_term(attrs_field, field, value);
            Box::new(TermQuery::new(term, IndexRecordOption::Basic))
        }
        Filter::ContainsAny { field, values } => {
            if values.is_empty() {
                return Box::new(BooleanQuery::new(Vec::new()));
            }
            let clauses: Vec<(Occur, Box<dyn Query>)> = values
                .iter()
                .map(|v| {
                    let term = list_elem_term(attrs_field, field, v);
                    let q: Box<dyn Query> =
                        Box::new(TermQuery::new(term, IndexRecordOption::Basic));
                    (Occur::Should, q)
                })
                .collect();
            Box::new(BooleanQuery::new(clauses))
        }
        Filter::ContainsAll { field, values } => {
            if values.is_empty() {
                return Box::new(BooleanQuery::new(Vec::new()));
            }
            let clauses: Vec<(Occur, Box<dyn Query>)> = values
                .iter()
                .map(|v| {
                    let term = list_elem_term(attrs_field, field, v);
                    let q: Box<dyn Query> =
                        Box::new(TermQuery::new(term, IndexRecordOption::Basic));
                    (Occur::Must, q)
                })
                .collect();
            Box::new(BooleanQuery::new(clauses))
        }
        Filter::And(clauses) => {
            let sub = clauses
                .iter()
                .map(|c| (Occur::Must, filter_to_tantivy_query(c, attrs_field)))
                .collect();
            Box::new(BooleanQuery::new(sub))
        }
        Filter::Or(clauses) => {
            let sub = clauses
                .iter()
                .map(|c| (Occur::Should, filter_to_tantivy_query(c, attrs_field)))
                .collect();
            Box::new(BooleanQuery::new(sub))
        }
        Filter::Not(inner) => Box::new(BooleanQuery::new(vec![
            (Occur::Must, Box::new(AllQuery)),
            (Occur::MustNot, filter_to_tantivy_query(inner, attrs_field)),
        ])),
    }
}

fn range_query_json(
    attrs_field: Field,
    field: &str,
    lower: Bound<&AttrValue>,
    upper: Bound<&AttrValue>,
) -> Box<dyn Query> {
    let sample = match (lower, upper) {
        (Bound::Included(v) | Bound::Excluded(v), _) => Some(v),
        (_, Bound::Included(v) | Bound::Excluded(v)) => Some(v),
        _ => None,
    };
    let (min_sentinel, max_sentinel) = match sample {
        Some(AttrValue::I64(_)) => (AttrValue::I64(i64::MIN), AttrValue::I64(i64::MAX)),
        Some(AttrValue::F64(_)) => (
            AttrValue::F64(f64::NEG_INFINITY),
            AttrValue::F64(f64::INFINITY),
        ),
        _ => return Box::new(BooleanQuery::new(Vec::new())),
    };

    let lo = match lower {
        Bound::Included(v) => Bound::Included(json_term(attrs_field, field, v)),
        Bound::Excluded(v) => Bound::Excluded(json_term(attrs_field, field, v)),
        Bound::Unbounded => Bound::Included(json_term(attrs_field, field, &min_sentinel)),
    };
    let hi = match upper {
        Bound::Included(v) => Bound::Included(json_term(attrs_field, field, v)),
        Bound::Excluded(v) => Bound::Excluded(json_term(attrs_field, field, v)),
        Bound::Unbounded => Bound::Included(json_term(attrs_field, field, &max_sentinel)),
    };

    Box::new(RangeQuery::new_term_bounds(
        "attrs".to_string(),
        tantivy::schema::Type::Json,
        &lo,
        &hi,
    ))
}

// ============================================================================
// Packaging 1: tar.zst
// ============================================================================

fn pack_dir_tar_zst(src_dir: &Path, dst_file: &Path) -> Result<()> {
    let out = File::create(dst_file)?;
    let enc = zstd::Encoder::new(BufWriter::new(out), 3)?;
    let mut tar_builder = tar::Builder::new(enc);
    for entry in fs::read_dir(src_dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() {
            let name = entry.file_name();
            if name == ".tantivy-writer.lock" || name == ".tantivy-meta.lock" {
                continue;
            }
            tar_builder.append_path_with_name(&path, &name)?;
        }
    }
    let enc = tar_builder.into_inner()?;
    let mut inner = enc.finish()?;
    inner.flush()?;
    Ok(())
}

fn unpack_tar_zst(src_file: &Path, dst_dir: &Path) -> Result<()> {
    fs::create_dir_all(dst_dir)?;
    let file = File::open(src_file)?;
    let dec = zstd::Decoder::new(file)?;
    let mut archive = tar::Archive::new(dec);
    archive.unpack(dst_dir)?;
    Ok(())
}

// ============================================================================
// Packaging 2: Quickwit-style Single-File Split Directory (zero-untar mmap!)
// Layout: [file_0 bytes][file_1 bytes]...[footer JSON][footer_len: u64][magic: "KSPL"]
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SplitFooter {
    entries: HashMap<String, (u64, u64)>, // filename -> (offset, len)
}

fn pack_dir_split_file(src_dir: &Path, dst_file: &Path) -> Result<()> {
    let mut w = BufWriter::with_capacity(64 * 1024, File::create(dst_file)?);
    let mut entries = HashMap::new();
    let mut offset = 0u64;

    let mut files: Vec<PathBuf> = fs::read_dir(src_dir)?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_file())
        .collect();
    files.sort();

    for path in files {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        if name == ".tantivy-writer.lock" || name == ".tantivy-meta.lock" || name.is_empty() {
            continue;
        }
        let bytes = fs::read(&path)?;
        let len = bytes.len() as u64;
        w.write_all(&bytes)?;
        entries.insert(name, (offset, len));
        offset += len;
    }

    let footer = SplitFooter { entries };
    let footer_bytes =
        serde_json::to_vec(&footer).map_err(|e| KallimaError::Serialization(e.to_string()))?;
    w.write_all(&footer_bytes)?;
    w.write_all(&(footer_bytes.len() as u64).to_le_bytes())?;
    w.write_all(SPLIT_MAGIC)?;
    w.flush()?;
    Ok(())
}

#[derive(Debug, Clone)]
struct SplitDirectory {
    mmap: Arc<Mmap>,
    entries: Arc<HashMap<String, (usize, usize)>>,
}

impl SplitDirectory {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: Split files are immutable once created.
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 12 || &mmap[mmap.len() - 4..] != SPLIT_MAGIC {
            return Err(KallimaError::CorruptArtifact("invalid KSPL split file".into()));
        }
        let fl_off = mmap.len() - 12;
        let footer_len = u64::from_le_bytes([
            mmap[fl_off],
            mmap[fl_off + 1],
            mmap[fl_off + 2],
            mmap[fl_off + 3],
            mmap[fl_off + 4],
            mmap[fl_off + 5],
            mmap[fl_off + 6],
            mmap[fl_off + 7],
        ]) as usize;
        if footer_len.checked_add(12).is_none_or(|n| n > mmap.len()) {
            return Err(KallimaError::CorruptArtifact("invalid KSPL footer len".into()));
        }
        let footer_start = mmap.len() - 12 - footer_len;
        let footer: SplitFooter =
            serde_json::from_slice(&mmap[footer_start..footer_start + footer_len])
                .map_err(|e| KallimaError::CorruptArtifact(e.to_string()))?;
        let mut entries = HashMap::with_capacity(footer.entries.len());
        for (k, (off, len)) in footer.entries {
            let o = off as usize;
            let l = len as usize;
            if o.checked_add(l).is_none_or(|end| end > footer_start) {
                return Err(KallimaError::CorruptArtifact(format!(
                    "corrupt KSPL entry '{k}' bounds {o}+{l} > {footer_start}"
                )));
            }
            entries.insert(k, (o, l));
        }
        Ok(Self {
            mmap: Arc::new(mmap),
            entries: Arc::new(entries),
        })
    }

    fn key_for(path: &Path) -> String {
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string()
    }
}

#[derive(Debug)]
struct MmapSliceHandle {
    mmap: Arc<Mmap>,
    offset: usize,
    len: usize,
}

impl tantivy::HasLen for MmapSliceHandle {
    fn len(&self) -> usize {
        self.len
    }
}

impl FileHandle for MmapSliceHandle {
    fn read_bytes(&self, range: std::ops::Range<usize>) -> std::io::Result<tantivy::directory::OwnedBytes> {
        let start = self.offset + range.start;
        let end = self.offset + range.end;
        if range.end > self.len || end > self.mmap.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "split slice out of bounds",
            ));
        }
        // Zero-copy slice backed by Arc<Mmap>!
        let stable = ArcMmapRef(self.mmap.clone(), start, end);
        Ok(tantivy::directory::OwnedBytes::new(stable))
    }
}

struct ArcMmapRef(Arc<Mmap>, usize, usize);

unsafe impl stable_deref_trait::StableDeref for ArcMmapRef {}

impl std::ops::Deref for ArcMmapRef {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0[self.1..self.2]
    }
}

impl Directory for SplitDirectory {
    fn get_file_handle(&self, path: &Path) -> std::result::Result<Arc<dyn FileHandle>, OpenReadError> {
        let key = Self::key_for(path);
        let &(offset, len) = self
            .entries
            .get(&key)
            .ok_or_else(|| OpenReadError::FileDoesNotExist(path.to_path_buf()))?;
        Ok(Arc::new(MmapSliceHandle {
            mmap: self.mmap.clone(),
            offset,
            len,
        }))
    }

    fn delete(&self, path: &Path) -> std::result::Result<(), DeleteError> {
        Err(DeleteError::IoError {
            io_error: Arc::new(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "SplitDirectory is read-only",
            )),
            filepath: path.to_path_buf(),
        })
    }

    fn exists(&self, path: &Path) -> std::result::Result<bool, OpenReadError> {
        Ok(self.entries.contains_key(&Self::key_for(path)))
    }

    fn open_write(&self, path: &Path) -> std::result::Result<WritePtr, OpenWriteError> {
        Err(OpenWriteError::IoError {
            io_error: Arc::new(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "SplitDirectory is read-only",
            )),
            filepath: path.to_path_buf(),
        })
    }

    fn atomic_read(&self, path: &Path) -> std::result::Result<Vec<u8>, OpenReadError> {
        let key = Self::key_for(path);
        let &(offset, len) = self
            .entries
            .get(&key)
            .ok_or_else(|| OpenReadError::FileDoesNotExist(path.to_path_buf()))?;
        Ok(self.mmap[offset..offset + len].to_vec())
    }

    fn atomic_write(&self, _path: &Path, _data: &[u8]) -> std::io::Result<()> {
        Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "SplitDirectory is read-only",
        ))
    }

    fn sync_directory(&self) -> std::io::Result<()> {
        Ok(())
    }

    fn watch(&self, _watch_callback: WatchCallback) -> tantivy::Result<WatchHandle> {
        Ok(WatchHandle::empty())
    }

    fn acquire_lock(
        &self,
        _lock: &tantivy::directory::Lock,
    ) -> std::result::Result<tantivy::directory::DirectoryLock, tantivy::directory::error::LockError>
    {
        Ok(tantivy::directory::DirectoryLock::from(Box::new(())))
    }
}

#[allow(dead_code)]
struct _Unused(AntiCallToken, Box<dyn TerminatingWrite>);
