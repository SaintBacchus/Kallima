mod disk;
mod postings;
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
use tantivy::directory::{
    AntiCallToken, Directory, FileHandle, TerminatingWrite, WatchCallback, WatchHandle, WritePtr,
};
use tantivy::query::{
    AllQuery, BooleanQuery, BoostQuery, FuzzyTermQuery, Occur, PhraseQuery, Query, RangeQuery,
    TermQuery, TermSetQuery,
};
use tantivy::schema::{
    Field, IndexRecordOption, JsonObjectOptions, Schema, TextFieldIndexing, TextOptions, Value,
    FAST, INDEXED, STORED, STRING,
};
use tantivy::tokenizer::WhitespaceTokenizer;
use tantivy::{
    DocAddress, Index, IndexReader, IndexWriter, ReloadPolicy, Searcher, TantivyDocument, Term,
};

use super::query_ranges::Batch;
use super::tantivy_hotcache::{Ksp2BlockFetcher, RangeCachedDirectory};
use crate::error::{KallimaError, Result};
use crate::index::build_disk::{DiskMeter, Metered};
use crate::index::spi::{
    BuildBudget, BuildDiskBudget, DocFilterSet, FullTextBackend, FullTextReader, IndexArtifact,
};
use crate::types::{
    compile_cached_regex, damerau_levenshtein_bounded, tokenize_with, AttrValue, Document, Filter,
    FullTextOptions, TextHit, TextMatchMode, DEFAULT_TOKENIZER_ID,
};

pub(super) const TOKENIZER_NAME: &str = "kallima_ws";
pub(super) const TOKENIZER_META_FILE: &str = "kallima_tokenizer.txt";
const SPLIT_MAGIC: &[u8; 4] = b"KSPL";
const MAX_EXPANDED_TERMS_PER_TOKEN: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TantivyPackaging {
    /// Standard Tantivy directory archived into a zstd-compressed tar file.
    /// Cold open decompresses/unpacks to a local cache directory before mmap.
    TarZst,
    /// Quickwit-style single immutable Split file with a footer offset table.
    /// Cold open maps the single file directly via a custom `Directory` (zero untar!).
    SingleFileSplit,
    /// Quickwit-style `KSPL v2` single immutable Split file with build-time-recorded zstd
    /// `Hotcache` + 32B `KSP2` trailer, enabling `< 5%` (`< 2%` at 1M) HTTP `Range` cold BM25.
    SingleFileSplitV2,
}

impl TantivyPackaging {
    pub fn engine_id(self) -> &'static str {
        match self {
            TantivyPackaging::TarZst => "tantivy-tar-zst-v1",
            TantivyPackaging::SingleFileSplit => "tantivy-split-v1",
            TantivyPackaging::SingleFileSplitV2 => "tantivy-split-v2",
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

pub(super) struct Fields {
    pub(super) doc_id: Field,
    pub(super) body: Field,
    /// Optional for backward compatibility with pre-Slice-7 indices on disk/OSS.
    pub(super) attr_body: Option<Field>,
    pub(super) expires_at_ms: Field,
    pub(super) attrs: Field,
}

fn build_schema() -> (Schema, Fields) {
    let mut sb = Schema::builder();
    let doc_id = sb.add_text_field("doc_id", STRING | STORED | FAST);
    let body_indexing = TextFieldIndexing::default()
        .set_tokenizer(TOKENIZER_NAME)
        .set_index_option(IndexRecordOption::WithFreqsAndPositions);
    let body = sb.add_text_field(
        "body",
        TextOptions::default().set_indexing_options(body_indexing.clone()),
    );
    let attr_body = sb.add_text_field(
        "attr_body",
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
            attr_body: Some(attr_body),
            expires_at_ms,
            attrs,
        },
    )
}

pub(super) fn resolve_fields(schema: &Schema) -> Result<Fields> {
    let get = |name: &str| {
        schema.get_field(name).map_err(|e| {
            KallimaError::CorruptArtifact(format!("missing tantivy field {name}: {e}"))
        })
    };
    Ok(Fields {
        doc_id: get("doc_id")?,
        body: get("body")?,
        attr_body: schema.get_field("attr_body").ok(),
        expires_at_ms: get("expires_at_ms")?,
        attrs: get("attrs")?,
    })
}

/// Safe non-whitespace field tag prefix for `attr_body` tokens (zero schema explosion!).
fn attr_field_prefix(field: &str) -> String {
    let mut out = String::with_capacity(field.len() + 6);
    out.push_str("__f_");
    for ch in field.chars() {
        if ch.is_whitespace() || ch == '%' || ch == '\x1f' {
            out.push_str(&format!("%{:02X}", ch as u32));
        } else {
            out.push(ch);
        }
    }
    out.push('\x1f');
    out
}

// Keep one native indexing lane: Tantivy 0.22 requires >= 15,000,000
// bytes per writer worker, and parallel writers can reorder equal hits.
// Its queue overlaps indexing with preparation of the next ordered batch.
const MIN_ARENA: usize = 15 << 20;
const PREP_ROWS: usize = 2048;

fn writer_layout(budget: BuildBudget) -> (usize, usize, usize) {
    // Preserve the legacy floor even for a smaller explicit hint. Never
    // multiply this floor by the number of preparation lanes.
    let bytes = budget.writer_memory_bytes.max(MIN_ARENA);
    let staging = (bytes - MIN_ARENA).min(bytes / 4).min(16 << 20);
    let lanes = budget
        .num_threads
        .saturating_sub(1)
        .min(staging / (256 << 10));
    if lanes < 2 {
        return (bytes, 1, 0);
    }
    (bytes - staging, lanes, staging)
}

// Bound the staged input and tokenized output by bytes *and* row count.
// Attribute prefixes can repeat once per token. Oversized documents follow
// the existing streaming path without retaining a batch alongside them.
fn preparation_bytes(doc: &Document) -> usize {
    let mut n = 1024 + doc.id.len() * 2 + doc.text.as_ref().map_or(0, |s| s.len() * 8);
    n += doc.vector.as_ref().map_or(0, |v| v.len() * 4);
    for (name, vector) in &doc.named_vectors {
        n += name.len() + 64 + vector.len() * 4;
    }
    for (key, value) in &doc.attributes {
        let width = (key.len() + 6).saturating_mul(3) + 16;
        let len = match value {
            AttrValue::String(s) => s.len(),
            AttrValue::StringList(values) => values.iter().map(|s| s.len() + 32).sum(),
            _ => 0,
        };
        n = n
            .saturating_add(width.saturating_mul(len + 1))
            .saturating_add(256);
    }
    n
}

fn build_tantivy_dir<D, I>(
    engine_id: &'static str,
    docs: I,
    work_dir: &Path,
    budget: &BuildBudget,
    tokenizer_id: &str,
    meter: Option<&DiskMeter>,
) -> Result<usize>
where
    D: std::borrow::Borrow<Document> + Sync,
    I: IntoIterator<Item = Result<D>>,
{
    fs::create_dir_all(work_dir)?;
    let (schema, fields) = build_schema();
    let index = match meter {
        Some(meter) => disk::BuildDirectory::create_index(work_dir, schema, meter),
        None => Index::create_in_dir(work_dir, schema),
    }
    .map_err(|e| KallimaError::Backend {
        engine: engine_id,
        message: e.to_string(),
    })?;
    index
        .tokenizers()
        .register(TOKENIZER_NAME, WhitespaceTokenizer::default());

    crate::runtime::check_current_interrupt_now()?;
    let (writer_budget, lanes, staging) = writer_layout(budget.per_build(1));
    let mut writer: IndexWriter = index
        .writer_with_num_threads(1, writer_budget)
        .map_err(|e| KallimaError::Backend {
            engine: engine_id,
            message: e.to_string(),
        })?;

    let prepare = |doc: &Document| {
        let mut tdoc = TantivyDocument::new();
        tdoc.add_text(fields.doc_id, &doc.id);
        if let Some(ref text) = doc.text {
            let tokenized = tokenize_with(tokenizer_id, text).join(" ");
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
                        obj.insert(list_elem_key(k), tantivy::schema::OwnedValue::Array(arr));
                        obj.insert(
                            list_exact_key(k),
                            tantivy::schema::OwnedValue::Str(
                                serde_json::to_string(items).unwrap_or_default(),
                            ),
                        );
                        if let Some(af) = fields.attr_body {
                            let prefix = attr_field_prefix(k);
                            for item in items {
                                let toks = tokenize_with(tokenizer_id, item);
                                if !toks.is_empty() {
                                    let tagged = toks
                                        .into_iter()
                                        .map(|t| format!("{prefix}{t}"))
                                        .collect::<Vec<_>>()
                                        .join(" ");
                                    tdoc.add_text(af, &tagged);
                                }
                            }
                        }
                    }
                    AttrValue::String(s) => {
                        obj.insert(k.clone(), tantivy::schema::OwnedValue::Str(s.clone()));
                        if let Some(af) = fields.attr_body {
                            let toks = tokenize_with(tokenizer_id, s);
                            if !toks.is_empty() {
                                let prefix = attr_field_prefix(k);
                                let tagged = toks
                                    .into_iter()
                                    .map(|t| format!("{prefix}{t}"))
                                    .collect::<Vec<_>>()
                                    .join(" ");
                                tdoc.add_text(af, &tagged);
                            }
                        }
                    }
                    scalar => {
                        obj.insert(k.clone(), attr_to_owned_value(scalar));
                    }
                }
            }
            tdoc.add_object(fields.attrs, obj);
        }
        tdoc
    };
    let submit = |doc| {
        writer
            .add_document(doc)
            .map(|_| ())
            .map_err(|e| KallimaError::Backend {
                engine: engine_id,
                message: e.to_string(),
            })
    };
    let flush = |batch: &mut Vec<D>| -> Result<()> {
        let prepared = crate::runtime::parallel_map_chunks(batch, lanes, |chunk| {
            chunk
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    crate::runtime::check_current_interrupt(i)?;
                    Ok(prepare(row.borrow()))
                })
                .collect()
        })?;
        batch.clear();
        for (i, row) in prepared.into_iter().enumerate() {
            if i.is_multiple_of(64) {
                crate::runtime::check_current_interrupt_now()?;
            }
            submit(row)?;
        }
        Ok(())
    };

    let mut doc_count = 0usize;
    let mut batch = Vec::new();
    let mut staged = 0usize;
    for item in docs {
        crate::runtime::check_current_interrupt(doc_count)?;
        let row = item?;
        if lanes == 1 {
            submit(prepare(row.borrow()))?;
        } else {
            let bytes = preparation_bytes(row.borrow());
            if !batch.is_empty() && (batch.len() == PREP_ROWS || bytes > staging - staged) {
                flush(&mut batch)?;
                staged = 0;
            }
            if bytes > staging {
                submit(prepare(row.borrow()))?;
            } else {
                batch.push(row);
                staged += bytes;
            }
        }
        doc_count += 1;
    }
    if !batch.is_empty() {
        flush(&mut batch)?;
    }
    crate::runtime::check_current_interrupt_now()?;
    writer.commit().map_err(|e| KallimaError::Backend {
        engine: engine_id,
        message: e.to_string(),
    })?;

    crate::runtime::check_current_interrupt_now()?;
    // Merge into a single clean segment for minimal cold-start files and fastest read.
    let seg_ids = index
        .searchable_segment_ids()
        .map_err(|e| KallimaError::Backend {
            engine: engine_id,
            message: e.to_string(),
        })?;
    if seg_ids.len() > 1 {
        let _ = writer.merge(&seg_ids).wait();
        let _ = writer.garbage_collect_files().wait();
    }
    writer
        .wait_merging_threads()
        .map_err(|e| KallimaError::Backend {
            engine: engine_id,
            message: e.to_string(),
        })?;
    // Persist tokenizer metadata alongside Tantivy files so standalone open() is self-describing.
    if let Some(meter) = meter {
        meter.charge(tokenizer_id.len())?;
    }
    fs::write(work_dir.join(TOKENIZER_META_FILE), tokenizer_id.as_bytes())?;
    Ok(doc_count)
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
        AttrValue::StringList(items) => {
            tantivy::schema::OwnedValue::Str(serde_json::to_string(items).unwrap_or_default())
        }
    }
}

impl TantivyBackend {
    fn build_from_iter<D, I>(
        &self,
        docs: I,
        output_path: &Path,
        budget: &BuildBudget,
        tokenizer_id: &str,
        meter: Option<&DiskMeter>,
    ) -> Result<IndexArtifact>
    where
        D: std::borrow::Borrow<Document> + Sync,
        I: IntoIterator<Item = Result<D>>,
    {
        crate::types::validate_tokenizer_id(tokenizer_id)?;
        if let Some(parent) = output_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp_dir = output_path.with_extension("tantivy_build_tmp");
        if meter.is_some() {
            fs::create_dir(&tmp_dir)?;
        } else if tmp_dir.exists() {
            fs::remove_dir_all(&tmp_dir)?;
        }

        // Packaging can fail after the index is committed. Keep the
        // temporary directory guarded until the last packer has closed.
        struct BuildDir<'a>(&'a Path);
        impl Drop for BuildDir<'_> {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(self.0);
            }
        }
        let _dir = BuildDir(&tmp_dir);
        let doc_count = build_tantivy_dir(
            self.engine_id(),
            docs,
            &tmp_dir,
            budget,
            tokenizer_id,
            meter,
        )?;
        crate::runtime::check_current_interrupt_now()?;

        let mut staged = false;
        let mut create = || -> std::io::Result<_> {
            let inner = if meter.is_some() {
                let file = File::create_new(output_path)?;
                staged = true;
                file
            } else {
                File::create(output_path)?
            };
            Ok(Metered {
                inner,
                meter: meter.cloned(),
            })
        };
        let packed = match self.packaging {
            TantivyPackaging::TarZst => pack_dir_tar_zst(&tmp_dir, create()?),
            TantivyPackaging::SingleFileSplit => pack_dir_split_file(&tmp_dir, create()?),
            TantivyPackaging::SingleFileSplitV2 => {
                super::tantivy_hotcache::pack_dir_split_v2_file(&tmp_dir, create, tokenizer_id)
            }
        };
        if let Err(err) = packed {
            if staged {
                let _ = fs::remove_file(output_path);
            }
            return Err(err);
        }
        let size_bytes = fs::metadata(output_path)?.len();
        Ok(IndexArtifact {
            engine_id: self.engine_id().to_string(),
            path: output_path.to_path_buf(),
            size_bytes,
            doc_count,
        })
    }
}

impl FullTextBackend for TantivyBackend {
    fn engine_id(&self) -> &'static str {
        self.packaging.engine_id()
    }

    fn min_writer_memory_bytes(&self) -> usize {
        MIN_ARENA
    }

    fn build(
        &self,
        docs: &[Document],
        output_path: &Path,
        budget: &BuildBudget,
    ) -> Result<IndexArtifact> {
        self.build_with_tokenizer(docs, output_path, budget, DEFAULT_TOKENIZER_ID)
    }

    fn build_with_tokenizer(
        &self,
        docs: &[Document],
        output_path: &Path,
        budget: &BuildBudget,
        tokenizer_id: &str,
    ) -> Result<IndexArtifact> {
        self.build_from_iter(docs.iter().map(Ok), output_path, budget, tokenizer_id, None)
    }

    fn build_streaming_with_tokenizer(
        &self,
        _doc_count_hint: usize,
        docs_iter: &mut dyn Iterator<Item = Result<Document>>,
        output_path: &Path,
        budget: &BuildBudget,
        tokenizer_id: &str,
    ) -> Result<IndexArtifact> {
        self.build_from_iter(docs_iter, output_path, budget, tokenizer_id, None)
    }

    fn build_streaming_with_disk_budget(
        &self,
        _doc_count_hint: usize,
        docs_iter: &mut dyn Iterator<Item = Result<Document>>,
        output_path: &Path,
        budget: &BuildBudget,
        tokenizer_id: &str,
        disk: BuildDiskBudget,
    ) -> Result<IndexArtifact> {
        let meter = DiskMeter::new(disk);
        let result =
            self.build_from_iter(docs_iter, output_path, budget, tokenizer_id, Some(&meter));
        meter.finish(result)
    }

    fn open(&self, artifact_path: &Path) -> Result<Box<dyn FullTextReader>> {
        self.open_with_tokenizer(artifact_path, DEFAULT_TOKENIZER_ID)
    }

    fn open_with_tokenizer(
        &self,
        artifact_path: &Path,
        tokenizer_id: &str,
    ) -> Result<Box<dyn FullTextReader>> {
        let engine_id = self.engine_id();
        let (index, unpacked_dir, stored_tokenizer, verified_tokenizer) = match self.packaging {
            TantivyPackaging::TarZst => {
                // Simulate real cold open: extract tar.zst to a sibling directory and open.
                let extract_dir = artifact_path.with_extension("unpacked");
                if extract_dir.exists() {
                    fs::remove_dir_all(&extract_dir)?;
                }
                unpack_tar_zst(artifact_path, &extract_dir)?;
                let stored_tok = fs::read_to_string(extract_dir.join(TOKENIZER_META_FILE))
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty());
                let idx = Index::open_in_dir(&extract_dir).map_err(|e| KallimaError::Backend {
                    engine: engine_id,
                    message: e.to_string(),
                })?;
                (idx, Some(extract_dir), stored_tok, false)
            }
            TantivyPackaging::SingleFileSplit | TantivyPackaging::SingleFileSplitV2 => {
                let split_dir = SplitDirectory::open(artifact_path)?;
                let marker = split_dir.atomic_read(Path::new(TOKENIZER_META_FILE)).ok();
                let verified = split_dir.ksp2_tokenizer.as_ref().is_some_and(|id| {
                    !split_dir.entries.contains_key(TOKENIZER_META_FILE)
                        || marker.as_deref() == Some(id.as_bytes())
                });
                let stored_tok = marker
                    .and_then(|b| String::from_utf8(b).ok())
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty());
                // SplitDirectory accepts both KSPL and KSP2 regardless of
                // the requested engine. Require a real KSP2 footer and never
                // trust a fallback or conflicting tokenizer metadata.
                let stored_tok = stored_tok.or_else(|| split_dir.ksp2_tokenizer.clone());
                let idx = Index::open(split_dir).map_err(|e| KallimaError::Backend {
                    engine: engine_id,
                    message: e.to_string(),
                })?;
                (idx, None, stored_tok, verified)
            }
        };

        let resolved_tokenizer = stored_tokenizer.unwrap_or_else(|| tokenizer_id.to_string());
        TantivyReader::from_opened_index(
            engine_id,
            index,
            resolved_tokenizer,
            verified_tokenizer,
            unpacked_dir,
            None,
        )
    }
}

pub struct TantivyReader {
    engine_id: &'static str,
    reader: IndexReader,
    fields: Fields,
    tokenizer_id: String,
    verified_tokenizer: bool,
    _unpacked_dir: Option<PathBuf>,
    range_fetcher: Option<Arc<dyn Ksp2BlockFetcher>>,
    large_terms: bool,
    cached_ids: Option<tantivy::columnar::StrColumn>,
}

impl TantivyReader {
    pub(super) fn from_opened_index(
        engine_id: &'static str,
        index: Index,
        tokenizer_id: String,
        verified_tokenizer: bool,
        unpacked_dir: Option<PathBuf>,
        lazy: Option<RangeCachedDirectory>,
    ) -> Result<Box<dyn FullTextReader>> {
        crate::types::validate_tokenizer_id(&tokenizer_id)?;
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

        let cached_ids = lazy.as_ref().and_then(|dir| {
            // Only the original, untokenized string is equivalent to STORED.
            let schema = index.schema();
            let tantivy::schema::FieldType::Str(opts) =
                schema.get_field_entry(fields.doc_id).field_type()
            else {
                return None;
            };
            if !opts.is_stored()
                || !opts.is_fast()
                || opts.get_fast_field_tokenizer_name().is_some()
            {
                return None;
            }
            dir.cached_doc_ids(&reader.searcher())
        });
        Ok(Box::new(TantivyReader {
            engine_id,
            reader,
            fields,
            tokenizer_id,
            verified_tokenizer,
            _unpacked_dir: unpacked_dir,
            large_terms: lazy.as_ref().is_some_and(RangeCachedDirectory::large_terms),
            range_fetcher: lazy.map(|dir| dir.fetcher),
            cached_ids,
        }))
    }

    fn build_ttl_and_filter_query(
        &self,
        searcher: &Searcher,
        filter: Option<&Filter>,
        now_ms: i64,
    ) -> Result<Box<dyn Query>> {
        let ttl_q: Box<dyn Query> = Box::new(RangeQuery::new_i64_bounds(
            "expires_at_ms".to_string(),
            Bound::Excluded(now_ms),
            Bound::Unbounded,
        ));

        match filter {
            None => Ok(ttl_q),
            Some(f) => {
                f.validate()?;
                let fq = filter_to_tantivy_query(f, self.fields.attrs, searcher, self.engine_id)?;
                Ok(Box::new(BooleanQuery::new(vec![
                    (Occur::Must, ttl_q),
                    (Occur::Must, fq),
                ])))
            }
        }
    }

    fn build_field_text_query(
        &self,
        searcher: &Searcher,
        field: Field,
        field_prefix: Option<&str>,
        tokens: &[String],
        mode: TextMatchMode,
    ) -> Result<Option<Box<dyn Query>>> {
        if tokens.is_empty() {
            return Ok(None);
        }
        let mk_term = |tok: &str| -> Term {
            match field_prefix {
                Some(p) => Term::from_field_text(field, &format!("{p}{tok}")),
                None => Term::from_field_text(field, tok),
            }
        };

        match mode {
            TextMatchMode::Standard => {
                let clauses: Vec<(Occur, Box<dyn Query>)> = tokens
                    .iter()
                    .map(|tok| {
                        let q: Box<dyn Query> =
                            Box::new(TermQuery::new(mk_term(tok), IndexRecordOption::WithFreqs));
                        (Occur::Should, q)
                    })
                    .collect();
                Ok(Some(Box::new(BooleanQuery::new(clauses))))
            }
            TextMatchMode::Phrase { slop } => {
                if tokens.len() == 1 {
                    return Ok(Some(Box::new(TermQuery::new(
                        mk_term(&tokens[0]),
                        IndexRecordOption::WithFreqs,
                    ))));
                }
                let terms: Vec<(usize, Term)> = tokens
                    .iter()
                    .enumerate()
                    .map(|(i, tok)| (i, mk_term(tok)))
                    .collect();
                let mut pq = PhraseQuery::new_with_offset(terms);
                pq.set_slop(slop);
                Ok(Some(Box::new(pq)))
            }
            TextMatchMode::Prefix => {
                let breaker_limit = crate::runtime::current_guardrails()
                    .map(|g| g.limits().max_expanded_terms)
                    .unwrap_or(0);
                let probe_limit = if breaker_limit > 0 {
                    breaker_limit.saturating_add(1)
                } else {
                    MAX_EXPANDED_TERMS_PER_TOKEN
                };
                let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::new();
                for tok in tokens {
                    let prefix_str = match field_prefix {
                        Some(p) => format!("{p}{tok}"),
                        None => tok.clone(),
                    };
                    let matched = expand_prefix_terms(
                        searcher,
                        field,
                        prefix_str.as_bytes(),
                        probe_limit,
                        self.engine_id,
                    )?;
                    crate::runtime::check_current_expanded_terms(matched.len())?;
                    for term_str in matched.into_iter().take(MAX_EXPANDED_TERMS_PER_TOKEN) {
                        let q: Box<dyn Query> = Box::new(TermQuery::new(
                            Term::from_field_text(field, &term_str),
                            IndexRecordOption::WithFreqs,
                        ));
                        clauses.push((Occur::Should, q));
                    }
                }
                if clauses.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(Box::new(BooleanQuery::new(clauses))))
                }
            }
            TextMatchMode::Fuzzy { distance } => {
                let dist = distance.min(2);
                if dist == 0 {
                    return self.build_field_text_query(
                        searcher,
                        field,
                        field_prefix,
                        tokens,
                        TextMatchMode::Standard,
                    );
                }
                let breaker_limit = crate::runtime::current_guardrails()
                    .map(|g| g.limits().max_expanded_terms)
                    .unwrap_or(0);
                let probe_limit = if breaker_limit > 0 {
                    breaker_limit.saturating_add(1)
                } else {
                    MAX_EXPANDED_TERMS_PER_TOKEN
                };
                if let Some(p) = field_prefix {
                    // Expand fuzzy terms strictly inside this attribute's prefix namespace so
                    // edits can NEVER leak into a different attribute name.
                    let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::new();
                    for tok in tokens {
                        let matched = expand_fuzzy_prefixed_terms(
                            searcher,
                            field,
                            p,
                            tok,
                            dist as usize,
                            probe_limit,
                            self.engine_id,
                        )?;
                        crate::runtime::check_current_expanded_terms(matched.len())?;
                        for (full_term, d) in matched.into_iter().take(MAX_EXPANDED_TERMS_PER_TOKEN)
                        {
                            let base: Box<dyn Query> = Box::new(TermQuery::new(
                                Term::from_field_text(field, &full_term),
                                IndexRecordOption::WithFreqs,
                            ));
                            let q: Box<dyn Query> = if d == 0 {
                                base
                            } else {
                                Box::new(BoostQuery::new(base, 1.0 / (1.0 + d as f32)))
                            };
                            clauses.push((Occur::Should, q));
                        }
                    }
                    if clauses.is_empty() {
                        Ok(None)
                    } else {
                        Ok(Some(Box::new(BooleanQuery::new(clauses))))
                    }
                } else {
                    if breaker_limit > 0 {
                        for tok in tokens {
                            let matched = expand_fuzzy_prefixed_terms(
                                searcher,
                                field,
                                "",
                                tok,
                                dist as usize,
                                probe_limit,
                                self.engine_id,
                            )?;
                            crate::runtime::check_current_expanded_terms(matched.len())?;
                        }
                    }
                    let clauses: Vec<(Occur, Box<dyn Query>)> = tokens
                        .iter()
                        .map(|tok| {
                            let q: Box<dyn Query> = Box::new(FuzzyTermQuery::new(
                                Term::from_field_text(field, tok),
                                dist,
                                true,
                            ));
                            (Occur::Should, q)
                        })
                        .collect();
                    Ok(Some(Box::new(BooleanQuery::new(clauses))))
                }
            }
        }
    }
}

impl FullTextReader for TantivyReader {
    fn tokenizer_id(&self) -> Option<&str> {
        Some(&self.tokenizer_id)
    }

    fn engine_id(&self) -> &'static str {
        self.engine_id
    }

    fn supports_body_summary(&self, tokenizer_id: &str) -> bool {
        if self.engine_id != TantivyPackaging::SingleFileSplitV2.engine_id()
            || !self.verified_tokenizer
            || self.tokenizer_id != tokenizer_id
        {
            return false;
        }
        let searcher = self.reader.searcher();
        let schema = searcher.schema();
        // Kallima pre-tokenizes body text. Tantivy must preserve those tokens.
        self.has_body_postings_schema(schema)
            && matches!(schema.get_field_entry(self.fields.body).field_type(),
                tantivy::schema::FieldType::Str(opts)
                    if opts.get_indexing_options().is_some_and(|i| i.tokenizer() == TOKENIZER_NAME))
    }

    fn body_postings(
        &self,
        tokens: &[String],
        phrase_slop: Option<u32>,
        emit: &mut crate::index::spi::BodyPostingVisitor<'_>,
    ) -> Result<()> {
        self.visit_body(tokens, phrase_slop, emit)
    }

    fn search_bm25(
        &self,
        query: &str,
        filter: Option<&Filter>,
        now_ms: i64,
        top_k: usize,
    ) -> Result<Vec<TextHit>> {
        self.search_bm25_with_options(query, &FullTextOptions::default(), filter, now_ms, top_k)
    }

    fn search_bm25_with_options(
        &self,
        query: &str,
        options: &FullTextOptions,
        filter: Option<&Filter>,
        now_ms: i64,
        top_k: usize,
    ) -> Result<Vec<TextHit>> {
        if let Some(f) = filter {
            f.validate()?;
        }
        if top_k == 0 {
            return Ok(Vec::new());
        }
        let tokens = tokenize_with(&self.tokenizer_id, query);
        if tokens.is_empty() {
            return Ok(Vec::new());
        }

        let text_weight = options.field_boosts.get("text").copied().unwrap_or(1.0);
        let has_attr_boost = self.fields.attr_body.is_some()
            && options
                .field_boosts
                .iter()
                .any(|(name, &boost)| name != "text" && boost > 0.0);
        use super::sparse_terms::Lookup;
        let shared = self.reader.searcher();
        let projected = match &self.range_fetcher {
            Some(fetcher)
                if self.large_terms
                    && text_weight > 0.0
                    && matches!(
                        options.mode,
                        TextMatchMode::Standard | TextMatchMode::Phrase { .. }
                    ) =>
            {
                super::sparse_terms::open(
                    &shared,
                    self.fields.body,
                    fetcher,
                    &tokens,
                    !has_attr_boost,
                )?
            }
            _ => Lookup::Full,
        };
        let (searcher, skip_body) = match &projected {
            Lookup::Full => (shared, false),
            Lookup::Empty => return Ok(Vec::new()),
            Lookup::BodyEmpty => (shared, true),
            Lookup::Projected { searcher, .. } => (searcher.clone(), false),
        };
        let mut field_clauses: Vec<(Occur, Box<dyn Query>)> = Vec::new();

        if text_weight > 0.0 && !skip_body {
            if let Some(q) = self.build_field_text_query(
                &searcher,
                self.fields.body,
                None,
                &tokens,
                options.mode,
            )? {
                let weighted: Box<dyn Query> = if (text_weight - 1.0).abs() > f32::EPSILON {
                    Box::new(BoostQuery::new(q, text_weight))
                } else {
                    q
                };
                field_clauses.push((Occur::Should, weighted));
            }
        }

        if let Some(attr_field) = self.fields.attr_body {
            for (field_name, &boost) in &options.field_boosts {
                if field_name == "text" || boost <= 0.0 {
                    continue;
                }
                let prefix = attr_field_prefix(field_name);
                if let Some(q) = self.build_field_text_query(
                    &searcher,
                    attr_field,
                    Some(&prefix),
                    &tokens,
                    options.mode,
                )? {
                    let weighted: Box<dyn Query> = if (boost - 1.0).abs() > f32::EPSILON {
                        Box::new(BoostQuery::new(q, boost))
                    } else {
                        q
                    };
                    field_clauses.push((Occur::Should, weighted));
                }
            }
        }

        if field_clauses.is_empty() {
            return Ok(Vec::new());
        }

        let text_q: Box<dyn Query> = if field_clauses.len() == 1 {
            match field_clauses.pop() {
                Some((_, q)) => q,
                None => return Ok(Vec::new()),
            }
        } else {
            Box::new(BooleanQuery::new(field_clauses))
        };

        let gate_q = self.build_ttl_and_filter_query(&searcher, filter, now_ms)?;
        let batch = Batch::new(self.range_fetcher.as_ref());
        if let Some(batch) = &batch {
            batch.postings(&searcher, text_q.as_ref())?;
        }
        let full_q = BooleanQuery::new(vec![(Occur::Must, text_q), (Occur::Must, gate_q)]);

        let search = || searcher.search(&full_q, &TopDocs::with_limit(top_k));
        let top_docs = match batch {
            Some(batch) => {
                let result = batch.replay(search);
                crate::runtime::check_current_interrupt_now()?;
                result
            }
            None => search(),
        }
        .map_err(|e| KallimaError::Backend {
            engine: self.engine_id,
            message: e.to_string(),
        })?;

        if let Some(column) = &self.cached_ids {
            if let Some(hits) = ranked_ids(column, &top_docs)? {
                return Ok(hits);
            }
        }
        let mut hits = Vec::with_capacity(top_docs.len());
        let mut emit = |score, doc: TantivyDocument| {
            if let Some(id) = doc.get_first(self.fields.doc_id).and_then(|v| v.as_str()) {
                hits.push(TextHit {
                    doc_id: id.to_string(),
                    score,
                });
            }
        };
        if let Some(fetcher) = &self.range_fetcher {
            Batch::documents(fetcher, &searcher, &top_docs, emit)?;
        } else {
            for (score, doc_addr) in top_docs {
                let doc = searcher.doc(doc_addr).map_err(|e| KallimaError::Backend {
                    engine: self.engine_id,
                    message: e.to_string(),
                })?;
                emit(score, doc);
            }
        }
        Ok(hits)
    }

    fn evaluate_filter(&self, filter: Option<&Filter>, now_ms: i64) -> Result<DocFilterSet> {
        let searcher = self.reader.searcher();
        let gate_q = self.build_ttl_and_filter_query(&searcher, filter, now_ms)?;
        let doc_addrs =
            searcher
                .search(&*gate_q, &DocSetCollector)
                .map_err(|e| KallimaError::Backend {
                    engine: self.engine_id,
                    message: e.to_string(),
                })?;

        if let Some(column) = &self.cached_ids {
            if let Some(allow) = filter_ids(column, &doc_addrs)? {
                return Ok(DocFilterSet::Allow(allow));
            }
        }
        let mut allow = HashSet::with_capacity(doc_addrs.len());
        for addr in doc_addrs {
            let doc: TantivyDocument = searcher.doc(addr).map_err(|e| KallimaError::Backend {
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

// ord_to_str replays a prefix-compressed block from its first key.
// Point reads are cheap for a few hits. For larger sets, scan the
// resident dictionary once in ordinal order.
const FAST_ID_POINT_LIMIT: usize = 8;

// Only return complete results. A missing value or insufficient scratch space
// selects the original batched store lookup for the entire ranked set.
fn ranked_ids(
    column: &tantivy::columnar::StrColumn,
    top: &[(f32, DocAddress)],
) -> Result<Option<Vec<TextHit>>> {
    use crate::runtime::{check_current_interrupt, reserve_current_query_memory};

    let mut pending = Vec::new();
    let _scratch = if top.len() > FAST_ID_POINT_LIMIT {
        let bytes = top
            .len()
            .saturating_mul(std::mem::size_of::<(u64, usize)>());
        let Ok(guard) = reserve_current_query_memory(bytes as u64) else {
            return Ok(None);
        };
        pending.reserve_exact(top.len());
        Some(guard)
    } else {
        None
    };
    let mut hits = Vec::with_capacity(top.len());
    for (rank, &(score, addr)) in top.iter().enumerate() {
        check_current_interrupt(rank)?;
        // Document numbers can differ from input rows and dictionary
        // ordinals after a merge. Resolve each through the segment column.
        if addr.segment_ord != 0 || addr.doc_id >= column.num_rows() {
            return Ok(None);
        }
        let Some(ord) = column.ords().first(addr.doc_id) else {
            return Ok(None);
        };
        if ord >= column.num_terms() as u64 {
            return Ok(None);
        }
        let mut doc_id = String::new();
        if top.len() > FAST_ID_POINT_LIMIT {
            pending.push((ord, rank));
        } else if !matches!(column.ord_to_str(ord, &mut doc_id), Ok(true)) {
            return Ok(None);
        }
        hits.push(TextHit { doc_id, score });
    }
    if !pending.is_empty() {
        pending.sort_unstable();
        let Ok(mut keys) = column.dictionary().stream() else {
            return Ok(None);
        };
        let mut ranks = pending.into_iter().peekable();
        while ranks.peek().is_some() {
            if !keys.advance() {
                return Ok(None);
            }
            let ord = keys.term_ord();
            check_current_interrupt(ord as usize)?;
            while let Some((_, rank)) = ranks.next_if(|&(wanted, _)| wanted == ord) {
                let Ok(id) = std::str::from_utf8(keys.key()) else {
                    return Ok(None);
                };
                hits[rank].doc_id.push_str(id);
            }
        }
    }
    Ok(Some(hits))
}

fn filter_ids(
    column: &tantivy::columnar::StrColumn,
    addrs: &HashSet<DocAddress>,
) -> Result<Option<HashSet<String>>> {
    use crate::runtime::{check_current_interrupt, reserve_current_query_memory};

    if addrs.is_empty() {
        return Ok(Some(HashSet::new()));
    }
    let scan = addrs.len() > FAST_ID_POINT_LIMIT;
    let mut pending = Vec::new();
    let _scratch = if scan {
        let bytes = addrs.len().saturating_mul(std::mem::size_of::<u64>());
        let Ok(guard) = reserve_current_query_memory(bytes as u64) else {
            return Ok(None);
        };
        pending.reserve_exact(addrs.len());
        Some(guard)
    } else {
        None
    };
    let mut allow = HashSet::with_capacity(addrs.len());
    for (idx, &addr) in addrs.iter().enumerate() {
        check_current_interrupt(idx)?;
        if addr.segment_ord != 0 || addr.doc_id >= column.num_rows() {
            return Ok(None);
        }
        let Some(ord) = column.ords().first(addr.doc_id) else {
            return Ok(None);
        };
        if ord >= column.num_terms() as u64 {
            return Ok(None);
        }
        if scan {
            pending.push(ord);
        } else {
            let mut doc_id = String::new();
            if !matches!(column.ord_to_str(ord, &mut doc_id), Ok(true)) {
                return Ok(None);
            }
            allow.insert(doc_id);
        }
    }
    if scan {
        pending.sort_unstable();
        pending.dedup();
        let Ok(mut keys) = column.dictionary().stream() else {
            return Ok(None);
        };
        let mut wanted = pending.into_iter().peekable();
        while wanted.peek().is_some() {
            if !keys.advance() {
                return Ok(None);
            }
            let ord = keys.term_ord();
            check_current_interrupt(ord as usize)?;
            if wanted.next_if_eq(&ord).is_some() {
                let Ok(id) = std::str::from_utf8(keys.key()) else {
                    return Ok(None);
                };
                allow.insert(id.to_string());
            }
        }
    }
    Ok(Some(allow))
}

/// Computes the lexicographical exclusive upper bound for all byte strings starting with `prefix`.
fn next_prefix_bytes(prefix: &[u8]) -> Option<Vec<u8>> {
    let mut out = prefix.to_vec();
    while let Some(last) = out.pop() {
        if last < 0xFF {
            out.push(last + 1);
            return Some(out);
        }
    }
    None
}

fn expand_prefix_terms(
    searcher: &Searcher,
    field: Field,
    prefix: &[u8],
    limit: usize,
    engine_id: &'static str,
) -> Result<Vec<String>> {
    let upper = next_prefix_bytes(prefix);
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<String> = Vec::new();
    for seg_reader in searcher.segment_readers() {
        let inv = seg_reader
            .inverted_index(field)
            .map_err(|e| KallimaError::Backend {
                engine: engine_id,
                message: e.to_string(),
            })?;
        let mut range = inv.terms().range().ge(prefix);
        if let Some(ref hi) = upper {
            range = range.lt(hi.as_slice());
        }
        let mut stream = range.into_stream().map_err(|e| KallimaError::Backend {
            engine: engine_id,
            message: e.to_string(),
        })?;
        while stream.advance() {
            if let Ok(s) = std::str::from_utf8(stream.key()) {
                if seen.insert(s.to_string()) {
                    out.push(s.to_string());
                    if out.len() >= limit {
                        return Ok(out);
                    }
                }
            }
        }
    }
    Ok(out)
}

fn expand_fuzzy_prefixed_terms(
    searcher: &Searcher,
    field: Field,
    field_prefix: &str,
    query_tok: &str,
    max_dist: usize,
    limit: usize,
    engine_id: &'static str,
) -> Result<Vec<(String, usize)>> {
    let prefix_bytes = field_prefix.as_bytes();
    let upper = next_prefix_bytes(prefix_bytes);
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<(String, usize)> = Vec::new();
    for seg_reader in searcher.segment_readers() {
        let inv = seg_reader
            .inverted_index(field)
            .map_err(|e| KallimaError::Backend {
                engine: engine_id,
                message: e.to_string(),
            })?;
        let mut range = inv.terms().range().ge(prefix_bytes);
        if let Some(ref hi) = upper {
            range = range.lt(hi.as_slice());
        }
        let mut stream = range.into_stream().map_err(|e| KallimaError::Backend {
            engine: engine_id,
            message: e.to_string(),
        })?;
        while stream.advance() {
            if let Ok(full_s) = std::str::from_utf8(stream.key()) {
                if let Some(stripped) = full_s.strip_prefix(field_prefix) {
                    if let Some(d) = damerau_levenshtein_bounded(stripped, query_tok, max_dist) {
                        if seen.insert(full_s.to_string()) {
                            out.push((full_s.to_string(), d));
                            if out.len() >= limit {
                                return Ok(out);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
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

fn json_str_prefix_bounds(attrs_field: Field, key: &str, prefix: &str) -> (Term, Option<Term>) {
    let mut lo = Term::from_field_bytes(attrs_field, &[]);
    lo.clear_with_type(tantivy::schema::Type::Json);
    lo.append_path(key.as_bytes());
    lo.add_json_path_separator();
    lo.set_json_path_end();
    lo.append_bytes(&[tantivy::schema::Type::Str.to_code()]);
    lo.append_bytes(prefix.as_bytes());

    let mut suffix = Vec::with_capacity(1 + prefix.len());
    suffix.push(tantivy::schema::Type::Str.to_code());
    suffix.extend_from_slice(prefix.as_bytes());
    let hi = next_prefix_bytes(&suffix).map(|next_suf| {
        let mut t = Term::from_field_bytes(attrs_field, &[]);
        t.clear_with_type(tantivy::schema::Type::Json);
        t.append_path(key.as_bytes());
        t.add_json_path_separator();
        t.set_json_path_end();
        t.append_bytes(&next_suf);
        t
    });
    (lo, hi)
}

fn json_str_prefix_range_query(attrs_field: Field, key: &str, prefix: &str) -> Box<dyn Query> {
    let (lo, hi) = json_str_prefix_bounds(attrs_field, key, prefix);
    let lo_b = Bound::Included(lo);
    let hi_b = match hi {
        Some(t) => Bound::Excluded(t),
        None => Bound::Unbounded,
    };
    Box::new(RangeQuery::new_term_bounds(
        "attrs".to_string(),
        tantivy::schema::Type::Json,
        &lo_b,
        &hi_b,
    ))
}

fn json_regex_query(
    attrs_field: Field,
    field: &str,
    pattern: &str,
    searcher: &Searcher,
    engine_id: &'static str,
) -> Result<Box<dyn Query>> {
    let re = compile_cached_regex(pattern)?;
    let list_key = list_elem_key(field);
    let mut matched_terms: Vec<Term> = Vec::new();

    for (key, is_list) in [(field, false), (list_key.as_str(), true)] {
        let (lo_term, hi_term) = json_str_prefix_bounds(attrs_field, key, "");
        let lo_bytes = lo_term.serialized_value_bytes();
        let hi_bytes = hi_term.as_ref().map(|t| t.serialized_value_bytes());
        for seg_reader in searcher.segment_readers() {
            let inv =
                seg_reader
                    .inverted_index(attrs_field)
                    .map_err(|e| KallimaError::Backend {
                        engine: engine_id,
                        message: e.to_string(),
                    })?;
            let mut range = inv.terms().range().ge(lo_bytes);
            if let Some(hi) = hi_bytes {
                range = range.lt(hi);
            }
            let mut stream = range.into_stream().map_err(|e| KallimaError::Backend {
                engine: engine_id,
                message: e.to_string(),
            })?;
            while stream.advance() {
                if let Some(val_bytes) = stream.key().strip_prefix(lo_bytes) {
                    if let Ok(val_str) = std::str::from_utf8(val_bytes) {
                        if re.is_match(val_str) {
                            let t = if is_list {
                                list_elem_term(attrs_field, field, val_str)
                            } else {
                                json_term(
                                    attrs_field,
                                    field,
                                    &AttrValue::String(val_str.to_string()),
                                )
                            };
                            matched_terms.push(t);
                        }
                    }
                }
            }
        }
    }

    if matched_terms.is_empty() {
        Ok(Box::new(BooleanQuery::new(Vec::new())))
    } else {
        Ok(Box::new(TermSetQuery::new(matched_terms)))
    }
}

fn filter_to_tantivy_query(
    filter: &Filter,
    attrs_field: Field,
    searcher: &Searcher,
    engine_id: &'static str,
) -> Result<Box<dyn Query>> {
    match filter {
        Filter::Eq { field, value } => {
            let term = json_term(attrs_field, field, value);
            Ok(Box::new(TermQuery::new(term, IndexRecordOption::Basic)))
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
                searcher,
                engine_id,
            )?;
            Ok(Box::new(BooleanQuery::new(vec![
                (Occur::Must, pres_q),
                (Occur::MustNot, eq_q),
            ])))
        }
        Filter::Gt { field, value } => Ok(range_query_json(
            attrs_field,
            field,
            Bound::Excluded(value),
            Bound::Unbounded,
        )),
        Filter::Gte { field, value } => Ok(range_query_json(
            attrs_field,
            field,
            Bound::Included(value),
            Bound::Unbounded,
        )),
        Filter::Lt { field, value } => Ok(range_query_json(
            attrs_field,
            field,
            Bound::Unbounded,
            Bound::Excluded(value),
        )),
        Filter::Lte { field, value } => Ok(range_query_json(
            attrs_field,
            field,
            Bound::Unbounded,
            Bound::Included(value),
        )),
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
            Ok(Box::new(BooleanQuery::new(clauses)))
        }
        Filter::Exists { field } => {
            let term = json_term(attrs_field, &present_key(field), &AttrValue::Bool(true));
            Ok(Box::new(TermQuery::new(term, IndexRecordOption::Basic)))
        }
        Filter::IsNull { field } => {
            let pres_term = json_term(attrs_field, &present_key(field), &AttrValue::Bool(true));
            let pres_q: Box<dyn Query> =
                Box::new(TermQuery::new(pres_term, IndexRecordOption::Basic));
            Ok(Box::new(BooleanQuery::new(vec![
                (Occur::Must, Box::new(AllQuery)),
                (Occur::MustNot, pres_q),
            ])))
        }
        Filter::Prefix { field, prefix } => {
            let scalar_q = json_str_prefix_range_query(attrs_field, field, prefix);
            let list_q = json_str_prefix_range_query(attrs_field, &list_elem_key(field), prefix);
            Ok(Box::new(BooleanQuery::new(vec![
                (Occur::Should, scalar_q),
                (Occur::Should, list_q),
            ])))
        }
        Filter::Regex { field, pattern } => {
            json_regex_query(attrs_field, field, pattern, searcher, engine_id)
        }
        Filter::Contains { field, value } => {
            let term = list_elem_term(attrs_field, field, value);
            Ok(Box::new(TermQuery::new(term, IndexRecordOption::Basic)))
        }
        Filter::ContainsAny { field, values } => {
            if values.is_empty() {
                return Ok(Box::new(BooleanQuery::new(Vec::new())));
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
            Ok(Box::new(BooleanQuery::new(clauses)))
        }
        Filter::ContainsAll { field, values } => {
            if values.is_empty() {
                return Ok(Box::new(BooleanQuery::new(Vec::new())));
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
            Ok(Box::new(BooleanQuery::new(clauses)))
        }
        Filter::And(clauses) => {
            let mut sub = Vec::with_capacity(clauses.len());
            for c in clauses {
                sub.push((
                    Occur::Must,
                    filter_to_tantivy_query(c, attrs_field, searcher, engine_id)?,
                ));
            }
            Ok(Box::new(BooleanQuery::new(sub)))
        }
        Filter::Or(clauses) => {
            let mut sub = Vec::with_capacity(clauses.len());
            for c in clauses {
                sub.push((
                    Occur::Should,
                    filter_to_tantivy_query(c, attrs_field, searcher, engine_id)?,
                ));
            }
            Ok(Box::new(BooleanQuery::new(sub)))
        }
        Filter::Not(inner) => Ok(Box::new(BooleanQuery::new(vec![
            (Occur::Must, Box::new(AllQuery)),
            (
                Occur::MustNot,
                filter_to_tantivy_query(inner, attrs_field, searcher, engine_id)?,
            ),
        ]))),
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
    // Keep an open end inside this field and type. For strings the full term prefix
    // and its exclusive successor bound all UTF-8 values, including the empty string.
    let (min_bound, max_bound) = match sample {
        Some(AttrValue::String(_)) => {
            let (lo, hi) = json_str_prefix_bounds(attrs_field, field, "");
            (
                Bound::Included(lo),
                hi.map_or(Bound::Unbounded, Bound::Excluded),
            )
        }
        Some(AttrValue::I64(_)) => (
            Bound::Included(json_term(attrs_field, field, &AttrValue::I64(i64::MIN))),
            Bound::Included(json_term(attrs_field, field, &AttrValue::I64(i64::MAX))),
        ),
        Some(AttrValue::F64(_)) => (
            Bound::Included(json_term(
                attrs_field,
                field,
                &AttrValue::F64(f64::NEG_INFINITY),
            )),
            Bound::Included(json_term(
                attrs_field,
                field,
                &AttrValue::F64(f64::INFINITY),
            )),
        ),
        _ => return Box::new(BooleanQuery::new(Vec::new())),
    };
    let bound = |value, default| match value {
        Bound::Included(v) => Bound::Included(json_term(attrs_field, field, v)),
        Bound::Excluded(v) => Bound::Excluded(json_term(attrs_field, field, v)),
        Bound::Unbounded => default,
    };
    let lo = bound(lower, min_bound);
    let hi = bound(upper, max_bound);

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

fn pack_dir_tar_zst(src_dir: &Path, out: impl Write) -> Result<()> {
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

fn pack_dir_split_file(src_dir: &Path, out: impl Write) -> Result<()> {
    let mut w = BufWriter::with_capacity(64 * 1024, out);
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
    ksp2_tokenizer: Option<String>,
}

impl SplitDirectory {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: Split files are immutable once created.
        let mmap = unsafe { Mmap::map(&file)? };
        let (raw_entries, footer_start, ksp2_tokenizer) = if mmap.len()
            >= super::tantivy_hotcache::KSP2_TRAILER_LEN
            && &mmap[mmap.len() - 4..] == super::tantivy_hotcache::KSP2_MAGIC
        {
            let (footer, fstart) =
                super::tantivy_hotcache::parse_ksp2_footer_from_file_bytes(&mmap)?;
            let tokenizer = (!footer.tokenizer_id.is_empty()).then_some(footer.tokenizer_id);
            (footer.entries, fstart, tokenizer)
        } else if mmap.len() >= 12 && &mmap[mmap.len() - 4..] == SPLIT_MAGIC {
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
                return Err(KallimaError::CorruptArtifact(
                    "invalid KSPL footer len".into(),
                ));
            }
            let footer_start = mmap.len() - 12 - footer_len;
            let footer: SplitFooter =
                serde_json::from_slice(&mmap[footer_start..footer_start + footer_len])
                    .map_err(|e| KallimaError::CorruptArtifact(e.to_string()))?;
            (footer.entries, footer_start, None)
        } else {
            return Err(KallimaError::CorruptArtifact(
                "invalid KSPL/KSP2 split file".into(),
            ));
        };
        let mut entries = HashMap::with_capacity(raw_entries.len());
        for (k, (off, len)) in raw_entries {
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
            ksp2_tokenizer,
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
    fn read_bytes(
        &self,
        range: std::ops::Range<usize>,
    ) -> std::io::Result<tantivy::directory::OwnedBytes> {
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
    fn get_file_handle(
        &self,
        path: &Path,
    ) -> std::result::Result<Arc<dyn FileHandle>, OpenReadError> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::ManualClock;
    use crate::config::QueryGuardrailsConfig;
    use crate::runtime::context::SyncExecContextGuard;
    use crate::runtime::{ExecutionContext, QueryGuardrailTracker};
    use tantivy::columnar::{ColumnarReader, ColumnarWriter, StrColumn};

    #[test]
    fn ordered_preparation_respects_writer_floor_and_native_ties() -> Result<()> {
        let mut budget = BuildBudget {
            writer_memory_bytes: 1,
            num_threads: 4,
        };
        assert_eq!(writer_layout(budget), (MIN_ARENA, 1, 0));
        budget.writer_memory_bytes = 32 << 20;
        let (arena, lanes, staging) = writer_layout(budget);
        assert_eq!(arena + staging, budget.writer_memory_bytes);
        assert_eq!(lanes, 3);
        assert!(arena >= MIN_ARENA);
        let dir = tempfile::tempdir()?;
        let backend = TantivyBackend::new(TantivyPackaging::SingleFileSplitV2);
        let build = |threads| -> Result<Vec<TextHit>> {
            let path = dir.path().join(format!("index-{threads}"));
            let mut docs = (0..PREP_ROWS + 64).map(|i| {
                Ok(Document {
                    id: format!("doc-{i:05}"),
                    text: Some("alpha beta".into()),
                    attributes: BTreeMap::from([(
                        "title".into(),
                        AttrValue::String("title".into()),
                    )]),
                    ..Default::default()
                })
            });
            let built = backend.build_streaming_with_tokenizer(
                PREP_ROWS + 64,
                &mut docs,
                &path,
                &BuildBudget {
                    num_threads: threads,
                    ..budget
                },
                DEFAULT_TOKENIZER_ID,
            )?;
            assert_eq!(built.doc_count, PREP_ROWS + 64);
            backend
                .open(&path)?
                .search_bm25("alpha", None, 0, PREP_ROWS + 64)
        };
        let serial = build(1)?;
        assert_eq!(serial.len(), PREP_ROWS + 64);
        assert_eq!(build(4)?, serial);

        let failed = dir.path().join("failed.idx");
        let tmp = failed.with_extension("tantivy_build_tmp");
        let mut bad = std::iter::once(Err(KallimaError::Storage("injected stream failure".into())));
        assert!(backend
            .build_streaming_with_tokenizer(1, &mut bad, &failed, &budget, DEFAULT_TOKENIZER_ID)
            .is_err());
        assert!(!tmp.exists());
        let ctx = ExecutionContext::new(Arc::new(ManualClock::new(0)));
        ctx.cancel_token.cancel();
        let _guard = SyncExecContextGuard::enter(Some(ctx));
        assert!(matches!(
            backend.build(&[], &failed, &budget),
            Err(KallimaError::Cancelled(_))
        ));
        assert!(!tmp.exists());
        Ok(())
    }

    #[test]
    fn interrupted_stream_and_pack_failure_release_build_directory() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let output = dir.path().join("out.idx");
        let scratch = output.with_extension("tantivy_build_tmp");
        let backend = TantivyBackend::new(TantivyPackaging::SingleFileSplitV2);
        let budget = BuildBudget {
            writer_memory_bytes: 32 << 20,
            num_threads: 4,
        };
        let doc = |i: usize| Document {
            id: format!("d{i}"),
            text: Some("alpha beta".into()),
            ..Default::default()
        };
        {
            let ctx = ExecutionContext::new(Arc::new(ManualClock::new(0)));
            let _guard = SyncExecContextGuard::enter(Some(ctx.clone()));
            let mut docs = (0..PREP_ROWS + 2).map(|i| {
                if i == PREP_ROWS + 1 {
                    ctx.cancel_token.cancel();
                }
                Ok(doc(i))
            });
            let result = backend.build_streaming_with_tokenizer(
                PREP_ROWS + 2,
                &mut docs,
                &output,
                &budget,
                DEFAULT_TOKENIZER_ID,
            );
            assert!(matches!(result, Err(KallimaError::Cancelled(_))));
            assert!(!scratch.exists() && !output.exists());
        }
        // Refuse the final file after the temporary Tantivy writer succeeded.
        fs::create_dir(&output)?;
        assert!(backend.build(&[doc(0)], &output, &budget).is_err());
        assert!(!scratch.exists() && output.is_dir());
        fs::remove_dir(&output)?;
        let built = backend.build(&[doc(0)], &output, &budget)?;
        assert_eq!(built.doc_count, 1);
        assert!(!scratch.exists());
        Ok(())
    }

    #[test]
    fn resident_ids_preserve_rank_and_fall_back_as_a_unit() -> Result<()> {
        let ids = ["z", "蓝", "a", "z", "🦋", "b", "f", "d", "e"];
        let mut writer = ColumnarWriter::default();
        for (row, id) in ids.iter().enumerate() {
            writer.record_str(row as u32, "doc_id", id);
        }
        let mut data = Vec::new();
        writer.serialize(ids.len() as u32, None, &mut data)?;
        let reader = ColumnarReader::open(data)?;
        let raw = reader.read_columns("doc_id")?[0].open()?;
        let column = Option::<StrColumn>::from(raw).unwrap();
        let mut top: Vec<_> = (0..ids.len() as u32)
            .rev()
            .map(|row| (row as f32, DocAddress::new(0, row)))
            .collect();
        for n in [1, 8, 9] {
            let hits = ranked_ids(&column, &top[..n])?.unwrap();
            assert_eq!(hits.len(), n);
            for (hit, (score, addr)) in hits.iter().zip(&top) {
                assert_eq!(hit.score, *score);
                assert_eq!(hit.doc_id, ids[addr.doc_id as usize]);
            }
            let addr_set: HashSet<_> = top[..n].iter().map(|&(_, addr)| addr).collect();
            let expected_set: HashSet<String> = addr_set
                .iter()
                .map(|addr| ids[addr.doc_id as usize].to_string())
                .collect();
            assert_eq!(filter_ids(&column, &addr_set)?.unwrap(), expected_set);
        }
        assert!(filter_ids(&column, &HashSet::new())?.unwrap().is_empty());
        top[8].1 = DocAddress::new(0, 99);
        assert!(ranked_ids(&column, &top)?.is_none());
        let bad_set: HashSet<_> = top.iter().map(|&(_, addr)| addr).collect();
        assert!(filter_ids(&column, &bad_set)?.is_none());
        top[8].1 = DocAddress::new(0, 0);
        let full_set: HashSet<_> = (0..ids.len() as u32)
            .map(|row| DocAddress::new(0, row))
            .collect();
        let one_set: HashSet<_> = [DocAddress::new(0, 0)].into_iter().collect();
        let tracker = QueryGuardrailTracker::new(
            QueryGuardrailsConfig {
                max_memory_per_query: 1,
                ..Default::default()
            },
            None,
        );
        let ctx = ExecutionContext::builder(Arc::new(ManualClock::new(1)))
            .guardrails(Some(tracker.clone()))
            .build();
        let _guard = SyncExecContextGuard::enter(Some(ctx));
        assert!(ranked_ids(&column, &top)?.is_none());
        assert!(ranked_ids(&column, &top[..1])?.is_some());
        assert!(filter_ids(&column, &full_set)?.is_none());
        assert!(filter_ids(&column, &one_set)?.is_some());
        assert_eq!(tracker.usage().memory_bytes, 0);
        Ok(())
    }
}
