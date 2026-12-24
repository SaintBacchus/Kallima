use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::Mutex;

use rusqlite::functions::FunctionFlags;
use rusqlite::types::Value as SqlValue;
use rusqlite::{params_from_iter, Connection, OpenFlags};

use crate::error::{KallimaError, Result};
use crate::index::fulltext::scorer::{score_docs_bm25_with_options_checked, FieldTokenizedDoc};
use crate::index::spi::{
    BuildBudget, DocFilterSet, FullTextBackend, FullTextReader, IndexArtifact,
};
use crate::types::{
    compile_cached_regex, tokenize_with, AttrValue, Document, Filter, FullTextOptions, TextHit,
    TextMatchMode, DEFAULT_TOKENIZER_ID,
};

const ENGINE_ID: &str = "sqlite-fts5-v1";

/// Single-file SQLite FTS5 + B-Tree scalar attribute backend.
/// Requires zero unpacking on cold open and has tiny per-namespace memory overhead.
pub struct SqliteFtsBackend;

impl SqliteFtsBackend {
    pub fn new() -> Self {
        Self
    }
}

impl Default for SqliteFtsBackend {
    fn default() -> Self {
        Self::new()
    }
}

fn map_err(e: rusqlite::Error) -> KallimaError {
    KallimaError::Backend {
        engine: ENGINE_ID,
        message: e.to_string(),
    }
}

impl FullTextBackend for SqliteFtsBackend {
    fn engine_id(&self) -> &'static str {
        ENGINE_ID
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
        _budget: &BuildBudget,
        tokenizer_id: &str,
    ) -> Result<IndexArtifact> {
        crate::types::validate_tokenizer_id(tokenizer_id)?;
        if let Some(parent) = output_path.parent() {
            fs::create_dir_all(parent)?;
        }
        if output_path.exists() {
            fs::remove_file(output_path)?;
        }

        let mut conn = Connection::open(output_path).map_err(map_err)?;
        conn.execute_batch(
            "
            PRAGMA journal_mode = OFF;
            PRAGMA synchronous = OFF;
            PRAGMA temp_store = MEMORY;
            PRAGMA page_size = 4096;

            CREATE TABLE kallima_meta (
                k TEXT PRIMARY KEY,
                v TEXT NOT NULL
            );

            CREATE TABLE docs (
                id INTEGER PRIMARY KEY,
                doc_id TEXT NOT NULL UNIQUE,
                expires_at_ms INTEGER NOT NULL
            );

            CREATE TABLE doc_attrs (
                doc_rowid INTEGER NOT NULL,
                field TEXT NOT NULL,
                is_list INTEGER NOT NULL DEFAULT 0,
                val_str TEXT,
                val_num REAL,
                val_bool INTEGER
            );

            CREATE VIRTUAL TABLE docs_fts USING fts5(
                body,
                tokenize='unicode61'
            );
            ",
        )
        .map_err(map_err)?;

        conn.execute(
            "INSERT INTO kallima_meta (k, v) VALUES ('tokenizer_id', ?1)",
            rusqlite::params![tokenizer_id],
        )
        .map_err(map_err)?;

        {
            let tx = conn.transaction().map_err(map_err)?;
            {
                let mut stmt_doc = tx
                    .prepare("INSERT INTO docs (id, doc_id, expires_at_ms) VALUES (?1, ?2, ?3)")
                    .map_err(map_err)?;
                let mut stmt_fts = tx
                    .prepare("INSERT INTO docs_fts (rowid, body) VALUES (?1, ?2)")
                    .map_err(map_err)?;
                let mut stmt_attr = tx
                    .prepare(
                        "INSERT INTO doc_attrs (doc_rowid, field, is_list, val_str, val_num, val_bool)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                    )
                    .map_err(map_err)?;

                for (idx, doc) in docs.iter().enumerate() {
                    let rowid = (idx + 1) as i64;
                    let exp = doc.expires_at_ms.unwrap_or(i64::MAX);
                    stmt_doc
                        .execute(rusqlite::params![rowid, &doc.id, exp])
                        .map_err(map_err)?;

                    if let Some(ref text) = doc.text {
                        let tokenized = tokenize_with(tokenizer_id, text).join(" ");
                        stmt_fts
                            .execute(rusqlite::params![rowid, &tokenized])
                            .map_err(map_err)?;
                    }

                    for (field, val) in &doc.attributes {
                        match val {
                            AttrValue::StringList(items) => {
                                let canonical = serde_json::to_string(items).unwrap_or_default();
                                stmt_attr
                                    .execute(rusqlite::params![
                                        rowid,
                                        field,
                                        2i64,
                                        Some(canonical.as_str()),
                                        Option::<f64>::None,
                                        Option::<i64>::None
                                    ])
                                    .map_err(map_err)?;
                                for item in items {
                                    stmt_attr
                                        .execute(rusqlite::params![
                                            rowid,
                                            field,
                                            1i64,
                                            Some(item.as_str()),
                                            Option::<f64>::None,
                                            Option::<i64>::None
                                        ])
                                        .map_err(map_err)?;
                                }
                            }
                            scalar => {
                                let (vs, vn, vb): (Option<&str>, Option<f64>, Option<i64>) =
                                    match scalar {
                                        AttrValue::String(s) => (Some(s.as_str()), None, None),
                                        AttrValue::I64(i) => (None, Some(*i as f64), None),
                                        AttrValue::F64(f) => (None, Some(*f), None),
                                        AttrValue::Bool(b) => {
                                            (None, None, Some(if *b { 1 } else { 0 }))
                                        }
                                        AttrValue::StringList(_) => (None, None, None),
                                    };
                                stmt_attr
                                    .execute(rusqlite::params![rowid, field, 0i64, vs, vn, vb])
                                    .map_err(map_err)?;
                            }
                        }
                    }
                }
            }
            tx.commit().map_err(map_err)?;
        }

        // Build indexes after bulk insert for speed and compactness.
        conn.execute_batch(
            "
            CREATE INDEX idx_docs_exp ON docs(expires_at_ms);
            CREATE INDEX idx_attr_str ON doc_attrs(field, is_list, val_str, doc_rowid) WHERE val_str IS NOT NULL;
            CREATE INDEX idx_attr_num ON doc_attrs(field, val_num, doc_rowid) WHERE val_num IS NOT NULL AND is_list = 0;
            CREATE INDEX idx_attr_bool ON doc_attrs(field, val_bool, doc_rowid) WHERE val_bool IS NOT NULL AND is_list = 0;
            CREATE INDEX idx_attr_doc_field ON doc_attrs(doc_rowid, field);
            INSERT INTO docs_fts(docs_fts) VALUES('optimize');
            ANALYZE;
            ",
        )
        .map_err(map_err)?;

        drop(conn);
        let size_bytes = fs::metadata(output_path)?.len();
        Ok(IndexArtifact {
            engine_id: ENGINE_ID.to_string(),
            path: output_path.to_path_buf(),
            size_bytes,
            doc_count: docs.len(),
        })
    }

    fn open(&self, artifact_path: &Path) -> Result<Box<dyn FullTextReader>> {
        self.open_with_tokenizer(artifact_path, DEFAULT_TOKENIZER_ID)
    }

    fn open_with_tokenizer(
        &self,
        artifact_path: &Path,
        tokenizer_id: &str,
    ) -> Result<Box<dyn FullTextReader>> {
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = Connection::open_with_flags(artifact_path, flags).map_err(map_err)?;
        conn.execute_batch(
            "
            PRAGMA query_only = ON;
            PRAGMA mmap_size = 67108864;
            PRAGMA cache_size = -2000;
            ",
        )
        .map_err(map_err)?;

        // Register Rust `regex::Regex` scalar function for 100% Filter::Regex parity.
        conn.create_scalar_function(
            "kallima_regexp",
            2,
            FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC,
            |ctx| {
                let pattern = ctx.get::<String>(0)?;
                let text = ctx.get::<String>(1)?;
                let matched = compile_cached_regex(&pattern)
                    .map(|re| re.is_match(&text))
                    .unwrap_or(false);
                Ok(if matched { 1i64 } else { 0i64 })
            },
        )
        .map_err(map_err)?;

        let stored_tok: Option<String> = conn
            .query_row(
                "SELECT v FROM kallima_meta WHERE k = 'tokenizer_id'",
                [],
                |row| row.get(0),
            )
            .ok();

        let tokenizer_id = stored_tok.unwrap_or_else(|| tokenizer_id.to_string());
        crate::types::validate_tokenizer_id(&tokenizer_id)?;
        Ok(Box::new(SqliteFtsReader {
            conn: Mutex::new(conn),
            tokenizer_id,
        }))
    }
}

pub struct SqliteFtsReader {
    conn: Mutex<Connection>,
    tokenizer_id: String,
}

impl FullTextReader for SqliteFtsReader {
    fn tokenizer_id(&self) -> Option<&str> {
        Some(&self.tokenizer_id)
    }

    fn engine_id(&self) -> &'static str {
        ENGINE_ID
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

        // Fast native SQLite FTS5 paths when no multi-field boosts are active.
        if options.field_boosts.is_empty() {
            let native_fts_expr = match options.mode {
                TextMatchMode::Standard => Some(
                    tokens
                        .iter()
                        .map(|t| format!("\"{}\"", t.replace('"', "\"\"")))
                        .collect::<Vec<_>>()
                        .join(" OR "),
                ),
                TextMatchMode::Phrase { slop: 0 } => Some(format!(
                    "\"{}\"",
                    tokens
                        .iter()
                        .map(|t| t.replace('"', "\"\""))
                        .collect::<Vec<_>>()
                        .join(" ")
                )),
                TextMatchMode::Prefix => Some(
                    tokens
                        .iter()
                        .map(|t| format!("\"{}\"*", t.replace('"', "\"\"")))
                        .collect::<Vec<_>>()
                        .join(" OR "),
                ),
                _ => None,
            };

            if let Some(fts_expr) = native_fts_expr {
                let mut params: Vec<SqlValue> =
                    vec![SqlValue::Text(fts_expr), SqlValue::Integer(now_ms)];
                let mut sql = String::from(
                    "SELECT d.doc_id, -bm25(docs_fts) AS score
                     FROM docs_fts
                     JOIN docs d ON d.id = docs_fts.rowid
                     WHERE docs_fts MATCH ?1 AND d.expires_at_ms > ?2",
                );
                if let Some(f) = filter {
                    sql.push_str(" AND (");
                    build_filter_sql(f, &mut sql, &mut params);
                    sql.push(')');
                }
                sql.push_str(" ORDER BY score DESC LIMIT ");
                sql.push_str(&top_k.to_string());

                let conn = self.conn.lock().map_err(|_| KallimaError::Backend {
                    engine: ENGINE_ID,
                    message: "mutex poisoned".into(),
                })?;
                let mut stmt = conn.prepare_cached(&sql).map_err(map_err)?;
                let rows = stmt
                    .query_map(params_from_iter(params.iter()), |row| {
                        let doc_id: String = row.get(0)?;
                        let score: f64 = row.get(1)?;
                        Ok(TextHit {
                            doc_id,
                            score: score as f32,
                        })
                    })
                    .map_err(map_err)?;

                let mut hits = Vec::new();
                for r in rows {
                    hits.push(r.map_err(map_err)?);
                }
                return Ok(hits);
            }
        }

        // General path for Phrase (slop > 0), Fuzzy, and multi-field boosted BM25:
        // apply SQL TTL+Filter gate first, then run the shared scorer for 100% parity with Tantivy & Delta.
        let extra_fields: Vec<&str> = options
            .field_boosts
            .iter()
            .filter(|(k, v)| k.as_str() != "text" && **v > 0.0)
            .map(|(k, _)| k.as_str())
            .collect();

        let conn = self.conn.lock().map_err(|_| KallimaError::Backend {
            engine: ENGINE_ID,
            message: "mutex poisoned".into(),
        })?;

        let mut params: Vec<SqlValue> = vec![SqlValue::Integer(now_ms)];
        let mut sql = String::from(
            "SELECT d.id, d.doc_id, f.body
             FROM docs d
             LEFT JOIN docs_fts f ON f.rowid = d.id
             WHERE d.expires_at_ms > ?1",
        );
        if let Some(f) = filter {
            sql.push_str(" AND (");
            build_filter_sql(f, &mut sql, &mut params);
            sql.push(')');
        }

        let mut stmt = conn.prepare_cached(&sql).map_err(map_err)?;
        let raw_docs: Vec<(i64, String, Option<String>)> = stmt
            .query_map(params_from_iter(params.iter()), |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?))
            })
            .map_err(map_err)?
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(map_err)?;

        if raw_docs.is_empty() {
            return Ok(Vec::new());
        }

        let mut attrs_by_rowid: HashMap<i64, HashMap<String, Vec<Vec<String>>>> = HashMap::new();
        if !extra_fields.is_empty() {
            let mut attr_stmt = conn
                .prepare_cached(
                    "SELECT val_str FROM doc_attrs
                     WHERE doc_rowid = ?1 AND field = ?2 AND is_list IN (0, 1) AND val_str IS NOT NULL",
                )
                .map_err(map_err)?;
            for (rowid, _, _) in &raw_docs {
                for &field_name in &extra_fields {
                    let vals = attr_stmt
                        .query_map(rusqlite::params![rowid, field_name], |row| {
                            row.get::<_, String>(0)
                        })
                        .map_err(map_err)?;
                    let mut segs = Vec::new();
                    for v in vals {
                        let s = v.map_err(map_err)?;
                        let toks = tokenize_with(&self.tokenizer_id, &s);
                        if !toks.is_empty() {
                            segs.push(toks);
                        }
                    }
                    if !segs.is_empty() {
                        attrs_by_rowid
                            .entry(*rowid)
                            .or_default()
                            .insert(field_name.to_string(), segs);
                    }
                }
            }
        }

        let field_docs: Vec<FieldTokenizedDoc<'_>> = raw_docs
            .iter()
            .map(|(rowid, doc_id, body_opt)| {
                let body_segments = match body_opt.as_deref() {
                    Some(b) if !b.is_empty() => {
                        let toks: Vec<String> = b.split_whitespace().map(String::from).collect();
                        if toks.is_empty() {
                            Vec::new()
                        } else {
                            vec![toks]
                        }
                    }
                    _ => Vec::new(),
                };
                FieldTokenizedDoc {
                    doc_id: doc_id.as_str(),
                    body_segments,
                    attr_segments: attrs_by_rowid.remove(rowid).unwrap_or_default(),
                }
            })
            .collect();

        score_docs_bm25_with_options_checked(&tokens, options, &field_docs, top_k)
    }

    fn evaluate_filter(&self, filter: Option<&Filter>, now_ms: i64) -> Result<DocFilterSet> {
        if let Some(f) = filter {
            f.validate()?;
        }
        let mut params: Vec<SqlValue> = vec![SqlValue::Integer(now_ms)];
        let mut sql = String::from("SELECT d.doc_id FROM docs d WHERE d.expires_at_ms > ?1");

        if let Some(f) = filter {
            sql.push_str(" AND (");
            build_filter_sql(f, &mut sql, &mut params);
            sql.push(')');
        }

        let conn = self.conn.lock().map_err(|_| KallimaError::Backend {
            engine: ENGINE_ID,
            message: "mutex poisoned".into(),
        })?;
        let mut stmt = conn.prepare_cached(&sql).map_err(map_err)?;
        let rows = stmt
            .query_map(params_from_iter(params.iter()), |row| {
                row.get::<_, String>(0)
            })
            .map_err(map_err)?;

        let mut allow = HashSet::new();
        for r in rows {
            allow.insert(r.map_err(map_err)?);
        }
        Ok(DocFilterSet::Allow(allow))
    }
}

fn push_param(params: &mut Vec<SqlValue>, v: SqlValue) -> String {
    params.push(v);
    format!("?{}", params.len())
}

fn build_filter_sql(filter: &Filter, sql: &mut String, params: &mut Vec<SqlValue>) {
    match filter {
        Filter::Eq { field, value } => cmp_attr_sql(field, "=", value, sql, params),
        Filter::Ne { field, value } => {
            let fp = push_param(params, SqlValue::Text(field.clone()));
            sql.push_str(&format!(
                "(EXISTS (SELECT 1 FROM doc_attrs a WHERE a.doc_rowid = d.id AND a.field = {fp}) AND NOT ("
            ));
            cmp_attr_sql(field, "=", value, sql, params);
            sql.push_str("))");
        }
        Filter::Gt { field, value } => cmp_attr_sql(field, ">", value, sql, params),
        Filter::Gte { field, value } => cmp_attr_sql(field, ">=", value, sql, params),
        Filter::Lt { field, value } => cmp_attr_sql(field, "<", value, sql, params),
        Filter::Lte { field, value } => cmp_attr_sql(field, "<=", value, sql, params),
        Filter::In { field, values } => {
            if values.is_empty() {
                sql.push_str("0=1");
                return;
            }
            sql.push('(');
            for (i, v) in values.iter().enumerate() {
                if i > 0 {
                    sql.push_str(" OR ");
                }
                cmp_attr_sql(field, "=", v, sql, params);
            }
            sql.push(')');
        }
        Filter::Exists { field } => {
            let fp = push_param(params, SqlValue::Text(field.clone()));
            sql.push_str(&format!(
                "EXISTS (SELECT 1 FROM doc_attrs a WHERE a.doc_rowid = d.id AND a.field = {fp})"
            ));
        }
        Filter::IsNull { field } => {
            let fp = push_param(params, SqlValue::Text(field.clone()));
            sql.push_str(&format!(
                "NOT EXISTS (SELECT 1 FROM doc_attrs a WHERE a.doc_rowid = d.id AND a.field = {fp})"
            ));
        }
        Filter::Prefix { field, prefix } => {
            let fp = push_param(params, SqlValue::Text(field.clone()));
            if prefix.is_empty() {
                sql.push_str(&format!(
                    "EXISTS (SELECT 1 FROM doc_attrs a WHERE a.doc_rowid = d.id AND a.field = {fp} AND a.is_list IN (0, 1) AND a.val_str IS NOT NULL)"
                ));
            } else {
                let pp = push_param(params, SqlValue::Text(prefix.clone()));
                sql.push_str(&format!(
                    "EXISTS (SELECT 1 FROM doc_attrs a WHERE a.doc_rowid = d.id AND a.field = {fp} AND a.is_list IN (0, 1) AND a.val_str IS NOT NULL AND substr(a.val_str, 1, length({pp})) = {pp})"
                ));
            }
        }
        Filter::Regex { field, pattern } => {
            let fp = push_param(params, SqlValue::Text(field.clone()));
            let pp = push_param(params, SqlValue::Text(pattern.clone()));
            sql.push_str(&format!(
                "EXISTS (SELECT 1 FROM doc_attrs a WHERE a.doc_rowid = d.id AND a.field = {fp} AND a.is_list IN (0, 1) AND a.val_str IS NOT NULL AND kallima_regexp({pp}, a.val_str) = 1)"
            ));
        }
        Filter::Contains { field, value } => list_elem_sql(field, value, sql, params),
        Filter::ContainsAny { field, values } => {
            if values.is_empty() {
                sql.push_str("0=1");
                return;
            }
            sql.push('(');
            for (i, v) in values.iter().enumerate() {
                if i > 0 {
                    sql.push_str(" OR ");
                }
                list_elem_sql(field, v, sql, params);
            }
            sql.push(')');
        }
        Filter::ContainsAll { field, values } => {
            if values.is_empty() {
                sql.push_str("0=1");
                return;
            }
            sql.push('(');
            for (i, v) in values.iter().enumerate() {
                if i > 0 {
                    sql.push_str(" AND ");
                }
                list_elem_sql(field, v, sql, params);
            }
            sql.push(')');
        }
        Filter::And(clauses) => {
            if clauses.is_empty() {
                sql.push_str("1=1");
                return;
            }
            sql.push('(');
            for (i, c) in clauses.iter().enumerate() {
                if i > 0 {
                    sql.push_str(" AND ");
                }
                build_filter_sql(c, sql, params);
            }
            sql.push(')');
        }
        Filter::Or(clauses) => {
            if clauses.is_empty() {
                sql.push_str("0=1");
                return;
            }
            sql.push('(');
            for (i, c) in clauses.iter().enumerate() {
                if i > 0 {
                    sql.push_str(" OR ");
                }
                build_filter_sql(c, sql, params);
            }
            sql.push(')');
        }
        Filter::Not(inner) => {
            sql.push_str("NOT (");
            build_filter_sql(inner, sql, params);
            sql.push(')');
        }
    }
}

fn list_elem_sql(field: &str, item: &str, sql: &mut String, params: &mut Vec<SqlValue>) {
    let fp = push_param(params, SqlValue::Text(field.to_string()));
    let vp = push_param(params, SqlValue::Text(item.to_string()));
    sql.push_str(&format!(
        "EXISTS (SELECT 1 FROM doc_attrs a WHERE a.doc_rowid = d.id AND a.field = {fp} AND a.is_list = 1 AND a.val_str = {vp})"
    ));
}

fn cmp_attr_sql(
    field: &str,
    op: &str,
    value: &AttrValue,
    sql: &mut String,
    params: &mut Vec<SqlValue>,
) {
    if op != "=" && matches!(value, AttrValue::Bool(_) | AttrValue::StringList(_)) {
        sql.push_str("0=1");
        return;
    }
    let fp = push_param(params, SqlValue::Text(field.to_string()));
    let (is_list, col, vp) = match value {
        AttrValue::String(s) => (
            0i64,
            "val_str",
            push_param(params, SqlValue::Text(s.clone())),
        ),
        AttrValue::I64(i) => (
            0i64,
            "val_num",
            push_param(params, SqlValue::Real(*i as f64)),
        ),
        AttrValue::F64(f) => (0i64, "val_num", push_param(params, SqlValue::Real(*f))),
        AttrValue::Bool(b) => (
            0i64,
            "val_bool",
            push_param(params, SqlValue::Integer(if *b { 1 } else { 0 })),
        ),
        AttrValue::StringList(items) => {
            let canonical = serde_json::to_string(items).unwrap_or_default();
            (
                2i64,
                "val_str",
                push_param(params, SqlValue::Text(canonical)),
            )
        }
    };
    sql.push_str(&format!(
        "EXISTS (SELECT 1 FROM doc_attrs a WHERE a.doc_rowid = d.id AND a.field = {fp} AND a.is_list = {is_list} AND a.{col} {op} {vp})"
    ));
}
