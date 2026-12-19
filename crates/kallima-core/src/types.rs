use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Scalar or multi-tag attribute value attached to a Document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AttrValue {
    Bool(bool),
    I64(i64),
    F64(f64),
    String(String),
    StringList(Vec<String>),
}

impl AttrValue {
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            AttrValue::I64(v) => Some(*v as f64),
            AttrValue::F64(v) => Some(*v),
            _ => None,
        }
    }
}

/// Core memory / search document stored in Kallima.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Document {
    pub id: String,
    pub text: Option<String>,
    pub vector: Option<Vec<f32>>,
    #[serde(default)]
    pub attributes: BTreeMap<String, AttrValue>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub expires_at_ms: Option<i64>,
}

impl Document {
    /// Returns true if the document is still alive (not expired) at `now_ms`.
    #[inline]
    pub fn is_alive(&self, now_ms: i64) -> bool {
        self.expires_at_ms.map_or(true, |exp| exp > now_ms)
    }
}

/// TTL mutation policy for partial document patches (`KallimaEngine::patch`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "mode", content = "secs")]
pub enum PatchTtl {
    /// Preserve the existing `expires_at_ms` unchanged.
    #[default]
    Keep,
    /// Clear TTL so the document never expires (`expires_at_ms = None`).
    Clear,
    /// Set a new TTL relative to the patch timestamp (`written_at_ms + secs * 1000`).
    SetSecs(u64),
}

/// Vector-preserving partial update payload for `KallimaEngine::patch`.
/// Updates selected attributes, optional text, and optional TTL without re-sending or losing the vector.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PatchDoc {
    pub id: String,
    /// Optional replacement text (`None` keeps existing `doc.text`).
    #[serde(default)]
    pub text: Option<String>,
    /// Attributes to insert or overwrite.
    #[serde(default)]
    pub set_attributes: BTreeMap<String, AttrValue>,
    /// Attribute keys to remove.
    #[serde(default)]
    pub unset_attributes: Vec<String>,
    /// TTL update policy (`Keep` by default).
    #[serde(default)]
    pub ttl: PatchTtl,
}

impl PatchDoc {
    /// Single source of truth for applying a partial patch onto an existing live `Document`
    /// across Hot `DeltaOverlay`, Cold WAL replay, Compaction, and reference-oracle tests.
    pub fn apply_to(&self, doc: &mut Document, written_at_ms: i64) {
        if let Some(ref new_text) = self.text {
            doc.text = Some(new_text.clone());
        }
        for key in &self.unset_attributes {
            doc.attributes.remove(key);
        }
        for (k, v) in &self.set_attributes {
            doc.attributes.insert(k.clone(), v.clone());
        }
        match self.ttl {
            PatchTtl::Keep => {}
            PatchTtl::Clear => {
                doc.expires_at_ms = None;
            }
            PatchTtl::SetSecs(secs) => {
                doc.expires_at_ms =
                    Some(written_at_ms.saturating_add((secs as i64).saturating_mul(1000)));
            }
        }
        doc.updated_at_ms = written_at_ms;
    }
}

/// Lightweight input record for VectorBackend builds (decoupled from full text/attributes).
#[derive(Debug, Clone)]
pub struct VectorRecord {
    pub doc_id: String,
    pub vector: Vec<f32>,
}

/// Supported vector similarity / distance metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DistanceMetric {
    Cosine,
    Dot,
    L2,
}

/// Scalar and multi-tag filter expression evaluated together with the mandatory TTL gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Filter {
    Eq { field: String, value: AttrValue },
    Ne { field: String, value: AttrValue },
    Gt { field: String, value: AttrValue },
    Gte { field: String, value: AttrValue },
    Lt { field: String, value: AttrValue },
    Lte { field: String, value: AttrValue },
    In { field: String, values: Vec<AttrValue> },
    /// True when `field` is an `AttrValue::StringList` containing `value`.
    Contains { field: String, value: String },
    /// True when `field` is an `AttrValue::StringList` containing at least one of `values`.
    ContainsAny { field: String, values: Vec<String> },
    /// True when `field` is an `AttrValue::StringList` containing every element of `values` (non-empty).
    ContainsAll { field: String, values: Vec<String> },
    And(Vec<Filter>),
    Or(Vec<Filter>),
    Not(Box<Filter>),
}

impl Filter {
    /// Reference evaluator against an in-memory attribute map (single source of truth).
    pub fn matches_attrs(&self, attrs: &BTreeMap<String, AttrValue>) -> bool {
        match self {
            Filter::Eq { field, value } => attrs.get(field).is_some_and(|v| attr_eq(v, value)),
            Filter::Ne { field, value } => attrs.get(field).is_some_and(|v| !attr_eq(v, value)),
            Filter::Gt { field, value } => attrs
                .get(field)
                .and_then(|v| attr_cmp(v, value))
                .is_some_and(|ord| ord.is_gt()),
            Filter::Gte { field, value } => attrs
                .get(field)
                .and_then(|v| attr_cmp(v, value))
                .is_some_and(|ord| ord.is_ge()),
            Filter::Lt { field, value } => attrs
                .get(field)
                .and_then(|v| attr_cmp(v, value))
                .is_some_and(|ord| ord.is_lt()),
            Filter::Lte { field, value } => attrs
                .get(field)
                .and_then(|v| attr_cmp(v, value))
                .is_some_and(|ord| ord.is_le()),
            Filter::In { field, values } => attrs
                .get(field)
                .is_some_and(|v| values.iter().any(|cand| attr_eq(v, cand))),
            Filter::Contains { field, value } => match attrs.get(field) {
                Some(AttrValue::StringList(items)) => items.iter().any(|x| x == value),
                _ => false,
            },
            Filter::ContainsAny { field, values } => {
                if values.is_empty() {
                    return false;
                }
                match attrs.get(field) {
                    Some(AttrValue::StringList(items)) => {
                        values.iter().any(|target| items.iter().any(|x| x == target))
                    }
                    _ => false,
                }
            }
            Filter::ContainsAll { field, values } => {
                if values.is_empty() {
                    return false;
                }
                match attrs.get(field) {
                    Some(AttrValue::StringList(items)) => {
                        values.iter().all(|target| items.iter().any(|x| x == target))
                    }
                    _ => false,
                }
            }
            Filter::And(clauses) => clauses.iter().all(|c| c.matches_attrs(attrs)),
            Filter::Or(clauses) => clauses.iter().any(|c| c.matches_attrs(attrs)),
            Filter::Not(inner) => !inner.matches_attrs(attrs),
        }
    }

    pub fn matches_doc(&self, doc: &Document, now_ms: i64) -> bool {
        doc.is_alive(now_ms) && self.matches_attrs(&doc.attributes)
    }
}

fn attr_eq(a: &AttrValue, b: &AttrValue) -> bool {
    match (a, b) {
        (AttrValue::Bool(x), AttrValue::Bool(y)) => x == y,
        (AttrValue::String(x), AttrValue::String(y)) => x == y,
        (AttrValue::StringList(x), AttrValue::StringList(y)) => x == y,
        (AttrValue::I64(x), AttrValue::I64(y)) => x == y,
        _ => match (a.as_f64(), b.as_f64()) {
            (Some(x), Some(y)) => (x - y).abs() <= f64::EPSILON,
            _ => false,
        },
    }
}

fn attr_cmp(a: &AttrValue, b: &AttrValue) -> Option<std::cmp::Ordering> {
    match (a, b) {
        (AttrValue::I64(x), AttrValue::I64(y)) => Some(x.cmp(y)),
        (AttrValue::String(x), AttrValue::String(y)) => Some(x.cmp(y)),
        _ => match (a.as_f64(), b.as_f64()) {
            (Some(x), Some(y)) => x.partial_cmp(&y),
            _ => None,
        },
    }
}

/// Ranked hit from a FullTextReader.
#[derive(Debug, Clone, PartialEq)]
pub struct TextHit {
    pub doc_id: String,
    pub score: f32,
}

/// Ranked hit from a VectorReader. Higher score is always better.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorHit {
    pub doc_id: String,
    pub score: f32,
}

/// Lightweight bilingual tokenizer shared across delta/SQLite/Tantivy adapters:
/// - Splits ASCII alphanumeric words (lowercased)
/// - Emits CJK bigrams and non-stopword unigrams so Chinese/Japanese/Korean phrases work
///   without bundling large external dictionaries, while suppressing stopword noise in hybrid RRF.
pub fn tokenize_bilingual(input: &str) -> Vec<String> {
    let mut raw_tokens = Vec::new();
    let mut filtered_tokens = Vec::new();
    let mut ascii_buf = String::new();
    let mut cjk_run: Vec<char> = Vec::new();

    let flush_ascii = |buf: &mut String, raw: &mut Vec<String>, filtered: &mut Vec<String>| {
        if !buf.is_empty() {
            let tok = std::mem::take(buf);
            if !is_en_stopword(&tok) {
                filtered.push(tok.clone());
            }
            raw.push(tok);
        }
    };
    let flush_cjk = |run: &mut Vec<char>, raw: &mut Vec<String>, filtered: &mut Vec<String>| {
        if run.is_empty() {
            return;
        }
        // Fallback `raw` retains full unigrams + bigrams if input consists solely of stopchars.
        for &ch in run.iter() {
            raw.push(ch.to_string());
        }
        for w in run.windows(2) {
            let mut bg = String::with_capacity(8);
            bg.push(w[0]);
            bg.push(w[1]);
            raw.push(bg);
        }

        // Partition around CJK stopchars into content spans:
        // - 1-char content span (e.g. "猫" in "我的猫") emits a unigram
        // - >=2-char content span emits overlapping bigrams ONLY, eliminating noisy single-char collisions
        let mut span_start: Option<usize> = None;
        for idx in 0..=run.len() {
            let is_content = idx < run.len() && !is_cjk_stopchar(run[idx]);
            match (span_start, is_content) {
                (None, true) => span_start = Some(idx),
                (Some(s), false) => {
                    let sub = &run[s..idx];
                    if sub.len() == 1 {
                        filtered.push(sub[0].to_string());
                    } else {
                        for w in sub.windows(2) {
                            let mut bigram = String::with_capacity(8);
                            bigram.push(w[0]);
                            bigram.push(w[1]);
                            filtered.push(bigram);
                        }
                    }
                    span_start = None;
                }
                _ => {}
            }
        }
        run.clear();
    };

    for ch in input.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            flush_cjk(&mut cjk_run, &mut raw_tokens, &mut filtered_tokens);
            ascii_buf.push(ch.to_ascii_lowercase());
        } else if is_cjk(ch) {
            flush_ascii(&mut ascii_buf, &mut raw_tokens, &mut filtered_tokens);
            cjk_run.push(ch);
        } else {
            flush_ascii(&mut ascii_buf, &mut raw_tokens, &mut filtered_tokens);
            flush_cjk(&mut cjk_run, &mut raw_tokens, &mut filtered_tokens);
        }
    }
    flush_ascii(&mut ascii_buf, &mut raw_tokens, &mut filtered_tokens);
    flush_cjk(&mut cjk_run, &mut raw_tokens, &mut filtered_tokens);

    if filtered_tokens.is_empty() {
        raw_tokens
    } else {
        filtered_tokens
    }
}

#[inline]
fn is_en_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "the"
            | "a"
            | "an"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "to"
            | "of"
            | "in"
            | "on"
            | "for"
            | "at"
            | "by"
            | "with"
            | "and"
            | "or"
            | "as"
            | "it"
            | "its"
            | "this"
            | "that"
            | "these"
            | "those"
            | "what"
            | "when"
            | "where"
            | "why"
            | "how"
            | "who"
            | "which"
            | "does"
            | "do"
            | "did"
            | "can"
            | "will"
            | "would"
            | "should"
            | "could"
            | "has"
            | "have"
            | "had"
            | "not"
            | "from"
            | "into"
            | "about"
    )
}

#[inline]
fn is_cjk_stopchar(ch: char) -> bool {
    matches!(
        ch,
        '的' | '了' | '在' | '是' | '和' | '与' | '或' | '有' | '吗' | '呢' | '啊' | '吧' | '着'
            | '过' | '什' | '么' | '哪' | '些' | '这' | '那' | '个' | '为' | '对' | '把' | '被'
            | '给' | '让' | '从' | '到' | '中' | '上' | '下' | '不' | '也' | '都' | '就' | '而'
            | '及' | '以' | '之' | '于' | '要' | '会' | '能' | '可' | '并' | '将' | '已' | '如'
            | '何' | '请' | '问'
    )
}

#[inline]
pub fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0xF900..=0xFAFF
            | 0x3040..=0x309F
            | 0x30A0..=0x30FF
            | 0xAC00..=0xD7AF
    )
}
