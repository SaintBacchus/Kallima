//! UTF-8 char-boundary-safe snippet highlighter (`<em>...</em>`) for hybrid & full-text search.
//!
//! Works uniformly across `DeltaOverlay` and compacted `docs.kcol` documents, supporting
//! English, Chinese/CJK bigrams & Jieba words, `Standard`, `Phrase`, `Prefix`, and `Fuzzy` modes.

use crate::types::{
    damerau_levenshtein_bounded, is_cjk, stem_en_ascii, stem_en_v2, tokenize_with, AttrValue,
    Document, FullTextOptions, TextMatchMode, TOKENIZER_EN_STEM, TOKENIZER_EN_STEM_V2,
};

/// Generates a highlighted snippet (`<= options.snippet_max_chars` visible Unicode chars, plus
/// `<em>...</em>` tags and optional `...` ellipses) for `doc` against `query`.
///
/// Checks `doc.text` first; if no highlight matches in `doc.text` and `options.field_boosts`
/// specifies boosted attribute fields, falls back to the highest-boosted matching attribute value.
pub fn generate_snippet(
    doc: &Document,
    query: &str,
    options: &FullTextOptions,
    tokenizer_id: &str,
) -> Option<String> {
    let max_chars = if options.snippet_max_chars == 0 {
        160
    } else {
        options.snippet_max_chars
    };
    let q_tokens = tokenize_with(tokenizer_id, query);
    if q_tokens.is_empty() {
        return None;
    }

    // Build candidate texts ordered by effective priority: `doc.text` (if weight > 0) and boosted attrs.
    let mut candidates: Vec<(f32, &str)> = Vec::new();
    let text_weight = options.field_boosts.get("text").copied().unwrap_or(1.0);
    if text_weight > 0.0 {
        if let Some(ref t) = doc.text {
            if !t.is_empty() {
                candidates.push((text_weight, t.as_str()));
            }
        }
    }
    let mut boosted_attrs: Vec<(&str, f32)> = options
        .field_boosts
        .iter()
        .filter(|(k, v)| k.as_str() != "text" && **v > 0.0)
        .map(|(k, v)| (k.as_str(), *v))
        .collect();
    boosted_attrs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));

    for (fname, weight) in boosted_attrs {
        if let Some(val) = doc.attributes.get(fname) {
            match val {
                AttrValue::String(s) if !s.is_empty() => candidates.push((weight, s.as_str())),
                AttrValue::StringList(items) => {
                    for s in items {
                        if !s.is_empty() {
                            candidates.push((weight, s.as_str()));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // Prefer the highest-priority candidate that actually contains at least one match span.
    // Tie-break `doc.text` first when weights are equal by keeping insertion order via stable sort.
    type HighlightCandidate<'a> = (f32, &'a str, Vec<(usize, usize)>);
    let mut best: Option<HighlightCandidate<'_>> = None;
    for (weight, text) in &candidates {
        let spans = find_highlight_char_spans(text, &q_tokens, options.mode, tokenizer_id);
        if !spans.is_empty() {
            let replace = match &best {
                None => true,
                Some((bw, _, _)) => *weight > *bw,
            };
            if replace {
                best = Some((*weight, *text, spans));
            }
        }
    }

    if let Some((_, text, spans)) = best {
        return Some(render_snippet_window(text, &spans, max_chars));
    }

    // Fallback: return truncated prefix of `doc.text` (or first candidate) without highlight tags.
    candidates
        .first()
        .map(|(_, text)| render_snippet_window(text, &[], max_chars))
}

/// Finds sorted, non-overlapping, merged highlight ranges expressed in **Unicode char indices**
/// (`[char_start, char_end)`), guaranteeing every slice is 100% UTF-8 char-boundary safe.
fn find_highlight_char_spans(
    text: &str,
    q_tokens: &[String],
    mode: TextMatchMode,
    tokenizer_id: &str,
) -> Vec<(usize, usize)> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    if n == 0 || q_tokens.is_empty() {
        return Vec::new();
    }

    let mut raw_spans: Vec<(usize, usize)> = Vec::new();

    // 1. Scan ASCII alphanumeric word spans in `chars`.
    let ascii_q: Vec<&str> = q_tokens
        .iter()
        .filter(|t| t.is_ascii())
        .map(String::as_str)
        .collect();
    let use_stem = tokenizer_id == TOKENIZER_EN_STEM;

    if !ascii_q.is_empty() {
        let mut i = 0;
        while i < n {
            if chars[i].is_ascii_alphanumeric() || chars[i] == '_' {
                let start = i;
                while i < n && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let word_lower: String = chars[start..i]
                    .iter()
                    .map(|c| c.to_ascii_lowercase())
                    .collect();
                let word_norm = if use_stem && word_lower.bytes().all(|b| b.is_ascii_alphabetic()) {
                    stem_en_ascii(&word_lower)
                } else if tokenizer_id == TOKENIZER_EN_STEM_V2 {
                    stem_en_v2(&word_lower)
                } else {
                    word_lower
                };

                let matched = match mode {
                    TextMatchMode::Standard | TextMatchMode::Phrase { .. } => {
                        ascii_q.iter().any(|&qt| word_norm == qt)
                    }
                    TextMatchMode::Prefix => ascii_q.iter().any(|&qt| word_norm.starts_with(qt)),
                    TextMatchMode::Fuzzy { distance } => {
                        let d = (distance as usize).min(2);
                        ascii_q
                            .iter()
                            .any(|&qt| damerau_levenshtein_bounded(&word_norm, qt, d).is_some())
                    }
                };
                if matched {
                    raw_spans.push((start, i));
                }
            } else {
                i += 1;
            }
        }
    }

    // 2. Scan CJK / non-ASCII query tokens directly on `chars` (merging overlapping bigrams cleanly!).
    let non_ascii_q: Vec<Vec<char>> = q_tokens
        .iter()
        .filter(|t| !t.is_ascii())
        .map(|t| t.chars().collect())
        .filter(|v: &Vec<char>| !v.is_empty())
        .collect();

    if !non_ascii_q.is_empty() {
        for q_chars in &non_ascii_q {
            let qlen = q_chars.len();
            if qlen > n {
                continue;
            }
            for start in 0..=(n - qlen) {
                if !chars[start..start + qlen].iter().any(|&c| is_cjk(c)) {
                    continue;
                }
                let matched = match mode {
                    TextMatchMode::Standard | TextMatchMode::Phrase { .. } => {
                        chars[start..start + qlen] == q_chars[..]
                    }
                    TextMatchMode::Prefix => chars[start..start + qlen] == q_chars[..],
                    TextMatchMode::Fuzzy { distance } => {
                        if chars[start..start + qlen] == q_chars[..] {
                            true
                        } else if qlen >= 2 && distance > 0 {
                            // Single-char edit on CJK token of length >= 2
                            let mismatches = chars[start..start + qlen]
                                .iter()
                                .zip(q_chars.iter())
                                .filter(|(a, b)| a != b)
                                .count();
                            mismatches <= (distance as usize).min(1)
                        } else {
                            false
                        }
                    }
                };
                if matched {
                    raw_spans.push((start, start + qlen));
                }
            }
        }
    }

    merge_spans(raw_spans)
}

fn merge_spans(mut spans: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    if spans.is_empty() {
        return spans;
    }
    spans.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for (s, e) in spans {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    merged
}

fn render_snippet_window(text: &str, spans: &[(usize, usize)], max_chars: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    let total = chars.len();
    if total == 0 {
        return String::new();
    }

    let (win_start, win_end) = if total <= max_chars {
        (0, total)
    } else if let Some(&(first_s, first_e)) = spans.first() {
        let match_mid = first_s + (first_e.saturating_sub(first_s)) / 2;
        let half = max_chars / 2;
        let mut s = match_mid.saturating_sub(half);
        let mut e = (s + max_chars).min(total);
        if e - s < max_chars {
            s = e.saturating_sub(max_chars);
        }
        // Snap left boundary slightly forward if we cut mid-ASCII word (unless it clips the match).
        if s > 0 && s < first_s && is_ascii_word(chars[s - 1]) && is_ascii_word(chars[s]) {
            if let Some(rel) = chars[s..first_s].iter().position(|&c| !is_ascii_word(c)) {
                s = (s + rel + 1).min(first_s);
                e = (s + max_chars).min(total);
            }
        }
        (s, e)
    } else {
        (0, max_chars.min(total))
    };

    let mut out = String::with_capacity(text.len().min(max_chars * 4) + 32);
    if win_start > 0 {
        out.push_str("...");
    }

    let mut cursor = win_start;
    for &(s, e) in spans {
        if e <= win_start {
            continue;
        }
        if s >= win_end {
            break;
        }
        let hs = s.max(win_start);
        let he = e.min(win_end);
        if hs > cursor {
            for &ch in &chars[cursor..hs] {
                out.push(ch);
            }
        }
        out.push_str("<em>");
        for &ch in &chars[hs..he] {
            out.push(ch);
        }
        out.push_str("</em>");
        cursor = he;
    }

    if cursor < win_end {
        for &ch in &chars[cursor..win_end] {
            out.push(ch);
        }
    }

    if win_end < total {
        out.push_str("...");
    }
    out
}

#[inline]
fn is_ascii_word(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_'
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::DEFAULT_TOKENIZER_ID;
    use std::collections::BTreeMap;

    fn mk_doc(text: Option<&str>, attrs: BTreeMap<String, AttrValue>) -> Document {
        Document {
            id: "d1".into(),
            text: text.map(String::from),
            vector: None,
            attributes: attrs,
            created_at_ms: 0,
            updated_at_ms: 0,
            expires_at_ms: None,
            ..Document::default()
        }
    }

    #[test]
    fn test_chinese_overlapping_bigrams_merge_cleanly() {
        let doc = mk_doc(
            Some("枯叶蝶是一个高性能分布式存储引擎，支持冷热分离。"),
            BTreeMap::new(),
        );
        let opts = FullTextOptions {
            include_snippets: true,
            snippet_max_chars: 160,
            ..FullTextOptions::default()
        };
        let snip = generate_snippet(&doc, "分布式存储引擎", &opts, DEFAULT_TOKENIZER_ID).unwrap();
        assert!(snip.contains("<em>分布式存储引擎</em>"), "got: {snip}");
    }

    #[test]
    fn test_utf8_window_truncation_and_fuzzy_highlight() {
        let long_prefix = "背景描述".repeat(30);
        let long_suffix = "补充说明".repeat(30);
        let doc = mk_doc(
            Some(&format!(
                "{long_prefix} Kallima serverless engine {long_suffix}"
            )),
            BTreeMap::new(),
        );
        let opts = FullTextOptions {
            mode: TextMatchMode::Fuzzy { distance: 1 },
            include_snippets: true,
            snippet_max_chars: 40,
            ..FullTextOptions::default()
        };
        let snip = generate_snippet(&doc, "kalima", &opts, DEFAULT_TOKENIZER_ID).unwrap();
        assert!(snip.contains("<em>Kallima</em>"), "got: {snip}");
        assert!(snip.starts_with("..."));
        assert!(snip.ends_with("..."));
    }

    #[test]
    fn test_boosted_attribute_snippet_fallback() {
        let mut attrs = BTreeMap::new();
        attrs.insert(
            "title".into(),
            AttrValue::String("Zero-Copy Vector Search".into()),
        );
        let doc = mk_doc(Some("Unrelated body paragraph."), attrs);
        let mut boosts = BTreeMap::new();
        boosts.insert("title".into(), 3.0);
        let opts = FullTextOptions {
            field_boosts: boosts,
            include_snippets: true,
            snippet_max_chars: 80,
            ..FullTextOptions::default()
        };
        let snip = generate_snippet(&doc, "vector", &opts, DEFAULT_TOKENIZER_ID).unwrap();
        assert!(snip.contains("<em>Vector</em>"), "got: {snip}");
    }
}
