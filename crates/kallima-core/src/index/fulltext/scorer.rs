use std::collections::{HashMap, HashSet};

use crate::types::{
    damerau_levenshtein_bounded, tokenize_with, AttrValue, Document, FullTextOptions, TextHit,
    TextMatchMode,
};

/// Pre-tokenized document view for multi-field BM25 / Phrase / Prefix / Fuzzy scoring.
/// Shared by `DeltaOverlay` (Layer 3) and `SqliteFtsReader`'s advanced-mode fallback (Layer 2)
/// to guarantee identical ranking semantics across Hot uncompacted WALs and compacted segments.
pub struct FieldTokenizedDoc<'a> {
    pub doc_id: &'a str,
    pub body_segments: Vec<Vec<String>>,
    pub attr_segments: HashMap<String, Vec<Vec<String>>>,
}

impl<'a> FieldTokenizedDoc<'a> {
    pub fn from_document(doc: &'a Document, tokenizer_id: &str, extra_fields: &[&str]) -> Self {
        let body_segments = match doc.text.as_deref() {
            Some(text) => {
                let toks = tokenize_with(tokenizer_id, text);
                if toks.is_empty() {
                    Vec::new()
                } else {
                    vec![toks]
                }
            }
            None => Vec::new(),
        };

        let mut attr_segments = HashMap::new();
        for &field_name in extra_fields {
            if let Some(val) = doc.attributes.get(field_name) {
                let mut segs = Vec::new();
                match val {
                    AttrValue::String(s) => {
                        let toks = tokenize_with(tokenizer_id, s);
                        if !toks.is_empty() {
                            segs.push(toks);
                        }
                    }
                    AttrValue::StringList(items) => {
                        for item in items {
                            let toks = tokenize_with(tokenizer_id, item);
                            if !toks.is_empty() {
                                segs.push(toks);
                            }
                        }
                    }
                    _ => {}
                }
                if !segs.is_empty() {
                    attr_segments.insert(field_name.to_string(), segs);
                }
            }
        }

        Self {
            doc_id: doc.id.as_str(),
            body_segments,
            attr_segments,
        }
    }
}

/// Evaluates BM25 (k1 = 1.2, b = 0.75) with `Standard`, `Phrase { slop }`, `Prefix`, or `Fuzzy`
/// matching and optional per-field `field_boosts` over a pre-filtered document slice.
pub fn score_docs_bm25_with_options(
    q_tokens: &[String],
    options: &FullTextOptions,
    docs: &[FieldTokenizedDoc<'_>],
    top_k: usize,
) -> Vec<TextHit> {
    score_docs_bm25_with_options_checked(q_tokens, options, docs, top_k).unwrap_or_default()
}

/// Guardrail-checked BM25 scorer enforcing `max_expanded_terms` on `Prefix` / `Fuzzy`
/// term expansion and cooperative interrupts across `DeltaOverlay` and `sqlite-fts5-v1`.
pub fn score_docs_bm25_with_options_checked(
    q_tokens: &[String],
    options: &FullTextOptions,
    docs: &[FieldTokenizedDoc<'_>],
    top_k: usize,
) -> crate::error::Result<Vec<TextHit>> {
    if top_k == 0 || q_tokens.is_empty() || docs.is_empty() {
        return Ok(Vec::new());
    }

    let text_weight = options.field_boosts.get("text").copied().unwrap_or(1.0);
    let mut active_fields: Vec<(Option<&str>, f32)> = Vec::new();
    if text_weight > 0.0 {
        active_fields.push((None, text_weight));
    }
    for (field_name, &boost) in &options.field_boosts {
        if field_name != "text" && boost > 0.0 {
            active_fields.push((Some(field_name.as_str()), boost));
        }
    }
    if active_fields.is_empty() {
        return Ok(Vec::new());
    }

    let mut total_scores: HashMap<&str, f32> = HashMap::new();
    for (field_opt, boost) in active_fields {
        let field_docs: Vec<(&str, &[Vec<String>], usize)> = docs
            .iter()
            .filter_map(|d| {
                let segs: &[Vec<String>] = match field_opt {
                    None => d.body_segments.as_slice(),
                    Some(fname) => d.attr_segments.get(fname).map_or(&[], Vec::as_slice),
                };
                let dlen: usize = segs.iter().map(Vec::len).sum();
                if dlen == 0 {
                    None
                } else {
                    Some((d.doc_id, segs, dlen))
                }
            })
            .collect();

        if field_docs.is_empty() {
            continue;
        }

        score_single_field(
            q_tokens,
            options.mode,
            boost,
            &field_docs,
            &mut total_scores,
        )?;
    }

    let mut hits: Vec<TextHit> = total_scores
        .into_iter()
        .filter(|(_, s)| *s > 0.0)
        .map(|(doc_id, score)| TextHit {
            doc_id: doc_id.to_string(),
            score,
        })
        .collect();

    hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    });
    hits.truncate(top_k);
    Ok(hits)
}

fn score_single_field<'a>(
    q_tokens: &[String],
    mode: TextMatchMode,
    boost: f32,
    field_docs: &[(&'a str, &[Vec<String>], usize)],
    acc: &mut HashMap<&'a str, f32>,
) -> crate::error::Result<()> {
    const K1: f32 = 1.2;
    const B: f32 = 0.75;

    let n_docs = field_docs.len() as f32;
    let total_len: usize = field_docs.iter().map(|(_, _, l)| *l).sum();
    let avgdl = (total_len as f32 / n_docs).max(1.0);

    match mode {
        TextMatchMode::Standard => {
            let mut q_unique: Vec<&str> = Vec::new();
            let mut seen: HashSet<&str> = HashSet::new();
            for qt in q_tokens {
                if seen.insert(qt.as_str()) {
                    q_unique.push(qt.as_str());
                }
            }

            let per_doc_tf: Vec<HashMap<&str, usize>> = field_docs
                .iter()
                .map(|(_, segs, dlen)| {
                    let mut m = HashMap::with_capacity(*dlen);
                    for seg in *segs {
                        for tok in seg {
                            *m.entry(tok.as_str()).or_insert(0) += 1;
                        }
                    }
                    m
                })
                .collect();

            let mut q_idf: Vec<(&str, f32)> = Vec::new();
            for qt in q_unique {
                let df = per_doc_tf.iter().filter(|m| m.contains_key(qt)).count() as f32;
                if df > 0.0 {
                    let idf = (1.0 + (n_docs - df + 0.5) / (df + 0.5)).ln();
                    q_idf.push((qt, idf));
                }
            }
            if q_idf.is_empty() {
                return Ok(());
            }

            for ((doc_id, _, dlen), tf_map) in field_docs.iter().zip(per_doc_tf.iter()) {
                let norm = K1 * (1.0 - B + B * (*dlen as f32 / avgdl));
                let mut score = 0.0f32;
                for (qt, idf) in &q_idf {
                    if let Some(&tf) = tf_map.get(qt) {
                        let tf_f = tf as f32;
                        score += idf * (tf_f * (K1 + 1.0)) / (tf_f + norm);
                    }
                }
                if score > 0.0 {
                    *acc.entry(doc_id).or_insert(0.0) += score * boost;
                }
            }
        }
        TextMatchMode::Phrase { slop } => {
            let mut doc_phrase_tfs: Vec<usize> = Vec::with_capacity(field_docs.len());
            let mut df = 0usize;
            for (_, segs, _) in field_docs {
                let tf: usize = segs
                    .iter()
                    .map(|seg| count_phrase_matches(seg, q_tokens, slop))
                    .sum();
                if tf > 0 {
                    df += 1;
                }
                doc_phrase_tfs.push(tf);
            }
            if df == 0 {
                return Ok(());
            }
            let idf = (1.0 + (n_docs - df as f32 + 0.5) / (df as f32 + 0.5)).ln()
                * (q_tokens.len() as f32);
            for ((doc_id, _, dlen), tf) in field_docs.iter().zip(doc_phrase_tfs) {
                if tf == 0 {
                    continue;
                }
                let norm = K1 * (1.0 - B + B * (*dlen as f32 / avgdl));
                let tf_f = tf as f32;
                let score = idf * (tf_f * (K1 + 1.0)) / (tf_f + norm);
                if score > 0.0 {
                    *acc.entry(doc_id).or_insert(0.0) += score * boost;
                }
            }
        }
        TextMatchMode::Prefix => {
            let mut q_unique: Vec<&str> = Vec::new();
            let mut seen: HashSet<&str> = HashSet::new();
            for qt in q_tokens {
                if seen.insert(qt.as_str()) {
                    q_unique.push(qt.as_str());
                }
            }

            let check_terms = crate::runtime::current_guardrails()
                .is_some_and(|g| g.limits().max_expanded_terms > 0);
            for qt in q_unique {
                let mut tfs: Vec<usize> = Vec::with_capacity(field_docs.len());
                let mut df = 0usize;
                let mut expanded: HashSet<&str> = HashSet::new();
                for (i, (_, segs, _)) in field_docs.iter().enumerate() {
                    crate::runtime::check_current_interrupt(i)?;
                    let mut tf = 0usize;
                    for seg in *segs {
                        for t in seg {
                            if t.starts_with(qt) {
                                tf += 1;
                                if check_terms && expanded.insert(t.as_str()) {
                                    crate::runtime::check_current_expanded_terms(expanded.len())?;
                                }
                            }
                        }
                    }
                    if tf > 0 {
                        df += 1;
                    }
                    tfs.push(tf);
                }
                if df == 0 {
                    continue;
                }
                let idf = (1.0 + (n_docs - df as f32 + 0.5) / (df as f32 + 0.5)).ln();
                for ((doc_id, _, dlen), tf) in field_docs.iter().zip(tfs) {
                    if tf == 0 {
                        continue;
                    }
                    let norm = K1 * (1.0 - B + B * (*dlen as f32 / avgdl));
                    let tf_f = tf as f32;
                    let score = idf * (tf_f * (K1 + 1.0)) / (tf_f + norm);
                    *acc.entry(doc_id).or_insert(0.0) += score * boost;
                }
            }
        }
        TextMatchMode::Fuzzy { distance } => {
            let max_dist = (distance as usize).min(2);
            if max_dist == 0 {
                return score_single_field(
                    q_tokens,
                    TextMatchMode::Standard,
                    boost,
                    field_docs,
                    acc,
                );
            }

            let mut q_unique: Vec<&str> = Vec::new();
            let mut seen: HashSet<&str> = HashSet::new();
            for qt in q_tokens {
                if seen.insert(qt.as_str()) {
                    q_unique.push(qt.as_str());
                }
            }

            let check_terms = crate::runtime::current_guardrails()
                .is_some_and(|g| g.limits().max_expanded_terms > 0);
            for qt in q_unique {
                let mut wtfs: Vec<f32> = Vec::with_capacity(field_docs.len());
                let mut df = 0usize;
                let mut expanded: HashSet<&str> = HashSet::new();
                for (i, (_, segs, _)) in field_docs.iter().enumerate() {
                    crate::runtime::check_current_interrupt(i)?;
                    let mut wtf = 0.0f32;
                    for seg in *segs {
                        for tok in seg {
                            if let Some(d) = damerau_levenshtein_bounded(tok, qt, max_dist) {
                                wtf += 1.0 / (1.0 + d as f32);
                                if check_terms && expanded.insert(tok.as_str()) {
                                    crate::runtime::check_current_expanded_terms(expanded.len())?;
                                }
                            }
                        }
                    }
                    if wtf > 0.0 {
                        df += 1;
                    }
                    wtfs.push(wtf);
                }
                if df == 0 {
                    continue;
                }
                let idf = (1.0 + (n_docs - df as f32 + 0.5) / (df as f32 + 0.5)).ln();
                for ((doc_id, _, dlen), wtf) in field_docs.iter().zip(wtfs) {
                    if wtf <= 0.0 {
                        continue;
                    }
                    let norm = K1 * (1.0 - B + B * (*dlen as f32 / avgdl));
                    let score = idf * (wtf * (K1 + 1.0)) / (wtf + norm);
                    *acc.entry(doc_id).or_insert(0.0) += score * boost;
                }
            }
        }
    }
    Ok(())
}

/// Counts phrase occurrences of `phrase` inside `tokens` under Lucene / Tantivy sloppy-phrase
/// semantics: shifted positions `s_k = p_k - k` satisfy `max(s_k) - min(s_k) <= slop` with
/// distinct document positions `p_k`.
pub fn count_phrase_matches(tokens: &[String], phrase: &[String], slop: u32) -> usize {
    let m = phrase.len();
    if m == 0 || tokens.len() < m {
        return 0;
    }
    if m == 1 {
        return tokens.iter().filter(|t| *t == &phrase[0]).count();
    }
    if slop == 0 {
        return tokens.windows(m).filter(|w| *w == phrase).count();
    }

    // Collect document positions for each query slot.
    let mut pos_by_term: HashMap<&str, Vec<usize>> = HashMap::new();
    for (idx, tok) in tokens.iter().enumerate() {
        pos_by_term.entry(tok.as_str()).or_default().push(idx);
    }

    let mut positions = Vec::with_capacity(m);
    for qt in phrase {
        let Some(list) = pos_by_term.get(qt.as_str()) else {
            return 0;
        };
        positions.push(list.as_slice());
    }
    count_positions(&positions, slop)
}

/// A query slot references its own sorted position list. Repeated tokens
/// share the underlying positions but advance independent cursors.
pub(super) fn count_positions(positions: &[&[usize]], slop: u32) -> usize {
    let m = positions.len();
    if m == 0 || positions.iter().any(|p| p.is_empty()) {
        return 0;
    }
    // Multi-pointer minimum-window sweep over sorted shifted positions.
    let mut ptrs = vec![0usize; m];
    let mut matches = 0usize;
    let slop_isize = slop as isize;

    loop {
        let mut min_s = isize::MAX;
        let mut max_s = isize::MIN;
        let mut min_k = 0usize;
        for k in 0..m {
            let s = positions[k][ptrs[k]] as isize - k as isize;
            if s < min_s {
                min_s = s;
                min_k = k;
            }
            if s > max_s {
                max_s = s;
            }
        }

        if max_s - min_s <= slop_isize {
            // Ensure distinct raw token positions (matters when a query repeats a word).
            let mut distinct = true;
            for i in 0..m {
                let pi = positions[i][ptrs[i]];
                for j in (i + 1)..m {
                    if pi == positions[j][ptrs[j]] {
                        distinct = false;
                        break;
                    }
                }
                if !distinct {
                    break;
                }
            }
            if distinct {
                matches += 1;
            }
        }

        ptrs[min_k] += 1;
        if ptrs[min_k] >= positions[min_k].len() {
            break;
        }
    }
    matches
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sloppy_phrase_matches_tantivy_semantics() {
        let doc: Vec<String> = vec!["rust", "fast", "serverless", "engine"]
            .into_iter()
            .map(String::from)
            .collect();
        let exact = vec!["serverless".to_string(), "engine".to_string()];
        let gap1 = vec!["rust".to_string(), "serverless".to_string()];
        let gap2 = vec!["rust".to_string(), "engine".to_string()];
        let reversed = vec!["fast".to_string(), "rust".to_string()];

        assert_eq!(count_phrase_matches(&doc, &exact, 0), 1);
        assert_eq!(count_phrase_matches(&doc, &gap1, 0), 0);
        assert_eq!(count_phrase_matches(&doc, &gap1, 1), 1);
        assert_eq!(count_phrase_matches(&doc, &gap2, 1), 0);
        assert_eq!(count_phrase_matches(&doc, &gap2, 2), 1);
        // Adjacent transposition costs slop = 2 (matching Lucene / Tantivy)
        assert_eq!(count_phrase_matches(&doc, &reversed, 1), 0);
        assert_eq!(count_phrase_matches(&doc, &reversed, 2), 1);
    }
}
