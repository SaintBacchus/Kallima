pub(crate) mod build_disk;
pub mod fulltext;
pub mod spi;
pub mod vector;

use std::sync::Arc;

use spi::EngineRegistry;
use vector::flat::{FlatQuant, FlatVectorBackend};
use vector::ivf_rabitq::IvfRabitqVectorBackend;
use vector::ivf_sq8::IvfSq8VectorBackend;

/// Builds a default `EngineRegistry` pre-populated with all compiled-in backends.
/// Custom or hand-rolled backends can be registered on top via `register_fulltext` / `register_vector`.
pub fn default_registry() -> EngineRegistry {
    registry_for_build(false)
}

pub(crate) fn registry_for_build(cluster_ivf_partitions: bool) -> EngineRegistry {
    let mut reg = EngineRegistry::new();

    #[cfg(feature = "ft-tantivy")]
    {
        use fulltext::tantivy_backend::{TantivyBackend, TantivyPackaging};
        reg.register_fulltext(Arc::new(TantivyBackend::new(TantivyPackaging::TarZst)));
        reg.register_fulltext(Arc::new(TantivyBackend::new(
            TantivyPackaging::SingleFileSplit,
        )));
        reg.register_fulltext(Arc::new(TantivyBackend::new(
            TantivyPackaging::SingleFileSplitV2,
        )));
    }

    #[cfg(feature = "ft-sqlite")]
    {
        use fulltext::sqlite_backend::SqliteFtsBackend;
        reg.register_fulltext(Arc::new(SqliteFtsBackend::new()));
    }

    reg.register_vector(Arc::new(FlatVectorBackend::new(FlatQuant::F32)));
    reg.register_vector(Arc::new(FlatVectorBackend::new(FlatQuant::F16)));
    reg.register_vector(Arc::new(FlatVectorBackend::new(FlatQuant::Sq8)));
    reg.register_vector(Arc::new(IvfSq8VectorBackend::default()));
    reg.register_vector(Arc::new(IvfRabitqVectorBackend::new_4bit()));
    reg.register_vector(Arc::new(
        IvfRabitqVectorBackend::new_2bit().with_clustered_partitions(cluster_ivf_partitions),
    ));
    reg.register_vector(Arc::new(IvfRabitqVectorBackend::new_1bit()));

    #[cfg(feature = "ann-usearch")]
    {
        use vector::usearch_hnsw::{UsearchQuant, UsearchVectorBackend};
        reg.register_vector(Arc::new(UsearchVectorBackend::new(UsearchQuant::F16)));
        reg.register_vector(Arc::new(UsearchVectorBackend::new(UsearchQuant::I8)));
    }

    reg
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::spi::{BuildBudget, DocFilterSet};
    use crate::types::{AttrValue, DistanceMetric, Document, Filter, VectorRecord};
    use std::collections::{BTreeMap, HashSet};

    fn sample_docs() -> Vec<Document> {
        let now = 1_000_000i64;
        let mk =
            |id: &str, text: &str, cat: &str, imp: i64, tags: Option<&[&str]>, exp: Option<i64>| {
                let mut attributes = BTreeMap::new();
                attributes.insert("category".into(), AttrValue::String(cat.into()));
                attributes.insert("importance".into(), AttrValue::I64(imp));
                if let Some(ts) = tags {
                    attributes.insert(
                        "tags".into(),
                        AttrValue::StringList(ts.iter().map(|s| (*s).to_string()).collect()),
                    );
                }
                Document {
                    id: id.into(),
                    text: Some(text.into()),
                    vector: None,
                    attributes,
                    created_at_ms: now,
                    updated_at_ms: now,
                    expires_at_ms: exp,
                    ..Document::default()
                }
            };
        let mut d4 = mk("d4", "Scalar tag field test", "misc", 3, None, None);
        // Deliberately set "tags" to a scalar String on d4 to ensure Contains/Eq never cross-collide!
        d4.attributes
            .insert("tags".into(), AttrValue::String("rust".into()));

        vec![
            mk(
                "d1",
                "Rust serverless object storage engine 枯叶蝶冷热分离",
                "infra",
                5,
                Some(&["rust", "oss", "serverless"]),
                None,
            ),
            mk(
                "d2",
                "Expired memory about Rust storage 枯叶蝶",
                "infra",
                5,
                Some(&["rust", "expired"]),
                Some(now - 10),
            ),
            mk(
                "d3",
                "Agent episodic memory preference 智能体长期记忆",
                "memory",
                2,
                Some(&["agent", "memory"]),
                Some(now + 10_000),
            ),
            d4,
        ]
    }

    #[test]
    fn test_all_fulltext_backends_parity_and_ttl() {
        let reg = default_registry();
        let docs = sample_docs();
        let now = 1_000_000i64;
        let budget = BuildBudget::default();

        let filter_cases = vec![
            Filter::Gt {
                field: "category".into(),
                value: AttrValue::String("infra".into()),
            },
            Filter::Gte {
                field: "category".into(),
                value: AttrValue::String("infra".into()),
            },
            Filter::Lt {
                field: "category".into(),
                value: AttrValue::String("misc".into()),
            },
            Filter::Lte {
                field: "category".into(),
                value: AttrValue::String("infra".into()),
            },
            Filter::Not(Box::new(Filter::Gt {
                field: "category".into(),
                value: AttrValue::String("infra".into()),
            })),
            Filter::And(vec![
                Filter::Eq {
                    field: "category".into(),
                    value: AttrValue::String("infra".into()),
                },
                Filter::Gte {
                    field: "importance".into(),
                    value: AttrValue::I64(4),
                },
            ]),
            Filter::Contains {
                field: "tags".into(),
                value: "rust".into(),
            },
            Filter::ContainsAny {
                field: "tags".into(),
                values: vec!["memory".into(), "oss".into()],
            },
            Filter::ContainsAll {
                field: "tags".into(),
                values: vec!["rust".into(), "serverless".into()],
            },
            Filter::ContainsAll {
                field: "tags".into(),
                values: vec!["rust".into(), "memory".into()],
            },
            Filter::ContainsAny {
                field: "tags".into(),
                values: vec![],
            },
            Filter::Eq {
                field: "tags".into(),
                value: AttrValue::String("rust".into()),
            },
            Filter::Eq {
                field: "tags".into(),
                value: AttrValue::StringList(vec!["agent".into(), "memory".into()]),
            },
            Filter::Ne {
                field: "tags".into(),
                value: AttrValue::String("rust".into()),
            },
            Filter::Ne {
                field: "nonexistent_field".into(),
                value: AttrValue::String("x".into()),
            },
            Filter::Not(Box::new(Filter::Contains {
                field: "tags".into(),
                value: "rust".into(),
            })),
            Filter::Exists {
                field: "tags".into(),
            },
            Filter::Exists {
                field: "nonexistent_field".into(),
            },
            Filter::IsNull {
                field: "nonexistent_field".into(),
            },
            Filter::IsNull {
                field: "category".into(),
            },
            Filter::Prefix {
                field: "category".into(),
                prefix: "inf".into(),
            },
            Filter::Prefix {
                field: "tags".into(),
                prefix: "serv".into(),
            },
            Filter::Prefix {
                field: "tags".into(),
                prefix: "ru".into(),
            },
            Filter::Regex {
                field: "category".into(),
                pattern: "^(infra|mem).*$".into(),
            },
            Filter::Regex {
                field: "tags".into(),
                pattern: "^(oss|mem)".into(),
            },
        ];

        for id in reg.fulltext_ids() {
            let backend = reg.get_fulltext(id).unwrap();
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("ft.idx");
            let art = backend.build(&docs, &path, &budget).unwrap();
            assert_eq!(art.doc_count, 4);
            let reader = backend.open(&art.path).unwrap();

            // English query: expired d2 must be excluded!
            let hits = reader.search_bm25("Rust storage", None, now, 10).unwrap();
            assert_eq!(hits.len(), 1, "engine={id}");
            assert_eq!(hits[0].doc_id, "d1", "engine={id}");

            // Chinese query: matches d3
            let zh_hits = reader.search_bm25("长期记忆", None, now, 10).unwrap();
            assert_eq!(zh_hits.len(), 1, "engine={id}");
            assert_eq!(zh_hits[0].doc_id, "d3", "engine={id}");

            // Every filter case must match the reference `Filter::matches_doc` Oracle 100%!
            for (f_idx, f) in filter_cases.iter().enumerate() {
                let expected: HashSet<String> = docs
                    .iter()
                    .filter(|d| f.matches_doc(d, now))
                    .map(|d| d.id.clone())
                    .collect();
                let set = reader.evaluate_filter(Some(f), now).unwrap();
                match set {
                    DocFilterSet::Allow(actual) => {
                        assert_eq!(
                            actual, expected,
                            "filter parity mismatch on engine={id}, case #{f_idx}: {f:?}"
                        );
                    }
                    DocFilterSet::All => panic!("expected Allow set for {id}"),
                }
            }
        }
    }

    #[test]
    fn test_all_vector_backends_parity_and_prefilter() {
        let reg = default_registry();
        let records = vec![
            VectorRecord {
                doc_id: "v1".into(),
                vector: vec![1.0, 0.0, 0.0, 0.0],
            },
            VectorRecord {
                doc_id: "v2".into(),
                vector: vec![0.9, 0.4, 0.0, 0.0],
            },
            VectorRecord {
                doc_id: "v3".into(),
                vector: vec![0.0, 0.0, 1.0, 0.0],
            },
        ];
        let query = vec![1.0, 0.0, 0.0, 0.0];
        let mut allow = HashSet::new();
        allow.insert("v2".to_string());
        allow.insert("v3".to_string());

        let budget = BuildBudget::default();
        for id in reg.vector_ids() {
            let backend = reg.get_vector(id).unwrap();
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("vec.idx");
            let art = backend
                .build(&records, 4, DistanceMetric::Cosine, &path, &budget)
                .unwrap();
            let reader = backend.open(&art.path).unwrap();
            assert_eq!(reader.len(), 3);

            let hits = reader.search(&query, 2, None).unwrap();
            assert_eq!(hits[0].doc_id, "v1", "engine={id}");
            assert_eq!(hits[1].doc_id, "v2", "engine={id}");

            let fhits = reader.search(&query, 2, Some(&allow)).unwrap();
            assert_eq!(fhits[0].doc_id, "v2", "engine={id}");
            assert!(!fhits.iter().any(|h| h.doc_id == "v1"), "engine={id}");
        }
    }
}
