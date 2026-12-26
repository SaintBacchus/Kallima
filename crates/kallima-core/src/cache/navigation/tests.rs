use super::*;
use crate::index::spi::{BuildBudget, VectorBackend};
use crate::index::vector::ivf_rabitq::IvfRabitqVectorBackend;
use crate::storage::kcol::write_kcol;
use crate::storage::kseg::{
    pack_staged_segment_with_extension, parse_kseg_v2_footer, parse_kseg_v2_trailer,
    unpack_kseg_atomic, SegmentMeta, KSEG_SCHEMA_VERSION,
};
use crate::types::{Document, NamedVectorSpaceMeta, VectorRecord};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fs;

struct Fixture {
    view: Manifest,
    inputs: Vec<(KsegV2Footer, Vec<u8>)>,
    bytes: Bytes,
    crc: u32,
}

fn vector(i: usize) -> Vec<f32> {
    (0..32)
        .map(|j| ((i * 11 + j * 17 + i * j) % 131) as f32 - 65.)
        .collect()
}

fn fixture(space: Option<&str>, memory: &Arc<MemoryManager>) -> Result<Fixture> {
    let mut view = Manifest::new_empty("nav", 1);
    view.epoch = 9;
    view.generation = Some("r-2".into());
    if let Some(s) = space {
        view.named_vector_dims.insert(s.to_string(), 32);
    } else {
        view.vector_dim = Some(32);
    }
    let tmp = tempfile::tempdir()?;
    let mut inputs = Vec::new();
    let mut pending = Writer::new(view.clone(), memory.clone());
    let mut bytes = Bytes::new();
    for (n, threshold) in [usize::MAX, 0].into_iter().enumerate() {
        let id = format!("s{n}");
        let path = tmp.path().join(&id);
        let backend = IvfRabitqVectorBackend::new_4bit().with_hierarchical_threshold(threshold);
        let engine = backend.engine_id().to_owned();
        let rows = (0..1024)
            .map(|i| VectorRecord {
                doc_id: format!("doc-{i:04}"),
                vector: vector(i + n),
            })
            .collect::<Vec<_>>();
        backend.build(
            &rows,
            32,
            view.distance_metric,
            &path,
            &BuildBudget::default(),
        )?;
        let index = std::fs::read(&path)?;
        let hdr = KrbqHeader::parse(&index)?;
        assert_eq!(hdr.is_hierarchical(), n == 1);
        let mut segment = SegmentRef {
            seg_id: id.clone(),
            vector_engine: engine.clone(),
            fulltext_engine: "none".into(),
            tokenizer_id: "none".into(),
            size_bytes: 0,
            doc_count: rows.len(),
            level: 0,
            del_gen: 0,
            deleted_count: 0,
            // Never use the primary partition count for a named space.
            vector_nlist: Some(if space.is_some() { 0 } else { hdr.nlist }),
            scalar_summary: None,
            docs_tail_bytes: None,
        };
        let meta = SegmentMeta {
            schema_version: KSEG_SCHEMA_VERSION,
            seg_id: id,
            vector_engine: engine,
            fulltext_engine: "none".into(),
            tokenizer_id: "none".into(),
            doc_count: rows.len(),
            vector_dim: view.vector_dim,
            vector_count: if space.is_none() { rows.len() } else { 0 },
            named_vector_spaces: space
                .into_iter()
                .map(|name| {
                    (
                        name.to_string(),
                        NamedVectorSpaceMeta {
                            vector_count: rows.len(),
                            vector_dim: 32,
                        },
                    )
                })
                .collect(),
            edge_count: 0,
            distance_metric: view.distance_metric,
            wal_seq: 1,
            built_at_ms: 1,
        };
        let kcol = tmp.path().join("docs.kcol");
        let host = tmp.path().join("out.kseg");
        let docs = rows
            .iter()
            .map(|row| Document {
                id: row.doc_id.clone(),
                ..Default::default()
            })
            .collect::<Vec<_>>();
        write_kcol(&docs, &kcol)?;
        let named: BTreeMap<_, _> = space
            .into_iter()
            .map(|name| (name.to_string(), (Some(path.clone()), None)))
            .collect();
        let charged = Cell::new(0);
        let packed = pack_staged_segment_with_extension(
            &meta,
            &kcol,
            None,
            None,
            space.is_none().then_some(path.as_path()),
            None,
            &named,
            &host,
            |growth| {
                charged.set(charged.get() + growth);
                Ok(())
            },
            |footer, offset, original| {
                segment.size_bytes = original;
                Writer::output(
                    &mut pending,
                    &segment,
                    footer,
                    std::iter::once((space, path.as_path())),
                    (n == 1).then_some(offset),
                    &mut view.navigation,
                )
            },
        )?;
        segment.size_bytes = packed.size_bytes;
        assert_eq!(charged.get(), packed.size_bytes);
        view.segments.push(segment);
        let mut object = fs::read(&host)?;
        let (offset, len, crc) = parse_kseg_v2_trailer(&object).unwrap();
        let footer = parse_kseg_v2_footer(&object[offset as usize..][..len as usize], crc)?;
        let spec = footer.entry(&artifact_name(space)).unwrap();
        assert_eq!(&object[spec.offset as usize..spec.end() as usize], index);
        if n == 0 {
            assert_eq!(spec.end(), offset);
            assert!(view.navigation.is_empty());
        } else {
            let (_, hint) = view.navigation_for(space).unwrap();
            assert_eq!(hint.offset, spec.end());
            assert_eq!(hint.offset + hint.len, offset);
            bytes = Bytes::copy_from_slice(&object[hint.offset as usize..offset as usize]);
            assert_eq!(crc32fast::hash(&bytes), hint.crc32);
            // Even with a broken hint, full unpack validates the original entries.
            object[hint.offset as usize] ^= 1;
            let unpacked = tmp.path().join("recovered");
            unpack_kseg_atomic(&object, &unpacked)?;
            assert_eq!(fs::read(unpacked.join(artifact_name(space)))?, index);
            assert_eq!(fs::read(unpacked.join("docs.kcol"))?, fs::read(&kcol)?);
        }
        inputs.push((footer, index));
    }
    let crc = view.navigation[0].crc32;
    Ok(Fixture {
        view,
        inputs,
        bytes,
        crc,
    })
}

type Leaf = (usize, u64, u32, u32, u32);

fn leaves(prefix: &[u8], index: &[u8], q: &[f32]) -> Result<Vec<Leaf>> {
    let coarse = KrbqCoarseIndex::from_prefix_bytes(prefix)?;
    let pq = coarse.prepare_query(q)?;
    let nprobe = coarse.default_nprobe(0.16);
    if !coarse.header.is_hierarchical() {
        return Ok(coarse
            .rank_partitions(&pq)
            .into_iter()
            .take(nprobe)
            .map(|(id, base, norm)| {
                let d = coarse.directory[id];
                (id, d.offset, d.byte_len, base.to_bits(), norm.to_bits())
            })
            .collect());
    }
    let groups = coarse.rank_l1_groups_filtered(&pq, None).0;
    let mut blocks = Vec::new();
    for (id, _) in groups.into_iter().take(coarse.default_l1_probe()) {
        let group = coarse.l1_groups[id];
        let start = group.l2_block_off as usize;
        blocks.push(coarse.parse_l2_block(id, &index[start..start + group.l2_block_len as usize])?);
    }
    Ok(coarse
        .rank_l2_leaves_filtered(&pq, &blocks, None)
        .0
        .into_iter()
        .take(nprobe)
        .map(|l| {
            (
                l.leaf_id,
                l.dir.offset,
                l.dir.byte_len,
                l.c_base.to_bits(),
                l.q_res_norm.to_bits(),
            )
        })
        .collect())
}

#[test]
fn original_coarse_bytes_preserve_exact_leaf_order_offsets_and_scores() -> Result<()> {
    let memory = MemoryManager::new(16 << 20);
    for space in [None, Some("title")] {
        let f = fixture(space, &memory)?;
        let dir = Directory::open(
            &f.view,
            space,
            f.bytes.clone(),
            f.bytes.len() as u64,
            f.crc,
            &memory,
        )?;
        for (i, (footer, index)) in f.inputs.iter().enumerate() {
            let prefix = dir.prefix(&f.view.segments[i], footer).unwrap();
            let direct = &index[..KrbqHeader::parse(index)?.coarse_prefix_bytes()];
            assert_eq!(prefix, direct);
            for q in [vector(0), vector(17), vector(63), vec![0.; 32]] {
                let expected = leaves(direct, index, &q)?;
                assert!(!expected.is_empty());
                assert_eq!(leaves(prefix, index, &q)?, expected);
            }
        }
        drop(dir);
        drop(f);
        assert_eq!(memory.used_bytes(), 0);
    }
    Ok(())
}

#[test]
fn changed_snapshot_corruption_or_missing_entries_never_reuse_stale_routes() -> Result<()> {
    let memory = MemoryManager::new(16 << 20);
    let f = fixture(None, &memory)?;
    let len = f.bytes.len() as u64;
    let old = Directory::open(&f.view, None, f.bytes.clone(), len, f.crc, &memory)?;
    let mut changed = Vec::new();
    for change in 0..7 {
        let mut view = f.view.clone();
        match change {
            0 => view.generation = Some("r-3".into()),
            1 => view.epoch += 1,
            2 => view.segments[0].del_gen += 1,
            3 => view.segments[0].deleted_count += 1,
            4 => view.segments.swap(0, 1),
            5 => view.namespace_id = "other".into(),
            _ => view.compacted_wal_seq += 1,
        }
        changed.push(view);
    }
    for view in &changed {
        assert!(Directory::open(view, None, f.bytes.clone(), len, f.crc, &memory).is_err());
    }
    assert!(old
        .prefix(&changed[2].segments[0], &f.inputs[0].0)
        .is_none());
    let mut wrong = f.inputs[0].0.clone();
    wrong
        .entries
        .iter_mut()
        .find(|e| e.name == VEC_ARTIFACT_FILE)
        .unwrap()
        .crc32 ^= 1;
    assert!(old.prefix(&f.view.segments[0], &wrong).is_none());
    assert!(Directory::open(&f.view, Some("title"), f.bytes.clone(), len, f.crc, &memory).is_err());
    assert!(Directory::open(&f.view, None, f.bytes.clone(), len + 1, f.crc, &memory).is_err());
    let mut bad = f.bytes.to_vec();
    let offset = old.records["s1"].prefix.start;
    bad[offset] ^= 1;
    let bad_crc = crc32fast::hash(&bad);
    for crc in [f.crc, bad_crc] {
        assert!(Directory::open(&f.view, None, bad.clone().into(), len, crc, &memory).is_err());
    }
    let before = memory.used_bytes();
    memory.inject_oom_after(0);
    assert!(matches!(
        Directory::open(&f.view, None, f.bytes.clone(), len, f.crc, &memory),
        Err(KallimaError::ResourceExhausted { .. })
    ));
    assert_eq!(memory.used_bytes(), before);

    for corrupt in 0..5 {
        let mut view = f.view.clone();
        let hint = &mut view.navigation[0];
        match corrupt {
            0 => hint.host = usize::MAX,
            1 => hint.len = u64::MAX,
            2 => hint.offset = u64::MAX,
            3 => hint.epoch += 1,
            _ => hint.len = 0,
        }
        assert!(view.navigation_for(None).is_none());
    }
    let mut raw = serde_json::to_value(&f.view).unwrap();
    for broken in [
        serde_json::json!([{"version":999}]),
        serde_json::json!({"type":"unknown"}),
        serde_json::Value::Null,
    ] {
        raw["navigation"] = broken;
        let parsed = serde_json::from_value::<Manifest>(raw.clone()).unwrap();
        assert_eq!(parsed.segments, f.view.segments);
        assert!(parsed.navigation.is_empty());
    }
    Ok(())
}

#[test]
fn no_extension_for_single_output_missing_columns_or_admission_failure() -> Result<()> {
    let memory = MemoryManager::new(16 << 20);
    let f = fixture(None, &memory)?;
    let mut view = f.view.clone();
    view.segments.clear();
    view.navigation.clear();
    let mut hints = Vec::new();
    for case in 0..3 {
        let mut writer = Writer::new(view.clone(), memory.clone());
        if case == 1 {
            memory.inject_oom_after(0);
        }
        let mut last = case == 0;
        for (segment, (footer, _)) in f.view.segments.iter().zip(&f.inputs) {
            let result = Writer::output(
                &mut writer,
                segment,
                footer,
                std::iter::empty(),
                last.then_some(1000),
                &mut hints,
            )?;
            assert!(result.is_empty() && hints.is_empty());
            if last {
                break;
            }
            last = true;
        }
        assert!(writer.is_none());
        assert_eq!(memory.used_bytes(), 0);
    }
    Ok(())
}
