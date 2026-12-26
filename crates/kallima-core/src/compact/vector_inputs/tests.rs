use super::*;
use crate::observability::ObservabilityHub;
use crate::types::{DistanceMetric, NamedVectorSpaceMeta};

fn setup() -> Result<(tokio::runtime::Runtime, Inputs)> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let storage = Arc::new(StorageClient::from_config(&crate::StorageConfig::Memory)?);
    let memory = MemoryManager::new(32 << 20);
    storage.attach_runtime(
        memory.clone(),
        ObservabilityHub::new(&Default::default(), Arc::new(SystemClock)),
    );
    let inputs = rt.block_on(async { Inputs::new(storage, memory) })?;
    Ok((rt, inputs))
}

fn column(io: &Io, seg: usize, slots: &[i32], named: bool, sparse: bool) -> Result<Remote> {
    let count = slots.iter().filter(|&&i| i >= 0).count();
    let mut raw = DOCS_VEC_MAGIC.to_vec();
    for value in [1, 2, slots.len() as u32, count as u32] {
        raw.extend(value.to_le_bytes());
    }
    for &slot in slots {
        raw.extend(slot.to_le_bytes());
    }
    for i in 0..count {
        raw.extend((-0.0f32).to_le_bytes());
        raw.extend(((seg * 100 + i) as f32).to_le_bytes());
    }
    let raw_len = raw.len() as u64;
    let (name, encoding, wire) = if named {
        (
            named_docs_vec_file("title"),
            EntryEncoding::Zstd,
            zstd::bulk::compress(&raw, 1)?,
        )
    } else {
        (DOCS_VEC_FILE.to_owned(), EntryEncoding::Raw, raw)
    };
    let entry = KsegEntrySpec {
        name,
        offset: 17,
        raw_len,
        compressed_len: wire.len() as u64,
        encoding,
        crc32: crc32fast::hash(&wire),
    };
    let key = io.storage.key(&format!("input-{seg}-{named}"));
    let mut object = vec![11; 17];
    object.extend(wire);
    io.runtime
        .block_on(io.storage.put_overwrite(&key, object.into()))?;
    let footer = KsegV2Footer {
        schema_version: KSEG_SCHEMA_VERSION,
        entries: vec![entry.clone()],
        docs_ranges: None,
        meta: SegmentMeta {
            schema_version: KSEG_SCHEMA_VERSION,
            seg_id: seg.to_string(),
            fulltext_engine: String::new(),
            tokenizer_id: String::new(),
            vector_engine: String::new(),
            doc_count: slots.len(),
            vector_count: count,
            vector_dim: None,
            named_vector_spaces: [(
                "title".to_string(),
                NamedVectorSpaceMeta {
                    vector_dim: 2,
                    vector_count: count,
                },
            )]
            .into(),
            edge_count: 0,
            distance_metric: DistanceMetric::Cosine,
            wal_seq: 1,
            built_at_ms: 1,
        },
    };
    Remote::new(key, &entry, &footer, sparse)
}

#[test]
fn interleaved_slots_cross_batch_boundaries_without_reloading_windows() -> Result<()> {
    let (_rt, mut inputs) = setup()?;
    let root = tempfile::tempdir()?;
    // Swap adjacent physical slots. Dense columns need not be identity maps.
    let map = (0..64).map(|i| i ^ 1).collect::<Vec<i32>>();
    for seg in 0..100 {
        let input = column(&inputs.io, seg, &map, false, false)?;
        inputs.primary.insert(seg, Column::Remote(Box::new(input)));
    }
    inputs.io.slots = 128;
    inputs.io.rows = 128;
    let memory = inputs.io.memory.clone();
    let store = inputs.io.storage.clone();
    let before = store.metrics();
    for docs in [0..29, 29..64] {
        let mut live = Vec::new();
        let mut expected = Vec::new();
        for doc_idx in docs {
            for seg_idx in 0..100 {
                live.push(inputs.resolve(None, VectorSource::SegmentSlot { seg_idx, doc_idx })?);
                expected.extend((-0f32).to_le_bytes());
                expected.extend(((seg_idx * 100 + (doc_idx as usize ^ 1)) as f32).to_le_bytes());
            }
        }
        let slots = (0..live.len() as i32).collect::<Vec<_>>();
        let output = root.path().join("vectors");
        assert!(inputs.write(None, &slots, &live, 2, None, &output)?);
        assert_eq!(&fs::read(output)?[20 + live.len() * 4..], expected);
        assert!(memory.used_bytes() > 0 && memory.used_bytes() <= 100 * (128 + 128 + 20));
    }
    let after = store.metrics();
    assert_eq!(after.range_gets - before.range_gets, 100 * (2 + 4));
    assert_eq!(
        after.bytes_downloaded - before.bytes_downloaded,
        100 * (20 + 64 * 12)
    );
    drop(inputs);
    assert_eq!(memory.used_bytes(), 0);
    Ok(())
}

#[test]
fn sparse_inheritance_uses_exact_ranges_and_wal_overrides_are_independent() -> Result<()> {
    let (_rt, mut inputs) = setup()?;
    let dir = tempfile::tempdir()?;
    let primary = column(&inputs.io, 3, &[1, -1, 0], false, true)?;
    let named = column(&inputs.io, 3, &[-1, 0, 1], true, true)?;
    let named_wire = named.entry.compressed_len;
    inputs.primary.insert(3, Column::Remote(Box::new(primary)));
    inputs
        .named
        .entry("title".into())
        .or_default()
        .insert(3, Column::Remote(Box::new(named)));
    let mut dim = None;
    let mut dims = BTreeMap::new();
    let mut spaces = BTreeSet::new();
    inputs.configure(&mut dim, &mut dims, &mut spaces)?;
    let store = inputs.io.storage.clone();
    let before = store.metrics();
    let mut held = inputs
        .io
        .memory
        .try_reserve(MemoryPoolKind::CompactionSpill, 1024)?;
    let mut chunk = chunks::Chunk::new(&spaces, &mut held, 1024);
    let primary = [
        (
            "a".into(),
            VectorSource::SegmentSlot {
                seg_idx: 3,
                doc_idx: 2,
            },
        ),
        ("b".into(), VectorSource::SpillOffset { offset: 0, dim: 2 }),
    ]
    .into();
    let inherited = [("a".into(), (3, 2)), ("b".into(), (3, 1))].into();
    let named = [(
        "b".into(),
        [(
            "title".into(),
            VectorSource::SpillOffset { offset: 0, dim: 2 },
        )]
        .into(),
    )]
    .into();
    let vectors = chunks::Vectors {
        primary: &primary,
        named: &named,
        inherited: &inherited,
        dimension: dim,
        dimensions: &dims,
        spaces: &spaces,
    };
    for id in ["a", "b"] {
        let doc = Document {
            id: id.to_owned(),
            ..Default::default()
        };
        let row = vectors.row(Cow::Owned(doc), None, &mut inputs)?;
        assert!(chunk.push(row, Limits::default())?.is_none());
    }
    let spill = dir.path().join("spill");
    let patch = [1, 2, 3, 4, 5, 6, 7, 8];
    fs::write(&spill, patch)?;
    for (space, src, val) in [
        (None, &chunk.primary, 300f32),
        (Some("title"), &chunk.named["title"], 301f32),
    ] {
        let path = dir.path().join("out");
        assert!(inputs.write(space, &[0, 1], src, 2, Some(&spill), &path)?);
        let raw = fs::read(&path)?;
        assert_eq!(&raw[28..32], &(-0f32).to_le_bytes());
        assert_eq!(&raw[32..36], &val.to_le_bytes());
        assert_eq!(&raw[36..], &patch);
    }
    let after = store.metrics();
    assert_eq!(after.range_gets - before.range_gets, 4);
    assert_eq!(
        after.bytes_downloaded - before.bytes_downloaded,
        HEADER + 4 + 8 + named_wire
    );
    assert!(matches!(
        inputs.resolve(
            None,
            VectorSource::SegmentSlot {
                seg_idx: 3,
                doc_idx: 1
            }
        )?,
        VectorSource::None
    ));
    Ok(())
}

#[test]
fn malformed_slots_and_full_column_checksums_fail_closed() -> Result<()> {
    let (_rt, mut inputs) = setup()?;
    let io = &mut inputs.io;
    io.rows = 1024;
    io.slots = 1024;
    for slot in [-2, 2] {
        let mut malformed = column(io, 0, &[0, slot], false, false)?;
        assert!(matches!(
            malformed.resolve(io, 0, 1),
            Err(KallimaError::CorruptArtifact(_))
        ));
    }
    for named in [false, true] {
        let mut input = column(io, 1, &[0], named, false)?;
        input.entry.crc32 ^= 1;
        if named {
            assert!(matches!(
                input.resolve(io, 1, 0),
                Err(KallimaError::CorruptArtifact(_))
            ));
        } else {
            input.resolve(io, 1, 0)?;
            let page = io.runtime.block_on(input.page(io, input.row_page(io, 0)))?;
            assert!(matches!(
                input.accept_rows(page),
                Err(KallimaError::CorruptArtifact(_))
            ));
        }
    }
    assert_eq!(io.memory.used_bytes(), 0);
    Ok(())
}

#[test]
fn corrupt_absent_slot_cannot_drop_the_only_vector_before_crc_coverage() -> Result<()> {
    let (_rt, mut inputs) = setup()?;
    let io = &mut inputs.io;
    io.slots = 1024;
    for (seg, sparse) in [(0, false), (1, true)] {
        let mut input = column(io, seg, &[0], false, sparse)?;
        let mut file = io
            .runtime
            .block_on(io.storage.get_bytes(&input.key))?
            .unwrap()
            .to_vec();
        let first = (input.entry.offset + HEADER) as usize;
        file[first..first + 4].copy_from_slice(&(-1i32).to_le_bytes());
        io.runtime
            .block_on(io.storage.put_overwrite(&input.key, file.into()))?;
        assert!(matches!(
            input.resolve(io, seg, 0),
            Err(KallimaError::CorruptArtifact(_))
        ));
    }
    Ok(())
}

#[test]
fn local_raw_checks_slot_order_and_last_page_before_merge() -> Result<()> {
    let (_rt, inputs) = setup()?;
    let io = &inputs.io;
    let slots = (0..6000).collect::<Vec<i32>>();
    let input = column(io, 3, &slots, false, false)?;
    let bytes = io
        .runtime
        .block_on(io.storage.get_bytes(&input.key))?
        .unwrap();
    let raw = &bytes[input.entry.offset as usize..];
    let dir = tempfile::tempdir()?;
    let path = dir.path().join(DOCS_VEC_FILE);
    // Enough for the retained slot table and one 64 KiB checksum window.
    let memory = MemoryManager::new(90 << 10);
    for damage in 0..3 {
        let mut data = raw.to_vec();
        match damage {
            1 => data[DOCS_VEC_HEADER_SIZE..DOCS_VEC_HEADER_SIZE + 8].rotate_left(4),
            2 => *data.last_mut().unwrap() ^= 1,
            _ => {}
        }
        fs::write(&path, data)?;
        let mut reader =
            SegmentDocsVecFileReader::open_path_if_exists(&path, &memory, None)?.unwrap();
        let held = memory.used_bytes();
        if damage == 0 {
            memory.inject_oom_after(0);
            assert!(matches!(
                verify_local(&mut reader, &input.entry, &memory),
                Err(KallimaError::ResourceExhausted { .. })
            ));
            verify_local(&mut reader, &input.entry, &memory)?;
            let mut row = [0; 8];
            reader.read_raw_vector_bytes(0, &mut row)?;
            assert_eq!(&row[4..], &300f32.to_le_bytes());
        } else {
            assert!(matches!(
                verify_local(&mut reader, &input.entry, &memory),
                Err(KallimaError::CorruptArtifact(_))
            ));
        }
        assert_eq!(memory.used_bytes(), held);
    }
    assert_eq!(memory.used_bytes(), 0);
    Ok(())
}
