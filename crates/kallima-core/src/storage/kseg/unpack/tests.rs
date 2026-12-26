use super::*;

fn meta() -> SegmentMeta {
    SegmentMeta {
        schema_version: KSEG_SCHEMA_VERSION,
        seg_id: "bounded".into(),
        fulltext_engine: "none".into(),
        vector_engine: "none".into(),
        tokenizer_id: "default".into(),
        doc_count: 1,
        vector_count: 0,
        vector_dim: None,
        named_vector_spaces: Default::default(),
        edge_count: 0,
        distance_metric: DistanceMetric::Cosine,
        wal_seq: 1,
        built_at_ms: 0,
    }
}

fn entry(payload: &[u8], raw_len: u64, encoding: EntryEncoding) -> KsegEntrySpec {
    KsegEntrySpec {
        name: FT_ARTIFACT_FILE.into(),
        offset: 0,
        compressed_len: payload.len() as u64,
        raw_len,
        encoding,
        crc32: crc32fast::hash(payload),
    }
}

fn v2(payload: &[u8], entries: Vec<KsegEntrySpec>) -> Vec<u8> {
    let footer = KsegV2Footer {
        schema_version: KSEG_SCHEMA_VERSION,
        meta: meta(),
        entries,
        docs_ranges: None,
    };
    let footer = serde_json::to_vec(&footer).unwrap();
    let mut bytes = payload.to_vec();
    bytes.extend(&footer);
    bytes.extend(KSEG_V2_MAGIC);
    bytes.extend(KSEG_SCHEMA_VERSION.to_le_bytes());
    bytes.extend((payload.len() as u64).to_le_bytes());
    bytes.extend((footer.len() as u32).to_le_bytes());
    bytes.extend(crc32fast::hash(&footer).to_le_bytes());
    bytes
}

fn tar(files: &[(&str, &[u8])]) -> io::Result<Vec<u8>> {
    let enc = zstd::Encoder::new(Vec::new(), 1)?;
    let mut out = tar::Builder::new(enc);
    for &(name, payload) in files {
        let mut header = tar::Header::new_gnu();
        header.set_size(payload.len() as u64);
        header.set_mode(0o644);
        header.set_cksum();
        out.append_data(&mut header, name, payload)?;
    }
    out.into_inner()?.finish()
}

#[test]
fn planned_lengths_match_actual_files_for_both_writers_and_inputs() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let docs = [Document {
        id: "one".into(),
        text: Some("hello".repeat(12000)),
        ..Document::default()
    }];
    let ft = dir.join("ft");
    fs::create_dir_all(ft.join("nested"))?;
    let nested = format!("nested/{}", "x".repeat(120));
    fs::write(ft.join(&nested), vec![3u8; 10000])?;
    fs::write(ft.join("empty"), [])?;
    for legacy in [false, true] {
        let path = dir.join("segment.kseg");
        if legacy {
            pack_kseg_v1_legacy(&meta(), &docs, Some(&ft), None, &path)?;
        } else {
            pack_kseg(&meta(), &docs, Some(&ft), None, &path)?;
        }
        let object = fs::read(&path)?;
        let plan = KsegUnpackPlan::new(Cursor::new(&object), 1 << 20)?;
        let n = plan.expanded_len();
        assert!(matches!(
            KsegUnpackPlan::new(File::open(&path)?, n - 1),
            Err(KallimaError::ResourceExhausted {
                pool: "disk_cache",
                ..
            })
        ));
        let on_disk = KsegUnpackPlan::new(File::open(&path)?, n)?;
        assert_eq!(on_disk.expanded_len(), n);
        let a = dir.join(format!("a-{legacy}"));
        let b = dir.join(format!("b-{legacy}"));
        assert_eq!(plan.unpack_atomic(&a)?.seg_id, "bounded");
        assert_eq!(on_disk.unpack_atomic(&b)?.seg_id, "bounded");
        for target in [a, b] {
            assert_eq!(dir_size_bytes(&target), n);
            assert_eq!(target.join(KSEG_V2_FOOTER_CACHE_FILE).exists(), !legacy);
            assert_eq!(
                fs::read(target.join(FT_ARTIFACT_FILE).join(&nested))?,
                vec![3u8; 10000]
            );
        }
    }
    Ok(())
}

#[test]
fn v2_accounts_for_generated_metadata_even_without_a_meta_entry() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let payload = b"raw";
    let bytes = v2(payload, vec![entry(payload, 3, EntryEncoding::Raw)]);
    let size = (bytes.len() - KSEG_V2_TRAILER_LEN
        + serde_json::to_vec_pretty(&meta()).unwrap().len()) as u64;
    assert!(KsegUnpackPlan::new(Cursor::new(&bytes), size - 1).is_err());
    let plan = KsegUnpackPlan::new(Cursor::new(&bytes), size)?;
    assert_eq!(plan.expanded_len(), size);
    let target = dir.path().join("data");
    plan.unpack_atomic(&target)?;
    assert_eq!(dir_size_bytes(&target), size);
    assert_eq!(read_segment_meta(&target)?.seg_id, "bounded");
    Ok(())
}

#[test]
fn zstd_rejects_short_and_long_raw_lengths_without_writing_the_probe() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let payload = zstd::bulk::compress(&vec![4; 100_000], 1)?;
    let mut limited = Vec::new();
    assert!(copy_exact(&mut zstd::Decoder::new(&payload[..])?, &mut limited, 7).is_err());
    assert_eq!(limited, [4; 7]);
    for raw_len in [0, 3, 99_999, 100_001] {
        let spec = entry(&payload, raw_len, EntryEncoding::Zstd);
        assert!(extract_kseg_v2_entry_atomic(&spec, &payload, dir.path()).is_err());
        let bytes = v2(&payload, vec![spec]);
        let out = dir.path().join("whole");
        assert!(unpack_kseg_atomic(&bytes, &out).is_err());
        assert_eq!(fs::read_dir(dir.path())?.count(), 0);
    }
    Ok(())
}

#[test]
fn tar_checks_cumulative_sizes_before_opening_a_member() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let bytes = tar(&[("first", b"abc"), ("second", b"de")])?;
    assert!(tar_body(&bytes[..], Some(dir.path()), 4).is_err());
    assert_eq!(dir_size_bytes(dir.path()), 3);
    assert!(!dir.path().join("second").exists());
    let spec = entry(&bytes, 4, EntryEncoding::TarZstd);
    assert!(extract_kseg_v2_entry_atomic(&spec, &bytes, dir.path()).is_err());
    assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    let spec = entry(&bytes, 5, EntryEncoding::TarZstd);
    extract_kseg_v2_entry_atomic(&spec, &bytes, dir.path())?;
    assert_eq!(dir_size_bytes(&dir.path().join(FT_ARTIFACT_FILE)), 5);
    Ok(())
}

#[test]
fn legacy_stream_validates_members_and_rechecks_the_planned_limit() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("legacy");
    let meta = serde_json::to_vec(&meta()).unwrap();
    let small = tar(&[(SEG_META_FILE, &meta), (DOCS_JSONL_FILE, b"one")])?;
    fs::write(&path, &small)?;
    let planned = KsegUnpackPlan::new(File::open(&path)?, meta.len() as u64 + 3)?;
    let larger = tar(&[(SEG_META_FILE, &meta), (DOCS_JSONL_FILE, b"more")])?;
    fs::write(&path, larger)?;
    assert!(planned.unpack_atomic(&dir.path().join("expanded")).is_err());
    assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    let duplicate = tar(&[(SEG_META_FILE, &meta), (SEG_META_FILE, &meta)])?;
    let bad_meta = tar(&[(SEG_META_FILE, b"not JSON")])?;
    for bytes in [&duplicate[..], &bad_meta[..], &small[..small.len() - 1]] {
        assert!(KsegUnpackPlan::new(Cursor::new(bytes), 1 << 20).is_err());
    }
    Ok(())
}

#[test]
fn invalid_names_overflow_and_crc_never_publish() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let payload = b"raw";
    let spec = entry(payload, 3, EntryEncoding::Raw);
    for name in ["", ".", "..", "../other", "a/b", KSEG_V2_FOOTER_CACHE_FILE] {
        let mut bad = spec.clone();
        bad.name = name.into();
        assert!(extract_kseg_v2_entry_atomic(&bad, payload, dir.path()).is_err());
    }
    let mut overflow = spec.clone();
    overflow.offset = u64::MAX;
    let mut bad_crc = spec.clone();
    bad_crc.crc32 ^= 1;
    for entries in [
        vec![spec.clone(), spec],
        vec![overflow],
        vec![bad_crc],
        vec![entry(payload, 2, EntryEncoding::Raw)],
    ] {
        let bytes = v2(payload, entries);
        assert!(unpack_kseg_atomic(&bytes, &dir.path().join("target")).is_err());
        assert_eq!(fs::read_dir(dir.path())?.count(), 0);
    }
    Ok(())
}
