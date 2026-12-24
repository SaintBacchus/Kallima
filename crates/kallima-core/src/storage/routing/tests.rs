use super::*;
use object_store::memory::InMemory;
use std::collections::HashSet;
use std::sync::Arc;

#[test]
fn hash_vectors_pin_the_original_utf8_bytes() {
    // Calculated independently with integer arithmetic modulo 2^64.
    for (id, expected) in [
        ("", 0xb482_d8d7_d188_4f7e),
        ("a", 0xd212_316c_61c8_03f9),
        ("A", 0x670c_62ed_694d_2df2),
        (" a ", 0xff97_9b8a_2730_1543),
        ("Kallima", 0x62d4_c1af_f2bb_8583),
        ("雪🦋", 0xa134_d03b_d037_c225),
        ("a\0b", 0x8164_45d3_0fbd_62aa),
        ("\u{e9}", 0x9fe2_1eef_9e92_d9e1),
        ("e\u{301}", 0x0884_0b32_c581_99c5),
    ] {
        assert_eq!(hash_id(id), expected, "{id:?}");
    }
}

#[tokio::test]
async fn cuts_are_half_open_and_only_adjacent_partitions_can_merge() -> Result<()> {
    let store = Arc::new(StorageClient::new(Arc::new(InMemory::new()), None));
    let root = Directory::single(store.clone(), "logs", None).await?;
    assert_eq!(
        (root.epoch(), root.partition(0), root.partition(u64::MAX)),
        (0, 1, 1)
    );
    let first = root.split(1, 1).await?;
    let dir = first.split(first.partition(1), u64::MAX).await?;
    let (left, middle, right) = (dir.partition(0), dir.partition(1), dir.partition(u64::MAX));
    assert_eq!(dir.partition(u64::MAX - 1), middle);
    assert_eq!(first.partition(0), left);
    assert_eq!(
        HashSet::from([1, first.partition(1), left, middle, right]).len(),
        5
    );
    let ranges = dir.ranges().collect::<Vec<_>>();
    assert_eq!(ranges.len(), 3);
    assert!(matches!(ranges[0].end, Upper::Exclusive(1)));
    assert!(matches!(ranges[1].end, Upper::Exclusive(u64::MAX)));
    assert!(matches!(ranges[2].end, Upper::Top));

    let puts = store.metrics().puts;
    for (parent, cut) in [
        (left, 0),
        (left, 1),
        (middle, 0),
        (middle, 1),
        (middle, u64::MAX),
        (right, u64::MAX),
        (1, 2),
    ] {
        assert!(dir.split(parent, cut).await.is_err());
    }
    assert!(dir.merge(left, right).await.is_err());
    assert!(dir.merge(middle, middle).await.is_err());
    assert_eq!(store.metrics().puts, puts);

    let split = dir.split(middle, 1 << 63).await?;
    assert_eq!(split.route("Kallima"), split.partition(1));
    assert_eq!(split.route("雪🦋"), split.partition(1 << 63));
    assert_ne!(split.route("雪🦋"), split.route("Kallima"));
    let merged = split.merge(left, split.partition(1)).await?;
    assert_eq!(merged.route("Kallima"), merged.partition(0));
    assert_eq!(merged.route("雪🦋"), split.route("雪🦋"));
    assert_eq!(merged.partition(u64::MAX), right);
    assert_eq!(merged.epoch(), 4);
    Ok(())
}

#[tokio::test]
async fn edits_copy_only_touched_pages_and_old_roots_reopen(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let objects = Arc::new(InMemory::new());
    let client = || Arc::new(StorageClient::new(objects.clone(), None));
    let store = client();
    let generation = Some("r-7");
    let mut dir = Directory::single(store.clone(), "logs", generation).await?;
    let mut history = Vec::new();
    let mut seen = HashSet::from([1]);
    let mut ids = vec![1];

    // Isolate one more singleton on each edit, always splitting the largest range.
    for cut in 1..100 {
        let puts = store.metrics().puts;
        dir = dir.split(ids.pop().ok_or("missing parent")?, cut).await?;
        assert!((1..=2).contains(&(store.metrics().puts - puts)));
        for hash in [cut - 1, cut] {
            let id = dir.partition(hash);
            assert!(seen.insert(id), "partition {id} was reused");
            ids.push(id);
        }
        assert_eq!(dir.epoch(), cut);
        assert!(dir.ranges().map(|r| r.partition).eq(ids.iter().copied()));
        if matches!(cut, 1 | 31 | 32 | 63 | 64 | 99) {
            history.push((serde_json::to_vec(dir.root())?, ids.clone()));
        }
    }

    // Folding from the left also exercises merges across leaf boundaries.
    while ids.len() > 1 {
        let puts = store.metrics().puts;
        dir = dir.merge(ids[0], ids[1]).await?;
        assert!((1..=2).contains(&(store.metrics().puts - puts)));
        let merged = dir.partition(0);
        assert!(seen.insert(merged));
        ids.splice(..2, [merged]);
        assert!(dir.ranges().map(|r| r.partition).eq(ids.iter().copied()));
    }
    assert_eq!(dir.epoch(), 198);
    assert_eq!(dir.partition(u64::MAX), ids[0]);

    for (bytes, expected) in history {
        let root = serde_json::from_slice(&bytes)?;
        let old = Directory::open(client(), "logs", generation, root).await?;
        assert_eq!(old.epoch() + 1, expected.len() as u64);
        assert_eq!(old.ranges().count(), expected.len());
        for (i, range) in old.ranges().enumerate() {
            assert_eq!(range.start, i as u64);
            assert_eq!(range.partition, expected[i]);
            assert_eq!(old.partition(range.start), expected[i]);
            if i + 1 == expected.len() {
                assert!(matches!(range.end, Upper::Top));
                assert_eq!(old.partition(u64::MAX), expected[i]);
            } else {
                assert!(matches!(range.end, Upper::Exclusive(end) if end == i as u64 + 1));
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn malformed_or_damaged_pages_never_produce_a_partial_view(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    use crate::storage::fault_inject::{FailpointKind, FaultAction, FaultRule};

    let store = Arc::new(StorageClient::new(Arc::new(InMemory::new()), None));
    let dir = Directory::single(store.clone(), "logs", None)
        .await?
        .split(1, 8)
        .await?;
    let open = |root| Directory::open(store.clone(), "logs", None, root);
    let root = dir.root();
    let original = dir.ranges().collect::<Vec<_>>();
    assert_eq!(
        serde_json::to_string(&original)?,
        r#"[{"start":0,"end":{"exclusive":8},"partition":2},{"start":8,"end":"top","partition":3}]"#
    );

    let gets = store.metrics().gets;
    let mut bad = root.clone();
    bad.hash = "other".into();
    assert!(matches!(
        open(bad).await,
        Err(KallimaError::UnsupportedManifest(_))
    ));
    assert!(
        Directory::open(store.clone(), "logs", Some("r-1"), root.clone())
            .await
            .is_err()
    );
    assert!(Directory::open(store.clone(), "other", None, root.clone())
        .await
        .is_err());
    assert!(Directory::single(store.clone(), "logs", Some("r-invalid"))
        .await
        .is_err());
    let mut bad = root.clone();
    bad.pages[0].id = "../untrusted".into();
    bad.directory_crc32 = bad.checksum();
    assert!(open(bad).await.is_err());
    assert_eq!(store.metrics().gets, gets);

    for action in [
        FaultAction::NotFound,
        FaultAction::FlipBitRead {
            byte_offset: 2,
            bit_mask: 1,
        },
    ] {
        store
            .fault_injector()
            .add_rule(FaultRule::once(FailpointKind::ReadGet, action));
        assert!(matches!(
            open(root.clone()).await,
            Err(KallimaError::CorruptArtifact(_))
        ));
    }
    // Recompute the checksum of each malformed page to exercise semantic validation.
    let mut bad = root.clone();
    bad.next_partition += 1;
    bad.directory_crc32 = bad.checksum();
    assert!(open(bad).await.is_err());
    for index in 0..6 {
        let mut rows = original.clone();
        match index {
            0 => rows[1].start = 7,
            1 => rows[1].start = 9,
            2 => rows[0].end = Upper::Exclusive(0),
            3 => rows[1].end = Upper::Exclusive(u64::MAX),
            4 => rows[1].partition = rows[0].partition,
            _ => rows[0].start = 1,
        }
        let mut bad = root.clone();
        bad.pages[0] = root.stage(&store, &rows).await?;
        bad.directory_crc32 = bad.checksum();
        assert!(matches!(
            open(bad).await,
            Err(KallimaError::CorruptArtifact(_))
        ));
    }
    assert_eq!(
        open(root.clone()).await?.ranges().collect::<Vec<_>>(),
        original
    );
    Ok(())
}

#[tokio::test]
async fn partial_split_keeps_the_old_root_and_retry_reuses_untouched_pages() -> Result<()> {
    use crate::storage::fault_inject::{FailpointKind, FaultAction, FaultRule};

    let store = Arc::new(StorageClient::new(Arc::new(InMemory::new()), None));
    let mut dir = Directory::single(store.clone(), "logs", None).await?;
    for cut in 1..48 {
        dir = dir.split(dir.partition(cut), cut).await?;
    }
    assert_eq!(dir.pages.len(), 2);
    let parent = dir.partition(48);
    store.fault_injector().add_rule(
        FaultRule::once(FailpointKind::RoutingPagePut, FaultAction::AlreadyExists)
            .with_skip_hits(1),
    );
    assert!(matches!(
        dir.split(parent, 48).await,
        Err(KallimaError::AlreadyExists(_))
    ));
    let cold = Directory::open(store.clone(), "logs", None, dir.root().clone()).await?;
    assert!(cold.ranges().eq(dir.ranges()));
    let before = store.metrics();
    let next = cold.split(parent, 48).await?;
    assert_eq!(store.metrics().gets, before.gets);
    assert_eq!(store.metrics().puts - before.puts, 2);
    assert_eq!(next.root().pages[0], dir.root().pages[0]);
    assert!(Arc::ptr_eq(&cold.pages[0], &next.pages[0]));
    assert_eq!(next.pages.len(), 3);
    assert_ne!(next.partition(48), parent);
    Ok(())
}

#[tokio::test]
async fn substituting_a_valid_old_page_cannot_revive_a_retired_partition() -> Result<()> {
    let store = Arc::new(StorageClient::new(Arc::new(InMemory::new()), None));
    let initial = Directory::single(store.clone(), "logs", None).await?;
    let split = initial.split(1, 8).await?;
    let merged = split.merge(2, 3).await?;
    let mut stale = merged.root().clone();
    stale.pages.clone_from(&initial.root().pages);
    let gets = store.metrics().gets;
    assert!(Directory::open(store.clone(), "logs", None, stale.clone())
        .await
        .is_err());
    assert_eq!(gets, store.metrics().gets);
    stale.directory_crc32 = stale.checksum();
    assert!(Directory::open(store, "logs", None, stale).await.is_err());
    Ok(())
}
