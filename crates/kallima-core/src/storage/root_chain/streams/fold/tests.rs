use super::*;
use object_store::memory::InMemory;

#[tokio::test]
async fn point_coordinates_are_checked_and_share_one_frame_per_run() -> Result<()> {
    let store = Arc::new(StorageClient::new(Arc::new(InMemory::new()), None));
    let log = RootLog::bind(store.clone(), "run-coordinates").await?;
    let mut base = Compacted {
        through: 1,
        heads: BTreeMap::from([(1, 1)]),
        sum: Setsum::default(),
        runs: Vec::new(),
        output_sum: Setsum::default(),
    };
    for ids in [["a", "b", "c"], ["d", "e", "f"], ["g", "h", "i"]] {
        let ops = ids
            .into_iter()
            .map(|id| WalOp::Delete { id: id.into() })
            .collect();
        log.upload_run(&mut base, ops, None).await?;
    }
    let before = store.metrics().gets;
    let mut found = Vec::new();
    let hits = BTreeMap::from([
        ("a".into(), (0, 0)),
        ("c".into(), (0, 2)),
        ("h".into(), (2, 1)),
    ]);
    log.replay_hits(&base, hits, &mut |op| {
        if let WalOp::Delete { id } = op {
            found.push(id);
        }
    })
    .await?;
    assert_eq!(found, ["a", "c", "h"]);
    assert_eq!(store.metrics().gets - before, 2);
    for pos in [(0, 1), (1, 0), (0, u32::MAX), (u32::MAX, 0)] {
        let hits = BTreeMap::from([("a".into(), pos)]);
        assert!(matches!(
            log.replay_hits(&base, hits, &mut |_| {}).await,
            Err(KallimaError::CorruptArtifact(_))
        ));
    }
    // A negative probe cannot excuse broken run coverage.
    base.output_sum.0[0] ^= 1;
    assert!(matches!(
        log.replay_hits(&base, BTreeMap::new(), &mut |_| {}).await,
        Err(KallimaError::CorruptArtifact(_))
    ));
    Ok(())
}
