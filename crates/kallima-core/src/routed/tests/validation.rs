use super::*;
use crate::ValidityScope::All;
use FailpointKind::ReadGet;

async fn seeded(store: &Arc<StorageClient>) -> Result<RoutedWriter> {
    let mut writer = start(store).await?;
    writer.enable_incremental_validation();
    writer
        .write(&[LEFT, RIGHT].map(|id| put(id, WriteCondition::None)), 10)
        .await?;
    Ok(writer)
}

#[tokio::test]
async fn fresh_evidence_skips_only_complete_unrelated_batches_and_never_audits() -> TestResult {
    let store = client(&Arc::new(InMemory::new()));
    let writer = seeded(&store).await?;
    let key = store
        .list_prefix(&store.ns_prefix(NS))
        .await?
        .into_iter()
        .find(|p| p.as_ref().contains("/streams/3/"))
        .ok_or("missing right stream")?;
    let trap = || {
        store.fault_injector().add_rule(
            FaultRule::once(ReadGet, FaultAction::NotFound).with_key_contains(key.to_string()),
        )
    };
    trap();
    let receipt = writer
        .write(&[put("other", WriteCondition::None)], 20)
        .await?;
    assert_eq!(receipt.wal_seq, 2);
    assert_eq!(store.fault_injector().fired_count(ReadGet), 0);
    // A possible match reads all siblings even if the requested ID is in stream 2.
    let view = writer.lazy_snapshot(21, All).await?;
    assert!(view.get(LEFT).await.is_err());
    assert_eq!(store.fault_injector().fired_count(ReadGet), 1);
    assert_eq!(view.get(LEFT).await?.ok_or("missing")?.updated_at_ms, 10);
    trap();
    assert!(writer.root_log().latest().await.is_err());
    let full = writer.snapshot(21, All).await?;
    let checkpoint = writer
        .log
        .prepare(Some(full.root()), &full.directory, true)?;
    trap();
    assert!(writer.log.commit(&checkpoint).await.is_err());
    let root = writer.log.commit(&checkpoint).await?;
    assert_eq!(root.checkpoint_epoch(), full.root().epoch());
    trap();
    assert!(writer.recover(checkpoint.bytes()).await.is_err());
    assert_eq!(writer.recover(checkpoint.bytes()).await?, root);
    Ok(())
}

#[tokio::test]
async fn replaced_missing_and_late_fragments_cannot_publish_through_cached_validation() -> TestResult
{
    let store = client(&Arc::new(InMemory::new()));
    let writer = seeded(&store).await?;
    let key = store
        .list_prefix(&store.ns_prefix(NS))
        .await?
        .into_iter()
        .find(|p| p.as_ref().contains("/streams/3/"))
        .ok_or("missing right stream")?;
    let original = store.get_bytes(&key).await?.ok_or("missing fragment")?;
    let batch = writer
        .prepare(&[put("new", WriteCondition::None)], 20)
        .await?;
    let mut damaged = original.to_vec();
    damaged[4] ^= 1;
    store.put_overwrite(&key, damaged.into()).await?;
    assert!(matches!(
        writer.commit(&batch).await,
        Err(KallimaError::CorruptArtifact(_))
    ));
    store.delete_key(&key).await?;
    assert!(matches!(
        writer.commit(&batch).await,
        Err(KallimaError::CorruptArtifact(_))
    ));
    store.put_create(&key, original).await?;
    let fault = FailpointKind::ManifestCasResponse;
    store.fault_injector().add_rule(FaultRule::once(
        fault,
        FaultAction::StorageError("lost".into()),
    ));
    assert_eq!(writer.commit(&batch).await?.wal_seq, 2);
    assert_eq!(store.fault_injector().fired_count(fault), 1);
    assert_eq!(
        writer
            .recover(batch.proposal_bytes().ok_or("missing intent")?)
            .await?
            .wal_seq(),
        2
    );
    assert_eq!(writer.replay().await?.1.len(), 3);
    Ok(())
}
