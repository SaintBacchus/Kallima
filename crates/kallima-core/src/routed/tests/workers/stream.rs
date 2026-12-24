//! A serializable checkpoint is an upload hint, never a visibility grant.
use super::*;
use crate::storage::root_chain::{BulkImportOptions, MaintenanceBudget, MaintenancePool};

fn setup(parallelism: usize) -> Result<(BulkImportOptions, MaintenancePool)> {
    let cfg = crate::config::RuntimeConfig {
        query_cpu_threads: 1,
        bg_cpu_threads: 2,
        ..Default::default()
    };
    let options = BulkImportOptions {
        executor: Arc::new(crate::runtime::RuntimeExecutor::new(&cfg, None)?),
        cuts: vec!["m".into(), "n".into(), "p".into()],
        max_rows: 2,
        max_bytes: BYTES,
        parallelism,
    };
    let pool = MaintenancePool::new(MaintenanceBudget {
        jobs: 1,
        scratch_bytes: BYTES,
        read_bytes_per_sec: 1 << 30,
        write_bytes_per_sec: 1 << 30,
    })?;
    Ok((options, pool))
}

fn row(id: &str) -> Document {
    Document {
        id: id.into(),
        text: Some(format!("body {id}")),
        vector: Some(vec![1., 0.]),
        ..Default::default()
    }
}

fn read(group: usize) -> Result<Vec<Document>> {
    Ok(match group {
        0 => vec![row("a"), row(LEFT)],
        1 => vec![row("m")],
        2 => vec![],
        3 => vec![row(RIGHT)],
        _ => return Err(KallimaError::InvalidArgument("unexpected group".into())),
    })
}

#[tokio::test]
async fn stream_resume_reuses_verified_runs_after_crash_and_cold_publication() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let writer = start(&store).await?;
    let (opts, shared) = setup(2)?;
    let mut saved = Bytes::new();
    let mut reads = vec![];
    let mut checkpoints = 0;
    let status = writer
        .prepare_stream_import(
            StreamImport::new("source", 10)?,
            opts.clone(),
            &shared,
            |i| {
                reads.push(i);
                read(i)
            },
            |cp| {
                saved = cp;
                checkpoints += 1;
                if checkpoints == 2 {
                    return Err(KallimaError::Storage("lost coordinator".into()));
                }
                Ok(())
            },
        )
        .await;
    assert!(matches!(status, Err(KallimaError::Storage(_))));
    assert_eq!(reads, [0, 1]);
    assert_eq!(shared.usage(), (0, 0));
    assert_eq!(runs(&store).await?.len(), 2);
    assert!(writer.log.active_build().await?.is_none());
    assert!(writer.replay().await?.1.is_empty());

    let cold = RoutedWriter::open(client(&objects), NS).await?;
    let resume = || StreamImport::resume(saved.clone(), "source", 10);
    assert!(StreamImport::resume(saved.clone(), "different", 10).is_err());
    assert!(StreamImport::resume(saved.clone(), "source", 11).is_err());
    let mut bad = saved.to_vec();
    bad[0] ^= 1;
    assert!(StreamImport::resume(bad.into(), "source", 10).is_err());
    let mut wrong = opts.clone();
    wrong.max_bytes -= 1;
    assert!(matches!(
        cold.prepare_stream_import(resume()?, wrong, &shared, read, |_| Ok(()))
            .await,
        Err(KallimaError::PreconditionFailed(_))
    ));
    let changed = |i| {
        let mut rows = read(i)?;
        if i == 0 {
            rows[0].text = Some("changed".into());
        }
        Ok(rows)
    };
    assert!(matches!(
        cold.prepare_stream_import(resume()?, opts.clone(), &shared, changed, |_| Ok(()))
            .await,
        Err(KallimaError::PreconditionFailed(_))
    ));
    // Unregistered objects can disappear. Retain the other upload and
    // reproduce only the lost run and the new nonempty range.
    let lost = runs(&store).await?.pop_first().ok_or("missing run")?;
    store
        .delete_key(&store.key(&format!("ns/{NS}/{lost}")))
        .await?;
    let prior = runs(&store).await?;
    let mut completed = Bytes::new();
    let before = cold.store.metrics().puts;
    let prepared = cold
        .prepare_stream_import(resume()?, opts.clone(), &shared, read, |cp| {
            completed = cp;
            Ok(())
        })
        .await?;
    assert_eq!(cold.store.metrics().puts - before, 2);
    let all = runs(&store).await?;
    assert_eq!(all.len(), 3);
    assert!(prior.is_subset(&all));
    let retried = cold
        .prepare_stream_import(
            StreamImport::resume(completed.clone(), "source", 10)?,
            opts.clone(),
            &shared,
            read,
            |_| Ok(()),
        )
        .await?;
    assert_eq!(retried.ticket(), prepared.ticket());
    assert_eq!(runs(&store).await?, all);
    let ticket = transfer(prepared.ticket())?;
    let private = cold.log.register_bulk_import(&prepared).await?;
    assert_eq!(cold.log.register_bulk_import(&prepared).await?, private);
    assert!(writer.replay().await?.1.is_empty());
    assert!(cold
        .prepare_stream_import(
            StreamImport::resume(completed, "source", 10)?,
            opts,
            &shared,
            read,
            |_| Ok(())
        )
        .await
        .is_err());
    let next = RoutedWriter::open(client(&objects), NS).await?;
    next.store.fault_injector().add_rule(FaultRule::once(
        FailpointKind::ManifestCasResponse,
        FaultAction::StorageError("lost response".into()),
    ));
    let root = next.log.publish_build(&ticket).await?;
    assert_eq!(next.log.publish_build(&ticket).await?, root);
    assert_eq!(root.run_count(), 3);
    assert_eq!(root.wal_seq(), 1);
    let docs = writer.replay().await?.1;
    assert_eq!(docs.len(), 4);
    for id in ["a", LEFT, "m", RIGHT] {
        assert_eq!(docs[id].updated_at_ms, 10);
        assert_eq!(docs[id].text, row(id).text);
    }
    Ok(())
}

#[tokio::test]
async fn stream_rejects_duplicate_wrong_range_overflow_and_stale_roots() -> TestResult {
    let objects = Arc::new(InMemory::new());
    let store = client(&objects);
    let writer = start(&store).await?;
    let (opts, shared) = setup(1)?;
    for group in [
        vec![row("a"), row("a")],
        vec![row("m")],
        vec![row("a"), row("b"), row("c")],
        vec![],
    ] {
        assert!(matches!(
            writer
                .prepare_stream_import(
                    StreamImport::new("source", 10)?,
                    opts.clone(),
                    &shared,
                    |_| Ok(group.clone()),
                    |_| Ok(())
                )
                .await,
            Err(KallimaError::InvalidArgument(_))
        ));
    }
    assert!(runs(&store).await?.is_empty());
    let quota = NamespaceQuota {
        max_docs: Some(2),
        ..Default::default()
    };
    let limited = RoutedWriter::open_with(store.clone(), NS, quota, None).await?;
    assert!(matches!(
        limited
            .prepare_stream_import(
                StreamImport::new("source", 10)?,
                opts.clone(),
                &shared,
                read,
                |_| Ok(())
            )
            .await,
        Err(KallimaError::QuotaExceeded {
            resource: "max_docs",
            ..
        })
    ));
    let mismatch = |i| {
        let mut rows = read(i)?;
        if i == 1 {
            rows[0].vector = Some(vec![1., 0., 0.]);
        }
        Ok(rows)
    };
    assert!(matches!(
        writer
            .prepare_stream_import(
                StreamImport::new("source", 10)?,
                opts.clone(),
                &shared,
                mismatch,
                |_| Ok(())
            )
            .await,
        Err(KallimaError::DimensionMismatch { .. })
    ));
    assert_eq!(shared.usage(), (0, 0));
    assert!(writer.log.active_build().await?.is_none());
    assert!(writer.replay().await?.1.is_empty());
    let mut saved = Bytes::new();
    let prepared = writer
        .prepare_stream_import(
            StreamImport::new("source", 10)?,
            opts.clone(),
            &shared,
            read,
            |cp| {
                saved = cp;
                Ok(())
            },
        )
        .await?;
    // Same input with a different policy is not the original attempt.
    let resume = || StreamImport::resume(saved.clone(), "source", 10);
    assert!(matches!(
        limited
            .prepare_stream_import(resume()?, opts.clone(), &shared, read, |_| Ok(()))
            .await,
        Err(KallimaError::PreconditionFailed(_))
    ));
    checkpoint(&writer).await?;
    assert!(matches!(
        writer
            .prepare_stream_import(resume()?, opts, &shared, read, |_| Ok(()))
            .await,
        Err(KallimaError::PreconditionFailed(_))
    ));
    assert!(writer.log.register_bulk_import(&prepared).await.is_err());
    assert!(writer.replay().await?.1.is_empty());
    Ok(())
}
