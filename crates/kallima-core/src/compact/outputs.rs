//! Suspend the ordered merge at each sealed bundle. The CPU job returns its
//! pinned state, including borrowed input cursors, before any network wait.
//! Only a successful upload allows the next CPU job to resume that state.

use super::{RuntimeExecutor, ScopedBuildDir, SegmentRef, StorageClient};
use crate::error::{KallimaError, Result};
use crate::runtime::check_current_interrupt_now;
use futures::FutureExt;
use object_store::path::Path as ObjPath;
use std::future::Future;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::{mpsc, oneshot};

pub(super) struct Bundle {
    pub segment: SegmentRef,
    pub file: PathBuf,
    pub dir: Arc<ScopedBuildDir>,
    pub allowance: u64,
    pub last: bool,
}

#[derive(Default)]
pub(super) struct Uploaded {
    pub segments: Vec<SegmentRef>,
    // A single output can keep its existing post-CAS warm path. Multi-output
    // builds release every bundle before continuing, including the last one.
    pub warm: Option<Bundle>,
}

pub(super) struct Sink(mpsc::Sender<(Bundle, oneshot::Sender<()>)>);

fn invalid_handoff() -> KallimaError {
    KallimaError::Storage("invalid compaction bundle handoff".into())
}

impl Sink {
    /// This acknowledgement is the producer's only suspension point. Neither
    /// the CPU worker nor a Tokio thread ever blocks waiting on the other.
    pub async fn submit(&self, bundle: Bundle) -> Result<()> {
        check_current_interrupt_now()?;
        let (ack, confirmed) = oneshot::channel();
        self.0
            .try_send((bundle, ack))
            .map_err(|_| invalid_handoff())?;
        confirmed.await.map_err(|_| invalid_handoff())?;
        check_current_interrupt_now()
    }
}

pub(super) async fn build<T, F>(
    executor: &RuntimeExecutor,
    storage: &StorageClient,
    physical: &str,
    uploaded_keys: &mut Vec<ObjPath>,
    start: impl FnOnce(Sink) -> F,
) -> Result<(Uploaded, T)>
where
    F: Future<Output = Result<T>> + Send + 'static,
    T: Send + 'static,
{
    let (tx, mut rx) = mpsc::channel(1);
    let mut producer = Box::pin(start(Sink(tx)));
    let mut uploaded = Uploaded::default();
    let mut sealed = false;
    loop {
        // Poll exactly once. A pending result must be a submitted bundle.
        // Only its explicit acknowledgement below schedules another poll.
        let (next, completed) = executor
            .spawn_bg_cpu(move || {
                let completed = producer.as_mut().now_or_never();
                Ok((producer, completed))
            })
            .await?;
        producer = next;
        if let Some(result) = completed {
            let result = result?;
            if !sealed {
                return Err(invalid_handoff());
            }
            return Ok((uploaded, result));
        }
        if sealed {
            return Err(invalid_handoff());
        }
        let (bundle, ack) = rx.try_recv().map_err(|_| invalid_handoff())?;
        check_current_interrupt_now()?;
        let key = storage.segment_key(physical, &bundle.segment.seg_id);
        storage
            .put_owned_file(&key, &bundle.file, bundle.dir.clone())
            .await?;
        // Record successful creates only. A conflicting or ambiguous upload
        // is never ours to delete. A dropped waiter leaves cleanup to GC.
        uploaded_keys.push(key);
        sealed = bundle.last;
        if sealed && uploaded.segments.is_empty() {
            uploaded.segments.push(bundle.segment.clone());
            uploaded.warm = Some(bundle);
        } else {
            uploaded.segments.push(bundle.segment);
            drop(bundle.dir);
        }
        ack.send(()).map_err(|_| invalid_handoff())?;
    }
}

/// Only a publication that transfers ownership of local buffered accesses
/// must finish even when the caller stops polling in the middle of the PUT.
/// Keep the per-namespace lock across that boundary so a strong refresh
/// cannot observe both the new counts and the old in-flight counters.
pub(super) async fn publish(
    storage: &Arc<StorageClient>,
    ns: &str,
    root: super::Manifest,
    base: u64,
    access: Option<super::AccessFlushGuard>,
) -> Result<super::Manifest> {
    let Some(access) = access else {
        return super::commit_from_validated_base(storage, ns, &root, base).await;
    };
    check_current_interrupt_now()?;
    let storage = storage.clone();
    let ns = ns.to_owned();
    let ctx = crate::runtime::current_exec_context()
        .unwrap_or_else(super::ExecutionContext::default_system);
    let (tx, rx) = oneshot::channel();
    tokio::spawn(super::with_exec_context(
        ctx,
        super::with_io_priority(super::IoPriority::Background, async move {
            let handle = access.handle();
            let lock = handle.write_lock.lock().await;
            if tx.is_closed() {
                return;
            }
            let result = crate::storage::manifest::commit_observing_durability(
                &storage,
                &ns,
                &root,
                base,
                move || {
                    access.commit();
                    drop(lock);
                },
            )
            .await;
            let _ = tx.send(result);
        }),
    ));
    rx.await
        .map_err(|_| KallimaError::Storage("compaction commit outcome unknown".into()))?
}

pub(super) async fn discard(storage: &StorageClient, uploaded: &[ObjPath]) {
    for key in uploaded {
        let _ = storage.delete_key(key).await;
    }
}
