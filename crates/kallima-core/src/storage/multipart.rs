//! Admit one exact multipart body before reading it. A backend may retain
//! accepted parts until complete(), long after their transfer permits return.
use std::fs::File;
use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

use super::crypto::{KencStreamEncryptor, KENC_BLOCK_SIZE, KENC_TAG_LEN};
use super::{Bytes, KallimaError, ObjPath, Result, StorageClient};
use crate::runtime::{current_exec_context, MemoryReservation};

// An uncommitted upload belongs to the engine. The backend may retain the
// same Bytes as its durable value (notably object_store::memory::InMemory).
// The weak observer never extends a streaming backend's buffer lifetime.
type Charge = Mutex<Option<MemoryReservation>>;

struct Body {
    bytes: Vec<u8>,
    _charge: Arc<Charge>,
}

impl AsRef<[u8]> for Body {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

#[derive(Default)]
pub(super) struct UploadLease {
    charge: Weak<Charge>,
    committed: AtomicBool,
}

impl UploadLease {
    fn wrap(bytes: Vec<u8>, memory: Option<MemoryReservation>) -> Result<(Bytes, Self)> {
        let Some(mut memory) = memory else {
            return Ok((bytes.into(), Self::default()));
        };
        let unused = memory
            .bytes()
            .checked_sub(bytes.len() as u64)
            .ok_or_else(|| {
                KallimaError::CorruptArtifact("upload exceeded its admitted length".into())
            })?;
        memory.shrink(unused);
        let charge = Arc::new(Mutex::new(Some(memory)));
        let lease = Self {
            charge: Arc::downgrade(&charge),
            committed: AtomicBool::new(false),
        };
        Ok((
            Bytes::from_owner(Body {
                bytes,
                _charge: charge,
            }),
            lease,
        ))
    }

    pub(super) fn retained(&self) -> bool {
        self.charge.strong_count() != 0
    }

    pub(super) fn commit(&self) {
        self.committed.store(true, Ordering::Relaxed);
    }
}

impl Drop for UploadLease {
    fn drop(&mut self) {
        // Keep admission through all response hooks and retries. If the
        // request was cancelled before commit, the last Bytes (possibly in
        // a detached blocking task) remains responsible for releasing it.
        if *self.committed.get_mut() {
            if let Some(held) = self.charge.upgrade() {
                drop(held.lock().unwrap_or_else(|e| e.into_inner()).take());
            }
        }
    }
}

/// The normal error path awaits abort. Dropping a future in the middle of an
/// upload must also clean up the invisible multipart session on the backend.
/// This targets only that upload ID, never an object that may have committed.
pub(super) struct PendingUpload {
    upload: Option<Box<dyn object_store::MultipartUpload>>,
    runtime: Option<tokio::runtime::Handle>,
}

impl PendingUpload {
    pub(super) fn new(upload: Box<dyn object_store::MultipartUpload>) -> Self {
        Self {
            upload: Some(upload),
            runtime: tokio::runtime::Handle::try_current().ok(),
        }
    }

    pub(super) fn get_mut(&mut self) -> Result<&mut (dyn object_store::MultipartUpload + 'static)> {
        self.upload
            .as_deref_mut()
            .ok_or_else(|| KallimaError::Storage("multipart upload already closed".into()))
    }

    pub(super) fn disarm(mut self) {
        self.upload = None;
    }
}

impl Drop for PendingUpload {
    fn drop(&mut self) {
        if let (Some(mut upload), Some(runtime)) = (self.upload.take(), self.runtime.as_ref()) {
            // Best effort on cancellation. Process death still requires a
            // bucket lifecycle rule for abandoned, incomplete multipart parts.
            runtime.spawn(async move {
                let _ = upload.abort().await;
            });
        }
    }
}

pub(super) struct Input {
    file: File,
    // Fields drop in declaration order. Close the file before releasing its directory.
    _owner: Option<Arc<dyn Send + Sync>>,
    remaining: u64,
    cipher: Option<(Box<KencStreamEncryptor>, Vec<u8>)>,
}

#[derive(Clone, Copy)]
pub(super) struct Layout {
    plain: u64,
    pub(super) wire: u64,
    pub(super) scratch: u64,
}

impl Input {
    pub(super) async fn open(
        client: &StorageClient,
        key: &ObjPath,
        path: &std::path::Path,
        length: u64,
        owner: Option<Arc<dyn Send + Sync>>,
    ) -> Result<Self> {
        let path = path.to_owned();
        let (file, owner) =
            tokio::task::spawn_blocking(move || File::open(path).map(|file| (file, owner)))
                .await
                .map_err(|e| KallimaError::Storage(format!("staged open: {e}")))??;
        let cipher = if let Some(provider) = &client.key_provider {
            let (ns, rel) = client.extract_ns_and_rel_key(key);
            let (encoder, header) =
                KencStreamEncryptor::start(provider.as_ref(), &ns, &rel, length)?;
            Some((Box::new(encoder), header))
        } else {
            None
        };
        Ok(Self {
            file,
            _owner: owner,
            remaining: length,
            cipher,
        })
    }

    pub(super) fn remaining(&self) -> u64 {
        self.remaining
    }

    pub(super) fn layout(&self, part_size: usize) -> Result<Layout> {
        let Some((_, header)) = &self.cipher else {
            let plain = self.remaining.min(part_size as u64);
            return Ok(Layout {
                plain,
                wire: plain,
                scratch: 0,
            });
        };
        // Preserve the existing framing. Flush after the first whole
        // authenticated block taking the part over the target size.
        let blocks = part_size
            .saturating_sub(header.len())
            .div_ceil(KENC_BLOCK_SIZE + KENC_TAG_LEN)
            .max(1);
        let plain = self
            .remaining
            .min((blocks as u64).saturating_mul(KENC_BLOCK_SIZE as u64));
        let tags = plain.div_ceil(KENC_BLOCK_SIZE as u64) * KENC_TAG_LEN as u64;
        let wire = plain
            .checked_add(tags)
            .and_then(|n| n.checked_add(header.len() as u64))
            .ok_or_else(|| KallimaError::InvalidArgument("multipart size overflow".into()))?;
        // Input and temporary ciphertext coexist with the final part.
        let scratch = 2 * plain.min(KENC_BLOCK_SIZE as u64) + header.capacity() as u64;
        Ok(Layout {
            plain,
            wire,
            scratch,
        })
    }

    pub(super) fn single_layout(&self) -> Result<Layout> {
        let layout = self.layout(usize::MAX)?;
        if layout.plain != self.remaining || layout.wire > isize::MAX as u64 {
            return Err(KallimaError::InvalidArgument(
                "single-shot file too large".into(),
            ));
        }
        Ok(layout)
    }

    // A growing staging file must not be published as a valid prefix.
    // A truncated file already fails read_exact in the worker.
    pub(super) fn check_length(&self, expected: u64) -> Result<()> {
        if self.file.metadata()?.len() != expected {
            return Err(std::io::Error::other("staged file changed length during read").into());
        }
        Ok(())
    }

    pub(super) async fn read(
        mut self,
        layout: Layout,
        memory: Option<MemoryReservation>,
    ) -> Result<(Self, Bytes, UploadLease)> {
        let context = current_exec_context();
        // Cancelling the waiter cannot free a buffer still in use by a
        // blocking file read. Its guard travels with the allocation.
        tokio::task::spawn_blocking(move || {
            let exhausted = || KallimaError::ResourceExhausted {
                pool: "multipart",
                requested: layout.wire,
                available: 0,
            };
            let len = usize::try_from(layout.wire).map_err(|_| exhausted())?;
            let mut output = Vec::new();
            output.try_reserve_exact(len).map_err(|_| exhausted())?;
            if let Some((encoder, header)) = &mut self.cipher {
                output.extend_from_slice(header);
                drop(std::mem::take(header));
                let mut block = vec![0; (layout.plain as usize).min(KENC_BLOCK_SIZE)];
                let mut left = layout.plain as usize;
                while left > 0 {
                    if let Some(ctx) = &context {
                        ctx.check_interrupt_now()?;
                    }
                    let n = left.min(KENC_BLOCK_SIZE);
                    self.file.read_exact(&mut block[..n])?;
                    encoder.encrypt_next_block(&block[..n], &mut output)?;
                    left -= n;
                }
            } else {
                output.resize(len, 0);
                self.file.read_exact(&mut output)?;
            }
            if output.len() != len {
                return Err(KallimaError::CorruptArtifact(
                    "multipart length mismatch".into(),
                ));
            }
            self.remaining -= layout.plain;
            let (body, lease) = UploadLease::wrap(output, memory)?;
            Ok((self, body, lease))
        })
        .await
        .map_err(|e| KallimaError::Storage(format!("multipart read: {e}")))?
    }
}
