//! Compile-gated deterministic crash & fault injection (`#[cfg(any(test, feature = "failpoints"))]`).
//!
//! Scoped per [`crate::storage::StorageClient`] (never a global singleton) so parallel tests
//! never cross-contaminate. Compiles to zero instructions in release builds without `failpoints`.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::error::{KallimaError, Result};

/// Named deterministic fault-injection hook points across storage & local cache atomic writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FailpointKind {
    /// Conditional-put WAL append (`ns/{ns}/wal/{seq}.wal`).
    WalPut,
    /// An immutable WAL has been stored, but the caller loses the response.
    WalPutResponse,
    /// Conditional creation of a namespace retirement marker.
    RetirementFence,
    /// `.kseg` upload (single-shot or mid-multipart `put_part`).
    SegmentMultipartUpload,
    /// Multipart `.kseg` final `complete()` right before visibility.
    SegmentMultipartComplete,
    /// Immutable deletion bitmap sidecar put (`ns/{ns}/segments/{seg}.{gen}.del`).
    DelBitmapPut,
    /// Creation of an immutable routing leaf.
    RoutingPagePut,
    /// An immutable, sorted run replacing complete routed WAL groups.
    RunPut,
    /// Numbered immutable Manifest CAS (`ns/{ns}/manifests/{epoch}.json`).
    ManifestCas,
    /// The manifest has been committed, but its successful PUT response is lost.
    ManifestCasResponse,
    /// Deferred GC object deletion (`delete_key`).
    GcDelete,
    /// Local NVMe/disk cache atomic `tmp -> target` rename.
    CacheAtomicRename,
    /// Full-object storage GET (`get_bytes`).
    ReadGet,
    /// Bounded HTTP `Range` GET (`get_range_with_priority`).
    ReadRange,
}

impl FailpointKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            FailpointKind::WalPut => "wal_put",
            FailpointKind::WalPutResponse => "wal_put_response",
            FailpointKind::RetirementFence => "retirement_fence",
            FailpointKind::SegmentMultipartUpload => "segment_multipart_upload",
            FailpointKind::SegmentMultipartComplete => "segment_multipart_complete",
            FailpointKind::DelBitmapPut => "del_bitmap_put",
            FailpointKind::RunPut => "run_put",
            FailpointKind::RoutingPagePut => "routing_page_put",
            FailpointKind::ManifestCas => "manifest_cas",
            FailpointKind::ManifestCasResponse => "manifest_cas_response",
            FailpointKind::GcDelete => "gc_delete",
            FailpointKind::CacheAtomicRename => "cache_atomic_rename",
            FailpointKind::ReadGet => "read_get",
            FailpointKind::ReadRange => "read_range",
        }
    }

    pub fn parse_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "wal_put" | "wal" => Some(FailpointKind::WalPut),
            "wal_put_response" => Some(FailpointKind::WalPutResponse),
            "retirement_fence" => Some(FailpointKind::RetirementFence),
            "segment_multipart_upload" | "kseg_upload" | "multipart_upload" => {
                Some(FailpointKind::SegmentMultipartUpload)
            }
            "segment_multipart_complete" | "multipart_complete" => {
                Some(FailpointKind::SegmentMultipartComplete)
            }
            "del_bitmap_put" | "del_put" => Some(FailpointKind::DelBitmapPut),
            "run_put" => Some(FailpointKind::RunPut),
            "routing_page_put" => Some(FailpointKind::RoutingPagePut),
            "manifest_cas" | "manifest" => Some(FailpointKind::ManifestCas),
            "manifest_cas_response" => Some(FailpointKind::ManifestCasResponse),
            "gc_delete" | "delete" => Some(FailpointKind::GcDelete),
            "cache_atomic_rename" | "cache_rename" => Some(FailpointKind::CacheAtomicRename),
            "read_get" | "get" => Some(FailpointKind::ReadGet),
            "read_range" | "range" => Some(FailpointKind::ReadRange),
            _ => None,
        }
    }
}

/// Deterministic fault behavior triggered when a [`FaultRule`] matches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FaultAction {
    /// Non-retriable storage failure (simulates crash / broken pipe / aborted write).
    StorageError(String),
    /// Transient HTTP 429 Too Many Requests storm (exercises `IoScheduler` retry).
    Http429,
    /// Transient HTTP 503 Service Unavailable storm (exercises `IoScheduler` retry).
    Http503,
    /// Deterministic async slow-tail latency spike in milliseconds.
    SlowTailMs(u64),
    /// Deterministic silent bit-flip on read payload at `byte_offset` (`byte ^= bit_mask`).
    FlipBitRead { byte_offset: usize, bit_mask: u8 },
    /// Simulated `ENOSPC` ("No space left on device") IO error.
    Enospc,
    /// Simulated conditional-put `AlreadyExists` race conflict.
    AlreadyExists,
    /// Suppress a listed object on GET, as if another process had removed it.
    NotFound,
}

/// Single deterministic fault-injection rule.
#[derive(Debug, Clone)]
pub struct FaultRule {
    pub point: FailpointKind,
    /// Optional substring filter matched against object key or local cache target path.
    pub key_contains: Option<String>,
    /// Number of matching hits to skip before triggering (`0` = fire on the very first hit).
    pub skip_hits: u64,
    /// Maximum number of times this rule fires (`1` = one-shot, `u64::MAX` = persistent).
    pub trigger_count: u64,
    pub action: FaultAction,
}

impl FaultRule {
    pub fn once(point: FailpointKind, action: FaultAction) -> Self {
        Self {
            point,
            key_contains: None,
            skip_hits: 0,
            trigger_count: 1,
            action,
        }
    }

    pub fn repeat(point: FailpointKind, count: u64, action: FaultAction) -> Self {
        Self {
            point,
            key_contains: None,
            skip_hits: 0,
            trigger_count: count,
            action,
        }
    }

    pub fn with_key_contains(mut self, needle: impl Into<String>) -> Self {
        self.key_contains = Some(needle.into());
        self
    }

    pub fn with_skip_hits(mut self, skip_hits: u64) -> Self {
        self.skip_hits = skip_hits;
        self
    }
}

struct ActiveRule {
    rule: FaultRule,
    seen_hits: u64,
    fired: u64,
}

/// Per-`StorageClient` deterministic failpoint registry.
#[derive(Default)]
pub struct FaultInjector {
    rules: Mutex<Vec<ActiveRule>>,
    fired_by_point: Mutex<HashMap<FailpointKind, u64>>,
    total_fired: AtomicU64,
}

impl FaultInjector {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn add_rule(&self, rule: FaultRule) {
        let mut guard = self.rules.lock().unwrap_or_else(|e| e.into_inner());
        guard.push(ActiveRule {
            rule,
            seen_hits: 0,
            fired: 0,
        });
    }

    pub fn clear(&self) {
        let mut guard = self.rules.lock().unwrap_or_else(|e| e.into_inner());
        guard.clear();
    }

    pub fn reset_stats(&self) {
        self.total_fired.store(0, Ordering::Relaxed);
        let mut guard = self
            .fired_by_point
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.clear();
    }

    pub fn fired_count(&self, point: FailpointKind) -> u64 {
        let guard = self
            .fired_by_point
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.get(&point).copied().unwrap_or(0)
    }

    pub fn total_fired(&self) -> u64 {
        self.total_fired.load(Ordering::Relaxed)
    }

    /// Classifies an object-store PUT key into its semantic Kallima failpoint kind.
    pub fn classify_put_key(key: &str) -> Option<FailpointKind> {
        if key.contains("/runs/") && key.ends_with(".krun") {
            Some(FailpointKind::RunPut)
        } else if (key.contains("/wal/") || key.contains("/streams/")) && key.ends_with(".wal") {
            Some(FailpointKind::WalPut)
        } else if key
            .rsplit_once("/incarnations/")
            .is_some_and(|(_, n)| n.parse::<u64>().is_ok())
        {
            Some(FailpointKind::RetirementFence)
        } else if key
            .rsplit_once('/')
            .is_some_and(|(dir, file)| dir.ends_with("/routing") && file.ends_with(".json"))
        {
            Some(FailpointKind::RoutingPagePut)
        } else if key.contains("/manifests/") && key.ends_with(".json") {
            Some(FailpointKind::ManifestCas)
        } else if key.contains("/segments/") && key.ends_with(".del") {
            Some(FailpointKind::DelBitmapPut)
        } else if key.contains("/segments/") && key.ends_with(".kseg") {
            Some(FailpointKind::SegmentMultipartUpload)
        } else {
            None
        }
    }

    fn match_next_action(
        &self,
        point: FailpointKind,
        key: &str,
        want_read_corruption: bool,
    ) -> Option<FaultAction> {
        let mut guard = self.rules.lock().unwrap_or_else(|e| e.into_inner());
        let mut chosen: Option<FaultAction> = None;

        for entry in guard.iter_mut() {
            if entry.rule.point != point {
                continue;
            }
            let is_flip = matches!(entry.rule.action, FaultAction::FlipBitRead { .. });
            if is_flip != want_read_corruption {
                continue;
            }
            if let Some(ref needle) = entry.rule.key_contains {
                if !key.contains(needle.as_str()) {
                    continue;
                }
            }
            if entry.fired >= entry.rule.trigger_count {
                continue;
            }
            let hit_idx = entry.seen_hits;
            entry.seen_hits = entry.seen_hits.saturating_add(1);
            if hit_idx < entry.rule.skip_hits {
                continue;
            }
            entry.fired = entry.fired.saturating_add(1);
            chosen = Some(entry.rule.action.clone());
            break;
        }

        // Prune exhausted rules so fast paths remain empty once one-shot faults fire.
        guard.retain(|e| e.fired < e.rule.trigger_count);

        if chosen.is_some() {
            self.total_fired.fetch_add(1, Ordering::Relaxed);
            let mut counts = self
                .fired_by_point
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *counts.entry(point).or_insert(0) += 1;
        }
        chosen
    }

    /// Evaluates async storage IO failpoints (error, 429/503 storm, slow-tail sleep, ENOSPC, CAS conflict).
    pub async fn check_io(&self, point: FailpointKind, key: &str) -> Result<()> {
        let Some(action) = self.match_next_action(point, key, false) else {
            return Ok(());
        };
        Self::apply_action(action, point, key).await
    }

    /// Returns false only for an explicitly injected GET 404.
    pub async fn check_get(&self, key: &str) -> Result<bool> {
        let point = FailpointKind::ReadGet;
        match self.match_next_action(point, key, false) {
            Some(FaultAction::NotFound) => Ok(false),
            Some(action) => Self::apply_action(action, point, key).await.map(|()| true),
            None => Ok(true),
        }
    }

    async fn apply_action(action: FaultAction, point: FailpointKind, key: &str) -> Result<()> {
        match action {
            FaultAction::SlowTailMs(ms) => {
                if ms > 0 {
                    tokio::time::sleep(Duration::from_millis(ms)).await;
                }
                Ok(())
            }
            FaultAction::Http429 => Err(KallimaError::Storage(format!(
                "injected transient HTTP 429 Too Many Requests at {} ({key})",
                point.as_str()
            ))),
            FaultAction::Http503 => Err(KallimaError::Storage(format!(
                "injected transient HTTP 503 Service Unavailable at {} ({key})",
                point.as_str()
            ))),
            FaultAction::StorageError(msg) => Err(KallimaError::Storage(format!(
                "injected failpoint {} ({key}): {msg}",
                point.as_str()
            ))),
            FaultAction::Enospc => Err(KallimaError::Io(enospc_io_error(point, key))),
            FaultAction::AlreadyExists => Err(KallimaError::AlreadyExists(key.to_string())),
            FaultAction::NotFound => Err(KallimaError::Storage(format!("missing {key}"))),
            FaultAction::FlipBitRead { .. } => Ok(()),
        }
    }

    /// Evaluates synchronous local cache atomic-rename failpoints (`ENOSPC` / crash).
    pub fn check_cache_rename(&self, target: &Path) -> Result<()> {
        let key = target.to_string_lossy();
        let Some(action) = self.match_next_action(FailpointKind::CacheAtomicRename, &key, false)
        else {
            return Ok(());
        };
        match action {
            FaultAction::Enospc => Err(KallimaError::Io(enospc_io_error(
                FailpointKind::CacheAtomicRename,
                &key,
            ))),
            FaultAction::StorageError(msg) => Err(KallimaError::Storage(format!(
                "injected failpoint cache_atomic_rename ({key}): {msg}"
            ))),
            FaultAction::Http429 => Err(KallimaError::Storage(format!(
                "injected HTTP 429 at cache_atomic_rename ({key})"
            ))),
            FaultAction::Http503 => Err(KallimaError::Storage(format!(
                "injected HTTP 503 at cache_atomic_rename ({key})"
            ))),
            FaultAction::AlreadyExists => Err(KallimaError::AlreadyExists(key.into_owned())),
            FaultAction::NotFound => Err(KallimaError::Storage(format!("missing {key}"))),
            FaultAction::SlowTailMs(_) | FaultAction::FlipBitRead { .. } => Ok(()),
        }
    }

    /// Evaluates deterministic 1-bit silent corruption on a returned read buffer.
    pub fn maybe_corrupt_read(&self, point: FailpointKind, key: &str, bytes: &mut [u8]) -> bool {
        if bytes.is_empty() {
            return false;
        }
        let Some(action) = self.match_next_action(point, key, true) else {
            return false;
        };
        if let FaultAction::FlipBitRead {
            byte_offset,
            bit_mask,
        } = action
        {
            let mask = if bit_mask == 0 { 0x01 } else { bit_mask };
            let idx = byte_offset % bytes.len();
            bytes[idx] ^= mask;
            return true;
        }
        false
    }
}

fn enospc_io_error(point: FailpointKind, key: &str) -> std::io::Error {
    #[cfg(unix)]
    {
        // Linux / POSIX ENOSPC = 28 ("No space left on device")
        let _ = (point, key);
        std::io::Error::from_raw_os_error(28)
    }
    #[cfg(not(unix))]
    {
        std::io::Error::other(format!(
            "ENOSPC: no space left on device at {} ({key})",
            point.as_str()
        ))
    }
}
