//! Multi-tenant quotas, bounded usage metering (`UsageLedger`), namespace integrity checker
//! (`verify_namespace` / `fsck`), and zero-daemon Prometheus text exposition formatting.
//!
//! Designed for 100k+ serverless namespaces on 2C2G hosts:
//! - Per-namespace [`NamespaceQuota`] persists inside `Manifest` (0 B RAM for dormant namespaces).
//! - [`UsageLedger`] is hard-capped at `max_tracked_namespaces` (default: 4096) via LRU eviction
//!   so memory never grows unboundedly even under extreme multi-tenant churn.
//! - Rate windows (`max_qps`, `max_egress_bytes_per_min`) use the injected `Clock` (`now_ms`),
//!   guaranteeing 100% deterministic unit tests without `thread::sleep`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::io::{Cursor, Read};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::cache::CacheStatus;
use crate::engine::EngineMetrics;
use crate::error::{KallimaError, Result};
use crate::storage::del_bitmap::DeletionBitmap;
use crate::storage::kseg::{parse_kseg_v2_footer, parse_kseg_v2_trailer, KSEG_V2_TRAILER_LEN};
use crate::storage::manifest::Manifest;
use crate::storage::wal::decode_for_generation;
use crate::storage::StorageClient;

const QPS_WINDOW_MS: i64 = 1_000;
const EGRESS_WINDOW_MS: i64 = 60_000;

pub use crate::config::NamespaceQuota;

/// Cumulative per-namespace metering snapshot for chargeback, billing, or observability.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamespaceUsageSnapshot {
    pub namespace: String,
    pub read_queries: u64,
    pub write_ops: u64,
    pub rows_scanned: u64,
    pub storage_bytes: u64,
    pub oss_egress_bytes: u64,
    pub hot_hits: u64,
    pub warm_hits: u64,
    pub cold_hits: u64,
}

/// Detailed per-namespace usage + live QPS/egress + quota utilization row for `__sys_usage`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UsageIntrospectionRow {
    pub snapshot: NamespaceUsageSnapshot,
    pub current_qps: u64,
    pub egress_last_min_bytes: u64,
    pub quota_max_docs: Option<u64>,
    pub quota_max_storage_bytes: Option<u64>,
    pub quota_max_qps: Option<u64>,
    pub quota_max_egress_bytes_per_min: Option<u64>,
    pub storage_utilization_pct: Option<f64>,
}

/// Optional callback invoked whenever a namespace entry is evicted from `UsageLedger` or drained.
pub trait UsageSink: Send + Sync {
    fn on_usage_flush(&self, snapshot: NamespaceUsageSnapshot);
}

struct UsageEntry {
    snapshot: NamespaceUsageSnapshot,
    last_touch_seq: u64,
    cached_quota: Option<NamespaceQuota>,
}

impl UsageEntry {
    fn new(ns: &str, touch_seq: u64) -> Self {
        Self {
            snapshot: NamespaceUsageSnapshot {
                namespace: ns.to_string(),
                ..Default::default()
            },
            last_touch_seq: touch_seq,
            cached_quota: None,
        }
    }
}

// Rate windows are per-engine enforcement state. LRU billing evictions and
// drain_usage_events must never clear an active request or byte charge.
#[derive(Default)]
struct RateWindow {
    samples: VecDeque<(i64, u64)>,
    total: u64,
    cached_egress_limit: Option<u64>,
    untracked_until: Option<i64>,
}

impl RateWindow {
    fn prune(&mut self, cutoff: i64) {
        while self.samples.front().is_some_and(|&(ts, _)| ts <= cutoff) {
            if let Some((_, count)) = self.samples.pop_front() {
                self.total = self.total.saturating_sub(count);
            }
        }
    }

    fn charge(&mut self, now_ms: i64, count: u64) {
        self.total = self.total.saturating_add(count);
        // At most one sample per millisecond, even for concurrent requests
        // observing the clock out of order.
        if let Some((ts, current)) = self.samples.back_mut() {
            if *ts >= now_ms {
                *current = current.saturating_add(count);
                return;
            }
        }
        self.samples.push_back((now_ms, count));
    }
}

#[derive(Default)]
struct RateTable {
    windows: HashMap<String, RateWindow>,
}

impl RateTable {
    fn reserve(&mut self, ns: &str, cap: usize, cutoff: i64) -> Option<&mut RateWindow> {
        if !self.windows.contains_key(ns) && self.windows.len() >= cap {
            self.windows
                .retain(|_, w| w.samples.back().is_some_and(|&(ts, _)| ts > cutoff));
            if self.windows.len() >= cap {
                return None;
            }
        }
        let window = self.windows.entry(ns.to_owned()).or_default();
        window.prune(cutoff);
        Some(window)
    }

    fn current(&mut self, ns: &str, cutoff: i64) -> u64 {
        self.windows.get_mut(ns).map_or(0, |window| {
            window.prune(cutoff);
            window.total
        })
    }
}

struct LedgerState {
    qps: RateTable,
    egress: RateTable,
    // Downloads may precede the first quota check on cold hydration. If we
    // cannot attribute one, fail closed for untracked tenants for its lifetime.
    untracked_egress_until: Option<i64>,
    entries: HashMap<String, UsageEntry>,
    evicted_queue: VecDeque<NamespaceUsageSnapshot>,
    touch_seq: u64,
}

/// Bounded LRU per-namespace usage ledger & sliding-window quota enforcer.
pub struct UsageLedger {
    max_tracked: usize,
    max_windows: usize,
    state: Mutex<LedgerState>,
    sink: Mutex<Option<Arc<dyn UsageSink>>>,
    quota_rejections: AtomicU64,
    evictions: AtomicU64,
}

impl UsageLedger {
    pub fn new(max_tracked_namespaces: usize) -> Self {
        Self {
            max_tracked: max_tracked_namespaces.max(1),
            // Budget for the active billing set and one full turnover of that set.
            max_windows: max_tracked_namespaces.max(1).saturating_mul(2),
            state: Mutex::new(LedgerState {
                qps: RateTable::default(),
                egress: RateTable::default(),
                untracked_egress_until: None,
                entries: HashMap::new(),
                evicted_queue: VecDeque::new(),
                touch_seq: 0,
            }),
            sink: Mutex::new(None),
            quota_rejections: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        }
    }

    pub fn set_sink(&self, sink: Option<Arc<dyn UsageSink>>) {
        *self.sink.lock().unwrap_or_else(|e| e.into_inner()) = sink;
    }

    fn emit_evicted(&self, snap: NamespaceUsageSnapshot, st: &mut LedgerState) {
        self.evictions.fetch_add(1, Ordering::Relaxed);
        if let Some(sink) = self.sink.lock().unwrap_or_else(|e| e.into_inner()).clone() {
            sink.on_usage_flush(snap.clone());
        }
        if st.evicted_queue.len() >= self.max_tracked {
            st.evicted_queue.pop_front();
        }
        st.evicted_queue.push_back(snap);
    }

    fn get_or_insert<'a>(&self, st: &'a mut LedgerState, ns: &str) -> &'a mut UsageEntry {
        st.touch_seq = st.touch_seq.saturating_add(1);
        let seq = st.touch_seq;
        if !st.entries.contains_key(ns) {
            if st.entries.len() >= self.max_tracked {
                if let Some(victim_key) = st
                    .entries
                    .iter()
                    .min_by_key(|(_, e)| e.last_touch_seq)
                    .map(|(k, _)| k.clone())
                {
                    if let Some(removed) = st.entries.remove(&victim_key) {
                        self.emit_evicted(removed.snapshot, st);
                    }
                }
            }
            st.entries.insert(ns.to_string(), UsageEntry::new(ns, seq));
        }
        let entry = st
            .entries
            .entry(ns.to_string())
            .or_insert_with(|| UsageEntry::new(ns, seq));
        entry.last_touch_seq = seq;
        entry
    }

    /// Updates the cached per-namespace quota inside an already-tracked (or newly active) entry
    /// so pre-hydration egress checks can reject without an extra remote RTT.
    pub fn cache_quota(&self, ns: &str, quota: Option<NamespaceQuota>) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let entry = self.get_or_insert(&mut st, ns);
        let limit = quota.as_ref().and_then(|q| q.max_egress_bytes_per_min);
        entry.cached_quota = quota;
        if let Some(window) = st.egress.windows.get_mut(ns) {
            window.cached_egress_limit = limit;
        }
    }

    /// Removes a deleted namespace from the ledger (0 residual memory).
    pub fn remove_namespace(&self, ns: &str) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.entries.remove(ns);
        st.qps.windows.remove(ns);
        st.egress.windows.remove(ns);
    }

    /// Attributes object-storage download bytes directly to `ns`.
    pub fn record_egress(&self, ns: &str, bytes: u64, now_ms: i64) {
        if bytes == 0 {
            return;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let entry = self.get_or_insert(&mut st, ns);
        entry.snapshot.oss_egress_bytes = entry.snapshot.oss_egress_bytes.saturating_add(bytes);
        let limit = entry
            .cached_quota
            .as_ref()
            .and_then(|q| q.max_egress_bytes_per_min);
        let cutoff = now_ms.saturating_sub(EGRESS_WINDOW_MS);
        let unknown = st.untracked_egress_until;
        if let Some(window) = st.egress.reserve(ns, self.max_windows, cutoff) {
            if window.samples.is_empty() {
                window.untracked_until = unknown;
            }
            window.charge(now_ms, bytes);
            if limit.is_some() {
                window.cached_egress_limit = limit;
            }
        } else {
            let until = now_ms.saturating_add(EGRESS_WINDOW_MS);
            st.untracked_egress_until = Some(st.untracked_egress_until.unwrap_or(until).max(until));
        }
    }

    /// Records a completed read operation (`query`, `scan`, `aggregate`, `get`, `count`).
    pub fn record_read(
        &self,
        ns: &str,
        rows_scanned: u64,
        cache_status: CacheStatus,
        storage_bytes: Option<u64>,
    ) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let entry = self.get_or_insert(&mut st, ns);
        entry.snapshot.read_queries = entry.snapshot.read_queries.saturating_add(1);
        entry.snapshot.rows_scanned = entry.snapshot.rows_scanned.saturating_add(rows_scanned);
        if let Some(sb) = storage_bytes {
            entry.snapshot.storage_bytes = sb;
        }
        match cache_status {
            CacheStatus::Hot => entry.snapshot.hot_hits = entry.snapshot.hot_hits.saturating_add(1),
            CacheStatus::Warm => {
                entry.snapshot.warm_hits = entry.snapshot.warm_hits.saturating_add(1)
            }
            CacheStatus::Cold => {
                entry.snapshot.cold_hits = entry.snapshot.cold_hits.saturating_add(1)
            }
        }
    }

    /// Records a completed write operation (`upsert`, `patch`, `delete`).
    pub fn record_write(&self, ns: &str, write_ops: u64, storage_bytes: Option<u64>) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let entry = self.get_or_insert(&mut st, ns);
        entry.snapshot.write_ops = entry.snapshot.write_ops.saturating_add(write_ops);
        if let Some(sb) = storage_bytes {
            entry.snapshot.storage_bytes = sb;
        }
    }

    /// Checks sliding 60-second egress quota before or after hydration.
    pub fn check_egress_quota(
        &self,
        ns: &str,
        quota_override: Option<&NamespaceQuota>,
        default_quota: Option<&NamespaceQuota>,
        now_ms: i64,
    ) -> Result<()> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let effective_limit = quota_override
            .and_then(|q| q.max_egress_bytes_per_min)
            .or_else(|| {
                st.entries
                    .get(ns)?
                    .cached_quota
                    .as_ref()?
                    .max_egress_bytes_per_min
            })
            .or_else(|| st.egress.windows.get(ns)?.cached_egress_limit)
            .or_else(|| default_quota.and_then(|q| q.max_egress_bytes_per_min));

        let Some(limit) = effective_limit else {
            return Ok(());
        };
        let cutoff = now_ms.saturating_sub(EGRESS_WINDOW_MS);
        let current = st.egress.current(ns, cutoff);
        if current >= limit {
            self.quota_rejections.fetch_add(1, Ordering::Relaxed);
            return Err(KallimaError::QuotaExceeded {
                namespace: ns.to_string(),
                resource: "max_egress_bytes_per_min",
                current,
                limit,
            });
        }
        let unknown = st
            .egress
            .windows
            .get(ns)
            .map_or(st.untracked_egress_until, |w| w.untracked_until);
        if unknown.is_some_and(|until| until > now_ms) {
            return Err(self.rate_capacity_error());
        }
        Ok(())
    }

    fn rate_capacity_error(&self) -> KallimaError {
        self.record_quota_rejection();
        KallimaError::ResourceExhausted {
            pool: "namespace_rate_windows",
            requested: std::mem::size_of::<RateWindow>() as u64,
            available: 0,
        }
    }

    /// Checks and records 1 request against the sliding 1-second `max_qps` window.
    pub fn check_and_record_qps(
        &self,
        ns: &str,
        quota: Option<&NamespaceQuota>,
        now_ms: i64,
    ) -> Result<()> {
        let Some(limit) = quota.and_then(|q| q.max_qps) else {
            return Ok(());
        };
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.get_or_insert(&mut st, ns);
        let window = st
            .qps
            .reserve(ns, self.max_windows, now_ms.saturating_sub(QPS_WINDOW_MS))
            .ok_or_else(|| self.rate_capacity_error())?;
        let current = window.total;
        if current >= limit as u64 {
            self.quota_rejections.fetch_add(1, Ordering::Relaxed);
            return Err(KallimaError::QuotaExceeded {
                namespace: ns.to_string(),
                resource: "max_qps",
                current,
                limit: limit as u64,
            });
        }
        window.charge(now_ms, 1);
        Ok(())
    }

    pub fn record_quota_rejection(&self) {
        self.quota_rejections.fetch_add(1, Ordering::Relaxed);
    }

    pub fn quota_rejections(&self) -> u64 {
        self.quota_rejections.load(Ordering::Relaxed)
    }

    pub fn eviction_count(&self) -> u64 {
        self.evictions.load(Ordering::Relaxed)
    }

    pub fn tracked_len(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .len()
    }

    pub fn snapshot(&self, ns: &str) -> Option<NamespaceUsageSnapshot> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .get(ns)
            .map(|e| e.snapshot.clone())
    }

    pub fn all_active(&self) -> Vec<NamespaceUsageSnapshot> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut out: Vec<NamespaceUsageSnapshot> =
            st.entries.values().map(|e| e.snapshot.clone()).collect();
        out.sort_by(|a, b| a.namespace.cmp(&b.namespace));
        out
    }

    /// Returns detailed per-namespace usage + live sliding-window QPS/egress + effective quota
    /// limits for the `__sys_usage` virtual table.
    pub fn all_active_detailed(
        &self,
        default_quota: Option<&NamespaceQuota>,
        now_ms: i64,
    ) -> Vec<UsageIntrospectionRow> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut out: Vec<UsageIntrospectionRow> = Vec::with_capacity(st.entries.len());
        let LedgerState {
            entries,
            qps,
            egress,
            ..
        } = &mut *st;
        for (ns, entry) in entries.iter() {
            let eff = entry.cached_quota.as_ref().or(default_quota);
            let storage_util_pct = eff
                .and_then(|q| q.max_storage_bytes)
                .filter(|&lim| lim > 0)
                .map(|lim| (entry.snapshot.storage_bytes as f64 / lim as f64) * 100.0);
            out.push(UsageIntrospectionRow {
                snapshot: entry.snapshot.clone(),
                current_qps: qps.current(ns, now_ms.saturating_sub(QPS_WINDOW_MS)),
                egress_last_min_bytes: egress.current(ns, now_ms.saturating_sub(EGRESS_WINDOW_MS)),
                quota_max_docs: eff.and_then(|q| q.max_docs),
                quota_max_storage_bytes: eff.and_then(|q| q.max_storage_bytes),
                quota_max_qps: eff.and_then(|q| q.max_qps.map(u64::from)),
                quota_max_egress_bytes_per_min: eff.and_then(|q| q.max_egress_bytes_per_min),
                storage_utilization_pct: storage_util_pct,
            });
        }
        out.sort_by(|a, b| a.snapshot.namespace.cmp(&b.snapshot.namespace));
        out
    }

    /// Drains all evicted usage snapshots plus current active snapshots (emitting active snapshots
    /// to any configured [`UsageSink`]).
    pub fn drain_usage_events(&self) -> Vec<NamespaceUsageSnapshot> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut out: Vec<NamespaceUsageSnapshot> = st.evicted_queue.drain(..).collect();
        let mut active: Vec<NamespaceUsageSnapshot> =
            st.entries.values().map(|e| e.snapshot.clone()).collect();
        active.sort_by(|a, b| a.namespace.cmp(&b.namespace));
        let sink = self.sink.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(ref s) = sink {
            for snap in &active {
                s.on_usage_flush(snap.clone());
            }
        }
        out.extend(active);
        out
    }
}

// ============================================================================
// Offline / Online Namespace Integrity Checker (`verify_namespace` / `fsck`)
// ============================================================================

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct VerifyOptions {
    /// When disabled, check references against the generation inventory without fetching data files.
    /// Verify `.kseg v2` Trailer + Footer CRC32 + entry CRC32s, `.del` KDEL CRC32, and WAL CRC32.
    #[serde(default = "default_true")]
    pub verify_checksums: bool,
    /// Report unreferenced orphan `.kseg`/`.del`/`.wal` objects under `ns/{ns}/` (dry-run, never deletes).
    #[serde(default = "default_true")]
    pub detect_orphans: bool,
}

impl Default for VerifyOptions {
    fn default() -> Self {
        Self {
            verify_checksums: true,
            detect_orphans: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VerifyIssue {
    MissingManifest,
    ManifestEpochGap {
        expected: u64,
        found: u64,
    },
    CorruptManifest {
        epoch: u64,
        message: String,
    },
    MissingSegment {
        seg_id: String,
    },
    CorruptSegment {
        seg_id: String,
        message: String,
    },
    SegmentDocCountMismatch {
        seg_id: String,
        manifest_docs: usize,
        kseg_docs: usize,
    },
    MissingDelBitmap {
        seg_id: String,
        del_gen: u64,
    },
    CorruptDelBitmap {
        seg_id: String,
        del_gen: u64,
        message: String,
    },
    DelBitmapOutOfBounds {
        seg_id: String,
        del_gen: u64,
        max_row_id: u32,
        doc_count: usize,
    },
    WalSequenceGap {
        expected: u64,
        found: u64,
    },
    CorruptWal {
        seq: u64,
        message: String,
    },
    OrphanObjectsFound {
        count: usize,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyReport {
    pub namespace: String,
    pub healthy: bool,
    pub manifest_epoch: Option<u64>,
    pub checked_segments: usize,
    pub checked_wals: usize,
    pub checked_del_bitmaps: usize,
    pub orphan_objects: Vec<String>,
    pub issues: Vec<VerifyIssue>,
}

/// Performs read-only integrity verification (`fsck`) against object storage for `ns`.
pub async fn verify_namespace_storage(
    storage: &StorageClient,
    ns: &str,
    opts: VerifyOptions,
) -> Result<VerifyReport> {
    verify_namespace_storage_at(
        storage,
        ns,
        opts,
        crate::clock::Clock::now_ms(&crate::clock::SystemClock),
    )
    .await
}

/// Deterministic clock-aware variant of [`verify_namespace_storage`].
pub async fn verify_namespace_storage_at(
    storage: &StorageClient,
    ns: &str,
    opts: VerifyOptions,
    now_ms: i64,
) -> Result<VerifyReport> {
    let crate::storage::NamespaceInventory {
        objects: metas,
        head: listing,
        ..
    } = storage.list_generation_objects(ns).await?;
    let generation = listing.generation;
    let physical = crate::storage::generation_ns(ns, generation.as_deref());
    let mut manifest_epochs: Vec<u64> = Vec::new();
    let mut wal_seqs: Vec<(u64, String)> = Vec::new();
    let mut all_segment_and_wal_keys = HashSet::new();
    let mut issues: Vec<VerifyIssue> = Vec::new();

    let ns_prefix = format!("ns/{ns}/");
    for m in &metas {
        let Some(sub) = m.rel_key.strip_prefix(&ns_prefix) else {
            continue;
        };
        if let Some(fname) = sub.strip_prefix("manifests/") {
            if let Some(stem) = fname.strip_suffix(".json") {
                if let Ok(ep) = stem.parse::<u64>() {
                    manifest_epochs.push(ep);
                }
            }
        } else if let Some(fname) = sub.strip_prefix("wal/") {
            all_segment_and_wal_keys.insert(m.rel_key.clone());
            if let Some(stem) = fname.strip_suffix(".wal") {
                if let Ok(seq) = stem.parse::<u64>() {
                    wal_seqs.push((seq, m.rel_key.clone()));
                }
            }
        } else if sub.starts_with("segments/") {
            all_segment_and_wal_keys.insert(m.rel_key.clone());
        }
    }

    manifest_epochs.sort_unstable();
    wal_seqs.sort_by_key(|(seq, _)| *seq);

    if manifest_epochs.is_empty() && wal_seqs.is_empty() {
        issues.push(VerifyIssue::MissingManifest);
        return Ok(VerifyReport {
            namespace: ns.to_string(),
            healthy: false,
            manifest_epoch: None,
            checked_segments: 0,
            checked_wals: 0,
            checked_del_bitmaps: 0,
            orphan_objects: Vec::new(),
            issues,
        });
    }

    // A first write does not create a manifest. Verify this state exactly as cold
    // hydration replays it, including gaps from sequence 1 and orphan detection.
    let latest_epoch = manifest_epochs.last().copied().unwrap_or(0);
    let latest_key = storage.manifest_epoch_key(&physical, latest_epoch);
    let latest_manifest = if manifest_epochs.is_empty() {
        Some(Manifest::new_empty(ns, now_ms))
    } else {
        match storage.get_bytes(&latest_key).await? {
            None => {
                issues.push(VerifyIssue::MissingManifest);
                None
            }
            Some(bytes) => match serde_json::from_slice::<Manifest>(&bytes) {
                Ok(mut m) => {
                    m.normalize();
                    if m.epoch != latest_epoch {
                        issues.push(VerifyIssue::CorruptManifest {
                            epoch: latest_epoch,
                            message: format!(
                                "manifest epoch field {} != filename epoch {latest_epoch}",
                                m.epoch
                            ),
                        });
                    }
                    Some(m)
                }
                Err(e) => {
                    issues.push(VerifyIssue::CorruptManifest {
                        epoch: latest_epoch,
                        message: e.to_string(),
                    });
                    None
                }
            },
        }
    };

    let Some(manifest) = latest_manifest else {
        return Ok(VerifyReport {
            namespace: ns.to_string(),
            healthy: false,
            manifest_epoch: Some(latest_epoch),
            checked_segments: 0,
            checked_wals: 0,
            checked_del_bitmaps: 0,
            orphan_objects: Vec::new(),
            issues,
        });
    };

    // 1. Manifest epoch monotonicity check (older pinned snapshot epochs legally survive
    //    after intermediate unpinned epochs have been garbage-collected).
    let pinned_epochs: HashSet<u64> = manifest
        .pinned_snapshots
        .values()
        .filter(|p| p.is_active(now_ms))
        .map(|p| p.epoch)
        .collect();
    for win in manifest_epochs.windows(2) {
        if win[1] != win[0].saturating_add(1) && !pinned_epochs.contains(&win[0]) {
            issues.push(VerifyIssue::ManifestEpochGap {
                expected: win[0].saturating_add(1),
                found: win[1],
            });
        }
    }

    let mut reachable: HashSet<String> = HashSet::new();
    let manifest_prefix = format!("ns/{ns}/manifests/");
    let mut extra_manifest_epochs: Vec<u64> = Vec::new();
    for g in &manifest.pending_gc {
        reachable.insert(g.rel_key.clone());
        if let Some(ep) = g
            .rel_key
            .strip_prefix(&manifest_prefix)
            .and_then(|s| s.strip_suffix(".json"))
            .and_then(|stem| stem.parse::<u64>().ok())
        {
            extra_manifest_epochs.push(ep);
        }
    }

    // 2. Check uncompacted WAL continuity & CRC32
    let mut checked_wals = 0usize;
    let mut expected_next_wal = manifest.compacted_wal_seq.saturating_add(1);
    for (seq, rel_key) in &wal_seqs {
        if *seq <= manifest.compacted_wal_seq {
            continue;
        }
        reachable.insert(rel_key.clone());
        if *seq != expected_next_wal {
            issues.push(VerifyIssue::WalSequenceGap {
                expected: expected_next_wal,
                found: *seq,
            });
        }
        expected_next_wal = seq.saturating_add(1);

        checked_wals += 1;
        if opts.verify_checksums {
            let key = storage.wal_key(&physical, *seq);
            match storage.get_bytes(&key).await? {
                None => issues.push(VerifyIssue::CorruptWal {
                    seq: *seq,
                    message: "WAL object disappeared during verify".into(),
                }),
                Some(bytes) => match decode_for_generation(&bytes, generation.as_deref()) {
                    Ok((batch, _crc)) => {
                        if batch.seq != *seq {
                            issues.push(VerifyIssue::CorruptWal {
                                seq: *seq,
                                message: format!(
                                    "WAL payload seq {} != filename seq {seq}",
                                    batch.seq
                                ),
                            });
                        }
                    }
                    Err(e) => issues.push(VerifyIssue::CorruptWal {
                        seq: *seq,
                        message: e.to_string(),
                    }),
                },
            }
        }
    }

    // 3. Check every referenced `.kseg` segment & `.del` deletion bitmap (latest + active pinned snapshots).
    let mut checked_segments = 0usize;
    let mut checked_del_bitmaps = 0usize;
    let mut verified_segs: HashSet<String> = HashSet::new();
    let mut verified_dels: HashSet<(String, u64)> = HashSet::new();

    let mut segs_to_verify: Vec<crate::storage::manifest::SegmentRef> = manifest.segments.clone();
    let mut checked_pin_epochs: HashSet<u64> = HashSet::new();
    for snap in manifest.pinned_snapshots.values() {
        if !snap.is_active(now_ms) {
            continue;
        }
        if snap.epoch == manifest.epoch || !checked_pin_epochs.insert(snap.epoch) {
            continue;
        }
        let pin_key = storage.manifest_epoch_key(&physical, snap.epoch);
        match storage.get_bytes(&pin_key).await? {
            None => issues.push(VerifyIssue::CorruptManifest {
                epoch: snap.epoch,
                message: format!(
                    "pinned snapshot '{}' references missing manifest epoch {}",
                    snap.name, snap.epoch
                ),
            }),
            Some(bytes) => match serde_json::from_slice::<Manifest>(&bytes) {
                Ok(mut pm) => {
                    pm.normalize();
                    segs_to_verify.extend(pm.segments);
                }
                Err(e) => issues.push(VerifyIssue::CorruptManifest {
                    epoch: snap.epoch,
                    message: format!("corrupt pinned snapshot '{}': {e}", snap.name),
                }),
            },
        }
    }

    // Grace-period manifests still in `pending_gc` also keep their segments reachable.
    for ep in extra_manifest_epochs {
        if ep == manifest.epoch || checked_pin_epochs.contains(&ep) {
            continue;
        }
        let key = storage.manifest_epoch_key(&physical, ep);
        if let Some(bytes) = storage.get_bytes(&key).await? {
            if let Ok(mut gm) = serde_json::from_slice::<Manifest>(&bytes) {
                gm.normalize();
                for s in &gm.segments {
                    reachable.insert(StorageClient::segment_rel_key(ns, &s.seg_id));
                    if s.del_gen > 0 {
                        reachable
                            .insert(StorageClient::del_bitmap_rel_key(ns, &s.seg_id, s.del_gen));
                    }
                }
            }
        }
    }

    // Fast verification uses the same generation-scoped inventory as the
    // reachability check. Avoid an extra HEAD (or a full GET) per reference.
    let listed = (!opts.verify_checksums).then_some(&all_segment_and_wal_keys);
    for seg in &segs_to_verify {
        let seg_rel = StorageClient::segment_rel_key(ns, &seg.seg_id);
        if verified_segs.insert(seg.seg_id.clone()) {
            checked_segments += 1;
            let present = if let Some(keys) = &listed {
                keys.contains(seg_rel.as_str())
            } else {
                let key = storage.segment_key(&physical, &seg.seg_id);
                if let Some(bytes) = storage.get_bytes(&key).await? {
                    verify_kseg_bytes(&seg.seg_id, seg.doc_count, &bytes, &mut issues);
                    true
                } else {
                    false
                }
            };
            if !present {
                issues.push(VerifyIssue::MissingSegment {
                    seg_id: seg.seg_id.clone(),
                });
            }
        }
        reachable.insert(seg_rel);

        if seg.del_gen > 0 {
            let del_rel = StorageClient::del_bitmap_rel_key(ns, &seg.seg_id, seg.del_gen);
            let is_listed = listed.as_ref().map(|keys| keys.contains(del_rel.as_str()));
            reachable.insert(del_rel);
            if verified_dels.insert((seg.seg_id.clone(), seg.del_gen)) {
                checked_del_bitmaps += 1;
                if let Some(present) = is_listed {
                    if !present {
                        issues.push(VerifyIssue::MissingDelBitmap {
                            seg_id: seg.seg_id.clone(),
                            del_gen: seg.del_gen,
                        });
                    }
                    continue;
                }
                let del_key = storage.del_bitmap_key(&physical, &seg.seg_id, seg.del_gen);
                match storage.get_bytes(&del_key).await? {
                    None => {
                        issues.push(VerifyIssue::MissingDelBitmap {
                            seg_id: seg.seg_id.clone(),
                            del_gen: seg.del_gen,
                        });
                    }
                    Some(bytes) => match DeletionBitmap::decode(&bytes) {
                        Err(e) => {
                            issues.push(VerifyIssue::CorruptDelBitmap {
                                seg_id: seg.seg_id.clone(),
                                del_gen: seg.del_gen,
                                message: e.to_string(),
                            });
                        }
                        Ok(bm) => {
                            if let Some(max_row_id) = bm.iter().max() {
                                if (max_row_id as usize) >= seg.doc_count {
                                    issues.push(VerifyIssue::DelBitmapOutOfBounds {
                                        seg_id: seg.seg_id.clone(),
                                        del_gen: seg.del_gen,
                                        max_row_id,
                                        doc_count: seg.doc_count,
                                    });
                                }
                            }
                        }
                    },
                }
            }
        }
    }

    // 4. Dry-run orphan object detection
    let mut orphan_objects: Vec<String> = Vec::new();
    if opts.detect_orphans {
        for rel in all_segment_and_wal_keys {
            if !reachable.contains(&rel) {
                orphan_objects.push(rel);
            }
        }
        orphan_objects.sort();
        if !orphan_objects.is_empty() {
            issues.push(VerifyIssue::OrphanObjectsFound {
                count: orphan_objects.len(),
            });
        }
    }

    Ok(VerifyReport {
        namespace: ns.to_string(),
        healthy: issues.is_empty(),
        manifest_epoch: manifest_epochs.last().copied(),
        checked_segments,
        checked_wals,
        checked_del_bitmaps,
        orphan_objects,
        issues,
    })
}

fn verify_kseg_bytes(
    seg_id: &str,
    expected_doc_count: usize,
    bytes: &[u8],
    issues: &mut Vec<VerifyIssue>,
) {
    if let Some((footer_offset, footer_len, footer_crc)) = parse_kseg_v2_trailer(bytes) {
        let off = footer_offset as usize;
        let flen = footer_len as usize;
        if off
            .checked_add(flen)
            .and_then(|end| end.checked_add(KSEG_V2_TRAILER_LEN))
            != Some(bytes.len())
        {
            issues.push(VerifyIssue::CorruptSegment {
                seg_id: seg_id.to_string(),
                message: format!(
                    "kseg v2 trailer layout mismatch: offset={off}, footer_len={flen}, file_len={}",
                    bytes.len()
                ),
            });
            return;
        }
        match parse_kseg_v2_footer(&bytes[off..off + flen], footer_crc) {
            Err(e) => {
                issues.push(VerifyIssue::CorruptSegment {
                    seg_id: seg_id.to_string(),
                    message: e.to_string(),
                });
            }
            Ok(footer) => {
                if footer.meta.doc_count != expected_doc_count {
                    issues.push(VerifyIssue::SegmentDocCountMismatch {
                        seg_id: seg_id.to_string(),
                        manifest_docs: expected_doc_count,
                        kseg_docs: footer.meta.doc_count,
                    });
                }
                for entry in &footer.entries {
                    let s = entry.offset as usize;
                    let l = entry.compressed_len as usize;
                    let Some(end) = s.checked_add(l) else {
                        issues.push(VerifyIssue::CorruptSegment {
                            seg_id: seg_id.to_string(),
                            message: format!("entry '{}' offset overflow", entry.name),
                        });
                        continue;
                    };
                    if end > off {
                        issues.push(VerifyIssue::CorruptSegment {
                            seg_id: seg_id.to_string(),
                            message: format!(
                                "entry '{}' bounds [{s}..{end}) exceed footer offset {off}",
                                entry.name
                            ),
                        });
                        continue;
                    }
                    let actual_crc = crc32fast::hash(&bytes[s..end]);
                    if actual_crc != entry.crc32 {
                        issues.push(VerifyIssue::CorruptSegment {
                            seg_id: seg_id.to_string(),
                            message: format!(
                                "entry '{}' CRC32 mismatch: expected {:#x}, got {actual_crc:#x}",
                                entry.name, entry.crc32
                            ),
                        });
                    }
                }
            }
        }
    } else {
        // Legacy `.kseg v1` (tar.zst): verify full zstd stream + tar entry headers
        let res = (|| -> std::io::Result<()> {
            let dec = zstd::Decoder::new(Cursor::new(bytes))?;
            let mut archive = tar::Archive::new(dec);
            let mut sink = [0u8; 4096];
            for entry_res in archive.entries()? {
                let mut entry = entry_res?;
                while entry.read(&mut sink)? > 0 {}
            }
            Ok(())
        })();
        if let Err(e) = res {
            issues.push(VerifyIssue::CorruptSegment {
                seg_id: seg_id.to_string(),
                message: format!("invalid kseg v2 trailer and corrupt legacy tar.zst: {e}"),
            });
        }
    }
}

// ============================================================================
// Zero-Daemon Prometheus Exposition Text Exporter (Format 0.0.4)
// ============================================================================

/// Renders live `EngineMetrics` in standard Prometheus text exposition format (zero HTTP server).
pub fn render_prometheus_text(m: &EngineMetrics) -> String {
    let mut out = String::with_capacity(2048);

    let _ = writeln!(
        out,
        "# HELP kallima_cache_hot_namespaces Number of namespaces currently open in Hot RAM."
    );
    let _ = writeln!(out, "# TYPE kallima_cache_hot_namespaces gauge");
    let _ = writeln!(
        out,
        "kallima_cache_hot_namespaces {}",
        m.cache.hot_namespaces
    );

    let _ = writeln!(
        out,
        "# HELP kallima_cache_warm_namespaces Number of namespaces cached on local disk."
    );
    let _ = writeln!(out, "# TYPE kallima_cache_warm_namespaces gauge");
    let _ = writeln!(
        out,
        "kallima_cache_warm_namespaces {}",
        m.cache.warm_namespaces
    );

    let _ = writeln!(
        out,
        "# HELP kallima_cache_disk_bytes Total local disk cache bytes occupied."
    );
    let _ = writeln!(out, "# TYPE kallima_cache_disk_bytes gauge");
    let _ = writeln!(out, "kallima_cache_disk_bytes {}", m.cache.disk_cache_bytes);

    let _ = writeln!(
        out,
        "# HELP kallima_cache_delta_heap_bytes Estimated uncompacted DeltaOverlay heap bytes."
    );
    let _ = writeln!(out, "# TYPE kallima_cache_delta_heap_bytes gauge");
    let _ = writeln!(
        out,
        "kallima_cache_delta_heap_bytes {}",
        m.cache.delta_heap_bytes
    );

    let _ = writeln!(
        out,
        "# HELP kallima_cache_hits_total Total namespace cache lookups by tier."
    );
    let _ = writeln!(out, "# TYPE kallima_cache_hits_total counter");
    let _ = writeln!(
        out,
        "kallima_cache_hits_total{{tier=\"hot\"}} {}",
        m.cache.hits_hot
    );
    let _ = writeln!(
        out,
        "kallima_cache_hits_total{{tier=\"warm\"}} {}",
        m.cache.hits_warm
    );
    let _ = writeln!(
        out,
        "kallima_cache_hits_total{{tier=\"cold\"}} {}",
        m.cache.hits_cold
    );

    let _ = writeln!(
        out,
        "# HELP kallima_cache_evictions_total Total cache evictions by tier."
    );
    let _ = writeln!(out, "# TYPE kallima_cache_evictions_total counter");
    let _ = writeln!(
        out,
        "kallima_cache_evictions_total{{tier=\"hot\"}} {}",
        m.cache.hot_evictions
    );
    let _ = writeln!(
        out,
        "kallima_cache_evictions_total{{tier=\"disk\"}} {}",
        m.cache.disk_evictions
    );

    let _ = writeln!(
        out,
        "# HELP kallima_storage_requests_total Total object-storage operations by type."
    );
    let _ = writeln!(out, "# TYPE kallima_storage_requests_total counter");
    let _ = writeln!(
        out,
        "kallima_storage_requests_total{{op=\"get\"}} {}",
        m.storage.gets
    );
    let _ = writeln!(
        out,
        "kallima_storage_requests_total{{op=\"range_get\"}} {}",
        m.storage.range_gets
    );
    let _ = writeln!(
        out,
        "kallima_storage_requests_total{{op=\"put\"}} {}",
        m.storage.puts
    );
    let _ = writeln!(
        out,
        "kallima_storage_requests_total{{op=\"list\"}} {}",
        m.storage.lists
    );
    let _ = writeln!(
        out,
        "kallima_storage_requests_total{{op=\"delete\"}} {}",
        m.storage.deletes
    );

    let _ = writeln!(
        out,
        "# HELP kallima_storage_bytes_downloaded_total Total object-storage bytes downloaded."
    );
    let _ = writeln!(out, "# TYPE kallima_storage_bytes_downloaded_total counter");
    let _ = writeln!(
        out,
        "kallima_storage_bytes_downloaded_total {}",
        m.storage.bytes_downloaded
    );

    let _ = writeln!(
        out,
        "# HELP kallima_storage_conditional_conflicts_total Total conditional PUT OCC conflicts."
    );
    let _ = writeln!(
        out,
        "# TYPE kallima_storage_conditional_conflicts_total counter"
    );
    let _ = writeln!(
        out,
        "kallima_storage_conditional_conflicts_total {}",
        m.storage.conditional_conflicts
    );

    let _ = writeln!(
        out,
        "# HELP kallima_storage_retries_total Total transient storage IO retries."
    );
    let _ = writeln!(out, "# TYPE kallima_storage_retries_total counter");
    let _ = writeln!(out, "kallima_storage_retries_total {}", m.io_retries);

    let _ = writeln!(
        out,
        "# HELP kallima_storage_bg_io_ops_total Total background-priority storage IO ops."
    );
    let _ = writeln!(out, "# TYPE kallima_storage_bg_io_ops_total counter");
    let _ = writeln!(
        out,
        "kallima_storage_bg_io_ops_total {}",
        m.storage.bg_io_ops
    );

    let _ = writeln!(
        out,
        "# HELP kallima_compactions_completed_total Total completed namespace compactions."
    );
    let _ = writeln!(out, "# TYPE kallima_compactions_completed_total counter");
    let _ = writeln!(
        out,
        "kallima_compactions_completed_total {}",
        m.compactions_completed
    );

    let _ = writeln!(
        out,
        "# HELP kallima_compaction_conflicts_total Total compaction manifest CAS conflicts."
    );
    let _ = writeln!(out, "# TYPE kallima_compaction_conflicts_total counter");
    let _ = writeln!(
        out,
        "kallima_compaction_conflicts_total {}",
        m.compaction_conflicts
    );

    let _ = writeln!(out, "# HELP kallima_auto_compactions_triggered_total Total autonomous scheduler compactions triggered.");
    let _ = writeln!(
        out,
        "# TYPE kallima_auto_compactions_triggered_total counter"
    );
    let _ = writeln!(
        out,
        "kallima_auto_compactions_triggered_total {}",
        m.auto_compactions_triggered
    );

    let _ = writeln!(
        out,
        "# HELP kallima_auto_orphan_sweeps_total Total autonomous scheduler orphan sweeps."
    );
    let _ = writeln!(out, "# TYPE kallima_auto_orphan_sweeps_total counter");
    let _ = writeln!(
        out,
        "kallima_auto_orphan_sweeps_total {}",
        m.auto_orphan_sweeps
    );

    let _ = writeln!(out, "# HELP kallima_ttl_purged_docs_total Total expired documents physically purged during compaction.");
    let _ = writeln!(out, "# TYPE kallima_ttl_purged_docs_total counter");
    let _ = writeln!(out, "kallima_ttl_purged_docs_total {}", m.ttl_purged_docs);

    let _ = writeln!(
        out,
        "# HELP kallima_group_commit_batches_total Total coalesced group-commit WAL batches."
    );
    let _ = writeln!(out, "# TYPE kallima_group_commit_batches_total counter");
    let _ = writeln!(
        out,
        "kallima_group_commit_batches_total {}",
        m.group_commit_batches
    );

    let _ = writeln!(out, "# HELP kallima_group_commit_coalesced_requests_total Total individual write calls coalesced.");
    let _ = writeln!(
        out,
        "# TYPE kallima_group_commit_coalesced_requests_total counter"
    );
    let _ = writeln!(
        out,
        "kallima_group_commit_coalesced_requests_total {}",
        m.group_commit_coalesced_requests
    );

    let _ = writeln!(
        out,
        "# HELP kallima_backpressure_stalls_total Total delta-heap backpressure stalls."
    );
    let _ = writeln!(out, "# TYPE kallima_backpressure_stalls_total counter");
    let _ = writeln!(
        out,
        "kallima_backpressure_stalls_total {}",
        m.backpressure_stalls
    );

    let _ = writeln!(out, "# HELP kallima_quota_rejections_total Total requests rejected due to namespace quota enforcement.");
    let _ = writeln!(out, "# TYPE kallima_quota_rejections_total counter");
    let _ = writeln!(out, "kallima_quota_rejections_total {}", m.quota_rejections);

    let _ = writeln!(out, "# HELP kallima_usage_tracked_namespaces Number of namespaces currently tracked in the bounded UsageLedger.");
    let _ = writeln!(out, "# TYPE kallima_usage_tracked_namespaces gauge");
    let _ = writeln!(
        out,
        "kallima_usage_tracked_namespaces {}",
        m.usage_tracked_namespaces
    );

    let _ = writeln!(
        out,
        "# HELP kallima_storage_range_dedup_hits_total Total concurrent identical Range GETs collapsed."
    );
    let _ = writeln!(out, "# TYPE kallima_storage_range_dedup_hits_total counter");
    let _ = writeln!(
        out,
        "kallima_storage_range_dedup_hits_total {}",
        m.io_range_dedup_hits
    );

    let _ = writeln!(
        out,
        "# HELP kallima_storage_hedged_reads_total Total hedged replica Range GETs issued."
    );
    let _ = writeln!(out, "# TYPE kallima_storage_hedged_reads_total counter");
    let _ = writeln!(
        out,
        "kallima_storage_hedged_reads_total {}",
        m.io_hedged_reads
    );

    let _ = writeln!(
        out,
        "# HELP kallima_cache_disk_block_evictions_total Total block-level local disk evictions."
    );
    let _ = writeln!(
        out,
        "# TYPE kallima_cache_disk_block_evictions_total counter"
    );
    let _ = writeln!(
        out,
        "kallima_cache_disk_block_evictions_total {}",
        m.disk_block_evictions
    );

    let _ = writeln!(
        out,
        "# HELP kallima_block_cache_requests_total Total in-memory SegmentedBlockCache lookups."
    );
    let _ = writeln!(out, "# TYPE kallima_block_cache_requests_total counter");
    let _ = writeln!(
        out,
        "kallima_block_cache_requests_total{{outcome=\"hit\"}} {}",
        m.block_cache_hits
    );
    let _ = writeln!(
        out,
        "kallima_block_cache_requests_total{{outcome=\"miss\"}} {}",
        m.block_cache_misses
    );

    out
}

/// Renders live `EngineMetrics` plus per-pool [`crate::runtime::MemoryStats`] gauges and all
/// cumulative Prometheus Histograms (`_bucket`/`_sum`/`_count`) from [`crate::observability::ObservabilityHub`].
pub fn render_prometheus_text_full(
    m: &EngineMetrics,
    mem: &crate::runtime::MemoryStats,
    obs: &crate::observability::ObservabilityHub,
) -> String {
    let mut out = render_prometheus_text(m);

    let _ = writeln!(
        out,
        "# HELP kallima_memory_budget_bytes Configured global unified memory budget in bytes."
    );
    let _ = writeln!(out, "# TYPE kallima_memory_budget_bytes gauge");
    let _ = writeln!(out, "kallima_memory_budget_bytes {}", mem.budget_bytes);

    let _ = writeln!(
        out,
        "# HELP kallima_memory_used_bytes Current global reserved memory bytes across all pools."
    );
    let _ = writeln!(out, "# TYPE kallima_memory_used_bytes gauge");
    let _ = writeln!(out, "kallima_memory_used_bytes {}", mem.used_bytes);

    let _ = writeln!(
        out,
        "# HELP kallima_memory_evictions_total Total cooperative memory eviction passes triggered."
    );
    let _ = writeln!(out, "# TYPE kallima_memory_evictions_total counter");
    let _ = writeln!(
        out,
        "kallima_memory_evictions_total {}",
        mem.total_evictions
    );

    let _ = writeln!(
        out,
        "# HELP kallima_memory_pool_bytes Current reserved bytes per unified memory pool."
    );
    let _ = writeln!(out, "# TYPE kallima_memory_pool_bytes gauge");
    for p in &mem.pools {
        let _ = writeln!(
            out,
            "kallima_memory_pool_bytes{{pool=\"{}\"}} {}",
            p.pool, p.current_bytes
        );
    }

    let _ = writeln!(
        out,
        "# HELP kallima_memory_pool_peak_bytes Peak reserved bytes observed per unified memory pool."
    );
    let _ = writeln!(out, "# TYPE kallima_memory_pool_peak_bytes gauge");
    for p in &mem.pools {
        let _ = writeln!(
            out,
            "kallima_memory_pool_peak_bytes{{pool=\"{}\"}} {}",
            p.pool, p.peak_bytes
        );
    }

    obs.append_prometheus_histograms(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_rate_windows_survive_billing_eviction_and_expire_independently() {
        let ledger = UsageLedger::new(1);
        let quota = NamespaceQuota {
            max_qps: Some(1),
            max_egress_bytes_per_min: Some(100),
            ..Default::default()
        };
        ledger.cache_quota("A", Some(quota.clone()));
        ledger.record_egress("A", 60, 1000);
        ledger.record_egress("A", 40, 1000);
        let admit = |ns: &str, now| ledger.check_and_record_qps(ns, Some(&quota), now);
        admit("A", 1000).unwrap();
        assert!(admit("A", 1000).is_err());
        admit("B", 1000).unwrap();
        assert!(ledger.snapshot("A").is_none());
        ledger.drain_usage_events();
        assert!(matches!(
            ledger.check_egress_quota("A", None, None, 1000),
            Err(KallimaError::QuotaExceeded { current: 100, .. })
        ));
        assert!(matches!(
            admit("A", 1000),
            Err(KallimaError::QuotaExceeded { .. })
        ));
        assert!(matches!(
            admit("C", 1000),
            Err(KallimaError::ResourceExhausted { .. })
        ));
        assert!(matches!(
            admit("A", 1999),
            Err(KallimaError::QuotaExceeded { .. })
        ));
        admit("C", 2000).unwrap();
        admit("A", 2000).unwrap();
        assert_eq!(ledger.tracked_len(), 1);
        let current = ledger.all_active_detailed(None, 2000);
        assert_eq!(current[0].current_qps, 1);
        assert_eq!(current[0].egress_last_min_bytes, 100);
        assert!(ledger
            .check_egress_quota("A", Some(&quota), None, 60_999)
            .is_err());
        assert!(ledger
            .check_egress_quota("A", Some(&quota), None, 61_000)
            .is_ok());
        ledger.remove_namespace("A");
        admit("A", 61_000).unwrap();
        ledger.remove_namespace("A");
        admit("A", 61_000).unwrap();
    }

    #[test]
    fn untracked_egress_cannot_reset_a_live_window() {
        let ledger = UsageLedger::new(1);
        let quota = NamespaceQuota {
            max_egress_bytes_per_min: Some(100),
            ..Default::default()
        };
        ledger.record_egress("A", 100, 0);
        ledger.record_egress("B", 20, 100);
        ledger.record_egress("C", 150, 1000);
        let admit = |ns, now| ledger.check_egress_quota(ns, Some(&quota), None, now);
        assert!(matches!(
            admit("A", 1000),
            Err(KallimaError::QuotaExceeded { .. })
        ));
        assert!(admit("B", 1000).is_ok());
        assert!(matches!(
            admit("C", 1000),
            Err(KallimaError::ResourceExhausted { .. })
        ));
        // A's expiration frees a slot while C's unattributed egress is still live.
        ledger.record_egress("C", 1, 60_000);
        assert!(admit("C", 60_999).is_err());
        assert!(admit("C", 61_000).is_ok());
    }

    #[test]
    fn test_usage_ledger_bounded_lru_and_sliding_windows() {
        let ledger = UsageLedger::new(3);
        let q = NamespaceQuota {
            max_qps: Some(2),
            max_egress_bytes_per_min: Some(100),
            ..Default::default()
        };

        // Sliding 1-sec QPS window (deterministic timestamps, zero sleep!)
        assert!(ledger.check_and_record_qps("ns1", Some(&q), 10_000).is_ok());
        assert!(ledger.check_and_record_qps("ns1", Some(&q), 10_200).is_ok());
        let rej = ledger.check_and_record_qps("ns1", Some(&q), 10_500);
        assert!(matches!(
            rej,
            Err(KallimaError::QuotaExceeded {
                resource: "max_qps",
                current: 2,
                limit: 2,
                ..
            })
        ));
        // After 1000ms elapses, first slot expires cleanly
        assert!(ledger.check_and_record_qps("ns1", Some(&q), 11_001).is_ok());

        // Sliding 60-sec egress window
        ledger.record_egress("ns1", 60, 11_001);
        assert!(ledger
            .check_egress_quota("ns1", Some(&q), None, 11_100)
            .is_ok());
        ledger.record_egress("ns1", 50, 11_200);
        assert!(matches!(
            ledger.check_egress_quota("ns1", Some(&q), None, 11_300),
            Err(KallimaError::QuotaExceeded {
                resource: "max_egress_bytes_per_min",
                ..
            })
        ));
        // After 60s elapses, egress budget resets
        assert!(ledger
            .check_egress_quota("ns1", Some(&q), None, 72_000)
            .is_ok());

        // Bounded LRU eviction: inserting ns2, ns3, ns4 evicts oldest (ns1)
        ledger.record_write("ns2", 1, Some(10));
        ledger.record_write("ns3", 1, Some(20));
        ledger.record_write("ns4", 1, Some(30));
        assert_eq!(ledger.tracked_len(), 3);
        assert_eq!(ledger.eviction_count(), 1);
        let drained = ledger.drain_usage_events();
        assert_eq!(drained.len(), 4); // 1 evicted (ns1) + 3 active
    }
}
