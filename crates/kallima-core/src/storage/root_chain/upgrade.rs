//! Forward-only v3 cutover for an externally isolated namespace. A prepare
//! fences maintenance via the manifest CAS. Only the WAL slot itself can
//! order a previously admitted append against the seal.
use super::*;
use crate::storage::{
    kseg::{parse_kseg_v2_footer, parse_kseg_v2_trailer, EDGES_KCOL_FILE, KSEG_V2_TRAILER_LEN},
    manifest::{decode_manifest, Manifest, MANIFEST_SCHEMA_VERSION},
    wal::{append_for_generation, decode_for_generation, Setsum, WalBatch, WalOp},
};
use crate::types::{DistanceMetric, TOKENIZER_BILINGUAL_BIGRAM};

pub(super) const TOKENIZER_FEATURE: &str = "routed_tokenizer_v2";

#[derive(Clone, Copy)]
pub struct Isolation {
    /// Operator attestation. Object storage cannot revoke a legacy client's
    /// credentials or drain an in-flight compactor on the caller's behalf.
    /// This includes draining graph writes. Only admitted document batches may remain.
    pub legacy_clients_fenced: bool,
    pub maintenance_drained: bool,
}

impl Isolation {
    fn check(self) -> Result<()> {
        if self.legacy_clients_fenced && self.maintenance_drained {
            Ok(())
        } else {
            Err(KallimaError::PreconditionFailed(
                "v3 writers and maintenance must be isolated".into(),
            ))
        }
    }
}

fn unsupported() -> KallimaError {
    KallimaError::UnsupportedManifest("not an eligible single-stream upgrade".into())
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Prepare {
    namespace: String,
    generation: String,
    operation: String,
    epoch: u64,
    source_epoch: Option<u64>,
    source_crc: u32,
    confirmed: Option<(u64, Setsum)>,
    // Bound into the prepare, seal and every legacy KPI. Absent for old
    // sources so pre-v2 bytes and checksums remain unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tokenizer_v2: Option<String>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    schema_version: u32,
    required_features: Vec<String>,
    prepare: Prepare,
    crc32: u32,
}

impl Prepare {
    fn bytes(&self) -> Result<Bytes> {
        let mut required_features = vec!["upgrade_prepare_v1".into()];
        if self.tokenizer_v2.is_some() {
            required_features.push(TOKENIZER_FEATURE.into());
        }
        encode(&Record {
            schema_version: VERSION,
            required_features,
            prepare: self.clone(),
            crc32: crc32fast::hash(&encode(self)?),
        })
    }
    fn identity(&self) -> Result<Identity> {
        Ok(Identity {
            epoch: self.epoch,
            commit_id: self.operation.clone(),
            crc32: crc32fast::hash(&self.bytes()?),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Legacy {
    prepare: Prepare,
    last: u64,
    tail_sum: Setsum,
    wal_bytes: u64,
    segment_bytes: u64,
}

impl Legacy {
    pub(super) fn tokenizer_v2(&self) -> Option<&str> {
        self.prepare.tokenizer_v2.as_deref()
    }

    fn seal(&self) -> Result<Bytes> {
        let payload = encode(self)?;
        let mut out = b"KSL1".to_vec();
        out.extend_from_slice(&crc32fast::hash(&payload).to_le_bytes());
        out.extend_from_slice(&payload);
        Ok(Bytes::from(out))
    }
    fn next(&self) -> Result<u64> {
        self.last
            .checked_add(1)
            .ok_or_else(|| corrupt("v3 sequence exhausted"))
    }
}

impl Root {
    pub(crate) fn body_tokenizer(&self) -> &str {
        self.view
            .legacy
            .as_ref()
            .and_then(Legacy::tokenizer_v2)
            .unwrap_or(TOKENIZER_BILINGUAL_BIGRAM)
    }

    pub(super) fn legacy_seq(&self) -> u64 {
        self.view.legacy.as_ref().map_or(0, |l| l.last)
    }
    pub(crate) fn legacy_sizes(&self) -> (u64, u64) {
        self.view
            .legacy
            .as_ref()
            .map_or((0, 0), |l| (l.wal_bytes, l.segment_bytes))
    }
    pub(super) fn legacy_manifest(&self, key: &str) -> bool {
        self.view.legacy.as_ref().is_some_and(|l| {
            key.strip_prefix("manifests/")
                .and_then(|s| s.strip_suffix(".json"))
                .and_then(|s| s.parse::<u64>().ok())
                .is_some_and(|e| e <= l.prepare.epoch)
        })
    }
}

type LegacyData = (Manifest, Vec<(WalBatch, usize, u32)>);

impl RootLog {
    fn physical(&self) -> std::borrow::Cow<'_, str> {
        generation_ns(&self.ns, self.generation())
    }

    async fn inventory(&self) -> Result<NamespaceRemoteListing> {
        let listing = self.store.inspect_namespace(&self.ns).await?;
        if listing.has_tombstone || listing.generation.as_deref() != self.generation() {
            return Err(KallimaError::NamespaceDeleted(self.ns.clone()));
        }
        Ok(listing)
    }

    async fn raw_root(&self, n: u64) -> Result<Bytes> {
        self.store
            .get_bytes(&self.store.manifest_epoch_key(&self.physical(), n))
            .await?
            .ok_or_else(|| corrupt("missing upgrade evidence"))
    }

    pub(super) async fn check_legacy_layout(
        &self,
        listing: &NamespaceRemoteListing,
    ) -> Result<Root> {
        let epoch = listing.latest_manifest_epoch.ok_or_else(unsupported)?;
        let bytes = self.raw_root(epoch).await?;
        let tip = self.decode(&bytes).map_err(|_| unsupported())?;
        let legacy = tip.view.legacy.as_ref().ok_or_else(unsupported)?;
        if tip.epoch() != epoch || listing.wal_seqs.last().copied() != Some(legacy.next()?) {
            return Err(corrupt("missing seal or post-seal WAL"));
        }
        Ok(tip)
    }

    async fn source(&self, epoch: Option<u64>) -> Result<(Manifest, u32)> {
        let Some(n) = epoch else {
            let mut manifest = Manifest::new_empty(&self.ns, 0);
            manifest.generation = Some(self.generation.clone());
            return Ok((manifest, 0));
        };
        let raw = self.raw_root(n).await?;
        let mut manifest = decode_manifest(&raw, &self.ns, n)?;
        manifest.generation = Some(self.generation.clone());
        Ok((manifest, crc32fast::hash(&raw)))
    }

    async fn preflight(&self, source: &Manifest) -> Result<()> {
        if source.schema_version != MANIFEST_SCHEMA_VERSION
            || source.distance_metric != DistanceMetric::Cosine
            || !source.pinned_snapshots.is_empty()
            || source.retention_ms.is_some()
            || source
                .quota
                .as_ref()
                .is_some_and(|q| q.max_qps.is_some() || q.max_egress_bytes_per_min.is_some())
        {
            return Err(unsupported());
        }
        for part in &source.segments {
            let path = self.store.segment_key(&self.physical(), &part.seg_id);
            let size = part.size_bytes;
            let start = size
                .checked_sub(KSEG_V2_TRAILER_LEN as u64)
                .ok_or_else(unsupported)?;
            let tail = self
                .store
                .get_range(&path, start..size)
                .await?
                .ok_or_else(|| corrupt("missing v3 segment"))?;
            let (offset, len, sum) = parse_kseg_v2_trailer(&tail).ok_or_else(unsupported)?;
            if offset.checked_add(u64::from(len)) != Some(start) {
                return Err(corrupt("invalid segment footer"));
            }
            let bytes = self
                .store
                .get_range(&path, offset..start)
                .await?
                .ok_or_else(|| corrupt("missing v3 footer"))?;
            let footer = parse_kseg_v2_footer(&bytes, sum)?;
            if footer.has_entry(EDGES_KCOL_FILE)
                || !footer.has_entry(crate::storage::kseg::DOCS_KCOL_FILE)
            {
                return Err(unsupported());
            }
            // Check payloads before the irreversible fence. Bound each GET,
            // including for segments larger than the process memory budget.
            for entry in &footer.entries {
                let end = entry
                    .offset
                    .checked_add(entry.compressed_len)
                    .filter(|end| *end <= offset)
                    .ok_or_else(|| corrupt("invalid v3 entry extent"))?;
                let mut pos = entry.offset;
                let mut hasher = crc32fast::Hasher::new();
                while pos < end {
                    let next = end.min(pos.saturating_add(4 * 1024 * 1024));
                    let chunk = self
                        .store
                        .get_range(&path, pos..next)
                        .await?
                        .filter(|b| b.len() as u64 == next - pos)
                        .ok_or_else(|| corrupt("missing or truncated v3 entry"))?;
                    hasher.update(&chunk);
                    pos = next;
                }
                if hasher.finalize() != entry.crc32 {
                    return Err(corrupt("invalid v3 entry checksum"));
                }
            }
            if part.del_gen != 0 {
                let bitmap =
                    self.store
                        .del_bitmap_key(&self.physical(), &part.seg_id, part.del_gen);
                let bytes = self
                    .store
                    .get_bytes(&bitmap)
                    .await?
                    .ok_or_else(|| corrupt("missing v3 deletion bitmap"))?;
                let mask = crate::storage::del_bitmap::DeletionBitmap::decode(&bytes)?;
                if mask.len() != part.deleted_count
                    || mask.iter().any(|i| i as usize >= part.doc_count)
                {
                    return Err(corrupt("v3 bitmap count mismatch"));
                }
            }
        }
        Ok(())
    }

    async fn checked_prepare(&self, p: &Prepare) -> Result<Manifest> {
        if p.namespace != self.ns
            || p.generation != self.generation
            || p.source_epoch.unwrap_or(0).checked_add(1) != Some(p.epoch)
            || p.operation.parse::<Ulid>().is_err()
            || self.raw_root(p.epoch).await? != p.bytes()?
        {
            return Err(corrupt("upgrade prepare mismatch"));
        }
        let (source, crc) = self.source(p.source_epoch).await?;
        if crc != p.source_crc || p.confirmed.is_none() {
            return Err(corrupt("source changed after prepare"));
        }
        if p.tokenizer_v2.as_deref() != source.tokenizer_v2() {
            return Err(corrupt("source tokenizer does not match upgrade prepare"));
        }
        Ok(source)
    }

    // A seal is checked against the exact contiguous sequence and the
    // checksum of its data frames. It is never itself a user batch.
    async fn scan(
        &self,
        p: &Prepare,
        source: Manifest,
        listing: &NamespaceRemoteListing,
    ) -> Result<(Legacy, LegacyData, bool)> {
        let mut batches = Vec::new();
        let (prefix, source, sealed) = self
            .scan_with(p, source, listing, |_, batch, len, crc| {
                batches.push((batch, len, crc));
                Ok(())
            })
            .await?;
        Ok((prefix, (source, batches), sealed))
    }

    async fn scan_with(
        &self,
        p: &Prepare,
        source: Manifest,
        listing: &NamespaceRemoteListing,
        mut visit: impl FnMut(&Manifest, WalBatch, usize, u32) -> Result<()>,
    ) -> Result<(Legacy, Manifest, bool)> {
        let mut prefix = Legacy {
            prepare: p.clone(),
            last: source.compacted_wal_seq,
            tail_sum: Setsum::default(),
            wal_bytes: 0,
            segment_bytes: source
                .segments
                .iter()
                .try_fold(0u64, |n, s| n.checked_add(s.size_bytes))
                .ok_or_else(|| corrupt("segment bytes overflow"))?,
        };
        // Takeover cannot silently shorten or replace the pre-prepare tail,
        // even if a later listing omits its last frame.
        let mut confirmed = p
            .confirmed
            .is_none_or(|c| c == (prefix.last, prefix.tail_sum));
        let mut sealed = false;
        for &seq in listing
            .wal_seqs
            .iter()
            .filter(|&&n| n > source.compacted_wal_seq)
        {
            if sealed || seq != prefix.next()? {
                return Err(corrupt("non-contiguous or post-seal v3 WAL"));
            }
            let path = self.store.wal_key(&self.physical(), seq);
            let data = self
                .store
                .get_bytes(&path)
                .await?
                .ok_or_else(|| corrupt("missing v3 WAL"))?;
            if data.starts_with(b"KSL1") {
                if data != prefix.seal()? {
                    return Err(corrupt("foreign or invalid seal"));
                }
                sealed = true;
                continue;
            }
            let (batch, crc) = decode_for_generation(&data, self.generation())?;
            if batch.seq != seq {
                return Err(corrupt("v3 WAL key mismatch"));
            }
            check_ops(&batch)?;
            prefix.last = seq;
            prefix
                .tail_sum
                .insert(Setsum::from_wal(seq, batch.ops.len(), crc));
            prefix.wal_bytes = prefix
                .wal_bytes
                .checked_add(data.len() as u64)
                .ok_or_else(|| corrupt("tail bytes overflow"))?;
            confirmed |= p.confirmed == Some((prefix.last, prefix.tail_sum));
            visit(&source, batch, data.len(), crc)?;
        }
        if !confirmed {
            return Err(corrupt("missing or modified pre-prepare tail"));
        }
        Ok((prefix, source, sealed))
    }

    // Only feed a private merge. No output may be exposed before checking the seal.
    pub(crate) async fn visit_legacy(
        &self,
        root: &Root,
        mut visit: impl FnMut(&Manifest, WalBatch) -> Result<()>,
    ) -> Result<Option<Manifest>> {
        let Some(legacy) = &root.view.legacy else {
            return Ok(None);
        };
        let source = self.anchored_source(root, legacy).await?;
        let (verified, source, sealed) = self
            .scan_with(
                &legacy.prepare,
                source,
                &self.inventory().await?,
                |m, b, _, _| visit(m, b),
            )
            .await?;
        if !sealed || &verified != legacy {
            return Err(corrupt("sealed prefix mismatch"));
        }
        Ok(Some(source))
    }

    /// Validate the exact winning frame after a v3 PUT. A delayed create at
    /// an already compacted, recycled slot does not prove a visible write.
    pub(crate) async fn confirm_append(&self, seq: u64, crc: u32) -> Result<()> {
        let listing = self.inventory().await?;
        let unknown =
            || KallimaError::CommitUnknown(format!("cannot confirm v3 WAL {seq} during cutover"));
        let source = match self.source(listing.latest_manifest_epoch).await {
            Ok((manifest, _)) => manifest,
            Err(KallimaError::UnsupportedManifest(_)) => {
                let plan = Upgrade::load(self.clone(), &listing).await?;
                let source = self.checked_prepare(&plan.prepare).await?;
                let (_, (source, _), _) = self.scan(&plan.prepare, source, &listing).await?;
                source
            }
            Err(err) => return Err(err),
        };
        if seq <= source.compacted_wal_seq || listing.wal_seqs.binary_search(&seq).is_err() {
            return Err(unknown());
        }
        let path = self.store.wal_key(&self.physical(), seq);
        let bytes = self.store.get_bytes(&path).await?.ok_or_else(unknown)?;
        let (batch, sum) = decode_for_generation(&bytes, self.generation())?;
        if batch.seq != seq || sum != crc {
            return Err(unknown());
        }
        Ok(())
    }

    async fn anchored_source(&self, root: &Root, legacy: &Legacy) -> Result<Manifest> {
        let p = &legacy.prepare;
        if root.checkpoint_epoch() < p.epoch
            || (root.checkpoint_epoch() == p.epoch && root.view.checkpoint != Some(p.identity()?))
        {
            return Err(corrupt("unanchored upgrade"));
        }
        self.checked_prepare(p).await
    }

    /// A read-only cut checks the anchor and exact seal, without fetching any
    /// data frames. This is never a substitute for legacy_input before use.
    pub(crate) async fn check_legacy_seal(&self, root: &Root) -> Result<()> {
        if let Some(legacy) = &root.view.legacy {
            let source = self.anchored_source(root, legacy).await?;
            let path = self.store.wal_key(&self.physical(), legacy.next()?);
            if source.compacted_wal_seq > legacy.last
                || self.store.get_bytes(&path).await? != Some(legacy.seal()?)
            {
                return Err(corrupt("missing or inconsistent upgrade seal"));
            }
        }
        Ok(())
    }

    pub(crate) async fn legacy_input(&self, root: &Root) -> Result<Option<LegacyData>> {
        let Some(legacy) = &root.view.legacy else {
            return Ok(None);
        };
        let p = &legacy.prepare;
        let source = self.anchored_source(root, legacy).await?;
        let (verified, data, sealed) = self.scan(p, source, &self.inventory().await?).await?;
        if !sealed || &verified != legacy {
            return Err(corrupt("sealed prefix mismatch"));
        }
        Ok(Some(data))
    }
}

fn check_ops(batch: &WalBatch) -> Result<()> {
    if batch
        .ops
        .iter()
        .any(|op| matches!(op, WalOp::UpsertEdges { .. } | WalOp::DeleteEdges { .. }))
    {
        return Err(unsupported());
    }
    Ok(())
}

pub struct Upgrade {
    log: RootLog,
    prepare: Prepare,
}

/// A single request admitted before preparation. It cannot allocate another
/// slot after a collision, even if the writer had cached an old manifest.
pub struct InFlightAppend {
    log: RootLog,
    batch: WalBatch,
}

impl InFlightAppend {
    pub async fn send(self) -> Result<()> {
        let log = self.log;
        let (_, crc) =
            append_for_generation(&log.store, &log.ns, &self.batch, log.generation()).await?;
        log.confirm_append(self.batch.seq, crc).await
    }
}

impl Upgrade {
    pub fn operation_id(&self) -> &str {
        &self.prepare.operation
    }

    async fn open(
        store: Arc<StorageClient>,
        ns: &str,
    ) -> Result<(RootLog, NamespaceRemoteListing)> {
        validate_namespace_id(ns)?;
        let listing = store.inspect_namespace(ns).await?;
        if listing.has_tombstone {
            return Err(KallimaError::NamespaceDeleted(ns.into()));
        }
        let generation = listing.generation.clone().ok_or_else(unsupported)?;
        Ok((
            RootLog {
                proofs: None,
                store,
                ns: ns.into(),
                generation,
            },
            listing,
        ))
    }

    pub async fn admit_append(
        store: Arc<StorageClient>,
        ns: &str,
        batch: &WalBatch,
    ) -> Result<InFlightAppend> {
        let (log, listing) = Self::open(store, ns).await?;
        let (source, _) = log.source(listing.latest_manifest_epoch).await?;
        let last = listing
            .wal_seqs
            .last()
            .copied()
            .unwrap_or(0)
            .max(source.compacted_wal_seq);
        if last.checked_add(1) != Some(batch.seq) {
            return Err(KallimaError::PreconditionFailed("not next v3 slot".into()));
        }
        check_ops(batch)?;
        Ok(InFlightAppend {
            log,
            batch: batch.clone(),
        })
    }

    pub async fn begin(store: Arc<StorageClient>, ns: &str, isolation: Isolation) -> Result<Self> {
        isolation.check()?;
        let (log, listing) = Self::open(store, ns).await?;
        let (source, source_crc) = log.source(listing.latest_manifest_epoch).await?;
        log.preflight(&source).await?;
        let mut prepare = Prepare {
            namespace: ns.into(),
            generation: log.generation.clone(),
            operation: Ulid::new().to_string(),
            epoch: source
                .epoch
                .checked_add(1)
                .filter(|&e| e < 999_999_999_999)
                .ok_or_else(unsupported)?,
            source_epoch: listing.latest_manifest_epoch,
            source_crc,
            confirmed: None,
            tokenizer_v2: source.tokenizer_v2().map(str::to_owned),
        };
        let (prefix, _, sealed) = log.scan(&prepare, source, &listing).await?;
        prepare.confirmed = Some((prefix.last, prefix.tail_sum));
        if sealed || prefix.next().is_err() {
            return Err(unsupported());
        }
        let path = log.store.manifest_epoch_key(&log.physical(), prepare.epoch);
        let bytes = prepare.bytes()?;
        let _result = log.store.put_create(&path, bytes.clone()).await;
        let actual = log
            .raw_root(prepare.epoch)
            .await
            .map_err(|e| KallimaError::CommitUnknown(e.to_string()))?;
        if actual != bytes {
            return Err(KallimaError::PreconditionFailed(
                "upgrade lost the manifest slot".into(),
            ));
        }
        log.inventory().await?;
        Ok(Self { log, prepare })
    }

    pub async fn resume(store: Arc<StorageClient>, ns: &str, isolation: Isolation) -> Result<Self> {
        isolation.check()?;
        let (log, listing) = Self::open(store, ns).await?;
        Self::load(log, &listing).await
    }

    async fn load(log: RootLog, listing: &NamespaceRemoteListing) -> Result<Self> {
        let head = listing.latest_manifest_epoch.ok_or_else(unsupported)?;
        let raw = log.raw_root(head).await?;
        let prepare = if let Ok(record) = serde_json::from_slice::<Record>(&raw) {
            if record.prepare.epoch != head {
                return Err(corrupt("wrong prepare slot"));
            }
            record.prepare
        } else {
            let root = log.decode(&raw).map_err(|_| unsupported())?;
            root.view.legacy.ok_or_else(unsupported)?.prepare
        };
        log.checked_prepare(&prepare).await?;
        Ok(Self { log, prepare })
    }

    pub(crate) async fn pending(&self) -> Result<(Arc<StorageClient>, LegacyData)> {
        let listing = self.log.inventory().await?;
        if listing.latest_manifest_epoch != Some(self.prepare.epoch) {
            return Err(KallimaError::PreconditionFailed(
                "read from the active routed root".into(),
            ));
        }
        let source = self.log.checked_prepare(&self.prepare).await?;
        let (_, data, _) = self.log.scan(&self.prepare, source, &listing).await?;
        Ok((self.log.store.clone(), data))
    }

    async fn seal_prefix(&self) -> Result<Legacy> {
        let log = &self.log;
        let p = &self.prepare;
        for _ in 0..4 {
            let listing = log.inventory().await?;
            let source = log.checked_prepare(p).await?;
            let (prefix, _, sealed) = log.scan(p, source, &listing).await?;
            if sealed {
                return Ok(prefix);
            }
            if listing.latest_manifest_epoch != Some(p.epoch) {
                return Err(corrupt("upgrade head changed without seal"));
            }
            if self.try_seal(&prefix).await? {
                return Ok(prefix);
            }
            // Include the winning frame, then compete for the next slot.
        }
        Err(KallimaError::ConflictExhausted(
            "v3 tail advanced during seal".into(),
        ))
    }

    async fn try_seal(&self, prefix: &Legacy) -> Result<bool> {
        let log = &self.log;
        let next = prefix.next()?;
        let path = log.store.wal_key(&log.physical(), next);
        let bytes = prefix.seal()?;
        let _outcome = log.store.put_create(&path, bytes.clone()).await;
        match log.store.get_bytes(&path).await {
            Ok(Some(winner)) if winner == bytes => {
                log.inventory().await?;
                Ok(true)
            }
            Ok(Some(winner)) => {
                let (batch, _) = decode_for_generation(&winner, log.generation())?;
                if batch.seq != next {
                    return Err(corrupt("invalid last append"));
                }
                Ok(false)
            }
            _ => Err(KallimaError::CommitUnknown("seal needs read-back".into())),
        }
    }

    pub async fn seal(&self) -> Result<u64> {
        self.seal_prefix().await?.next()
    }

    pub async fn finish(&self) -> Result<Root> {
        type Builder =
            fn(Arc<StorageClient>, RootLog, String, Root) -> std::future::Ready<Result<Proposal>>;
        self.finish_with(None::<Builder>).await
    }

    /// The higher layer may attach a verified projection of the sealed segments.
    /// It gets no authority to change the checkpoint, directory or journal.
    pub(crate) async fn finish_with<F, Fut>(&self, build: Option<F>) -> Result<Root>
    where
        F: FnOnce(Arc<StorageClient>, RootLog, String, Root) -> Fut,
        Fut: std::future::Future<Output = Result<Proposal>>,
    {
        let require_index = build.is_some();
        let log = &self.log;
        let legacy = self.seal_prefix().await?;
        let p = &self.prepare;
        let listing = log.inventory().await?;
        if listing.latest_manifest_epoch == Some(p.epoch) {
            let dir = Directory::single(log.store.clone(), &log.ns, log.generation()).await?;
            let mut view = log.prepare(None, &dir, false)?.root.view;
            let anchor = p.identity()?;
            view.epoch = p.epoch + 1;
            view.checkpoint = Some(anchor.clone());
            view.parent = Some(anchor);
            view.legacy = Some(legacy.clone());
            if let Some(build) = build {
                let provisional = log.proposal(view.clone())?.root;
                let staged =
                    build(log.store.clone(), log.clone(), log.ns.clone(), provisional).await?;
                view.legacy_index = Some(
                    staged
                        .root
                        .view
                        .legacy_index
                        .filter(|idx| idx.has_lengths())
                        .ok_or_else(|| corrupt("missing staged text index"))?,
                );
                view.check_indexes()?;
                // The validator above reads KCOL. Recheck all sealed payloads
                // before publication, including vector indexes it did not read.
                let source = log.checked_prepare(p).await?;
                log.preflight(&source).await?;
            }
            let proposal = log.proposal(view)?;
            log.validate_view(&proposal.root).await?;
            log.verify_staged_indexes(&proposal.root, None).await?;
            let path = log
                .store
                .manifest_epoch_key(&log.physical(), proposal.root.epoch());
            let _result = log.store.put_create(&path, proposal.bytes()).await;
        }
        // A later commit can add the same features to an unindexed cutover.
        // Prove the first routed epoch on the active chain. A retired slot
        // could have been recreated, so a direct GET cannot settle a retry.
        let (head, first) = log
            .strict()
            .verified(require_index.then_some(p.epoch + 1))
            .await
            .map_err(|e| KallimaError::CommitUnknown(e.to_string()))?
            .ok_or_else(|| KallimaError::CommitUnknown("upgrade root not yet visible".into()))?;
        let tip = if require_index {
            let bytes = first.ok_or_else(|| {
                KallimaError::CommitUnknown("cutover root no longer on active chain".into())
            })?;
            log.decode(&bytes)?
        } else {
            head
        };
        if tip.view.legacy.as_ref() != Some(&legacy) {
            return Err(corrupt("different cutover won"));
        }
        if require_index && !tip.has_text_index() {
            return Err(KallimaError::PreconditionFailed(
                "a concurrent cutover won without a text index".into(),
            ));
        }
        Ok(tip)
    }
}

#[cfg(test)]
#[path = "tests/upgrade.rs"]
mod tests;
