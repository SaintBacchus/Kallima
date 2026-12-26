//! One ledger per physical cache root. Reservations cover the complete staging
//! copy, including when replacing a damaged file. No lock survives an await.

use super::*;
use std::io::{Error, ErrorKind};
use std::path::Component;
use std::sync::OnceLock;

// A forked child may hold a duplicate of the open file description
// until exec, even for a close-on-exec descriptor. Release the lock at
// the end of the final lease instead of waiting for every duplicate to
// close. On process death the OS still recovers the lock as before.
struct RootLock(fs::File);

impl Drop for RootLock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

pub(super) struct DiskBudget {
    root: PathBuf,
    limit: u64,
    pub(super) usage: Mutex<DiskUsage>,
    _lock: RootLock,
}

impl DiskBudget {
    pub(super) fn open(cfg: &mut CacheConfig, now: i64) -> Result<Arc<Self>> {
        static ROOTS: OnceLock<Mutex<HashMap<PathBuf, Weak<DiskBudget>>>> = OnceLock::new();
        cfg.dir = cfg.dir.canonicalize()?;
        let mut roots = ROOTS
            .get_or_init(Mutex::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        roots.retain(|_, v| v.strong_count() != 0);
        if let Some(shared) = roots.get(&cfg.dir).and_then(Weak::upgrade) {
            if shared.limit != cfg.max_disk_bytes {
                return Err(KallimaError::InvalidArgument(
                    "active cache root already has a different max_disk_bytes".into(),
                ));
            }
            return Ok(shared);
        }
        // Never unlink the lock file. A process exit releases the OS lock,
        // including after SIGKILL with private staging trees still on disk.
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(cfg.dir.join(".kallima-cache.lock"))?;
        file.try_lock().map_err(Error::from)?;
        let lock = RootLock(file);
        let mut usage = DiskUsage::default();
        for entry in children(&cfg.dir.join(".tmp"))? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name
                .strip_prefix("cache_")
                .or_else(|| name.strip_prefix("compact_"))
                .is_some_and(is_ulid)
            {
                remove_path(&entry.path())?;
                usage.recovered_temps += 1;
            }
        }
        for entry in children(&cfg.dir.join("ns"))? {
            let entry = entry?;
            if !entry.file_type()?.is_dir() {
                return Err(invalid("expected a namespace cache directory").into());
            }
            let name = entry.file_name();
            let ns = name
                .to_str()
                .ok_or_else(|| invalid("invalid namespace directory"))?;
            usage.scan_namespace(ns, &entry.path(), now, true)?;
        }
        let budget = Arc::new(Self {
            root: cfg.dir.clone(),
            limit: cfg.max_disk_bytes,
            usage: Mutex::new(usage),
            _lock: lock,
        });
        roots.insert(cfg.dir.clone(), Arc::downgrade(&budget));
        Ok(budget)
    }
}

fn invalid(message: &'static str) -> Error {
    Error::new(ErrorKind::InvalidData, message)
}

fn children(dir: &Path) -> std::io::Result<impl Iterator<Item = std::io::Result<fs::DirEntry>>> {
    match fs::symlink_metadata(dir) {
        Ok(m) if m.is_dir() => Ok(Some(fs::read_dir(dir)?).into_iter().flatten()),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None::<fs::ReadDir>.into_iter().flatten()),
        Err(e) => Err(e),
        _ => Err(invalid("expected a local cache directory")),
    }
}

fn is_ulid(s: &str) -> bool {
    s.len() == 26 && Ulid::from_string(s).is_ok()
}

fn legacy_temp(name: &str) -> bool {
    (name.starts_with(".tmp_") && name.rsplit_once('_').is_some_and(|(_, id)| is_ulid(id)))
        || name.rsplit_once(".tmp.").is_some_and(|(_, id)| is_ulid(id))
}

fn remove_path(path: &Path) -> std::io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(m) if m.is_dir() => fs::remove_dir_all(path),
        Ok(_) => fs::remove_file(path),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

pub(super) fn collect_files_recursive(
    dir: &Path,
    out: &mut Vec<(PathBuf, u64)>,
    recover: bool,
    removed: &mut u64,
) -> std::io::Result<()> {
    for entry in children(dir)? {
        let entry = entry?;
        let path = entry.path();
        if recover && legacy_temp(&entry.file_name().to_string_lossy()) {
            remove_path(&path)?;
            *removed += 1;
            continue;
        }
        let meta = entry.metadata()?;
        if meta.is_dir() {
            collect_files_recursive(&path, out, recover, removed)?;
        } else if meta.is_file() {
            out.push((path, meta.len()));
        } else {
            return Err(invalid("unexpected link or special file in cache"));
        }
    }
    Ok(())
}

/// Dropping the last reader never locks the ledger. This also works when a
/// reader outlives its Hot handle or is being dropped under the Hot LRU lock.
#[derive(Clone)]
pub(crate) struct DiskLease {
    _budget: Arc<DiskBudget>,
    _token: Arc<()>,
}

impl DiskLease {
    // The caller closed the file. Only remove a damaged copy while this is
    // still its sole exact lease, so a concurrent repair cannot be unlinked.
    pub(super) fn discard(self, path: &Path) {
        let mut disk = self._budget.usage.lock().unwrap_or_else(|e| e.into_inner());
        if !disk
            .leases
            .get(path)
            .is_some_and(|v| v.ptr_eq(&Arc::downgrade(&self._token)))
        {
            return;
        }
        drop(self._token);
        if !disk.protected(path, classify_disk_block(path).1) && fs::remove_file(path).is_ok() {
            disk.forget(path);
        }
    }
}

/// A missing permit on a managed reader always bypasses disk. Only the
/// standalone helpers that have no cache manager write directly.
pub(super) enum BlockWrite {
    Managed(DiskReservation),
    Standalone(PathBuf),
}

impl BlockWrite {
    pub(super) fn prepare(
        disk: Option<&LazyDiskTracker>,
        path: PathBuf,
        bytes: u64,
        bypass: bool,
    ) -> Option<Self> {
        if bypass {
            return None;
        }
        match disk {
            Some(disk) => disk.reserve_disk(&path, bytes).ok().map(Self::Managed),
            None => Some(Self::Standalone(path)),
        }
    }

    pub(super) fn save(self, storage: &StorageClient, bytes: &[u8]) -> bool {
        match self {
            Self::Managed(permit) => permit.write_atomic(storage, bytes).is_ok(),
            Self::Standalone(path) => write_file_atomic(storage, &path, bytes).is_ok(),
        }
    }
}

#[derive(Default)]
pub(super) struct EvictionTree {
    files: Vec<PathBuf>,
    pub(super) bytes: u64,
    pub(super) last_access_ms: i64,
    pub(super) metadata: bool,
}

impl EvictionTree {
    pub(super) fn push(&mut self, path: &Path, block: &DiskBlockEntry) {
        self.files.push(path.to_owned());
        self.bytes = self.bytes.saturating_add(block.size_bytes);
        self.last_access_ms = self.last_access_ms.max(block.last_access_ms);
        self.metadata |= block.tier == DiskBlockTier::Metadata;
    }
}

// Group by the immediate child of a segment, never by the extension of
// the namespace. V1 takes precedence over a directory index nested in it.
pub(super) fn archive_root<'a>(path: &'a Path, legacy: &HashSet<&Path>) -> Option<&'a Path> {
    let mut dir = path.parent()?;
    if legacy.contains(dir) {
        return Some(dir);
    }
    while !dir.file_name()?.to_str()?.starts_with("seg_") {
        let parent = dir.parent()?;
        if parent.file_name()?.to_str()?.starts_with("seg_") {
            if legacy.contains(parent) {
                return Some(parent);
            }
            return dir
                .extension()
                .is_some_and(|ext| ext == "idx")
                .then_some(dir);
        }
        dir = parent;
    }
    None
}

impl CacheResidency {
    pub(super) fn evict_tree(&self, disk: &mut DiskUsage, path: &Path, tree: EvictionTree) {
        let tmp = self.budget.root.join(".tmp");
        let staged = tmp.join(format!("cache_{}", Ulid::new()));
        // Rename first. A failed recursive delete or a crash must leave no
        // partial archive under ns/. Keep failed cleanup charged as scratch.
        if fs::create_dir_all(tmp).is_err() || fs::rename(path, &staged).is_err() {
            return;
        }
        for member in tree.files {
            if disk.blocks.get(&member).is_some_and(|block| {
                disk.namespaces
                    .get(&block.ns)
                    .is_some_and(|n| n.size_bytes == block.size_bytes && n.size_bytes != 0)
            }) {
                disk.evictions += 1;
            }
            disk.forget(&member);
            disk.block_evictions += 1;
        }
        if remove_path(&staged).is_err() {
            disk.reserved_bytes += tree.bytes;
            disk.orphans.push((staged, tree.bytes));
        }
    }
}

impl DiskUsage {
    fn leased(&self, path: &Path) -> bool {
        self.leases.get(path).is_some_and(|v| v.strong_count() != 0)
    }

    pub(super) fn protected(&self, path: &Path, evictable: bool) -> bool {
        path.ancestors()
            .any(|p| self.pending.contains(p) || ((!evictable || p == path) && self.leased(p)))
    }

    pub(super) fn tree_busy(&self, path: &Path) -> bool {
        self.pending.iter().any(|p| p.starts_with(path))
            || self
                .leases
                .iter()
                .any(|(p, v)| p.starts_with(path) && v.strong_count() != 0)
            || self.protected(path, false)
    }

    pub(super) fn remove_idle_tree(&self, path: &Path) {
        if !self.tree_busy(path) {
            let _ = remove_path(path);
        }
    }

    fn granted(&mut self, owner: &CacheResidency, bytes: u64, cache: bool) -> Result<()> {
        if !self.orphans.is_empty() {
            self.orphans.retain(|(path, bytes)| {
                if remove_path(path).is_err() {
                    return true;
                }
                self.reserved_bytes -= *bytes;
                false
            });
        }
        let limit = owner.max_disk_bytes;
        // Scratch may borrow unused cache space. The extra headroom is for
        // temporary builds only and cannot turn into additional resident data.
        let peak = limit.saturating_add((limit / 4).min(128 << 20));
        let free = limit.saturating_sub(self.growth_bytes);
        let room = peak.saturating_sub(self.reserved_bytes);
        let available = if cache { free.min(room) } else { room };
        if bytes <= available {
            let target = (free - if cache { bytes } else { 0 }).min(room - bytes);
            owner.trim_to(self, None, target, true);
            // An unsuccessful cleanup may have moved resident bytes to
            // the staging ledger during trim_to. Recheck total headroom.
            if self.total_bytes <= target
                && bytes
                    <= peak
                        .saturating_sub(self.reserved_bytes)
                        .saturating_sub(self.total_bytes)
            {
                self.reserved_bytes += bytes;
                if cache {
                    self.growth_bytes += bytes;
                }
                self.peak_bytes = self.peak_bytes.max(self.total_bytes + self.reserved_bytes);
                return Ok(());
            }
        }
        self.rejections += 1;
        Err(KallimaError::ResourceExhausted {
            pool: "disk_cache",
            requested: bytes,
            available: available.saturating_sub(self.total_bytes),
        })
    }

    fn register(&mut self, path: PathBuf, size_bytes: u64, ns: &str, now: i64) {
        let (tier, evictable_while_hot) = classify_disk_block(&path);
        let old = self.blocks.insert(
            path,
            DiskBlockEntry {
                ns: ns.to_owned(),
                size_bytes,
                tier,
                evictable_while_hot,
                last_access_ms: now,
            },
        );
        let total = self
            .namespaces
            .get(ns)
            .map_or(0, |n| n.size_bytes)
            .saturating_sub(old.map_or(0, |b| b.size_bytes))
            .saturating_add(size_bytes);
        self.set_size(ns, total, now);
    }

    fn forget(&mut self, path: &Path) {
        if let Some(b) = self.blocks.remove(path) {
            let total = self.namespaces.get(&b.ns).map_or(0, |n| n.size_bytes);
            self.set_size(&b.ns, total.saturating_sub(b.size_bytes), b.last_access_ms);
        }
    }
}

impl DiskBudget {
    fn lease_disk(self: &Arc<Self>, path: &Path) -> DiskLease {
        let mut disk = self.usage.lock().unwrap_or_else(|e| e.into_inner());
        disk.lease_calls = disk.lease_calls.wrapping_add(1);
        if disk.lease_calls.is_multiple_of(256) {
            disk.leases.retain(|_, v| v.strong_count() != 0);
        }
        let token = disk
            .leases
            .get(path)
            .and_then(Weak::upgrade)
            .unwrap_or_else(|| {
                let token = Arc::new(());
                disk.leases.insert(path.to_owned(), Arc::downgrade(&token));
                token
            });
        DiskLease {
            _budget: self.clone(),
            _token: token,
        }
    }
}

impl CacheResidency {
    fn reserve_disk(self: &Arc<Self>, path: Option<&Path>, bytes: u64) -> Result<DiskReservation> {
        let mut disk = self.disk();
        let mut namespace = String::new();
        if let Some(path) = path {
            let relative = path
                .strip_prefix(self.budget.root.join("ns"))
                .map_err(|_| invalid("cache target outside namespace root"))?;
            if relative.components().count() < 2
                || relative
                    .components()
                    .any(|c| !matches!(c, Component::Normal(_)))
            {
                return Err(invalid("invalid cache target").into());
            }
            namespace = relative
                .iter()
                .next()
                .and_then(|n| n.to_str())
                .ok_or_else(|| invalid("invalid namespace"))?
                .to_owned();
            if disk
                .pending
                .iter()
                .any(|p| path.starts_with(p) || p.starts_with(path))
            {
                disk.rejections += 1;
                return Err(KallimaError::ResourceExhausted {
                    pool: "disk_fill_in_progress",
                    requested: bytes,
                    available: 0,
                });
            }
            if disk.blocks.contains_key(path) && !path.try_exists()? {
                disk.forget(path);
            }
            disk.pending.insert(path.to_owned());
        }
        if let Err(e) = disk.granted(self, bytes, path.is_some()) {
            if let Some(path) = path {
                disk.pending.remove(path);
            }
            return Err(e);
        }
        Ok(DiskReservation {
            owner: self.clone(),
            target: path.map(Path::to_owned),
            namespace,
            stage: self
                .budget
                .root
                .join(".tmp")
                .join(format!("cache_{}", Ulid::new())),
            created: false,
            bytes,
        })
    }
}

/// A permit covers the whole staging copy up to the rename under the ledger
/// lock. Cancellation and failed writes discard private data before refund.
#[must_use]
pub(crate) struct DiskReservation {
    owner: Arc<CacheResidency>,
    target: Option<PathBuf>,
    namespace: String,
    stage: PathBuf,
    created: bool,
    bytes: u64,
}

impl DiskReservation {
    pub(crate) fn grow_to(&mut self, total: u64) -> Result<()> {
        if total > self.bytes {
            self.owner
                .disk()
                .granted(&self.owner, total - self.bytes, self.target.is_some())?;
            self.bytes = total;
        }
        Ok(())
    }

    pub(crate) fn temp_dir(&mut self) -> Result<&Path> {
        if !self.created {
            fs::create_dir_all(self.owner.budget.root.join(".tmp"))?;
            fs::create_dir(&self.stage)?;
            self.created = true;
        }
        Ok(&self.stage)
    }

    pub(crate) fn write_atomic(self, storage: &StorageClient, bytes: &[u8]) -> Result<()> {
        if bytes.len() as u64 > self.bytes {
            return Err(invalid("cache write exceeds reservation").into());
        }
        self.install(storage, |stage| fs::write(stage, bytes).map_err(Into::into))
    }

    /// The extractor receives a private, absent destination with the same
    /// basename. Its own decoding loop must bound output *before* writing.
    pub(crate) fn install(
        mut self,
        storage: &StorageClient,
        fill: impl FnOnce(&Path) -> Result<()>,
    ) -> Result<()> {
        let target = self
            .target
            .clone()
            .ok_or_else(|| invalid("scratch cannot be published"))?;
        let stage = self.temp_dir()?.join(
            target
                .file_name()
                .ok_or_else(|| invalid("missing filename"))?,
        );
        fill(&stage)?;
        let mut files = Vec::new();
        let meta = fs::symlink_metadata(&stage)?;
        if meta.is_file() {
            files.push((target.clone(), meta.len()));
        } else if meta.is_dir() {
            collect_files_recursive(&stage, &mut files, false, &mut 0)?;
            for (path, _) in &mut files {
                *path = target.join(
                    path.strip_prefix(&stage)
                        .map_err(|_| invalid("invalid staging path"))?,
                );
            }
        } else {
            return Err(invalid("expected staged file or directory").into());
        }
        let mut remaining = self.bytes;
        for (_, bytes) in &files {
            remaining = remaining
                .checked_sub(*bytes)
                .ok_or_else(|| invalid("cache entry exceeds reservation"))?;
        }
        storage.check_cache_rename(&target)?;
        let mut disk = self.owner.disk();
        if target.try_exists()? && disk.protected_reader(&target) {
            return Err(invalid("cannot replace leased cache data").into());
        }
        fs::create_dir_all(target.parent().ok_or_else(|| invalid("missing parent"))?)?;
        fs::rename(&stage, &target)?;
        let now = self.owner.clock.now_ms();
        for (path, size) in files {
            disk.register(path, size, &self.namespace, now);
        }
        disk.growth_bytes -= self.bytes;
        disk.reserved_bytes -= self.bytes;
        disk.pending.remove(&target);
        self.target = None;
        self.bytes = 0;
        Ok(())
    }
}

impl Drop for DiskReservation {
    fn drop(&mut self) {
        let removed = !self.created || remove_path(&self.stage).is_ok();
        let mut disk = self.owner.disk();
        if let Some(path) = &self.target {
            disk.pending.remove(path);
            disk.growth_bytes -= self.bytes;
        }
        if removed {
            disk.reserved_bytes -= self.bytes;
        } else {
            // A failed cleanup still consumes the temporary budget.
            disk.orphans.push((self.stage.clone(), self.bytes));
        }
    }
}

impl DiskUsage {
    fn protected_reader(&self, path: &Path) -> bool {
        let (_, evictable) = classify_disk_block(path);
        path.ancestors()
            .any(|p| (!evictable || p == path) && self.leased(p))
    }
}

impl NamespaceCacheManager {
    pub(crate) fn reserve_disk(&self, path: &Path, bytes: u64) -> Result<DiskReservation> {
        self.residency.reserve_disk(Some(path), bytes)
    }

    pub(crate) fn reserve_temp(&self, bytes: u64) -> Result<DiskReservation> {
        self.residency.reserve_disk(None, bytes)
    }

    pub(crate) fn lease_disk(&self, path: &Path) -> DiskLease {
        self.residency.budget.lease_disk(path)
    }

    pub(crate) fn invalidate_disk(&self, path: &Path) -> Result<()> {
        let mut disk = self.residency.disk();
        // These control files are copied and closed under the segment
        // fill guard. Readers hold the decoded summaries, never mappings
        // of these files. Respect exact file leases and pending installs.
        let copied = path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| {
                name == KSEG_V2_FOOTER_CACHE_FILE
                    || name == VEC_HEADER_CACHE_FILE
                    || (name.starts_with("vec_header.") && name.ends_with(".bin"))
            });
        if !path.starts_with(self.cfg.dir.join("ns"))
            || path.components().any(|c| c == Component::ParentDir)
            || disk.protected(path, copied || classify_disk_block(path).1)
        {
            return Err(invalid("cannot discard protected cache data").into());
        }
        match fs::remove_file(path) {
            Err(e) if e.kind() != ErrorKind::NotFound => return Err(e.into()),
            _ => disk.forget(path),
        }
        Ok(())
    }
}

impl LazyDiskTracker {
    pub(super) fn reserve_disk(&self, path: &Path, bytes: u64) -> Result<DiskReservation> {
        self.owner
            .upgrade()
            .ok_or(KallimaError::EngineClosed)?
            .reserve_disk(Some(path), bytes)
    }

    pub(super) fn lease_disk(&self, path: &Path) -> DiskLease {
        self.budget.lease_disk(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::ManualClock;
    use crate::index::default_registry;
    use crate::storage::fault_inject::{FailpointKind, FaultAction, FaultRule};
    use object_store::memory::InMemory;

    fn open(dir: &Path, bytes: u64) -> Result<NamespaceCacheManager> {
        NamespaceCacheManager::new(
            CacheConfig {
                dir: dir.to_owned(),
                max_disk_bytes: bytes,
                ..Default::default()
            },
            Arc::new(StorageClient::new(Arc::new(InMemory::new()), None)),
            Arc::new(default_registry()),
            Arc::new(ManualClock::new(1)),
        )
    }

    #[test]
    fn concurrency_cancellation_and_rename_failure_are_charged_once() -> Result<()> {
        let root = tempfile::tempdir()?;
        let a = open(root.path(), 16)?;
        let b = open(root.path(), 16)?;
        let path = a.seg_cache_dir("a/g/1", "a").join(DOCS_KCOL_FILE);
        let other = b.seg_cache_dir("b", "b").join(DOCS_KCOL_FILE);
        let gate = std::sync::Barrier::new(2);
        let (ra, rb) = std::thread::scope(|s| {
            let task = s.spawn(|| {
                gate.wait();
                a.reserve_disk(&path, 10)
            });
            gate.wait();
            let rb = b.reserve_disk(&other, 10);
            (task.join().unwrap(), rb)
        });
        assert_ne!(ra.is_ok(), rb.is_ok());
        assert_eq!(a.metrics().disk_reserved_bytes, 10);
        let mut permit = ra.or(rb)?;
        assert!(permit.grow_to(17).is_err());
        let part = permit.temp_dir()?.join("partial");
        fs::write(&part, [0; 5])?;
        drop(permit);
        assert!(!part.exists());
        assert_eq!(b.metrics().disk_reserved_bytes, 0);
        a.storage.fault_injector().add_rule(FaultRule::once(
            FailpointKind::CacheAtomicRename,
            FaultAction::Enospc,
        ));
        assert!(a
            .reserve_disk(&path, 16)?
            .write_atomic(&a.storage, &[0; 16])
            .is_err());
        assert_eq!(a.metrics().disk_reserved_bytes, 0);
        assert!(!path.exists());
        a.reserve_disk(&path, 16)?
            .write_atomic(&a.storage, &[1; 16])?;
        assert_eq!(b.metrics().disk_cache_bytes, 16);
        assert_eq!(a.metrics().disk_peak_bytes, 16);
        assert!(open(root.path(), 17).is_err());
        Ok(())
    }

    #[test]
    fn leases_survive_manager_drop_and_only_explicitly_lease_lazy_blocks() -> Result<()> {
        let root = tempfile::tempdir()?;
        let a = open(root.path(), 16)?;
        let dir = a.seg_cache_dir("q/g/a", "s");
        let data = dir.join(DOCS_KCOL_FILE);
        let block = dir.join(FT_BLOCKS_CACHE_DIR).join("b_01.bin");
        let lease = a.lease_disk(&dir);
        a.reserve_disk(&data, 12)?
            .write_atomic(&a.storage, &[3; 12])?;
        a.reserve_disk(&block, 4)?
            .write_atomic(&a.storage, b"lazy")?;
        let tracker = LazyDiskTracker::new(&a.residency, "q");
        drop(a);
        // A cursor detached from its engine still needs an exact read lease.
        let hold = tracker.lease_disk(&block);
        assert!(matches!(
            tracker.reserve_disk(&block, 4),
            Err(KallimaError::EngineClosed)
        ));
        let b = open(root.path(), 16)?;
        let next = b.del_cache_path("other", "s", 1);
        b.purge_local("q");
        b.prune_local_old_segments("q/g/a", &[]);
        assert!(b.reserve_disk(&next, 4).is_err());
        assert!(block.exists() && data.exists());
        drop(hold);
        assert!(b.reserve_disk(&next, 5).is_err());
        assert!(block.exists());
        b.reserve_disk(&next, 4)?
            .write_atomic(&b.storage, b"next")?;
        assert!(!block.exists() && data.exists());
        drop(lease);
        b.prune_local_old_segments("q/g/a", &[]);
        assert!(!data.exists());
        assert_eq!(b.metrics().disk_cache_bytes, 4);
        Ok(())
    }

    #[test]
    fn interrupted_install_is_private_and_recovered_by_next_process() -> Result<()> {
        const CRASH_DIR: &str = "KALLIMA_TEST_PRIVATE_CACHE_STAGE";
        if let Some(dir) = std::env::var_os(CRASH_DIR) {
            let cache = open(Path::new(&dir), 64)?;
            let live = cache.seg_cache_dir("books", "a").join(DOCS_KCOL_FILE);
            cache
                .reserve_disk(&live, 9)?
                .write_atomic(&cache.storage, b"published")?;
            let path = cache.seg_cache_dir("books", "b").join(DOCS_KCOL_FILE);
            // Exit while holding the permit, directory lock and file. No Drop
            // handlers run. A partial file must not be visible in the reader tree.
            return cache
                .reserve_disk(&path, 48)?
                .install(&cache.storage, |stage| {
                    use std::io::Write;
                    let mut file = fs::File::create(stage)?;
                    file.write_all(b"incomplete")?;
                    file.sync_all()?;
                    std::process::exit(97)
                });
        }
        let root = tempfile::tempdir()?;
        let child = std::process::Command::new(std::env::current_exe()?)
            .arg("interrupted_install_is_private_and_recovered_by_next_process")
            .env(CRASH_DIR, root.path())
            .output()?;
        assert_eq!(child.status.code(), Some(97), "{child:?}");
        assert_eq!(fs::read_dir(root.path().join(".tmp"))?.count(), 1);
        let cache = open(root.path(), 64)?;
        let path = cache.seg_cache_dir("books", "b").join(DOCS_KCOL_FILE);
        assert!(!path.exists());
        assert_eq!(cache.metrics().disk_recovered_temps, 1);
        assert_eq!(cache.metrics().disk_reserved_bytes, 0);
        assert_eq!(cache.metrics().disk_cache_bytes, 9);
        assert_eq!(
            fs::read(cache.seg_cache_dir("books", "a").join(DOCS_KCOL_FILE))?,
            b"published"
        );
        cache
            .reserve_disk(&path, 48)?
            .write_atomic(&cache.storage, &[7; 48])?;
        assert_eq!(cache.metrics().disk_cache_bytes, 57);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn final_disk_lease_releases_lock_even_with_an_inherited_descriptor() -> Result<()> {
        let root = tempfile::tempdir()?;
        let cache = open(root.path(), 64)?;
        let lease = cache.lease_disk(&cache.seg_cache_dir("books", "first"));
        // dup and fork both share the same open file description.
        let child = cache.residency.budget._lock.0.try_clone()?;
        let observer = fs::File::open(root.path().join(".kallima-cache.lock"))?;
        drop(cache);
        assert!(observer.try_lock().is_err());
        drop(lease);
        observer.try_lock().map_err(Error::from)?;
        observer.unlock()?;
        drop(child);
        Ok(())
    }

    #[test]
    fn recovery_cleans_only_known_staging_and_rebuilds_budget() -> Result<()> {
        let root = tempfile::tempdir()?;
        let seg = root.path().join("ns/ns/g/a/seg_a");
        fs::create_dir_all(&seg)?;
        fs::write(seg.join(DOCS_KCOL_FILE), b"docs")?;
        fs::write(seg.join(DOCS_VEC_FILE), b"cold")?;
        fs::write(seg.join(format!("b.tmp.{}", Ulid::new())), b"stale")?;
        fs::write(seg.join(format!(".tmp_footer_{}", Ulid::new())), b"stale")?;
        for name in ["compact", "cache", "unrelated"] {
            let stage = root
                .path()
                .join(".tmp")
                .join(format!("{name}_{}", Ulid::new()));
            fs::create_dir_all(&stage)?;
            fs::write(stage.join("doc"), b"stale")?;
        }
        let a = open(root.path(), 4)?;
        assert_eq!(a.metrics().disk_recovered_temps, 4);
        assert_eq!(fs::read_dir(root.path().join(".tmp"))?.count(), 1);
        assert_eq!(a.metrics().disk_cache_bytes, 4);
        assert!(seg.join(DOCS_KCOL_FILE).exists());
        assert!(!seg.join(DOCS_VEC_FILE).exists());
        let lock = fs::File::open(root.path().join(".kallima-cache.lock"))?;
        assert!(lock.try_lock().is_err());
        drop(a);
        lock.try_lock().map_err(Error::from)?;
        assert!(open(root.path(), 4).is_err());
        lock.unlock()?;
        drop(lock);
        let b = open(root.path(), 4)?;
        assert_eq!(b.metrics().disk_recovered_temps, 0);
        assert_eq!(b.metrics().disk_cache_bytes, 4);
        Ok(())
    }

    #[test]
    fn eviction_does_not_leave_a_partial_archive_as_a_false_cache_hit() -> Result<()> {
        for legacy in [false, true] {
            let root = tempfile::tempdir()?;
            let seg = root.path().join("ns/data/g/001/seg_s");
            let index = seg.join(FT_ARTIFACT_FILE);
            let nested = index.join("parts/a");
            fs::create_dir_all(nested.parent().unwrap())?;
            fs::write(&nested, b"abcde")?;
            fs::write(index.join("z"), b"12345")?;
            let docs = seg.join(if legacy {
                crate::storage::kseg::DOCS_JSONL_FILE
            } else {
                DOCS_KCOL_FILE
            });
            fs::write(&docs, b"data")?;
            if legacy {
                fs::write(seg.join(SEG_META_FILE), b"{}")?;
            }
            let cache = open(root.path(), if legacy { 16 } else { 14 })?;
            let held = cache.lease_disk(&nested);
            let other = cache.del_cache_path("s", "t", 1);
            assert!(cache.reserve_disk(&other, 5).is_err());
            assert!(nested.exists() && docs.exists());
            drop(held);
            cache
                .reserve_disk(&other, 1)?
                .write_atomic(&cache.storage, b"b")?;
            assert!(!index.exists());
            assert_eq!(docs.exists(), !legacy);
            assert_eq!(seg.exists(), !legacy);
            assert_eq!(cache.metrics().disk_cache_bytes, if legacy { 1 } else { 5 });
            assert_eq!(cache.metrics().disk_reserved_bytes, 0);
        }
        Ok(())
    }

    #[test]
    fn bounded_scratch_and_corrupt_block_repair() -> Result<()> {
        let root = tempfile::tempdir()?;
        let empty = open(root.path(), 0)?;
        let path = empty
            .seg_cache_dir("t", "s")
            .join(FT_BLOCKS_CACHE_DIR)
            .join("b_02.bin");
        assert!(empty.reserve_disk(&path, 1).is_err());
        assert!(!path.exists());
        drop(empty);
        let a = open(root.path(), 16)?;
        a.reserve_disk(&path, 16)?
            .write_atomic(&a.storage, &[9; 16])?;
        a.pin_namespace("t")?;
        let mut tmp = a.reserve_temp(4)?;
        assert_eq!(a.metrics().disk_peak_bytes, 20);
        assert!(tmp.grow_to(5).is_err());
        drop(tmp);
        a.invalidate_disk(&path)?;
        assert_eq!(a.metrics().disk_cache_bytes, 0);
        a.reserve_disk(&path, 16)?
            .write_atomic(&a.storage, &[8; 16])?;
        assert_eq!(fs::read(path)?, vec![8; 16]);
        Ok(())
    }
}
