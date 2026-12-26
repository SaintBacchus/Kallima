//! Only a hint for fetching coarse prefixes. One lazy fetch per vector
//! space in this hydration, always bound to the complete immutable root.
use super::*;
use navigation::{Directory, MAX_BYTES};
use tokio::sync::OnceCell;

struct Space<'a> {
    name: Option<&'a str>,
    value: OnceCell<Option<(Directory<'a>, QueryMemoryGuard)>>,
}

pub(super) struct Routes<'a> {
    view: &'a Manifest,
    physical: &'a str,
    spaces: HashMap<&'a str, Space<'a>>,
}

pub(super) struct Headers<'a, 'view> {
    pub(super) seg: &'a SegmentRef,
    pub(super) primary: bool,
    pub(super) named: &'a BTreeSet<String>,
    pub(super) routes: Option<&'a Routes<'view>>,
}

impl<'a> Routes<'a> {
    pub(super) fn upgrade(
        cache: &NamespaceCacheManager,
        physical: &'a str,
        view: &'a Manifest,
        needs: &SegmentNeeds,
        current: &[ActiveSegment],
    ) -> Option<Self> {
        Self::plan(
            cache,
            physical,
            view,
            needs,
            view.segments.iter().filter(|seg| {
                !current
                    .iter()
                    .any(|old| old.reader.seg_id == seg.seg_id && old.reader.satisfies(needs))
            }),
        )
    }

    pub(super) fn plan<'b>(
        cache: &NamespaceCacheManager,
        physical: &'a str,
        view: &'a Manifest,
        needs: &SegmentNeeds,
        pending: impl Iterator<Item = &'b SegmentRef> + Clone,
    ) -> Option<Self> {
        if !needs.lazy_vec_ok
            || view.navigation.is_empty()
            || cache.storage.key_provider().is_some()
            || generation_ns(&view.namespace_id, view.generation.as_deref()) != physical
        {
            return None;
        }
        // A selective filter or a partial upgrade must not fetch an
        // entire namespace directory just to warm a few cold readers.
        // Require at least two cold prefixes and half of this view.
        let minimum = view.segments.len().div_ceil(2).max(2);
        let mut spaces = HashMap::new();
        for item in &view.navigation {
            let name = item.space.as_deref();
            let requested = match name {
                None => needs.vector,
                Some(space) => needs.named_vectors.contains(space),
            };
            if !requested || view.navigation_for(name).is_none() {
                continue;
            }
            let header = vec_header_cache_file_for(name);
            let full = name.map_or_else(|| VEC_ARTIFACT_FILE.to_owned(), named_vec_artifact_file);
            let missing = pending
                .clone()
                .filter(|seg| {
                    if !seg.vector_engine.starts_with("ivf-rabitq") {
                        return false;
                    }
                    let dir = cache.seg_cache_dir(physical, &seg.seg_id);
                    !dir.join(&header).exists() && !dir.join(&full).exists()
                })
                .take(minimum)
                .count();
            if missing == minimum {
                spaces.insert(
                    name.unwrap_or_default(),
                    Space {
                        name,
                        value: OnceCell::new(),
                    },
                );
            }
        }
        (!spaces.is_empty()).then_some(Self {
            view,
            physical,
            spaces,
        })
    }

    async fn load(
        &self,
        cache: &NamespaceCacheManager,
        space: Option<&'a str>,
    ) -> Result<Option<(Directory<'a>, QueryMemoryGuard)>> {
        let Some((host, reference)) = self.view.navigation_for(space) else {
            return Ok(None);
        };
        let Some(end) = reference
            .offset
            .checked_add(reference.len)
            .filter(|end| *end <= host.size_bytes)
        else {
            return Ok(None);
        };
        let Some(charge) = cache.reserve_probe(reference.len, MAX_BYTES as u64) else {
            return Ok(None);
        };
        let key = cache.storage.segment_key(self.physical, &host.seg_id);
        let Some(bytes) = cache.storage.get_range(&key, reference.offset..end).await? else {
            return Ok(None);
        };
        let directory = Directory::open(
            self.view,
            space,
            bytes,
            reference.len,
            reference.crc32,
            &cache.memory,
        )?;
        Ok(Some((directory, charge)))
    }

    pub(super) async fn install(
        &self,
        cache: &NamespaceCacheManager,
        seg: &SegmentRef,
        footer: &KsegV2Footer,
        dir: &Path,
        name: Option<&str>,
    ) -> Result<bool> {
        let Some(space) = self
            .spaces
            .get(name.unwrap_or_default())
            .filter(|s| s.name == name)
        else {
            return Ok(false);
        };
        let path = dir.join(vec_header_cache_file_for(name));
        if path.exists() {
            return Ok(false);
        }
        let loaded = space
            .value
            .get_or_try_init(|| async {
                // A failed optional lookup is shared too. Never swallow query
                // cancellation, deadline expiry, or a hard limit on bytes read.
                match self.load(cache, space.name).await {
                    Err(
                        e @ (KallimaError::Cancelled(_)
                        | KallimaError::DeadlineExceeded { .. }
                        | KallimaError::CircuitBreakerTripped { .. }),
                    ) => Err(e),
                    Err(_) => Ok(None),
                    Ok(value) => Ok(value),
                }
            })
            .await?;
        let Some(bytes) = loaded.as_ref().and_then(|(d, _)| d.prefix(seg, footer)) else {
            return Ok(false);
        };
        // We hold the segment fill guard. Use the normal atomic cache
        // installation so all later readers, including older ones, agree.
        cache
            .reserve_disk(&path, bytes.len() as u64)?
            .write_atomic(&cache.storage, bytes)?;
        Ok(true)
    }
}
