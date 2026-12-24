//! Immutable, generation-local routing pages. Only an explicit root can open a
//! directory. Staging pages never publishes a root or changes single-stream IO.
use std::collections::HashSet;
use std::ops::RangeInclusive;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use ulid::Ulid;

use super::{generation_ns, validate_namespace_id, StorageClient};
use crate::error::{KallimaError, Result};

const FORMAT: u32 = 1;
const HASH: &str = "utf8-fnv1a64-05-fmix64-v1";
const MAX_ROUTES: usize = 32;

/// The input is the exact UTF-8 ID used by the WAL and docs.kcol. The full ID
/// still determines document equality, even when two hashes collide.
pub fn hash_id(id: &str) -> u64 {
    super::layout::stats::hash_str_deterministic(id)
}

/// The right edge of a half-open interval. Top is 2^64, distinct from u64::MAX.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Upper {
    Exclusive(u64),
    Top,
}

impl Upper {
    fn contains_below(self, hash: u64) -> bool {
        match self {
            Self::Exclusive(end) => hash < end,
            Self::Top => true,
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Route {
    pub start: u64,
    pub end: Upper,
    pub partition: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PageRef {
    id: String,
    crc32: u32,
}

/// Embedded in the enclosing commit. References are IDs, never object paths.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoutingRoot {
    format: u32,
    hash: String,
    namespace: String,
    generation: Option<String>,
    epoch: u64,
    next_partition: u64,
    pages: Vec<PageRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    parent_crc32: Option<u32>,
    directory_crc32: u32,
}

impl RoutingRoot {
    pub(super) fn belongs_to(&self, ns: &str, generation: Option<&str>) -> bool {
        self.namespace == ns && self.generation.as_deref() == generation
    }

    pub(super) fn follows(&self, base: &Self) -> bool {
        self == base
            || (base.epoch.checked_add(1) == Some(self.epoch)
                && self.parent_crc32 == Some(base.directory_crc32))
    }

    // Bind the ordered page set to the allocator and the edit that produced
    // it. A valid old leaf can have exactly the same bounds as its successor.
    fn checksum(&self) -> u32 {
        let mut crc = crc32fast::Hasher::new();
        crc.update(&self.epoch.to_le_bytes());
        crc.update(&self.next_partition.to_le_bytes());
        for leaf in &self.pages {
            crc.update(leaf.id.as_bytes());
            crc.update(&leaf.crc32.to_le_bytes());
        }
        crc.finalize()
    }

    pub(super) fn objects(&self) -> impl Iterator<Item = String> + '_ {
        self.pages.iter().map(|p| format!("routing/{}.json", p.id))
    }

    fn page_key(&self, id: &str) -> String {
        let physical = generation_ns(&self.namespace, self.generation.as_deref());
        format!("ns/{physical}/routing/{id}.json")
    }

    async fn stage(&self, store: &StorageClient, rows: &[Route]) -> Result<PageRef> {
        let data =
            serde_json::to_vec(rows).map_err(|e| KallimaError::Serialization(e.to_string()))?;
        let reference = PageRef {
            id: Ulid::new().to_string(),
            crc32: crc32fast::hash(&data),
        };
        let key = store.key(&self.page_key(&reference.id));
        store.put_create(&key, data.into()).await?;
        Ok(reference)
    }
}

fn validate_scope(ns: &str, generation: Option<&str>) -> Result<()> {
    validate_namespace_id(ns)?;
    if let Some(tag) = generation {
        let valid = tag.parse::<Ulid>().is_ok_and(|id| id.to_string() == tag)
            || tag
                .strip_prefix("r-")
                .and_then(|n| n.parse::<u64>().ok())
                .is_some_and(|n| n > 0 && tag == format!("r-{n}"));
        if !valid {
            return Err(KallimaError::InvalidArgument(
                "invalid directory generation".into(),
            ));
        }
    }
    Ok(())
}

fn corrupt(reason: &str) -> KallimaError {
    KallimaError::CorruptArtifact(format!("invalid routing directory: {reason}"))
}

/// A pinned in-memory view. Edits create a new root and share unmodified leaves.
/// Readers never discover pages by LIST or follow a mutable "latest" pointer.
pub struct Directory {
    store: Arc<StorageClient>,
    root: RoutingRoot,
    pages: Vec<Arc<[Route]>>,
    // Only an actual edit can create a publication capability. Reopening
    // bytes from storage does not confer a new right to publish old pages.
    publication: Option<std::sync::OnceLock<String>>,
}

impl Directory {
    /// Prepare the first explicit directory in an isolated namespace. The
    /// implicit v3 single-stream route never invokes this constructor.
    pub async fn single(
        store: Arc<StorageClient>,
        ns: &str,
        generation: Option<&str>,
    ) -> Result<Self> {
        validate_scope(ns, generation)?;
        let mut root = RoutingRoot {
            format: FORMAT,
            hash: HASH.to_owned(),
            namespace: ns.to_owned(),
            generation: generation.map(str::to_owned),
            epoch: 0,
            next_partition: 2,
            pages: Vec::new(),
            parent_crc32: None,
            directory_crc32: 0,
        };
        let rows = [Route {
            start: 0,
            end: Upper::Top,
            partition: 1,
        }];
        root.pages.push(root.stage(&store, &rows).await?);
        root.directory_crc32 = root.checksum();
        Ok(Self {
            store,
            root,
            pages: vec![Arc::from(rows)],
            publication: Some(Default::default()),
        })
    }

    /// The namespace and generation must come from the caller's pinned view.
    /// Reject malformed ranges before making any part of the directory usable.
    pub async fn open(
        store: Arc<StorageClient>,
        ns: &str,
        generation: Option<&str>,
        root: RoutingRoot,
    ) -> Result<Self> {
        validate_scope(ns, generation)?;
        if root.namespace != ns || root.generation.as_deref() != generation {
            return Err(corrupt("namespace or generation mismatch"));
        }
        if root.format != FORMAT || root.hash != HASH {
            return Err(KallimaError::UnsupportedManifest(
                "unknown routing format or hash specification".into(),
            ));
        }

        if root.checksum() != root.directory_crc32 {
            return Err(corrupt("root checksum mismatch"));
        }
        let mut pages = Vec::with_capacity(root.pages.len());
        let mut expected = Upper::Exclusive(0);
        let mut ids = HashSet::new();
        for page in &root.pages {
            if !page
                .id
                .parse::<Ulid>()
                .is_ok_and(|id| id.to_string() == page.id)
            {
                return Err(corrupt("invalid page ID"));
            }
            let key = store.key(&root.page_key(&page.id));
            let data = store
                .get_bytes(&key)
                .await?
                .ok_or_else(|| corrupt("missing page"))?;
            if crc32fast::hash(&data) != page.crc32 {
                return Err(corrupt("page checksum mismatch"));
            }
            let rows: Vec<Route> =
                serde_json::from_slice(&data).map_err(|e| corrupt(&e.to_string()))?;
            if rows.is_empty() || rows.len() > MAX_ROUTES {
                return Err(corrupt("invalid page size"));
            }
            for row in &rows {
                if expected != Upper::Exclusive(row.start) || !row.end.contains_below(row.start) {
                    return Err(corrupt("gap, overlap or empty range"));
                }
                if row.partition == 0
                    || row.partition >= root.next_partition
                    || !ids.insert(row.partition)
                {
                    return Err(corrupt("invalid or repeated partition ID"));
                }
                expected = row.end;
            }
            pages.push(Arc::from(rows));
        }
        if expected != Upper::Top {
            return Err(corrupt("missing final range"));
        }
        // Each split consumes two IDs and adds one range. Each merge consumes
        // one ID and removes one range. Never allow a restored allocator to rewind.
        let splits_twice = u128::from(root.epoch) + ids.len() as u128 - 1;
        if !ids.contains(&(root.next_partition - 1))
            || (root.epoch > 0 && ids.contains(&1))
            || !splits_twice.is_multiple_of(2)
            || splits_twice / 2 > u128::from(root.epoch)
            || u128::from(root.next_partition) != 2 + u128::from(root.epoch) + splits_twice / 2
        {
            return Err(corrupt("inconsistent epoch or partition allocator"));
        }
        Ok(Self {
            store,
            root,
            pages,
            publication: None,
        })
    }

    pub(super) fn claim(&self, owner: String) -> Result<()> {
        if self
            .publication
            .as_ref()
            .is_some_and(|claim| claim.get_or_init(|| owner.clone()) == &owner)
        {
            Ok(())
        } else {
            Err(KallimaError::PreconditionFailed(
                "directory was not staged for this publication".into(),
            ))
        }
    }

    pub fn root(&self) -> &RoutingRoot {
        &self.root
    }

    pub fn epoch(&self) -> u64 {
        self.root.epoch
    }

    pub fn ranges(&self) -> impl Iterator<Item = Route> + '_ {
        self.pages.iter().flat_map(|p| p.iter().copied())
    }

    pub fn route(&self, id: &str) -> u64 {
        self.partition(hash_id(id))
    }

    pub fn partition(&self, hash: u64) -> u64 {
        // All constructors guarantee non-empty pages and exact coverage from 0.
        let page = self.pages.partition_point(|p| p[0].start <= hash) - 1;
        let rows = &self.pages[page];
        rows[rows.partition_point(|r| r.start <= hash) - 1].partition
    }

    fn locate(&self, partition: u64) -> Result<(usize, usize)> {
        self.pages
            .iter()
            .enumerate()
            .find_map(|(i, rows)| {
                rows.iter()
                    .position(|r| r.partition == partition)
                    .map(|j| (i, j))
            })
            .ok_or_else(|| KallimaError::InvalidArgument(format!("unknown partition {partition}")))
    }

    /// Split at a strict interior cut. The parent ID retires with its range.
    pub async fn split(&self, parent: u64, at: u64) -> Result<Self> {
        let (p, i) = self.locate(parent)?;
        let row = self.pages[p][i];
        if at <= row.start || !row.end.contains_below(at) {
            return Err(KallimaError::InvalidArgument(
                "split outside partition interior".into(),
            ));
        }
        let left = self.root.next_partition;
        let right = left
            .checked_add(1)
            .ok_or_else(|| corrupt("partition ID exhausted"))?;
        let mut rows = self.pages[p].to_vec();
        rows[i] = Route {
            end: Upper::Exclusive(at),
            partition: left,
            ..row
        };
        rows.insert(
            i + 1,
            Route {
                start: at,
                end: row.end,
                partition: right,
            },
        );
        self.replace(p..=p, rows, 2).await
    }

    /// Merge exactly two adjacent ranges in ascending order, including across pages.
    pub async fn merge(&self, left: u64, right: u64) -> Result<Self> {
        let (p, i) = self.locate(left)?;
        let (q, j) = self.locate(right)?;
        let a = self.pages[p][i];
        let b = self.pages[q][j];
        if a.end != Upper::Exclusive(b.start) {
            return Err(KallimaError::InvalidArgument(
                "merge requires adjacent ranges in order".into(),
            ));
        }
        let mut rows = self.pages[p][..i].to_vec();
        rows.push(Route {
            start: a.start,
            end: b.end,
            partition: self.root.next_partition,
        });
        rows.extend_from_slice(&self.pages[q][j + 1..]);
        self.replace(p..=q, rows, 1).await
    }

    async fn replace(
        &self,
        touched: RangeInclusive<usize>,
        rows: Vec<Route>,
        allocated: u64,
    ) -> Result<Self> {
        let mut root = self.root.clone();
        root.epoch = root
            .epoch
            .checked_add(1)
            .ok_or_else(|| corrupt("epoch exhausted"))?;
        root.next_partition = root
            .next_partition
            .checked_add(allocated)
            .ok_or_else(|| corrupt("partition ID exhausted"))?;
        let mut pages = self.pages.clone();
        let mut refs = Vec::new();
        let mut leaves = Vec::new();
        // Either one page overflows or two boundary pages are joined. Balance
        // only these rows. No unaffected page is fetched or serialized.
        let cuts: &[&[Route]] = if rows.len() > MAX_ROUTES {
            let (left, right) = rows.split_at(rows.len() / 2);
            &[left, right]
        } else {
            &[&rows]
        };
        for &part in cuts {
            refs.push(root.stage(&self.store, part).await?);
            leaves.push(Arc::from(part));
        }
        root.parent_crc32 = Some(self.root.directory_crc32);
        root.pages.splice(touched.clone(), refs);
        root.directory_crc32 = root.checksum();
        pages.splice(touched, leaves);
        Ok(Self {
            store: self.store.clone(),
            root,
            pages,
            publication: Some(Default::default()),
        })
    }
}

#[cfg(test)]
mod tests;
