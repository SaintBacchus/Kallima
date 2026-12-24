//! Optional v1 body lengths share the lifetime, quota and checksum of the
//! legacy KPI. Coordinates are physical KCOL rows, including masked slots.
use super::*;

const PER_PAGE: usize = 1 << 18;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Segment {
    id: String,
    count: u32,
    pages: Vec<Span>,
}

pub(crate) struct TextStats {
    namespace: String,
    generation: String,
    pub(super) index: Index,
    segments: Vec<Segment>,
}

impl Builder {
    pub(crate) fn add_lengths(&mut self, object: usize, id: &str, lengths: &[u32]) -> Result<()> {
        if object != self.lengths.len() {
            return Err(invalid());
        }
        let mut pages = Vec::new();
        for page in lengths.chunks(PER_PAGE) {
            let data: Vec<_> = page.iter().flat_map(|v| v.to_le_bytes()).collect();
            pages.push(self.file.page(&data)?);
        }
        self.lengths.push(Segment {
            id: id.into(),
            count: u32::try_from(lengths.len()).map_err(corrupt)?,
            pages,
        });
        Ok(())
    }
}

impl Index {
    pub(in crate::storage::root_chain) fn has_lengths(&self) -> bool {
        self.lengths.is_some()
    }

    pub(super) async fn read_lengths(&self, log: &RootLog, directory: Span) -> Result<TextStats> {
        let segments: Vec<Segment> = self.page(log, directory).await?;
        let mut seen = BTreeSet::new();
        let mut end = 0;
        let mut count = 0u64;
        for segment in &segments {
            let rows = segment.count as usize;
            if validate_namespace_id(&segment.id).is_err()
                || !seen.insert(&segment.id)
                || segment.pages.len() != rows.div_ceil(PER_PAGE)
            {
                return Err(invalid());
            }
            count = count
                .checked_add(u64::from(segment.count))
                .ok_or_else(invalid)?;
            for (i, &page) in segment.pages.iter().enumerate() {
                let range = page.range(self)?;
                if range.start < end
                    || range.end > self.terms.unwrap_or(directory).0
                    || page.2 as usize != (rows - i * PER_PAGE).min(PER_PAGE) * 4
                {
                    return Err(invalid());
                }
                end = range.end;
            }
        }
        if segments.is_empty() || count < self.count {
            return Err(invalid());
        }
        Ok(TextStats {
            namespace: log.ns.clone(),
            generation: log.generation.clone(),
            index: self.clone(),
            segments,
        })
    }
}

impl Root {
    pub(crate) fn has_text_index(&self) -> bool {
        self.view
            .legacy_index
            .as_ref()
            .is_some_and(Index::has_lengths)
    }
}

impl RootLog {
    pub(crate) async fn text_stats(
        &self,
        root: &Root,
    ) -> Result<Option<crate::storage::root_chain::TextStats>> {
        self.check_scope(root)?;
        let Some(index) = &root.view.legacy_index else {
            return Ok(None);
        };
        index.check(root.view.legacy_binding()?)?;
        let Some(directory) = index.lengths else {
            return Ok(None);
        };
        index.read_lengths(self, directory).await.map(Some)
    }
}

impl TextStats {
    pub(super) fn check_segments(
        &self,
        log: &RootLog,
        source: &crate::storage::manifest::Manifest,
    ) -> Result<()> {
        if self.namespace != log.ns
            || self.generation != log.generation
            || self.segments.len() != source.segments.len()
            || self
                .segments
                .iter()
                .zip(&source.segments)
                .any(|(entry, reference)| {
                    entry.id != reference.seg_id || entry.count as usize != reference.doc_count
                })
        {
            return Err(invalid());
        }
        Ok(())
    }

    /// Distinct unmasked IDs after manifest-order merge. A zero-length body
    /// still contributes a key. Duplicate physical versions share one key.
    pub(crate) fn key_count(&self) -> u64 {
        self.index.count
    }

    pub(crate) async fn lengths(
        &self,
        log: &RootLog,
        object: usize,
        segment: &str,
        count: usize,
    ) -> Result<Vec<u32>> {
        let entry = self.segments.get(object).ok_or_else(invalid)?;
        if log.ns != self.namespace
            || log.generation != self.generation
            || entry.id != segment
            || entry.count as usize != count
        {
            return Err(invalid());
        }
        let pages = self.index.pages(log, &entry.pages).await?;
        let mut values = Vec::new();
        for (&page, data) in entry.pages.iter().zip(pages) {
            crate::runtime::check_current_interrupt_now()?;
            let raw = page.decompress(&data)?;
            values.extend(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_le_bytes),
            );
        }
        if values.len() != count {
            return Err(invalid());
        }
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::fault_inject::{FailpointKind, FaultAction, FaultRule};
    use object_store::memory::InMemory;

    #[tokio::test]
    async fn text_pages_keep_physical_rows_and_share_one_distinct_primary_key() -> Result<()> {
        let store = Arc::new(StorageClient::new(Arc::new(InMemory::new()), None));
        let log = RootLog::bind(store.clone(), "text-directory").await?;
        let mut builder = Builder::new()?;
        let mut counts = vec![0; PER_PAGE + 1];
        counts[PER_PAGE - 1] = 75_000;
        counts[PER_PAGE] = 3;
        builder.add_lengths(0, "first", &counts)?;
        builder.push("replaced", 0, PER_PAGE as u32)?;
        builder.add_lengths(1, "last", &[1, 0])?;
        builder.push("replaced", 1, 0)?;
        builder.push("empty", 1, 1)?;
        let index = builder.publish(&log, 17).await?;
        index.check(17)?;
        index.verify(&log).await?;
        let directory = index.lengths.ok_or_else(invalid)?;
        let stats = index.read_lengths(&log, directory).await?;
        assert_eq!(stats.key_count(), 2);
        let before = store.metrics().range_gets;
        assert_eq!(stats.lengths(&log, 0, "first", counts.len()).await?, counts);
        assert_eq!(store.metrics().range_gets - before, 1);
        assert_eq!(stats.lengths(&log, 1, "last", 2).await?, [1, 0]);
        assert!(stats.lengths(&log, 0, "last", 2).await.is_err());
        assert!(stats.lengths(&log, 1, "last", 3).await.is_err());
        let other = RootLog::bind(store.clone(), "another").await?;
        assert!(stats.lengths(&other, 1, "last", 2).await.is_err());
        let hits = index.locate(&log, &BTreeSet::from(["replaced"])).await?;
        assert!(matches!(hits["replaced"], Location(1, 0, None)));

        let fault = || {
            store.fault_injector().add_rule(
                FaultRule::once(
                    FailpointKind::ReadRange,
                    FaultAction::FlipBitRead {
                        byte_offset: 0,
                        bit_mask: 1,
                    },
                )
                .with_key_contains(index.key()),
            )
        };
        fault();
        assert!(index.read_lengths(&log, directory).await.is_err());
        fault();
        assert!(stats.lengths(&log, 1, "last", 2).await.is_err());
        assert_eq!(stats.lengths(&log, 1, "last", 2).await?, [1, 0]);
        Ok(())
    }
}
