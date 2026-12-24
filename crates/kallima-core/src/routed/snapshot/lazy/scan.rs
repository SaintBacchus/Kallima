//! A cursor addresses a specific cut and its last visible ID. The cut is
//! checked again even if the read failed, since GC may have retired it.
use super::*;
use crate::runtime::check_current_interrupt_now as check;
use crate::storage::root_chain::with_scratch_limit;

const WINDOW: usize = 51_200;
const DISK: u64 = 2 << 30;

impl LazySnapshot {
    /// Stream visible rows in ascending UTF-8 ID order. Callbacks may have
    /// seen a prefix on error. Only a successful return proves completion.
    pub async fn scan(&self, visit: impl FnMut(&Document) -> Result<()>) -> Result<()> {
        self.scan_with_scratch(DISK, visit).await
    }

    /// Limit the temporary files used to sort edits and unindexed locations.
    pub async fn scan_with_scratch(
        &self,
        bytes: u64,
        mut visit: impl FnMut(&Document) -> Result<()>,
    ) -> Result<()> {
        with_scratch_limit(
            bytes,
            self.scan_inner(None, WINDOW, |doc| {
                visit(doc)?;
                Ok(true)
            }),
        )
        .await
    }

    pub async fn count(&self) -> Result<usize> {
        let mut count = 0usize;
        self.scan(|_| {
            count = count.checked_add(1).ok_or_else(invalid)?;
            Ok(())
        })
        .await?;
        Ok(count)
    }

    /// Return the first page and an unpinned continuation when more rows exist.
    pub async fn page(&self, limit: usize) -> Result<RoutedPage> {
        self.after(None, limit).await
    }

    /// Resume a lazy page after a restart without opening a writer.
    pub async fn resume_in(
        store: Arc<StorageClient>,
        ns: &str,
        token: &str,
        limit: usize,
    ) -> Result<RoutedPage> {
        let Cursor { cut, after } = Cursor::decode(token)?;
        if cut.namespace != ns || cut.pin.is_some() {
            return Err(expired());
        }
        let reader =
            RoutedWriter::at_generation(store, ns, cut.generation.clone().ok_or_else(invalid)?)?;
        let view = match Self::at(reader, cut.eval_ts_ms, cut.validity, Some(cut.epoch)).await {
            Err(KallimaError::NamespaceDeleted(_)) => return Err(expired()),
            result => result?,
        };
        if cut != view.cut {
            return Err(expired());
        }
        view.after(Some(&after), limit).await
    }

    async fn after(&self, start: Option<&str>, limit: usize) -> Result<RoutedPage> {
        let mut documents = Vec::new();
        let mut more = false;
        let mut anchor = start;
        let batch = limit
            .saturating_add(1 + usize::from(start.is_some()))
            .min(WINDOW);
        with_scratch_limit(
            DISK,
            self.scan_inner(start, batch, |doc| {
                if let Some(id) = anchor.take() {
                    if doc.id != id {
                        return Err(invalid());
                    }
                } else if documents.len() == limit {
                    more = true;
                    return Ok(false);
                } else {
                    documents.push(doc.clone());
                }
                Ok(true)
            }),
        )
        .await?;
        if anchor.is_some() {
            return Err(invalid());
        }
        let next = documents
            .last()
            .filter(|_| more)
            .map(|doc| {
                Cursor {
                    cut: self.cut.clone(),
                    after: doc.id.clone(),
                }
                .encode()
            })
            .transpose()?;
        Ok(RoutedPage { documents, next })
    }

    pub(super) async fn scan_inner(
        &self,
        start: Option<&str>,
        batch: usize,
        apply: impl FnMut(&Document) -> Result<bool>,
    ) -> Result<()> {
        check()?;
        Self::check_cut(&self.reader.log, &self.root).await?;
        let result = Box::pin(self.merge_rows(start, batch, apply)).await;
        Self::check_cut(&self.reader.log, &self.root).await?;
        result
    }

    async fn merge_rows(
        &self,
        start: Option<&str>,
        batch: usize,
        mut apply: impl FnMut(&Document) -> Result<bool>,
    ) -> Result<()> {
        let (mut edits, source, state) = pending::Pending::open(self, start).await?;
        let mut emit = |doc: Option<Document>| {
            check()?;
            let Some(mut doc) =
                doc.filter(|d| d.is_alive_and_valid(self.validity(), self.eval_ts_ms()))
            else {
                return Ok(true);
            };
            if let Some(schema) = &state.schema {
                schema.apply_read_defaults(&mut doc.attributes, None);
            }
            apply(&doc)
        };
        if let Some(source) = source {
            let mut base = legacy::BaseScan::open(&self.reader, &self.root, &source, start).await?;
            loop {
                let rows = base.next(&self.reader, &source, batch).await?;
                if rows.is_empty() {
                    break;
                }
                for row in rows {
                    while edits.id().is_some_and(|key| key < row.id.as_str()) {
                        if !emit(edits.resolve(None)?)? {
                            return Ok(());
                        }
                    }
                    let resolved = if edits.id() == Some(&row.id) {
                        edits.resolve(Some(row))?
                    } else {
                        Some(row)
                    };
                    if !emit(resolved)? {
                        return Ok(());
                    }
                }
            }
        }
        while edits.id().is_some() {
            if !emit(edits.resolve(None)?)? {
                break;
            }
        }
        Ok(())
    }
}
