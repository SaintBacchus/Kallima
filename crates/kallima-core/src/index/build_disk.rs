//! Compaction gives each build a callback into its existing staging reservation.
//! Keep a failed charge sticky across native workers, retries on BufWriter drop,
//! and optional background merges whose errors a backend might otherwise swallow.
use super::spi::BuildDiskBudget;
use crate::error::{KallimaError, Result};
use std::io::{self, Write};
use std::sync::{Arc, Mutex};

#[derive(Clone)]
pub(crate) struct DiskMeter {
    budget: BuildDiskBudget,
    failure: Arc<Mutex<Option<KallimaError>>>,
}

impl DiskMeter {
    pub(crate) fn new(budget: BuildDiskBudget) -> Self {
        Self {
            budget,
            failure: Arc::default(),
        }
    }

    pub(crate) fn charge(&self, bytes: usize) -> io::Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let mut failure = self.failure.lock().unwrap_or_else(|e| e.into_inner());
        if failure.is_none() {
            *failure = (self.budget.reserve)(bytes as u64).err();
        }
        match &*failure {
            Some(err) => Err(io::Error::other(err.to_string())),
            None => Ok(()),
        }
    }

    /// Call once after workers have drained. Preserve the original resource
    /// error even if a worker reported only a generic backend failure.
    pub(crate) fn finish<T>(&self, result: Result<T>) -> Result<T> {
        let mut failure = self.failure.lock().unwrap_or_else(|e| e.into_inner());
        match failure.replace(KallimaError::EngineClosed) {
            Some(err) => Err(err),
            None => result,
        }
    }
}

/// Place this immediately above the file, below buffering and compression.
/// Keep reservations for partial writes and obsolete files until the stage
/// checkpoint. An unlinked file can remain live in a native reader.
pub(crate) struct Metered<W> {
    pub(crate) inner: W,
    pub(crate) meter: Option<DiskMeter>,
}

impl<W: Write> Write for Metered<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if let Some(meter) = &self.meter {
            meter.charge(buf.len())?;
        }
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}
