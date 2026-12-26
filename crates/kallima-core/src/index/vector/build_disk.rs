//! Vector index files and temporary ID tables are sequential. Keep the
//! unmetered file and its seek/truncate methods out of the encoder's reach.
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::error::Result;
use crate::index::build_disk::{DiskMeter, Metered};
use crate::index::spi::BuildDiskBudget;

pub(super) fn run<T>(
    disk: BuildDiskBudget,
    build: impl FnOnce(&DiskMeter) -> Result<T>,
) -> Result<T> {
    let meter = DiskMeter::new(disk);
    let result = build(&meter);
    meter.finish(result)
}

pub(super) fn writer(
    path: &Path,
    capacity: usize,
    meter: Option<&DiskMeter>,
) -> Result<impl Write> {
    let out = Metered {
        inner: File::create(path)?,
        meter: meter.cloned(),
    };
    Ok(BufWriter::with_capacity(capacity, out))
}

#[cfg(test)]
mod tests;
