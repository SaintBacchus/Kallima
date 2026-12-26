mod build_disk;
pub mod flat;
pub mod ivf_rabitq;
pub mod ivf_sq8;

#[cfg(feature = "ann-usearch")]
pub mod usearch_hnsw;

use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::error::{KallimaError, Result};
use ivf_rabitq::{l2_block_byte_len, KrbqHeader, KRBQ_FLAG_HAS_FILTER_SUMMARIES, KRBQ_HEADER_SIZE};

/// Read only the primary index's fixed-size header. Never open a vector
/// reader (which can materialize centroids, slot maps and IDs).
pub(crate) fn artifact_nlist(engine: &str, path: &Path) -> Result<Option<usize>> {
    match engine {
        "ivf-rabitq-v1" | "ivf-rabitq-2bit-v1" | "ivf-rabitq-1bit-v1" => {
            rabitq_nlist(engine, path, false).map(Some)
        }
        "ivf-sq8-v1" => ivf_sq8::artifact_nlist(path).map(Some),
        _ => Ok(None),
    }
}

pub(crate) fn rabitq_nlist(engine: &str, path: &Path, cached_prefix: bool) -> Result<usize> {
    let mut file = File::open(path)?;
    let mut bytes = [0; KRBQ_HEADER_SIZE];
    file.read_exact(&mut bytes)?;
    let header = KrbqHeader::parse(&bytes)?;
    let size = file.metadata()?.len();
    // Both flat and hierarchical layouts store exactly one centroid,
    // norm, directory entry and optional summary per leaf. This also
    // detects an otherwise plausible count in a damaged cached prefix.
    let leaves = l2_block_byte_len(
        header.nlist,
        header.padded_dim,
        header.flags & KRBQ_FLAG_HAS_FILTER_SUMMARIES != 0,
    )?;
    let start = if header.is_hierarchical() {
        header.dir_off
    } else {
        header.centroids_off
    };
    if start.checked_add(leaves as u64) != Some(header.partitions_off)
        || header.bits.engine_id() != engine
        || header.nlist > header.num_vecs
        || (cached_prefix && size != header.coarse_prefix_bytes() as u64)
    {
        return Err(KallimaError::CorruptArtifact(
            "inconsistent KRBQ partition metadata".into(),
        ));
    }
    if !cached_prefix {
        header.id_bytes_len(size)?;
    }
    Ok(header.nlist)
}
