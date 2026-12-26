use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::error::{KallimaError, Result};
use crate::index::spi::{
    BuildBudget, BuildDiskBudget, IndexArtifact, VectorBackend, VectorFilterSummaryRecord,
    VectorReader,
};
use crate::index::vector::flat::{FlatQuant, FlatVectorBackend};
use crate::index::vector::ivf_rabitq::IvfRabitqVectorBackend;
use crate::index::vector::ivf_sq8::IvfSq8VectorBackend;
use crate::types::{DistanceMetric, VectorRecord};

fn budget(limit: u64) -> (BuildDiskBudget, Arc<AtomicU64>) {
    let used = Arc::new(AtomicU64::new(0));
    let counter = used.clone();
    let disk = BuildDiskBudget {
        fallback_bytes: u64::MAX,
        reserve: Arc::new(move |n| {
            counter
                .try_update(Ordering::SeqCst, Ordering::SeqCst, |current| {
                    current.checked_add(n).filter(|&sum| sum <= limit)
                })
                .map(|_| ())
                .map_err(|current| KallimaError::ResourceExhausted {
                    pool: "vector_disk",
                    requested: n,
                    available: limit - current,
                })
        }),
    };
    (disk, used)
}

fn build(
    backend: &dyn VectorBackend,
    path: &Path,
    count: usize,
    disk: Option<BuildDiskBudget>,
) -> Result<IndexArtifact> {
    let factory = move || -> Result<Box<dyn Iterator<Item = Result<VectorRecord>>>> {
        Ok(Box::new((0..count).map(|i| {
            Ok(VectorRecord {
                doc_id: format!("id{i}"),
                vector: (0..16).map(|j| ((i * 13 + j) % 17) as f32).collect(),
            })
        })))
    };
    let budget = BuildBudget::default();
    let summary = |i| VectorFilterSummaryRecord {
        created_at_ms: i as i64,
        ..Default::default()
    };
    if let Some(disk) = disk {
        backend.build_streaming_with_disk_budget(
            count,
            16,
            DistanceMetric::L2,
            path,
            &budget,
            &factory,
            Some(&summary),
            disk,
        )
    } else {
        backend.build_streaming_with_summaries(
            count,
            16,
            DistanceMetric::L2,
            path,
            &budget,
            &factory,
            Some(&summary),
        )
    }
}

#[test]
fn vector_disk_limits_preserve_bytes_and_block_the_last_flush() -> Result<()> {
    let backends: &[&dyn VectorBackend] = &[
        &FlatVectorBackend::new(FlatQuant::F32),
        &FlatVectorBackend::new(FlatQuant::F16),
        &FlatVectorBackend::new(FlatQuant::Sq8),
        &IvfSq8VectorBackend::default(),
        &IvfRabitqVectorBackend::new_4bit(),
        &IvfRabitqVectorBackend::new_2bit(),
        &IvfRabitqVectorBackend::new_1bit(),
    ];
    for &backend in backends {
        let dir = tempfile::tempdir()?;
        let file = dir.path().join("out");
        let baseline = build(backend, &file, 8, None)?;
        let contents = fs::read(&file)?;
        // Eight 3-byte IDs and nine narrow offsets are staged once by RaBitQ.
        let ids = if backend.engine_id().starts_with("ivf-rabitq") {
            8 * 3 + 9 * 4
        } else {
            0
        };
        let total = baseline.size_bytes + ids;
        let (disk, used) = budget(total);
        let artifact = build(backend, &file, 8, Some(disk))?;
        assert_eq!(artifact.size_bytes, baseline.size_bytes);
        assert_eq!(fs::read(&file)?, contents);
        assert_eq!(used.load(Ordering::SeqCst), total);
        let (disk, used) = budget(total - 1);
        assert!(matches!(
            build(backend, &file, 8, Some(disk)),
            Err(KallimaError::ResourceExhausted {
                pool: "vector_disk",
                ..
            })
        ));
        assert_eq!(used.load(Ordering::SeqCst), ids);
        assert_eq!(fs::metadata(&file)?.len(), 0);
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    }
    Ok(())
}

#[test]
fn rabitq_charges_empty_output_and_cleans_failed_id_spill() -> Result<()> {
    let backend = IvfRabitqVectorBackend::new_4bit();
    for n in [0, 8] {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("out");
        let (disk, used) = budget(0);
        assert!(matches!(
            build(&backend, &path, n, Some(disk)),
            Err(KallimaError::ResourceExhausted { .. })
        ));
        assert_eq!(used.load(Ordering::SeqCst), 0);
        if n == 0 {
            assert_eq!(fs::metadata(&path)?.len(), 0);
        } else {
            assert_eq!(fs::read_dir(dir.path())?.count(), 0);
        }
    }
    Ok(())
}

#[test]
fn legacy_backend_reserves_before_collecting_rows() -> Result<()> {
    struct Legacy;
    impl VectorBackend for Legacy {
        fn engine_id(&self) -> &'static str {
            "legacy"
        }
        fn build(
            &self,
            _: &[VectorRecord],
            _: usize,
            _: DistanceMetric,
            _: &Path,
            _: &BuildBudget,
        ) -> Result<IndexArtifact> {
            unreachable!()
        }
        fn open(&self, _: &Path) -> Result<Box<dyn VectorReader>> {
            unreachable!()
        }
    }
    let (disk, _) = budget(0);
    let result = Legacy.build_streaming_with_disk_budget(
        1,
        16,
        DistanceMetric::L2,
        Path::new("unused"),
        &BuildBudget::default(),
        &|| unreachable!(),
        None,
        disk,
    );
    assert!(matches!(
        result,
        Err(KallimaError::ResourceExhausted {
            requested: u64::MAX,
            ..
        })
    ));
    Ok(())
}

#[cfg(feature = "ann-usearch")]
#[test]
fn native_index_reserves_before_save_and_charges_sidecar() -> Result<()> {
    use crate::index::vector::usearch_hnsw::{UsearchQuant, UsearchVectorBackend};
    let backend = UsearchVectorBackend::new(UsearchQuant::F16);
    let dir = tempfile::tempdir()?;
    let (disk, _) = budget(0);
    assert!(matches!(
        build(&backend, dir.path(), 8, Some(disk)),
        Err(KallimaError::ResourceExhausted { .. })
    ));
    assert_eq!(fs::read_dir(dir.path())?.count(), 0);
    let (disk, used) = budget(u64::MAX - 1);
    let artifact = build(&backend, dir.path(), 8, Some(disk))?;
    assert_eq!(used.load(Ordering::SeqCst), artifact.size_bytes);
    Ok(())
}
