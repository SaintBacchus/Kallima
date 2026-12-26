use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

use usearch::{Index, IndexOptions, MetricKind, ScalarKind};

use super::build_disk;
use crate::error::{KallimaError, Result};
use crate::index::build_disk::DiskMeter;
use crate::index::spi::{
    BuildBudget, BuildDiskBudget, DocIdPredicate, IndexArtifact, VectorBackend,
    VectorFilterSummaryRecord, VectorReader,
};
use crate::types::{DistanceMetric, VectorHit, VectorRecord};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UsearchQuant {
    F16,
    I8,
}

impl UsearchQuant {
    pub fn engine_id(self) -> &'static str {
        match self {
            UsearchQuant::F16 => "usearch-f16-v1",
            UsearchQuant::I8 => "usearch-i8-v1",
        }
    }

    fn scalar_kind(self) -> ScalarKind {
        match self {
            UsearchQuant::F16 => ScalarKind::F16,
            UsearchQuant::I8 => ScalarKind::I8,
        }
    }
}

/// Optional C++11 HNSW backend via `usearch` (mmap `view()` + `filtered_search`).
/// Enabled only with `--features ann-usearch`.
pub struct UsearchVectorBackend {
    quant: UsearchQuant,
}

impl UsearchVectorBackend {
    pub fn new(quant: UsearchQuant) -> Self {
        Self { quant }
    }

    fn build_metered(
        &self,
        records: &[VectorRecord],
        dim: usize,
        metric: DistanceMetric,
        output_path: &Path,
        budget: &BuildBudget,
        meter: Option<&DiskMeter>,
    ) -> Result<IndexArtifact> {
        fs::create_dir_all(output_path)?;
        let idx_file = output_path.join("index.usearch");
        let meta_file = output_path.join("meta.bin");

        let mut opts = IndexOptions::default();
        opts.dimensions = dim;
        opts.metric = to_usearch_metric(metric);
        opts.quantization = self.quant.scalar_kind();
        opts.connectivity = 16;
        opts.expansion_add = 64;
        opts.expansion_search = 64;

        let index = Index::new(&opts).map_err(|e| KallimaError::Backend {
            engine: self.engine_id(),
            message: e.to_string(),
        })?;
        index
            .reserve_capacity_and_threads(records.len(), budget.num_threads.max(1))
            .map_err(|e| KallimaError::Backend {
                engine: self.engine_id(),
                message: e.to_string(),
            })?;

        for (i, rec) in records.iter().enumerate() {
            if rec.vector.len() != dim {
                return Err(KallimaError::DimensionMismatch {
                    expected: dim,
                    actual: rec.vector.len(),
                });
            }
            index
                .add(i as u64, &rec.vector)
                .map_err(|e| KallimaError::Backend {
                    engine: self.engine_id(),
                    message: e.to_string(),
                })?;
        }

        // The native serializer writes its exact, already known length
        // directly to a path. Reserve before allowing it to create the file.
        if let Some(meter) = meter {
            meter.charge(index.serialized_length())?;
        }
        index
            .save(
                idx_file.to_str().ok_or_else(|| {
                    KallimaError::InvalidArgument("non-utf8 path for usearch".into())
                })?,
            )
            .map_err(|e| KallimaError::Backend {
                engine: self.engine_id(),
                message: e.to_string(),
            })?;

        // Write compact sidecar metadata + doc_ids.
        let mut w = build_disk::writer(&meta_file, 8 * 1024, meter)?;
        w.write_all(&(dim as u32).to_le_bytes())?;
        w.write_all(&[metric_to_byte(metric)])?;
        w.write_all(&(records.len() as u32).to_le_bytes())?;
        for rec in records {
            let b = rec.doc_id.as_bytes();
            w.write_all(&(b.len() as u32).to_le_bytes())?;
            w.write_all(b)?;
        }
        w.flush()?;

        let size_bytes = fs::metadata(&idx_file)?.len() + fs::metadata(&meta_file)?.len();
        Ok(IndexArtifact {
            engine_id: self.engine_id().to_string(),
            path: output_path.to_path_buf(),
            size_bytes,
            doc_count: records.len(),
        })
    }
}

impl VectorBackend for UsearchVectorBackend {
    fn engine_id(&self) -> &'static str {
        self.quant.engine_id()
    }

    fn build(
        &self,
        records: &[VectorRecord],
        dim: usize,
        metric: DistanceMetric,
        output_path: &Path,
        budget: &BuildBudget,
    ) -> Result<IndexArtifact> {
        self.build_metered(records, dim, metric, output_path, budget, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_streaming_with_disk_budget<'a>(
        &self,
        total_hint: usize,
        dim: usize,
        metric: DistanceMetric,
        output_path: &Path,
        budget: &BuildBudget,
        stream_factory: &(dyn Fn() -> Result<Box<dyn Iterator<Item = Result<VectorRecord>> + 'a>>
              + 'a),
        _summary_for_slot: Option<&(dyn Fn(usize) -> VectorFilterSummaryRecord + 'a)>,
        disk: BuildDiskBudget,
    ) -> Result<IndexArtifact> {
        let mut records = Vec::with_capacity(total_hint);
        for item in stream_factory()? {
            records.push(item?);
        }
        build_disk::run(disk, |meter| {
            self.build_metered(&records, dim, metric, output_path, budget, Some(meter))
        })
    }

    fn open(&self, artifact_path: &Path) -> Result<Box<dyn VectorReader>> {
        let idx_file = artifact_path.join("index.usearch");
        let meta_file = artifact_path.join("meta.bin");

        let mut buf = Vec::new();
        File::open(&meta_file)?.read_to_end(&mut buf)?;
        if buf.len() < 9 {
            return Err(KallimaError::CorruptArtifact(
                "usearch meta too small".into(),
            ));
        }
        let dim = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
        let metric = byte_to_metric(buf[4])?;
        let count = u32::from_le_bytes([buf[5], buf[6], buf[7], buf[8]]) as usize;

        let mut pos = 9usize;
        let mut doc_ids = Vec::with_capacity(count);
        for _ in 0..count {
            if pos.checked_add(4).is_none_or(|end| end > buf.len()) {
                return Err(KallimaError::CorruptArtifact(
                    "truncated usearch meta.bin length prefix".into(),
                ));
            }
            let len =
                u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
            pos += 4;
            if pos.checked_add(len).is_none_or(|end| end > buf.len()) {
                return Err(KallimaError::CorruptArtifact(
                    "truncated usearch meta.bin doc_id".into(),
                ));
            }
            let id = String::from_utf8(buf[pos..pos + len].to_vec())
                .map_err(|e| KallimaError::CorruptArtifact(e.to_string()))?;
            pos += len;
            doc_ids.push(id);
        }

        let mut opts = IndexOptions::default();
        opts.dimensions = dim;
        opts.metric = to_usearch_metric(metric);
        opts.quantization = self.quant.scalar_kind();

        let index = Index::new(&opts).map_err(|e| KallimaError::Backend {
            engine: self.engine_id(),
            message: e.to_string(),
        })?;
        // Zero-copy mmap view!
        index
            .view(
                idx_file.to_str().ok_or_else(|| {
                    KallimaError::InvalidArgument("non-utf8 path for usearch".into())
                })?,
            )
            .map_err(|e| KallimaError::Backend {
                engine: self.engine_id(),
                message: e.to_string(),
            })?;

        Ok(Box::new(UsearchVectorReader {
            engine_id: self.engine_id(),
            index,
            dim,
            metric,
            doc_ids,
        }))
    }
}

pub struct UsearchVectorReader {
    engine_id: &'static str,
    index: Index,
    dim: usize,
    metric: DistanceMetric,
    doc_ids: Vec<String>,
}

impl VectorReader for UsearchVectorReader {
    fn engine_id(&self) -> &'static str {
        self.engine_id
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn metric(&self) -> DistanceMetric {
        self.metric
    }

    fn len(&self) -> usize {
        self.doc_ids.len()
    }

    fn search(
        &self,
        query: &[f32],
        top_k: usize,
        filter: Option<&dyn DocIdPredicate>,
    ) -> Result<Vec<VectorHit>> {
        if query.len() != self.dim {
            return Err(KallimaError::DimensionMismatch {
                expected: self.dim,
                actual: query.len(),
            });
        }
        if top_k == 0 || self.doc_ids.is_empty() {
            return Ok(Vec::new());
        }

        let matches = match filter {
            Some(pred) => self
                .index
                .filtered_search(query, top_k, |key| {
                    self.doc_ids
                        .get(key as usize)
                        .is_some_and(|id| pred.allows(id))
                })
                .map_err(|e| KallimaError::Backend {
                    engine: self.engine_id,
                    message: e.to_string(),
                })?,
            None => self
                .index
                .search(query, top_k)
                .map_err(|e| KallimaError::Backend {
                    engine: self.engine_id,
                    message: e.to_string(),
                })?,
        };

        let mut hits = Vec::with_capacity(matches.keys.len());
        for (key, dist) in matches.keys.into_iter().zip(matches.distances.into_iter()) {
            if let Some(id) = self.doc_ids.get(key as usize) {
                let score = match self.metric {
                    DistanceMetric::Cosine => 1.0 - dist,
                    DistanceMetric::Dot => -dist,
                    DistanceMetric::L2 => -dist,
                };
                hits.push(VectorHit {
                    doc_id: id.clone(),
                    score,
                });
            }
        }
        Ok(hits)
    }
}

fn to_usearch_metric(m: DistanceMetric) -> MetricKind {
    match m {
        DistanceMetric::Cosine => MetricKind::Cos,
        DistanceMetric::Dot => MetricKind::IP,
        DistanceMetric::L2 => MetricKind::L2sq,
    }
}

fn metric_to_byte(m: DistanceMetric) -> u8 {
    match m {
        DistanceMetric::Cosine => 1,
        DistanceMetric::Dot => 2,
        DistanceMetric::L2 => 3,
    }
}

fn byte_to_metric(b: u8) -> Result<DistanceMetric> {
    match b {
        1 => Ok(DistanceMetric::Cosine),
        2 => Ok(DistanceMetric::Dot),
        3 => Ok(DistanceMetric::L2),
        _ => Err(KallimaError::CorruptArtifact("invalid metric byte".into())),
    }
}
