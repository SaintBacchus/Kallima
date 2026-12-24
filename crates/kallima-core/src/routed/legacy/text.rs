//! Open a shared physical segment once per query. The cache and its
//! scratch namespace belong to one immutable LazySnapshot only.
use super::*;

/// All routed branches share one corpus, including WAL rows with no
/// per-segment tokenizer. Non-text reads can still use heterogeneous cuts.
#[derive(Default)]
pub(in crate::routed) struct BodyCompatibility(Option<String>);

impl BodyCompatibility {
    pub(in crate::routed) fn for_source(root: &Root, source: &Manifest) -> Self {
        Self(
            source
                .segments
                .iter()
                .find(|r| r.tokenizer_id != root.body_tokenizer())
                .map(|r| r.tokenizer_id.clone()),
        )
    }

    pub(in crate::routed) fn check(&self) -> Result<()> {
        if let Some(id) = &self.0 {
            return Err(KallimaError::UnsupportedManifest(format!(
                "mixed or unsupported routed body tokenizer '{id}'"
            )));
        }
        Ok(())
    }
}

pub(in crate::routed) struct Local {
    cache: NamespaceCacheManager,
    _dir: Scratch,
}

impl Local {
    pub(in crate::routed) fn new(store: Arc<StorageClient>) -> Result<Arc<Self>> {
        let (dir, cache) = scratch_cache(store)?;
        #[cfg(feature = "ft-tantivy")]
        let cache = cache.with_sequential_ft_probes();
        Ok(Arc::new(Self { cache, _dir: dir }))
    }

    pub(in crate::routed) async fn open(
        &self,
        source: &Manifest,
        reference: &SegmentRef,
        needs: SegmentNeeds,
    ) -> Result<ActiveSegment> {
        let ns = generation_ns(&source.namespace_id, source.generation.as_deref());
        let (mut segments, _) = self
            .cache
            .open_manifest_segments_with(&ns, std::slice::from_ref(reference), &[], needs.clone())
            .await?;
        let segment = segments
            .pop()
            .ok_or_else(|| KallimaError::CorruptArtifact("missing segment".into()))?;
        check_segment(source, reference, &segment, &needs)?;
        Ok(segment)
    }

    pub(in crate::routed) fn validate(source: &Manifest) -> Result<()> {
        check_manifest(source)
    }
}
