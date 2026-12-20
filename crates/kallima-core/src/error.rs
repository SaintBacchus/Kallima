use thiserror::Error;

/// Unified error type for Layer 0–4 of Kallima.
/// Concrete backend errors (Tantivy, SQLite, USearch, object_store, etc.) are always mapped
/// into domain errors so no third-party error types leak across layer boundaries.
#[derive(Debug, Error)]
pub enum KallimaError {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("vector dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },

    #[error("namespace not found: {0}")]
    NamespaceNotFound(String),

    #[error("namespace has been deleted: {0}")]
    NamespaceDeleted(String),

    #[error("already exists: {0}")]
    AlreadyExists(String),

    #[error("precondition failed (CAS conflict): {0}")]
    PreconditionFailed(String),

    #[error("optimistic concurrency retry budget exhausted: {0}")]
    ConflictExhausted(String),

    #[error("engine has been shut down")]
    EngineClosed,

    #[error(
        "quota exceeded for namespace '{namespace}' ({resource}): current={current}, limit={limit}"
    )]
    QuotaExceeded {
        namespace: String,
        resource: &'static str,
        current: u64,
        limit: u64,
    },

    #[error("resource exhausted in pool '{pool}': requested={requested}B, available={available}B")]
    ResourceExhausted {
        pool: &'static str,
        requested: u64,
        available: u64,
    },

    #[error("operation cancelled: {0}")]
    Cancelled(String),

    #[error("operation deadline exceeded (deadline_ms={deadline_ms})")]
    DeadlineExceeded { deadline_ms: i64 },

    #[error("unsupported engine id: {0}")]
    UnsupportedEngine(String),

    #[error("corrupt index or storage artifact: {0}")]
    CorruptArtifact(String),

    #[error("storage error: {0}")]
    Storage(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("serialization error: {0}")]
    Serialization(String),

    #[error("backend error ({engine}): {message}")]
    Backend {
        engine: &'static str,
        message: String,
    },
}

pub type Result<T> = std::result::Result<T, KallimaError>;

/// Coarse, stable classification of [`KallimaError`] for bindings and callers.
///
/// Variants are append-only (see `docs/STABILITY.md`): language bindings map each kind to
/// an exception class, so renumbering or repurposing one is a breaking change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorKind {
    /// The caller passed something invalid; retrying the same call cannot succeed.
    InvalidInput,
    /// The target namespace does not exist or was deleted.
    NotFound,
    /// Optimistic-concurrency conflict; a retry after re-reading state may succeed.
    Conflict,
    /// A configured multi-tenant quota was hit.
    QuotaExceeded,
    /// The engine was shut down.
    Closed,
    /// Persistent data failed validation (checksum, magic, bounds, version).
    Corrupt,
    /// Object-store / filesystem / backend failure.
    Storage,
    /// A unified memory pool or bounded CPU queue budget is exhausted (transient back-pressure).
    ResourceExhausted,
    /// The operation was cancelled or exceeded its cooperative deadline.
    Interrupted,
}

impl ErrorKind {
    /// Stable lowercase identifier, safe to log and to match on across versions.
    pub fn as_str(self) -> &'static str {
        match self {
            ErrorKind::InvalidInput => "invalid_input",
            ErrorKind::NotFound => "not_found",
            ErrorKind::Conflict => "conflict",
            ErrorKind::QuotaExceeded => "quota_exceeded",
            ErrorKind::Closed => "closed",
            ErrorKind::Corrupt => "corrupt",
            ErrorKind::Storage => "storage",
            ErrorKind::ResourceExhausted => "resource_exhausted",
            ErrorKind::Interrupted => "interrupted",
        }
    }
}

impl KallimaError {
    /// Stable machine-readable code (`KLM-Exxxx`). Codes are never reused or renumbered;
    /// new error variants get new codes. The numeric range encodes the [`ErrorKind`]:
    /// `1xxx` invalid input, `2xxx` not found, `3xxx` conflict, `4xxx` quota, `5xxx` closed,
    /// `6xxx` corrupt, `7xxx` storage.
    pub fn code(&self) -> &'static str {
        match self {
            KallimaError::InvalidArgument(_) => "KLM-E1001",
            KallimaError::DimensionMismatch { .. } => "KLM-E1002",
            KallimaError::UnsupportedEngine(_) => "KLM-E1003",
            KallimaError::NamespaceNotFound(_) => "KLM-E2001",
            KallimaError::NamespaceDeleted(_) => "KLM-E2002",
            KallimaError::AlreadyExists(_) => "KLM-E3001",
            KallimaError::PreconditionFailed(_) => "KLM-E3002",
            KallimaError::ConflictExhausted(_) => "KLM-E3003",
            KallimaError::QuotaExceeded { .. } => "KLM-E4001",
            KallimaError::EngineClosed => "KLM-E5001",
            KallimaError::CorruptArtifact(_) => "KLM-E6001",
            KallimaError::Serialization(_) => "KLM-E6002",
            KallimaError::Storage(_) => "KLM-E7001",
            KallimaError::Io(_) => "KLM-E7002",
            KallimaError::Backend { .. } => "KLM-E7003",
            KallimaError::ResourceExhausted { .. } => "KLM-E8001",
            KallimaError::Cancelled(_) => "KLM-E9001",
            KallimaError::DeadlineExceeded { .. } => "KLM-E9002",
        }
    }

    /// Coarse classification; see [`ErrorKind`].
    pub fn kind(&self) -> ErrorKind {
        match self {
            KallimaError::InvalidArgument(_)
            | KallimaError::DimensionMismatch { .. }
            | KallimaError::UnsupportedEngine(_) => ErrorKind::InvalidInput,
            KallimaError::NamespaceNotFound(_) | KallimaError::NamespaceDeleted(_) => {
                ErrorKind::NotFound
            }
            KallimaError::AlreadyExists(_)
            | KallimaError::PreconditionFailed(_)
            | KallimaError::ConflictExhausted(_) => ErrorKind::Conflict,
            KallimaError::QuotaExceeded { .. } => ErrorKind::QuotaExceeded,
            KallimaError::EngineClosed => ErrorKind::Closed,
            KallimaError::CorruptArtifact(_) | KallimaError::Serialization(_) => ErrorKind::Corrupt,
            KallimaError::Storage(_) | KallimaError::Io(_) | KallimaError::Backend { .. } => {
                ErrorKind::Storage
            }
            KallimaError::ResourceExhausted { .. } => ErrorKind::ResourceExhausted,
            KallimaError::Cancelled(_) | KallimaError::DeadlineExceeded { .. } => {
                ErrorKind::Interrupted
            }
        }
    }

    /// Whether the *same* operation may reasonably succeed if simply retried (possibly after
    /// a backoff). Conflicts, transient storage failures, pool exhaustion and deadline expiry are
    /// retryable; invalid input, corruption, quota, explicit cancellation and shutdown are not.
    pub fn is_retryable(&self) -> bool {
        match self {
            KallimaError::AlreadyExists(_) | KallimaError::Cancelled(_) => false,
            // A deadline / pool exhaustion is transient: the same call may fit next time.
            _ => matches!(
                self.kind(),
                ErrorKind::Conflict
                    | ErrorKind::Storage
                    | ErrorKind::ResourceExhausted
                    | ErrorKind::Interrupted
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_variants() -> Vec<KallimaError> {
        vec![
            KallimaError::InvalidArgument("x".into()),
            KallimaError::DimensionMismatch {
                expected: 1,
                actual: 2,
            },
            KallimaError::NamespaceNotFound("n".into()),
            KallimaError::NamespaceDeleted("n".into()),
            KallimaError::AlreadyExists("n".into()),
            KallimaError::PreconditionFailed("n".into()),
            KallimaError::ConflictExhausted("n".into()),
            KallimaError::EngineClosed,
            KallimaError::QuotaExceeded {
                namespace: "n".into(),
                resource: "docs",
                current: 2,
                limit: 1,
            },
            KallimaError::ResourceExhausted {
                pool: "p",
                requested: 2,
                available: 1,
            },
            KallimaError::Cancelled("c".into()),
            KallimaError::DeadlineExceeded { deadline_ms: 1 },
            KallimaError::UnsupportedEngine("e".into()),
            KallimaError::CorruptArtifact("c".into()),
            KallimaError::Storage("s".into()),
            KallimaError::Io(std::io::Error::other("io")),
            KallimaError::Serialization("s".into()),
            KallimaError::Backend {
                engine: "e",
                message: "m".into(),
            },
        ]
    }

    #[test]
    fn codes_are_unique_well_formed_and_match_kind_range() {
        let mut seen = std::collections::HashSet::new();
        for e in all_variants() {
            let code = e.code();
            assert!(seen.insert(code), "duplicate error code {code}");
            assert!(code.starts_with("KLM-E") && code.len() == 9, "{code}");
            let range: u32 = code[5..].parse().unwrap_or(0) / 1000;
            let expected = match e.kind() {
                ErrorKind::InvalidInput => 1,
                ErrorKind::NotFound => 2,
                ErrorKind::Conflict => 3,
                ErrorKind::QuotaExceeded => 4,
                ErrorKind::Closed => 5,
                ErrorKind::Corrupt => 6,
                ErrorKind::Storage => 7,
                ErrorKind::ResourceExhausted => 8,
                ErrorKind::Interrupted => 9,
            };
            assert_eq!(range, expected, "{code} is outside its kind's range");
        }
    }

    #[test]
    fn retryability_matches_contract() {
        assert!(KallimaError::PreconditionFailed("x".into()).is_retryable());
        assert!(KallimaError::ConflictExhausted("x".into()).is_retryable());
        assert!(KallimaError::Storage("x".into()).is_retryable());
        assert!(!KallimaError::AlreadyExists("x".into()).is_retryable());
        assert!(!KallimaError::InvalidArgument("x".into()).is_retryable());
        assert!(!KallimaError::CorruptArtifact("x".into()).is_retryable());
        assert!(!KallimaError::EngineClosed.is_retryable());
        assert!(KallimaError::DeadlineExceeded { deadline_ms: 1 }.is_retryable());
        assert!(!KallimaError::Cancelled("x".into()).is_retryable());
    }
}
