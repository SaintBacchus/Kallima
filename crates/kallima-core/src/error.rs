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
