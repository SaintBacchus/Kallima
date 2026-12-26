use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Machine-readable stable error taxonomy across Layer 0–4 (`KLM-xxxx`).
///
/// Ranges:
/// - `KLM-1xxx`: Invalid argument / schema / unknown engine / not-found client errors
/// - `KLM-2xxx`: Optimistic concurrency (OCC) / CAS / precondition conflicts
/// - `KLM-3xxx`: Quota / resource exhaustion / circuit breaker / cancellation / lifecycle
/// - `KLM-4xxx`: Transient or operational storage / IO / serialization / backend errors
/// - `KLM-5xxx`: Data integrity / checksum / corruption faults
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ErrorCode(pub &'static str);

impl ErrorCode {
    pub const INVALID_ARGUMENT: Self = Self("KLM-1001");
    pub const DIMENSION_MISMATCH: Self = Self("KLM-1002");
    pub const UNSUPPORTED_ENGINE: Self = Self("KLM-1003");
    pub const NAMESPACE_NOT_FOUND: Self = Self("KLM-1004");
    pub const NAMESPACE_DELETED: Self = Self("KLM-1005");
    pub const SNAPSHOT_EXPIRED: Self = Self("KLM-1006");
    pub const UNSUPPORTED_MANIFEST: Self = Self("KLM-1007");
    pub const ALREADY_EXISTS: Self = Self("KLM-2001");
    pub const PRECONDITION_FAILED: Self = Self("KLM-2002");
    pub const CONFLICT_EXHAUSTED: Self = Self("KLM-2003");
    pub const QUOTA_EXCEEDED: Self = Self("KLM-3001");
    pub const RESOURCE_EXHAUSTED: Self = Self("KLM-3002");
    pub const CANCELLED: Self = Self("KLM-3003");
    pub const DEADLINE_EXCEEDED: Self = Self("KLM-3004");
    pub const ENGINE_CLOSED: Self = Self("KLM-3005");
    pub const CIRCUIT_BREAKER_TRIPPED: Self = Self("KLM-3010");
    pub const STORAGE: Self = Self("KLM-4001");
    pub const IO: Self = Self("KLM-4002");
    pub const SERIALIZATION: Self = Self("KLM-4003");
    pub const BACKEND: Self = Self("KLM-4004");
    pub const COMMIT_UNKNOWN: Self = Self("KLM-4005");
    pub const CORRUPT_ARTIFACT: Self = Self("KLM-5001");

    #[inline]
    pub const fn as_str(self) -> &'static str {
        self.0
    }
}

impl std::fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

/// Structured, machine-readable error envelope combining stable code, retriability,
/// optional `trace_id`, and optional actionable suggestion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorEnvelope {
    pub code: String,
    pub message: String,
    pub retriable: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggestion: Option<String>,
}

/// Unified error type for Layer 0–4 of Kallima.
/// Concrete backend errors (Tantivy, SQLite, USearch, object_store, etc.) are always mapped
/// into domain errors so no third-party error types leak across layer boundaries.
#[derive(Debug, Error)]
pub enum KallimaError {
    #[error("[KLM-1001] invalid argument: {0}")]
    InvalidArgument(String),

    #[error("[KLM-1002] vector dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },

    #[error("[KLM-1004] namespace not found: {0}")]
    NamespaceNotFound(String),

    #[error("[KLM-1005] namespace has been deleted: {0}")]
    NamespaceDeleted(String),

    #[error("[KLM-1006] read snapshot expired: {0}")]
    SnapshotExpired(String),

    #[error("[KLM-1007] unsupported manifest: {0}")]
    UnsupportedManifest(String),

    #[error("[KLM-2001] already exists: {0}")]
    AlreadyExists(String),

    #[error("[KLM-2002] precondition failed (CAS conflict): {0}")]
    PreconditionFailed(String),

    #[error("[KLM-2003] optimistic concurrency retry budget exhausted: {0}")]
    ConflictExhausted(String),

    #[error("[KLM-3005] engine has been shut down")]
    EngineClosed,

    #[error(
        "[KLM-3001] quota exceeded for namespace '{namespace}' ({resource}): current={current}, limit={limit}"
    )]
    QuotaExceeded {
        namespace: String,
        resource: &'static str,
        current: u64,
        limit: u64,
    },

    #[error(
        "[KLM-3002] resource exhausted in pool '{pool}': requested={requested}B, available={available}B"
    )]
    ResourceExhausted {
        pool: &'static str,
        requested: u64,
        available: u64,
    },

    #[error("[KLM-3003] operation cancelled: {0}")]
    Cancelled(String),

    #[error("[KLM-3004] operation deadline exceeded (deadline_ms={deadline_ms})")]
    DeadlineExceeded { deadline_ms: i64 },

    #[error(
        "[KLM-3010] circuit breaker tripped ({breaker}): {detail} (observed={observed}, limit={limit})"
    )]
    CircuitBreakerTripped {
        breaker: &'static str,
        detail: String,
        limit: u64,
        observed: u64,
    },

    #[error("[KLM-1003] unsupported engine id: {0}")]
    UnsupportedEngine(String),

    #[error("[KLM-5001] corrupt index or storage artifact: {0}")]
    CorruptArtifact(String),

    /// Check the original proposal. Never replay a non-idempotent mutation.
    #[error("[KLM-4005] commit outcome unknown: {0}")]
    CommitUnknown(String),

    #[error("[KLM-4001] storage error: {0}")]
    Storage(String),

    #[error("[KLM-4002] io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("[KLM-4003] serialization error: {0}")]
    Serialization(String),

    #[error("[KLM-4004] backend error ({engine}): {message}")]
    Backend {
        engine: &'static str,
        message: String,
    },
}

// Numeric substrings in a segment ID, object path, or range are not
// response codes. Retain bare codes and common 'HTTP503' renderings.
pub(crate) fn http_status_tokens(message: &str) -> impl Iterator<Item = &str> {
    message
        .split(|c: char| !c.is_ascii_alphanumeric() && !matches!(c, '/' | '_' | '-' | '.'))
        .map(|s| s.trim_end_matches('.'))
        .map(|s| s.strip_prefix("http").unwrap_or(s))
        .filter(|s| s.len() == 3 && s.as_bytes().iter().all(u8::is_ascii_digit))
}

impl KallimaError {
    /// Returns the stable machine-readable error code (`KLM-xxxx`).
    #[inline]
    pub const fn error_code(&self) -> ErrorCode {
        match self {
            KallimaError::InvalidArgument(_) => ErrorCode::INVALID_ARGUMENT,
            KallimaError::DimensionMismatch { .. } => ErrorCode::DIMENSION_MISMATCH,
            KallimaError::UnsupportedEngine(_) => ErrorCode::UNSUPPORTED_ENGINE,
            KallimaError::NamespaceNotFound(_) => ErrorCode::NAMESPACE_NOT_FOUND,
            KallimaError::NamespaceDeleted(_) => ErrorCode::NAMESPACE_DELETED,
            KallimaError::SnapshotExpired(_) => ErrorCode::SNAPSHOT_EXPIRED,
            KallimaError::UnsupportedManifest(_) => ErrorCode::UNSUPPORTED_MANIFEST,
            KallimaError::AlreadyExists(_) => ErrorCode::ALREADY_EXISTS,
            KallimaError::PreconditionFailed(_) => ErrorCode::PRECONDITION_FAILED,
            KallimaError::ConflictExhausted(_) => ErrorCode::CONFLICT_EXHAUSTED,
            KallimaError::QuotaExceeded { .. } => ErrorCode::QUOTA_EXCEEDED,
            KallimaError::ResourceExhausted { .. } => ErrorCode::RESOURCE_EXHAUSTED,
            KallimaError::Cancelled(_) => ErrorCode::CANCELLED,
            KallimaError::DeadlineExceeded { .. } => ErrorCode::DEADLINE_EXCEEDED,
            KallimaError::EngineClosed => ErrorCode::ENGINE_CLOSED,
            KallimaError::CircuitBreakerTripped { .. } => ErrorCode::CIRCUIT_BREAKER_TRIPPED,
            KallimaError::CommitUnknown(_) => ErrorCode::COMMIT_UNKNOWN,
            KallimaError::Storage(_) => ErrorCode::STORAGE,
            KallimaError::Io(_) => ErrorCode::IO,
            KallimaError::Serialization(_) => ErrorCode::SERIALIZATION,
            KallimaError::Backend { .. } => ErrorCode::BACKEND,
            KallimaError::CorruptArtifact(_) => ErrorCode::CORRUPT_ARTIFACT,
        }
    }

    /// Returns the stable `KLM-xxxx` error code string.
    #[inline]
    pub const fn code(&self) -> &'static str {
        self.error_code().as_str()
    }

    /// Returns `true` when callers may safely retry this operation with backoff.
    pub fn is_retriable(&self) -> bool {
        match self {
            KallimaError::ConflictExhausted(_)
            | KallimaError::ResourceExhausted { .. }
            | KallimaError::DeadlineExceeded { .. } => true,
            KallimaError::CircuitBreakerTripped { breaker, .. } => *breaker == "memory_headroom",
            KallimaError::Storage(msg) => {
                let low = msg.to_ascii_lowercase();
                let transient = http_status_tokens(&low)
                    .any(|code| matches!(code, "429" | "500" | "502" | "503" | "504"));
                transient
                    || low.contains("timeout")
                    || low.contains("timed out")
                    || low.contains("throttl")
                    || low.contains("connection reset")
                    || low.contains("broken pipe")
                    || low.contains("temporarily unavailable")
            }
            KallimaError::Io(e) => matches!(
                e.kind(),
                std::io::ErrorKind::TimedOut
                    | std::io::ErrorKind::Interrupted
                    | std::io::ErrorKind::WouldBlock
                    | std::io::ErrorKind::ConnectionReset
                    | std::io::ErrorKind::ConnectionAborted
                    | std::io::ErrorKind::BrokenPipe
            ),
            _ => false,
        }
    }

    /// Wraps this error in a structured [`ErrorEnvelope`] with optional `trace_id` and suggestion.
    pub fn to_envelope(&self, trace_id: Option<&str>) -> ErrorEnvelope {
        let msg = self.to_string();
        let suggestion = extract_did_you_mean(&msg);
        ErrorEnvelope {
            code: self.code().to_string(),
            message: msg,
            retriable: self.is_retriable(),
            trace_id: trace_id.map(str::to_string),
            suggestion,
        }
    }
}

fn extract_did_you_mean(msg: &str) -> Option<String> {
    let idx = msg.find("Did you mean ")?;
    Some(msg[idx..].to_string())
}

/// Computes optimal string alignment (restricted Damerau-Levenshtein) edit distance
/// between two Unicode strings for DuckDB-style `"Did you mean '...'?"` suggestions.
pub fn damerau_levenshtein(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let m = a_chars.len();
    let n = b_chars.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    for (i, row) in dp.iter_mut().enumerate() {
        row[0] = i;
    }
    for (j, cell) in dp[0].iter_mut().enumerate() {
        *cell = j;
    }
    for i in 1..=m {
        for j in 1..=n {
            let cost = usize::from(a_chars[i - 1] != b_chars[j - 1]);
            let mut best = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
            if i > 1
                && j > 1
                && a_chars[i - 1] == b_chars[j - 2]
                && a_chars[i - 2] == b_chars[j - 1]
            {
                best = best.min(dp[i - 2][j - 2] + 1);
            }
            dp[i][j] = best;
        }
    }
    dp[m][n]
}

/// Returns the closest candidate name to `input` when within an intuitive typo edit threshold
/// (case-insensitive tie-breaking, deterministic lexicographical order on ties).
pub fn suggest_did_you_mean<'a, I>(input: &str, candidates: I) -> Option<&'a str>
where
    I: IntoIterator<Item = &'a str>,
{
    let needle = input.trim();
    if needle.is_empty() {
        return None;
    }
    let needle_low = needle.to_ascii_lowercase();
    let max_dist = (needle_low.chars().count() / 3).clamp(2, 4);

    let mut best: Option<(usize, &'a str)> = None;
    for cand in candidates {
        if cand == needle {
            continue;
        }
        let cand_low = cand.to_ascii_lowercase();
        let dist = damerau_levenshtein(&needle_low, &cand_low);
        if dist <= max_dist {
            match best {
                None => best = Some((dist, cand)),
                Some((best_d, best_c)) if dist < best_d || (dist == best_d && cand < best_c) => {
                    best = Some((dist, cand));
                }
                _ => {}
            }
        }
    }
    best.map(|(_, c)| c)
}

/// Formats a DuckDB-style `" Did you mean 'xyz'?"` suffix when a close candidate exists.
pub fn format_did_you_mean<'a, I>(input: &str, candidates: I) -> String
where
    I: IntoIterator<Item = &'a str>,
{
    match suggest_did_you_mean(input, candidates) {
        Some(suggestion) => format!(" Did you mean '{suggestion}'?"),
        None => String::new(),
    }
}

pub type Result<T> = std::result::Result<T, KallimaError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_error_codes_retriability_and_did_you_mean() {
        let e1 = KallimaError::UnsupportedEngine(format!(
            "ivf-rabtiq-v1.{}",
            format_did_you_mean(
                "ivf-rabtiq-v1",
                ["flat-sq8-v1", "ivf-rabitq-v1", "ivf-sq8-v1"]
            )
        ));
        assert_eq!(e1.code(), "KLM-1003");
        assert!(!e1.is_retriable());
        let env = e1.to_envelope(Some("trace-123"));
        assert_eq!(env.code, "KLM-1003");
        assert_eq!(env.trace_id.as_deref(), Some("trace-123"));
        assert_eq!(
            env.suggestion.as_deref(),
            Some("Did you mean 'ivf-rabitq-v1'?")
        );

        assert!(KallimaError::DeadlineExceeded { deadline_ms: 1 }.is_retriable());
        assert!(KallimaError::ConflictExhausted("cas".into()).is_retriable());
        assert!(KallimaError::Storage("HTTP 503 Service Unavailable".into()).is_retriable());
        assert!(!KallimaError::CorruptArtifact("bad crc".into()).is_retriable());
        assert_eq!(KallimaError::CorruptArtifact("x".into()).code(), "KLM-5001");
        assert_eq!(
            KallimaError::PreconditionFailed("x".into()).code(),
            "KLM-2002"
        );
        assert_eq!(
            KallimaError::QuotaExceeded {
                namespace: "ns".into(),
                resource: "docs",
                current: 11,
                limit: 10
            }
            .code(),
            "KLM-3001"
        );
    }
}
