//! Kernel Runtime Foundation (Slice 11 & Slice 13):
//! - [`env`]: Linux cgroup v2 / v1 container resource detection (`EngineConfig::auto_detect()`)
//! - [`memory`]: Unified 5-pool [`MemoryManager`] with RAII [`MemoryReservation`] & eviction ladder
//! - [`context`]: [`ExecutionContext`], [`CancellationToken`], and per-2048-row cooperative interrupts
//! - [`executor`]: Isolated Query CPU & Background CPU thread pools ([`RuntimeExecutor`])
//! - [`guardrails`]: ES-style pre-allocation circuit breakers & per-query cooperative guardrails

pub mod context;
pub mod env;
pub mod executor;
pub mod guardrails;
pub mod memory;

pub use context::{
    check_current_expanded_terms, check_current_interrupt, check_current_interrupt_now,
    check_current_result_rows, current_bypass_cache, current_exec_context, current_guardrails,
    current_profile, record_current_bytes_read, record_current_rows_read,
    reserve_current_query_memory, with_exec_context, CancellationToken, ExecutionContext,
    ExecutionContextBuilder, INTERRUPT_CHECK_MASK,
};
pub use env::{detect_container_limits, resolve_container_limits, ContainerLimits};
pub use executor::{parallel_map_chunks, ExecutorStats, RuntimeExecutor};
pub use guardrails::{
    estimate_query_working_set_bytes, CircuitBreakerRegistry, CircuitBreakerStats,
    QueryGuardrailTracker, QueryGuardrailUsage, QueryMemoryGuard,
};
pub use memory::{
    MemoryEvictor, MemoryManager, MemoryPoolKind, MemoryPoolStats, MemoryReservation, MemoryStats,
};
