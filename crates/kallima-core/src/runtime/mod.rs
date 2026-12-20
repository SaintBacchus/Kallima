//! Kernel Runtime Foundation (Slice 11):
//! - [`env`]: Linux cgroup v2 / v1 container resource detection (`EngineConfig::auto_detect()`)
//! - [`memory`]: Unified 5-pool [`MemoryManager`] with RAII [`MemoryReservation`] & eviction ladder
//! - [`context`]: [`ExecutionContext`], [`CancellationToken`], and per-2048-row cooperative interrupts
//! - [`executor`]: Isolated Query CPU & Background CPU thread pools ([`RuntimeExecutor`])

pub mod context;
pub mod env;
pub mod executor;
pub mod memory;

pub use context::{
    check_current_interrupt, check_current_interrupt_now, current_bypass_cache,
    current_exec_context, current_profile, with_exec_context, CancellationToken, ExecutionContext,
    ExecutionContextBuilder, INTERRUPT_CHECK_MASK,
};
pub use env::{detect_container_limits, resolve_container_limits, ContainerLimits};
pub use executor::{ExecutorStats, RuntimeExecutor};
pub use memory::{
    MemoryEvictor, MemoryManager, MemoryPoolKind, MemoryPoolStats, MemoryReservation, MemoryStats,
};
