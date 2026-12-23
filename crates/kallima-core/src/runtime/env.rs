//! Container-aware hardware & cgroup resource detection (pure `std`, zero external deps).
//!
//! Modeled after DuckDB's `GetSystemAvailableMemory` and ClickHouse's cgroup memory/CPU probing:
//! inspects Linux `cgroup v2` (`/sys/fs/cgroup/memory.max`, `/sys/fs/cgroup/cpu.max`) and
//! `cgroup v1` fallbacks before `/proc/meminfo` & `available_parallelism()`, preventing Docker/K8s
//! OOMKills when container limits are smaller than host hardware.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::config::EngineConfig;

/// Sentinel above which cgroup v1 `memory.limit_in_bytes` means "unlimited" (`>= 1 EiB`).
const CGROUP_V1_UNLIMITED_THRESHOLD: u64 = 1u64 << 60;
/// Fallback effective memory when neither cgroup nor `/proc/meminfo` is readable (2 GiB).
const FALLBACK_MEMORY_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Minimum safe effective memory floor (128 MiB).
const MIN_EFFECTIVE_MEMORY_BYTES: u64 = 128 * 1024 * 1024;

/// Detected hardware and container cgroup limits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContainerLimits {
    pub cgroup_memory_bytes: Option<u64>,
    pub cgroup_cpu_cores: Option<f64>,
    pub host_memory_bytes: Option<u64>,
    pub host_cpus: usize,
    /// Effective memory limit: `min(cgroup_memory, host_memory)` (fallback: 2 GiB).
    pub effective_memory_bytes: u64,
    /// Effective CPU concurrency: `min(ceil(cgroup_cpu_cores), host_cpus)` (at least 1).
    pub effective_cpus: usize,
}

/// Parses Linux `cgroup v2` `/sys/fs/cgroup/memory.max` content (`"max"` or integer bytes).
pub fn parse_cgroup_v2_memory_max(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("max") {
        return None;
    }
    trimmed.parse::<u64>().ok().filter(|&v| v > 0)
}

/// Parses Linux `cgroup v2` `/sys/fs/cgroup/cpu.max` content (`"<quota> <period>"` or `"max <period>"`).
pub fn parse_cgroup_v2_cpu_max(raw: &str) -> Option<f64> {
    let mut parts = raw.split_whitespace();
    let quota_str = parts.next()?;
    let period_str = parts.next()?;
    if quota_str.eq_ignore_ascii_case("max") {
        return None;
    }
    let quota: f64 = quota_str.parse().ok()?;
    let period: f64 = period_str.parse().ok()?;
    if quota > 0.0 && period > 0.0 {
        Some(quota / period)
    } else {
        None
    }
}

/// Parses Linux `cgroup v1` `memory.limit_in_bytes` (ignoring `>= 2^60` unlimited sentinels).
pub fn parse_cgroup_v1_memory_limit(raw: &str) -> Option<u64> {
    let v = raw.trim().parse::<u64>().ok()?;
    if v == 0 || v >= CGROUP_V1_UNLIMITED_THRESHOLD {
        None
    } else {
        Some(v)
    }
}

/// Parses Linux `cgroup v1` `cpu.cfs_quota_us` and `cpu.cfs_period_us` (`-1` means unlimited).
pub fn parse_cgroup_v1_cpu_quota(quota_raw: &str, period_raw: &str) -> Option<f64> {
    let quota: i64 = quota_raw.trim().parse().ok()?;
    let period: i64 = period_raw.trim().parse().ok()?;
    if quota <= 0 || period <= 0 {
        return None;
    }
    Some(quota as f64 / period as f64)
}

/// Parses `MemTotal:` from Linux `/proc/meminfo` into bytes.
pub fn parse_proc_meminfo_total_bytes(raw: &str) -> Option<u64> {
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let mut parts = rest.split_whitespace();
            let val: u64 = parts.next()?.parse().ok()?;
            let unit = parts.next().unwrap_or("kB");
            let mult = match unit {
                "B" => 1u64,
                "kB" | "KB" => 1024u64,
                "mB" | "MB" => 1024u64 * 1024,
                "gB" | "GB" => 1024u64 * 1024 * 1024,
                _ => 1024u64,
            };
            return Some(val.saturating_mul(mult));
        }
    }
    None
}

/// Combines detected cgroup & host figures into a normalized [`ContainerLimits`].
pub fn resolve_container_limits(
    cgroup_memory_bytes: Option<u64>,
    cgroup_cpu_cores: Option<f64>,
    host_memory_bytes: Option<u64>,
    host_cpus: usize,
) -> ContainerLimits {
    let safe_host_cpus = host_cpus.max(1);
    let effective_memory_bytes = match (cgroup_memory_bytes, host_memory_bytes) {
        (Some(cg), Some(host)) => cg.min(host),
        (Some(cg), None) => cg,
        (None, Some(host)) => host,
        (None, None) => FALLBACK_MEMORY_BYTES,
    }
    .max(MIN_EFFECTIVE_MEMORY_BYTES);

    let effective_cpus = match cgroup_cpu_cores {
        Some(cores) if cores.is_finite() && cores > 0.0 => {
            (cores.ceil() as usize).max(1).min(safe_host_cpus)
        }
        _ => safe_host_cpus,
    };

    ContainerLimits {
        cgroup_memory_bytes,
        cgroup_cpu_cores,
        host_memory_bytes,
        host_cpus: safe_host_cpus,
        effective_memory_bytes,
        effective_cpus,
    }
}

/// Probes Linux cgroup v2 / v1 limits and host hardware (`/proc/meminfo`, `available_parallelism`).
pub fn detect_container_limits() -> ContainerLimits {
    let cgroup_memory = fs::read_to_string(Path::new("/sys/fs/cgroup/memory.max"))
        .ok()
        .and_then(|s| parse_cgroup_v2_memory_max(&s))
        .or_else(|| {
            fs::read_to_string(Path::new("/sys/fs/cgroup/memory/memory.limit_in_bytes"))
                .ok()
                .and_then(|s| parse_cgroup_v1_memory_limit(&s))
        });

    let cgroup_cpu = fs::read_to_string(Path::new("/sys/fs/cgroup/cpu.max"))
        .ok()
        .and_then(|s| parse_cgroup_v2_cpu_max(&s))
        .or_else(|| {
            let q = fs::read_to_string(Path::new("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")).ok()?;
            let p = fs::read_to_string(Path::new("/sys/fs/cgroup/cpu/cpu.cfs_period_us")).ok()?;
            parse_cgroup_v1_cpu_quota(&q, &p)
        });

    let host_memory = fs::read_to_string(Path::new("/proc/meminfo"))
        .ok()
        .and_then(|s| parse_proc_meminfo_total_bytes(&s));

    let host_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);

    resolve_container_limits(cgroup_memory, cgroup_cpu, host_memory, host_cpus)
}

impl EngineConfig {
    /// Container-aware zero-config sizing (reads Linux `cgroup v2`/`v1` memory & CPU limits
    /// before host `/proc/meminfo` & `available_parallelism()`).
    pub fn auto_detect() -> Self {
        let limits = detect_container_limits();
        Self::from_container_limits(&limits)
    }

    /// Derives safe memory, thread, cache, and background bandwidth settings from detected limits.
    /// On a 2C2G container, preserves the exact 2C2G red-line defaults.
    pub fn from_container_limits(limits: &ContainerLimits) -> Self {
        let mut cfg = Self::default();
        let mem = limits.effective_memory_bytes;
        let cpus = limits.effective_cpus.max(1);

        // 2C2G and smaller containers stay strictly within AGENTS.md low-resource red lines.
        let two_gib = 2u64 * 1024 * 1024 * 1024;
        if mem <= two_gib + (512 * 1024 * 1024) && cpus <= 2 {
            // 70% of container RAM capped at 512 MiB for 2C2G, floor 128 MiB for tiny 256-512 MiB pods.
            let budget = ((mem as f64) * 0.70) as u64;
            cfg.runtime.memory_budget_bytes = budget.clamp(128 * 1024 * 1024, 512 * 1024 * 1024);
            cfg.runtime.query_cpu_threads = cpus.min(2);
            cfg.runtime.bg_cpu_threads = 1;
            cfg.runtime.block_cache_bytes =
                (cfg.runtime.memory_budget_bytes / 8).clamp(16 * 1024 * 1024, 64 * 1024 * 1024);
            return cfg;
        }

        // Larger nodes scale proportionally (~70% memory budget, bounded CPU & IO pools).
        let budget = (((mem as f64) * 0.70) as u64).max(128 * 1024 * 1024);
        cfg.runtime.memory_budget_bytes = budget;
        cfg.runtime.query_cpu_threads = cpus.clamp(2, 16);
        cfg.runtime.bg_cpu_threads = (cpus / 4).clamp(1, 4);
        cfg.runtime.block_cache_bytes =
            (budget / 4).clamp(64 * 1024 * 1024, 2 * 1024 * 1024 * 1024);
        cfg.cache.max_hot_namespaces = ((mem / (32 * 1024 * 1024)) as usize).clamp(64, 512);
        cfg.compaction.concurrency = (cpus / 4).clamp(1, 4);
        cfg.io.max_bg_bytes_per_sec =
            ((cpus as u64) * 16 * 1024 * 1024).clamp(32 * 1024 * 1024, 256 * 1024 * 1024);
        cfg.io.max_inflight_bytes = (budget / 8).clamp(64 * 1024 * 1024, 512 * 1024 * 1024);
        cfg
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cgroup_v2_and_v1_parsers() {
        assert_eq!(parse_cgroup_v2_memory_max("max\n"), None);
        assert_eq!(
            parse_cgroup_v2_memory_max("2147483648\n"),
            Some(2 * 1024 * 1024 * 1024)
        );
        assert_eq!(parse_cgroup_v2_cpu_max("max 100000\n"), None);
        assert_eq!(parse_cgroup_v2_cpu_max("200000 100000\n"), Some(2.0));
        assert_eq!(parse_cgroup_v2_cpu_max("150000 100000\n"), Some(1.5));

        assert_eq!(parse_cgroup_v1_memory_limit("9223372036854771712\n"), None);
        assert_eq!(
            parse_cgroup_v1_memory_limit("536870912\n"),
            Some(512 * 1024 * 1024)
        );
        assert_eq!(parse_cgroup_v1_cpu_quota("-1", "100000"), None);
        assert_eq!(parse_cgroup_v1_cpu_quota("400000", "100000"), Some(4.0));

        let meminfo = "MemTotal:       16384000 kB\nMemFree:         8000000 kB\n";
        assert_eq!(
            parse_proc_meminfo_total_bytes(meminfo),
            Some(16_384_000 * 1024)
        );
    }

    #[test]
    fn test_resolve_prefers_smaller_cgroup_limit_over_host() {
        // Container limited to 2C / 1 GiB inside a 32C / 64 GiB host.
        let lim = resolve_container_limits(
            Some(1024 * 1024 * 1024),
            Some(2.0),
            Some(64 * 1024 * 1024 * 1024),
            32,
        );
        assert_eq!(lim.effective_memory_bytes, 1024 * 1024 * 1024);
        assert_eq!(lim.effective_cpus, 2);
    }
}
