//! Opt-in, event-driven control for a single active routed namespace.
//! Keep counters for a bounded hash histogram, never individual document IDs.
//! The host supplies complete, fixed-duration windows of committed traffic.
use super::*;
use crate::storage::routing::{hash_id, Route, Upper};

const BINS: usize = 64;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WindowLoad {
    pub writes: u64,
    pub bytes: u64,
}

impl WindowLoad {
    fn plus(self, rhs: Self) -> Self {
        Self {
            writes: self.writes.saturating_add(rhs.writes),
            bytes: self.bytes.saturating_add(rhs.bytes),
        }
    }

    fn cold(self, low: Self) -> bool {
        self.writes <= low.writes && self.bytes <= low.bytes
    }
}

/// Watermarks are per observation window, calibrated by the host. There is
/// deliberately no namespace size trigger or universal requests/sec default.
#[derive(Clone, Copy, Debug)]
pub struct RoutingPolicy {
    /// Either high watermark can trigger a split.
    pub high: WindowLoad,
    /// Both totals across neighboring ranges must fit to merge.
    pub low: WindowLoad,
    pub split_windows: u32,
    pub merge_windows: u32,
    pub cooldown_windows: u64,
    pub max_partitions: usize,
    pub max_pending_bytes: u64,
    pub max_pending_batches: u64,
    pub max_history: usize,
}

/// Signals from the host, including pressure from other clients or tenants.
#[derive(Clone, Copy, Debug, Default)]
pub struct RoutingPressure {
    pub root_saturated: bool,
    pub maintenance_backlog: bool,
    pub io_limited: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoutingHold {
    Stable,
    Warming,
    Cooldown,
    Skewed,
    PartitionLimit,
    RootSaturated,
    Backlog,
    IoLimited,
    Busy,
    Conflict,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoutingDecision {
    Changed(TopologyChange),
    Held(RoutingHold),
}

struct RangeLoad {
    route: Route,
    bins: [WindowLoad; BINS],
    total: WindowLoad,
    // Track each possible cut independently so a moving hotspot cannot
    // combine unrelated windows into a split.
    streaks: [u32; BINS - 1],
    // Streak for this range and the neighbor immediately to its right.
    cold_pair: u32,
}

impl RangeLoad {
    fn width(&self) -> u128 {
        let end = match self.route.end {
            Upper::Top => 1u128 << 64,
            Upper::Exclusive(n) => u128::from(n),
        };
        end - u128::from(self.route.start)
    }

    fn add(&mut self, hash: u64, bytes: u64) {
        let offset = u128::from(hash - self.route.start);
        let bin = (offset * BINS as u128 / self.width()) as usize;
        let sample = WindowLoad { writes: 1, bytes };
        self.bins[bin] = self.bins[bin].plus(sample);
        self.total = self.total.plus(sample);
    }

    // Require >=20% of each overloaded resource on either side. A single
    // hot key, a collision or samples all in one bin cannot justify a split.
    fn cut(&mut self, high: WindowLoad, windows: u32) -> Option<u64> {
        let balanced = |left: u64, total: u64, limit: u64| {
            total < limit || left.min(total - left) >= total.div_ceil(5)
        };
        let mut left = WindowLoad::default();
        let mut best = None;
        for (i, bin) in self.bins[..BINS - 1].iter().enumerate() {
            left = left.plus(*bin);
            if !balanced(left.writes, self.total.writes, high.writes)
                || !balanced(left.bytes, self.total.bytes, high.bytes)
            {
                self.streaks[i] = 0;
                continue;
            }
            self.streaks[i] = self.streaks[i].saturating_add(1);
            if self.streaks[i] < windows {
                continue;
            }
            let (a, n) = if self.total.writes >= high.writes {
                (left.writes, self.total.writes)
            } else {
                (left.bytes, self.total.bytes)
            };
            let offset = (self.width() * (i + 1) as u128).div_ceil(BINS as u128);
            if offset < self.width() {
                let score = (a.abs_diff(n - a), self.route.start + offset as u64);
                best = Some(best.map_or(score, |prev: (u64, u64)| prev.min(score)));
            }
        }
        best.map(|(_, cut)| cut)
    }
}

/// Host-owned and disposable. Dropping an idle controller frees all statistics.
/// A cold start on an edited directory observes a fresh cooldown.
pub struct AdaptiveRouting {
    policy: RoutingPolicy,
    directory: RoutingRoot,
    loads: Vec<RangeLoad>,
    last: Option<u64>,
    cooldown: u64,
}

impl AdaptiveRouting {
    pub fn new(policy: RoutingPolicy, directory: &Directory) -> Result<Self> {
        if policy.high.writes <= policy.low.writes
            || policy.high.bytes <= policy.low.bytes
            || policy.split_windows == 0
            || policy.merge_windows == 0
            || policy.max_partitions == 0
            || policy.max_history == 0
            || policy.max_pending_bytes == 0
            || policy.max_pending_batches == 0
        {
            return Err(KallimaError::InvalidArgument(
                "invalid routing watermarks or bounds".into(),
            ));
        }
        Ok(Self {
            policy,
            directory: directory.root().clone(),
            loads: directory
                .ranges()
                .map(|route| RangeLoad {
                    route,
                    bins: [WindowLoad::default(); BINS],
                    total: WindowLoad::default(),
                    streaks: [0; BINS - 1],
                    cold_pair: 0,
                })
                .collect(),
            last: None,
            cooldown: if directory.epoch() == 0 {
                0
            } else {
                policy.cooldown_windows
            },
        })
    }

    /// Count a committed mutation once. Bytes are the host's measured logical
    /// input bytes, not an estimate based on document count or remote reads.
    pub fn record(&mut self, id: &str, bytes: u64) -> Result<()> {
        if id.is_empty() {
            return Err(KallimaError::InvalidArgument(
                "empty routing sample ID".into(),
            ));
        }
        let hash = hash_id(id);
        let end = self.loads.partition_point(|item| item.route.start <= hash);
        self.loads[end - 1].add(hash, bytes);
        Ok(())
    }

    fn reset_streaks(&mut self) {
        for load in &mut self.loads {
            load.streaks.fill(0);
            load.cold_pair = 0;
        }
    }

    fn evaluate(&mut self) -> std::result::Result<TopologyChange, RoutingHold> {
        let p = self.policy;
        let mut reason = RoutingHold::Stable;
        let mut split = None;
        let mut merge = None;
        let mut hot = false;
        for i in 0..self.loads.len() {
            let right = self
                .loads
                .get(i + 1)
                .map(|item| (item.route.partition, item.total));
            let item = &mut self.loads[i];
            let total = item.total;
            if total.writes >= p.high.writes || total.bytes >= p.high.bytes {
                hot = true;
                if let Some(at) = item.cut(p.high, p.split_windows) {
                    split.get_or_insert(TopologyChange::Split {
                        parent: item.route.partition,
                        at,
                    });
                } else if item.streaks.iter().any(|n| *n > 0) {
                    reason = RoutingHold::Warming;
                } else {
                    reason = RoutingHold::Skewed;
                }
            } else {
                item.streaks.fill(0);
            }
            if let Some((neighbor, _)) = right.filter(|(_, other)| total.plus(*other).cold(p.low)) {
                item.cold_pair = item.cold_pair.saturating_add(1);
                if item.cold_pair >= p.merge_windows {
                    merge.get_or_insert(TopologyChange::Merge {
                        left: item.route.partition,
                        right: neighbor,
                    });
                } else if !hot {
                    reason = RoutingHold::Warming;
                }
            } else {
                item.cold_pair = 0;
            }
        }
        if hot {
            if split.is_some() && self.loads.len() >= p.max_partitions {
                // A mature, unrelated cold pair can free a slot. Otherwise
                // a sustained hot range would permanently prevent rebalancing.
                return merge.ok_or(RoutingHold::PartitionLimit);
            }
            return split.ok_or(reason);
        }
        merge.ok_or(reason)
    }

    fn clear_samples(&mut self) {
        for item in &mut self.loads {
            item.bins.fill(WindowLoad::default());
            item.total = WindowLoad::default();
        }
    }

    /// Close one interval. Window numbers must strictly increase. Missing
    /// intervals break a streak; they do not count as zero-traffic samples.
    /// Rejected windows discard their samples without advancing the clock.
    /// Only actionable candidates acquire background capacity and perform IO.
    pub async fn finish(
        &mut self,
        log: &RootLog,
        pool: &MaintenancePool,
        window: u64,
        pressure: RoutingPressure,
    ) -> Result<RoutingDecision> {
        use RoutingDecision::*;
        use RoutingHold::*;
        if !self.directory.belongs_to(&log.ns, log.generation()) {
            self.clear_samples();
            return Err(KallimaError::PreconditionFailed(
                "foreign routing window".into(),
            ));
        }
        if let Some(last) = self.last {
            if window <= last {
                self.clear_samples();
                return Err(KallimaError::InvalidArgument(
                    "duplicate or late routing window".into(),
                ));
            }
            if window - last != 1 {
                self.reset_streaks();
            }
        }
        self.last = Some(window);
        let blocked = if pressure.root_saturated {
            Some(RootSaturated)
        } else if pressure.maintenance_backlog {
            Some(Backlog)
        } else if pressure.io_limited {
            Some(IoLimited)
        } else if self.cooldown > 0 {
            Some(Cooldown)
        } else {
            None
        };
        self.cooldown = self.cooldown.saturating_sub(1);
        let action = match blocked {
            Some(hold) => {
                self.reset_streaks();
                Err(hold)
            }
            None => self.evaluate(),
        };
        self.clear_samples();
        let change = match action {
            Ok(change) => change,
            Err(reason) => return Ok(Held(reason)),
        };
        // Consume the decision before awaiting IO, even on cancellation.
        self.reset_streaks();
        let next = pool
            .background(&log.ns, async {
                let base = log.select_read_root(None).await?;
                if base.directory() != &self.directory {
                    return Err(KallimaError::PreconditionFailed(
                        "reload stale routing statistics".into(),
                    ));
                }
                if base.view.build.is_some() {
                    return Ok(Err(Busy));
                }
                if base.pending_batches() >= self.policy.max_pending_batches
                    || base.pending_bytes() >= self.policy.max_pending_bytes
                    || base.routing_history() >= self.policy.max_history
                {
                    return Ok(Err(Backlog));
                }
                let next = log.changed_directory(&base, change).await?;
                let proposal = log.prepare(Some(&base), &next, false)?;
                match log.commit(&proposal).await {
                    Ok(_) => Ok(Ok(next)),
                    Err(KallimaError::PreconditionFailed(_)) => Ok(Err(Conflict)),
                    Err(e) => Err(e),
                }
            })
            .await;
        match next {
            Ok(Ok(directory)) => {
                *self = Self {
                    last: Some(window),
                    ..Self::new(self.policy, &directory)?
                };
                Ok(Changed(change))
            }
            Ok(Err(reason)) => Ok(Held(reason)),
            Err(KallimaError::ResourceExhausted {
                pool: "maintenance_jobs",
                ..
            }) => Ok(Held(Busy)),
            Err(e) => Err(e),
        }
    }
}
