//! Exact max_docs accounting at the surrounding WriteState's WAL sequence.
//! The quota counts TTL-live rows, including superseded and future facts.
use super::*;

const MAX_BUCKETS: usize = 256;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Live {
    at: i64,
    count: u64,
    // Multiplicities are exact for every deadline strictly before "until".
    due: BTreeMap<i64, u64>,
    // Earliest omitted deadline. Deleting an untracked row cannot extend it.
    until: Option<i64>,
}

fn invalid() -> KallimaError {
    KallimaError::CorruptArtifact("inconsistent routed live count".into())
}

impl Live {
    pub(super) fn new(now: i64) -> Self {
        Self {
            at: now,
            count: 0,
            due: BTreeMap::new(),
            until: None,
        }
    }

    pub(super) fn count(&self) -> u64 {
        self.count
    }

    /// Return false without consuming buckets when the caller must recount.
    pub(super) fn advance(&mut self, now: i64) -> Result<bool> {
        if self.due.len() > MAX_BUCKETS || self.until.is_some_and(|t| t <= self.at) {
            return Err(invalid());
        }
        let mut remaining = self.count;
        for (&t, &n) in &self.due {
            if n == 0 || t <= self.at || self.until.is_some_and(|end| t >= end) {
                return Err(invalid());
            }
            remaining = remaining.checked_sub(n).ok_or_else(invalid)?;
        }
        if now < self.at || self.until.is_some_and(|t| now >= t) {
            return Ok(false);
        }
        while self.due.first_key_value().is_some_and(|(&t, _)| t <= now) {
            let (_, n) = self.due.pop_first().ok_or_else(invalid)?;
            self.count -= n;
        }
        self.at = now;
        Ok(true)
    }

    pub(super) fn add(&mut self, expires: Option<i64>) -> Result<()> {
        if expires.is_some_and(|t| t <= self.at) {
            return Ok(());
        }
        let next = self.count.checked_add(1).ok_or_else(invalid)?;
        if let Some(t) = expires.filter(|&t| self.until.is_none_or(|end| t < end)) {
            let n = self.due.entry(t).or_default();
            *n = n.checked_add(1).ok_or_else(invalid)?;
            if self.due.len() > MAX_BUCKETS {
                let (end, _) = self.due.pop_last().ok_or_else(invalid)?;
                self.until = Some(end);
            }
        }
        self.count = next;
        Ok(())
    }

    pub(super) fn remove(&mut self, expires: Option<i64>) -> Result<()> {
        if expires.is_some_and(|t| t <= self.at) {
            return Ok(());
        }
        let next = self.count.checked_sub(1).ok_or_else(invalid)?;
        if let Some(t) = expires.filter(|&t| self.until.is_none_or(|end| t < end)) {
            let n = self.due.get_mut(&t).ok_or_else(invalid)?;
            *n = n.checked_sub(1).ok_or_else(invalid)?;
            if *n == 0 {
                self.due.remove(&t);
            }
        }
        self.count = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_deadlines_delete_and_repeated_expiry_are_exact() -> Result<()> {
        let mut live = Live::new(-5);
        for ttl in [None, Some(-6), Some(-5), Some(-1), Some(-1), Some(2)] {
            live.add(ttl)?;
        }
        assert_eq!(live.count(), 4);
        live.remove(Some(-1))?;
        live.remove(Some(2))?;
        live.add(Some(i64::MAX))?;
        assert!(live.advance(-2)?);
        assert_eq!(live.count(), 3);
        assert!(live.advance(-1)?);
        live.remove(Some(-1))?;
        assert!(live.advance(-1)?);
        assert_eq!(live.count(), 2);
        assert!(!live.advance(-2)?);
        assert!(live.advance(i64::MAX)?);
        assert_eq!(live.count(), 1);
        live.remove(None)?;
        assert_eq!(live.count(), 0);
        Ok(())
    }

    #[test]
    fn restart_keeps_earliest_deadlines() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let mut live = Live::new(0);
        let cap = MAX_BUCKETS as i64;
        for t in (1..=cap + 2).rev() {
            live.add(Some(t))?;
        }
        live.add(Some(cap))?;
        live.add(Some(cap + 1))?;
        live.remove(Some(cap + 2))?;
        assert_eq!(live.due.len(), MAX_BUCKETS);
        assert_eq!(live.until, Some(cap + 1));
        let mut cold: Live = serde_json::from_slice(&serde_json::to_vec(&live)?)?;
        assert_eq!(cold, live);
        assert!(!cold.advance(cap + 1)?);
        assert_eq!(cold, live);
        assert!(cold.advance(cap)?);
        assert_eq!(cold.count(), 2);
        cold.remove(Some(cap + 1))?;
        assert_eq!(cold.count(), 1);
        assert!(!cold.advance(cap + 1)?);
        Ok(())
    }

    #[test]
    fn impossible_counts_and_deadlines_fail_closed() -> Result<()> {
        let mut live = Live::new(0);
        assert!(live.remove(None).is_err());
        live.add(Some(10))?;
        assert!(live.remove(Some(11)).is_err());
        live.due.insert(10, 2);
        assert!(live.advance(10).is_err());
        live.due.insert(10, 1);
        live.until = Some(10);
        assert!(live.advance(0).is_err());
        live.count = u64::MAX;
        assert!(live.add(None).is_err());
        Ok(())
    }
}
