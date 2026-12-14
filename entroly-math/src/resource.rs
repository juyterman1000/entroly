//! Stateless resource allocation and conservative cache economics.
//! All quantities and verification signals are caller-owned, not observed here.
use crate::{Error, MAX_ACTIONS, MAX_VALUE};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Allocation {
    Infeasible { required: u64 },
    Feasible { amounts: [u32; MAX_ACTIONS], count: usize, unused: u32 },
}

/// Exact discrete water filling of *additional* resources after satisfying
/// mandatory minima. Residual allocations are max-min fair; leftover unit
/// ties go to the lower ordinal. No identities or past allocations enter.
/// O(n log(budget+1)) time, O(n) bounded stack space.
pub fn allocate_maxmin(
    minima: &[u32], demands: &[u32], budget: u32,
) -> Result<Allocation, Error> {
    if minima.len() != demands.len() || minima.len() > MAX_ACTIONS {
        return Err(Error::Shape);
    }
    if budget > MAX_VALUE || minima.iter().zip(demands)
        .any(|(&m, &d)| m > d || d > MAX_VALUE) {
        return Err(Error::Range);
    }
    let required: u64 = minima.iter().map(|&v| u64::from(v)).sum();
    if required > u64::from(budget) {
        return Ok(Allocation::Infeasible { required });
    }
    let residual = budget - required as u32;
    let mut low = 0u32;
    let mut high = residual;
    while low < high {
        let mid = low + (high - low + 1) / 2;
        let use_total: u64 = minima.iter().zip(demands)
            .map(|(&m, &d)| u64::from((d - m).min(mid))).sum();
        if use_total <= u64::from(residual) { low = mid; }
        else { high = mid - 1; }
    }
    let mut amounts = [0u32; MAX_ACTIONS];
    let mut unused = residual;
    for i in 0..minima.len() {
        let extra = (demands[i] - minima[i]).min(low);
        amounts[i] = minima[i] + extra;
        unused -= extra;
    }
    for i in 0..minima.len() {
        if unused == 0 { break; }
        if amounts[i] < demands[i] {
            amounts[i] += 1;
            unused -= 1;
        }
    }
    Ok(Allocation::Feasible { amounts, count: minima.len(), unused })
}

/// Disjoint billing classes, in a common host-defined integer price unit.
/// Reasoning tokens are already a subset of output and must not be added twice.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Usage {
    pub uncached_input: u32,
    pub cache_read: u32,
    pub cache_write: u32,
    pub output: u32,
    pub reasoning_subset: Option<u32>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Rates {
    pub uncached_input: u32,
    pub cache_read: u32,
    pub cache_write: u32,
    pub output: u32,
}

impl Usage {
    pub fn validate(&self) -> Result<(), Error> {
        if [self.uncached_input, self.cache_read, self.cache_write, self.output]
            .iter().any(|&x| x > MAX_VALUE)
            || self.reasoning_subset.is_some_and(|r| r > self.output) {
            return Err(Error::Range);
        }
        Ok(())
    }
    pub fn total_tokens(&self) -> Result<u64, Error> {
        self.validate()?;
        Ok(u64::from(self.uncached_input) + u64::from(self.cache_read)
            + u64::from(self.cache_write) + u64::from(self.output))
    }
    pub fn modeled_cost(&self, rates: Rates) -> Result<u64, Error> {
        self.validate()?;
        let pairs = [(self.uncached_input, rates.uncached_input),
            (self.cache_read, rates.cache_read), (self.cache_write, rates.cache_write),
            (self.output, rates.output)];
        if pairs.iter().any(|&(_, rate)| rate > MAX_VALUE) {
            return Err(Error::Range);
        }
        // Four products of at most (2^31-1)^2 fit in u64.
        Ok(pairs.iter().map(|&(n, r)| u64::from(n) * u64::from(r)).sum())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlanCandidate {
    pub usage: Usage,
    /// Must be verified by the host, not merely a prediction by a model.
    pub evidence_preserved: Option<bool>,
    /// Required when discounted cache reads are modeled.
    pub cache_eligible: Option<bool>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EconomicDecision {
    pub ordinal: usize,
    pub modeled_cost: u64,
    pub tokens: u64,
}

/// Exact choice of lowest modeled cost among *supplied* feasible candidates.
/// Missing evidence cannot authorize a plan. Cache eligibility is an input
/// assumption, not proof of provider billing; use actual provider counters
/// for realized savings. Ties: fewer tokens, then lower ordinal.
pub fn choose_verified_plan(
    candidates: &[PlanCandidate], rates: Rates, token_ceiling: u64,
) -> Result<Option<EconomicDecision>, Error> {
    if candidates.len() > MAX_ACTIONS { return Err(Error::Shape); }
    // Validate even if all candidates are rejected or the slice is empty.
    if [rates.uncached_input, rates.cache_read, rates.cache_write, rates.output]
        .iter().any(|&r| r > MAX_VALUE) { return Err(Error::Range); }
    let mut best: Option<EconomicDecision> = None;
    for (ordinal, candidate) in candidates.iter().enumerate() {
        let tokens = candidate.usage.total_tokens()?;
        let modeled_cost = candidate.usage.modeled_cost(rates)?;
        if candidate.evidence_preserved != Some(true) || tokens > token_ceiling
            || (candidate.usage.cache_read > 0 && candidate.cache_eligible != Some(true)) {
            continue;
        }
        let decision = EconomicDecision { ordinal, modeled_cost, tokens };
        if best.map_or(true, |b| (modeled_cost, tokens, ordinal)
            < (b.modeled_cost, b.tokens, b.ordinal)) {
            best = Some(decision);
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discrete_waterfill_matches_incremental_oracle() {
        for a in 0..=4 {
            for b in 0..=4 {
                for c in 0..=4 {
                    let demand = [a + 1, b + 1, c];
                    let minima = [1, 1, 0];
                    for budget in 0..=16 {
                        let result = allocate_maxmin(&minima, &demand, budget).unwrap();
                        if budget < 2 {
                            assert_eq!(result, Allocation::Infeasible { required: 2 });
                            continue;
                        }
                        let mut expected = [0; MAX_ACTIONS];
                        expected[..3].copy_from_slice(&minima);
                        let mut remaining = budget - 2;
                        while remaining > 0 {
                            let next = (0..3).filter(|&i| expected[i] < demand[i])
                                .min_by_key(|&i| (expected[i] - minima[i], i));
                            if let Some(i) = next { expected[i] += 1; remaining -= 1; }
                            else { break; }
                        }
                        assert_eq!(result, Allocation::Feasible {
                            amounts: expected, count: 3, unused: remaining,
                        });
                    }
                }
            }
        }
    }

    #[test]
    fn allocation_limits_and_overflow() {
        assert_eq!(allocate_maxmin(&[MAX_VALUE; 64], &[MAX_VALUE; 64], MAX_VALUE),
            Ok(Allocation::Infeasible { required: u64::from(MAX_VALUE) * 64 }));
        assert_eq!(allocate_maxmin(&[2], &[1], 10), Err(Error::Range));
        assert_eq!(allocate_maxmin(&[1], &[], 10), Err(Error::Shape));
        assert_eq!(allocate_maxmin(&[], &[], 10),
            Ok(Allocation::Feasible { amounts: [0; MAX_ACTIONS], count: 0, unused: 10 }));
    }

    fn usage(uncached: u32, cached: u32, output: u32) -> Usage {
        Usage { uncached_input: uncached, cache_read: cached, cache_write: 0,
            output, reasoning_subset: Some(output / 2) }
    }

    #[test]
    fn cache_economics_reject_unknown_quality_and_unverified_cache() {
        let rates = Rates { uncached_input: 10, cache_read: 1, cache_write: 12, output: 20 };
        let cold = PlanCandidate { usage: usage(100, 0, 10),
            evidence_preserved: Some(true), cache_eligible: None };
        let unknown_quality = PlanCandidate { usage: usage(1, 0, 1),
            evidence_preserved: None, cache_eligible: None };
        let unverified_warm = PlanCandidate { usage: usage(20, 80, 10),
            evidence_preserved: Some(true), cache_eligible: None };
        assert_eq!(choose_verified_plan(&[unknown_quality, unverified_warm, cold], rates, 110),
            Ok(Some(EconomicDecision { ordinal: 2, modeled_cost: 1200, tokens: 110 })));
        let warm = PlanCandidate { cache_eligible: Some(true), ..unverified_warm };
        assert_eq!(choose_verified_plan(&[cold, warm], rates, 110),
            Ok(Some(EconomicDecision { ordinal: 1, modeled_cost: 480, tokens: 110 })));
        assert_eq!(choose_verified_plan(&[cold, warm], rates, 109), Ok(None));
    }

    #[test]
    fn reasoning_is_a_subset_and_maximal_counts_are_safe() {
        let u = usage(100, 50, 20);
        assert_eq!(u.total_tokens(), Ok(170));
        let bad = Usage { reasoning_subset: Some(21), ..u };
        assert_eq!(bad.total_tokens(), Err(Error::Range));
        let huge = Usage { uncached_input: MAX_VALUE, cache_read: MAX_VALUE,
            cache_write: MAX_VALUE, output: MAX_VALUE, reasoning_subset: None };
        let rates = Rates { uncached_input: MAX_VALUE, cache_read: MAX_VALUE,
            cache_write: MAX_VALUE, output: MAX_VALUE };
        assert_eq!(huge.modeled_cost(rates), Ok(4 * u64::from(MAX_VALUE).pow(2)));
    }
}
