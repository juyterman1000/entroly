#![no_std]
#![forbid(unsafe_code)]
//! Standalone numerical optimization. No allocator, OS, FFI, dependency,
//! callback, clock, randomness, identifier, global mutable state or transport.
//! Callers compute features, own the workspace and apply decisions.
//! Scalars can themselves be sensitive; this is not a confidentiality proof.

pub mod resource;

pub const MAX_SCENARIOS: usize = 64;
pub const MAX_ACTIONS: usize = 64;
pub const MAX_CANDIDATES: usize = 64;
pub const MAX_BUDGET: u32 = 65_536;
pub const MAX_VALUE: u32 = i32::MAX as u32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    Shape,
    Range,
    ScratchTooSmall,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Decision {
    pub action: usize,
    pub worst_regret: u32,
    /// Bit i is set iff action i minimizes every supplied loss scenario.
    pub common_optima: u64,
}

/// Exact finite minimax regret. Completeness of scenarios is a host assumption.
pub fn certify_decision(losses: &[&[u32]]) -> Result<Decision, Error> {
    if losses.is_empty() || losses.len() > MAX_SCENARIOS {
        return Err(Error::Shape);
    }
    let n = losses[0].len();
    if n == 0 || n > MAX_ACTIONS {
        return Err(Error::Shape);
    }
    let mut worst = [0u32; MAX_ACTIONS];
    for row in losses {
        if row.len() != n {
            return Err(Error::Shape);
        }
        if row.iter().any(|&v| v > MAX_VALUE) {
            return Err(Error::Range);
        }
        let best = *row.iter().min().ok_or(Error::Shape)?;
        for (j, &v) in row.iter().enumerate() {
            worst[j] = worst[j].max(v - best);
        }
    }
    let mut action = 0;
    let mut common = 0u64;
    for j in 0..n {
        if worst[j] < worst[action] {
            action = j;
        }
        if worst[j] == 0 {
            common |= 1u64 << j;
        }
    }
    Ok(Decision { action, worst_regret: worst[action], common_optima: common })
}

/// Scratch cells are allocated and owned by the caller. Fields are private to
/// preserve algorithm invariants. The function clears the used prefix on exit
/// (logical reset, NOT a guarantee of physical memory erasure).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct BudgetCell {
    value: u64,
    mask: u64,
    reachable: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BudgetPlan {
    Infeasible { required_tokens: u32 },
    Feasible { selected: u64, tokens: u32, value: u64, required_tokens: u32 },
}

/// Exact additive 0/1 optimization under a hard numerical budget.
/// Never drops required evidence. Ties favor fewer tokens, then lower bitmask.
/// The caller provides at least (budget - required_tokens + 1) cells on feasible
/// inputs. Costs must include overhead or the host must validate rendered size.
/// O(n*budget) time and O(budget) caller-owned scratch, no allocation.
pub fn plan_budget(
    costs: &[u32],
    values: &[u32],
    mandatory: &[bool],
    budget: u32,
    scratch: &mut [BudgetCell],
) -> Result<BudgetPlan, Error> {
    if costs.len() > MAX_CANDIDATES || costs.len() != values.len() || costs.len() != mandatory.len() {
        return Err(Error::Shape);
    }
    if budget > MAX_BUDGET || costs.iter().any(|&c| c > MAX_BUDGET)
        || values.iter().any(|&v| v > MAX_VALUE) {
        return Err(Error::Range);
    }
    // Bounds: at most 64 * 65536 tokens and 64 * (2^31-1) value.
    let mut required = 0u32;
    let mut fixed_value = 0u64;
    let mut fixed_mask = 0u64;
    for i in 0..costs.len() {
        if mandatory[i] {
            required += costs[i];
            fixed_value += u64::from(values[i]);
            fixed_mask |= 1u64 << i;
        }
    }
    if required > budget {
        return Ok(BudgetPlan::Infeasible { required_tokens: required });
    }
    let capacity = (budget - required) as usize;
    let dp = scratch.get_mut(..=capacity).ok_or(Error::ScratchTooSmall)?;
    dp.fill(BudgetCell::default());
    dp[0].reachable = true;
    for i in 0..costs.len() {
        if mandatory[i] { continue; }
        let cost = costs[i] as usize;
        if cost > capacity { continue; }
        // Descending weights implement 0/1 rather than unbounded selection.
        // For a zero-cost candidate each cell is still visited exactly once.
        for weight in (cost..=capacity).rev() {
            let prior = dp[weight - cost];
            if !prior.reachable { continue; }
            let next = BudgetCell {
                value: prior.value + u64::from(values[i]),
                mask: prior.mask | (1u64 << i),
                reachable: true,
            };
            let old = dp[weight];
            if !old.reachable || next.value > old.value
                || (next.value == old.value && next.mask < old.mask) {
                dp[weight] = next;
            }
        }
    }
    let mut best_weight = 0;
    for weight in 1..=capacity {
        if dp[weight].reachable && dp[weight].value > dp[best_weight].value {
            best_weight = weight;
        }
    }
    let best = dp[best_weight];
    dp.fill(BudgetCell::default());
    Ok(BudgetPlan::Feasible {
        selected: fixed_mask | best.mask,
        tokens: required + best_weight as u32,
        value: fixed_value + best.value,
        required_tokens: required,
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Hygiene {
    pub near_duplicate: Option<bool>,
    pub stale: Option<bool>,
    pub missing_source: Option<bool>,
    pub contradiction: Option<bool>,
}

/// Exact Jaccard classification over caller-computed integer cardinalities.
/// Unknown evidence stays unknown; this is never a deletion instruction.
pub fn assess_hygiene(
    intersection: u32, union: u32, source_present: Option<bool>,
    current: Option<bool>, contradictory: Option<bool>, numerator: u32, denominator: u32,
) -> Result<Hygiene, Error> {
    if [intersection, union, numerator, denominator].iter().any(|&v| v > MAX_VALUE)
        || intersection > union || denominator == 0 || numerator > denominator {
        return Err(Error::Range);
    }
    let near = if union == 0 { None } else {
        Some(u64::from(intersection) * u64::from(denominator)
            >= u64::from(union) * u64::from(numerator))
    };
    Ok(Hygiene {
        near_duplicate: near,
        stale: current.map(|v| !v),
        missing_source: source_present.map(|v| !v),
        contradiction: contradictory,
    })
}

/// Same source, contract, output, scope and prior delivery must be verified
/// by the host; unknown or a requested fresh read never allows reuse.
pub fn permit_cache_reuse(evidence: [Option<bool>; 5], fresh: Option<bool>) -> bool {
    fresh == Some(false) && evidence.iter().all(|&v| v == Some(true))
}

/// Host-computed interval bounds for a common integer loss unit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LossInterval {
    pub lower: u32,
    pub upper: u32,
}

/// Robust action selection for a rectangular uncertainty set. The worst
/// regret of action i is max(0, upper_i - min_{j != i} lower_j).
/// An action with zero regret is optimal under every jointly allowed loss
/// vector. Correlated uncertainty may permit a tighter bound; no distribution
/// or personalized history is inferred here.
pub fn certify_interval_decision(bounds: &[LossInterval]) -> Result<Decision, Error> {
    if bounds.is_empty() || bounds.len() > MAX_ACTIONS {
        return Err(Error::Shape);
    }
    for b in bounds {
        if b.lower > b.upper || b.upper > MAX_VALUE {
            return Err(Error::Range);
        }
    }
    let mut action = 0;
    let mut best = u32::MAX;
    let mut common = 0u64;
    for (i, b) in bounds.iter().enumerate() {
        let rival = bounds.iter().enumerate().filter(|(j, _)| *j != i)
            .map(|(_, other)| other.lower).min();
        let regret = rival.map_or(0, |v| b.upper.saturating_sub(v));
        if regret < best {
            best = regret;
            action = i;
        }
        if regret == 0 { common |= 1u64 << i; }
    }
    Ok(Decision { action, worst_regret: best, common_optima: common })
}


pub const MAX_STREAM_WINDOW: usize = 65_536;

/// A caller-owned numerical ranking summary. It contains no text or stable
/// identity, only request-local ordinals, scores, and required-evidence flags.
/// Never reuse across unrelated tasks. The host owns its entire lifetime.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RankedCandidate {
    pub ordinal: u64,
    pub score: u32,
    pub required: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamRank {
    limit: usize,
    seen: u64,
    required: u64,
    used: usize,
    best: [RankedCandidate; MAX_CANDIDATES],
}

fn ranks_before(a: RankedCandidate, b: RankedCandidate) -> bool {
    (a.required, a.score) > (b.required, b.score)
        || ((a.required, a.score) == (b.required, b.score) && a.ordinal < b.ordinal)
}

impl StreamRank {
    /// Start a new, independent rank computation; no process-owned state.
    pub fn new(limit: usize) -> Result<Self, Error> {
        if limit > MAX_CANDIDATES { return Err(Error::Range); }
        Ok(Self { limit, seen: 0, required: 0, used: 0,
            best: [RankedCandidate::default(); MAX_CANDIDATES] })
    }

    /// Exact top-k by required flag, score, then ascending ordinal.
    /// Process consecutive caller-computed windows of at most 65,536 scores.
    /// This is a cardinality planner, not a token knapsack or semantic parser.
    /// Time O(window*k), retained caller workspace O(k) with a fixed upper
    /// bound of 64 entries. No I/O, allocation or callbacks.
    pub fn advance(&self, scores: &[u32], required: &[bool]) -> Result<Self, Error> {
        if scores.len() != required.len() || scores.len() > MAX_STREAM_WINDOW {
            return Err(Error::Shape);
        }
        if scores.iter().any(|&v| v > MAX_VALUE) { return Err(Error::Range); }
        let mut next = *self;
        next.seen = self.seen.checked_add(scores.len() as u64).ok_or(Error::Range)?;
        next.required = self.required.checked_add(
            required.iter().filter(|&&v| v).count() as u64).ok_or(Error::Range)?;
        for (i, (&score, &needed)) in scores.iter().zip(required).enumerate() {
            let candidate = RankedCandidate {
                ordinal: self.seen + i as u64, score, required: needed,
            };
            let pos = next.best[..next.used].iter()
                .position(|&other| ranks_before(candidate, other)).unwrap_or(next.used);
            if pos >= next.limit { continue; }
            let new_used = (next.used + 1).min(next.limit);
            for j in (pos + 1..new_used).rev() {
                next.best[j] = next.best[j - 1];
            }
            next.best[pos] = candidate;
            next.used = new_used;
        }
        Ok(next)
    }

    pub fn seen(&self) -> u64 { self.seen }
    pub fn required_count(&self) -> u64 { self.required }

    /// No feasible result if the required evidence exceeds the output limit.
    /// The host must split, expand the limit or abstain, not silently truncate.
    pub fn selected(&self) -> Option<&[RankedCandidate]> {
        if self.required > self.limit as u64 { None } else { Some(&self.best[..self.used]) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_regret_and_ties() {
        assert_eq!(certify_decision(&[&[0, 3, 7], &[9, 3, 0]]),
            Ok(Decision { action: 1, worst_regret: 3, common_optima: 0 }));
        assert_eq!(certify_decision(&[&[0, 0, 4], &[2, 2, 8]]),
            Ok(Decision { action: 0, worst_regret: 0, common_optima: 3 }));
        assert_eq!(certify_decision(&[]), Err(Error::Shape));
        assert_eq!(certify_decision(&[&[u32::MAX]]), Err(Error::Range));
        assert_eq!(certify_decision(&[&[0, 1], &[1]]), Err(Error::Shape));
    }

    #[test]
    fn hard_budget_and_workspace() {
        let mut scratch = [BudgetCell::default(); 11];
        assert_eq!(plan_budget(&[11, 1], &[1, 100], &[true, false], 10, &mut scratch),
            Ok(BudgetPlan::Infeasible { required_tokens: 11 }));
        assert_eq!(plan_budget(&[2], &[3], &[false], 3, &mut scratch[..2]),
            Err(Error::ScratchTooSmall));
        assert_eq!(plan_budget(&[2, 0, 1], &[3, 4, 5], &[true, false, false], 3, &mut scratch),
            Ok(BudgetPlan::Feasible { selected: 7, tokens: 3, value: 12, required_tokens: 2 }));
        assert!(scratch.iter().all(|cell| *cell == BudgetCell::default()));
    }

    #[test]
    fn budget_matches_exhaustive_reference() {
        let mut scratch = [BudgetCell::default(); 16];
        // Enumerate deterministic synthetic instances, including zero cost/value.
        for seed in 0..128u32 {
            let costs = [seed % 4, seed / 3 % 5, seed / 5 % 6, seed / 7 % 4];
            let values = [seed / 2 % 7, seed % 9, seed / 4 % 7, seed / 8 % 9];
            let mandatory = [seed & 1 != 0, seed & 2 != 0, false, false];
            let budget = seed % 16;
            let required = (0..4).filter(|&i| mandatory[i]).map(|i| costs[i]).sum();
            let mut best: Option<(u64, u32, u64)> = None;
            for mask in 0..16u64 {
                if (0..4).any(|i| mandatory[i] && mask & (1 << i) == 0) { continue; }
                let weight: u32 = (0..4).filter(|&i| mask & (1 << i) != 0).map(|i| costs[i]).sum();
                if weight > budget { continue; }
                let value: u64 = (0..4).filter(|&i| mask & (1 << i) != 0).map(|i| u64::from(values[i])).sum();
                if best.map_or(true, |(v, w, m)| value > v || (value == v && (weight, mask) < (w, m))) {
                    best = Some((value, weight, mask));
                }
            }
            let expected = match best {
                Some((value, tokens, selected)) => BudgetPlan::Feasible { selected, tokens, value, required_tokens: required },
                None => BudgetPlan::Infeasible { required_tokens: required },
            };
            assert_eq!(plan_budget(&costs, &values, &mandatory, budget, &mut scratch), Ok(expected));
            assert!(scratch.iter().all(|c| *c == BudgetCell::default()));
        }
    }

    #[test]
    fn all_cache_truth_assignments() {
        let options = [None, Some(false), Some(true)];
        for index in 0..729 {
            let mut x = index;
            let mut flags = [None; 6];
            for flag in &mut flags {
                *flag = options[x % 3];
                x /= 3;
            }
            assert_eq!(permit_cache_reuse([flags[0], flags[1], flags[2], flags[3], flags[4]], flags[5]),
                flags == [Some(true), Some(true), Some(true), Some(true), Some(true), Some(false)]);
        }
    }

    #[test]
    fn hygiene_preserves_unknown() {
        assert_eq!(assess_hygiene(4, 5, None, Some(false), None, 4, 5),
            Ok(Hygiene { near_duplicate: Some(true), stale: Some(true), missing_source: None, contradiction: None }));
        assert_eq!(assess_hygiene(0, 0, None, None, None, 4, 5).unwrap().near_duplicate, None);
        assert_eq!(assess_hygiene(5, 4, None, None, None, 4, 5), Err(Error::Range));
    }

    #[test]
    fn interval_certificate_matches_all_vertices() {
        for a in 0..4 {
            for b in 0..4 {
                let bounds = [
                    LossInterval { lower: a, upper: a + 2 },
                    LossInterval { lower: b, upper: b + 1 },
                    LossInterval { lower: 1, upper: 4 },
                ];
                let mut vertices = [[0u32; 3]; 8];
                for (mask, row) in vertices.iter_mut().enumerate() {
                    for i in 0..3 {
                        row[i] = if mask & (1 << i) == 0 { bounds[i].lower } else { bounds[i].upper };
                    }
                }
                let rows = [&vertices[0][..], &vertices[1][..], &vertices[2][..], &vertices[3][..],
                    &vertices[4][..], &vertices[5][..], &vertices[6][..], &vertices[7][..]];
                assert_eq!(certify_interval_decision(&bounds), certify_decision(&rows));
            }
        }
        assert_eq!(certify_interval_decision(&[LossInterval { lower: 1, upper: 8 }]),
            Ok(Decision { action: 0, worst_regret: 0, common_optima: 1 }));
    }
    #[test]
    fn streaming_ranking_matches_whole_input_and_exhaustive_sort() {
        for limit in 0..=8 {
            let scores = [8, 3, 7, 7, 1, 9, 0, 2, 9];
            let required = [false, true, false, false, false, false, true, false, false];
            let all = StreamRank::new(limit).unwrap().advance(&scores, &required).unwrap();
            for split in 0..=scores.len() {
                let split_rank = StreamRank::new(limit).unwrap()
                    .advance(&scores[..split], &required[..split]).unwrap()
                    .advance(&scores[split..], &required[split..]).unwrap();
                assert_eq!(all, split_rank);
            }
            if limit < 2 {
                assert_eq!(all.selected(), None);
            } else {
                let mut reference = [RankedCandidate::default(); 9];
                for i in 0..9 {
                    reference[i] = RankedCandidate { ordinal: i as u64,
                        score: scores[i], required: required[i] };
                }
                reference.sort_unstable_by(|a, b| {
                    b.required.cmp(&a.required).then(b.score.cmp(&a.score))
                        .then(a.ordinal.cmp(&b.ordinal))
                });
                assert_eq!(all.selected(), Some(&reference[..limit]));
            }
        }
    }

    #[test]
    fn streaming_large_synthetic_input_is_bounded_and_preserves_middle_evidence() {
        let scores = [1u32; 1024];
        let none = [false; 1024];
        let mut needed = none;
        needed[511] = true;
        let mut rank = StreamRank::new(4).unwrap();
        for i in 0..1024 {
            rank = rank.advance(&scores, if i == 500 { &needed } else { &none }).unwrap();
        }
        assert_eq!(rank.seen(), 1_048_576);
        assert_eq!(rank.required_count(), 1);
        let selected = rank.selected().unwrap();
        assert_eq!(selected.len(), 4);
        assert_eq!(selected[0].ordinal, 500 * 1024 + 511);
        assert!(selected[0].required);
        assert_eq!(rank.advance(&[1], &[]), Err(Error::Shape));
        assert_eq!(rank.advance(&[u32::MAX], &[false]), Err(Error::Range));
    }

}
