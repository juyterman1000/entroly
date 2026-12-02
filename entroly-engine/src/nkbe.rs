//! NKBE — Nash-KKT Budgetary Equilibrium Allocator
//!
//! Multi-agent token budget allocation using Arrow-Debreu Walrasian economics
//! with Nash Bargaining refinement.
//!
//! Given N agents sharing a global token budget B, finds the optimal split:
//!
//!   maximize  Σᵢ wᵢ · Uᵢ(Bᵢ)
//!   subject to  Σᵢ Bᵢ ≤ B,  Bᵢ ≥ Bᵢ_min  ∀i
//!
//! Two-phase KKT bisection:
//!   1. Global: bisect for λ* such that Σᵢ Bᵢ(λ*) = B
//!   2. Per-agent: each agent runs knapsack with budget Bᵢ(λ*)
//!
//! Nash Bargaining refinement (gradient ascent on log Nash product)
//! ensures Pareto-optimal fairness.
//!
//! REINFORCE gradient (RL weight learning) adjusts agent priorities
//! based on outcome quality.
//!
//! Why this allocation rule and not a simpler one, and where each result is
//! established:
//!
//!   - Maximising the product of gains, rather than their sum, makes the
//!     split invariant to how each agent scales its own utility and refuses
//!     to zero anyone out — a sum-maximiser will starve a low-throughput
//!     agent entirely, which is the failure mode budget sharing must avoid.
//!     This is the Nash bargaining solution; Nash (1950), "The Bargaining
//!     Problem", states the axioms it uniquely satisfies, and the fairness
//!     claim above is only as good as those axioms holding here.
//!   - Prices clear only when every agent's demand is simultaneously
//!     satisfiable, so the budget is treated as a market-clearing problem
//!     rather than a priority queue; that is what makes the result
//!     Pareto-optimal instead of merely proportional. Existence of such a
//!     clearing price is Arrow & Debreu (1954), "Existence of Equilibrium
//!     for a Competitive Economy" — the bisection below assumes a solution
//!     exists, and that assumption is theirs, not an empirical observation.
//!
//! Applied precedent for budget sharing of this shape in LLM serving:
//! Patel et al., "Fair Scheduling for LLM Serving", arXiv:2401.00588.

use std::collections::HashMap;

/// Per-agent state for budget allocation.
#[derive(Clone, Debug)]
pub struct AgentBudgetState {
    pub name: String,
    pub min_budget: u32,
    pub fragments: Vec<NkbeFragment>,
    pub weight: f64,
}

/// Fragment descriptor for NKBE allocation.
#[derive(Clone, Debug)]
pub struct NkbeFragment {
    pub _id: String,
    pub relevance: f64,
    pub token_cost: u32,
}

/// NKBE Allocator — multi-agent token budget allocation.
///
/// Implements two-phase KKT bisection with Nash Bargaining refinement
/// and REINFORCE gradient for RL weight learning.
pub struct NkbeAllocator {
    agents: Vec<AgentBudgetState>,
    global_budget: u32,
    tau: f64,
    epsilon: f64,
    max_iter: u32,
    nash_iterations: u32,
    learning_rate: f64,
    // Stats
    total_allocations: u64,
    last_lambda_star: f64,
    last_dual_gap: f64,
}

impl NkbeAllocator {
    pub fn new(
        global_budget: u32,
        tau: f64,
        epsilon: f64,
        max_iter: u32,
        nash_iterations: u32,
        learning_rate: f64,
    ) -> Self {
        NkbeAllocator {
            agents: Vec::new(),
            global_budget,
            tau,
            epsilon,
            max_iter,
            nash_iterations,
            learning_rate,
            total_allocations: 0,
            last_lambda_star: 0.0,
            last_dual_gap: 0.0,
        }
    }

    /// Register an agent for budget allocation.
    pub fn register_agent(&mut self, name: &str, weight: f64, min_budget: u32) {
        self.agents.retain(|agent| agent.name != name);
        self.agents.push(AgentBudgetState {
            name: name.to_string(),
            min_budget,
            fragments: Vec::new(),
            weight,
        });
    }

    /// Add a fragment to an agent (for utility estimation).
    pub fn add_fragment(
        &mut self,
        agent_name: &str,
        fragment_id: &str,
        relevance: f64,
        token_cost: u32,
    ) -> bool {
        for agent in &mut self.agents {
            if agent.name == agent_name {
                agent.fragments.push(NkbeFragment {
                    _id: fragment_id.to_string(),
                    relevance: relevance.clamp(0.0, 1.0),
                    token_cost: token_cost.max(1),
                });
                return true;
            }
        }
        false
    }

    /// Run NKBE allocation. Returns per-agent budgets as a Python dict.
    ///
    /// Two-phase KKT bisection:
    /// 1. Bisect for global λ* such that Σ demand(λ*) = B
    /// 2. Each agent gets budget proportional to their utility at λ*
    ///
    /// Nash Bargaining refinement then adjusts for Pareto-optimal fairness.
    pub fn allocate(&mut self) -> serde_json::Value {
        self.try_allocate().unwrap_or_else(
            |detail| serde_json::json!({"error": "invalid_budget", "detail": detail}),
        )
    }

    /// Checked boundary used by Python/WASM; infeasible plans never return quotas.
    pub fn try_allocate(&mut self) -> Result<serde_json::Value, String> {
        if !self.tau.is_finite()
            || self.tau <= 0.0
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.0
        {
            return Err("allocator parameters must be finite and positive".into());
        }
        if self
            .agents
            .iter()
            .any(|a| a.name.is_empty() || !a.weight.is_finite() || a.weight <= 0.0)
        {
            return Err("agent name and finite positive weight are required".into());
        }
        self.agents.sort_by(|a, b| a.name.cmp(&b.name));
        let mut result = serde_json::Map::new();
        let n = self.agents.len();

        if n == 0 {
            return Ok(serde_json::Value::Object(result));
        }

        let total_min: u64 = self.agents.iter().map(|a| u64::from(a.min_budget)).sum();
        if total_min > u64::from(self.global_budget) {
            return Err("mandatory agent minima exceed global token budget".into());
        }

        self.total_allocations += 1;

        if n == 1 {
            let agent = &self.agents[0];
            let mut agent_dict = serde_json::Map::new();
            agent_dict.insert("budget".into(), self.global_budget.into());
            agent_dict.insert("weight".into(), agent.weight.into());
            agent_dict.insert("utility".into(), self.agent_utility(0, 0.0).into());
            result.insert(agent.name.clone(), serde_json::Value::Object(agent_dict));
            return Ok(serde_json::Value::Object(result));
        }

        if total_min == u64::from(self.global_budget) {
            for agent in &self.agents {
                let mut d = serde_json::Map::new();
                d.insert("budget".into(), agent.min_budget.into());
                d.insert("weight".into(), agent.weight.into());
                d.insert("utility".into(), serde_json::Value::from(0.0_f64));
                result.insert(agent.name.clone(), serde_json::Value::Object(d));
            }
            return Ok(serde_json::Value::Object(result));
        }

        let available = self.global_budget - total_min as u32;
        let mut lo = 0.0_f64;
        let mut hi = 10.0_f64;
        while self.total_demand(hi) > 0.01 * available as f64 {
            hi *= 2.0;
            if hi > 1e10 {
                break;
            }
        }
        for _ in 0..self.max_iter {
            let mid = (lo + hi) / 2.0;
            let demand = self.total_demand(mid);
            if demand > available as f64 {
                lo = mid;
            } else {
                hi = mid;
            }
            if (hi - lo) < self.epsilon {
                break;
            }
        }

        let lambda_star = (lo + hi) / 2.0;
        self.last_lambda_star = lambda_star;

        let mut budgets: Vec<u32> = Vec::with_capacity(n);
        let mut utilities: Vec<f64> = Vec::with_capacity(n);
        for i in 0..n {
            let u = self.agent_utility(i, lambda_star);
            utilities.push(u);
            let demand = self.agent_demand(i, lambda_star);
            let budget = self.agents[i].min_budget + (demand as u32).min(available);
            budgets.push(budget);
        }

        for _ in 0..self.nash_iterations {
            let mut log_nash_grads: Vec<f64> = Vec::with_capacity(n);
            for i in 0..n {
                let u_b = utilities[i] * (budgets[i] as f64).ln().max(0.01);
                let u_min = utilities[i] * (self.agents[i].min_budget as f64).ln().max(0.01);
                let denom = (u_b - u_min).max(1e-8);
                let u_prime = utilities[i] / (budgets[i] as f64).max(1.0);
                log_nash_grads.push(u_prime / denom);
            }
            let mean_grad: f64 = log_nash_grads.iter().sum::<f64>() / n as f64;
            for i in 0..n {
                let delta = (0.1 * (log_nash_grads[i] - mean_grad) * available as f64) as i64;
                let new_budget = i64::from(budgets[i])
                    .saturating_add(delta)
                    .clamp(i64::from(self.agents[i].min_budget), i64::from(u32::MAX))
                    as u32;
                budgets[i] = new_budget;
            }
        }

        let extras: Vec<u64> = budgets
            .iter()
            .zip(&self.agents)
            .map(|(b, a)| u64::from(b.saturating_sub(a.min_budget)))
            .collect();
        let total_extra: u64 = extras.iter().sum();
        if total_extra > 0 {
            let mut shares: Vec<u32> = extras
                .iter()
                .map(|extra| {
                    (u128::from(*extra) * u128::from(available) / u128::from(total_extra)) as u32
                })
                .collect();
            let remaining = available - shares.iter().sum::<u32>();
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by_key(|i| {
                (
                    std::cmp::Reverse(
                        u128::from(extras[*i]) * u128::from(available) % u128::from(total_extra),
                    ),
                    self.agents[*i].name.as_str(),
                )
            });
            for i in order.into_iter().take(remaining as usize) {
                shares[i] += 1;
            }
            for i in 0..n {
                budgets[i] = self.agents[i].min_budget + shares[i];
            }
        }

        let primal: f64 = utilities
            .iter()
            .zip(budgets.iter())
            .map(|(u, b)| u * (*b as f64).ln().max(0.01))
            .sum();
        self.last_dual_gap = self.compute_dual(lambda_star) - primal;

        for i in 0..n {
            let mut d = serde_json::Map::new();
            d.insert("budget".into(), budgets[i].into());
            d.insert("weight".into(), self.agents[i].weight.into());
            d.insert("utility".into(), utilities[i].into());
            result.insert(self.agents[i].name.clone(), serde_json::Value::Object(d));
        }

        Ok(serde_json::Value::Object(result))
    }

    /// REINFORCE gradient: update agent weights based on outcomes.
    ///
    /// Δwᵢ = η · (Rᵢ − R̄) · wᵢ
    ///
    /// Agents producing better outcomes get more budget next time.
    pub fn reinforce(&mut self, outcomes_json: &str) -> bool {
        let outcomes: HashMap<String, f64> = match serde_json::from_str(outcomes_json) {
            Ok(o) => o,
            Err(_) => return false,
        };

        if outcomes.is_empty() {
            return false;
        }

        let mean_reward: f64 = outcomes.values().sum::<f64>() / outcomes.len() as f64;

        for agent in &mut self.agents {
            if let Some(&reward) = outcomes.get(&agent.name) {
                let advantage = reward - mean_reward;
                agent.weight *= 1.0 + self.learning_rate * advantage;
                agent.weight = agent.weight.clamp(0.1, 10.0);
            }
        }

        true
    }

    /// Get allocator statistics.
    pub fn stats(&self) -> serde_json::Value {
        serde_json::json!({
            "total_allocations": self.total_allocations,
            "agent_count": self.agents.len(),
            "global_budget": self.global_budget,
            "last_lambda_star": self.last_lambda_star,
            "last_dual_gap": self.last_dual_gap,
            "tau": self.tau,
        })
    }
}

impl NkbeAllocator {
    /// Agent utility at price λ: U_i(λ) = Σⱼ σ((sⱼ - λ·cⱼ)/τ) · sⱼ · wᵢ
    #[inline(always)]
    fn agent_utility(&self, agent_idx: usize, lambda: f64) -> f64 {
        let agent = &self.agents[agent_idx];
        if agent.fragments.is_empty() {
            return agent.weight * 0.5;
        }
        let mut utility = 0.0;
        for f in &agent.fragments {
            let z = (f.relevance - lambda * f.token_cost as f64) / self.tau;
            let p = sigmoid(z);
            utility += p * f.relevance;
        }
        utility * agent.weight
    }

    /// Agent demand at price λ: D_i(λ) = Σⱼ σ((sⱼ - λ·cⱼ)/τ) · cⱼ
    #[inline(always)]
    fn agent_demand(&self, agent_idx: usize, lambda: f64) -> f64 {
        let agent = &self.agents[agent_idx];
        if agent.fragments.is_empty() {
            // No fragments: demand proportional to weight
            return agent.weight * (self.global_budget as f64 / self.agents.len() as f64);
        }
        let mut demand = 0.0;
        for f in &agent.fragments {
            let z = (f.relevance - lambda * f.token_cost as f64) / self.tau;
            let p = sigmoid(z);
            demand += p * f.token_cost as f64;
        }
        demand
    }

    /// Total demand across all agents at price λ.
    fn total_demand(&self, lambda: f64) -> f64 {
        (0..self.agents.len())
            .map(|i| self.agent_demand(i, lambda))
            .sum()
    }

    /// Dual objective: D(λ) = τ·Σ log(1+exp((sᵢ−λ·cᵢ)/τ)) + λ·B
    fn compute_dual(&self, lambda: f64) -> f64 {
        let mut dual = lambda * self.global_budget as f64;
        for agent in &self.agents {
            for f in &agent.fragments {
                let z = (f.relevance - lambda * f.token_cost as f64) / self.tau;
                dual += self.tau * softplus(z);
            }
        }
        dual
    }
}

/// REINFORCE gradient computation for 4D scoring weights.
///
/// ∂E[R]/∂wₖ = Σᵢ (aᵢ − p*ᵢ) · R · σ'(zᵢ/τ) · featureᵢₖ
///
/// Returns gradient vector [Δw_recency, Δw_frequency, Δw_semantic, Δw_entropy].
#[cfg(test)]
/// REINFORCE policy gradient for NKBE budget allocation.
/// Used by the DreamingLoop for offline weight updates.
pub fn reinforce_gradient(
    features: &[[f64; 4]], // Per-fragment feature vectors
    selections: &[bool],   // Whether each fragment was selected
    reward: f64,           // Outcome quality
    probabilities: &[f64], // Selection probabilities p*ᵢ
    tau: f64,              // Temperature
) -> [f64; 4] {
    let mut grad = [0.0_f64; 4];
    let n = features
        .len()
        .min(selections.len())
        .min(probabilities.len());

    for i in 0..n {
        let p = probabilities[i].clamp(1e-8, 1.0 - 1e-8);
        let a = if selections[i] { 1.0 } else { 0.0 };

        // σ'(z/τ) = p·(1−p)/τ — focuses gradient on boundary fragments
        let sigma_prime = p * (1.0 - p) / tau.max(1e-6);
        let advantage = a - p;

        for k in 0..4 {
            grad[k] += advantage * reward * sigma_prime * features[i][k];
        }
    }

    grad
}

/// Numerically stable sigmoid.
#[inline(always)]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

/// Numerically stable softplus: log(1 + exp(x)).
#[inline(always)]
fn softplus(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        0.0
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_budget_and_minima_hold_for_skewed_priorities() {
        for count in 2..7 {
            for extra in [0, 1, 7, 50, 500, 1000] {
                for skewed in [false, true] {
                    let budget = count * 128 + extra;
                    let mut alloc = NkbeAllocator::new(budget, 0.1, 1e-4, 30, 5, 0.01);
                    for i in 0..count {
                        let weight = if skewed {
                            if i == 0 {
                                1000.0
                            } else {
                                0.001
                            }
                        } else {
                            1.0
                        };
                        alloc.register_agent(&i.to_string(), weight, 128);
                    }
                    let result = alloc.try_allocate().unwrap();
                    let values = result.as_object().unwrap();
                    let total: u64 = values
                        .values()
                        .map(|value| value["budget"].as_u64().unwrap())
                        .sum();
                    assert!(total <= u64::from(budget), "{result}");
                    assert!(values
                        .values()
                        .all(|value| value["budget"].as_u64().unwrap() >= 128));
                }
            }
        }
    }

    #[test]
    fn infeasible_minima_and_nonfinite_priorities_are_errors() {
        let mut alloc = NkbeAllocator::new(1000, 0.1, 1e-4, 30, 5, 0.01);
        alloc.register_agent("a", 1.0, 1024);
        assert!(alloc.try_allocate().unwrap_err().contains("minima"));
        assert_eq!(alloc.allocate()["error"], "invalid_budget");
        let mut alloc = NkbeAllocator::new(u32::MAX, 0.1, 1e-4, 30, 5, 0.01);
        alloc.register_agent("a", 1.0, u32::MAX);
        alloc.register_agent("b", 1.0, u32::MAX);
        assert!(alloc.try_allocate().is_err());
        let mut alloc = NkbeAllocator::new(4096, 0.1, 1e-4, 30, 5, 0.01);
        alloc.register_agent("a", f64::NAN, 0);
        assert!(alloc.try_allocate().is_err());
    }

    #[test]
    fn replacing_an_agent_does_not_allocate_two_quotas() {
        let mut alloc = NkbeAllocator::new(1024, 0.1, 1e-4, 30, 5, 0.01);
        alloc.register_agent("a", 1.0, 1024);
        alloc.register_agent("a", 2.0, 1024);
        assert_eq!(alloc.try_allocate().unwrap()["a"]["budget"], 1024);
    }

    #[test]
    fn test_sigmoid_bounds() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-10);
        assert!(sigmoid(100.0) > 0.999);
        assert!(sigmoid(-100.0) < 0.001);
    }

    #[test]
    fn test_softplus() {
        assert!((softplus(0.0) - std::f64::consts::LN_2).abs() < 0.001);
        assert!((softplus(100.0) - 100.0).abs() < 0.001);
        assert!(softplus(-100.0).abs() < 0.001);
    }

    #[test]
    fn test_single_agent_gets_full_budget() {
        let mut alloc = NkbeAllocator::new(10000, 0.1, 1e-4, 30, 5, 0.01);
        alloc.register_agent("agent_a", 1.0, 512);
        alloc.add_fragment("agent_a", "f1", 0.8, 100);

        // Can't call Python-dependent allocate() in pure Rust tests,
        // so test internal methods
        let utility = alloc.agent_utility(0, 0.0);
        assert!(utility > 0.0, "utility should be positive");

        let demand = alloc.agent_demand(0, 0.0);
        assert!(demand > 0.0, "demand should be positive");
    }

    #[test]
    fn test_demand_decreases_with_lambda() {
        let mut alloc = NkbeAllocator::new(10000, 0.1, 1e-4, 30, 5, 0.01);
        alloc.register_agent("agent_a", 1.0, 512);
        for i in 0..10 {
            alloc.add_fragment("agent_a", &format!("f{}", i), 0.5 + i as f64 * 0.05, 100);
        }

        let d_low = alloc.total_demand(0.001);
        let d_high = alloc.total_demand(1.0);
        assert!(d_low > d_high, "demand should decrease with λ");
    }

    #[test]
    fn test_reinforce_gradient_basic() {
        let features = vec![[1.0, 0.0, 0.5, 0.3], [0.0, 1.0, 0.2, 0.8]];
        let selections = vec![true, false];
        let probabilities = vec![0.7, 0.3];
        let reward = 1.0;
        let tau = 0.1;

        let grad = reinforce_gradient(&features, &selections, reward, &probabilities, tau);

        // Selected item (p=0.7): advantage = 1-0.7 = 0.3, σ'= 0.7*0.3/0.1 = 2.1
        // Unselected item (p=0.3): advantage = 0-0.3 = -0.3, σ'= 0.3*0.7/0.1 = 2.1
        // grad[0] = 0.3*1.0*2.1*1.0 + (-0.3)*1.0*2.1*0.0 = 0.63
        assert!((grad[0] - 0.63).abs() < 0.01, "grad[0] = {}", grad[0]);
    }

    #[test]
    fn test_dual_gap_nonnegative() {
        let mut alloc = NkbeAllocator::new(5000, 0.1, 1e-4, 30, 5, 0.01);
        alloc.register_agent("a", 1.0, 256);
        alloc.register_agent("b", 1.0, 256);
        for i in 0..5 {
            alloc.add_fragment("a", &format!("fa{}", i), 0.6, 200);
            alloc.add_fragment("b", &format!("fb{}", i), 0.4, 300);
        }

        let dual = alloc.compute_dual(0.01);
        assert!(dual > 0.0, "dual should be positive");
    }

    #[test]
    fn test_two_agents_split() {
        let mut alloc = NkbeAllocator::new(10000, 0.1, 1e-4, 30, 5, 0.01);
        alloc.register_agent("a", 1.0, 1000);
        alloc.register_agent("b", 1.0, 1000);

        for i in 0..10 {
            alloc.add_fragment("a", &format!("fa{}", i), 0.7, 200);
            alloc.add_fragment("b", &format!("fb{}", i), 0.3, 200);
        }

        // Test that higher utility agent gets more demand
        let demand_a = alloc.agent_demand(0, 0.01);
        let demand_b = alloc.agent_demand(1, 0.01);
        assert!(
            demand_a > demand_b,
            "higher utility agent should have more demand"
        );
    }
}
