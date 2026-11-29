"""Dual-witnessed concave roofs & downward recovery for quadratic DR-submodular selection.

Entroly's Submodular Diversity Selection (SDS) scores subsets ``S subseteq {0, ..., n-1}``
under a token budget ``sum_{i in S} c_i <= B`` with pairwise redundancy penalties:

    ``F(x) = sum_{i=0}^{n-1} r_i * x_i - sum_{(i, j) in E} w_{ij} * x_i * x_j``,

where ``r_i >= 0``, ``w_{ij} >= 0``, ``c_i > 0``, and ``x in {0, 1}^n``.

Because ``partial^2 F / (partial x_i partial x_j) = -w_{ij} <= 0``, ``F`` is a
quadratic diminishing-returns (DR)-submodular polynomial, and subtractive
penalties can make ``F`` non-monotone. Universal monotone ``(1 - 1/e)`` claims
therefore do not apply.

Following Donglei Du (Oct 2026, https://arxiv.org/abs/2610.04027, Theorems 2.3
& 3.1), we instead construct an exact Boolean-tight concave roof over the
down-closed knapsack polytope ``K = {x in [0, 1]^n : c^T x <= B}``:

1. **Concave Roof & Minimax Dual Witness:**
   On ``[0, 1]^2``, ``-x_i * x_j <= min(0, 1 - x_i - x_j)``, with equality at
   all four Boolean corners ``{0, 1}^2`` (equivalent to the degree-2 rooted
   atom roof ``x_i * (1 - x_j) <= min(x_i, 1 - x_j)``). Introducing dual
   splitting multipliers ``theta_e in [0, 1]`` for each edge ``e = (i, j)``:

       ``F(x) <= H_roof(x) <= sum_{e=(i,j)} w_e * theta_e
                              + sum_{i=0}^{n-1} (r_i - sum_{e ni i} w_e * theta_e) * x_i``.

   For EVERY ``theta in [0, 1]^|E|``, maximizing the right-hand side over
   ``x in K`` is an exact ``O(n log n)`` Dantzig fractional knapsack problem
   giving a sound, independently auditable upper bound ``U(theta) >= OPT``.
   By Sion's minimax theorem, ``min_{theta in [0,1]^|E|} U(theta) == max_{x in K} H_roof(x)``.

2. **Downward Coordinate Recovery & Local Polish:**
   From the ergodic saddle-point fractional solution ``x_bar in K``, downward
   maps ``R_alpha(x_bar) = alpha * x_bar`` (``alpha in {1.0, 0.75, 0.5}``) with
   conditional-expectation rounding, singleton enumeration, and feasible 1-swap
   ascent produce an integer selection ``x_sel in {0, 1}^n cap K`` paired with
   its instance-specific optimality gap ``U(theta*) - F(x_sel) >= 0``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def _finite_nonneg(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return out


def _finite_pos(value: float, name: str) -> float:
    out = _finite_nonneg(value, name)
    if out <= 0.0:
        raise ValueError(f"{name} must be strictly positive")
    return out


def _canonicalize_edges(
    n: int,
    redundancy_edges: list[tuple[int, int, float]] | tuple[tuple[int, int, float], ...],
) -> list[tuple[int, int, float]]:
    merged: dict[tuple[int, int], float] = {}
    for u_raw, v_raw, w_raw in redundancy_edges:
        if (
            isinstance(u_raw, bool)
            or isinstance(v_raw, bool)
            or not isinstance(u_raw, int)
            or not isinstance(v_raw, int)
        ):
            raise ValueError("edge endpoints must be integers")
        if not (0 <= u_raw < n and 0 <= v_raw < n) or u_raw == v_raw:
            raise ValueError("edge endpoints must be distinct indices in [0, n)")
        w = _finite_nonneg(w_raw, "edge weight")
        if w == 0.0:
            continue
        key = (u_raw, v_raw) if u_raw < v_raw else (v_raw, u_raw)
        merged[key] = merged.get(key, 0.0) + w
    return [(i, j, merged[(i, j)]) for i, j in sorted(merged)]


@dataclass(frozen=True, slots=True)
class QuadraticRoofCertificate:
    """Auditable primal selection + dual concave-roof certificate for quadratic SDS."""

    selected_indices: tuple[int, ...]
    total_cost: float
    primal_value: float
    roof_upper_bound: float
    optimality_gap: float
    certified_ratio: float
    canonical_edges: tuple[tuple[int, int, float], ...]
    dual_thetas: tuple[float, ...]


def evaluate_quadratic_sds(
    relevances: list[float] | tuple[float, ...],
    redundancy_edges: list[tuple[int, int, float]] | tuple[tuple[int, int, float], ...],
    selected_indices: list[int] | tuple[int, ...] | set[int],
) -> float:
    """Evaluate ``F(S) = sum_{i in S} r_i - sum_{(i,j) in E : i,j in S} w_{ij}``."""
    n = len(relevances)
    rels = [_finite_nonneg(r, "relevance") for r in relevances]
    edges = _canonicalize_edges(n, redundancy_edges)
    sel = set(selected_indices)
    for idx in sel:
        if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < n):
            raise ValueError("selected index out of range")
    linear = math.fsum(rels[i] for i in sel)
    penalty = math.fsum(w for i, j, w in edges if i in sel and j in sel)
    return linear - penalty


def _solve_dantzig_fractional_knapsack(
    adjusted_profits: list[float],
    costs: list[float],
    budget: float,
) -> tuple[float, list[float]]:
    """Exact ``O(n log n)`` solver for ``max_{x in [0, 1]^n, c^T x <= B} p^T x``."""
    n = len(adjusted_profits)
    x = [0.0] * n
    if budget <= 0.0 or n == 0:
        return 0.0, x

    pos_items = [
        (adjusted_profits[i] / costs[i], i)
        for i in range(n)
        if adjusted_profits[i] > 0.0
    ]
    pos_items.sort(key=lambda pair: (-pair[0], pair[1]))

    rem = budget
    total_val = 0.0
    for _, i in pos_items:
        if rem <= 0.0:
            break
        c_i = costs[i]
        if c_i <= rem:
            x[i] = 1.0
            total_val += adjusted_profits[i]
            rem -= c_i
        else:
            frac = rem / c_i
            x[i] = frac
            total_val += adjusted_profits[i] * frac
            rem = 0.0
            break
    return total_val, x


def verify_roof_dual_certificate(
    relevances: list[float] | tuple[float, ...],
    redundancy_edges: list[tuple[int, int, float]] | tuple[tuple[int, int, float], ...],
    costs: list[float] | tuple[float, ...],
    budget: float,
    dual_thetas: list[float] | tuple[float, ...],
) -> float:
    """Independently verify dual multipliers ``theta in [0, 1]^|E|`` and return ``U(theta) >= OPT``."""
    n = len(relevances)
    if len(costs) != n:
        raise ValueError("relevances and costs must have identical length")
    rels = [_finite_nonneg(r, "relevance") for r in relevances]
    c_vec = [_finite_pos(c, "cost") for c in costs]
    b_val = _finite_nonneg(budget, "budget")
    edges = _canonicalize_edges(n, redundancy_edges)
    if len(dual_thetas) != len(edges):
        raise ValueError("dual_thetas length must match canonical non-zero edges")

    adj = list(rels)
    offset = 0.0
    for (i, j, w), th_raw in zip(edges, dual_thetas):
        th = _finite_nonneg(th_raw, "dual_theta")
        if th > 1.0:
            raise ValueError("each dual_theta must lie within [0, 1]")
        wt = w * th
        offset += wt
        adj[i] -= wt
        adj[j] -= wt

    knap_val, _ = _solve_dantzig_fractional_knapsack(adj, c_vec, b_val)
    return offset + knap_val


def _continuous_quadratic_eval(
    rels: list[float],
    edges: list[tuple[int, int, float]],
    x: list[float],
) -> float:
    lin = math.fsum(rels[i] * x[i] for i in range(len(rels)))
    quad = math.fsum(w * x[i] * x[j] for i, j, w in edges)
    return lin - quad


def _polish_integer_selection(
    rels: list[float],
    adj_list: list[list[tuple[int, float]]],
    costs: list[float],
    budget: float,
    initial_sel: set[int],
) -> set[int]:
    """Deterministic positive-margin 1-add / 1-drop / 1-swap ascent inside budget."""
    n = len(rels)
    sel = {i for i in initial_sel if costs[i] <= budget}
    used = math.fsum(costs[i] for i in sel)
    if used > budget + 1e-12:
        # Repair deterministically if needed:
        ordered = sorted(sel, key=lambda i: rels[i] / costs[i], reverse=True)
        sel.clear()
        used = 0.0
        for i in ordered:
            if used + costs[i] <= budget + 1e-12:
                sel.add(i)
                used += costs[i]

    def marginal_add(idx: int, current_set: set[int]) -> float:
        pen = math.fsum(w for nb, w in adj_list[idx] if nb in current_set)
        return rels[idx] - pen

    for _ in range(3 * n + 4):
        improved = False
        # 1. Drop any item whose removal strictly increases F(S) (negative net contribution):
        for i in sorted(sel):
            without_i = sel - {i}
            gain_remove = -marginal_add(i, without_i)
            if gain_remove > 1e-11:
                sel.remove(i)
                used -= costs[i]
                improved = True
                break
        if improved:
            continue

        # 2. Best positive-gain feasible addition (by marginal density):
        best_add = -1
        best_density = 0.0
        for i in range(n):
            if i not in sel and used + costs[i] <= budget + 1e-12:
                mg = marginal_add(i, sel)
                if mg > 1e-11:
                    dens = mg / costs[i]
                    if dens > best_density:
                        best_density = dens
                        best_add = i
        if best_add >= 0:
            sel.add(best_add)
            used += costs[best_add]
            continue

        # 3. Best feasible 1-for-1 swap:
        best_pair: tuple[int, int] | None = None
        best_delta = 1e-11
        for out_i in sorted(sel):
            base_set = sel - {out_i}
            loss_out = marginal_add(out_i, base_set)
            rem_after_out = budget - (used - costs[out_i])
            for in_j in range(n):
                if in_j not in sel and costs[in_j] <= rem_after_out + 1e-12:
                    delta = marginal_add(in_j, base_set) - loss_out
                    if delta > best_delta:
                        best_delta = delta
                        best_pair = (out_i, in_j)
        if best_pair is not None:
            out_i, in_j = best_pair
            sel.remove(out_i)
            sel.add(in_j)
            used = used - costs[out_i] + costs[in_j]
            continue
        break

    return sel


def solve_certified_quadratic_knapsack(
    relevances: list[float] | tuple[float, ...],
    redundancy_edges: list[tuple[int, int, float]] | tuple[tuple[int, int, float], ...],
    costs: list[float] | tuple[float, ...],
    budget: float,
    *,
    dual_iters: int = 80,
) -> QuadraticRoofCertificate:
    """Compute a dual-certified concave roof upper bound and downward-recovered selection."""
    n = len(relevances)
    if len(costs) != n:
        raise ValueError("relevances and costs must have identical length")
    if isinstance(dual_iters, bool) or not isinstance(dual_iters, int) or dual_iters < 1:
        raise ValueError("dual_iters must be a positive integer")
    rels = [_finite_nonneg(r, "relevance") for r in relevances]
    c_vec = [_finite_pos(c, "cost") for c in costs]
    b_val = _finite_nonneg(budget, "budget")
    edges = _canonicalize_edges(n, redundancy_edges)

    if n == 0 or b_val <= 0.0:
        return QuadraticRoofCertificate(
            selected_indices=(),
            total_cost=0.0,
            primal_value=0.0,
            roof_upper_bound=0.0,
            optimality_gap=0.0,
            certified_ratio=1.0,
            canonical_edges=tuple(edges),
            dual_thetas=tuple(0.0 for _ in edges),
        )

    adj_list: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for i, j, w in edges:
        adj_list[i].append((j, w))
        adj_list[j].append((i, w))

    # 1. Seed primal incumbent via greedy density + singleton-seeded local ascent:
    best_sel: set[int] = set()
    best_primal = 0.0
    density_order = sorted(range(n), key=lambda i: (-rels[i] / c_vec[i], i))
    for i in density_order[: min(n, 16)]:
        if c_vec[i] <= b_val:
            seeded = _polish_integer_selection(rels, adj_list, c_vec, b_val, {i})
            val_s = evaluate_quadratic_sds(rels, edges, seeded)
            if val_s > best_primal:
                best_primal = val_s
                best_sel = seeded

    greedy_seed: set[int] = set()
    used_g = 0.0
    for i in density_order:
        if used_g + c_vec[i] <= b_val:
            pen = math.fsum(w for nb, w in adj_list[i] if nb in greedy_seed)
            if rels[i] - pen > 0.0:
                greedy_seed.add(i)
                used_g += c_vec[i]
    greedy_seed = _polish_integer_selection(rels, adj_list, c_vec, b_val, greedy_seed)
    val_g = evaluate_quadratic_sds(rels, edges, greedy_seed)
    if val_g > best_primal:
        best_primal = val_g
        best_sel = greedy_seed

    # 2. Minimax dual optimization of concave roof U(theta) over theta in [0, 1]^|E|:
    m = len(edges)
    thetas = [0.0] * m
    best_thetas = list(thetas)
    best_roof = math.inf
    ergodic_x = [0.0] * n
    weight_sum = 0.0

    for step in range(1, dual_iters + 1):
        adj = list(rels)
        offset = 0.0
        for e_idx, (i, j, w) in enumerate(edges):
            wt = w * thetas[e_idx]
            offset += wt
            adj[i] -= wt
            adj[j] -= wt

        knap_val, x_frac = _solve_dantzig_fractional_knapsack(adj, c_vec, b_val)
        u_val = offset + knap_val
        if u_val < best_roof:
            best_roof = u_val
            best_thetas = list(thetas)

        step_w = float(step)
        weight_sum += step_w
        for i in range(n):
            ergodic_x[i] += step_w * x_frac[i]

        if m == 0:
            break

        # Subgradient of convex U(theta): g_e = w_e * (1 - x_i - x_j)
        grads = [w * (1.0 - x_frac[i] - x_frac[j]) for (i, j, w) in edges]
        g_norm_sq = math.fsum(g * g for g in grads)
        if g_norm_sq <= 1e-18:
            break

        # Polyak-style step targeting best_primal with diminishing safeguard:
        gap_est = max(1e-4, u_val - best_primal)
        eta = min(0.5 / math.sqrt(step), 0.85 * gap_est / g_norm_sq)
        for e_idx in range(m):
            thetas[e_idx] = max(0.0, min(1.0, thetas[e_idx] - eta * grads[e_idx]))

    x_bar = [v / max(1.0, weight_sum) for v in ergodic_x]

    # 3. Downward recovery maps R_alpha(x_bar) = alpha * x_bar (Du 2026, Theorem 2.3 & 3.1):
    for alpha in (1.0, 0.75, 0.50):
        y = [alpha * v for v in x_bar]
        # Conditional-expectation rounding ordered by fractional mass * density:
        order = sorted(
            range(n),
            key=lambda i: (-y[i] * (rels[i] / c_vec[i]), -y[i], i),
        )
        z = list(y)
        cand_set: set[int] = set()
        rem_b = b_val
        for i in order:
            if c_vec[i] > rem_b:
                z[i] = 0.0
                continue
            # Compare multilinear expectation F(z | z_i = 1) vs F(z | z_i = 0):
            # Since F is multilinear on off-diagonals, F(z | z_i=1) - F(z | z_i=0)
            # equals r_i - sum_{j != i} w_{ij} * z_j!
            marg = rels[i] - math.fsum(w * z[nb] for nb, w in adj_list[i])
            if marg > 0.0:
                z[i] = 1.0
                cand_set.add(i)
                rem_b -= c_vec[i]
            else:
                z[i] = 0.0

        polished = _polish_integer_selection(rels, adj_list, c_vec, b_val, cand_set)
        val_p = evaluate_quadratic_sds(rels, edges, polished)
        if val_p > best_primal:
            best_primal = val_p
            best_sel = polished

    # Re-verify roof upper bound via the standalone dual verifier (fail-closed honesty):
    verified_roof = verify_roof_dual_certificate(rels, edges, c_vec, b_val, best_thetas)
    # Guard tiny floating-point rounding (< 1e-12):
    if verified_roof < best_primal and best_primal - verified_roof <= 1e-11:
        verified_roof = best_primal
    gap = max(0.0, verified_roof - best_primal)
    ratio = (best_primal / verified_roof) if verified_roof > 1e-15 else 1.0

    sel_tuple = tuple(sorted(best_sel))
    tot_cost = math.fsum(c_vec[i] for i in sel_tuple)
    return QuadraticRoofCertificate(
        selected_indices=sel_tuple,
        total_cost=tot_cost,
        primal_value=best_primal,
        roof_upper_bound=verified_roof,
        optimality_gap=gap,
        certified_ratio=min(1.0, max(0.0, ratio)),
        canonical_edges=tuple(edges),
        dual_thetas=tuple(best_thetas),
    )
