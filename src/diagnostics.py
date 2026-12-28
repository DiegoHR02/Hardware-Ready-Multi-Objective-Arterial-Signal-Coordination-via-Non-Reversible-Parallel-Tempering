"""MCMC Convergence Diagnostics, Macroscopic GEH Validation, and Statistical Tests.

Implements Sections 1, 2.4, and 4 of the MEX-281 corridor benchmark:
- GEH macroscopic calibration statistic (FHWA-HRT-04-040: < 5 per station, < 4 global).
- Split-Rhat (classical and Vehtari et al. 2021 rank-normalized bulk + folded).
- Circular Split-Rhat on S^1 via harmonic projections (cos 2*pi*phi_tilde, sin 2*pi*phi_tilde),
  never on raw wrapped angles.
- Multi-chain Bulk-ESS via Geyer's initial positive/monotone sequence.
- Non-reversible PT-DEO round-trip counter and Syed et al. (2021) global
  communication barrier Lambda.
- Paired non-parametric omnibus Friedman test and post-hoc Wilcoxon signed-rank
  tests with exact Holm-Bonferroni multiplicity correction.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats


# =============================================================================
# 1. Macroscopic GEH Statistic (FHWA-HRT-04-040)
# =============================================================================


def compute_geh(modeled: float, observed: float) -> float:
    """Compute the GEH statistic matching sumolib.statistics.geh(m, c):

        GEH = sqrt(2 * (M - C)^2 / (M + C))

    Returns 0.0 when both modeled and observed flows are 0.
    """
    m = float(modeled)
    c = float(observed)
    if m < 0.0 or c < 0.0:
        raise ValueError(f"GEH requires non-negative flows, got modeled={m}, observed={c}")
    denom = m + c
    if denom == 0.0:
        return 0.0
    return math.sqrt(2.0 * (m - c) ** 2 / denom)


def evaluate_geh_report(
    station_flows: Mapping[str, tuple[float, float]],
    station_max: float = 5.0,
    global_max: float = 4.0,
) -> dict[str, Any]:
    """Evaluate per-station and global GEH against FHWA-HRT-04-040 thresholds.

    Parameters
    ----------
    station_flows:
        Mapping `station_id -> (modeled_veh_h, observed_veh_h)`.
    station_max:
        Maximum acceptable GEH at any individual station (default 5.0).
    global_max:
        Maximum acceptable global GEH across the corridor (default 4.0).
    """
    if not station_flows:
        raise ValueError("station_flows cannot be empty")

    per_station: dict[str, dict[str, Any]] = {}
    geh_values: list[float] = []
    total_modeled = 0.0
    total_observed = 0.0

    for station_id, (m_flow, c_flow) in station_flows.items():
        geh = compute_geh(m_flow, c_flow)
        geh_values.append(geh)
        total_modeled += float(m_flow)
        total_observed += float(c_flow)
        per_station[station_id] = {
            "modeled_veh_h": float(m_flow),
            "observed_veh_h": float(c_flow),
            "abs_error_veh_h": float(m_flow - c_flow),
            "rel_error_pct": (
                100.0 * (float(m_flow) - float(c_flow)) / float(c_flow)
                if float(c_flow) > 0.0
                else 0.0
            ),
            "geh": float(geh),
            "passed": bool(geh < station_max),
        }

    mean_station_geh = float(np.mean(geh_values))
    max_station_geh = float(np.max(geh_values))
    aggregate_geh = compute_geh(total_modeled, total_observed)

    all_stations_pass = all(entry["passed"] for entry in per_station.values())
    global_pass = bool(mean_station_geh < global_max and aggregate_geh < global_max)

    return {
        "stations": per_station,
        "mean_station_geh": mean_station_geh,
        "max_station_geh": max_station_geh,
        "aggregate_geh": aggregate_geh,
        "total_modeled_veh_h": total_modeled,
        "total_observed_veh_h": total_observed,
        "thresholds": {
            "station_max": float(station_max),
            "global_max": float(global_max),
        },
        "passed_stations": bool(all_stations_pass),
        "passed_global": bool(global_pass),
        "passed": bool(all_stations_pass and global_pass),
    }


# =============================================================================
# 2. Split-Rhat (Scalar & Circular on S^1) and Multi-Chain Bulk-ESS
# =============================================================================


def _prepare_split_chains(chains: np.ndarray) -> np.ndarray:
    """Validate (C, N) array and split each chain into two equal halves -> (2C, N//2)."""
    arr = np.asarray(chains, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (n_chains, n_draws), got shape {arr.shape}")
    n_chains, n_draws = arr.shape
    if n_chains < 2:
        raise ValueError(f"Split-Rhat / multi-chain ESS requires >= 2 chains, got {n_chains}")
    if n_draws < 4:
        raise ValueError(f"Split-Rhat / multi-chain ESS requires >= 4 draws, got {n_draws}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Chains contain NaN or Inf values")

    half = n_draws // 2
    first_half = arr[:, :half]
    second_half = arr[:, n_draws - half :]
    return np.vstack([first_half, second_half])


def _rank_normalize(split_chains: np.ndarray) -> np.ndarray:
    """Blom rank-normalization to normal scores (Vehtari et al. 2021, Eq. 14)."""
    flat = split_chains.ravel()
    s_total = flat.size
    ranks = stats.rankdata(flat, method="average")
    u = (ranks - 0.375) / (s_total + 0.25)
    z = stats.norm.ppf(u)
    return z.reshape(split_chains.shape)


def _split_rhat_core(split_chains: np.ndarray) -> float:
    """Classical Gelman-Rubin R-hat computed on already-split (m, n) chains."""
    m, n = split_chains.shape
    chain_means = np.mean(split_chains, axis=1)
    chain_vars = np.var(split_chains, axis=1, ddof=1)

    w = float(np.mean(chain_vars))
    b = float(n * np.var(chain_means, ddof=1))

    if w == 0.0:
        return 1.0 if b == 0.0 else float("inf")

    var_hat_plus = ((n - 1.0) / n) * w + (1.0 / n) * b
    return math.sqrt(max(var_hat_plus / w, 1.0))


def split_rhat_scalar(
    chains: Sequence[Sequence[float]] | np.ndarray,
    rank_normalize: bool = True,
) -> float:
    """Compute Split-Rhat across C >= 2 independent chains of shape (C, N).

    When `rank_normalize=True` (default, Vehtari et al. 2021), returns
    max(bulk_rhat, folded_rhat) computed on rank-normalized normal scores.
    When `rank_normalize=False`, computes classical Gelman-Rubin Split-Rhat.
    """
    split_arr = _prepare_split_chains(np.asarray(chains, dtype=np.float64))

    # Handle exact constant arrays cleanly
    if np.all(split_arr == split_arr[0, 0]):
        return 1.0

    # If every half-chain is internally constant at differing values, return inf
    if float(np.mean(np.var(split_arr, axis=1, ddof=1))) == 0.0:
        return float("inf")

    if not rank_normalize:
        return _split_rhat_core(split_arr)

    z_bulk = _rank_normalize(split_arr)
    rhat_bulk = _split_rhat_core(z_bulk)

    median_val = float(np.median(split_arr))
    folded = np.abs(split_arr - median_val)
    if np.all(folded == folded[0, 0]):
        rhat_folded = 1.0
    else:
        z_folded = _rank_normalize(folded)
        rhat_folded = _split_rhat_core(z_folded)

    return float(max(rhat_bulk, rhat_folded))


def split_rhat_circular(
    phi_tilde_chains: Sequence[Sequence[float]] | np.ndarray,
    rank_normalize: bool = True,
) -> dict[str, float]:
    """Compute circular Split-Rhat on S^1 ~= [0, 1) via harmonic projections.

    Maps each wrapped normalized offset phi_tilde in [0, 1) to the unit circle:
        x = cos(2 * pi * phi_tilde),   y = sin(2 * pi * phi_tilde)
    and computes Split-Rhat on both projections independently (never on the
    discontinuous raw angle).
    """
    arr = np.asarray(phi_tilde_chains, dtype=np.float64)
    # Validate shape & finiteness via _prepare_split_chains
    _prepare_split_chains(arr)

    theta = 2.0 * math.pi * np.mod(arr, 1.0)
    cos_chains = np.cos(theta)
    sin_chains = np.sin(theta)

    rhat_cos = split_rhat_scalar(cos_chains, rank_normalize=rank_normalize)
    rhat_sin = split_rhat_scalar(sin_chains, rank_normalize=rank_normalize)

    mean_cos = float(np.mean(cos_chains))
    mean_sin = float(np.mean(sin_chains))
    resultant = float(math.hypot(mean_cos, mean_sin))
    circ_mean_phi = float((math.atan2(mean_sin, mean_cos) / (2.0 * math.pi)) % 1.0)

    return {
        "rhat_cos": float(rhat_cos),
        "rhat_sin": float(rhat_sin),
        "rhat_max": float(max(rhat_cos, rhat_sin)),
        "circular_mean_phi": circ_mean_phi,
        "resultant_length": resultant,
    }


def _autocovariance_fft(chain: np.ndarray) -> np.ndarray:
    """Compute biased autocovariance sequence s_t (t = 0..n-1) via FFT (Vehtari 2021)."""
    n = chain.size
    centered = chain - np.mean(chain)
    n_fft = 1 << (2 * n - 1).bit_length()
    fft_vals = np.fft.rfft(centered, n=n_fft)
    acov = np.fft.irfft(fft_vals * np.conjugate(fft_vals), n=n_fft)[:n]
    # Divide by n (biased estimator, standard in Stan/ArviZ for positive-definiteness)
    return acov / float(n)


def bulk_ess(chains: Sequence[Sequence[float]] | np.ndarray) -> float:
    """Compute multi-chain Bulk-ESS (Vehtari et al. 2021) using Geyer's IPS/IMS."""
    split_arr = _prepare_split_chains(np.asarray(chains, dtype=np.float64))
    m, n = split_arr.shape

    if np.all(split_arr == split_arr[0, 0]):
        return float("nan")

    z = _rank_normalize(split_arr)
    chain_means = np.mean(z, axis=1)
    chain_vars = np.var(z, axis=1, ddof=1)
    w = float(np.mean(chain_vars))
    b = float(n * np.var(chain_means, ddof=1))

    if w <= 0.0:
        return 0.0

    var_hat_plus = ((n - 1.0) / n) * w + (1.0 / n) * b
    if var_hat_plus <= 0.0:
        return 0.0

    # Average biased autocovariance across split chains (rescaled by n/(n-1) to match W)
    acovs = np.mean(
        np.vstack([_autocovariance_fft(z[j]) for j in range(m)]),
        axis=0,
    )
    # Match unbiased lag-0 scale W = (n/(n-1)) * acovs[0]
    acovs_scaled = acovs * (n / (n - 1.0))

    # Multi-chain autocorrelation estimator: rho_hat_t = 1 - (W - mean_acov_t) / var_hat_plus
    rho_hat = 1.0 - (w - acovs_scaled) / var_hat_plus
    rho_hat[0] = 1.0

    # Geyer's initial positive sequence + initial monotone sequence
    max_pairs = n // 2
    pair_sums: list[float] = []
    for k in range(max_pairs):
        p_k = float(rho_hat[2 * k] + rho_hat[2 * k + 1])
        if p_k <= 0.0:
            break
        pair_sums.append(p_k)

    if not pair_sums:
        tau = 1.0
    else:
        # Enforce monotone non-increasing sequence (Geyer IMS)
        for k in range(1, len(pair_sums)):
            if pair_sums[k] > pair_sums[k - 1]:
                pair_sums[k] = pair_sums[k - 1]
        # Vehtari et al. (2021) Eq. (11) with final-pair adjustment
        tau = -1.0 + 2.0 * sum(pair_sums) - pair_sums[-1]
        tau = max(tau, 1.0 / math.log10(max(m * n, 10)))

    ess_val = (m * n) / tau
    return float(min(ess_val, m * n * math.log10(max(m * n, 10))))


# =============================================================================
# 3. PT-DEO Round-Trips and Global Communication Barrier (Syed et al. 2021)
# =============================================================================


def count_round_trips(
    walker_temp_history: Sequence[Sequence[int]] | np.ndarray,
    n_replicas: int,
) -> dict[str, Any]:
    """Count exact replica round-trips beta_1 <-> beta_M from walker trajectories.

    Parameters
    ----------
    walker_temp_history:
        2D integer array of shape (T, M), where entry (t, w) is the temperature
        index m in {0, ..., M-1} occupied by walker w at sweep t (0 = hottest
        beta_1, M-1 = coldest beta_M).
    n_replicas:
        Number of temperature levels M >= 2.
    """
    if n_replicas < 2:
        raise ValueError(f"n_replicas must be >= 2, got {n_replicas}")
    hist = np.asarray(walker_temp_history, dtype=np.int64)
    if hist.ndim != 2 or hist.shape[1] != n_replicas:
        raise ValueError(
            f"Expected shape (T, {n_replicas}), got {hist.shape}"
        )
    if hist.shape[0] == 0:
        return {
            "total_round_trips": 0,
            "per_walker_round_trips": [0] * n_replicas,
            "round_trip_rate": 0.0,
            "mean_round_trips_per_walker": 0.0,
        }

    low_end = 0
    high_end = n_replicas - 1
    n_steps = hist.shape[0]
    per_walker = [0] * n_replicas

    for w in range(n_replicas):
        start_end: int | None = None
        visited_opposite = False
        for t in range(n_steps):
            pos = int(hist[t, w])
            if pos != low_end and pos != high_end:
                continue
            if start_end is None:
                start_end = pos
            elif pos != start_end:
                visited_opposite = True
            elif visited_opposite:
                per_walker[w] += 1
                visited_opposite = False

    total_rt = int(sum(per_walker))
    return {
        "total_round_trips": total_rt,
        "per_walker_round_trips": per_walker,
        "round_trip_rate": float(total_rt / max(1, n_steps)),
        "mean_round_trips_per_walker": float(total_rt / n_replicas),
    }


def communication_barrier(swap_accept_rates: Sequence[float] | np.ndarray) -> dict[str, float]:
    """Compute Syed et al. (2021) global communication barrier Lambda and NRPT bound.

        Lambda = sum_{m=1}^{M-1} (1 - alpha_bar_{m, m+1})
        tau_bar_NRPT = 1 / (2 + 2 * Lambda)
    """
    rates = np.asarray(swap_accept_rates, dtype=np.float64)
    if rates.ndim != 1 or rates.size == 0:
        raise ValueError("swap_accept_rates must be a non-empty 1D array")
    if np.any(rates < 0.0) or np.any(rates > 1.0):
        raise ValueError("Swap acceptance rates must lie in [0, 1]")

    lam = float(np.sum(1.0 - rates))
    tau_nrpt = 1.0 / (2.0 + 2.0 * lam)
    return {
        "global_communication_barrier": lam,
        "theoretical_nrpt_round_trip_rate": float(tau_nrpt),
        "min_swap_accept": float(np.min(rates)),
        "mean_swap_accept": float(np.mean(rates)),
        "max_swap_accept": float(np.max(rates)),
    }


def diagnose_pt_deo_runs(
    energy_chains: np.ndarray,
    cycle_chains: np.ndarray,
    phi_tilde_chains: np.ndarray,
    split_chains: Sequence[np.ndarray],
    rhat_threshold: float = 1.05,
    rank_normalize: bool = True,
) -> dict[str, Any]:
    """Aggregate Split-Rhat and Bulk-ESS diagnostics over C_ind >= 2 cold chains.

    Parameters
    ----------
    energy_chains:
        Shape (C_ind, T) of cold-replica Hamiltonian H(q).
    cycle_chains:
        Shape (C_ind, T) of cold-replica common cycle C.
    phi_tilde_chains:
        Shape (C_ind, T, N) of cold-replica normalized offsets (index 0 gauge-fixed).
    split_chains:
        Sequence of length N where entry i has shape (C_ind, T, P_i).
    """
    rhat_h = split_rhat_scalar(energy_chains, rank_normalize=rank_normalize)
    ess_h = bulk_ess(energy_chains)
    rhat_c = split_rhat_scalar(cycle_chains, rank_normalize=rank_normalize)
    ess_c = bulk_ess(cycle_chains)

    phi_arr = np.asarray(phi_tilde_chains, dtype=np.float64)
    if phi_arr.ndim != 3:
        raise ValueError(f"Expected phi_tilde_chains shape (C, T, N), got {phi_arr.shape}")
    n_inters = phi_arr.shape[2]

    phi_diags: dict[str, dict[str, float]] = {}
    max_phi_rhat = 1.0
    for i in range(1, n_inters):
        diag = split_rhat_circular(phi_arr[:, :, i], rank_normalize=rank_normalize)
        phi_diags[f"tls_{i}"] = diag
        max_phi_rhat = max(max_phi_rhat, diag["rhat_max"])

    split_diags: dict[str, list[float]] = {}
    max_split_rhat = 1.0
    for i, s_arr in enumerate(split_chains):
        s_np = np.asarray(s_arr, dtype=np.float64)
        if s_np.ndim != 3:
            raise ValueError(f"Expected split_chains[{i}] shape (C, T, P_i), got {s_np.shape}")
        phase_rhats = [
            split_rhat_scalar(s_np[:, :, p], rank_normalize=rank_normalize)
            for p in range(s_np.shape[2])
        ]
        split_diags[f"tls_{i}"] = phase_rhats
        max_split_rhat = max(max_split_rhat, max(phase_rhats))

    max_overall_rhat = max(rhat_h, rhat_c, max_phi_rhat, max_split_rhat)
    converged = bool(max_overall_rhat < rhat_threshold)

    return {
        "rhat_H": float(rhat_h),
        "bulk_ess_H": float(ess_h),
        "rhat_cycle": float(rhat_c),
        "bulk_ess_cycle": float(ess_c),
        "phi_circular": phi_diags,
        "max_rhat_phi_circular": float(max_phi_rhat),
        "splits_rhat": split_diags,
        "max_rhat_splits": float(max_split_rhat),
        "max_overall_rhat": float(max_overall_rhat),
        "rhat_threshold": float(rhat_threshold),
        "converged": converged,
    }


# =============================================================================
# 4. Paired Non-Parametric Statistical Testing (Friedman + Wilcoxon-Holm)
# =============================================================================


def holm_bonferroni(p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Apply exact step-down Holm-Bonferroni multiplicity correction to p-values."""
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1 or p.size == 0:
        raise ValueError("p_values must be a non-empty 1D sequence")
    if np.any(~np.isfinite(p)) or np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError(f"p_values must lie in [0, 1], got {p}")

    k = p.size
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]

    adjusted_sorted = np.empty(k, dtype=np.float64)
    running_max = 0.0
    for idx in range(k):
        val = (k - idx) * float(sorted_p[idx])
        running_max = max(running_max, val)
        adjusted_sorted[idx] = min(1.0, running_max)

    adjusted = np.empty(k, dtype=np.float64)
    adjusted[order] = adjusted_sorted
    return adjusted


def _safe_wilcoxon(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Paired two-sided Wilcoxon signed-rank test + rank-biserial effect size."""
    diff = x - y
    nonzero = diff[diff != 0.0]
    if nonzero.size == 0:
        return 0.0, 1.0, 0.0

    res = stats.wilcoxon(x, y, alternative="two-sided", zero_method="wilcox")
    stat_val = float(res.statistic)
    p_val = float(res.pvalue)

    # Rank-biserial correlation r = (W+ - W-) / (W+ + W-)
    ranks = stats.rankdata(np.abs(nonzero))
    w_pos = float(np.sum(ranks[nonzero > 0.0]))
    w_neg = float(np.sum(ranks[nonzero < 0.0]))
    total_w = w_pos + w_neg
    r_rb = (w_pos - w_neg) / total_w if total_w > 0.0 else 0.0
    return stat_val, p_val, float(r_rb)


def friedman_wilcoxon_holm(
    metric_by_controller: Mapping[str, Sequence[float] | np.ndarray],
    reference_controllers: Sequence[str] = ("Field", "Webster-Coordinated"),
    alpha: float = 0.05,
    all_pairs: bool = False,
) -> dict[str, Any]:
    """Run paired Friedman omnibus test and Holm-corrected Wilcoxon post-hoc tests.

    Parameters
    ----------
    metric_by_controller:
        Mapping `controller_name -> paired 1D array of length K` (e.g. K=30 seeds).
    reference_controllers:
        Reference controllers against which every other controller is compared
        (ignored if `all_pairs=True`, which tests all C(M, 2) pairs).
    alpha:
        Family-wise error rate threshold (default 0.05).
    all_pairs:
        If True, compare all unique controller pairs; otherwise compare every
        controller against each present reference controller.
    """
    if len(metric_by_controller) < 2:
        raise ValueError("At least 2 controllers are required for paired comparison")

    names = list(metric_by_controller.keys())
    arrays = {name: np.asarray(metric_by_controller[name], dtype=np.float64) for name in names}
    lengths = {arr.size for arr in arrays.values()}
    if len(lengths) != 1:
        raise ValueError(f"All controllers must share equal paired length, got {lengths}")
    n_seeds = next(iter(lengths))
    if n_seeds < 2:
        raise ValueError(f"Need >= 2 paired observations, got {n_seeds}")

    # Descriptive summaries (median, IQR, mean, std, % change vs references)
    summary: dict[str, dict[str, Any]] = {}
    for name in names:
        arr = arrays[name]
        q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
        entry: dict[str, Any] = {
            "n": int(n_seeds),
            "median": float(med),
            "q25": float(q25),
            "q75": float(q75),
            "iqr": float(q75 - q25),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)),
            "pct_change_vs": {},
        }
        for ref in reference_controllers:
            if ref in arrays:
                ref_med = float(np.median(arrays[ref]))
                pct = (
                    100.0 * (float(med) - ref_med) / ref_med
                    if abs(ref_med) > 0.0
                    else 0.0
                )
                entry["pct_change_vs"][ref] = float(pct)
        summary[name] = entry

    # Omnibus Friedman test (requires >= 3 groups; fallback note for 2 groups)
    if len(names) >= 3:
        # Handle identical columns gracefully
        stacked = np.vstack([arrays[name] for name in names])
        if np.all(np.ptp(stacked, axis=0) == 0.0):
            friedman_stat, friedman_p = 0.0, 1.0
        else:
            f_res = stats.friedmanchisquare(*[arrays[name] for name in names])
            friedman_stat = float(f_res.statistic)
            friedman_p = float(f_res.pvalue)
    else:
        friedman_stat, friedman_p = float("nan"), float("nan")

    # Select pairwise comparisons
    pairs: list[tuple[str, str]] = []
    if all_pairs:
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                pairs.append((names[i], names[j]))
    else:
        seen: set[tuple[str, str]] = set()
        for ref in reference_controllers:
            if ref not in arrays:
                continue
            for ctrl in names:
                if ctrl == ref:
                    continue
                key = (ctrl, ref)
                if key not in seen:
                    seen.add(key)
                    pairs.append(key)

    pairwise_records: list[dict[str, Any]] = []
    if pairs:
        raw_ps: list[float] = []
        for ctrl, ref in pairs:
            stat_val, p_val, r_rb = _safe_wilcoxon(arrays[ctrl], arrays[ref])
            med_ctrl = float(np.median(arrays[ctrl]))
            med_ref = float(np.median(arrays[ref]))
            pct_diff = (
                100.0 * (med_ctrl - med_ref) / med_ref if abs(med_ref) > 0.0 else 0.0
            )
            raw_ps.append(p_val)
            pairwise_records.append(
                {
                    "controller": ctrl,
                    "reference": ref,
                    "wilcoxon_stat": float(stat_val),
                    "p_raw": float(p_val),
                    "rank_biserial_r": float(r_rb),
                    "median_diff": float(med_ctrl - med_ref),
                    "pct_change_median": float(pct_diff),
                }
            )
        adj_ps = holm_bonferroni(raw_ps)
        for rec, p_adj in zip(pairwise_records, adj_ps):
            rec["p_holm"] = float(p_adj)
            rec["significant"] = bool(p_adj < alpha)

    return {
        "n_seeds": int(n_seeds),
        "alpha": float(alpha),
        "friedman": {
            "statistic": friedman_stat,
            "p_value": friedman_p,
            "significant": bool(math.isfinite(friedman_p) and friedman_p < alpha),
        },
        "summary": summary,
        "pairwise": pairwise_records,
    }
