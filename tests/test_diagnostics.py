"""Unit tests for src/diagnostics.py and specular reflection primitives.

Verifies:
1. Specular reflection operator R_{[a,b]} exactness (single & multi-bounce).
2. GEH macroscopic calibration formula and FHWA-HRT-04-040 report thresholds.
3. Scalar Split-Rhat (converged, shifted, non-stationary trend, constant).
4. Circular Split-Rhat on S^1 via harmonic projections (cos 2pi*phi, sin 2pi*phi),
   including wrap-around across the 0/1 boundary and opposite-phase detection.
5. Multi-chain Bulk-ESS (i.i.d. vs strongly autocorrelated AR(1)).
6. PT-DEO round-trip counting and Syed et al. (2021) communication barrier Lambda.
7. Paired Friedman + Wilcoxon signed-rank with exact Holm-Bonferroni correction.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.diagnostics import (
    bulk_ess,
    communication_barrier,
    compute_geh,
    count_round_trips,
    diagnose_pt_deo_runs,
    evaluate_geh_report,
    friedman_wilcoxon_holm,
    holm_bonferroni,
    split_rhat_circular,
    split_rhat_scalar,
)
from src.signal_operator import reflect_interval, wrap_unit_torus


# =============================================================================
# 1. Specular Reflection R_{[a,b]}
# =============================================================================


def test_reflect_interval_exact_single_and_multi_bounce() -> None:
    # Interior points are fixed points
    assert reflect_interval(75.0, 60.0, 120.0) == pytest.approx(75.0)
    assert reflect_interval(60.0, 60.0, 120.0) == pytest.approx(60.0)
    assert reflect_interval(120.0, 60.0, 120.0) == pytest.approx(120.0)

    # Single mirror bounce above high and below low
    assert reflect_interval(125.0, 60.0, 120.0) == pytest.approx(115.0)
    assert reflect_interval(52.5, 60.0, 120.0) == pytest.approx(67.5)

    # Double bounce: 120 + 60 + 10 = 190 -> bounces off 120 to 60, then to 70
    assert reflect_interval(190.0, 60.0, 120.0) == pytest.approx(70.0)
    # Below low by full span + 10: 60 - 70 = -10 -> bounces off 60 to 120, then to 110
    assert reflect_interval(-10.0, 60.0, 120.0) == pytest.approx(110.0)

    # Degenerate zero-width interval
    assert reflect_interval(99.0, 0.0, 0.0) == pytest.approx(0.0)

    # Vectorized reflection stays inside [low, high]
    vals = np.linspace(-500.0, 500.0, 1001)
    ref = reflect_interval(vals, 60.0, 120.0)
    assert np.all(ref >= 60.0) and np.all(ref <= 120.0)

    with pytest.raises(ValueError):
        reflect_interval(10.0, 20.0, 10.0)


# =============================================================================
# 2. GEH Macroscopic Statistic
# =============================================================================


def test_geh_exact_values_and_fhwa_report() -> None:
    assert compute_geh(1773.0, 1773.0) == pytest.approx(0.0)
    assert compute_geh(0.0, 0.0) == pytest.approx(0.0)

    # Exact formula check: sqrt(2 * (1850 - 1773)^2 / (1850 + 1773))
    expected = math.sqrt(2.0 * (77.0 ** 2) / 3623.0)
    assert compute_geh(1850.0, 1773.0) == pytest.approx(expected, rel=1e-12)
    # Symmetry in (M, C)
    assert compute_geh(1773.0, 1850.0) == pytest.approx(expected, rel=1e-12)

    with pytest.raises(ValueError):
        compute_geh(-1.0, 100.0)

    # Passing report (< 5 per station, < 4 global)
    report_ok = evaluate_geh_report(
        {
            "MEX-281-Canek-P1": (1810.0, 1773.0),
            "MEX-281-Canek-P2": (1745.0, 1773.0),
            "MEX-281-Ucu": (1790.0, 1773.0),
        }
    )
    assert report_ok["passed"] is True
    assert report_ok["max_station_geh"] < 5.0
    assert report_ok["aggregate_geh"] < 4.0

    # Failing station report (GEH > 5)
    report_fail = evaluate_geh_report(
        {
            "MEX-281-Canek-P1": (2100.0, 1773.0),
            "MEX-281-Canek-P2": (1773.0, 1773.0),
            "MEX-281-Ucu": (1773.0, 1773.0),
        }
    )
    assert report_fail["passed"] is False
    assert report_fail["stations"]["MEX-281-Canek-P1"]["passed"] is False


# =============================================================================
# 3. Scalar Split-Rhat & Bulk-ESS
# =============================================================================


def test_split_rhat_scalar_converged_vs_nonconverged() -> None:
    rng = np.random.default_rng(101)
    # Well-mixed i.i.d. chains
    good = rng.normal(0.0, 1.0, size=(4, 2000))
    assert split_rhat_scalar(good, rank_normalize=True) < 1.02
    assert split_rhat_scalar(good, rank_normalize=False) < 1.02

    # Shifted chains (stuck in different modes)
    shifted = np.vstack([rng.normal(0.0, 1.0, 1000), rng.normal(3.0, 1.0, 1000)])
    assert split_rhat_scalar(shifted, rank_normalize=True) > 1.5
    assert split_rhat_scalar(shifted, rank_normalize=False) > 1.5

    # Identical drifting trend (only split-Rhat catches non-stationarity!)
    t = np.linspace(0.0, 6.0, 1000)
    drifting = np.vstack([t + rng.normal(0, 0.3, 1000), t + rng.normal(0, 0.3, 1000)])
    assert split_rhat_scalar(drifting, rank_normalize=True) > 1.5

    # Constant chains
    const = np.ones((2, 100))
    assert split_rhat_scalar(const) == 1.0

    # Distinct constant chains -> inf
    stuck_diff = np.vstack([np.zeros(100), np.ones(100)])
    assert math.isinf(split_rhat_scalar(stuck_diff))


def test_bulk_ess_distinguishes_iid_and_correlated_chains() -> None:
    rng = np.random.default_rng(202)
    iid = rng.normal(0.0, 1.0, size=(2, 2000))
    ess_iid = bulk_ess(iid)
    assert 3000.0 < ess_iid <= 5000.0

    # AR(1) with rho = 0.9 => theoretical ESS ~ 4000 * (1 - 0.9)/(1 + 0.9) ~ 210
    rho = 0.9
    sigma_eps = math.sqrt(1.0 - rho ** 2)
    ar1 = np.zeros((2, 2000))
    for c in range(2):
        for t in range(1, 2000):
            ar1[c, t] = rho * ar1[c, t - 1] + sigma_eps * rng.normal()
    ess_ar1 = bulk_ess(ar1)
    assert 80.0 < ess_ar1 < 450.0
    assert ess_ar1 < 0.15 * ess_iid


# =============================================================================
# 4. Circular Split-Rhat on S^1
# =============================================================================


def test_circular_split_rhat_handles_seam_wraparound_and_detects_phase_split() -> None:
    rng = np.random.default_rng(303)

    # Case A: Converged distribution straddling the 0 == 1 wrap-around seam!
    # Values jump freely between ~0.97 and ~0.03.
    seam_chains = wrap_unit_torus(rng.normal(0.0, 0.03, size=(3, 2000)))
    res_seam = split_rhat_circular(seam_chains)
    assert res_seam["rhat_max"] < 1.02
    assert res_seam["resultant_length"] > 0.95
    # Circular mean must be close to 0 (mod 1)
    dist_to_zero = min(res_seam["circular_mean_phi"], 1.0 - res_seam["circular_mean_phi"])
    assert dist_to_zero < 0.01

    # Case B: Two chains stuck at opposite phases (0.0 vs 0.5) -> cosine separates
    opp_cos = np.vstack([
        wrap_unit_torus(rng.normal(0.0, 0.02, 1000)),
        wrap_unit_torus(rng.normal(0.5, 0.02, 1000)),
    ])
    res_opp_cos = split_rhat_circular(opp_cos)
    assert res_opp_cos["rhat_cos"] > 1.5
    assert res_opp_cos["rhat_max"] > 1.5

    # Case C: Two chains at 0.25 vs 0.75 -> identical cosine (~0), sine MUST catch it!
    opp_sin = np.vstack([
        wrap_unit_torus(rng.normal(0.25, 0.02, 1000)),
        wrap_unit_torus(rng.normal(0.75, 0.02, 1000)),
    ])
    res_opp_sin = split_rhat_circular(opp_sin)
    assert res_opp_sin["rhat_sin"] > 1.5
    assert res_opp_sin["rhat_max"] > 1.5


# =============================================================================
# 5. PT-DEO Round-Trips, Communication Barrier & Full Diagnostic Aggregator
# =============================================================================


def test_round_trips_and_communication_barrier() -> None:
    # M = 3 replicas:
    # Walker 0: 0 -> 1 -> 2 -> 1 -> 0 -> 1 -> 2 -> 1 -> 0  (2 complete round trips)
    # Walker 1: 1 -> 2 -> 1 -> 0 -> 1 -> 2 -> 1 -> 2 -> 1  (1 complete round trip: 2->0->2)
    # Walker 2: 2 -> 0 -> 0 -> 0 -> 1 -> 1 -> 1 -> 1 -> 2  (1 complete round trip: 2->0->2)
    hist = np.array(
        [
            [0, 1, 2],
            [1, 2, 0],
            [2, 1, 0],
            [1, 0, 0],
            [0, 1, 1],
            [1, 2, 1],
            [2, 1, 1],
            [1, 2, 1],
            [0, 1, 2],
        ],
        dtype=np.int64,
    )
    rt = count_round_trips(hist, n_replicas=3)
    assert rt["per_walker_round_trips"] == [2, 1, 1]
    assert rt["total_round_trips"] == 4
    assert rt["round_trip_rate"] == pytest.approx(4.0 / 9.0)

    # Syed et al. (2021) communication barrier Lambda
    rates = [0.35, 0.40, 0.30, 0.45]
    cb = communication_barrier(rates)
    expected_lam = sum(1.0 - r for r in rates)
    assert cb["global_communication_barrier"] == pytest.approx(expected_lam)
    assert cb["theoretical_nrpt_round_trip_rate"] == pytest.approx(
        1.0 / (2.0 + 2.0 * expected_lam)
    )


def test_diagnose_pt_deo_runs_end_to_end() -> None:
    rng = np.random.default_rng(404)
    c_ind, t_draws = 2, 1000
    energy = rng.normal(0.85, 0.02, size=(c_ind, t_draws))
    cycle = rng.normal(92.0, 2.0, size=(c_ind, t_draws))
    phi = np.zeros((c_ind, t_draws, 3))
    phi[:, :, 1] = wrap_unit_torus(rng.normal(0.0, 0.04, size=(c_ind, t_draws)))
    phi[:, :, 2] = wrap_unit_torus(rng.normal(0.35, 0.04, size=(c_ind, t_draws)))
    splits = [
        rng.dirichlet([10.0, 10.0], size=(c_ind, t_draws)),
        rng.dirichlet([8.0, 6.0, 6.0], size=(c_ind, t_draws)),
        rng.dirichlet([12.0, 8.0], size=(c_ind, t_draws)),
    ]

    diag_ok = diagnose_pt_deo_runs(energy, cycle, phi, splits, rhat_threshold=1.05)
    assert diag_ok["converged"] is True
    assert diag_ok["max_overall_rhat"] < 1.05
    assert diag_ok["bulk_ess_H"] > 1000.0

    # Break convergence in one offset channel
    phi_bad = phi.copy()
    phi_bad[1, :, 2] = wrap_unit_torus(rng.normal(0.85, 0.04, size=t_draws))
    diag_bad = diagnose_pt_deo_runs(energy, cycle, phi_bad, splits, rhat_threshold=1.05)
    assert diag_bad["converged"] is False
    assert diag_bad["max_rhat_phi_circular"] > 1.5


# =============================================================================
# 6. Holm-Bonferroni & Paired Friedman / Wilcoxon
# =============================================================================


def test_holm_bonferroni_exact_hand_calculation() -> None:
    raw = [0.01, 0.04, 0.03, 0.005]
    # Sorted: 0.005 (*4=0.02), 0.01 (*3=0.03), 0.03 (*2=0.06), 0.04 (*1=0.04 -> max=0.06)
    adj = holm_bonferroni(raw)
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])


def test_friedman_wilcoxon_holm_paired_30_seeds() -> None:
    rng = np.random.default_rng(505)
    base_seed_effect = rng.normal(100.0, 5.0, size=30)
    data = {
        "Field": base_seed_effect + rng.normal(0.0, 0.5, size=30),
        "Webster-Coordinated": base_seed_effect - 10.0 + rng.normal(0.0, 0.5, size=30),
        "PT-DEO": base_seed_effect - 22.0 + rng.normal(0.0, 0.5, size=30),
    }

    res = friedman_wilcoxon_holm(data, reference_controllers=("Field", "Webster-Coordinated"))
    assert res["n_seeds"] == 30
    assert res["friedman"]["significant"] is True
    assert res["friedman"]["p_value"] < 1e-6
    assert res["summary"]["PT-DEO"]["pct_change_vs"]["Field"] < -18.0
    assert res["summary"]["PT-DEO"]["pct_change_vs"]["Webster-Coordinated"] < -10.0

    for pair in res["pairwise"]:
        assert pair["significant"] is True
        assert pair["p_holm"] < 1e-4

    # Identical controllers should not crash and yield p = 1.0
    tied = {
        "Field": base_seed_effect.copy(),
        "Webster-Coordinated": base_seed_effect.copy(),
        "PT-DEO": base_seed_effect.copy(),
    }
    res_tied = friedman_wilcoxon_holm(tied)
    assert res_tied["friedman"]["p_value"] == pytest.approx(1.0)
    assert all(p["p_holm"] == pytest.approx(1.0) for p in res_tied["pairwise"])
