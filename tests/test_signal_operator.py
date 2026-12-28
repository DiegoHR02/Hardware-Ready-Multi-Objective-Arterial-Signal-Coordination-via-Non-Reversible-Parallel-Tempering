"""Unit tests for src/signal_operator.py.

Verifies:
1. Dynamic algebraic cycle-floor guard C_min = max(60, max_i(G_i^min + L_i) + 4).
2. Exact 1-second discretization via Largest Remainder Method:
   sum_p g_hat_{i,p} + L_i == C_hat and g_hat_{i,p} >= g_{i,p}^min.
3. Translational gauge fixing invariance (phi_tilde[0] == 0.0 always).
4. Analytical and Monte Carlo detailed-balance symmetry of mirror-reflected
   and toroidal proposal kernels (q(q'|q) == q(q|q'), zero boundary pile-up).
5. Atomic XML serialization and /dev/shm temporary file cleanup.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import stats

from src.signal_operator import (
    CorridorSpec,
    IntersectionSpec,
    PhaseSpec,
    ProposalStepSizes,
    SignalState,
    SymmetricProposalKernel,
    largest_remainder_allocate,
    realize_plan,
    reflect_interval,
    reflected_gaussian_density,
    temporary_additional_xml,
    wrap_unit_torus,
    wrapped_gaussian_density,
)


def _make_phase(idx: int, is_arterial: bool = False, yellow: int = 3, all_red: int = 1) -> PhaseSpec:
    g_min = 8 if is_arterial else 6
    green_state = "GGrr" if is_arterial else "rrGG"
    yellow_state = "yyrr" if is_arterial else "rryy"
    all_red_state = "rrrr" if all_red > 0 else None
    return PhaseSpec(
        index=idx,
        green_state=green_state,
        g_min=g_min,
        is_arterial=is_arterial,
        yellow_state=yellow_state,
        yellow_duration=yellow,
        all_red_state=all_red_state,
        all_red_duration=all_red,
    )


def _make_sample_corridor(phase_counts: tuple[int, ...] = (2, 3, 4, 2)) -> CorridorSpec:
    intersections: list[IntersectionSpec] = []
    for i, p_count in enumerate(phase_counts):
        phases = tuple(
            _make_phase(p, is_arterial=(p == 0), yellow=3, all_red=1)
            for p in range(p_count)
        )
        intersections.append(
            IntersectionSpec(
                tls_id=f"tls_mex281_{i}",
                order_index=i,
                x=float(i * 600.0),
                y=0.0,
                phases=phases,
                default_cycle=90,
                default_offset=(i * 15) % 90,
            )
        )
    return CorridorSpec(
        intersections=tuple(intersections),
        c_min_floor=60,
        c_min_margin=4,
        c_max=120,
    )


# =============================================================================
# 1. Algebraic Cycle Guard C_min
# =============================================================================


def test_algebraic_cycle_floor_uses_60_when_surplus_is_large() -> None:
    spec = _make_sample_corridor((2, 3, 4))
    # Max (G_min + L) for P=4 is (8 + 6*3) + 4*4 = 26 + 16 = 42 -> 42 + 4 = 46 < 60
    assert spec.c_min == 60
    for inter in spec.intersections:
        assert inter.surplus_green(spec.c_min) > 0


def test_algebraic_cycle_floor_raises_dynamically_for_complex_junction() -> None:
    # 6-phase junction: g_min = 8 + 5*6 = 38, L = 6 * (3 + 2) = 30 -> 68 + 4 = 72 > 60
    phases_6 = tuple(_make_phase(p, is_arterial=(p == 0), yellow=3, all_red=2) for p in range(6))
    phases_2 = tuple(_make_phase(p, is_arterial=(p == 0), yellow=3, all_red=1) for p in range(2))
    spec = CorridorSpec(
        intersections=(
            IntersectionSpec("tls_simple", 0, 0.0, 0.0, phases_2),
            IntersectionSpec("tls_complex", 1, 500.0, 0.0, phases_6),
        ),
        c_min_floor=60,
        c_min_margin=4,
        c_max=120,
    )
    assert spec.c_min == 72
    assert spec.intersections[1].surplus_green(spec.c_min) == 4.0
    assert spec.intersections[0].surplus_green(spec.c_min) > 4.0


def test_algebraic_cycle_floor_rejects_infeasible_corridor() -> None:
    phases_12 = tuple(_make_phase(p, is_arterial=(p == 0), yellow=3, all_red=2) for p in range(12))
    with pytest.raises(ValueError, match="Infeasible corridor cycle bounds"):
        CorridorSpec(
            intersections=(IntersectionSpec("tls_huge", 0, 0.0, 0.0, phases_12),),
            c_min_floor=60,
            c_min_margin=4,
            c_max=120,
        )


# =============================================================================
# 2. Largest Remainder & Exact Cycle Conservation
# =============================================================================


def test_largest_remainder_exact_ties_and_boundaries() -> None:
    # Equal 3-way split of 10 -> [4, 3, 3] (deterministic tie-break favors lower index)
    alloc = largest_remainder_allocate([1 / 3, 1 / 3, 1 / 3], 10)
    assert alloc.tolist() == [4, 3, 3]
    assert int(np.sum(alloc)) == 10

    # Corner vertex of simplex
    alloc_corner = largest_remainder_allocate([0.0, 1.0, 0.0], 27)
    assert alloc_corner.tolist() == [0, 27, 0]

    # Zero total
    alloc_zero = largest_remainder_allocate([0.5, 0.5], 0)
    assert alloc_zero.tolist() == [0, 0]


def test_exact_cycle_conservation_and_min_greens_fuzz() -> None:
    spec = _make_sample_corridor((2, 3, 4, 5, 2))
    rng = np.random.default_rng(20260401)

    for _ in range(500):
        state = SignalState.random_uniform(spec, rng)
        plan = realize_plan(state, spec)
        assert spec.c_min <= plan.cycle <= spec.c_max
        assert plan.intersections[0].offset == 0

        for inter_spec, inter_plan in zip(spec.intersections, plan.intersections):
            assert 0 <= inter_plan.offset < plan.cycle
            assert sum(inter_plan.green_durations) + inter_spec.lost_time == plan.cycle
            for g_hat, p_spec in zip(inter_plan.green_durations, inter_spec.phases):
                assert g_hat >= p_spec.g_min
            sumo_phases = inter_plan.to_sumo_phases()
            assert sum(dur for dur, _ in sumo_phases) == plan.cycle

    # Also test exact boundary cycles and simplex corners
    for boundary_c in (float(spec.c_min), float(spec.c_max)):
        corner_splits = [
            np.eye(inter.num_phases, dtype=np.float64)[0]
            for inter in spec.intersections
        ]
        state = SignalState(
            cycle=boundary_c,
            phi_tilde=np.array([0.0, 0.0, 0.999999, 0.5, 0.25]),
            splits=corner_splits,
        )
        plan = realize_plan(state, spec)
        assert plan.cycle == int(boundary_c)
        assert plan.intersections[0].offset == 0
        for inter_spec, inter_plan in zip(spec.intersections, plan.intersections):
            assert sum(inter_plan.green_durations) + inter_spec.lost_time == plan.cycle


# =============================================================================
# 3. Gauge Fixing & Manifold Invariance Under Proposals
# =============================================================================


def test_gauge_fixing_invariant_across_all_proposals() -> None:
    spec = _make_sample_corridor((2, 3, 4, 3, 2))
    kernel = SymmetricProposalKernel(spec, p_phi=0.45, p_s=0.40, p_c=0.15)
    steps = ProposalStepSizes(sigma_phi=0.18, sigma_s=0.25, sigma_c=15.0)
    rng = np.random.default_rng(42)

    state = SignalState.random_uniform(spec, rng)
    move_counts = {"phi": 0, "split": 0, "cycle": 0}

    for _ in range(1500):
        proposed, move = kernel.propose(state, steps, rng)
        move_counts[move] += 1
        proposed.validate(spec)
        # Gauge fixing phi_tilde[0] == 0.0 must NEVER drift
        assert proposed.phi_tilde[0] == 0.0
        # Realized plan must be strictly conservative
        plan = realize_plan(proposed, spec)
        assert plan.intersections[0].offset == 0
        state = proposed

    assert all(count > 100 for count in move_counts.values())


# =============================================================================
# 4. Analytical & Monte Carlo Symmetry of Proposal Kernels
# =============================================================================


def test_analytical_symmetry_of_reflected_and_wrapped_kernels() -> None:
    # Reflected Gaussian on [60, 120], including huge sigma causing multi-bounces
    pairs = [(60.2, 119.7), (60.0, 65.3), (88.1, 91.4), (60.5, 119.99)]
    for sigma in (1.5, 12.0, 45.0, 120.0):
        for x, y in pairs:
            q_xy = reflected_gaussian_density(y, x, sigma, 60.0, 120.0, n_terms=25)
            q_yx = reflected_gaussian_density(x, y, sigma, 60.0, 120.0, n_terms=25)
            if abs(y - x) < 20.0 * sigma:
                assert q_xy > 0.0
            assert np.isclose(q_xy, q_yx, rtol=1e-13, atol=1e-15)

    # Reflected Gaussian on simplex sub-segment [0, T]
    for total_t in (0.15, 0.5, 1.0):
        x, y = 0.02 * total_t, 0.91 * total_t
        q_xy = reflected_gaussian_density(y, x, 0.3, 0.0, total_t, n_terms=25)
        q_yx = reflected_gaussian_density(x, y, 0.3, 0.0, total_t, n_terms=25)
        assert np.isclose(q_xy, q_yx, rtol=1e-13, atol=1e-15)

    # Wrapped Gaussian on S^1 across the 0/1 seam
    for sigma in (0.04, 0.25, 1.1):
        for x, y in ((0.01, 0.99), (0.0, 0.5), (0.13, 0.87)):
            q_xy = wrapped_gaussian_density(y, x, sigma, n_terms=25)
            q_yx = wrapped_gaussian_density(x, y, sigma, n_terms=25)
            assert np.isclose(q_xy, q_yx, rtol=1e-13, atol=1e-15)


def test_flat_hamiltonian_stationarity_proves_exact_kernel_symmetry() -> None:
    """Under H(q) === 0 (always accept), a strictly symmetric kernel must leave
    Lebesgue measure on Q invariant:
      - C ~ Uniform(C_min, C_max)  (zero boundary pile-up!)
      - phi_tilde_i ~ Uniform(0, 1)
      - s_{0,0} (P=2) ~ Uniform(0, 1)
      - s_{1,0} (P=3) ~ Beta(1, 2)  (marginal of Uniform(Delta^2))
    """
    spec = _make_sample_corridor((2, 3))
    kernel = SymmetricProposalKernel(spec, p_phi=1 / 3, p_s=1 / 3, p_c=1 / 3)
    # Large step sizes force frequent mirror reflections and toroidal wrap-arounds
    steps = ProposalStepSizes(sigma_phi=0.30, sigma_s=0.45, sigma_c=28.0)
    rng = np.random.default_rng(12345)

    state = SignalState.random_uniform(spec, rng)
    n_burn = 1000
    n_samples = 4000
    thin = 25  # Ensure thinned samples are practically independent for i.i.d. KS test

    c_samples = np.empty(n_samples, dtype=np.float64)
    phi_samples = np.empty(n_samples, dtype=np.float64)
    s2_samples = np.empty(n_samples, dtype=np.float64)
    s3_samples = np.empty(n_samples, dtype=np.float64)

    for _ in range(n_burn):
        state, _ = kernel.propose(state, steps, rng)

    for idx in range(n_samples):
        for _ in range(thin):
            state, _ = kernel.propose(state, steps, rng)
        c_samples[idx] = state.cycle
        phi_samples[idx] = float(state.phi_tilde[1])
        s2_samples[idx] = float(state.splits[0][0])
        s3_samples[idx] = float(state.splits[1][0])

    # 1. Uniformity of C on [C_min, C_max]
    c_u = (c_samples - spec.c_min) / (spec.c_max - spec.c_min)
    _, p_c = stats.kstest(c_u, "uniform")
    assert p_c > 0.01, f"Cycle marginal deviates from Uniform (KS p={p_c:.4g})"
    # Verify absence of boundary pile-up (unlike np.clip)
    hist_c, _ = np.histogram(c_u, bins=10, range=(0.0, 1.0))
    assert abs(hist_c[0] - np.mean(hist_c)) / np.mean(hist_c) < 0.15
    assert abs(hist_c[-1] - np.mean(hist_c)) / np.mean(hist_c) < 0.15

    # 2. Uniformity of phi_tilde_1 on [0, 1)
    _, p_phi = stats.kstest(phi_samples, "uniform")
    assert p_phi > 0.01, f"Toroidal phi marginal deviates from Uniform (KS p={p_phi:.4g})"

    # 3. Uniformity of 2-phase simplex coordinate s_{0,0} on [0, 1]
    _, p_s2 = stats.kstest(s2_samples, "uniform")
    assert p_s2 > 0.01, f"2-phase split marginal deviates from Uniform (KS p={p_s2:.4g})"

    # 4. Uniform Lebesgue measure on 3-phase simplex Delta^2 => s_{1,0} ~ Beta(1, 2)
    _, p_s3 = stats.kstest(s3_samples, "beta", args=(1.0, 2.0))
    assert p_s3 > 0.01, f"3-phase split marginal deviates from Beta(1,2) (KS p={p_s3:.4g})"
    assert abs(float(np.mean(s3_samples)) - (1.0 / 3.0)) < 0.015


def test_multi_intersection_split_kernel_exact_symmetry_and_uniform_invariance() -> None:
    """Verify exact symmetry q(q'|q) == q(q|q') and uniform Lebesgue invariance
    (under H(q) === 0) for conservative reflected split proposals with
    split_subset_sizes=(1, 2).
    """
    spec = _make_sample_corridor((2, 3, 2))
    kernel = SymmetricProposalKernel(
        spec,
        p_phi=0.0,
        p_s=1.0,
        p_c=0.0,
        split_subset_sizes=(1, 2),
    )
    sigma_s = 0.40
    steps = ProposalStepSizes(sigma_phi=0.1, sigma_s=sigma_s, sigma_c=4.0)
    rng = np.random.default_rng(202612)

    # 1. Analytical joint symmetry for a 2-intersection reflected move on Delta^1 x Delta^2
    # Conditional on choosing subset {0, 1} and phase pair (0, 1) on each,
    # q((s0', s1') | (s0, s1)) = q_R(s0'_0 | s0_0; [0,1]) * q_R(s1'_0 | s1_0; [0, T1])
    t1 = 0.78
    s0_a, s0_b = 0.04, 0.91
    s1_a, s1_b = 0.03 * t1, 0.89 * t1
    q_fwd = reflected_gaussian_density(s0_b, s0_a, sigma_s, 0.0, 1.0, n_terms=25) * (
        reflected_gaussian_density(s1_b, s1_a, sigma_s, 0.0, t1, n_terms=25)
    )
    q_rev = reflected_gaussian_density(s0_a, s0_b, sigma_s, 0.0, 1.0, n_terms=25) * (
        reflected_gaussian_density(s1_a, s1_b, sigma_s, 0.0, t1, n_terms=25)
    )
    assert q_fwd > 0.0
    assert np.isclose(q_fwd, q_rev, rtol=1e-13, atol=1e-15)

    # 2. Verify both k=1 and k=2 intersection split updates occur and preserve simplex
    state = SignalState.random_uniform(spec, rng)
    changed_counts = {1: 0, 2: 0}
    for _ in range(400):
        proposed, move = kernel.propose(state, steps, rng)
        assert move == "split"
        proposed.validate(spec)
        n_changed = sum(
            1
            for s_old, s_new in zip(state.splits, proposed.splits)
            if not np.allclose(s_old, s_new, atol=1e-15)
        )
        assert n_changed in (1, 2)
        changed_counts[n_changed] += 1
        state = proposed
    assert changed_counts[1] > 120
    assert changed_counts[2] > 120

    # 3. Under H(q) === 0 (always accept), Lebesgue measure on Delta^1 x Delta^2 x Delta^1
    #    must remain strictly invariant with zero boundary pile-up.
    n_burn = 800
    n_samples = 4000
    thin = 20
    for _ in range(n_burn):
        state, _ = kernel.propose(state, steps, rng)

    s0_samples = np.empty(n_samples, dtype=np.float64)
    s1_samples = np.empty(n_samples, dtype=np.float64)
    s2_samples = np.empty(n_samples, dtype=np.float64)
    for idx in range(n_samples):
        for _ in range(thin):
            state, _ = kernel.propose(state, steps, rng)
        s0_samples[idx] = float(state.splits[0][0])
        s1_samples[idx] = float(state.splits[1][0])
        s2_samples[idx] = float(state.splits[2][0])

    _, p_s0 = stats.kstest(s0_samples, "uniform")
    _, p_s1 = stats.kstest(s1_samples, "beta", args=(1.0, 2.0))
    _, p_s2 = stats.kstest(s2_samples, "uniform")
    assert p_s0 > 0.01, f"split_subset_sizes=[1,2] s0 deviates from Uniform (p={p_s0:.4g})"
    assert p_s1 > 0.01, f"split_subset_sizes=[1,2] s1 deviates from Beta(1,2) (p={p_s1:.4g})"
    assert p_s2 > 0.01, f"split_subset_sizes=[1,2] s2 deviates from Uniform (p={p_s2:.4g})"

    hist0, _ = np.histogram(s0_samples, bins=10, range=(0.0, 1.0))
    assert abs(hist0[0] - np.mean(hist0)) / np.mean(hist0) < 0.15
    assert abs(hist0[-1] - np.mean(hist0)) / np.mean(hist0) < 0.15


# =============================================================================
# 5. Serialization, XML Output, Cleanup & Project Config Integrity
# =============================================================================


def test_xml_writer_and_temporary_cleanup(tmp_path: Path) -> None:
    spec = _make_sample_corridor((2, 3))
    rng = np.random.default_rng(7)
    state = SignalState.random_uniform(spec, rng)
    plan = realize_plan(state, spec)

    captured_path: Path | None = None
    with temporary_additional_xml(plan, shm_dir=tmp_path, program_id="opt") as xml_path:
        captured_path = xml_path
        assert xml_path.exists()
        tree = ET.parse(xml_path)
        root = tree.getroot()
        assert root.tag == "additional"
        tllogics = root.findall("tlLogic")
        assert len(tllogics) == 2
        for tl_elem, inter_plan in zip(tllogics, plan.intersections):
            assert tl_elem.attrib["id"] == inter_plan.tls_id
            assert tl_elem.attrib["type"] == "static"
            assert tl_elem.attrib["programID"] == "opt"
            assert int(tl_elem.attrib["offset"]) == inter_plan.offset
            phase_sum = sum(int(p.attrib["duration"]) for p in tl_elem.findall("phase"))
            assert phase_sum == plan.cycle

    assert captured_path is not None and not captured_path.exists()

    # Also verify cleanup on exception inside context
    err_path: Path | None = None
    with pytest.raises(RuntimeError, match="simulated crash"):
        with temporary_additional_xml(plan, shm_dir=tmp_path) as xml_path:
            err_path = xml_path
            assert xml_path.exists()
            raise RuntimeError("simulated crash")
    assert err_path is not None and not err_path.exists()


def test_corridor_and_state_json_roundtrip(tmp_path: Path) -> None:
    spec = _make_sample_corridor((2, 4, 3))
    json_path = spec.to_json(tmp_path / "tls_metadata.json")
    loaded = CorridorSpec.from_json(json_path)
    assert loaded == spec

    rng = np.random.default_rng(99)
    state = SignalState.random_uniform(spec, rng)
    restored = SignalState.from_dict(state.to_dict())
    assert restored.cycle == pytest.approx(state.cycle)
    assert np.allclose(restored.phi_tilde, state.phi_tilde)
    for s_orig, s_rest in zip(state.splits, restored.splits):
        assert np.allclose(s_orig, s_rest)


def test_config_yaml_seed_separation_and_weights() -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "corridor_mex281.yaml"
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    train_seeds = set(cfg["seeds"]["train"])
    test_seeds = set(cfg["seeds"]["test"])
    cal_seeds = set(cfg["seeds"]["calibration"])
    assert len(test_seeds) == 30
    assert train_seeds.isdisjoint(test_seeds)
    assert cal_seeds.isdisjoint(test_seeds)

    for entry in cfg["hamiltonian"]["pareto_weights_2d"]:
        assert entry["w_D"] + entry["w_E"] + entry["w_W"] == pytest.approx(1.0)
        assert entry["w_W"] == 0.0
    ab = cfg["hamiltonian"]["ablation_stops"]
    assert ab["w_D"] + ab["w_E"] + ab["w_W"] == pytest.approx(1.0)

    kappa = cfg["hamiltonian"]["guardrails"]["kappa_cross"]
    assert 1.10 <= kappa <= 1.15
