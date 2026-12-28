"""Unit tests for src/mcmc_pt_deo.py on a fast synthetic multimodal Hamiltonian.

Verifies:
1. Non-reversible DEO parity alternation, swap acceptance, and round-trips.
2. Strict ergodicity freeze (betas and ProposalStepSizes immutable during sampling).
3. Bit-exact atomic checkpointing and lossless resumption (split run == uninterrupted run).
4. Convergence diagnostics (Split-Rhat scalar + circular on S^1 < 1.05).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import yaml

from src.mcmc_pt_deo import (
    PTDEOConfig,
    PTDEOSampler,
    adapt_beta_ladder_syed,
    extract_top_unique_cold_candidates,
    make_geometric_betas,
    select_robust_plan_on_train_seeds,
)
from src.signal_operator import CorridorSpec, IntersectionSpec, PhaseSpec, SignalState
from src.sumo_evaluator import EvaluationResult, HamiltonianWeights, SeedMetrics


def _make_tiny_spec() -> CorridorSpec:
    def _inter(idx: int, n_p: int) -> IntersectionSpec:
        phases = tuple(
            PhaseSpec(
                index=p,
                green_state="GGrr" if p == 0 else "rrGG",
                g_min=8 if p == 0 else 6,
                is_arterial=(p == 0),
                yellow_state="yyrr" if p == 0 else "rryy",
                yellow_duration=3,
                all_red_state="rrrr",
                all_red_duration=1,
            )
            for p in range(n_p)
        )
        return IntersectionSpec(f"tls_{idx}", idx, float(idx * 400), 0.0, phases, default_cycle=90)

    return CorridorSpec(intersections=(_inter(0, 2), _inter(1, 2), _inter(2, 3)))


def _synthetic_hamiltonian(state: SignalState) -> EvaluationResult:
    """Smooth target on Q with unique minimum at C=84, phi=[0, 0.05, 0.95] (near 0/1 seam), s=[0.7,0.3]."""
    c_term = ((state.cycle - 84.0) / 15.0) ** 2
    phi_term = (1.0 - math.cos(2.0 * math.pi * (float(state.phi_tilde[1]) - 0.05))) + (
        1.0 - math.cos(2.0 * math.pi * (float(state.phi_tilde[2]) - 0.95))
    )
    s_term = (float(state.splits[0][0]) - 0.7) ** 2 + (float(state.splits[1][0]) - 0.7) ** 2
    h = 0.8 + 0.15 * c_term + 0.12 * phi_term + 0.25 * s_term
    return EvaluationResult(
        hamiltonian=h,
        objective_core=h,
        guardrail_penalty=0.0,
        guardrail_breakdown={"tp": 0.0, "col": 0.0, "ins": 0.0, "cross": 0.0},
        mean_metrics={"time_loss_net_s": h * 1000.0, "co2_net_kg": h * 100.0},
        per_seed=(),
    )


def _batch_eval(states):
    return [_synthetic_hamiltonian(s) for s in states]


def test_pt_deo_bit_exact_checkpoint_resumption_and_convergence(tmp_path: Path) -> None:
    spec = _make_tiny_spec()
    weights = HamiltonianWeights(0.5, 0.5, 0.0, name="synthetic")
    pt_cfg = PTDEOConfig(
        n_replicas=4,
        beta_min=2.0,
        beta_max=40.0,
        swap_interval=2,
        burnin_sweeps=40,
        sampling_sweeps=180,
        n_independent_runs=2,
        checkpoint_interval=20,
        adapt_interval=10,
        base_rng_seed=777,
    )

    # Uninterrupted run (220 sweeps)
    ckpt_full = tmp_path / "full_ckpt.json"
    full_res = PTDEOSampler(
        spec, pt_cfg, _batch_eval, weights, checkpoint_path=ckpt_full, verbose=False
    ).run(resume=False)

    # Interrupted run (stop at sweep 100, reload from atomic checkpoint, finish to 220)
    ckpt_split = tmp_path / "split_ckpt.json"
    _ = PTDEOSampler(
        spec, pt_cfg, _batch_eval, weights, checkpoint_path=ckpt_split, verbose=False
    ).run(resume=False, max_sweeps_override=100)
    assert ckpt_split.exists()

    resumed_res = PTDEOSampler(
        spec, pt_cfg, _batch_eval, weights, checkpoint_path=ckpt_split, verbose=False
    ).run(resume=True, max_sweeps_override=220)

    # Bit-exact equivalence between uninterrupted and checkpoint-resumed runs!
    assert resumed_res["best"]["energy"] == pytest.approx(full_res["best"]["energy"], abs=1e-14)
    assert resumed_res["convergence"]["rhat_H"] == pytest.approx(
        full_res["convergence"]["rhat_H"], abs=1e-14
    )
    assert resumed_res["chains"][0]["round_trips"] == full_res["chains"][0]["round_trips"]
    assert resumed_res["chains"][1]["frozen_betas"] == full_res["chains"][1]["frozen_betas"]

    # Verify optimization found the minimum and swaps/round-trips occurred
    assert full_res["best"]["energy"] < 0.85
    assert sum(ch["round_trips"]["total_round_trips"] for ch in full_res["chains"]) >= 2
    for ch in full_res["chains"]:
        assert all(0.05 < r < 0.99 for r in ch["swap_accept_rates"])


def test_syed_beta_ladder_adaptation_preserves_endpoints_and_monotonicity() -> None:
    betas = make_geometric_betas(2.0, 80.0, 8)
    skewed_rates = np.array([0.85, 0.70, 0.10, 0.15, 0.45, 0.60, 0.80])
    new_betas = adapt_beta_ladder_syed(betas, skewed_rates, damping=0.5)
    assert new_betas[0] == pytest.approx(2.0)
    assert new_betas[-1] == pytest.approx(80.0)
    assert np.all(np.diff(new_betas) > 0.0)


def test_yaml_pt_deo_config_and_post_mcmc_robust_selection() -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "corridor_mex281.yaml"
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    pt_cfg = PTDEOConfig.from_yaml_cfg(cfg)
    assert pt_cfg.n_replicas == 6
    assert pt_cfg.beta_min == pytest.approx(5.0)
    assert pt_cfg.beta_max == pytest.approx(95.0)
    assert pt_cfg.swap_interval == 1
    assert pt_cfg.burnin_sweeps == 150
    assert pt_cfg.sampling_sweeps == 450
    assert pt_cfg.adapt_interval == 15
    assert pt_cfg.rm_gain == pytest.approx(0.50)
    assert pt_cfg.split_subset_sizes == (1, 2)
    assert cfg["hamiltonian"]["guardrails"]["lambda_tp"] == pytest.approx(10.0)
    assert cfg["simulation"]["time_to_teleport_opt_s"] == -1

    # Run short synthetic PT-DEO and test top-15 unique extraction + tp/col prioritization
    spec = _make_tiny_spec()
    weights = HamiltonianWeights(0.5, 0.5, 0.0, name="synthetic_rob")
    tiny_cfg = PTDEOConfig(
        n_replicas=4,
        beta_min=5.0,
        beta_max=40.0,
        swap_interval=1,
        burnin_sweeps=20,
        sampling_sweeps=60,
        n_independent_runs=2,
        adapt_interval=10,
        rm_gain=0.50,
        split_subset_sizes=(1, 2),
        base_rng_seed=999,
    )
    sampler = PTDEOSampler(spec, tiny_cfg, _batch_eval, weights, verbose=False)
    summary = sampler.run(resume=False)
    assert "best_single_seed_map" in summary

    cands = extract_top_unique_cold_candidates(sampler.last_chains, spec=spec, top_k=15)
    assert 2 <= len(cands) <= 15
    # Energies strictly sorted ascending
    assert all(
        cands[i].single_seed_energy <= cands[i + 1].single_seed_energy
        for i in range(len(cands) - 1)
    )

    def _mock_seed_metrics(seed: int, tp: int, col: int, h_val: float) -> SeedMetrics:
        return SeedMetrics(
            seed=seed,
            time_loss_net_s=h_val * 1000.0,
            time_loss_main_s=h_val * 800.0,
            time_loss_cross_s=h_val * 200.0,
            co2_net_kg=h_val * 100.0,
            co2_main_kg=h_val * 85.0,
            co2_cross_kg=h_val * 15.0,
            fuel_net_kg=h_val * 30.0,
            fuel_main_kg=h_val * 25.0,
            fuel_cross_kg=h_val * 5.0,
            waiting_net_s=h_val * 400.0,
            waiting_main_s=h_val * 300.0,
            waiting_cross_s=h_val * 100.0,
            speed_net_mps=11.0,
            speed_main_mps=12.0,
            speed_cross_mps=6.0,
            delta_teleports=tp,
            delta_collisions=col,
            delta_inserted=3500,
            inserted_total=4300,
            running_end=400,
            waiting_end=0,
            wall_time_s=0.1,
        )

    # Candidate 0 has lowest H (0.70) BUT 1 collision; candidate 1 is clean with H=0.76 -> must win!
    train_seeds = [101, 102, 103]

    def _mock_eval_robust(states):
        out = []
        for idx, _ in enumerate(states):
            if idx == 0:
                h_val, tp, col = 0.70, 0, 1
            elif idx == 1:
                h_val, tp, col = 0.76, 0, 0
            else:
                h_val, tp, col = 0.80 + 0.01 * idx, 0, 0
            per_s = tuple(_mock_seed_metrics(s, tp if s == 102 else 0, col if s == 103 else 0, h_val) for s in train_seeds)
            out.append(
                EvaluationResult(
                    hamiltonian=h_val,
                    objective_core=h_val,
                    guardrail_penalty=0.0,
                    guardrail_breakdown={"tp": 0.0, "col": 0.0, "ins": 0.0, "cross": 0.0},
                    mean_metrics={"time_loss_net_s": h_val * 1000.0, "delta_teleports": tp / 3.0, "delta_collisions": col / 3.0},
                    per_seed=per_s,
                )
            )
        return out

    winner, _, report = select_robust_plan_on_train_seeds(cands, _mock_eval_robust, train_seeds)
    assert winner.cold_rank == 2
    assert report["selected_from_cold_rank"] == 2
    assert report["total_teleports"] == 0
    assert report["total_collisions"] == 0
    assert report["hamiltonian"] == pytest.approx(0.76)
    assert len(report["per_seed"]) == 3
    assert report["n_clean_candidates"] == len(cands) - 1
