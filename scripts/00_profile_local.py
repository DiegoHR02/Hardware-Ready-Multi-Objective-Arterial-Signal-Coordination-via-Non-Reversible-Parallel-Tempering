#!/usr/bin/env python3
"""Phase C Profiler: Local Wall-Time, Seed Determinism, /dev/shm Audit & Scaling.

Measures on the local Intel Core Ultra 7 155H (WSL2):
  1. Bit-exact repeatability when evaluating the same seed twice (both Field/Default
     and a candidate SignalState plan).
  2. Strict cleanliness of `/dev/shm/mex281_benchmark` (zero leaked temp files).
  3. Exact wall-clock time of 1 single evaluation (`[0, 4500] s` ballistic `libsumo`).
  4. Parallel scaling across `n_workers in [1, 2, 4, 8, 12, 16]` with `spawn`
     on a 16-simulation batch, recommending optimal `(n_workers, R_opt, M)` and
     estimating total wall-clock budgets for PT-DEO Pareto sweeps.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.signal_operator import (
    CorridorSpec,
    ProposalStepSizes,
    SignalState,
    SymmetricProposalKernel,
    realize_plan,
)
from src.sumo_evaluator import (
    GuardrailParams,
    HamiltonianWeights,
    SumoEvaluator,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile libsumo evaluator on local WSL2 hardware.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "corridor_mex281.yaml",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Simulations per scaling trial.")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    spec = CorridorSpec.from_json(REPO_ROOT / cfg["network"]["tls_metadata_file"])
    train_seeds = [int(s) for s in cfg["seeds"]["train"]]
    seed0 = train_seeds[0]
    guardrails = GuardrailParams.from_config(cfg)
    weights = HamiltonianWeights(w_D=0.5, w_E=0.5, w_W=0.0, name="balanced")

    print("=" * 78)
    print("PHASE C: LIBSUMO EVALUATOR VERIFICATION & LOCAL HARDWARE PROFILING")
    print("=" * 78)
    print(f"Logical CPUs: {os.cpu_count()} | Corridor TLS: N={spec.num_intersections} | C_min={spec.c_min}s")

    # -------------------------------------------------------------------------
    # 1. Determinism & /dev/shm Cleanup Check
    # -------------------------------------------------------------------------
    print("\n[1/3] Checking exact seed determinism and /dev/shm cleanup...")
    rng = np.random.default_rng(2026)
    test_state = SignalState.random_uniform(spec, rng)
    test_plan = realize_plan(test_state, spec)

    with SumoEvaluator(cfg, REPO_ROOT, spec=spec, n_workers=2) as ev:
        ref, field_m1 = ev.compute_reference_baseline([seed0], regime="base", mode="opt")
        field_m2 = ev.evaluate_plan_seeds(None, [seed0], regime="base", mode="opt")
        cand_res1 = ev.evaluate_state(test_state, [seed0], ref, weights, guardrails, mode="opt")
        cand_res2 = ev.evaluate_state(test_state, [seed0], ref, weights, guardrails, mode="opt")
        leftovers = ev.leftover_shm_files()

    f1, f2 = field_m1[0], field_m2[0]
    c1, c2 = cand_res1.per_seed[0], cand_res2.per_seed[0]
    field_exact = (
        f1.time_loss_net_s == f2.time_loss_net_s
        and f1.co2_net_kg == f2.co2_net_kg
        and f1.fuel_net_kg == f2.fuel_net_kg
        and f1.waiting_net_s == f2.waiting_net_s
        and f1.delta_teleports == f2.delta_teleports
        and f1.delta_collisions == f2.delta_collisions
        and f1.delta_inserted == f2.delta_inserted
    )
    cand_exact = (
        cand_res1.hamiltonian == cand_res2.hamiltonian
        and c1.time_loss_net_s == c2.time_loss_net_s
        and c1.co2_net_kg == c2.co2_net_kg
        and c1.fuel_net_kg == c2.fuel_net_kg
    )
    print(f"  Field/Default seed={seed0} exact repeatability: {'PASS' if field_exact else 'FAIL'}")
    print(f"    D_net={f1.time_loss_net_s:.2f} s | CO2={f1.co2_net_kg:.2f} kg | Fuel={f1.fuel_net_kg:.2f} kg | "
          f"W_net={f1.waiting_net_s:.2f} s | tp={f1.delta_teleports} col={f1.delta_collisions} ins={f1.delta_inserted}")
    print(f"  Candidate plan seed={seed0} exact repeatability: {'PASS' if cand_exact else 'FAIL'}")
    print(f"    H(q)={cand_res1.hamiltonian:.6f} (core={cand_res1.objective_core:.6f}, "
          f"guard={cand_res1.guardrail_penalty:.6f}) | D_net={c1.time_loss_net_s:.2f} s | CO2={c1.co2_net_kg:.2f} kg")
    print(f"  Residual files in {ev.shm_dir}: {len(leftovers)} ({'CLEAN' if not leftovers else leftovers})")

    if not (field_exact and cand_exact):
        raise SystemExit("ERROR: Evaluator failed exact seed determinism check!")
    if leftovers:
        raise SystemExit(f"ERROR: /dev/shm leaked temporary files: {leftovers}")

    # -------------------------------------------------------------------------
    # 2. Single-Evaluation Wall Time (Warm Spawn Pool, realistic PT-DEO state)
    # -------------------------------------------------------------------------
    print("\n[2/3] Measuring single-evaluation wall time (3 warm repeats)...")
    kernel = SymmetricProposalKernel(spec)
    base_state = SignalState.from_field_default(spec)
    mild_steps = ProposalStepSizes(sigma_phi=0.10, sigma_s=0.04, sigma_c=5.0)
    realistic_state, _ = kernel.propose(base_state, mild_steps, rng, forced_move="phi")
    realistic_plan = realize_plan(realistic_state, spec)

    single_times: list[float] = []
    with SumoEvaluator(cfg, REPO_ROOT, spec=spec, n_workers=1) as ev1:
        # Warm up spawn worker import of libsumo
        _ = ev1.evaluate_plan_seeds(realistic_plan, [seed0], regime="base", mode="opt")
        for _ in range(3):
            t0 = time.perf_counter()
            _ = ev1.evaluate_plan_seeds(realistic_plan, [seed0], regime="base", mode="opt")[0]
            single_times.append(time.perf_counter() - t0)
        assert not ev1.leftover_shm_files()

    t_single_mean = float(np.mean(single_times))
    t_single_std = float(np.std(single_times, ddof=1))
    print(f"  1 evaluation ([0, 4500] s ballistic): {t_single_mean:.3f} +/- {t_single_std:.3f} s")

    # -------------------------------------------------------------------------
    # 3. Parallel Scaling Benchmark (spawn pool, realistic PT-DEO states)
    # -------------------------------------------------------------------------
    n_batch = int(args.batch_size)
    max_cpus = os.cpu_count() or 1
    worker_grid = [w for w in (1, 2, 4, 8, 12, 16) if w <= max_cpus]
    batch_states: list[SignalState] = []
    curr = base_state.copy()
    for _ in range(n_batch):
        curr, _ = kernel.propose(base_state, mild_steps, rng)
        batch_states.append(curr)

    print(f"\n[3/3] Parallel scaling benchmark ({n_batch} evaluations per trial, warm spawn pool)...")
    scaling_rows: list[dict[str, float | int]] = []
    t_single_ref: float | None = None

    for w in worker_grid:
        # For w=1 use 4 sequential evals to measure steady-state 1-core rate without wasting minutes
        trial_n = min(4, n_batch) if w == 1 else n_batch
        trial_states = batch_states[:trial_n]
        with SumoEvaluator(cfg, REPO_ROOT, spec=spec, n_workers=w) as ev_w:
            # Warm up all w workers so libsumo C++ init isn't counted in steady-state throughput
            _ = ev_w.evaluate_states_batch(
                batch_states[: min(w, n_batch)], [seed0], ref, weights, guardrails, mode="opt"
            )
            t0 = time.perf_counter()
            _ = ev_w.evaluate_states_batch(
                trial_states, [seed0], ref, weights, guardrails, mode="opt"
            )
            elapsed = time.perf_counter() - t0
            assert not ev_w.leftover_shm_files(), "Leaked /dev/shm files during scaling!"

        eff_s_per_sim = elapsed / trial_n
        if t_single_ref is None:
            t_single_ref = eff_s_per_sim
        throughput = trial_n / elapsed
        speedup = t_single_ref / eff_s_per_sim
        efficiency = 100.0 * speedup / w
        eff_ms_per_sim = 1000.0 * eff_s_per_sim
        scaling_rows.append(
            {
                "n_workers": w,
                "batch_size": trial_n,
                "batch_wall_s": round(elapsed, 3),
                "eff_s_per_sim": round(eff_s_per_sim, 3),
                "throughput_sims_per_s": round(throughput, 3),
                "speedup": round(speedup, 2),
                "efficiency_pct": round(efficiency, 1),
            }
        )
        print(
            f"  workers={w:2d} (n={trial_n:2d}) | wall={elapsed:6.2f} s | eff={eff_ms_per_sim:6.1f} ms/sim | "
            f"throughput={throughput:5.2f} sims/s | speedup={speedup:5.2f}x ({efficiency:5.1f}%)"
        )

    # Recommend optimal n_workers, M, R_opt for PT-DEO
    best_row = max(scaling_rows, key=lambda r: r["throughput_sims_per_s"])
    rec_workers = int(best_row["n_workers"])
    best_throughput = float(best_row["throughput_sims_per_s"])

    # PT-DEO cost model: 1 sweep evaluates M replica proposals x R_opt seeds
    m_replicas = int(cfg["pt_deo"]["n_replicas"])
    total_sweeps_per_run = int(cfg["pt_deo"]["burnin_sweeps"]) + int(cfg["pt_deo"]["sampling_sweeps"])
    c_ind = int(cfg["pt_deo"]["n_independent_runs"])

    est_r1_run_min = (total_sweeps_per_run * m_replicas * 1 / best_throughput) / 60.0
    est_r3_run_min = (total_sweeps_per_run * m_replicas * 3 / best_throughput) / 60.0

    # If R_opt=3 keeps a single Pareto point (2 chains) under ~35 min, recommend R_opt=3; else R_opt=1
    rec_r_opt = 3 if (est_r3_run_min * c_ind) <= 35.0 else 1

    print("\n" + "-" * 78)
    print("LOCAL HARDWARE RECOMMENDATIONS (PT-DEO):")
    print(f"  Recommended n_workers : {rec_workers} (peak throughput = {best_throughput:.2f} sims/s)")
    print(f"  Recommended M replicas: {m_replicas} (aligned with {rec_workers} workers)")
    print(f"  Recommended R_opt     : {rec_r_opt} training seed(s) from S_train={train_seeds}")
    print(
        f"  Est. time per PT-DEO chain ({total_sweeps_per_run} sweeps, M={m_replicas}): "
        f"R_opt=1 -> {est_r1_run_min:.1f} min | R_opt=3 -> {est_r3_run_min:.1f} min"
    )
    print(
        f"  Est. time for 6 Pareto/ablation points (C_ind={c_ind} chains each): "
        f"R_opt=1 -> {est_r1_run_min * c_ind * 6:.1f} min | "
        f"R_opt=3 -> {est_r3_run_min * c_ind * 6:.1f} min"
    )
    print("-" * 78)

    profile_report = {
        "cpu_count": max_cpus,
        "determinism_passed": True,
        "shm_clean_passed": True,
        "field_seed0_metrics": f1.to_dict(),
        "single_eval_wall_s": {
            "mean": round(t_single_mean, 4),
            "std": round(t_single_std, 4),
            "trials": [round(x, 4) for x in single_times],
        },
        "parallel_scaling": scaling_rows,
        "recommendations": {
            "n_workers": rec_workers,
            "n_replicas_M": m_replicas,
            "R_opt": rec_r_opt,
            "peak_throughput_sims_per_s": round(best_throughput, 3),
            "est_min_per_chain_R1": round(est_r1_run_min, 2),
            "est_min_per_chain_R3": round(est_r3_run_min, 2),
        },
    }

    out_path = REPO_ROOT / "results" / "local_profile.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(profile_report, fh, indent=2)
    os.replace(tmp, out_path)
    print(f"Saved hardware profile to {out_path}")


if __name__ == "__main__":
    main()
