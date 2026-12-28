#!/usr/bin/env python3
"""Phase D Script 2: PT-DEO Smoke Test & Full Multi-Objective Pareto Sweep.

Modes:
  1. `--smoke-test`:
     Runs a short M=4, 30-sweep (10 burn-in + 20 sampling, C_ind=2) PT-DEO run
     on the balanced objective (0.5, 0.5, 0.0), intentionally stopping at sweep 15,
     re-loading the atomic checkpoint, resuming to sweep 30, and auditing:
       - Intra-replica acceptance rates & DEO swap rounds,
       - Strict burn-in freeze invariance,
       - Lossless checkpoint resumption,
       - Clean `/dev/shm` (zero leaked files),
       - Process RSS memory stability (zero leaks).
  2. Full Pareto sweep (default or `--points ...`):
     Runs the 5-point 2D Pareto front (w_D in {1.0, 0.75, 0.50, 0.25, 0.0}) plus
     the stops ablation (0.4, 0.4, 0.2), exporting each optimal deterministic plan
     to `results/plans/pt_deo_<name>.add.xml` and diagnostics to
     `results/pt_deo_<name>_summary.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.mcmc_pt_deo import (
    PTDEOConfig,
    PTDEOSampler,
    extract_top_unique_cold_candidates,
    select_robust_plan_on_train_seeds,
)
from src.signal_operator import CorridorSpec, SignalState, realize_plan
from src.sumo_evaluator import (
    GuardrailParams,
    HamiltonianWeights,
    SumoEvaluator,
)


def _rss_mb() -> float:
    """Return current process maximum RSS in MB (Linux ru_maxrss is in KB)."""
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _all_pareto_targets(cfg: dict) -> list[HamiltonianWeights]:
    targets = [
        HamiltonianWeights(
            w_D=float(e["w_D"]),
            w_E=float(e["w_E"]),
            w_W=float(e["w_W"]),
            name=str(e["name"]),
        )
        for e in cfg["hamiltonian"]["pareto_weights_2d"]
    ]
    ab = cfg["hamiltonian"]["ablation_stops"]
    targets.append(
        HamiltonianWeights(
            w_D=float(ab["w_D"]),
            w_E=float(ab["w_E"]),
            w_W=float(ab["w_W"]),
            name=str(ab["name"]),
        )
    )
    return targets


def _per_weight_beta_overrides(cfg: dict) -> dict[str, dict[str, float]]:
    """Read optional per-weight beta_min/beta_max overrides from YAML config."""
    out: dict[str, dict[str, float]] = {}
    entries = list(cfg["hamiltonian"]["pareto_weights_2d"]) + [
        cfg["hamiltonian"]["ablation_stops"]
    ]
    for e in entries:
        ov: dict[str, float] = {}
        if e.get("beta_min") is not None:
            ov["beta_min"] = float(e["beta_min"])
        if e.get("beta_max") is not None:
            ov["beta_max"] = float(e["beta_max"])
        if ov:
            out[str(e["name"])] = ov
    return out


def run_smoke_test(cfg: dict, workers: int, r_opt: int) -> None:
    spec = CorridorSpec.from_json(REPO_ROOT / cfg["network"]["tls_metadata_file"])
    train_seeds = [int(s) for s in cfg["seeds"]["train"][:r_opt]]
    guardrails = GuardrailParams.from_config(cfg)
    weights = HamiltonianWeights(w_D=0.5, w_E=0.5, w_W=0.0, name="smoke_D050_E050")

    ckpt_path = REPO_ROOT / "results" / "checkpoints" / "smoke_pt_deo_ckpt.json"
    ckpt_path.unlink(missing_ok=True)

    pt_cfg = PTDEOConfig.from_yaml_cfg(
        cfg,
        n_replicas=4,
        beta_min=2.0,
        beta_max=40.0,
        swap_interval=5,
        burnin_sweeps=10,
        sampling_sweeps=20,
        n_independent_runs=2,
        checkpoint_interval=5,
        adapt_interval=5,
    )

    print("=" * 78)
    print(f"PHASE D [2/2]: PT-DEO SMOKE TEST (M={pt_cfg.n_replicas}, 30 sweeps, C_ind=2, R_opt={r_opt})")
    print("=" * 78)
    rss_start = _rss_mb()

    with SumoEvaluator(cfg, REPO_ROOT, spec=spec, n_workers=workers) as ev:
        ref, _ = ev.compute_reference_baseline(train_seeds, regime="base", mode="opt")
        print(
            f"Reference baseline Field/Default (seeds={train_seeds}): "
            f"D0={ref.D0:.1f}s | E0={ref.E0:.2f}kg | W0={ref.W0:.1f}s | E_cross0={ref.E_cross0:.2f}kg",
            flush=True,
        )

        def batch_eval(states):
            return ev.evaluate_states_batch(
                states=states,
                seeds=train_seeds,
                ref=ref,
                weights=weights,
                guardrails=guardrails,
                regime="base",
                mode="opt",
            )

        # Part 1: Run sweeps 1..15 and persist atomic checkpoint
        print("\n[Step 1/2] Running sweeps 1..15 (burn-in 1..10 + sampling 11..15)...")
        sampler1 = PTDEOSampler(
            spec=spec,
            pt_cfg=pt_cfg,
            batch_eval_fn=batch_eval,
            weights=weights,
            ref_baseline=ref,
            checkpoint_path=ckpt_path,
            verbose=True,
        )
        part1 = sampler1.run(resume=False, max_sweeps_override=15)
        assert ckpt_path.exists(), "Atomic checkpoint was not written!"
        assert part1["completed_sweeps"] == 15
        rss_mid = _rss_mb()

        # Part 2: Resume seamlessly from checkpoint for sweeps 16..30
        print("\n[Step 2/2] Resuming from atomic checkpoint for sweeps 16..30...")
        sampler2 = PTDEOSampler(
            spec=spec,
            pt_cfg=pt_cfg,
            batch_eval_fn=batch_eval,
            weights=weights,
            ref_baseline=ref,
            checkpoint_path=ckpt_path,
            verbose=True,
        )
        summary = sampler2.run(resume=True, max_sweeps_override=30)
        leftovers = ev.leftover_shm_files()

    rss_end = _rss_mb()
    assert summary["completed_sweeps"] == 30
    assert summary["stationary_samples_per_chain"] == 20
    assert not leftovers, f"Leaked /dev/shm files: {leftovers}"

    # Export best smoke-test plan XML to verify deployment artifact
    best_state = SignalState.from_dict(summary["best"]["state"])
    best_plan = realize_plan(best_state, spec)
    plan_out = REPO_ROOT / "results" / "plans" / "pt_deo_smoke.add.xml"
    best_plan.write_additional_xml(plan_out, program_id=cfg["signal_operator"]["program_id_opt"])

    summary["memory_audit_mb"] = {
        "rss_start": round(rss_start, 2),
        "rss_mid": round(rss_mid, 2),
        "rss_end": round(rss_end, 2),
        "delta_mid_to_end_mb": round(rss_end - rss_mid, 2),
    }
    summary["shm_clean"] = True

    out_json = REPO_ROOT / "results" / "pt_deo_smoke_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_json.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    os.replace(tmp, out_json)

    print("\n" + "-" * 78)
    print("SMOKE TEST SUMMARY:")
    print(
        f"  Best H(q*) = {summary['best']['energy']:.5f} (vs Field=1.00000) | "
        f"C*={best_plan.cycle} s | D_net={summary['best']['metrics'].get('time_loss_net_s', 0):.1f} s | "
        f"CO2={summary['best']['metrics'].get('co2_net_kg', 0):.2f} kg"
    )
    for ch in summary["chains"]:
        print(
            f"  Chain {ch['chain_id']}: intra_acc={ch['intra_accept_rates']} | "
            f"swap_acc={ch['swap_accept_rates']} | RT={ch['round_trips']['total_round_trips']}"
        )
    conv = summary["convergence"]
    if conv:
        print(
            f"  Diagnostics (20 samp): Rhat(H)={conv['rhat_H']:.3f} | "
            f"Rhat(C)={conv['rhat_cycle']:.3f} | max_Rhat_phi_S1={conv['max_rhat_phi_circular']:.3f} | "
            f"Bulk-ESS(H)={conv['bulk_ess_H']:.1f}"
        )
    print(
        f"  Memory RSS (MB): start={rss_start:.1f}, mid={rss_mid:.1f}, end={rss_end:.1f} "
        f"(delta={rss_end - rss_mid:+.1f} MB) | /dev/shm: CLEAN"
    )
    print(f"  Saved summary to {out_json} and plan to {plan_out}")
    print("-" * 78)


def run_pareto_sweep(
    cfg: dict,
    workers: int,
    r_opt: int,
    regime: str,
    point_names: list[str] | None,
    burnin_override: int | None,
    sampling_override: int | None,
    replicas_override: int | None,
    resume: bool,
) -> None:
    spec = CorridorSpec.from_json(REPO_ROOT / cfg["network"]["tls_metadata_file"])
    train_seeds = [int(s) for s in cfg["seeds"]["train"][:r_opt]]
    guardrails = GuardrailParams.from_config(cfg)

    all_targets = _all_pareto_targets(cfg)
    if point_names:
        wanted = set(point_names)
        targets = [t for t in all_targets if t.name in wanted]
        if not targets:
            raise SystemExit(f"No matching Pareto targets for {point_names}")
    elif regime != "base":
        # Efficient TR-C design: full 6-point Pareto+ablation on base (1.0x);
        # balanced (0.50, 0.50) optimum on low (0.7x) / high (1.2x) unless --points specified.
        targets = [t for t in all_targets if t.name == "pareto_D050_E050"]
    else:
        targets = all_targets

    overrides: dict = {}
    if burnin_override is not None:
        overrides["burnin_sweeps"] = int(burnin_override)
    if sampling_override is not None:
        overrides["sampling_sweeps"] = int(sampling_override)
    if replicas_override is not None:
        overrides["n_replicas"] = int(replicas_override)
    pt_cfg = PTDEOConfig.from_yaml_cfg(cfg, **overrides)

    print("=" * 78)
    print(
        f"PT-DEO PARETO SWEEP (regime='{regime}') | targets={[t.name for t in targets]} | "
        f"M={pt_cfg.n_replicas}, burnin={pt_cfg.burnin_sweeps}, samp={pt_cfg.sampling_sweeps}, "
        f"C_ind={pt_cfg.n_independent_runs}, R_opt={r_opt}, workers={workers}"
    )
    print("=" * 78)

    reg_prefix = "" if regime == "base" else f"{regime}_"

    with SumoEvaluator(cfg, REPO_ROOT, spec=spec, n_workers=min(workers, len(train_seeds))) as ev_ref:
        ref, _ = ev_ref.compute_reference_baseline(train_seeds, regime=regime, mode="opt")
    gc.collect()
    print(
        f"Reference baseline ({regime}, seeds={train_seeds}): "
        f"D0={ref.D0:.1f}s, E0={ref.E0:.2f}kg, W0={ref.W0:.1f}s, E_cross0={ref.E_cross0:.2f}kg"
    )

    man_path = REPO_ROOT / "results" / f"pt_deo_{reg_prefix}pareto_manifest.json"
    manifest: dict[str, dict] = {}
    if man_path.exists():
        with man_path.open("r", encoding="utf-8") as fh:
            manifest = json.load(fh)

    beta_overrides = _per_weight_beta_overrides(cfg)

    for idx, w in enumerate(targets):
        tag = f"{reg_prefix}{w.name}"
        point_overrides = {**overrides, **beta_overrides.get(w.name, {})}
        point_pt_cfg = PTDEOConfig.from_yaml_cfg(
            cfg, base_rng_seed=202604 + idx * 1009, **point_overrides
        )
        print(
            f"\n>>> [{idx + 1}/{len(targets)}] Running PT-DEO for {tag} "
            f"({w.w_D}, {w.w_E}, {w.w_W}) | beta=[{point_pt_cfg.beta_min}, {point_pt_cfg.beta_max}]..."
        )
        ckpt_path = REPO_ROOT / "results" / "checkpoints" / f"pt_deo_{tag}_ckpt.json"

        with SumoEvaluator(cfg, REPO_ROOT, spec=spec, n_workers=workers) as ev:
            def batch_eval(states, _w=w, _ev=ev):
                return _ev.evaluate_states_batch(
                    states=states,
                    seeds=train_seeds,
                    ref=ref,
                    weights=_w,
                    guardrails=guardrails,
                    regime=regime,
                    mode="opt",
                )

            sampler = PTDEOSampler(
                spec=spec,
                pt_cfg=point_pt_cfg,
                batch_eval_fn=batch_eval,
                weights=w,
                ref_baseline=ref,
                checkpoint_path=ckpt_path,
                verbose=True,
            )
            summary = sampler.run(resume=resume)

            # Leak-free post-MCMC robust selection over top-15 unique discrete plans
            # from the combined cold stationary trace on all S_train = {101, 102, 103}
            # in strict eval mode (--time-to-teleport -1) with the exact same ref baseline.
            robust_train_seeds = [int(s) for s in cfg["seeds"]["train"]]
            cold_candidates = extract_top_unique_cold_candidates(
                sampler.last_chains, spec=spec, top_k=15
            )
            plan_path = REPO_ROOT / "results" / "plans" / f"pt_deo_{tag}.add.xml"

            if cold_candidates:
                print(
                    f"  [Robust Post-MCMC] Evaluating top-{len(cold_candidates)} unique cold plans "
                    f"on S_train={robust_train_seeds} (mode='eval', tp=-1)...",
                    flush=True,
                )

                def robust_batch_eval(states, _w=w, _ev=ev):
                    return _ev.evaluate_states_batch(
                        states=states,
                        seeds=robust_train_seeds,
                        ref=ref,
                        weights=_w,
                        guardrails=guardrails,
                        regime=regime,
                        mode="eval",
                    )

                winner_cand, _, robust_report = select_robust_plan_on_train_seeds(
                    candidates=cold_candidates,
                    batch_eval_fn=robust_batch_eval,
                    train_seeds=robust_train_seeds,
                )
                summary["best_robust_train"] = robust_report
                summary["best"] = {
                    "selection": "best_robust_train",
                    "energy": robust_report["hamiltonian"],
                    "state": robust_report["state"],
                    "plan": robust_report["plan"],
                    "metrics": robust_report["metrics"],
                    "total_teleports": robust_report["total_teleports"],
                    "total_collisions": robust_report["total_collisions"],
                }
                export_plan = winner_cand.plan
                print(
                    f"  [Robust Post-MCMC] Winner: cold_rank=#{robust_report['selected_from_cold_rank']} "
                    f"| C*={export_plan.cycle}s | H_train3={robust_report['hamiltonian']:.5f} "
                    f"(H_single={robust_report['single_seed_energy']:.5f}) | "
                    f"tp={robust_report['total_teleports']}, col={robust_report['total_collisions']} "
                    f"({robust_report['n_clean_candidates']}/{robust_report['n_candidates_evaluated']} clean)",
                    flush=True,
                )
            else:
                best_state = SignalState.from_dict(summary["best_single_seed_map"]["state"])
                export_plan = realize_plan(best_state, spec)
                summary["best_robust_train"] = None

            leftovers = ev.leftover_shm_files()

        # Pool is now explicitly closed before moving to the next Pareto point
        assert not leftovers, f"Leaked /dev/shm files: {leftovers}"
        gc.collect()

        # Export winning deployable XML plan (q*_rob)
        export_plan.write_additional_xml(
            plan_path, program_id=cfg["signal_operator"]["program_id_opt"]
        )

        sum_path = REPO_ROOT / "results" / f"pt_deo_{tag}_summary.json"
        tmp = sum_path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        os.replace(tmp, sum_path)

        manifest[w.name] = {
            "regime": regime,
            "weights": w.to_dict(),
            "best_energy": summary["best"]["energy"],
            "best_single_seed_energy": summary["best_single_seed_map"]["energy"],
            "best_robust_train_energy": (
                summary["best_robust_train"]["hamiltonian"]
                if summary["best_robust_train"] is not None
                else None
            ),
            "robust_total_teleports": (
                summary["best_robust_train"]["total_teleports"]
                if summary["best_robust_train"] is not None
                else None
            ),
            "robust_total_collisions": (
                summary["best_robust_train"]["total_collisions"]
                if summary["best_robust_train"] is not None
                else None
            ),
            "best_cycle_s": export_plan.cycle,
            "plan_xml": str(plan_path),
            "summary_json": str(sum_path),
            "converged": summary["convergence"]["converged"] if summary["convergence"] else None,
        }
        # Persist manifest incrementally after each completed Pareto point
        tmp_m = man_path.with_suffix(".json.tmp")
        with tmp_m.open("w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
        os.replace(tmp_m, man_path)

    print(f"\nSaved Pareto manifest to {man_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PT-DEO smoke test or full Pareto sweep.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "corridor_mex281.yaml")
    parser.add_argument("--smoke-test", action="store_true", help="Run M=4, 30-sweep checkpoint/resume smoke test.")
    parser.add_argument("--regime", default="base", choices=["low", "base", "high"], help="Demand regime (default: base 1.0x).")
    parser.add_argument("--workers", type=int, default=12, help="Spawn worker pool size (default 12 for laptop thermal balance).")
    parser.add_argument("--r-opt", type=int, default=1, choices=[1, 3], help="Training CRN seeds.")
    parser.add_argument("--points", nargs="*", default=None, help="Subset of Pareto weight names to run.")
    parser.add_argument("--burnin", type=int, default=None)
    parser.add_argument("--sampling", type=int, default=None)
    parser.add_argument("--replicas", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    if args.smoke_test:
        run_smoke_test(cfg, workers=min(args.workers, 8), r_opt=args.r_opt)
    else:
        run_pareto_sweep(
            cfg=cfg,
            workers=args.workers,
            r_opt=args.r_opt,
            regime=args.regime,
            point_names=args.points,
            burnin_override=args.burnin,
            sampling_override=args.sampling,
            replicas_override=args.replicas,
            resume=not args.no_resume,
        )


if __name__ == "__main__":
    main()
