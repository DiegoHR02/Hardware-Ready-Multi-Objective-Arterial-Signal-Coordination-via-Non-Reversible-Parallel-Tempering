#!/usr/bin/env python3
"""Phase E Pipeline: Paired 30-Seed Evaluation, IDM Robustness & TR-C Report Generation.

Evaluates all baselines (`Field`, `Webster-Isolated`, `Webster-Coordinated`,
`Actuated`, `Max-Pressure`) plus all available `PT-DEO` Pareto/ablation plans
under strict `--time-to-teleport -1` with full FCD analytics (`stops`, `TTC < 1.5 s`,
`PET < 1.5 s`, `MBRF`), paired Friedman + Wilcoxon-Holm tests, ballistic IDM
out-of-sample robustness, CSV/LaTeX tables, and 300 dpi figures.

Supports `--n-seeds` (default 30 for full publication run; e.g. `--n-seeds 3` for
a rapid end-to-end verification of the entire Phase E reporting pipeline).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baselines import generate_all_baseline_plans
from src.evaluate_30seeds import (
    compute_statistical_summary,
    evaluate_controllers_paired,
)
from src.reporting import generate_all_trc_outputs
from src.signal_operator import CorridorSpec


def _discover_controllers_for_regime(
    repo_root: Path,
    baseline_manifest: dict[str, dict[str, str]],
    regime: str,
    include_max_pressure: bool = True,
) -> dict[str, dict[str, str | None]]:
    """Build ordered controller registry combining all 5 baselines + available PT-DEO plans."""
    ctrls: dict[str, dict[str, str | None]] = {
        "Field": {"kind": "field", "xml_path": None},
        "Webster-Isolated": {
            "kind": "static_xml",
            "xml_path": baseline_manifest[regime]["Webster-Isolated"],
        },
        "Webster-Coordinated": {
            "kind": "static_xml",
            "xml_path": baseline_manifest[regime]["Webster-Coordinated"],
        },
        "Actuated": {
            "kind": "static_xml",
            "xml_path": baseline_manifest[regime]["Actuated"],
        },
    }
    if include_max_pressure:
        ctrls["Max-Pressure"] = {"kind": "max_pressure", "xml_path": None}

    plans_dir = repo_root / "results" / "plans"
    pareto_manifest_path = repo_root / "results" / "pt_deo_pareto_manifest.json"
    if pareto_manifest_path.exists():
        with pareto_manifest_path.open("r", encoding="utf-8") as fh:
            pman = json.load(fh)
        for name, entry in pman.items():
            pxml = Path(entry["plan_xml"])
            if pxml.exists():
                # On base (1.0x), include full Pareto front; on 0.7x/1.2x, test transferability
                # of both the balanced 1.0x plan (D050_E050) and the non-dominated 1.0x winner (D000_E100).
                if regime == "base" or name in ("pareto_D050_E050", "pareto_D000_E100"):
                    label = f"PT-DEO-{name}" if regime == "base" else f"PT-DEO-{name}(1.0x-xfer)"
                    ctrls[label] = {"kind": "static_xml", "xml_path": str(pxml)}
    else:
        smoke_xml = plans_dir / "pt_deo_smoke.add.xml"
        if smoke_xml.exists():
            ctrls["PT-DEO-smoke"] = {"kind": "static_xml", "xml_path": str(smoke_xml)}

    # Also include regime-specific PT-DEO plan (e.g. optimized directly on low 0.7x or high 1.2x) if present
    if regime != "base":
        reg_man_path = repo_root / "results" / f"pt_deo_{regime}_pareto_manifest.json"
        if reg_man_path.exists():
            with reg_man_path.open("r", encoding="utf-8") as fh:
                rman = json.load(fh)
            for name, entry in rman.items():
                pxml = Path(entry["plan_xml"])
                if pxml.exists():
                    ctrls[f"PT-DEO-{name}({regime})"] = {"kind": "static_xml", "xml_path": str(pxml)}

    return ctrls


def _load_or_run_scenario(
    raw_csv: Path,
    expected_controllers: list[str],
    test_seeds: list[int],
    skip_existing: bool,
    run_fn,
) -> pd.DataFrame:
    """Reuse an already completed scenario CSV when --skip-existing is set, else run and write atomically."""
    if skip_existing and raw_csv.exists():
        df_cached = pd.read_csv(raw_csv)
        expected_n = len(expected_controllers) * len(test_seeds)
        if (
            len(df_cached) == expected_n
            and set(df_cached["controller"].unique()) == set(expected_controllers)
            and set(int(s) for s in df_cached["seed"].unique()) == set(test_seeds)
        ):
            print(f"  [SKIP-EXISTING] Reusing completed {raw_csv.name} ({len(df_cached)} rows).")
            return df_cached
        print(
            f"  [SKIP-EXISTING] Existing {raw_csv.name} incomplete "
            f"({len(df_cached)} vs {expected_n} rows); re-running."
        )
    df_out = run_fn()
    tmp = raw_csv.with_suffix(".csv.tmp")
    df_out.to_csv(tmp, index=False)
    os.replace(tmp, raw_csv)
    return df_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase E 30-seed paired evaluation and TR-C reporting.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "corridor_mex281.yaml")
    parser.add_argument("--n-seeds", type=int, default=30, help="Number of independent test seeds (up to 30).")
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=["low", "base", "high"],
        choices=["low", "base", "high"],
        help="Demand regimes to evaluate (low=0.7x, base=1.0x, high=1.2x).",
    )
    parser.add_argument("--skip-krauss", action="store_true", help="Skip primary Krauss hv=8%% regime evaluations.")
    parser.add_argument("--skip-idm", action="store_true", help="Skip IDM out-of-sample robustness check.")
    parser.add_argument("--skip-heavy15", action="store_true", help="Skip 15%% heavy-vehicle sensitivity.")
    parser.add_argument("--skip-max-pressure", action="store_true", help="Skip online Max-Pressure baseline.")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse existing complete per-scenario CSV files in results/tables/ instead of re-running.",
    )
    parser.add_argument("--archive-fcd", action="store_true", help="Also archive per-seed FCD as .csv.gz.")
    parser.add_argument(
        "--idm-step-length",
        type=float,
        default=0.25,
        help="Simulation step length (s) for ballistic IDM robustness runs (default 0.25 to match vtypes_idm stepping).",
    )
    parser.add_argument("--workers", type=int, default=12, help="Spawn worker pool size (default 12).")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    spec = CorridorSpec.from_json(REPO_ROOT / cfg["network"]["tls_metadata_file"])
    test_seeds = [int(s) for s in cfg["seeds"]["test"][: args.n_seeds]]
    heavy_base = float(cfg["sict"]["heavy_share_base"])
    alpha = float(cfg["evaluation"]["significance_alpha"])
    dpi = int(cfg["evaluation"]["figure_dpi"])
    kappa_cross = float(cfg["hamiltonian"]["guardrails"]["kappa_cross"])

    tables_dir = REPO_ROOT / "results" / "tables"
    figs_dir = REPO_ROOT / "results" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    # Ensure baseline XMLs exist for all requested regimes
    baseline_manifest = generate_all_baseline_plans(
        cfg=cfg,
        repo_root=REPO_ROOT,
        spec=spec,
        regimes=args.regimes,
        heavy_share=heavy_base,
    )

    print("=" * 78)
    print(f"PHASE E: PAIRED EVALUATION ({len(test_seeds)} TEST SEEDS) & TR-C REPORT")
    print("=" * 78)
    print(f"Test seeds: {test_seeds[0]}..{test_seeds[-1]} (K={len(test_seeds)}) | Regimes: {args.regimes}")

    df_base_krauss: pd.DataFrame | None = None
    df_base_idm: pd.DataFrame | None = None

    if not args.skip_krauss:
        for regime in args.regimes:
            ctrls = _discover_controllers_for_regime(
                REPO_ROOT,
                baseline_manifest,
                regime=regime,
                include_max_pressure=not args.skip_max_pressure,
            )
            raw_csv = tables_dir / f"eval_per_seed_{regime}_krauss_hv08.csv"
            print(
                f"\n>>> Evaluating regime='{regime}' (Krauss, hv=8%) across "
                f"{len(ctrls)} controllers x {len(test_seeds)} seeds..."
            )
            df_reg = _load_or_run_scenario(
                raw_csv=raw_csv,
                expected_controllers=list(ctrls.keys()),
                test_seeds=test_seeds,
                skip_existing=args.skip_existing,
                run_fn=lambda _ctrls=ctrls, _reg=regime: evaluate_controllers_paired(
                    cfg=cfg,
                    repo_root=REPO_ROOT,
                    spec=spec,
                    controllers=_ctrls,
                    seeds=test_seeds,
                    regime=_reg,
                    heavy_share=heavy_base,
                    vtypes="krauss",
                    n_workers=args.workers,
                    archive_fcd_csv_gz=args.archive_fcd,
                ),
            )

            sum_df, _ = compute_statistical_summary(df_reg, alpha=alpha)
            sum_df.insert(0, "regime", regime)
            sum_df.insert(1, "vtypes", "krauss")
            sum_csv = tables_dir / f"summary_{regime}_krauss_hv08.csv"
            tmp_s = sum_csv.with_suffix(".csv.tmp")
            sum_df.to_csv(tmp_s, index=False)
            os.replace(tmp_s, sum_csv)

            if regime == "base":
                df_base_krauss = df_reg

            # Print concise console summary on D_net, CO2_net, Stops, and Throughput/Waiting
            sub_d = sum_df[sum_df["metric"] == "time_loss_net_s"]
            sub_e = sum_df[sum_df["metric"] == "co2_net_kg"]
            sub_s = sum_df[sum_df["metric"] == "stops_total"]
            sub_i = sum_df[sum_df["metric"] == "delta_inserted"]
            sub_w = sum_df[sum_df["metric"] == "waiting_end"]
            print(f"  [{regime}] Median summary:")
            for ctrl in ctrls:
                rd = sub_d[sub_d["controller"] == ctrl].iloc[0]
                re = sub_e[sub_e["controller"] == ctrl].iloc[0]
                rs = sub_s[sub_s["controller"] == ctrl].iloc[0]
                ri = sub_i[sub_i["controller"] == ctrl].iloc[0]
                rw = sub_w[sub_w["controller"] == ctrl].iloc[0]
                print(
                    f"    {ctrl:<26s} | D_net={rd['median']:9.1f} ({rd['pct_vs_field']:+5.1f}%) | "
                    f"CO2={re['median']:7.1f} ({re['pct_vs_field']:+5.1f}%) | Stops={rs['median']:6.0f} | "
                    f"Ins={ri['median']:5.0f} WaitEnd={rw['median']:4.0f}"
                )

    # 15% Heavy-vehicle sensitivity at base (1.0x)
    if (not args.skip_heavy15) and ("base" in args.regimes):
        ctrls_base = _discover_controllers_for_regime(
            REPO_ROOT, baseline_manifest, regime="base", include_max_pressure=not args.skip_max_pressure
        )
        raw_hv15 = tables_dir / "eval_per_seed_base_krauss_hv15.csv"
        print(
            f"\n>>> Evaluating heavy-vehicle sensitivity (base 1.0x, Krauss, hv=15%) "
            f"across {len(ctrls_base)} controllers x {len(test_seeds)} seeds..."
        )
        df_hv15 = _load_or_run_scenario(
            raw_csv=raw_hv15,
            expected_controllers=list(ctrls_base.keys()),
            test_seeds=test_seeds,
            skip_existing=args.skip_existing,
            run_fn=lambda: evaluate_controllers_paired(
                cfg=cfg,
                repo_root=REPO_ROOT,
                spec=spec,
                controllers=ctrls_base,
                seeds=test_seeds,
                regime="base",
                heavy_share=0.15,
                vtypes="krauss",
                n_workers=args.workers,
                archive_fcd_csv_gz=args.archive_fcd,
            ),
        )
        sum_hv15, _ = compute_statistical_summary(df_hv15, alpha=alpha)
        sum_hv15.insert(0, "regime", "base_hv15")
        sum_hv15.insert(1, "vtypes", "krauss")
        sum_hv15_path = tables_dir / "summary_base_krauss_hv15.csv"
        tmp_h = sum_hv15_path.with_suffix(".csv.tmp")
        sum_hv15.to_csv(tmp_h, index=False)
        os.replace(tmp_h, sum_hv15_path)

    # Out-of-sample ballistic IDM robustness check at base (1.0x)
    if (not args.skip_idm) and ("base" in args.regimes):
        ctrls_idm = _discover_controllers_for_regime(
            REPO_ROOT, baseline_manifest, regime="base", include_max_pressure=not args.skip_max_pressure
        )
        raw_idm = tables_dir / "eval_per_seed_base_idm_hv08.csv"
        print(
            f"\n>>> Evaluating out-of-sample ballistic IDM robustness (base 1.0x, hv=8%, step={args.idm_step_length}s) "
            f"across {len(ctrls_idm)} controllers x {len(test_seeds)} seeds..."
        )
        df_base_idm = _load_or_run_scenario(
            raw_csv=raw_idm,
            expected_controllers=list(ctrls_idm.keys()),
            test_seeds=test_seeds,
            skip_existing=args.skip_existing,
            run_fn=lambda: evaluate_controllers_paired(
                cfg=cfg,
                repo_root=REPO_ROOT,
                spec=spec,
                controllers=ctrls_idm,
                seeds=test_seeds,
                regime="base",
                heavy_share=heavy_base,
                vtypes="idm",
                n_workers=args.workers,
                archive_fcd_csv_gz=args.archive_fcd,
                step_length_override=float(args.idm_step_length),
            ),
        )
        sum_idm, _ = compute_statistical_summary(df_base_idm, alpha=alpha)
        sum_idm.insert(0, "regime", "base")
        sum_idm.insert(1, "vtypes", "idm")
        sum_idm_path = tables_dir / "summary_base_idm_hv08.csv"
        tmp_i = sum_idm_path.with_suffix(".csv.tmp")
        sum_idm.to_csv(tmp_i, index=False)
        os.replace(tmp_i, sum_idm_path)

    # Merge all available per-scenario summary CSVs on disk so running regimes separately never loses prior runs
    canonical_summaries = [
        tables_dir / "summary_low_krauss_hv08.csv",
        tables_dir / "summary_base_krauss_hv08.csv",
        tables_dir / "summary_high_krauss_hv08.csv",
        tables_dir / "summary_base_krauss_hv15.csv",
        tables_dir / "summary_base_idm_hv08.csv",
    ]
    existing_summaries = [pd.read_csv(p) for p in canonical_summaries if p.exists()]
    if existing_summaries:
        merged_path = tables_dir / "summary_all_regimes.csv"
        tmp_all = merged_path.with_suffix(".csv.tmp")
        pd.concat(existing_summaries, ignore_index=True).to_csv(tmp_all, index=False)
        os.replace(tmp_all, merged_path)

    # Generate the complete TR-C publication suite (6 figures + 7 booktabs LaTeX tables)
    pub_out = generate_all_trc_outputs(
        repo_root=REPO_ROOT,
        config_path=args.config,
        alpha=alpha,
        dpi=dpi,
    )
    print(f"\nGenerated {len(pub_out['figures'])} publication figures ({dpi} dpi):")
    for fp in pub_out["figures"]:
        print(f"  -> {fp}")
    print(f"Generated {len(pub_out['tables'])} Overleaf-ready booktabs LaTeX tables:")
    for tp in pub_out["tables"]:
        print(f"  -> {tp}")

    # Verify /dev/shm cleanliness
    shm_dir = Path(cfg["simulation"]["shm_dir"])
    leftovers = sorted(p.name for p in shm_dir.iterdir()) if shm_dir.exists() else []
    assert not leftovers, f"Leaked /dev/shm files after Phase E: {leftovers}"
    print(f"\nPHASE E COMPLETE: CSV tables, LaTeX tables, and {dpi} dpi figures generated (/dev/shm clean).")


if __name__ == "__main__":
    main()
