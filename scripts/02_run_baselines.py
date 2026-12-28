#!/usr/bin/env python3
"""Phase D Script 1: Generate & Verify All 5 Baseline Signal Controllers.

Generates deterministic `.add.xml` baseline plans for every demand regime
(`low` 0.7x, `base` 1.0x, `high` 1.2x) strictly from training seed 101 (zero
leakage from the 30 independent test seeds), and runs a verification evaluation
on seed 101 (`base` 1.0x) comparing:
  1. Field/Default
  2. Webster-Isolated (`tlsCycleAdaptation.py`)
  3. Webster-Coordinated (`tlsCycleAdaptation.py -u` + `tlsCoordinator.py`)
  4. Actuated (native SUMO `type="actuated"` with E1 detectors & identical g_min)
  5. Max-Pressure (online `libsumo` Varaiya/RESCO differential queue pressure)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baselines import evaluate_max_pressure_seeds, generate_all_baseline_plans
from src.signal_operator import CorridorSpec
from src.sumo_evaluator import SumoEvaluator


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and verify all MEX-281 baselines.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "corridor_mex281.yaml",
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    spec = CorridorSpec.from_json(REPO_ROOT / cfg["network"]["tls_metadata_file"])
    regimes = tuple(cfg["demand"]["regimes"].keys())
    heavy_base = float(cfg["sict"]["heavy_share_base"])
    train_seed = int(cfg["seeds"]["train"][0])

    print("=" * 78)
    print("PHASE D [1/2]: GENERATING & VERIFYING BASELINE CONTROLLERS")
    print("=" * 78)

    manifest = generate_all_baseline_plans(
        cfg=cfg,
        repo_root=REPO_ROOT,
        spec=spec,
        regimes=regimes,
        heavy_share=heavy_base,
    )
    print("Generated baseline .add.xml plans:")
    for reg, entries in manifest.items():
        for name, path in entries.items():
            print(f"  [{reg:<4s}] {name:<22s} -> {Path(path).name}")

    # Verify all 5 baselines on training seed 101 at base (1.0x)
    print(f"\nVerifying all 5 baselines on training seed={train_seed} (base 1.0x, [900, 4500] s)...")
    summary: dict[str, dict[str, float | int]] = {}
    with SumoEvaluator(cfg, REPO_ROOT, spec=spec, n_workers=min(args.workers, 4)) as ev:
        m_field = ev.evaluate_plan_seeds(None, [train_seed], regime="base", mode="eval")[0]
        summary["Field"] = m_field.to_dict()

        for bname in ("Webster-Isolated", "Webster-Coordinated", "Actuated"):
            add_file = manifest["base"][bname]
            m = ev.evaluate_plan_seeds(
                None,
                [train_seed],
                regime="base",
                mode="eval",
                extra_additional_files=[add_file],
            )[0]
            summary[bname] = m.to_dict()
        leftovers_static = ev.leftover_shm_files()

    m_mp = evaluate_max_pressure_seeds(
        cfg=cfg,
        repo_root=REPO_ROOT,
        spec=spec,
        seeds=[train_seed],
        regime="base",
        heavy_share=heavy_base,
        mode="eval",
        n_workers=1,
    )[0]
    summary["Max-Pressure"] = m_mp.to_dict()

    print(
        f"\n  {'Controller':<22s} | {'D_net (s)':>11s} | {'CO2 (kg)':>9s} | "
        f"{'W_net (s)':>11s} | {'Spd (m/s)':>9s} | {'tp':>3s} | {'col':>3s}"
    )
    print("  " + "-" * 80)
    for name, d in summary.items():
        print(
            f"  {name:<22s} | {d['time_loss_net_s']:11.1f} | {d['co2_net_kg']:9.2f} | "
            f"{d['waiting_net_s']:11.1f} | {d['speed_net_mps']:9.2f} | "
            f"{d['delta_teleports']:3d} | {d['delta_collisions']:3d}"
        )

    assert not leftovers_static, f"Leaked /dev/shm files: {leftovers_static}"

    out_path = REPO_ROOT / "results" / "baselines_train_check.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump({"manifest": manifest, "seed101_base_check": summary}, fh, indent=2)
    os.replace(tmp, out_path)
    print(f"\nSaved baseline verification report to {out_path} (/dev/shm clean).")


if __name__ == "__main__":
    main()
