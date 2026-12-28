#!/usr/bin/env python3
"""Phase B Pipeline: Build MEX-281 Network, Demand Scenarios, and GEH Calibration.

Executes end-to-end:
  1. Corridor OSM extraction & 2-pass `netconvert` compilation -> `data/network/canek.net.xml`
  2. Network inspection & spatial TLS audit -> `tls_metadata.json`, `edge_partitions.json`
  3. Stochastic heterogeneous demand generation across [0, 4500] s + 100% `duarouter` check
  4. Macroscopic GEH calibration (`sumolib.statistics.geh`) & active-TLS flow audit ->
     `results/calibration_geh.json`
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

from src.build_scenarios import (
    compile_corridor_network,
    generate_all_demand_scenarios,
    run_geh_and_tls_flow_audit,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MEX-281 SUMO network and calibrate GEH.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "corridor_mex281.yaml",
        help="Path to corridor YAML configuration.",
    )
    parser.add_argument("--force-net", action="store_true", help="Re-download/recompile network.")
    parser.add_argument("--force-demand", action="store_true", help="Regenerate all route files.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker count (spawn).")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    print("=" * 78)
    print("PHASE B: MEX-281 NETWORK CONSTRUCTION, DEMAND GENERATION & GEH CALIBRATION")
    print("=" * 78)

    # 1. Build & audit network
    print("[1/3] Building MEX-281 corridor network and auditing TLS topology...")
    net_path, spec, partitions, net_audit = compile_corridor_network(
        cfg=cfg,
        repo_root=REPO_ROOT,
        force=args.force_net,
    )
    print(
        f"  Network: {net_path} | EB={partitions['corridor_length_eb_km']} km, "
        f"WB={partitions['corridor_length_wb_km']} km"
    )
    print(
        f"  Edges: total={partitions['total_drivable_edges']} | "
        f"E_main={partitions['num_main_edges']} | E_cross={partitions['num_cross_edges']}"
    )
    print(
        f"  Active TLS: N={spec.num_intersections} | C_min={spec.c_min} s, C_max={spec.c_max} s | "
        f"min pairwise dist={net_audit['min_pairwise_tls_distance_m']} m "
        f"(spatial_audit={net_audit['spatial_audit_passed']})"
    )

    # 2. Generate all seeded demand scenarios across [0, 4500] s
    print("\n[2/3] Generating seeded heterogeneous demand [0, 4500] s via duarouter...")
    demand_summary = generate_all_demand_scenarios(
        cfg=cfg,
        repo_root=REPO_ROOT,
        net_path=net_path,
        spec=spec,
        partitions=partitions,
        max_workers=args.workers,
        force=args.force_demand,
    )
    print(
        f"  Route files: {demand_summary['num_route_files']} | "
        f"duarouter compiled: {demand_summary['total_compiled']}/{demand_summary['total_trips']} "
        f"({100.0 * demand_summary['duarouter_validation_rate']:.2f}%)"
    )

    # 3. Run macroscopic GEH calibration & active-TLS flow audit
    print("\n[3/3] Running macroscopic GEH calibration & active-TLS flow audit [900, 4500] s...")
    cal_report = run_geh_and_tls_flow_audit(
        cfg=cfg,
        repo_root=REPO_ROOT,
        net_path=net_path,
        spec=spec,
        partitions=partitions,
        max_workers=min(args.workers, len(cfg["seeds"]["calibration"])),
    )

    geh = cal_report["geh"]
    print("\n  SICT GEH Calibration Summary:")
    for st_name, st_data in geh["stations"].items():
        status = "PASS" if st_data["passed"] else "FAIL"
        print(
            f"    {st_name:<18s} | Mod={st_data['modeled_veh_h']:7.1f} | "
            f"Obs={st_data['observed_veh_h']:7.1f} | GEH={st_data['geh']:5.2f} [{status}]"
        )
    print(
        f"    GLOBAL             | Mean GEH={geh['mean_station_geh']:.2f} | "
        f"Agg GEH={geh['aggregate_geh']:.2f} | "
        f"Overall={'PASS' if geh['passed'] else 'FAIL'}"
    )

    print("\n  Active TLS Flow Audit (West -> East):")
    for row in cal_report["tls_flow_audit"]:
        st = "PASS" if row["passed"] else "FAIL"
        print(
            f"    [{row['order_index']:02d}] {row['tls_id']:<38s} | P={row['num_phases']} "
            f"L={row['lost_time_s']:2d}s | main={row['main_inflow_veh_h']:6.1f} | "
            f"cross={row['cross_inflow_veh_h']:5.1f} veh/h [{st}]"
        )

    # Save full JSON report atomically
    out_report = {
        "network_audit": net_audit,
        "demand_summary": demand_summary,
        "calibration": cal_report,
    }
    report_path = REPO_ROOT / "results" / "calibration_geh.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = report_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(out_report, fh, indent=2)
    os.replace(tmp_path, report_path)
    print(f"\nSaved calibration report to {report_path}")

    if not geh["passed"]:
        raise SystemExit("ERROR: Macroscopic GEH calibration thresholds NOT met!")
    if not cal_report["all_tls_nonzero_flow"]:
        raise SystemExit("ERROR: One or more active TLS failed non-zero flow audit!")
    if demand_summary["duarouter_validation_rate"] < 1.0:
        raise SystemExit("ERROR: duarouter validation rate < 100%!")

    print("\nPHASE B COMPLETE: Network, 100% routes, TLS audit, and GEH calibration PASSED.")


if __name__ == "__main__":
    main()
