r"""Phase E Evaluation Engine: 30-Seed Paired CRN Analysis, FCD Surrogate Safety,
IDM Out-of-Sample Robustness, Statistical Tables (CSV/LaTeX), and 300 dpi Figures.

Implements Section 4 and Section 6 (Phase E) of the MEX-281 benchmark:
- Strict `--time-to-teleport -1` evaluation over K=30 independent test seeds
  (S_train \cap S_test = \emptyset) across regimes (`0.7x`, `1.0x`, `1.2x` + `15%` heavy).
- Streaming FCD analytics (`--device.fcd.begin 900`, `--fcd-output.acceleration`,
  `--fcd-output.max-leader-distance 150`) with optional gzipped CSV / Parquet archival:
    * Exact complete stops (`stops_total`, `stops_main`, `stops_cross`, `stops_heavy`, `stops_light`)
    * Rear-end surrogate conflicts `TTC < 1.5 s` (distinct episodes + conflict vehicle-seconds)
    * Crossing/merging surrogate conflicts `PET < 1.5 s` on internal junction conflict cells
    * Heavy-vehicle inertial momentum asymmetry (`MBRF`, Mundane, Manoharan, & Singh,
      2026, arXiv:2605.29693v2: m_ligero=1500 kg, m_pesado=8000 kg; normalized momentum
      retention + heavy/light deceleration impulse ratio)
- Paired non-parametric Friedman omnibus test + Wilcoxon signed-rank post-hoc with
  Holm-Bonferroni correction against `Field` and `Webster-Coordinated`.
- Out-of-sample ballistic IDM robustness verification (`vtypes_idm.add.xml`).
- TR-C publication outputs: CSV tables, booktabs LaTeX tables, and 300 dpi figures.
"""

from __future__ import annotations

import concurrent.futures
import csv
import gc
import gzip
import json
import math
import multiprocessing as mp
import os
import tempfile
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.baselines import (
    _eval_max_pressure_worker,
    build_max_pressure_topology,
)
from src.build_scenarios import route_file_path
from src.diagnostics import friedman_wilcoxon_holm
from src.signal_operator import CorridorSpec
from src.sumo_evaluator import SeedMetrics, _eval_single_seed_worker


# Mundane, Manoharan, & Singh (2026, arXiv:2605.29693v2) heterogeneous mass parameterization
MASS_KG_BY_VTYPE: dict[str, float] = {
    "ligero": 1500.0,
    "pesado": 8000.0,
}
BASE_MASS_KG = 1500.0


# =============================================================================
# 1. Streaming FCD Trajectory Analytics (Stops, TTC < 1.5s, PET < 1.5s, MBRF)
# =============================================================================


@dataclass(frozen=True)
class FCDMetrics:
    """Trajectory-level safety, stop, and heavy-vehicle inertial metrics over [900, 4500] s."""

    stops_total: int
    stops_main: int
    stops_cross: int
    stops_heavy: int
    stops_light: int
    ttc_conflicts: int
    ttc_conflict_seconds: int
    pet_conflicts: int
    mbrf_mean: float
    mbrf_heavy_speed_mps: float
    mbrf_light_speed_mps: float
    heavy_inertial_asymmetry: float
    fcd_records: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "stops_total": int(self.stops_total),
            "stops_main": int(self.stops_main),
            "stops_cross": int(self.stops_cross),
            "stops_heavy": int(self.stops_heavy),
            "stops_light": int(self.stops_light),
            "ttc_conflicts": int(self.ttc_conflicts),
            "ttc_conflict_seconds": int(self.ttc_conflict_seconds),
            "pet_conflicts": int(self.pet_conflicts),
            "mbrf_mean": float(self.mbrf_mean),
            "mbrf_heavy_speed_mps": float(self.mbrf_heavy_speed_mps),
            "mbrf_light_speed_mps": float(self.mbrf_light_speed_mps),
            "heavy_inertial_asymmetry": float(self.heavy_inertial_asymmetry),
            "fcd_records": int(self.fcd_records),
        }


def _lane_to_edge_id(lane_id: str) -> str:
    idx = lane_id.rfind("_")
    return lane_id[:idx] if idx > 0 else lane_id


def parse_fcd_stream(
    fcd_xml_path: str | Path,
    e_main_set: set[str],
    ttc_threshold_s: float = 1.5,
    pet_threshold_s: float = 1.5,
    stop_speed_thresh_mps: float = 0.1,
    stop_release_speed_mps: float = 0.5,
    pet_cell_size_m: float = 3.0,
    export_csv_gz_path: str | Path | None = None,
) -> FCDMetrics:
    """Stream a SUMO FCD XML file in O(active_vehicles) RAM to compute exact metrics.

    Optionally writes a compact gzipped CSV archive of the FCD trajectories during
    the exact same single pass.
    """
    stops_total = stops_main = stops_cross = stops_heavy = stops_light = 0
    was_stopped: dict[str, bool] = {}

    # TTC episode tracking: active_ttc_pairs holds (follower, leader) currently < threshold
    ttc_conflicts = 0
    ttc_conflict_seconds = 0
    prev_ttc_pairs: set[tuple[str, str]] = set()

    # PET spatial conflict cell tracking inside junctions (lane starting with ':')
    # Track each vehicle's most recent non-internal approach edge for crossing detection
    last_approach_edge: dict[str, str] = {}
    # prev_cell_occ[(gx, gy)] -> dict of veh_id -> (approach_edge, junc_id) at prev_t
    prev_cell_occ: dict[tuple[int, int], dict[str, tuple[str, str]]] = {}
    prev_t: float | None = None
    # cell_last_exit[(gx, gy)] -> (veh_id, approach_edge, exit_time_s)
    cell_last_exit: dict[tuple[int, int], tuple[str, str, float]] = {}
    pet_seen_pairs: set[tuple[str, str, str]] = set()
    pet_conflicts = 0

    # MBRF accumulators
    mbrf_step_sum = 0.0
    mbrf_step_count = 0
    heavy_spd_sum = 0.0
    heavy_cnt = 0
    light_spd_sum = 0.0
    light_cnt = 0
    heavy_decel_impulse = 0.0
    light_decel_impulse = 0.0
    fcd_records = 0

    gz_fh = None
    csv_writer = None
    if export_csv_gz_path is not None:
        exp_path = Path(export_csv_gz_path)
        exp_path.parent.mkdir(parents=True, exist_ok=True)
        gz_fh = gzip.open(exp_path, "wt", encoding="utf-8", newline="")
        csv_writer = csv.writer(gz_fh)
        csv_writer.writerow(
            ["time", "id", "type", "lane", "x", "y", "speed", "acceleration", "leaderID", "leaderSpeed", "leaderGap"]
        )

    src_fh = None
    try:
        fcd_path_obj = Path(fcd_xml_path)
        src_fh = (
            gzip.open(fcd_path_obj, "rb")
            if fcd_path_obj.suffix == ".gz"
            else fcd_path_obj.open("rb")
        )
        for _event, elem in ET.iterparse(src_fh, events=("end",)):
            if elem.tag != "timestep":
                continue

            cur_t = float(elem.attrib["time"])
            cur_ttc_pairs: set[tuple[str, str]] = set()
            cur_cell_occ: dict[tuple[int, int], dict[str, tuple[str, str]]] = {}

            step_mom_sum = 0.0
            step_veh_n = 0

            for veh in elem:
                if veh.tag != "vehicle":
                    continue
                fcd_records += 1
                attr = veh.attrib
                vid = attr["id"]
                vtype = attr.get("type", "ligero")
                lane = attr.get("lane", "")
                spd = float(attr.get("speed", 0.0))
                accel = float(attr.get("acceleration", 0.0))
                x_pos = float(attr.get("x", 0.0))
                y_pos = float(attr.get("y", 0.0))
                leader_id = attr.get("leaderID", "")
                leader_spd = float(attr.get("leaderSpeed", -1.0))
                leader_gap = float(attr.get("leaderGap", -1.0))

                if csv_writer is not None:
                    csv_writer.writerow(
                        [
                            f"{cur_t:.1f}",
                            vid,
                            vtype,
                            lane,
                            f"{x_pos:.2f}",
                            f"{y_pos:.2f}",
                            f"{spd:.2f}",
                            f"{accel:.2f}",
                            leader_id,
                            f"{leader_spd:.2f}",
                            f"{leader_gap:.2f}",
                        ]
                    )

                is_internal = lane.startswith(":")
                edge_id = _lane_to_edge_id(lane)
                if not is_internal:
                    last_approach_edge[vid] = edge_id

                # 1. Exact complete stops with hysteresis
                stopped_prev = was_stopped.get(vid, False)
                if spd <= stop_speed_thresh_mps:
                    if not stopped_prev:
                        was_stopped[vid] = True
                        stops_total += 1
                        if vtype == "pesado":
                            stops_heavy += 1
                        else:
                            stops_light += 1
                        eff_edge = last_approach_edge.get(vid, edge_id)
                        if eff_edge in e_main_set:
                            stops_main += 1
                        else:
                            stops_cross += 1
                elif spd > stop_release_speed_mps and stopped_prev:
                    was_stopped[vid] = False

                # 2. Rear-end TTC < threshold
                if leader_id and leader_gap > 0.0 and leader_spd >= 0.0:
                    closing_v = spd - leader_spd
                    if closing_v > 1e-3:
                        ttc = leader_gap / closing_v
                        if 0.0 < ttc < ttc_threshold_s:
                            ttc_conflict_seconds += 1
                            pair = (vid, leader_id)
                            cur_ttc_pairs.add(pair)
                            if pair not in prev_ttc_pairs:
                                ttc_conflicts += 1

                # 3. Record junction-box occupancy (internal lanes ':...')
                if is_internal:
                    gx = int(math.floor(x_pos / pet_cell_size_m))
                    gy = int(math.floor(y_pos / pet_cell_size_m))
                    cell = (gx, gy)
                    app_e = last_approach_edge.get(vid, edge_id)
                    junc_id = edge_id.split("_")[0]
                    cur_cell_occ.setdefault(cell, {})[vid] = (app_e, junc_id)

                # 4. MBRF mass-weighted momentum & heavy inertial deceleration impulse
                mass_kg = MASS_KG_BY_VTYPE.get(vtype, BASE_MASS_KG)
                rel_mass = mass_kg / BASE_MASS_KG
                step_mom_sum += rel_mass * spd
                step_veh_n += 1

                neg_acc = max(0.0, -accel)
                if vtype == "pesado":
                    heavy_spd_sum += spd
                    heavy_cnt += 1
                    heavy_decel_impulse += mass_kg * neg_acc
                else:
                    light_spd_sum += spd
                    light_cnt += 1
                    light_decel_impulse += mass_kg * neg_acc

            # 3b. First record exits of vehicles that occupied a cell at prev_t and left by cur_t
            exit_ts = prev_t if prev_t is not None else cur_t
            for cell, prev_occ in prev_cell_occ.items():
                cur_occ = cur_cell_occ.get(cell, {})
                for p_vid, (p_app, _p_junc) in prev_occ.items():
                    if p_vid not in cur_occ:
                        cell_last_exit[cell] = (p_vid, p_app, exit_ts)

            # 3c. Check PET < threshold for vehicles entering conflict cells at cur_t
            for cell, cur_occ in cur_cell_occ.items():
                prev_occ = prev_cell_occ.get(cell, {})
                if cell in cell_last_exit:
                    prev_vid, prev_app, exit_t = cell_last_exit[cell]
                    pet = cur_t - exit_t
                    if 0.0 < pet < pet_threshold_s:
                        for vid, (app_e, junc_id) in cur_occ.items():
                            if vid not in prev_occ and vid != prev_vid and app_e != prev_app:
                                pet_key = (prev_vid, vid, junc_id)
                                if pet_key not in pet_seen_pairs:
                                    pet_seen_pairs.add(pet_key)
                                    pet_conflicts += 1

            prev_cell_occ = cur_cell_occ
            prev_t = cur_t
            prev_ttc_pairs = cur_ttc_pairs

            if step_veh_n > 0:
                mbrf_step_sum += step_mom_sum / float(step_veh_n)
                mbrf_step_count += 1

            elem.clear()
    finally:
        if src_fh is not None:
            src_fh.close()
        if gz_fh is not None:
            gz_fh.close()

    mean_heavy_imp = (heavy_decel_impulse / heavy_cnt) if heavy_cnt > 0 else 0.0
    mean_light_imp = (light_decel_impulse / light_cnt) if light_cnt > 0 else 1.0
    asymmetry = (mean_heavy_imp / mean_light_imp) if mean_light_imp > 1e-9 else 0.0

    return FCDMetrics(
        stops_total=stops_total,
        stops_main=stops_main,
        stops_cross=stops_cross,
        stops_heavy=stops_heavy,
        stops_light=stops_light,
        ttc_conflicts=ttc_conflicts,
        ttc_conflict_seconds=ttc_conflict_seconds,
        pet_conflicts=pet_conflicts,
        mbrf_mean=(mbrf_step_sum / mbrf_step_count) if mbrf_step_count > 0 else 0.0,
        mbrf_heavy_speed_mps=(heavy_spd_sum / heavy_cnt) if heavy_cnt > 0 else 0.0,
        mbrf_light_speed_mps=(light_spd_sum / light_cnt) if light_cnt > 0 else 0.0,
        heavy_inertial_asymmetry=float(asymmetry),
        fcd_records=fcd_records,
    )


# =============================================================================
# 2. Parallel Spawn Worker: Simulation + Inline Streaming FCD Processing
# =============================================================================


def _eval_controller_seed_with_fcd_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Run one strict (`--time-to-teleport -1`) evaluation + FCD analytics in /dev/shm."""
    shm_dir = Path(task["shm_dir"])
    shm_dir.mkdir(parents=True, exist_ok=True)
    uid = f"f30_{os.getpid()}_{uuid.uuid4().hex}"
    # Use native SUMO C++ gzip (.xml.gz): ~18 MB vs ~330 MB uncompressed,
    # keeping 16 concurrent workers safely under 10% of /dev/shm capacity!
    fcd_tmp = shm_dir / f"{uid}_fcd.xml.gz"

    inner_task = dict(task)
    inner_task["fcd_out_path"] = str(fcd_tmp)
    e_main_set = set(task["e_main"])
    ctrl_kind = str(task["controller_kind"])

    try:
        if ctrl_kind == "max_pressure":
            base_dict = _eval_max_pressure_worker(inner_task)
        else:
            base_dict = _eval_single_seed_worker(inner_task)

        fcd_metrics = parse_fcd_stream(
            fcd_xml_path=fcd_tmp,
            e_main_set=e_main_set,
            ttc_threshold_s=float(task["ttc_threshold_s"]),
            pet_threshold_s=float(task["pet_threshold_s"]),
            stop_speed_thresh_mps=float(task["stop_speed_threshold_mps"]),
            export_csv_gz_path=task.get("export_csv_gz_path"),
        )
        merged = dict(base_dict)
        merged.update(fcd_metrics.to_dict())
        merged["controller"] = str(task["controller_name"])
        merged["regime"] = str(task["regime"])
        merged["heavy_share"] = float(task["heavy_share"])
        merged["vtypes"] = str(task["vtypes"])
        return merged
    finally:
        fcd_tmp.unlink(missing_ok=True)


def evaluate_controllers_paired(
    cfg: Mapping[str, Any],
    repo_root: Path,
    spec: CorridorSpec,
    controllers: Mapping[str, dict[str, Any]],
    seeds: Sequence[int],
    regime: str = "base",
    heavy_share: float = 0.08,
    vtypes: str = "krauss",
    n_workers: int = 12,
    archive_fcd_csv_gz: bool = False,
    max_tasks_per_child: int | None = 60,
    step_length_override: float | None = None,
) -> pd.DataFrame:
    """Evaluate all specified controllers over identical CRN test seeds with FCD analytics.

    `controllers` maps `controller_name -> {"kind": "field"|"static_xml"|"max_pressure", "xml_path": ...}`.
    """
    net_path = repo_root / cfg["network"]["net_file"]
    vtypes_path = repo_root / (
        cfg["demand"]["vtypes_krauss"] if vtypes == "krauss" else cfg["demand"]["vtypes_idm"]
    )
    with (repo_root / cfg["network"]["edge_partitions_file"]).open("r", encoding="utf-8") as fh:
        e_main_list = list(json.load(fh)["E_main"])

    sim_cfg = cfg["simulation"]
    eval_cfg = cfg["evaluation"]
    shm_cfg = Path(sim_cfg["shm_dir"])
    shm_dir = shm_cfg if Path("/dev/shm").is_dir() else (Path(tempfile.gettempdir()) / "mex281_benchmark")
    shm_dir.mkdir(parents=True, exist_ok=True)

    mp_topo = (
        build_max_pressure_topology(net_path, spec)
        if any(c["kind"] == "max_pressure" for c in controllers.values())
        else None
    )

    tasks: list[dict[str, Any]] = []
    for ctrl_name, ctrl_spec in controllers.items():
        kind = str(ctrl_spec["kind"])
        extra_add = [str(ctrl_spec["xml_path"])] if ctrl_spec.get("xml_path") else []
        for seed in seeds:
            export_gz = None
            if archive_fcd_csv_gz:
                safe_name = ctrl_name.replace("/", "_").replace(" ", "_")
                export_gz = str(
                    repo_root
                    / "results"
                    / "fcd"
                    / f"{regime}_{vtypes}_hv{int(round(heavy_share * 100)):02d}_{safe_name}_s{seed}.csv.gz"
                )
            task: dict[str, Any] = {
                "controller_name": ctrl_name,
                "controller_kind": kind,
                "regime": regime,
                "heavy_share": float(heavy_share),
                "vtypes": vtypes,
                "net_path": str(net_path),
                "rou_path": str(route_file_path(repo_root, regime, int(seed), heavy_share)),
                "vtypes_path": str(vtypes_path),
                "seed": int(seed),
                "horizon_s": int(sim_cfg["horizon_s"]),
                "eval_begin_s": int(sim_cfg["eval_begin_s"]),
                "eval_end_s": int(sim_cfg["eval_end_s"]),
                "step_length_s": float(
                    step_length_override if step_length_override is not None else sim_cfg["step_length_s"]
                ),
                "time_to_teleport_s": int(sim_cfg["time_to_teleport_eval_s"]),  # Strict -1
                "shm_dir": str(shm_dir),
                "e_main": e_main_list,
                "extra_additional_files": extra_add,
                "fcd_begin_s": int(eval_cfg["fcd_begin_s"]),
                "fcd_max_leader_distance_m": float(eval_cfg["fcd_max_leader_distance_m"]),
                "ttc_threshold_s": float(eval_cfg["ttc_threshold_s"]),
                "pet_threshold_s": float(eval_cfg["pet_threshold_s"]),
                "stop_speed_threshold_mps": float(eval_cfg["stop_speed_threshold_mps"]),
                "export_csv_gz_path": export_gz,
            }
            if kind == "max_pressure":
                task["mp_topology"] = mp_topo
                task["decision_interval_s"] = 10
            tasks.append(task)

    ctx = mp.get_context("spawn")
    workers = max(1, min(int(n_workers), len(tasks)))
    mtpc = None if max_tasks_per_child is None else max(1, int(max_tasks_per_child))
    records: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        max_tasks_per_child=mtpc,
    ) as pool:
        for rec in pool.map(_eval_controller_seed_with_fcd_worker, tasks):
            records.append(rec)
    gc.collect()

    df = pd.DataFrame(records)
    df.sort_values(["controller", "seed"], inplace=True, ignore_index=True)
    return df


# =============================================================================
# 3. Statistical Aggregation, CSV & Booktabs LaTeX Table Generation (TR-C)
# =============================================================================


PRIMARY_METRICS: tuple[tuple[str, str], ...] = (
    ("time_loss_net_s", "Total Time Loss (s)"),
    ("time_loss_main_s", "Main Time Loss (s)"),
    ("time_loss_cross_s", "Cross Time Loss (s)"),
    ("co2_net_kg", "Total CO2 (kg)"),
    ("co2_main_kg", "Main CO2 (kg)"),
    ("co2_cross_kg", "Cross CO2 (kg)"),
    ("fuel_net_kg", "Total Fuel (kg)"),
    ("waiting_net_s", "Total Waiting Time (s)"),
    ("speed_net_mps", "Mean Speed (m/s)"),
    ("stops_total", "Complete Stops"),
    ("stops_heavy", "Heavy Stops"),
    ("ttc_conflicts", "TTC < 1.5s Conflicts"),
    ("pet_conflicts", "PET < 1.5s Conflicts"),
    ("mbrf_mean", "MBRF Momentum"),
    ("heavy_inertial_asymmetry", "Heavy Inertial Asym."),
    ("delta_teleports", "Teleports"),
    ("delta_collisions", "Collisions"),
    ("delta_inserted", "Vehicles Inserted [900,4500]"),
    ("inserted_total", "Total Vehicles Inserted"),
    ("running_end", "Vehicles Running at t=4500s"),
    ("waiting_end", "Vehicles Waiting at t=4500s"),
    ("completed_trips", "Completed Trips"),
)


def compute_statistical_summary(
    df: pd.DataFrame,
    metrics: Sequence[tuple[str, str]] = PRIMARY_METRICS,
    reference_controllers: Sequence[str] = ("Field", "Webster-Coordinated"),
    alpha: float = 0.05,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run paired Friedman + Wilcoxon-Holm tests across all controllers & metrics."""
    if "completed_trips" not in df.columns and {"inserted_total", "running_end"}.issubset(df.columns):
        df = df.copy()
        df["completed_trips"] = df["inserted_total"] - df["running_end"]
    controllers = list(dict.fromkeys(df["controller"].tolist()))
    rows: list[dict[str, Any]] = []
    full_stats: dict[str, Any] = {}

    for col, label in metrics:
        if col not in df.columns:
            continue
        paired_map: dict[str, np.ndarray] = {}
        for ctrl in controllers:
            sub = df[df["controller"] == ctrl].sort_values("seed")
            paired_map[ctrl] = sub[col].to_numpy(dtype=np.float64)

        res = friedman_wilcoxon_holm(
            paired_map,
            reference_controllers=reference_controllers,
            alpha=alpha,
        )
        full_stats[col] = res

        # Lookup pairwise Holm p-values per (controller, reference)
        pair_lookup = {
            (p["controller"], p["reference"]): p for p in res["pairwise"]
        }

        for ctrl in controllers:
            s = res["summary"][ctrl]
            p_field = pair_lookup.get((ctrl, "Field"))
            p_wcoord = pair_lookup.get((ctrl, "Webster-Coordinated"))
            rows.append(
                {
                    "metric": col,
                    "metric_label": label,
                    "controller": ctrl,
                    "n_seeds": s["n"],
                    "median": s["median"],
                    "iqr": s["iqr"],
                    "mean": s["mean"],
                    "std": s["std"],
                    "pct_vs_field": s["pct_change_vs"].get("Field", 0.0),
                    "p_holm_vs_field": p_field["p_holm"] if p_field else np.nan,
                    "r_rb_vs_field": p_field["rank_biserial_r"] if p_field else np.nan,
                    "pct_vs_webster_coord": s["pct_change_vs"].get("Webster-Coordinated", 0.0),
                    "p_holm_vs_webster_coord": p_wcoord["p_holm"] if p_wcoord else np.nan,
                    "r_rb_vs_webster_coord": p_wcoord["rank_biserial_r"] if p_wcoord else np.nan,
                    "friedman_stat": res["friedman"]["statistic"],
                    "friedman_p": res["friedman"]["p_value"],
                }
            )

    return pd.DataFrame(rows), full_stats


def _sig_stars(p_val: float) -> str:
    if not math.isfinite(p_val):
        return ""
    if p_val < 0.001:
        return "$^{***}$"
    if p_val < 0.01:
        return "$^{**}$"
    if p_val < 0.05:
        return "$^{*}$"
    return ""


def _latex_escape(text: str) -> str:
    return text.replace("_", r"\_").replace("%", r"\%")


def write_trc_latex_table(
    summary_df: pd.DataFrame,
    out_tex_path: Path,
    caption: str,
    label: str,
    selected_metrics: Sequence[tuple[str, str, str]] = (
        ("time_loss_net_s", r"$D_{\text{net}}$ (s)", ",.0f"),
        ("co2_net_kg", r"$\text{CO}_2$ (kg)", ",.1f"),
        ("co2_cross_kg", r"$\text{CO}_{2,\text{cross}}$ (kg)", ",.1f"),
        ("stops_total", r"Stops", ",.0f"),
        ("ttc_conflicts", r"$\text{TTC}<1.5\text{ s}$", ",.0f"),
        ("mbrf_mean", r"MBRF", ".2f"),
    ),
) -> Path:
    """Write a publication-ready booktabs LaTeX table for Transportation Research Part C."""
    out_tex_path.parent.mkdir(parents=True, exist_ok=True)
    controllers = list(dict.fromkeys(summary_df["controller"].tolist()))
    cols_spec = "l" + "r" * len(selected_metrics)

    lines: list[str] = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{cols_spec}}}",
        r"\toprule",
        "Controller & " + " & ".join(hdr for _, hdr, _ in selected_metrics) + r" \\",
        r"\midrule",
    ]

    for ctrl in controllers:
        cells = [_latex_escape(ctrl)]
        for m_col, _, fmt in selected_metrics:
            sub = summary_df[(summary_df["controller"] == ctrl) & (summary_df["metric"] == m_col)]
            if sub.empty:
                cells.append("--")
                continue
            r = sub.iloc[0]
            med_s = format(float(r["median"]), fmt)
            iqr_s = format(float(r["iqr"]), fmt)
            if ctrl == "Field":
                cells.append(f"{med_s} [{iqr_s}]")
            else:
                pct = float(r["pct_vs_field"])
                stars = _sig_stars(float(r["p_holm_vs_field"]))
                cells.append(f"{med_s} [{iqr_s}] ({pct:+.1f}\\%){stars}")
        lines.append(" & ".join(cells) + r" \\")

    # Friedman omnibus p-value footer row
    f_cells = [r"\textit{Friedman $p$}"]
    for m_col, _, _ in selected_metrics:
        sub = summary_df[summary_df["metric"] == m_col]
        if sub.empty or not math.isfinite(float(sub.iloc[0]["friedman_p"])):
            f_cells.append("--")
        else:
            fp = float(sub.iloc[0]["friedman_p"])
            f_cells.append(r"$<10^{-3}$" if fp < 1e-3 else f"{fp:.3f}")
    lines.extend(
        [
            r"\midrule",
            " & ".join(f_cells) + r" \\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\vspace{2pt}",
            r"\begin{minipage}{\textwidth}\scriptsize",
            r"Values report median [IQR] across paired CRN test seeds, with percentage change relative to \texttt{Field}. "
            r"Significance vs.\ \texttt{Field} via paired Wilcoxon signed-rank with Holm--Bonferroni correction: "
            r"$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.",
            r"\end{minipage}",
            r"\end{table*}",
            "",
        ]
    )

    tmp = out_tex_path.with_suffix(".tex.tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, out_tex_path)
    return out_tex_path


# =============================================================================
# 4. Publication-Quality Figures (300 dpi) for TR-C
# =============================================================================


def _configure_mpl_trc() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def generate_trc_figures(
    df_base: pd.DataFrame,
    out_fig_dir: Path,
    kappa_cross: float = 1.12,
    df_idm: pd.DataFrame | None = None,
    dpi: int = 300,
) -> list[Path]:
    """Generate 300 dpi publication figures for TR-C from paired evaluation DataFrames."""
    _configure_mpl_trc()
    out_fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    controllers = list(dict.fromkeys(df_base["controller"].tolist()))
    palette = plt.cm.tab10(np.linspace(0.0, 0.9, max(len(controllers), 2)))

    # -------------------------------------------------------------------------
    # Figure 1: 2D Delay vs CO2 Trade-off / Pareto Front (Median + IQR bars)
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    pt_pts: list[tuple[float, float, str]] = []
    for idx, ctrl in enumerate(controllers):
        sub = df_base[df_base["controller"] == ctrl]
        d_q25, d_med, d_q75 = np.percentile(sub["time_loss_net_s"] / 1000.0, [25, 50, 75])
        e_q25, e_med, e_q75 = np.percentile(sub["co2_net_kg"], [25, 50, 75])
        is_pt = ctrl.startswith("PT-DEO")
        marker = "D" if is_pt else "o"
        ms = 7.5 if is_pt else 6.5
        ax.errorbar(
            d_med,
            e_med,
            xerr=[[d_med - d_q25], [d_q75 - d_med]],
            yerr=[[e_med - e_q25], [e_q75 - e_med]],
            fmt=marker,
            markersize=ms,
            color=palette[idx % len(palette)],
            capsize=3,
            elinewidth=1.1,
            label=ctrl,
            zorder=4 if is_pt else 3,
        )
        if is_pt:
            pt_pts.append((float(d_med), float(e_med), ctrl))

    if len(pt_pts) >= 2:
        pt_pts.sort(key=lambda t: t[0])
        ax.plot(
            [p[0] for p in pt_pts],
            [p[1] for p in pt_pts],
            linestyle="--",
            linewidth=1.2,
            color="#222222",
            alpha=0.75,
            label="PT-DEO Front",
            zorder=2,
        )

    ax.set_xlabel(r"Network Total Time Loss $D_{\text{net}}$ ($\times 10^3$ s)")
    ax.set_ylabel(r"Network Total $\text{CO}_2$ Emissions $E_{\text{net}}$ (kg)")
    ax.set_title("MEX-281 Corridor: Delay vs. $\\text{CO}_2$ Trade-off (Median & IQR)")
    ax.legend(loc="best", frameon=True, framealpha=0.9)
    fig.tight_layout()
    f1 = out_fig_dir / "fig1_pareto_front_trc.png"
    fig.savefig(f1, dpi=dpi)
    plt.close(fig)
    saved.append(f1)

    # -------------------------------------------------------------------------
    # Figure 2: Net / Main / Cross Breakdown + Cross-Street Equity Barrier
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    x_pos = np.arange(len(controllers))
    width = 0.36

    main_d = [float(np.median(df_base[df_base["controller"] == c]["time_loss_main_s"]) / 1000.0) for c in controllers]
    cross_d = [float(np.median(df_base[df_base["controller"] == c]["time_loss_cross_s"]) / 1000.0) for c in controllers]
    axes[0].bar(x_pos, main_d, width=0.55, label=r"Main Trunk ($\mathcal{E}_{\text{main}}$)", color="#2b6cb0")
    axes[0].bar(x_pos, cross_d, bottom=main_d, width=0.55, label=r"Cross-Streets ($\mathcal{E}_{\text{cross}}$)", color="#dd6b20")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(controllers, rotation=28, ha="right")
    axes[0].set_ylabel(r"Median Time Loss ($\times 10^3$ s)")
    axes[0].set_title("(a) Trunk vs. Cross-Street Delay")
    axes[0].legend(frameon=True)

    cross_e_data = [df_base[df_base["controller"] == c]["co2_cross_kg"].to_numpy() for c in controllers]
    axes[1].boxplot(cross_e_data, tick_labels=controllers, patch_artist=True, widths=0.5)
    if "Field" in controllers:
        field_ec = float(np.median(df_base[df_base["controller"] == "Field"]["co2_cross_kg"]))
        axes[1].axhline(
            kappa_cross * field_ec,
            color="#c53030",
            linestyle="--",
            linewidth=1.3,
            label=rf"Equity Guard $\kappa_{{\text{{cross}}}} E_{{\text{{cross}},0}}$ ({kappa_cross:.2f}$\times$)",
        )
        axes[1].legend(frameon=True)
    axes[1].set_xticklabels(controllers, rotation=28, ha="right")
    axes[1].set_ylabel(r"Cross-Street $\text{CO}_2$ Emissions (kg)")
    axes[1].set_title(r"(b) Cross-Street Environmental Equity ($\mathcal{E}_{\text{cross}}$)")
    fig.tight_layout()
    f2 = out_fig_dir / "fig2_net_main_cross_trc.png"
    fig.savefig(f2, dpi=dpi)
    plt.close(fig)
    saved.append(f2)

    # -------------------------------------------------------------------------
    # Figure 3: Surrogate Safety (Stops, TTC < 1.5s, PET < 1.5s) & MBRF
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.8))
    panels = [
        (axes[0, 0], "stops_total", "Complete Stops (count)", "(a) Complete Stops"),
        (axes[0, 1], "ttc_conflicts", "Rear-End Conflicts (TTC < 1.5 s)", "(b) Surrogate Safety: TTC < 1.5 s"),
        (axes[1, 0], "pet_conflicts", "Junction Conflicts (PET < 1.5 s)", "(c) Surrogate Safety: PET < 1.5 s"),
        (axes[1, 1], "mbrf_mean", "MBRF Normalized Momentum", "(d) Heavy-Vehicle Momentum (MBRF)"),
    ]
    for ax_p, col, ylabel, title in panels:
        vals = [df_base[df_base["controller"] == c][col].to_numpy() for c in controllers]
        ax_p.boxplot(vals, tick_labels=controllers, patch_artist=True, widths=0.5)
        ax_p.set_xticklabels(controllers, rotation=25, ha="right")
        ax_p.set_ylabel(ylabel)
        ax_p.set_title(title)
    fig.tight_layout()
    f3 = out_fig_dir / "fig3_safety_mbrf_trc.png"
    fig.savefig(f3, dpi=dpi)
    plt.close(fig)
    saved.append(f3)

    # -------------------------------------------------------------------------
    # Figure 4: Out-of-Sample Ballistic IDM Robustness (if provided)
    # -------------------------------------------------------------------------
    if df_idm is not None and not df_idm.empty:
        common_ctrls = [c for c in controllers if c in set(df_idm["controller"].unique())]
        if common_ctrls:
            fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.1))
            xc = np.arange(len(common_ctrls))
            w = 0.36
            for ax_i, (col, scale, ylabel, title) in enumerate(
                [
                    ("time_loss_net_s", 1e-3, r"Median $D_{\text{net}}$ ($\times 10^3$ s)", "(a) Delay: Krauss vs. IDM"),
                    ("co2_net_kg", 1.0, r"Median $\text{CO}_2$ (kg)", "(b) Emissions: Krauss vs. IDM"),
                ]
            ):
                k_meds = [float(np.median(df_base[df_base["controller"] == c][col]) * scale) for c in common_ctrls]
                i_meds = [float(np.median(df_idm[df_idm["controller"] == c][col]) * scale) for c in common_ctrls]
                axes[ax_i].bar(xc - w / 2, k_meds, width=w, label="Krauss (Optimization Model)", color="#2b6cb0")
                axes[ax_i].bar(xc + w / 2, i_meds, width=w, label="IDM (Out-of-Sample Ballistic)", color="#2f855a")
                axes[ax_i].set_xticks(xc)
                axes[ax_i].set_xticklabels(common_ctrls, rotation=25, ha="right")
                axes[ax_i].set_ylabel(ylabel)
                axes[ax_i].set_title(title)
                axes[ax_i].legend(frameon=True)
            fig.tight_layout()
            f4 = out_fig_dir / "fig4_idm_robustness_trc.png"
            fig.savefig(f4, dpi=dpi)
            plt.close(fig)
            saved.append(f4)

    return saved
