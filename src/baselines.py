"""Reproducible Baseline Signal Controllers for MEX-281 Benchmark (Section 4).

Implements all five comparison baselines under identical corridor constraints
(same minimum greens g_min, same clearance intervals tau_clear, immutable
`canek.net.xml`, ballistic `libsumo`, and strict `/dev/shm` cleanup):

  1. Field/Default (q_0): native static plan compiled in `canek.net.xml`.
  2. Webster-Isolated: generated via SUMO `tlsCycleAdaptation.py`.
  3. Webster-Coordinated: generated via `tlsCycleAdaptation.py -u` + `tlsCoordinator.py`.
  4. Actuated: native SUMO `type="actuated"` controller with explicit E1 detectors
     and identical `minDur = g_min` and clearance phases.
  5. Max-Pressure: Varaiya (2013) / RESCO differential queue-pressure heuristic
     running online inside `libsumo` (`spawn`-safe worker) with identical `g_min`,
     fixed yellow/all-red clearance state machine, merged `edgeData`, and optional FCD.
"""

from __future__ import annotations

import concurrent.futures
import json
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Mapping, Sequence

import sumo
import sumolib

from src.build_scenarios import route_file_path
from src.signal_operator import CorridorSpec
from src.sumo_evaluator import (
    MERGED_EDGEDATA_ATTRS,
    SeedMetrics,
    _parse_edgedata_partitioned,
    parse_sumo_version,
)


def _sumo_tool(tool_name: str) -> Path:
    path = Path(sumo.SUMO_HOME) / "tools" / tool_name
    if not path.exists():
        raise FileNotFoundError(f"SUMO tool not found: {path}")
    return path


# =============================================================================
# 1. Static / Actuated Baseline Plan Generators (.add.xml)
# =============================================================================


def generate_webster_isolated_xml(
    net_path: Path,
    train_route_path: Path,
    out_xml_path: Path,
    spec: CorridorSpec,
    eval_begin_s: int = 900,
    program_id: str = "webster_iso",
) -> Path:
    """Generate Webster-Isolated signal plans using SUMO `tlsCycleAdaptation.py`."""
    out_xml_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_xml_path.with_name(f".{out_xml_path.name}.{uuid.uuid4().hex}.tmp")
    tool = _sumo_tool("tlsCycleAdaptation.py")

    cmd = [
        sys.executable,
        str(tool),
        "-n",
        str(net_path),
        "-r",
        str(train_route_path),
        "-o",
        str(tmp_out),
        "-b",
        str(eval_begin_s),
        "-y",
        "3",
        "-a",
        "1",
        "-g",
        "6",
        "--min-cycle",
        str(spec.c_min),
        "--max-cycle",
        str(spec.c_max),
        "-R",
        "-p",
        program_id,
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        os.replace(tmp_out, out_xml_path)
    finally:
        tmp_out.unlink(missing_ok=True)
    return out_xml_path


def generate_webster_coordinated_xml(
    net_path: Path,
    train_route_path: Path,
    out_xml_path: Path,
    spec: CorridorSpec,
    eval_begin_s: int = 900,
    program_id: str = "webster_coord",
) -> Path:
    """Generate Webster-Coordinated plans via `tlsCycleAdaptation.py -u` + `tlsCoordinator.py`."""
    out_xml_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_uni = out_xml_path.with_name(f".webster_uni_{uuid.uuid4().hex}.add.xml")
    tmp_coord = out_xml_path.with_name(f".webster_coord_{uuid.uuid4().hex}.add.xml")

    adapt_tool = _sumo_tool("tlsCycleAdaptation.py")
    coord_tool = _sumo_tool("tlsCoordinator.py")

    try:
        # Step 1: Unified common cycle Webster splits (-u)
        cmd_adapt = [
            sys.executable,
            str(adapt_tool),
            "-n",
            str(net_path),
            "-r",
            str(train_route_path),
            "-o",
            str(tmp_uni),
            "-b",
            str(eval_begin_s),
            "-y",
            "3",
            "-a",
            "1",
            "-g",
            "6",
            "--min-cycle",
            str(spec.c_min),
            "--max-cycle",
            str(spec.c_max),
            "-R",
            "-u",
            "-p",
            program_id,
        ]
        subprocess.run(cmd_adapt, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        # Step 2: Standard SUMO green-wave offset coordination on unified Webster plans
        cmd_coord = [
            sys.executable,
            str(coord_tool),
            "-n",
            str(net_path),
            "-r",
            str(train_route_path),
            "-a",
            str(tmp_uni),
            "-o",
            str(tmp_coord),
        ]
        subprocess.run(cmd_coord, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        # tlsCoordinator.py writes offset-only <tlLogic id="..." offset="..."/> stubs;
        # merge the computed offsets into the full unified-cycle Webster <tlLogic> definitions.
        coord_tree = ET.parse(tmp_coord)
        offsets_by_id: dict[str, float] = {
            tl.attrib["id"]: float(tl.attrib.get("offset", 0.0))
            for tl in coord_tree.getroot().findall("tlLogic")
        }

        uni_tree = ET.parse(tmp_uni)
        uni_root = uni_tree.getroot()
        for tl in uni_root.findall("tlLogic"):
            tid = tl.attrib["id"]
            tl.attrib["programID"] = program_id
            tl.attrib.setdefault("type", "static")
            cycle_len = sum(int(round(float(p.attrib["duration"]))) for p in tl.findall("phase"))
            if tid in offsets_by_id and cycle_len > 0:
                off_int = int(round(offsets_by_id[tid])) % cycle_len
                tl.attrib["offset"] = str(off_int)

        ET.indent(uni_root, space="    ")
        tmp_final = out_xml_path.with_name(f".{out_xml_path.name}.{uuid.uuid4().hex}.tmp")
        uni_tree.write(tmp_final, encoding="utf-8", xml_declaration=True)
        os.replace(tmp_final, out_xml_path)
    finally:
        tmp_uni.unlink(missing_ok=True)
        tmp_coord.unlink(missing_ok=True)

    return out_xml_path


def generate_actuated_xml(
    net_path: Path,
    out_xml_path: Path,
    spec: CorridorSpec,
    program_id: str = "actuated",
    max_gap_s: float = 3.0,
    detector_gap_s: float = 2.0,
    passing_time_s: float = 1.5,
) -> Path:
    """Generate native SUMO `type="actuated"` plans with E1 detectors and identical g_min/clearance."""
    out_xml_path.parent.mkdir(parents=True, exist_ok=True)
    net = sumolib.net.readNet(str(net_path), withLatestPrograms=True)
    tls_map = {tls.getID(): tls for tls in net.getTrafficLights()}

    root = ET.Element("additional")

    # Instrument all incoming lanes of active TLS with E1 induction loops (NUL output)
    instrumented_lanes: set[str] = set()
    for inter in spec.intersections:
        tls = tls_map[inter.tls_id]
        for conns in tls.getLinks().values():
            for conn in conns:
                in_lane = conn[0]
                lid = in_lane.getID()
                if lid in instrumented_lanes:
                    continue
                instrumented_lanes.add(lid)
                lane_len = float(in_lane.getLength())
                det_pos = max(1.0, lane_len - min(25.0, 0.5 * lane_len))
                ET.SubElement(
                    root,
                    "inductionLoop",
                    attrib={
                        "id": f"e1_act_{lid}",
                        "lane": lid,
                        "pos": f"{det_pos:.2f}",
                        "freq": "3600",
                        "file": os.devnull,
                    },
                )

    for inter in spec.intersections:
        tl_elem = ET.SubElement(
            root,
            "tlLogic",
            attrib={
                "id": inter.tls_id,
                "type": "actuated",
                "programID": program_id,
                "offset": "0",
            },
        )
        ET.SubElement(tl_elem, "param", attrib={"key": "max-gap", "value": f"{max_gap_s:.1f}"})
        ET.SubElement(tl_elem, "param", attrib={"key": "detector-gap", "value": f"{detector_gap_s:.1f}"})
        ET.SubElement(tl_elem, "param", attrib={"key": "passing-time", "value": f"{passing_time_s:.1f}"})

        default_greens = inter.default_green_durations or tuple(
            40 if p.is_arterial else 18 for p in inter.phases
        )
        for p, def_g in zip(inter.phases, default_greens):
            other_min = inter.min_green_sum - p.g_min
            max_dur_cap = spec.c_max - inter.lost_time - other_min
            max_dur = min(75 if p.is_arterial else 35, max_dur_cap)
            max_dur = max(p.g_min + 2, max_dur)
            init_dur = max(p.g_min, min(int(def_g), max_dur))
            ET.SubElement(
                tl_elem,
                "phase",
                attrib={
                    "duration": str(init_dur),
                    "minDur": str(int(p.g_min)),
                    "maxDur": str(int(max_dur)),
                    "state": p.green_state,
                },
            )
            if p.yellow_duration > 0 and p.yellow_state is not None:
                ET.SubElement(
                    tl_elem,
                    "phase",
                    attrib={
                        "duration": str(int(p.yellow_duration)),
                        "state": p.yellow_state,
                    },
                )
            if p.all_red_duration > 0 and p.all_red_state is not None:
                ET.SubElement(
                    tl_elem,
                    "phase",
                    attrib={
                        "duration": str(int(p.all_red_duration)),
                        "state": p.all_red_state,
                    },
                )

    ET.indent(root, space="    ")
    tmp = out_xml_path.with_name(f".{out_xml_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        ET.ElementTree(root).write(tmp, encoding="utf-8", xml_declaration=True)
        os.replace(tmp, out_xml_path)
    finally:
        tmp.unlink(missing_ok=True)
    return out_xml_path


def generate_all_baseline_plans(
    cfg: Mapping[str, Any],
    repo_root: Path,
    spec: CorridorSpec,
    regimes: Sequence[str] = ("low", "base", "high"),
    heavy_share: float = 0.08,
) -> dict[str, dict[str, str]]:
    """Generate Webster-Isolated, Webster-Coordinated, and Actuated XML plans for each regime."""
    net_path = repo_root / cfg["network"]["net_file"]
    plans_dir = repo_root / "results" / "plans"
    plans_dir.mkdir(parents=True, exist_ok=True)
    train_seed = int(cfg["seeds"]["train"][0])
    eval_begin = int(cfg["simulation"]["eval_begin_s"])

    # Actuated plan depends only on network topology + g_min/clearance (shared across regimes)
    act_path = generate_actuated_xml(net_path, plans_dir / "actuated.add.xml", spec=spec)

    manifest: dict[str, dict[str, str]] = {}
    for regime in regimes:
        train_rou = route_file_path(repo_root, regime, train_seed, heavy_share)
        w_iso = generate_webster_isolated_xml(
            net_path=net_path,
            train_route_path=train_rou,
            out_xml_path=plans_dir / f"webster_isolated_{regime}.add.xml",
            spec=spec,
            eval_begin_s=eval_begin,
        )
        w_coord = generate_webster_coordinated_xml(
            net_path=net_path,
            train_route_path=train_rou,
            out_xml_path=plans_dir / f"webster_coordinated_{regime}.add.xml",
            spec=spec,
            eval_begin_s=eval_begin,
        )
        manifest[regime] = {
            "Webster-Isolated": str(w_iso),
            "Webster-Coordinated": str(w_coord),
            "Actuated": str(act_path),
        }
    return manifest


# =============================================================================
# 2. Online Max-Pressure Controller (Varaiya 2013 / RESCO) in libsumo
# =============================================================================


def build_max_pressure_topology(
    net_path: Path,
    spec: CorridorSpec,
    detection_zone_m: float = 150.0,
) -> list[dict[str, Any]]:
    """Precompute per-TLS unique incoming lanes (with E2 150 m zone specs) and downstream links.

    Follows standard Varaiya (2013) / RESCO arterial Max-Pressure:
    - Each unique incoming lane l_in served by green phase p is counted ONCE (never
      multiplied by the number of turn connections sharing that lane).
    - Upstream demand q_in(l_in) is measured inside a bounded 150 m E2 laneArea
      detector upstream of the stop line.
    - Downstream backpressure q_out(l_out) uses ONLY halting/queued vehicles on
      outgoing lanes, preventing free-flowing vehicles on 330-950 m arterial links
      from generating spurious negative pressure.
    """
    net = sumolib.net.readNet(str(net_path), withLatestPrograms=True)
    tls_map = {tls.getID(): tls for tls in net.getTrafficLights()}
    topo: list[dict[str, Any]] = []

    for inter in spec.intersections:
        tls = tls_map[inter.tls_id]
        links = tls.getLinks()

        # Pass 1: count how many green connections each (phase, in_lane) receives
        per_phase_in_outs: list[dict[str, set[str]]] = []
        per_phase_in_counts: list[dict[str, int]] = []
        in_lane_meta: dict[str, float] = {}

        for p in inter.phases:
            st = p.green_state
            in_to_outs: dict[str, set[str]] = {}
            in_counts: dict[str, int] = {}
            for link_idx, conns in links.items():
                if link_idx >= len(st) or st[link_idx] not in ("G", "g"):
                    continue
                for conn in conns:
                    in_lane = conn[0]
                    out_lane = conn[1]
                    in_id = in_lane.getID()
                    in_lane_meta[in_id] = float(in_lane.getLength())
                    in_to_outs.setdefault(in_id, set()).add(out_lane.getID())
                    # Weight uppercase 'G' (priority/through) above permissive 'g'
                    in_counts[in_id] = in_counts.get(in_id, 0) + (2 if st[link_idx] == "G" else 1)
            per_phase_in_outs.append(in_to_outs)
            per_phase_in_counts.append(in_counts)

        # Pass 2: attribute each incoming lane ONLY to the phase(s) achieving its max green score
        # (prevents right-turn-on-green channels from falsely crediting blocked through queues to cross phases!)
        max_score_by_lane: dict[str, int] = {}
        for counts in per_phase_in_counts:
            for in_id, sc in counts.items():
                if sc > max_score_by_lane.get(in_id, 0):
                    max_score_by_lane[in_id] = sc

        phase_entries: list[dict[str, Any]] = []
        for p, in_to_outs, in_counts in zip(inter.phases, per_phase_in_outs, per_phase_in_counts):
            lane_groups = [
                {
                    "in_lane": in_id,
                    "in_lane_len": in_lane_meta[in_id],
                    "det_len": min(float(detection_zone_m), max(1.0, in_lane_meta[in_id] - 0.5)),
                    "out_lanes": sorted(out_set),
                }
                for in_id, out_set in sorted(in_to_outs.items())
                if in_counts.get(in_id, 0) == max_score_by_lane.get(in_id, -1)
            ]
            phase_entries.append(
                {
                    "index": int(p.index),
                    "is_arterial": bool(p.is_arterial),
                    "green_state": p.green_state,
                    "yellow_state": p.yellow_state,
                    "yellow_duration": int(p.yellow_duration),
                    "all_red_state": p.all_red_state,
                    "all_red_duration": int(p.all_red_duration),
                    "g_min": int(p.g_min),
                    "g_max": int(70 if p.is_arterial else 30),
                    "lane_groups": lane_groups,
                }
            )
        topo.append({"tls_id": inter.tls_id, "phases": phase_entries})
    return topo


def _eval_max_pressure_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Spawn-safe worker running standard Varaiya (2013)/RESCO Max-Pressure in libsumo."""
    import libsumo

    t0 = time.perf_counter()
    net_path = str(task["net_path"])
    rou_path = str(task["rou_path"])
    vtypes_path = str(task["vtypes_path"])
    seed = int(task["seed"])
    horizon_s = int(task["horizon_s"])
    eval_begin = int(task["eval_begin_s"])
    eval_end = int(task["eval_end_s"])
    step_length = float(task.get("step_length_s", 1.0))
    teleport_s = int(task["time_to_teleport_s"])
    shm_dir = Path(task["shm_dir"])
    e_main_set = set(task["e_main"])
    mp_topo: list[dict[str, Any]] = task["mp_topology"]
    decision_interval = int(task.get("decision_interval_s", 10))
    fcd_out_path: str | None = task.get("fcd_out_path")
    fcd_begin_s = int(task.get("fcd_begin_s", eval_begin))
    fcd_max_leader = float(task.get("fcd_max_leader_distance_m", 150.0))

    shm_dir.mkdir(parents=True, exist_ok=True)
    uid = f"mp_{os.getpid()}_{uuid.uuid4().hex}"
    ed_def_path = shm_dir / f"{uid}_ed_def.add.xml"
    ed_out_path = shm_dir / f"{uid}_ed_out.xml"
    ed_em_out_path: Path | None = None
    e2_def_path = shm_dir / f"{uid}_e2_def.add.xml"

    use_merged = parse_sumo_version(getattr(libsumo, "__version__", "1.29.0")) >= (1, 28, 0)

    # Collect unique incoming lanes (for bounded 150 m E2 detectors) and outgoing lanes (halting backpressure)
    in_lane_det_info: dict[str, tuple[str, float, float]] = {}
    unique_out_lanes: set[str] = set()
    for item in mp_topo:
        for ph in item["phases"]:
            for grp in ph["lane_groups"]:
                lid = grp["in_lane"]
                if lid not in in_lane_det_info:
                    det_id = f"mp_e2_{len(in_lane_det_info)}"
                    det_len = float(grp["det_len"])
                    pos = max(0.0, float(grp["in_lane_len"]) - det_len)
                    in_lane_det_info[lid] = (det_id, pos, det_len)
                unique_out_lanes.update(grp["out_lanes"])
    sorted_out_lanes = sorted(unique_out_lanes)

    try:
        # Write temporary bounded 150 m E2 laneArea detectors for exact C++ approach counts
        e2_root = ET.Element("additional")
        for lid, (det_id, pos, det_len) in in_lane_det_info.items():
            ET.SubElement(
                e2_root,
                "laneAreaDetector",
                attrib={
                    "id": det_id,
                    "lane": lid,
                    "pos": f"{pos:.2f}",
                    "length": f"{det_len:.2f}",
                    "freq": "3600",
                    "file": os.devnull,
                },
            )
        ET.ElementTree(e2_root).write(e2_def_path, encoding="utf-8", xml_declaration=True)

        if use_merged:
            ed_def_path.write_text(
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                "<additional>\n"
                f'    <edgeData id="mex281_obs" begin="{eval_begin}" end="{eval_end}" '
                f'file="{ed_out_path}" excludeEmpty="true" '
                f'writeAttributes="{MERGED_EDGEDATA_ATTRS}"/>\n'
                "</additional>\n",
                encoding="utf-8",
            )
        else:
            ed_em_out_path = shm_dir / f"{uid}_ed_em.xml"
            ed_def_path.write_text(
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                "<additional>\n"
                f'    <edgeData id="mex281_trf" begin="{eval_begin}" end="{eval_end}" '
                f'file="{ed_out_path}" excludeEmpty="true"/>\n'
                f'    <edgeData id="mex281_ems" type="emissions" begin="{eval_begin}" end="{eval_end}" '
                f'file="{ed_em_out_path}" excludeEmpty="true"/>\n'
                "</additional>\n",
                encoding="utf-8",
            )

        cmd = [
            "sumo",
            "--net-file",
            net_path,
            "--route-files",
            rou_path,
            "--additional-files",
            f"{vtypes_path},{e2_def_path},{ed_def_path}",
            "--begin",
            "0",
            "--end",
            str(horizon_s),
            "--step-length",
            str(step_length),
            "--step-method.ballistic",
            "true",
            "--collision.action",
            "warn",
            "--collision.check-junctions",
            "true",
            "--time-to-teleport",
            str(teleport_s),
            "--seed",
            str(seed),
            "--no-step-log",
            "true",
            "--no-warnings",
            "true",
        ]

        if fcd_out_path is not None:
            Path(fcd_out_path).parent.mkdir(parents=True, exist_ok=True)
            cmd.extend(
                [
                    "--fcd-output",
                    str(fcd_out_path),
                    "--device.fcd.begin",
                    str(fcd_begin_s),
                    "--device.fcd.period",
                    "1.0",
                    "--fcd-output.acceleration",
                    "true",
                    "--fcd-output.max-leader-distance",
                    str(fcd_max_leader),
                ]
            )

        # Per-TLS finite-state machine enforcing g_min, decision_interval=10s (RESCO), and clearance
        controllers = [
            {
                "tls_id": item["tls_id"],
                "phases": item["phases"],
                "stage": "green",
                "phase_idx": 0,
                "next_idx": 0,
                "elapsed": 0,
                "rem_clear": 0,
            }
            for item in mp_topo
        ]

        try:
            libsumo.start(cmd)
        except Exception as exc:
            raise RuntimeError(f"libsumo start failed (Max-Pressure seed={seed}): {exc}") from None
        try:
            for ctrl in controllers:
                libsumo.trafficlight.setRedYellowGreenState(
                    ctrl["tls_id"], ctrl["phases"][0]["green_state"]
                )

            tp_begin = col_begin = ins_begin = 0
            for step_t in range(horizon_s):
                need_pressure = False
                for c in controllers:
                    if c["stage"] != "green":
                        continue
                    ph = c["phases"][c["phase_idx"]]
                    step_int = decision_interval if ph.get("is_arterial", True) else ph["g_min"]
                    min_ep = max(ph["g_min"], step_int)
                    if c["elapsed"] >= min_ep and (
                        (c["elapsed"] - min_ep) % step_int == 0 or c["elapsed"] >= ph["g_max"]
                    ):
                        need_pressure = True
                        break

                in_q_zone: dict[str, float] = {}
                out_q_halt: dict[str, float] = {}
                if need_pressure:
                    for lid, (det_id, _, _) in in_lane_det_info.items():
                        # Bounded 150 m approach count (queued + approaching near stop line)
                        in_q_zone[lid] = float(libsumo.lanearea.getLastStepVehicleNumber(det_id))
                    for lid in sorted_out_lanes:
                        # Strictly halting/queued backpressure on downstream receiving lane
                        out_q_halt[lid] = float(libsumo.lane.getLastStepHaltingNumber(lid))

                for c in controllers:
                    ph = c["phases"][c["phase_idx"]]
                    if c["stage"] == "green":
                        step_int = decision_interval if ph.get("is_arterial", True) else ph["g_min"]
                        min_epoch = max(ph["g_min"], step_int)
                        if c["elapsed"] >= min_epoch and (
                            (c["elapsed"] - min_epoch) % step_int == 0
                            or c["elapsed"] >= ph["g_max"]
                        ):
                            scores = []
                            for p_cand in c["phases"]:
                                press = 0.0
                                for grp in p_cand["lane_groups"]:
                                    q_in = in_q_zone[grp["in_lane"]]
                                    outs = grp["out_lanes"]
                                    q_out = (
                                        sum(out_q_halt[ol] for ol in outs) / float(len(outs))
                                        if outs
                                        else 0.0
                                    )
                                    press += q_in - q_out
                                scores.append(press)

                            if c["elapsed"] >= ph["g_max"]:
                                alt_indices = [
                                    idx for idx in range(len(scores)) if idx != c["phase_idx"]
                                ]
                                best_idx = max(alt_indices, key=lambda idx: scores[idx])
                            else:
                                # Keep current phase on tie to avoid unnecessary switching overhead
                                curr_score = scores[c["phase_idx"]]
                                best_idx = max(range(len(scores)), key=lambda idx: scores[idx])
                                if scores[best_idx] <= curr_score + 1e-6:
                                    best_idx = c["phase_idx"]

                            if best_idx != c["phase_idx"]:
                                c["next_idx"] = best_idx
                                if ph["yellow_duration"] > 0 and ph["yellow_state"] is not None:
                                    c["stage"] = "yellow"
                                    c["rem_clear"] = ph["yellow_duration"]
                                    libsumo.trafficlight.setRedYellowGreenState(
                                        c["tls_id"], ph["yellow_state"]
                                    )
                                elif ph["all_red_duration"] > 0 and ph["all_red_state"] is not None:
                                    c["stage"] = "all_red"
                                    c["rem_clear"] = ph["all_red_duration"]
                                    libsumo.trafficlight.setRedYellowGreenState(
                                        c["tls_id"], ph["all_red_state"]
                                    )
                                else:
                                    c["phase_idx"] = best_idx
                                    c["elapsed"] = 0
                                    libsumo.trafficlight.setRedYellowGreenState(
                                        c["tls_id"], c["phases"][best_idx]["green_state"]
                                    )
                        c["elapsed"] += 1

                    elif c["stage"] == "yellow":
                        c["rem_clear"] -= 1
                        if c["rem_clear"] <= 0:
                            if ph["all_red_duration"] > 0 and ph["all_red_state"] is not None:
                                c["stage"] = "all_red"
                                c["rem_clear"] = ph["all_red_duration"]
                                libsumo.trafficlight.setRedYellowGreenState(
                                    c["tls_id"], ph["all_red_state"]
                                )
                            else:
                                c["stage"] = "green"
                                c["phase_idx"] = c["next_idx"]
                                c["elapsed"] = 1
                                libsumo.trafficlight.setRedYellowGreenState(
                                    c["tls_id"], c["phases"][c["phase_idx"]]["green_state"]
                                )

                    elif c["stage"] == "all_red":
                        c["rem_clear"] -= 1
                        if c["rem_clear"] <= 0:
                            c["stage"] = "green"
                            c["phase_idx"] = c["next_idx"]
                            c["elapsed"] = 1
                            libsumo.trafficlight.setRedYellowGreenState(
                                c["tls_id"], c["phases"][c["phase_idx"]]["green_state"]
                            )

                cur_t = step_t + 1
                libsumo.simulation.step(float(cur_t))
                if cur_t == eval_begin:
                    tp_begin = int(libsumo.simulation.getParameter("", "stats.teleports.total"))
                    col_begin = int(libsumo.simulation.getParameter("", "stats.safety.collisions"))
                    ins_begin = int(libsumo.simulation.getParameter("", "stats.vehicles.inserted"))

            tp_end = int(libsumo.simulation.getParameter("", "stats.teleports.total"))
            col_end = int(libsumo.simulation.getParameter("", "stats.safety.collisions"))
            ins_end = int(libsumo.simulation.getParameter("", "stats.vehicles.inserted"))
            running_end = int(libsumo.simulation.getParameter("", "stats.vehicles.running"))
            waiting_end = int(libsumo.simulation.getParameter("", "stats.vehicles.waiting"))
        except Exception as exc:
            raise RuntimeError(f"libsumo step failed (Max-Pressure seed={seed}): {exc}") from None
        finally:
            libsumo.close()

        agg = _parse_edgedata_partitioned(
            traffic_xml=ed_out_path,
            e_main_set=e_main_set,
            emissions_xml=ed_em_out_path,
        )
        wall_time = time.perf_counter() - t0

        return SeedMetrics(
            seed=seed,
            time_loss_net_s=agg["time_loss_net_s"],
            time_loss_main_s=agg["time_loss_main_s"],
            time_loss_cross_s=agg["time_loss_cross_s"],
            co2_net_kg=agg["co2_net_kg"],
            co2_main_kg=agg["co2_main_kg"],
            co2_cross_kg=agg["co2_cross_kg"],
            fuel_net_kg=agg["fuel_net_kg"],
            fuel_main_kg=agg["fuel_main_kg"],
            fuel_cross_kg=agg["fuel_cross_kg"],
            waiting_net_s=agg["waiting_net_s"],
            waiting_main_s=agg["waiting_main_s"],
            waiting_cross_s=agg["waiting_cross_s"],
            speed_net_mps=agg["speed_net_mps"],
            speed_main_mps=agg["speed_main_mps"],
            speed_cross_mps=agg["speed_cross_mps"],
            delta_teleports=max(0, tp_end - tp_begin),
            delta_collisions=max(0, col_end - col_begin),
            delta_inserted=max(0, ins_end - ins_begin),
            inserted_total=ins_end,
            running_end=running_end,
            waiting_end=waiting_end,
            wall_time_s=wall_time,
        ).to_dict()
    finally:
        for tmp_file in (e2_def_path, ed_def_path, ed_out_path, ed_em_out_path):
            if tmp_file is not None:
                tmp_file.unlink(missing_ok=True)


def evaluate_max_pressure_seeds(
    cfg: Mapping[str, Any],
    repo_root: Path,
    spec: CorridorSpec,
    seeds: Sequence[int],
    regime: str = "base",
    heavy_share: float = 0.08,
    vtypes: str = "krauss",
    mode: str = "eval",
    n_workers: int = 8,
    fcd_paths: Mapping[int, str | Path] | None = None,
) -> list[SeedMetrics]:
    """Evaluate online Max-Pressure across a list of seeds using a spawn pool."""
    net_path = repo_root / cfg["network"]["net_file"]
    vtypes_path = repo_root / (
        cfg["demand"]["vtypes_krauss"] if vtypes == "krauss" else cfg["demand"]["vtypes_idm"]
    )
    with (repo_root / cfg["network"]["edge_partitions_file"]).open("r", encoding="utf-8") as fh:
        e_main_list = list(json.load(fh)["E_main"])

    mp_topo = build_max_pressure_topology(net_path, spec)
    sim_cfg = cfg["simulation"]
    eval_cfg = cfg.get("evaluation", {})
    shm_cfg = Path(sim_cfg["shm_dir"])
    shm_dir = shm_cfg if Path("/dev/shm").is_dir() else (Path(tempfile.gettempdir()) / "mex281_benchmark")
    teleport_s = int(sim_cfg["time_to_teleport_opt_s"] if mode == "opt" else sim_cfg["time_to_teleport_eval_s"])

    tasks = [
        {
            "net_path": str(net_path),
            "rou_path": str(route_file_path(repo_root, regime, int(seed), heavy_share)),
            "vtypes_path": str(vtypes_path),
            "seed": int(seed),
            "horizon_s": int(sim_cfg["horizon_s"]),
            "eval_begin_s": int(sim_cfg["eval_begin_s"]),
            "eval_end_s": int(sim_cfg["eval_end_s"]),
            "step_length_s": float(sim_cfg["step_length_s"]),
            "time_to_teleport_s": teleport_s,
            "shm_dir": str(shm_dir),
            "e_main": e_main_list,
            "mp_topology": mp_topo,
            "decision_interval_s": 10,
            "fcd_out_path": str(fcd_paths[int(seed)]) if (fcd_paths and int(seed) in fcd_paths) else None,
            "fcd_begin_s": int(eval_cfg.get("fcd_begin_s", sim_cfg["eval_begin_s"])),
            "fcd_max_leader_distance_m": float(eval_cfg.get("fcd_max_leader_distance_m", 150.0)),
        }
        for seed in seeds
    ]

    ctx = mp.get_context("spawn")
    workers = max(1, min(int(n_workers), len(tasks)))
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        raw = list(pool.map(_eval_max_pressure_worker, tasks))
    return [SeedMetrics.from_dict(r) for r in raw]
