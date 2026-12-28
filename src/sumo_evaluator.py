"""Headless libsumo Evaluator and Multi-Objective Hamiltonian Engine.

Implements Sections 2.2, 2.3, 3.3, and 3.4 of the MEX-281 benchmark:
- Strict immutability of `canek.net.xml`: candidate plans are injected as
  temporary `<additional>` XML files in `/dev/shm` and deleted in `try...finally`.
- Zero per-vehicle Python loops during MCMC: advances in two native C++ steps
  (`0 -> 900 s` warm-up discard, `900 -> 4500 s` stationary evaluation window),
  reads `stats.*` deltas via `libsumo.simulation.getParameter`, and aggregates
  partitioned (`E_main` vs. `E_cross`) observables from C++ `edgeData` XML.
- Dynamic SUMO version detection: uses a single merged traffic+emissions
  `<edgeData writeAttributes="..."/>` on SUMO >= 1.28 with automatic dual-file
  fallback on older versions.
- Explicit `mg -> kg` unit conversion for both `CO2_abs` and `fuel_abs`
  (SUMO >= 1.14 reports fuel in mg).
- Safe `multiprocessing` parallelism strictly via `get_context("spawn")`
  (never `fork` or `threading` with `libsumo`).
"""

from __future__ import annotations

import concurrent.futures
import gc
import json
import math
import multiprocessing as mp
import os
import re
import tempfile
import time
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.build_scenarios import route_file_path
from src.signal_operator import CorridorSpec, DiscreteSignalPlan, SignalState, realize_plan


MG_TO_KG = 1e-6

MERGED_EDGEDATA_ATTRS = (
    "timeLoss waitingTime speed sampledSeconds entered departed CO2_abs fuel_abs"
)


def parse_sumo_version(version_str: str) -> tuple[int, int, int]:
    """Parse a SUMO/libsumo version string like '1.29.0.1' into (major, minor, patch)."""
    nums = [int(tok) for tok in re.findall(r"\d+", str(version_str))]
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


# =============================================================================
# 1. Observable & Hamiltonian Data Structures
# =============================================================================


@dataclass(frozen=True)
class SeedMetrics:
    """Stationary [900, 4500] s observables for a single simulation seed."""

    seed: int
    time_loss_net_s: float
    time_loss_main_s: float
    time_loss_cross_s: float
    co2_net_kg: float
    co2_main_kg: float
    co2_cross_kg: float
    fuel_net_kg: float
    fuel_main_kg: float
    fuel_cross_kg: float
    waiting_net_s: float
    waiting_main_s: float
    waiting_cross_s: float
    speed_net_mps: float
    speed_main_mps: float
    speed_cross_mps: float
    delta_teleports: int
    delta_collisions: int
    delta_inserted: int
    inserted_total: int
    running_end: int
    waiting_end: int
    wall_time_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": int(self.seed),
            "time_loss_net_s": float(self.time_loss_net_s),
            "time_loss_main_s": float(self.time_loss_main_s),
            "time_loss_cross_s": float(self.time_loss_cross_s),
            "co2_net_kg": float(self.co2_net_kg),
            "co2_main_kg": float(self.co2_main_kg),
            "co2_cross_kg": float(self.co2_cross_kg),
            "fuel_net_kg": float(self.fuel_net_kg),
            "fuel_main_kg": float(self.fuel_main_kg),
            "fuel_cross_kg": float(self.fuel_cross_kg),
            "waiting_net_s": float(self.waiting_net_s),
            "waiting_main_s": float(self.waiting_main_s),
            "waiting_cross_s": float(self.waiting_cross_s),
            "speed_net_mps": float(self.speed_net_mps),
            "speed_main_mps": float(self.speed_main_mps),
            "speed_cross_mps": float(self.speed_cross_mps),
            "delta_teleports": int(self.delta_teleports),
            "delta_collisions": int(self.delta_collisions),
            "delta_inserted": int(self.delta_inserted),
            "inserted_total": int(self.inserted_total),
            "running_end": int(self.running_end),
            "waiting_end": int(self.waiting_end),
            "wall_time_s": float(self.wall_time_s),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SeedMetrics":
        return cls(
            seed=int(d["seed"]),
            time_loss_net_s=float(d["time_loss_net_s"]),
            time_loss_main_s=float(d["time_loss_main_s"]),
            time_loss_cross_s=float(d["time_loss_cross_s"]),
            co2_net_kg=float(d["co2_net_kg"]),
            co2_main_kg=float(d["co2_main_kg"]),
            co2_cross_kg=float(d["co2_cross_kg"]),
            fuel_net_kg=float(d["fuel_net_kg"]),
            fuel_main_kg=float(d["fuel_main_kg"]),
            fuel_cross_kg=float(d["fuel_cross_kg"]),
            waiting_net_s=float(d["waiting_net_s"]),
            waiting_main_s=float(d["waiting_main_s"]),
            waiting_cross_s=float(d["waiting_cross_s"]),
            speed_net_mps=float(d["speed_net_mps"]),
            speed_main_mps=float(d["speed_main_mps"]),
            speed_cross_mps=float(d["speed_cross_mps"]),
            delta_teleports=int(d["delta_teleports"]),
            delta_collisions=int(d["delta_collisions"]),
            delta_inserted=int(d["delta_inserted"]),
            inserted_total=int(d["inserted_total"]),
            running_end=int(d["running_end"]),
            waiting_end=int(d["waiting_end"]),
            wall_time_s=float(d["wall_time_s"]),
        )


@dataclass(frozen=True)
class ReferenceBaseline:
    """Normalization anchor (D0, E0, W0, E_cross0, N_ins0) from Field/Default q_0."""

    D0: float
    E0: float
    W0: float
    E_cross0: float
    N_ins0: float
    seeds: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        for name, val in (
            ("D0", self.D0),
            ("E0", self.E0),
            ("W0", self.W0),
            ("E_cross0", self.E_cross0),
            ("N_ins0", self.N_ins0),
        ):
            if val <= 0.0 or not math.isfinite(val):
                raise ValueError(f"Reference baseline {name} must be finite and > 0, got {val}")

    @classmethod
    def from_seed_metrics(cls, metrics: Sequence[SeedMetrics]) -> "ReferenceBaseline":
        if not metrics:
            raise ValueError("Cannot build ReferenceBaseline from empty metrics")
        return cls(
            D0=float(np.mean([m.time_loss_net_s for m in metrics])),
            E0=float(np.mean([m.co2_net_kg for m in metrics])),
            W0=max(1.0, float(np.mean([m.waiting_net_s for m in metrics]))),
            E_cross0=max(1e-6, float(np.mean([m.co2_cross_kg for m in metrics]))),
            N_ins0=max(1.0, float(np.mean([m.delta_inserted for m in metrics]))),
            seeds=tuple(int(m.seed) for m in metrics),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "D0": float(self.D0),
            "E0": float(self.E0),
            "W0": float(self.W0),
            "E_cross0": float(self.E_cross0),
            "N_ins0": float(self.N_ins0),
            "seeds": [int(s) for s in self.seeds],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ReferenceBaseline":
        return cls(
            D0=float(d["D0"]),
            E0=float(d["E0"]),
            W0=float(d["W0"]),
            E_cross0=float(d["E_cross0"]),
            N_ins0=float(d["N_ins0"]),
            seeds=tuple(int(s) for s in d.get("seeds", ())),
        )


@dataclass(frozen=True)
class HamiltonianWeights:
    """Convex multi-objective weight triple (w_D, w_E, w_W)."""

    w_D: float
    w_E: float
    w_W: float = 0.0
    name: str = "custom"

    def __post_init__(self) -> None:
        if self.w_D < 0.0 or self.w_E < 0.0 or self.w_W < 0.0:
            raise ValueError("Hamiltonian weights must be non-negative")
        total = self.w_D + self.w_E + self.w_W
        if not math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"Hamiltonian weights must sum to 1.0, got {total}")

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "w_D": float(self.w_D), "w_E": float(self.w_E), "w_W": float(self.w_W)}


@dataclass(frozen=True)
class GuardrailParams:
    """Physical integrity and cross-street equity barrier parameters Phi_guard."""

    lambda_tp: float = 10.0
    lambda_col: float = 5.0
    lambda_ins: float = 20.0
    lambda_cross: float = 15.0
    kappa_cross: float = 1.12

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "GuardrailParams":
        g = cfg["hamiltonian"]["guardrails"]
        return cls(
            lambda_tp=float(g["lambda_tp"]),
            lambda_col=float(g["lambda_col"]),
            lambda_ins=float(g["lambda_ins"]),
            lambda_cross=float(g["lambda_cross"]),
            kappa_cross=float(g["kappa_cross"]),
        )


@dataclass(frozen=True)
class EvaluationResult:
    """Aggregated CRN Hamiltonian evaluation for a candidate state q."""

    hamiltonian: float
    objective_core: float
    guardrail_penalty: float
    guardrail_breakdown: dict[str, float]
    mean_metrics: dict[str, float]
    per_seed: tuple[SeedMetrics, ...]


def compute_hamiltonian(
    per_seed_metrics: Sequence[SeedMetrics],
    ref: ReferenceBaseline,
    weights: HamiltonianWeights,
    guardrails: GuardrailParams,
) -> EvaluationResult:
    """Compute dimensionless multi-objective Hamiltonian H(q; w) (Section 2.3):

        H(q; w) = w_D * D_bar/D0 + w_E * E_bar/E0 + w_W * W_bar/W0 + Phi_guard(q)

        Phi_guard(q) = lambda_tp * (dN_tp / max(1, N_ins))
                     + lambda_col * dN_col
                     + lambda_ins * max(0, 1 - N_ins / N_ins0)^2
                     + lambda_cross * max(0, E_cross / E_cross0 - kappa_cross)^2
    """
    if not per_seed_metrics:
        raise ValueError("per_seed_metrics cannot be empty")

    d_bar = float(np.mean([m.time_loss_net_s for m in per_seed_metrics]))
    e_bar = float(np.mean([m.co2_net_kg for m in per_seed_metrics]))
    w_bar = float(np.mean([m.waiting_net_s for m in per_seed_metrics]))
    e_cross_bar = float(np.mean([m.co2_cross_kg for m in per_seed_metrics]))
    d_tp_bar = float(np.mean([m.delta_teleports for m in per_seed_metrics]))
    d_col_bar = float(np.mean([m.delta_collisions for m in per_seed_metrics]))
    n_ins_bar = float(np.mean([m.delta_inserted for m in per_seed_metrics]))

    obj_core = (
        weights.w_D * (d_bar / ref.D0)
        + weights.w_E * (e_bar / ref.E0)
        + weights.w_W * (w_bar / ref.W0)
    )

    pen_tp = guardrails.lambda_tp * (d_tp_bar / max(1.0, n_ins_bar))
    pen_col = guardrails.lambda_col * d_col_bar
    ins_shortfall = max(0.0, 1.0 - (n_ins_bar / ref.N_ins0))
    pen_ins = guardrails.lambda_ins * (ins_shortfall ** 2)
    cross_excess = max(0.0, (e_cross_bar / ref.E_cross0) - guardrails.kappa_cross)
    pen_cross = guardrails.lambda_cross * (cross_excess ** 2)

    phi_guard = pen_tp + pen_col + pen_ins + pen_cross
    h_total = obj_core + phi_guard

    mean_metrics = {
        "time_loss_net_s": d_bar,
        "time_loss_main_s": float(np.mean([m.time_loss_main_s for m in per_seed_metrics])),
        "time_loss_cross_s": float(np.mean([m.time_loss_cross_s for m in per_seed_metrics])),
        "co2_net_kg": e_bar,
        "co2_main_kg": float(np.mean([m.co2_main_kg for m in per_seed_metrics])),
        "co2_cross_kg": e_cross_bar,
        "fuel_net_kg": float(np.mean([m.fuel_net_kg for m in per_seed_metrics])),
        "fuel_main_kg": float(np.mean([m.fuel_main_kg for m in per_seed_metrics])),
        "fuel_cross_kg": float(np.mean([m.fuel_cross_kg for m in per_seed_metrics])),
        "waiting_net_s": w_bar,
        "waiting_main_s": float(np.mean([m.waiting_main_s for m in per_seed_metrics])),
        "waiting_cross_s": float(np.mean([m.waiting_cross_s for m in per_seed_metrics])),
        "speed_net_mps": float(np.mean([m.speed_net_mps for m in per_seed_metrics])),
        "speed_main_mps": float(np.mean([m.speed_main_mps for m in per_seed_metrics])),
        "speed_cross_mps": float(np.mean([m.speed_cross_mps for m in per_seed_metrics])),
        "delta_teleports": d_tp_bar,
        "delta_collisions": d_col_bar,
        "delta_inserted": n_ins_bar,
    }

    return EvaluationResult(
        hamiltonian=float(h_total),
        objective_core=float(obj_core),
        guardrail_penalty=float(phi_guard),
        guardrail_breakdown={
            "tp": float(pen_tp),
            "col": float(pen_col),
            "ins": float(pen_ins),
            "cross": float(pen_cross),
        },
        mean_metrics=mean_metrics,
        per_seed=tuple(per_seed_metrics),
    )


# =============================================================================
# 2. Spawn-Safe Single-Seed libsumo Worker
# =============================================================================


def _parse_edgedata_partitioned(
    traffic_xml: Path,
    e_main_set: set[str],
    emissions_xml: Path | None = None,
) -> dict[str, float]:
    """Aggregate [900, 4500] s edgeData XML into Net / Main / Cross totals.

    Converts CO2_abs and fuel_abs explicitly from mg to kg (MG_TO_KG = 1e-6).
    """
    d_main = d_cross = 0.0
    w_main = w_cross = 0.0
    e_main_mg = e_cross_mg = 0.0
    f_main_mg = f_cross_mg = 0.0
    ssec_main = ssec_cross = 0.0
    spd_num_main = spd_num_cross = 0.0

    tree = ET.parse(traffic_xml)
    for iv in tree.getroot().findall("interval"):
        for elem in iv.findall("edge"):
            eid = elem.attrib["id"]
            is_main = eid in e_main_set
            tl = float(elem.attrib.get("timeLoss", 0.0))
            wt = float(elem.attrib.get("waitingTime", 0.0))
            ssec = float(elem.attrib.get("sampledSeconds", 0.0))
            spd = float(elem.attrib.get("speed", 0.0))
            if is_main:
                d_main += tl
                w_main += wt
                ssec_main += ssec
                spd_num_main += ssec * spd
            else:
                d_cross += tl
                w_cross += wt
                ssec_cross += ssec
                spd_num_cross += ssec * spd

            if emissions_xml is None:
                co2 = float(elem.attrib.get("CO2_abs", 0.0))
                fuel = float(elem.attrib.get("fuel_abs", 0.0))
                if is_main:
                    e_main_mg += co2
                    f_main_mg += fuel
                else:
                    e_cross_mg += co2
                    f_cross_mg += fuel

    if emissions_xml is not None:
        etree = ET.parse(emissions_xml)
        for iv in etree.getroot().findall("interval"):
            for elem in iv.findall("edge"):
                eid = elem.attrib["id"]
                co2 = float(elem.attrib.get("CO2_abs", 0.0))
                fuel = float(elem.attrib.get("fuel_abs", 0.0))
                if eid in e_main_set:
                    e_main_mg += co2
                    f_main_mg += fuel
                else:
                    e_cross_mg += co2
                    f_cross_mg += fuel

    ssec_net = ssec_main + ssec_cross
    return {
        "time_loss_main_s": d_main,
        "time_loss_cross_s": d_cross,
        "time_loss_net_s": d_main + d_cross,
        "waiting_main_s": w_main,
        "waiting_cross_s": w_cross,
        "waiting_net_s": w_main + w_cross,
        "co2_main_kg": e_main_mg * MG_TO_KG,
        "co2_cross_kg": e_cross_mg * MG_TO_KG,
        "co2_net_kg": (e_main_mg + e_cross_mg) * MG_TO_KG,
        "fuel_main_kg": f_main_mg * MG_TO_KG,
        "fuel_cross_kg": f_cross_mg * MG_TO_KG,
        "fuel_net_kg": (f_main_mg + f_cross_mg) * MG_TO_KG,
        "speed_main_mps": (spd_num_main / ssec_main) if ssec_main > 0.0 else 0.0,
        "speed_cross_mps": (spd_num_cross / ssec_cross) if ssec_cross > 0.0 else 0.0,
        "speed_net_mps": ((spd_num_main + spd_num_cross) / ssec_net) if ssec_net > 0.0 else 0.0,
    }


def _eval_single_seed_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Top-level spawn-safe worker executing one ballistic libsumo simulation."""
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
    plan_xml_str: str | None = task.get("plan_xml_str")
    extra_add_files: list[str] = list(task.get("extra_additional_files") or [])
    fcd_out_path: str | None = task.get("fcd_out_path")
    fcd_begin_s = int(task.get("fcd_begin_s", eval_begin))
    fcd_max_leader = float(task.get("fcd_max_leader_distance_m", 150.0))

    shm_dir.mkdir(parents=True, exist_ok=True)
    uid = f"ev_{os.getpid()}_{uuid.uuid4().hex}"
    plan_tmp_path: Path | None = None
    ed_def_path = shm_dir / f"{uid}_ed_def.add.xml"
    ed_out_path = shm_dir / f"{uid}_ed_out.xml"
    ed_em_out_path: Path | None = None

    use_merged = parse_sumo_version(getattr(libsumo, "__version__", "1.29.0")) >= (1, 28, 0)

    try:
        additional_files: list[str] = [vtypes_path]
        additional_files.extend(extra_add_files)

        if plan_xml_str is not None:
            plan_tmp_path = shm_dir / f"{uid}_tls.add.xml"
            plan_tmp_path.write_text(plan_xml_str, encoding="utf-8")
            additional_files.append(str(plan_tmp_path))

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
        additional_files.append(str(ed_def_path))

        cmd = [
            "sumo",
            "--net-file",
            net_path,
            "--route-files",
            rou_path,
            "--additional-files",
            ",".join(additional_files),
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

        try:
            libsumo.start(cmd)
        except Exception as exc:
            raise RuntimeError(f"libsumo start failed (seed={seed}): {exc}") from None
        try:
            # Native C++ advance over warm-up [0, 900] s
            libsumo.simulation.step(float(eval_begin))
            tp_begin = int(libsumo.simulation.getParameter("", "stats.teleports.total"))
            col_begin = int(libsumo.simulation.getParameter("", "stats.safety.collisions"))
            ins_begin = int(libsumo.simulation.getParameter("", "stats.vehicles.inserted"))

            # Native C++ advance over stationary evaluation window [900, 4500] s
            libsumo.simulation.step(float(eval_end))
            tp_end = int(libsumo.simulation.getParameter("", "stats.teleports.total"))
            col_end = int(libsumo.simulation.getParameter("", "stats.safety.collisions"))
            ins_end = int(libsumo.simulation.getParameter("", "stats.vehicles.inserted"))
            running_end = int(libsumo.simulation.getParameter("", "stats.vehicles.running"))
            waiting_end = int(libsumo.simulation.getParameter("", "stats.vehicles.waiting"))
        except Exception as exc:
            raise RuntimeError(f"libsumo simulation failed (seed={seed}): {exc}") from None
        finally:
            libsumo.close()

        agg = _parse_edgedata_partitioned(
            traffic_xml=ed_out_path,
            e_main_set=e_main_set,
            emissions_xml=ed_em_out_path,
        )
        wall_time = time.perf_counter() - t0

        metrics = SeedMetrics(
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
        )
        return metrics.to_dict()
    finally:
        for tmp_file in (plan_tmp_path, ed_def_path, ed_out_path, ed_em_out_path):
            if tmp_file is not None:
                tmp_file.unlink(missing_ok=True)


# =============================================================================
# 3. Persistent Spawn-Pool Evaluator Class
# =============================================================================


class SumoEvaluator:
    """Persistent `spawn`-pool evaluator for deterministic CRN SUMO simulations."""

    def __init__(
        self,
        cfg: Mapping[str, Any],
        repo_root: str | Path,
        spec: CorridorSpec | None = None,
        n_workers: int = 8,
        max_tasks_per_child: int | None = 60,
    ) -> None:
        self.cfg = cfg
        self.repo_root = Path(repo_root)
        self.net_path = self.repo_root / cfg["network"]["net_file"]
        self.vtypes_krauss = self.repo_root / cfg["demand"]["vtypes_krauss"]
        self.vtypes_idm = self.repo_root / cfg["demand"]["vtypes_idm"]
        self.program_id_opt = str(cfg["signal_operator"].get("program_id_opt", "opt"))

        meta_path = self.repo_root / cfg["network"]["tls_metadata_file"]
        self.spec = spec if spec is not None else CorridorSpec.from_json(meta_path)

        part_path = self.repo_root / cfg["network"]["edge_partitions_file"]
        with part_path.open("r", encoding="utf-8") as fh:
            self.partitions = json.load(fh)
        self.e_main_list: list[str] = list(self.partitions["E_main"])

        sim_cfg = cfg["simulation"]
        self.horizon_s = int(sim_cfg["horizon_s"])
        self.eval_begin_s = int(sim_cfg["eval_begin_s"])
        self.eval_end_s = int(sim_cfg["eval_end_s"])
        self.step_length_s = float(sim_cfg["step_length_s"])
        self.tp_opt_s = int(sim_cfg["time_to_teleport_opt_s"])
        self.tp_eval_s = int(sim_cfg["time_to_teleport_eval_s"])

        shm_cfg = Path(sim_cfg["shm_dir"])
        self.shm_dir = shm_cfg if Path("/dev/shm").is_dir() else (Path(tempfile.gettempdir()) / "mex281_benchmark")
        self.shm_dir.mkdir(parents=True, exist_ok=True)

        self.n_workers = max(1, int(n_workers))
        self.max_tasks_per_child = (
            None if max_tasks_per_child is None else max(1, int(max_tasks_per_child))
        )
        self._pool: concurrent.futures.ProcessPoolExecutor | None = None

    def start(self) -> "SumoEvaluator":
        if self._pool is None and self.n_workers > 1:
            ctx = mp.get_context("spawn")
            self._pool = concurrent.futures.ProcessPoolExecutor(
                max_workers=self.n_workers,
                mp_context=ctx,
                max_tasks_per_child=self.max_tasks_per_child,
            )
        return self

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        gc.collect()

    def __enter__(self) -> "SumoEvaluator":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _build_task(
        self,
        seed: int,
        regime: str,
        heavy_share: float,
        vtypes: str,
        mode: str,
        plan_xml_str: str | None,
        extra_additional_files: Sequence[str | Path] | None = None,
        fcd_out_path: str | Path | None = None,
    ) -> dict[str, Any]:
        if mode not in ("opt", "eval"):
            raise ValueError(f"mode must be 'opt' or 'eval', got {mode!r}")
        if vtypes not in ("krauss", "idm"):
            raise ValueError(f"vtypes must be 'krauss' or 'idm', got {vtypes!r}")

        rou_path = route_file_path(self.repo_root, regime, int(seed), float(heavy_share))
        if not rou_path.exists():
            raise FileNotFoundError(f"Route file not found: {rou_path}")

        eval_cfg = self.cfg.get("evaluation", {})
        return {
            "net_path": str(self.net_path),
            "rou_path": str(rou_path),
            "vtypes_path": str(self.vtypes_krauss if vtypes == "krauss" else self.vtypes_idm),
            "seed": int(seed),
            "horizon_s": self.horizon_s,
            "eval_begin_s": self.eval_begin_s,
            "eval_end_s": self.eval_end_s,
            "step_length_s": self.step_length_s,
            "time_to_teleport_s": self.tp_opt_s if mode == "opt" else self.tp_eval_s,
            "shm_dir": str(self.shm_dir),
            "e_main": self.e_main_list,
            "plan_xml_str": plan_xml_str,
            "extra_additional_files": [str(p) for p in (extra_additional_files or [])],
            "fcd_out_path": str(fcd_out_path) if fcd_out_path is not None else None,
            "fcd_begin_s": int(eval_cfg.get("fcd_begin_s", self.eval_begin_s)),
            "fcd_max_leader_distance_m": float(eval_cfg.get("fcd_max_leader_distance_m", 150.0)),
        }

    def _run_tasks(self, tasks: Sequence[dict[str, Any]]) -> list[SeedMetrics]:
        if not tasks:
            return []
        if self.n_workers == 1 or len(tasks) == 1:
            # Even for 1 worker, isolate libsumo cleanly in a spawn subprocess when pool is active
            if self._pool is not None:
                raw_results = list(self._pool.map(_eval_single_seed_worker, tasks))
            else:
                ctx = mp.get_context("spawn")
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=1,
                    mp_context=ctx,
                    max_tasks_per_child=self.max_tasks_per_child,
                ) as pool:
                    raw_results = list(pool.map(_eval_single_seed_worker, tasks))
        else:
            if self._pool is not None:
                raw_results = list(self._pool.map(_eval_single_seed_worker, tasks))
            else:
                ctx = mp.get_context("spawn")
                workers = min(self.n_workers, len(tasks))
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=ctx,
                    max_tasks_per_child=self.max_tasks_per_child,
                ) as pool:
                    raw_results = list(pool.map(_eval_single_seed_worker, tasks))
        return [SeedMetrics.from_dict(r) for r in raw_results]

    def evaluate_plan_seeds(
        self,
        plan: DiscreteSignalPlan | None,
        seeds: Sequence[int],
        regime: str = "base",
        heavy_share: float = 0.08,
        vtypes: str = "krauss",
        mode: str = "opt",
        extra_additional_files: Sequence[str | Path] | None = None,
        fcd_paths: Mapping[int, str | Path] | None = None,
    ) -> list[SeedMetrics]:
        """Evaluate a deterministic DiscreteSignalPlan (or Field/Default if None) across seeds."""
        plan_xml = plan.to_xml_string(program_id=self.program_id_opt) if plan is not None else None
        tasks = [
            self._build_task(
                seed=int(seed),
                regime=regime,
                heavy_share=heavy_share,
                vtypes=vtypes,
                mode=mode,
                plan_xml_str=plan_xml,
                extra_additional_files=extra_additional_files,
                fcd_out_path=(fcd_paths.get(int(seed)) if fcd_paths is not None else None),
            )
            for seed in seeds
        ]
        return self._run_tasks(tasks)

    def compute_reference_baseline(
        self,
        seeds: Sequence[int],
        regime: str = "base",
        heavy_share: float = 0.08,
        mode: str = "opt",
    ) -> tuple[ReferenceBaseline, list[SeedMetrics]]:
        """Evaluate Field/Default (q_0) on training seeds to anchor dimensionless H(q)."""
        metrics = self.evaluate_plan_seeds(
            plan=None,
            seeds=seeds,
            regime=regime,
            heavy_share=heavy_share,
            vtypes="krauss",
            mode=mode,
        )
        return ReferenceBaseline.from_seed_metrics(metrics), metrics

    def evaluate_states_batch(
        self,
        states: Sequence[SignalState],
        seeds: Sequence[int],
        ref: ReferenceBaseline,
        weights: HamiltonianWeights,
        guardrails: GuardrailParams,
        regime: str = "base",
        heavy_share: float = 0.08,
        mode: str = "opt",
    ) -> list[EvaluationResult]:
        """Evaluate a batch of M states x R_opt seeds concurrently in one spawn batch."""
        n_seeds = len(seeds)
        tasks: list[dict[str, Any]] = []
        for state in states:
            plan = realize_plan(state, self.spec)
            plan_xml = plan.to_xml_string(program_id=self.program_id_opt)
            for seed in seeds:
                tasks.append(
                    self._build_task(
                        seed=int(seed),
                        regime=regime,
                        heavy_share=heavy_share,
                        vtypes="krauss",
                        mode=mode,
                        plan_xml_str=plan_xml,
                    )
                )

        flat_metrics = self._run_tasks(tasks)
        results: list[EvaluationResult] = []
        for idx in range(len(states)):
            chunk = flat_metrics[idx * n_seeds : (idx + 1) * n_seeds]
            results.append(compute_hamiltonian(chunk, ref=ref, weights=weights, guardrails=guardrails))
        return results

    def evaluate_state(
        self,
        state: SignalState,
        seeds: Sequence[int],
        ref: ReferenceBaseline,
        weights: HamiltonianWeights,
        guardrails: GuardrailParams,
        regime: str = "base",
        heavy_share: float = 0.08,
        mode: str = "opt",
    ) -> EvaluationResult:
        """Evaluate a single SignalState q across CRN training seeds."""
        return self.evaluate_states_batch(
            states=[state],
            seeds=seeds,
            ref=ref,
            weights=weights,
            guardrails=guardrails,
            regime=regime,
            heavy_share=heavy_share,
            mode=mode,
        )[0]

    def leftover_shm_files(self) -> list[str]:
        """Return any residual files in shm_dir (must be empty after clean runs)."""
        if not self.shm_dir.exists():
            return []
        return sorted(p.name for p in self.shm_dir.iterdir())
