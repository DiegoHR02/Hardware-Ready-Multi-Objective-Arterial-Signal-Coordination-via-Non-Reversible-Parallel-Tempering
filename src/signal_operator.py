"""Conservative Signal Timing Operator on the Configuration Manifold Q.

Implements Section 2.1 and Section 2.4 (symmetric proposal kernels) of the
MEX-281 corridor benchmark specification:

    Q = [C_min, C_max] x T^{N-1} x prod_{i=1}^N Delta^{P_i - 1}

Key structural invariants guaranteed by construction:
1. Algebraic cycle-floor guard:
       C_min = max(60, max_i (G_i^min + L_i) + Delta_margin)
   ensuring strictly positive assignable surplus S_i(C) = C - L_i - G_i^min > 0
   for every intersection i and every C in [C_min, C_max].
2. Translational gauge fixing on the offset torus:
       phi_tilde_1 == 0  (index 0 fixed identically to zero)
   eliminating the global translational zero-mode that invalidates Split-Rhat.
3. Conservative simplex green splits with exact 1-second discretization via
   the Largest Remainder Method (Hamilton method):
       sum_p g_hat_{i,p} + L_i == C_hat  EXACTLY at every intersection i,
       g_hat_{i,p} >= g_{i,p}^min        for every phase p.
4. Strictly symmetric MCMC proposal kernels (q(q'|q) == q(q|q'), Hastings
   ratio identically 1.0) using exact mirror reflection R_{[a,b]} and wrapped
   toroidal perturbations — never np.clip.
5. Atomic, non-mutating SUMO <additional> XML serialization in /dev/shm with
   guaranteed try...finally cleanup.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import tempfile
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np


# =============================================================================
# 1. Exact Specular Reflection & Toroidal Wrapping Primitives
# =============================================================================


def reflect_interval(
    x: float | np.ndarray,
    low: float,
    high: float,
) -> float | np.ndarray:
    """Exact specular (mirror) reflection R_{[low, high]}(x) onto [low, high].

    Uses the triangle-wave folding of period 2*(high - low), which handles
    arbitrary excursion magnitudes (including multiple bounces) with exact
    symmetry for any symmetric noise kernel eta ~ f(|eta|):

        q(y | x) == q(x | y)  for all x, y in [low, high].

    Unlike clipping (np.clip), mirror reflection produces zero probability
    mass accumulation on the boundaries and preserves detailed balance with
    Hastings ratio identically 1.
    """
    if high < low:
        raise ValueError(f"Invalid reflection interval: low={low} > high={high}")

    is_scalar = np.ndim(x) == 0
    span = float(high - low)

    if span == 0.0:
        if is_scalar:
            return float(low)
        return np.full_like(np.asarray(x, dtype=np.float64), float(low))

    arr = np.asarray(x, dtype=np.float64)
    period = 2.0 * span
    u = np.mod(arr - low, period)
    reflected = np.where(u <= span, low + u, low + (period - u))
    # Guard against tiny floating-point overshoot beyond [low, high]
    reflected = np.minimum(np.maximum(reflected, low), high)

    if is_scalar:
        return float(reflected)
    return reflected


def wrap_unit_torus(x: float | np.ndarray) -> float | np.ndarray:
    """Wrap scalar or array onto the unit circle S^1 ~= [0, 1)."""
    is_scalar = np.ndim(x) == 0
    wrapped = np.mod(np.asarray(x, dtype=np.float64), 1.0)
    # Guard edge case where mod(-1e-17, 1.0) == 1.0 in IEEE-754
    wrapped = np.where(wrapped >= 1.0, 0.0, wrapped)
    if is_scalar:
        return float(wrapped)
    return wrapped


def reflected_gaussian_density(
    y: float,
    x: float,
    sigma: float,
    low: float,
    high: float,
    n_terms: int = 15,
) -> float:
    """Exact transition density q(y | x) of R_{[low, high]}(x + N(0, sigma^2)).

    Evaluates the image-charge sum over k in [-n_terms, n_terms]:
        q(y|x) = sum_k [ phi_sigma(y - x + 2kL) + phi_sigma(2a - y - x + 2kL) ]
    Used for analytical verification of detailed-balance symmetry q(y|x) == q(x|y).
    """
    if sigma <= 0.0:
        raise ValueError("sigma must be strictly positive")
    if not (low <= x <= high and low <= y <= high):
        return 0.0
    span = high - low
    if span <= 0.0:
        raise ValueError("Reflected density requires non-degenerate interval high > low")

    period = 2.0 * span
    inv_norm = 1.0 / (math.sqrt(2.0 * math.pi) * sigma)
    inv_2var = 0.5 / (sigma * sigma)
    total = 0.0
    for k in range(-n_terms, n_terms + 1):
        shift = k * period
        d_direct = (y - x) + shift
        d_mirror = (2.0 * low - y - x) + shift
        total += math.exp(-d_direct * d_direct * inv_2var)
        total += math.exp(-d_mirror * d_mirror * inv_2var)
    return inv_norm * total


def wrapped_gaussian_density(
    y: float,
    x: float,
    sigma: float,
    n_terms: int = 15,
) -> float:
    """Exact transition density q(y | x) of (x + N(0, sigma^2)) mod 1 on S^1."""
    if sigma <= 0.0:
        raise ValueError("sigma must be strictly positive")
    y_w = float(wrap_unit_torus(y))
    x_w = float(wrap_unit_torus(x))
    inv_norm = 1.0 / (math.sqrt(2.0 * math.pi) * sigma)
    inv_2var = 0.5 / (sigma * sigma)
    total = 0.0
    for k in range(-n_terms, n_terms + 1):
        diff = (y_w - x_w) + k
        total += math.exp(-diff * diff * inv_2var)
    return inv_norm * total


# =============================================================================
# 2. Largest Remainder Method (Exact 1-Second Discretization)
# =============================================================================


def largest_remainder_allocate(
    weights: Sequence[float] | np.ndarray,
    total_int: int,
) -> np.ndarray:
    """Distribute integer `total_int` across bins using the Largest Remainder Method.

    Given non-negative simplex weights summing to 1 and integer `total_int >= 0`:
      1. Compute exact quotas q_p = w_p * total_int.
      2. Take integer floors f_p = floor(q_p) and remainders r_p = q_p - f_p.
      3. Distribute the exact deficit R = total_int - sum_p f_p by adding +1 to
         the R phases with largest remainders (deterministic tie-breaking by
         ascending phase index).

    Guarantees:
      - all allocations >= 0 (int64)
      - sum(allocations) == total_int EXACTLY
    """
    if total_int < 0:
        raise ValueError(f"total_int must be >= 0, got {total_int}")

    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or w.size == 0:
        raise ValueError("weights must be a non-empty 1D array")
    if np.any(~np.isfinite(w)) or np.any(w < -1e-12):
        raise ValueError(f"weights must be finite and non-negative, got {w}")

    w = np.maximum(w, 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        raise ValueError("weights sum must be strictly positive")
    w = w / w_sum

    if total_int == 0:
        return np.zeros(w.size, dtype=np.int64)

    quotas = w * float(total_int)
    floors = np.floor(quotas).astype(np.int64)
    remainders = quotas - floors
    deficit = int(total_int - int(np.sum(floors)))

    if deficit > 0:
        # Sort by descending remainder, deterministic tie-break by index
        order = sorted(range(w.size), key=lambda idx: (-float(remainders[idx]), idx))
        for idx in order[:deficit]:
            floors[idx] += 1
    elif deficit < 0:
        # Defensive guard against IEEE-754 sum(w) == 1 + eps pushing an exact integer
        order = sorted(range(w.size), key=lambda idx: (float(remainders[idx]), -idx))
        for idx in order[:(-deficit)]:
            if floors[idx] > 0:
                floors[idx] -= 1

    if int(np.sum(floors)) != total_int or np.any(floors < 0):
        raise RuntimeError(
            f"Largest remainder invariant violated: sum={np.sum(floors)} != {total_int}"
        )
    return floors


# =============================================================================
# 3. Corridor & Intersection Metadata Specifications
# =============================================================================


@dataclass(frozen=True)
class PhaseSpec:
    """Specification of one effective green phase and its fixed clearance phases."""

    index: int
    green_state: str
    g_min: int
    is_arterial: bool = False
    yellow_state: str | None = None
    yellow_duration: int = 3
    all_red_state: str | None = None
    all_red_duration: int = 1

    def __post_init__(self) -> None:
        if not self.green_state:
            raise ValueError("green_state cannot be empty")
        if self.g_min < 1:
            raise ValueError(f"g_min must be >= 1, got {self.g_min}")
        if self.yellow_duration < 0 or self.all_red_duration < 0:
            raise ValueError("Clearance durations must be non-negative")
        if self.yellow_duration > 0 and not self.yellow_state:
            raise ValueError("yellow_state must be provided when yellow_duration > 0")
        if self.all_red_duration > 0 and not self.all_red_state:
            raise ValueError("all_red_state must be provided when all_red_duration > 0")
        if self.yellow_state is not None and len(self.yellow_state) != len(self.green_state):
            raise ValueError("yellow_state length must match green_state length")
        if self.all_red_state is not None and len(self.all_red_state) != len(self.green_state):
            raise ValueError("all_red_state length must match green_state length")

    @property
    def clearance_duration(self) -> int:
        return int(self.yellow_duration + self.all_red_duration)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": int(self.index),
            "green_state": self.green_state,
            "g_min": int(self.g_min),
            "is_arterial": bool(self.is_arterial),
            "yellow_state": self.yellow_state,
            "yellow_duration": int(self.yellow_duration),
            "all_red_state": self.all_red_state,
            "all_red_duration": int(self.all_red_duration),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PhaseSpec":
        return cls(
            index=int(data["index"]),
            green_state=str(data["green_state"]),
            g_min=int(data["g_min"]),
            is_arterial=bool(data.get("is_arterial", False)),
            yellow_state=data.get("yellow_state"),
            yellow_duration=int(data.get("yellow_duration", 3)),
            all_red_state=data.get("all_red_state"),
            all_red_duration=int(data.get("all_red_duration", 1)),
        )


@dataclass(frozen=True)
class IntersectionSpec:
    """Specification of a single active signalized intersection along MEX-281."""

    tls_id: str
    order_index: int
    x: float
    y: float
    phases: tuple[PhaseSpec, ...]
    default_cycle: int | None = None
    default_offset: int = 0
    default_green_durations: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if len(self.phases) < 2:
            raise ValueError(
                f"Intersection {self.tls_id} must have P_i >= 2 green phases, "
                f"got {len(self.phases)}"
            )
        state_len = len(self.phases[0].green_state)
        for p in self.phases:
            if len(p.green_state) != state_len:
                raise ValueError(
                    f"Inconsistent SUMO signal state length in TLS {self.tls_id}"
                )
        if self.default_green_durations is not None:
            if len(self.default_green_durations) != len(self.phases):
                raise ValueError(
                    f"default_green_durations length mismatch in TLS {self.tls_id}"
                )

    @property
    def num_phases(self) -> int:
        return len(self.phases)

    @property
    def lost_time(self) -> int:
        """Total clearance/lost time L_i = sum_p (y_{i,p} + r_{i,p})."""
        return sum(p.clearance_duration for p in self.phases)

    @property
    def min_green_sum(self) -> int:
        """Sum of minimum green times G_i^min = sum_p g_{i,p}^min."""
        return sum(p.g_min for p in self.phases)

    @property
    def min_feasible_cycle(self) -> int:
        """Strict lower bound G_i^min + L_i before safety margin."""
        return self.min_green_sum + self.lost_time

    def net_green(self, cycle: float) -> float:
        return float(cycle) - float(self.lost_time)

    def surplus_green(self, cycle: float) -> float:
        return self.net_green(cycle) - float(self.min_green_sum)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tls_id": self.tls_id,
            "order_index": int(self.order_index),
            "x": float(self.x),
            "y": float(self.y),
            "num_phases": self.num_phases,
            "lost_time": self.lost_time,
            "min_green_sum": self.min_green_sum,
            "min_feasible_cycle": self.min_feasible_cycle,
            "phases": [p.to_dict() for p in self.phases],
            "default_cycle": int(self.default_cycle) if self.default_cycle is not None else None,
            "default_offset": int(self.default_offset),
            "default_green_durations": (
                [int(g) for g in self.default_green_durations]
                if self.default_green_durations is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "IntersectionSpec":
        default_greens = data.get("default_green_durations")
        return cls(
            tls_id=str(data["tls_id"]),
            order_index=int(data["order_index"]),
            x=float(data["x"]),
            y=float(data["y"]),
            phases=tuple(PhaseSpec.from_dict(p) for p in data["phases"]),
            default_cycle=(
                int(data["default_cycle"]) if data.get("default_cycle") is not None else None
            ),
            default_offset=int(data.get("default_offset", 0)),
            default_green_durations=(
                tuple(int(g) for g in default_greens) if default_greens is not None else None
            ),
        )


@dataclass(frozen=True)
class CorridorSpec:
    """Full corridor specification defining the manifold Q and algebraic guard C_min."""

    intersections: tuple[IntersectionSpec, ...]
    c_min_floor: int = 60
    c_min_margin: int = 4
    c_max: int = 120
    c_min: int = field(init=False)

    def __post_init__(self) -> None:
        if len(self.intersections) < 1:
            raise ValueError("CorridorSpec requires at least one intersection")
        if self.c_min_margin < 1:
            raise ValueError(f"c_min_margin must be >= 1, got {self.c_min_margin}")

        max_required = max(inter.min_feasible_cycle for inter in self.intersections)
        computed_c_min = max(int(self.c_min_floor), int(max_required + self.c_min_margin))
        if computed_c_min >= self.c_max:
            raise ValueError(
                f"Infeasible corridor cycle bounds: computed C_min={computed_c_min} "
                f">= C_max={self.c_max} (max_i(G_i^min + L_i)={max_required}, "
                f"margin={self.c_min_margin})"
            )
        object.__setattr__(self, "c_min", computed_c_min)

        # Verify strictly positive surplus at C_min for every intersection
        for inter in self.intersections:
            if inter.surplus_green(self.c_min) <= 0:
                raise RuntimeError(
                    f"Algebraic guard violated at TLS {inter.tls_id}: "
                    f"S_i(C_min)={inter.surplus_green(self.c_min)} <= 0"
                )

    @property
    def num_intersections(self) -> int:
        return len(self.intersections)

    @property
    def tls_ids(self) -> tuple[str, ...]:
        return tuple(inter.tls_id for inter in self.intersections)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_intersections": self.num_intersections,
            "c_min_floor": int(self.c_min_floor),
            "c_min_margin": int(self.c_min_margin),
            "c_min": int(self.c_min),
            "c_max": int(self.c_max),
            "intersections": [inter.to_dict() for inter in self.intersections],
        }

    def to_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)
        os.replace(tmp_path, out_path)
        return out_path

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CorridorSpec":
        return cls(
            intersections=tuple(
                IntersectionSpec.from_dict(item) for item in data["intersections"]
            ),
            c_min_floor=int(data.get("c_min_floor", 60)),
            c_min_margin=int(data.get("c_min_margin", 4)),
            c_max=int(data.get("c_max", 120)),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "CorridorSpec":
        with Path(path).open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls.from_dict(data)


# =============================================================================
# 4. Configuration State q = (C, phi_tilde, s) on Manifold Q
# =============================================================================


@dataclass
class SignalState:
    """Continuous configuration vector q = (C, phi_tilde, s) in manifold Q.

    - cycle: common cycle C in [C_min, C_max]
    - phi_tilde: array of shape (N,) with gauge fixing phi_tilde[0] == 0.0
      and phi_tilde[i] in [0, 1) for i = 1, ..., N-1
    - splits: list of N simplex vectors s_i in Delta^{P_i - 1}
    """

    cycle: float
    phi_tilde: np.ndarray
    splits: list[np.ndarray]

    def __post_init__(self) -> None:
        self.cycle = float(self.cycle)
        self.phi_tilde = np.asarray(self.phi_tilde, dtype=np.float64).copy()
        self.splits = [np.asarray(s, dtype=np.float64).copy() for s in self.splits]
        if self.phi_tilde.ndim != 1 or self.phi_tilde.size < 1:
            raise ValueError("phi_tilde must be a non-empty 1D array")
        # Enforce translational gauge fixing strictly
        self.phi_tilde[0] = 0.0
        if self.phi_tilde.size > 1:
            self.phi_tilde[1:] = wrap_unit_torus(self.phi_tilde[1:])

    def validate(self, spec: CorridorSpec, tol: float = 1e-9) -> None:
        """Raise ValueError if any manifold or gauge constraint is violated."""
        if not math.isfinite(self.cycle):
            raise ValueError(f"Non-finite cycle: {self.cycle}")
        if self.cycle < spec.c_min - tol or self.cycle > spec.c_max + tol:
            raise ValueError(
                f"Cycle {self.cycle} outside [{spec.c_min}, {spec.c_max}]"
            )
        if self.phi_tilde.shape != (spec.num_intersections,):
            raise ValueError(
                f"phi_tilde shape {self.phi_tilde.shape} != ({spec.num_intersections},)"
            )
        if not np.all(np.isfinite(self.phi_tilde)):
            raise ValueError("Non-finite entries in phi_tilde")
        if abs(float(self.phi_tilde[0])) > 0.0:
            raise ValueError(
                f"Gauge fixing violated: phi_tilde[0]={self.phi_tilde[0]} != 0.0"
            )
        if np.any(self.phi_tilde < 0.0) or np.any(self.phi_tilde >= 1.0):
            raise ValueError(f"phi_tilde entries outside [0, 1): {self.phi_tilde}")

        if len(self.splits) != spec.num_intersections:
            raise ValueError(
                f"splits length {len(self.splits)} != {spec.num_intersections}"
            )
        for inter, s in zip(spec.intersections, self.splits):
            if s.shape != (inter.num_phases,):
                raise ValueError(
                    f"splits[{inter.tls_id}] shape {s.shape} != ({inter.num_phases},)"
                )
            if not np.all(np.isfinite(s)):
                raise ValueError(f"Non-finite split in TLS {inter.tls_id}")
            if np.any(s < -tol):
                raise ValueError(f"Negative simplex entry in TLS {inter.tls_id}: {s}")
            if abs(float(np.sum(s)) - 1.0) > tol:
                raise ValueError(
                    f"Simplex sum != 1 in TLS {inter.tls_id}: sum={np.sum(s)}"
                )

    def copy(self) -> "SignalState":
        return SignalState(
            cycle=self.cycle,
            phi_tilde=self.phi_tilde.copy(),
            splits=[s.copy() for s in self.splits],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycle": float(self.cycle),
            "phi_tilde": [float(v) for v in self.phi_tilde],
            "splits": [[float(v) for v in s] for s in self.splits],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SignalState":
        return cls(
            cycle=float(data["cycle"]),
            phi_tilde=np.asarray(data["phi_tilde"], dtype=np.float64),
            splits=[np.asarray(s, dtype=np.float64) for s in data["splits"]],
        )

    @classmethod
    def random_uniform(cls, spec: CorridorSpec, rng: np.random.Generator) -> "SignalState":
        """Sample a uniform state on the manifold Q (with gauge fixing phi_tilde[0]=0)."""
        cycle = float(rng.uniform(spec.c_min, spec.c_max))
        phi_tilde = np.zeros(spec.num_intersections, dtype=np.float64)
        if spec.num_intersections > 1:
            phi_tilde[1:] = rng.uniform(0.0, 1.0, size=spec.num_intersections - 1)
        splits = [
            rng.dirichlet(np.ones(inter.num_phases, dtype=np.float64))
            for inter in spec.intersections
        ]
        state = cls(cycle=cycle, phi_tilde=phi_tilde, splits=splits)
        state.validate(spec)
        return state

    @classmethod
    def from_field_default(cls, spec: CorridorSpec) -> "SignalState":
        """Project the network's default field timing onto Q as an initial state."""
        default_cycles = [
            inter.default_cycle
            for inter in spec.intersections
            if inter.default_cycle is not None
        ]
        if default_cycles:
            raw_c = float(np.median(default_cycles))
            cycle = float(np.clip(raw_c, spec.c_min, spec.c_max))
        else:
            cycle = float(0.5 * (spec.c_min + spec.c_max))

        # Gauge-fix offsets relative to intersection 0
        base_offset = spec.intersections[0].default_offset
        phi_tilde = np.zeros(spec.num_intersections, dtype=np.float64)
        for i in range(1, spec.num_intersections):
            rel = (spec.intersections[i].default_offset - base_offset) / cycle
            phi_tilde[i] = float(wrap_unit_torus(rel))

        splits: list[np.ndarray] = []
        for inter in spec.intersections:
            if inter.default_green_durations is not None:
                excess = np.array(
                    [
                        max(0.0, float(g - p.g_min))
                        for g, p in zip(inter.default_green_durations, inter.phases)
                    ],
                    dtype=np.float64,
                )
                if float(np.sum(excess)) > 0.0:
                    splits.append(excess / float(np.sum(excess)))
                else:
                    splits.append(np.full(inter.num_phases, 1.0 / inter.num_phases))
            else:
                splits.append(np.full(inter.num_phases, 1.0 / inter.num_phases))

        state = cls(cycle=cycle, phi_tilde=phi_tilde, splits=splits)
        state.validate(spec)
        return state


# =============================================================================
# 5. Discrete Signal Plan & Atomic SUMO XML Serialization
# =============================================================================


@dataclass(frozen=True)
class DiscreteIntersectionPlan:
    """1-second integer timing table for one intersection."""

    tls_id: str
    cycle: int
    offset: int
    green_durations: tuple[int, ...]
    phases: tuple[PhaseSpec, ...]

    def __post_init__(self) -> None:
        if len(self.green_durations) != len(self.phases):
            raise ValueError("green_durations length mismatch")
        if not (0 <= self.offset < self.cycle):
            raise ValueError(f"Offset {self.offset} not in [0, {self.cycle})")
        lost = sum(p.clearance_duration for p in self.phases)
        if sum(self.green_durations) + lost != self.cycle:
            raise ValueError(
                f"Cycle conservation violated at {self.tls_id}: "
                f"sum(g)={sum(self.green_durations)} + L={lost} != C={self.cycle}"
            )
        for g, p in zip(self.green_durations, self.phases):
            if g < p.g_min:
                raise ValueError(
                    f"Minimum green violated at {self.tls_id} phase {p.index}: "
                    f"g={g} < g_min={p.g_min}"
                )

    def to_sumo_phases(self) -> list[tuple[int, str]]:
        """Return ordered list of (duration_s, state_str) pairs summing to cycle."""
        seq: list[tuple[int, str]] = []
        for g, phase in zip(self.green_durations, self.phases):
            seq.append((int(g), phase.green_state))
            if phase.yellow_duration > 0 and phase.yellow_state is not None:
                seq.append((int(phase.yellow_duration), phase.yellow_state))
            if phase.all_red_duration > 0 and phase.all_red_state is not None:
                seq.append((int(phase.all_red_duration), phase.all_red_state))
        if sum(dur for dur, _ in seq) != self.cycle:
            raise RuntimeError(f"SUMO phase sum != cycle at {self.tls_id}")
        return seq


@dataclass(frozen=True)
class DiscreteSignalPlan:
    """Complete deterministic 1-second Cycle-Split-Offset plan for MEX-281."""

    cycle: int
    intersections: tuple[DiscreteIntersectionPlan, ...]

    def to_xml_element(self, program_id: str = "opt") -> ET.Element:
        root = ET.Element("additional")
        for inter in self.intersections:
            tl_elem = ET.SubElement(
                root,
                "tlLogic",
                attrib={
                    "id": inter.tls_id,
                    "type": "static",
                    "programID": str(program_id),
                    "offset": str(int(inter.offset)),
                },
            )
            for duration, state_str in inter.to_sumo_phases():
                ET.SubElement(
                    tl_elem,
                    "phase",
                    attrib={
                        "duration": str(int(duration)),
                        "state": state_str,
                    },
                )
        return root

    def to_xml_string(self, program_id: str = "opt") -> str:
        root = self.to_xml_element(program_id=program_id)
        ET.indent(root, space="    ")
        return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(
            root, encoding="unicode"
        ) + "\n"

    def write_additional_xml(self, path: str | Path, program_id: str = "opt") -> Path:
        """Atomically write the SUMO <additional> XML file (temp + os.replace)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        xml_content = self.to_xml_string(program_id=program_id)
        tmp_path = out_path.with_name(f".{out_path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with tmp_path.open("w", encoding="utf-8") as fh:
                fh.write(xml_content)
            os.replace(tmp_path, out_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return out_path

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "cycle": int(self.cycle),
            "intersections": [
                {
                    "tls_id": inter.tls_id,
                    "offset": int(inter.offset),
                    "green_durations": [int(g) for g in inter.green_durations],
                    "lost_time": int(sum(p.clearance_duration for p in inter.phases)),
                }
                for inter in self.intersections
            ],
        }


def realize_plan(state: SignalState, spec: CorridorSpec) -> DiscreteSignalPlan:
    """Map continuous state q in Q to an exact 1-second deterministic signal plan.

    Enforces:
      - C_hat = round(C) in [C_min, C_max]
      - phi_hat_1 = 0, phi_hat_i = round(phi_tilde_i * C_hat) mod C_hat
      - g_hat_{i,p} = g_{i,p}^min + LRM(s_i, S_i(C_hat))_p
      - sum_p g_hat_{i,p} + L_i == C_hat  EXACTLY at every intersection i.
    """
    state.validate(spec)

    cycle_int = int(np.rint(state.cycle))
    cycle_int = max(spec.c_min, min(spec.c_max, cycle_int))

    discrete_inters: list[DiscreteIntersectionPlan] = []
    for idx, (inter, split) in enumerate(zip(spec.intersections, state.splits)):
        if idx == 0:
            offset_int = 0
        else:
            offset_int = int(np.rint(float(state.phi_tilde[idx]) * cycle_int)) % cycle_int

        surplus_int = (cycle_int - inter.lost_time) - inter.min_green_sum
        if surplus_int <= 0:
            raise RuntimeError(
                f"Non-positive integer surplus {surplus_int} at TLS {inter.tls_id} "
                f"for cycle {cycle_int}"
            )
        surplus_alloc = largest_remainder_allocate(split, surplus_int)
        greens = tuple(
            int(inter.phases[p].g_min + int(surplus_alloc[p]))
            for p in range(inter.num_phases)
        )
        discrete_inters.append(
            DiscreteIntersectionPlan(
                tls_id=inter.tls_id,
                cycle=cycle_int,
                offset=offset_int,
                green_durations=greens,
                phases=inter.phases,
            )
        )

    return DiscreteSignalPlan(cycle=cycle_int, intersections=tuple(discrete_inters))


@contextlib.contextmanager
def temporary_additional_xml(
    plan: DiscreteSignalPlan,
    shm_dir: str | Path | None = None,
    program_id: str = "opt",
    prefix: str = "tls_plan_",
) -> Iterator[Path]:
    """Context manager writing a temporary SUMO <additional> file in /dev/shm (or tempdir).

    Always cleans up the file in a finally block so /dev/shm never leaks files.
    """
    base_dir: Path
    if shm_dir is not None:
        base_dir = Path(shm_dir)
    elif Path("/dev/shm").is_dir():
        base_dir = Path("/dev/shm/mex281_benchmark")
    else:
        base_dir = Path(tempfile.gettempdir()) / "mex281_benchmark"

    base_dir.mkdir(parents=True, exist_ok=True)
    file_path = base_dir / f"{prefix}{os.getpid()}_{uuid.uuid4().hex}.add.xml"
    try:
        plan.write_additional_xml(file_path, program_id=program_id)
        yield file_path
    finally:
        file_path.unlink(missing_ok=True)


# =============================================================================
# 6. Strictly Symmetric MCMC Proposal Kernel on Q
# =============================================================================


@dataclass(frozen=True)
class ProposalStepSizes:
    """Replica-specific proposal scales (frozen after burn-in for strict ergodicity)."""

    sigma_phi: float = 0.06
    sigma_s: float = 0.08
    sigma_c: float = 4.0

    def __post_init__(self) -> None:
        if self.sigma_phi <= 0.0 or self.sigma_s <= 0.0 or self.sigma_c <= 0.0:
            raise ValueError("All proposal standard deviations must be strictly positive")

    def to_dict(self) -> dict[str, float]:
        return {
            "sigma_phi": float(self.sigma_phi),
            "sigma_s": float(self.sigma_s),
            "sigma_c": float(self.sigma_c),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProposalStepSizes":
        return cls(
            sigma_phi=float(data["sigma_phi"]),
            sigma_s=float(data["sigma_s"]),
            sigma_c=float(data["sigma_c"]),
        )


class SymmetricProposalKernel:
    """Strictly symmetric three-move MCMC proposal kernel on Q (q(q'|q) == q(q|q')).

    At each step, selects one move with fixed state-independent probabilities
    (p_phi, p_s, p_C):
      1. Toroidal offset move ('phi'): selects a random subset of size k in {1,2,3}
         from {1, ..., N-1} (or an adjacent pair (i, i+1)) and perturbs
         phi_tilde_i' = (phi_tilde_i + N(0, sigma_phi^2)) mod 1, keeping phi_tilde_0 == 0.
      2. Conservative reflected split move ('split'): uniformly selects a subset
         of k in split_subset_sizes distinct intersections and, independently at
         each selected intersection i, chooses a distinct phase pair (a, b),
         draws delta ~ N(0, sigma_s^2), and sets
         s'_{i,a} = R_{[0, T]}(s_{i,a} + delta), s'_{i,b} = T - s'_{i,a},
         where T = s_{i,a} + s_{i,b} is strictly conserved.
      3. Global reflected cycle move ('cycle'): sets
         C' = R_{[C_min, C_max]}(C + N(0, sigma_c^2)).

    Every move satisfies exact microscopic reversibility q(q'|q) == q(q|q'),
    giving Metropolis-Hastings acceptance ratio min(1, exp(-beta * (H(q') - H(q)))).
    """

    def __init__(
        self,
        spec: CorridorSpec,
        p_phi: float = 0.45,
        p_s: float = 0.40,
        p_c: float = 0.15,
        phi_subset_sizes: Sequence[int] = (1, 2, 3),
        phi_adjacent_prob: float = 0.50,
        split_subset_sizes: Sequence[int] = (1,),
    ) -> None:
        if p_phi < 0.0 or p_s < 0.0 or p_c < 0.0:
            raise ValueError("Move probabilities must be non-negative")
        total_p = p_phi + p_s + p_c
        if not math.isclose(total_p, 1.0, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"Move probabilities must sum to 1.0, got {total_p}")
        if not (0.0 <= phi_adjacent_prob <= 1.0):
            raise ValueError("phi_adjacent_prob must lie in [0, 1]")
        if not phi_subset_sizes or any(k < 1 for k in phi_subset_sizes):
            raise ValueError("phi_subset_sizes must contain positive integers")
        if not split_subset_sizes or any(k < 1 for k in split_subset_sizes):
            raise ValueError("split_subset_sizes must contain positive integers")

        self.spec = spec
        self.p_phi = float(p_phi)
        self.p_s = float(p_s)
        self.p_c = float(p_c)
        self.phi_subset_sizes = tuple(int(k) for k in phi_subset_sizes)
        self.phi_adjacent_prob = float(phi_adjacent_prob)
        self.split_subset_sizes = tuple(int(k) for k in split_subset_sizes)

    def propose(
        self,
        state: SignalState,
        steps: ProposalStepSizes,
        rng: np.random.Generator,
        forced_move: str | None = None,
    ) -> tuple[SignalState, str]:
        """Generate a symmetric proposal q' from q and return (q', move_type)."""
        if forced_move is None:
            u = float(rng.random())
            if u < self.p_phi:
                move = "phi"
            elif u < self.p_phi + self.p_s:
                move = "split"
            else:
                move = "cycle"
        else:
            if forced_move not in ("phi", "split", "cycle"):
                raise ValueError(f"Unknown move type: {forced_move}")
            move = forced_move

        if move == "phi":
            return self.propose_phi(state, steps.sigma_phi, rng), "phi"
        if move == "split":
            return self.propose_split(state, steps.sigma_s, rng), "split"
        return self.propose_cycle(state, steps.sigma_c, rng), "cycle"

    def propose_phi(
        self,
        state: SignalState,
        sigma_phi: float,
        rng: np.random.Generator,
    ) -> SignalState:
        """Toroidal offset proposal on T^{N-1} preserving phi_tilde[0] == 0."""
        proposed = state.copy()
        n = self.spec.num_intersections
        if n <= 1:
            return proposed

        free_indices = np.arange(1, n, dtype=np.int64)
        if n >= 3 and float(rng.random()) < self.phi_adjacent_prob:
            # Uniformly select an adjacent pair (i, i+1) among free indices {1..N-1}
            start = int(rng.integers(1, n - 1))
            chosen = np.array([start, start + 1], dtype=np.int64)
        else:
            valid_sizes = [k for k in self.phi_subset_sizes if k <= (n - 1)]
            if not valid_sizes:
                valid_sizes = [n - 1]
            k = int(valid_sizes[int(rng.integers(0, len(valid_sizes)))])
            chosen = rng.choice(free_indices, size=k, replace=False)

        noise = rng.normal(0.0, sigma_phi, size=chosen.size)
        proposed.phi_tilde[chosen] = wrap_unit_torus(proposed.phi_tilde[chosen] + noise)
        proposed.phi_tilde[0] = 0.0
        return proposed

    def propose_split(
        self,
        state: SignalState,
        sigma_s: float,
        rng: np.random.Generator,
    ) -> SignalState:
        """Conservative reflected split proposal on product of simplices Delta^{P_i - 1}.

        Uniformly chooses k from split_subset_sizes (clipped to available N),
        picks k distinct intersections without replacement, and applies an
        independent mirror-reflected pairwise transfer on each chosen intersection.
        Strictly symmetric: q(q' | q) == q(q | q') without clipping.
        """
        proposed = state.copy()
        n = self.spec.num_intersections
        valid_sizes = [k for k in self.split_subset_sizes if k <= n]
        if not valid_sizes:
            valid_sizes = [n]
        k = int(valid_sizes[int(rng.integers(0, len(valid_sizes)))])
        chosen_inters = rng.choice(n, size=k, replace=False)

        for idx in chosen_inters:
            i = int(idx)
            p_count = self.spec.intersections[i].num_phases
            # Uniformly select two distinct phases (a, b)
            pair = rng.choice(p_count, size=2, replace=False)
            a, b = int(pair[0]), int(pair[1])

            s_vec = proposed.splits[i]
            total_ab = float(s_vec[a] + s_vec[b])
            if total_ab <= 0.0:
                # Degenerate zero-mass pair remains (0, 0) symmetrically
                continue

            delta = float(rng.normal(0.0, sigma_s))
            s_a_new = float(reflect_interval(float(s_vec[a]) + delta, 0.0, total_ab))
            s_b_new = max(0.0, total_ab - s_a_new)
            s_a_new = total_ab - s_b_new

            s_vec[a] = s_a_new
            s_vec[b] = s_b_new
        return proposed

    def propose_cycle(
        self,
        state: SignalState,
        sigma_c: float,
        rng: np.random.Generator,
    ) -> SignalState:
        """Global reflected cycle proposal on [C_min, C_max]."""
        proposed = state.copy()
        eta_c = float(rng.normal(0.0, sigma_c))
        proposed.cycle = float(
            reflect_interval(
                state.cycle + eta_c,
                float(self.spec.c_min),
                float(self.spec.c_max),
            )
        )
        return proposed
