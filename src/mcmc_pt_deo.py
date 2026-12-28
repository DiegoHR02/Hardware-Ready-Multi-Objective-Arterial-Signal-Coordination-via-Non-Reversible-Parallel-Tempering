"""Non-Reversible Parallel Tempering (PT-DEO) Engine on Configuration Manifold Q.

Implements Section 2.4 and Section 3.4 of the MEX-281 corridor benchmark:
- Gibbs-Boltzmann stationary ladder pi_m(q) propto exp(-beta_m H(q; w)) with
  0 < beta_1 < beta_2 < ... < beta_M.
- Strictly symmetric three-move intra-replica kernel (toroidal offsets on T^{N-1},
  reflected conservative splits on Delta^{P_i-1}, reflected cycle on [C_min, C_max])
  with Hastings ratio identically 1.0.
- Deterministic Even-Odd (DEO) non-reversible replica swaps (Syed et al. 2021)
  every K_swap sweeps, alternating even pairs {(0,1),(2,3),...} and odd pairs
  {(1,2),(3,4),...}.
- Strict ergodicity: proposal scales (sigma_phi, sigma_s, sigma_c) and interior
  beta_m spacing adapt ONLY during burn-in and are strictly FROZEN throughout
  stationary sampling.
- Concurrent execution of C_ind >= 2 independent PT-DEO runs in one shared
  `spawn` worker pool (saturating all 16 productive cores with C_ind * M evals/sweep).
- Atomic checkpointing (temp file + `os.replace`) preserving full replica state,
  exact NumPy RNG bit-generator state, energy histories, walker trajectories, and
  global optimum q* for lossless resumption.
"""

from __future__ import annotations

import json
import math
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from src.diagnostics import (
    communication_barrier,
    count_round_trips,
    diagnose_pt_deo_runs,
)
from src.signal_operator import (
    CorridorSpec,
    DiscreteSignalPlan,
    ProposalStepSizes,
    SignalState,
    SymmetricProposalKernel,
    realize_plan,
)
from src.sumo_evaluator import (
    EvaluationResult,
    GuardrailParams,
    HamiltonianWeights,
    ReferenceBaseline,
)


BatchEvalFn = Callable[[Sequence[SignalState]], Sequence[EvaluationResult]]


@dataclass(frozen=True)
class PTDEOConfig:
    """Hyperparameters for a multi-chain PT-DEO run."""

    n_replicas: int = 6
    beta_min: float = 5.0
    beta_max: float = 95.0
    swap_interval: int = 1
    burnin_sweeps: int = 150
    sampling_sweeps: int = 450
    n_independent_runs: int = 2
    checkpoint_interval: int = 20
    adapt_interval: int = 15
    rm_gain: float = 0.50
    target_accept_intra: float = 0.30
    rhat_threshold: float = 1.05
    p_phi: float = 0.45
    p_s: float = 0.40
    p_c: float = 0.15
    phi_subset_sizes: tuple[int, ...] = (1, 2, 3)
    phi_adjacent_prob: float = 0.50
    split_subset_sizes: tuple[int, ...] = (1, 2)
    init_sigma_phi: float = 0.06
    init_sigma_s: float = 0.08
    init_sigma_c: float = 4.0
    base_rng_seed: int = 202604

    def __post_init__(self) -> None:
        if self.n_replicas < 2:
            raise ValueError("PT-DEO requires n_replicas >= 2")
        if self.beta_min <= 0.0 or self.beta_max <= self.beta_min:
            raise ValueError("Require 0 < beta_min < beta_max")
        if self.swap_interval < 1:
            raise ValueError("swap_interval must be >= 1")
        if self.rm_gain <= 0.0:
            raise ValueError("rm_gain must be > 0")
        if not self.split_subset_sizes or any(k < 1 for k in self.split_subset_sizes):
            raise ValueError("split_subset_sizes must contain positive integers")
        if self.n_independent_runs < 2:
            raise ValueError("Require n_independent_runs >= 2 for Split-Rhat diagnostics")

    @property
    def total_sweeps(self) -> int:
        return int(self.burnin_sweeps + self.sampling_sweeps)

    @classmethod
    def from_yaml_cfg(cls, cfg: Mapping[str, Any], **overrides: Any) -> "PTDEOConfig":
        p = cfg["pt_deo"]
        probs = p["proposal_probs"]
        init_s = p["initial_step_sizes"]
        kwargs: dict[str, Any] = {
            "n_replicas": int(p["n_replicas"]),
            "beta_min": float(p["beta_min"]),
            "beta_max": float(p["beta_max"]),
            "swap_interval": int(p["swap_interval"]),
            "burnin_sweeps": int(p["burnin_sweeps"]),
            "sampling_sweeps": int(p["sampling_sweeps"]),
            "n_independent_runs": int(p["n_independent_runs"]),
            "checkpoint_interval": int(p["checkpoint_interval"]),
            "adapt_interval": int(p.get("adapt_interval", 15)),
            "rm_gain": float(p.get("rm_gain", 0.50)),
            "rhat_threshold": float(p["rhat_threshold"]),
            "p_phi": float(probs["phi"]),
            "p_s": float(probs["split"]),
            "p_c": float(probs["cycle"]),
            "phi_subset_sizes": tuple(int(k) for k in p["phi_subset_sizes"]),
            "phi_adjacent_prob": float(p["phi_adjacent_prob"]),
            "split_subset_sizes": tuple(int(k) for k in p.get("split_subset_sizes", [1, 2])),
            "init_sigma_phi": float(init_s["sigma_phi"]),
            "init_sigma_s": float(init_s["sigma_s"]),
            "init_sigma_c": float(init_s["sigma_c"]),
        }
        kwargs.update(overrides)
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_replicas": self.n_replicas,
            "beta_min": self.beta_min,
            "beta_max": self.beta_max,
            "swap_interval": self.swap_interval,
            "burnin_sweeps": self.burnin_sweeps,
            "sampling_sweeps": self.sampling_sweeps,
            "n_independent_runs": self.n_independent_runs,
            "checkpoint_interval": self.checkpoint_interval,
            "adapt_interval": self.adapt_interval,
            "rm_gain": self.rm_gain,
            "target_accept_intra": self.target_accept_intra,
            "rhat_threshold": self.rhat_threshold,
            "p_phi": self.p_phi,
            "p_s": self.p_s,
            "p_c": self.p_c,
            "phi_subset_sizes": list(self.phi_subset_sizes),
            "phi_adjacent_prob": self.phi_adjacent_prob,
            "split_subset_sizes": list(self.split_subset_sizes),
            "init_sigma_phi": self.init_sigma_phi,
            "init_sigma_s": self.init_sigma_s,
            "init_sigma_c": self.init_sigma_c,
            "base_rng_seed": self.base_rng_seed,
        }


def make_geometric_betas(beta_min: float, beta_max: float, n_replicas: int) -> np.ndarray:
    """Construct geometric inverse-temperature ladder 0 < beta_1 < ... < beta_M."""
    return np.geomspace(float(beta_min), float(beta_max), int(n_replicas), dtype=np.float64)


def adapt_beta_ladder_syed(
    betas: np.ndarray,
    swap_accept_rates: np.ndarray,
    damping: float = 0.5,
) -> np.ndarray:
    """Adapt interior inverse temperatures toward equi-acceptance (Syed et al. 2021).

    Holds beta_0 = beta_min and beta_{M-1} = beta_max strictly fixed while
    redistributing interior knots along the cumulative rejection barrier Lambda(beta).
    """
    m = betas.size
    if m <= 2:
        return betas.copy()

    rejections = np.clip(1.0 - np.asarray(swap_accept_rates, dtype=np.float64), 0.05, 0.99)
    cum_lam = np.concatenate([[0.0], np.cumsum(rejections)])
    total_lam = float(cum_lam[-1])
    if total_lam <= 1e-9:
        return betas.copy()

    # Interpolate in log-beta space for positivity & smooth geometric behavior
    log_betas = np.log(betas)
    targets = np.linspace(0.0, total_lam, m)
    proposed_log = np.interp(targets, cum_lam, log_betas)
    new_log = (1.0 - damping) * log_betas + damping * proposed_log
    new_log[0] = log_betas[0]
    new_log[-1] = log_betas[-1]

    # Enforce strict monotonicity
    new_betas = np.exp(new_log)
    for idx in range(1, m - 1):
        low_b = new_betas[idx - 1] * 1.02
        high_b = new_betas[-1] * (0.98 ** (m - 1 - idx))
        new_betas[idx] = float(np.clip(new_betas[idx], low_b, max(low_b, high_b)))
    return new_betas


def adapt_step_sizes_robbins_monro(
    steps: ProposalStepSizes,
    accept_counts: Mapping[str, int],
    attempt_counts: Mapping[str, int],
    target_rate: float = 0.30,
    gain: float = 0.35,
    cycle_span: float = 60.0,
) -> ProposalStepSizes:
    """Robbins-Monro log-scale step-size update (called ONLY during burn-in)."""

    def _upd(cur: float, move: str, lo: float, hi: float) -> float:
        att = int(attempt_counts.get(move, 0))
        if att < 2:
            return cur
        rate = float(accept_counts.get(move, 0)) / float(att)
        new_val = cur * math.exp(gain * (rate - target_rate))
        return float(np.clip(new_val, lo, hi))

    return ProposalStepSizes(
        sigma_phi=_upd(steps.sigma_phi, "phi", 0.005, 0.45),
        sigma_s=_upd(steps.sigma_s, "split", 0.005, 0.45),
        sigma_c=_upd(steps.sigma_c, "cycle", 0.5, 0.5 * max(cycle_span, 10.0)),
    )


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


# =============================================================================
# Single Independent PT-DEO Chain Container
# =============================================================================


class _PTDEOChain:
    """Mutable state of one independent M-replica PT-DEO chain."""

    def __init__(
        self,
        chain_id: int,
        spec: CorridorSpec,
        pt_cfg: PTDEOConfig,
        rng: np.random.Generator,
        states: list[SignalState],
        energies: list[float],
        betas: np.ndarray,
        steps: list[ProposalStepSizes],
    ) -> None:
        self.chain_id = int(chain_id)
        self.spec = spec
        self.pt_cfg = pt_cfg
        self.rng = rng
        self.states = states
        self.energies = energies
        self.betas = betas
        self.steps = steps
        self.n_replicas = pt_cfg.n_replicas

        # walker_at_temp[m] = walker ID currently occupying temperature index m
        self.walker_at_temp: list[int] = list(range(self.n_replicas))
        self.swap_round_idx: int = 0
        self.frozen: bool = False

        # Best solution tracked across all replicas & sweeps
        best_idx = int(np.argmin(self.energies))
        self.best_energy: float = float(self.energies[best_idx])
        self.best_state: SignalState = self.states[best_idx].copy()
        self.best_metrics: dict[str, float] = {}

        # Burn-in window counters (reset after each adapt step)
        self.win_intra_acc = [{"phi": 0, "split": 0, "cycle": 0} for _ in range(self.n_replicas)]
        self.win_intra_att = [{"phi": 0, "split": 0, "cycle": 0} for _ in range(self.n_replicas)]
        self.win_swap_acc = [0] * (self.n_replicas - 1)
        self.win_swap_att = [0] * (self.n_replicas - 1)

        # Stationary sampling counters (accumulated strictly after freeze!)
        self.samp_intra_acc = [0] * self.n_replicas
        self.samp_intra_att = [0] * self.n_replicas
        self.samp_swap_acc = [0] * (self.n_replicas - 1)
        self.samp_swap_att = [0] * (self.n_replicas - 1)

        # Stationary cold-replica traces (recorded strictly after burn-in freeze!)
        self.trace_energy_cold: list[float] = []
        self.trace_cycle_cold: list[float] = []
        self.trace_phi_cold: list[list[float]] = []
        self.trace_splits_cold: list[list[list[float]]] = []
        self.trace_all_energies: list[list[float]] = []
        # walker_temp_history[t][w] = temperature index m of walker w at sampling sweep t
        self.walker_temp_history: list[list[int]] = []

    def record_walker_positions(self) -> None:
        pos_by_walker = [0] * self.n_replicas
        for temp_m, walker_id in enumerate(self.walker_at_temp):
            pos_by_walker[walker_id] = temp_m
        self.walker_temp_history.append(pos_by_walker)

    def record_stationary_sample(self) -> None:
        cold = self.n_replicas - 1
        st = self.states[cold]
        self.trace_energy_cold.append(float(self.energies[cold]))
        self.trace_cycle_cold.append(float(st.cycle))
        self.trace_phi_cold.append([float(v) for v in st.phi_tilde])
        self.trace_splits_cold.append([[float(x) for x in s] for s in st.splits])
        self.trace_all_energies.append([float(e) for e in self.energies])
        self.record_walker_positions()

    def perform_deo_swap(self, in_sampling: bool) -> None:
        """Execute one Deterministic Even-Odd (DEO) swap round (Syed et al. 2021)."""
        start_m = self.swap_round_idx % 2  # 0 = even pairs, 1 = odd pairs
        self.swap_round_idx += 1

        for m in range(start_m, self.n_replicas - 1, 2):
            self.win_swap_att[m] += 1
            if in_sampling:
                self.samp_swap_att[m] += 1

            delta_beta = float(self.betas[m + 1] - self.betas[m])
            delta_h = float(self.energies[m + 1] - self.energies[m])
            log_alpha = delta_beta * delta_h
            if log_alpha >= 0.0 or math.log(max(float(self.rng.random()), 1e-300)) < log_alpha:
                self.states[m], self.states[m + 1] = self.states[m + 1], self.states[m]
                self.energies[m], self.energies[m + 1] = self.energies[m + 1], self.energies[m]
                self.walker_at_temp[m], self.walker_at_temp[m + 1] = (
                    self.walker_at_temp[m + 1],
                    self.walker_at_temp[m],
                )
                self.win_swap_acc[m] += 1
                if in_sampling:
                    self.samp_swap_acc[m] += 1

    def adapt_during_burnin(self) -> None:
        """Adapt replica step sizes and interior beta ladder strictly during burn-in."""
        if self.frozen:
            raise RuntimeError("Ergodicity violation: attempted adaptation after freeze!")

        cycle_span = float(self.spec.c_max - self.spec.c_min)
        for m in range(self.n_replicas):
            self.steps[m] = adapt_step_sizes_robbins_monro(
                self.steps[m],
                accept_counts=self.win_intra_acc[m],
                attempt_counts=self.win_intra_att[m],
                target_rate=self.pt_cfg.target_accept_intra,
                gain=self.pt_cfg.rm_gain,
                cycle_span=cycle_span,
            )
            self.win_intra_acc[m] = {"phi": 0, "split": 0, "cycle": 0}
            self.win_intra_att[m] = {"phi": 0, "split": 0, "cycle": 0}

        if all(att >= 1 for att in self.win_swap_att):
            swap_rates = np.array(
                [self.win_swap_acc[m] / max(1, self.win_swap_att[m]) for m in range(self.n_replicas - 1)],
                dtype=np.float64,
            )
            self.betas = adapt_beta_ladder_syed(self.betas, swap_rates, damping=0.45)
            self.win_swap_acc = [0] * (self.n_replicas - 1)
            self.win_swap_att = [0] * (self.n_replicas - 1)

    def to_checkpoint_dict(self) -> dict[str, Any]:
        return {
            "chain_id": self.chain_id,
            "rng_state": self.rng.bit_generator.state,
            "states": [s.to_dict() for s in self.states],
            "energies": [float(e) for e in self.energies],
            "betas": [float(b) for b in self.betas],
            "steps": [st.to_dict() for st in self.steps],
            "walker_at_temp": list(self.walker_at_temp),
            "swap_round_idx": int(self.swap_round_idx),
            "frozen": bool(self.frozen),
            "best_energy": float(self.best_energy),
            "best_state": self.best_state.to_dict(),
            "best_metrics": dict(self.best_metrics),
            "win_intra_acc": self.win_intra_acc,
            "win_intra_att": self.win_intra_att,
            "win_swap_acc": self.win_swap_acc,
            "win_swap_att": self.win_swap_att,
            "samp_intra_acc": self.samp_intra_acc,
            "samp_intra_att": self.samp_intra_att,
            "samp_swap_acc": self.samp_swap_acc,
            "samp_swap_att": self.samp_swap_att,
            "trace_energy_cold": self.trace_energy_cold,
            "trace_cycle_cold": self.trace_cycle_cold,
            "trace_phi_cold": self.trace_phi_cold,
            "trace_splits_cold": self.trace_splits_cold,
            "trace_all_energies": self.trace_all_energies,
            "walker_temp_history": self.walker_temp_history,
        }

    @classmethod
    def from_checkpoint_dict(
        cls,
        data: Mapping[str, Any],
        spec: CorridorSpec,
        pt_cfg: PTDEOConfig,
    ) -> "_PTDEOChain":
        rng = np.random.default_rng(0)
        rng.bit_generator.state = data["rng_state"]
        chain = cls(
            chain_id=int(data["chain_id"]),
            spec=spec,
            pt_cfg=pt_cfg,
            rng=rng,
            states=[SignalState.from_dict(s) for s in data["states"]],
            energies=[float(e) for e in data["energies"]],
            betas=np.asarray(data["betas"], dtype=np.float64),
            steps=[ProposalStepSizes.from_dict(st) for st in data["steps"]],
        )
        chain.walker_at_temp = [int(w) for w in data["walker_at_temp"]]
        chain.swap_round_idx = int(data["swap_round_idx"])
        chain.frozen = bool(data["frozen"])
        chain.best_energy = float(data["best_energy"])
        chain.best_state = SignalState.from_dict(data["best_state"])
        chain.best_metrics = dict(data.get("best_metrics", {}))
        chain.win_intra_acc = [dict(x) for x in data["win_intra_acc"]]
        chain.win_intra_att = [dict(x) for x in data["win_intra_att"]]
        chain.win_swap_acc = [int(x) for x in data["win_swap_acc"]]
        chain.win_swap_att = [int(x) for x in data["win_swap_att"]]
        chain.samp_intra_acc = [int(x) for x in data["samp_intra_acc"]]
        chain.samp_intra_att = [int(x) for x in data["samp_intra_att"]]
        chain.samp_swap_acc = [int(x) for x in data["samp_swap_acc"]]
        chain.samp_swap_att = [int(x) for x in data["samp_swap_att"]]
        chain.trace_energy_cold = [float(x) for x in data["trace_energy_cold"]]
        chain.trace_cycle_cold = [float(x) for x in data["trace_cycle_cold"]]
        chain.trace_phi_cold = [[float(v) for v in row] for row in data["trace_phi_cold"]]
        chain.trace_splits_cold = [
            [[float(v) for v in s] for s in row] for row in data["trace_splits_cold"]
        ]
        chain.trace_all_energies = [[float(v) for v in row] for row in data["trace_all_energies"]]
        chain.walker_temp_history = [[int(v) for v in row] for row in data["walker_temp_history"]]
        return chain


# =============================================================================
# Main Multi-Chain Parallel PT-DEO Sampler
# =============================================================================


class PTDEOSampler:
    """Orchestrates C_ind >= 2 independent PT-DEO runs concurrently with atomic checkpoints."""

    def __init__(
        self,
        spec: CorridorSpec,
        pt_cfg: PTDEOConfig,
        batch_eval_fn: BatchEvalFn,
        weights: HamiltonianWeights,
        ref_baseline: ReferenceBaseline | None = None,
        checkpoint_path: str | Path | None = None,
        verbose: bool = True,
    ) -> None:
        self.spec = spec
        self.pt_cfg = pt_cfg
        self.batch_eval_fn = batch_eval_fn
        self.weights = weights
        self.ref_baseline = ref_baseline
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self.verbose = verbose

        self.kernel = SymmetricProposalKernel(
            spec=spec,
            p_phi=pt_cfg.p_phi,
            p_s=pt_cfg.p_s,
            p_c=pt_cfg.p_c,
            phi_subset_sizes=pt_cfg.phi_subset_sizes,
            phi_adjacent_prob=pt_cfg.phi_adjacent_prob,
            split_subset_sizes=pt_cfg.split_subset_sizes,
        )
        self.last_chains: list[_PTDEOChain] = []

    def _init_fresh_chains(self) -> list[_PTDEOChain]:
        """Initialize C_ind independent chains with dispersed viable states in Q.

        Draws mild dispersed perturbations around Field/Default and screens out
        pathological t=0 cliff states (H > 2.5 or collisions > 0) so no replica
        starts trapped on a cross-street/collision cliff that blocks swap(0, 1).
        Initialization screening affects only t=0 and preserves exact MCMC
        ergodicity and detailed balance for all t >= 1.
        """
        c_ind = self.pt_cfg.n_independent_runs
        m_rep = self.pt_cfg.n_replicas
        base_betas = make_geometric_betas(self.pt_cfg.beta_min, self.pt_cfg.beta_max, m_rep)
        field_state = SignalState.from_field_default(self.spec)

        rngs: list[np.random.Generator] = []
        init_states_all: list[list[SignalState]] = []
        init_steps_all: list[list[ProposalStepSizes]] = []

        def _sample_init_state(
            rng: np.random.Generator,
            scale_factor: float,
            shrink: float = 1.0,
            anchor: SignalState | None = None,
        ) -> SignalState:
            pert_steps = ProposalStepSizes(
                sigma_phi=max(0.01, shrink * (0.04 + 0.06 * scale_factor)),
                sigma_s=max(0.008, shrink * (0.02 + 0.03 * scale_factor)),
                sigma_c=max(1.0, shrink * (3.0 + 5.0 * scale_factor)),
            )
            s0 = (anchor if anchor is not None else field_state).copy()
            s0 = self.kernel.propose_phi(s0, pert_steps.sigma_phi, rng)
            s0 = self.kernel.propose_split(s0, pert_steps.sigma_s, rng)
            s0 = self.kernel.propose_cycle(s0, pert_steps.sigma_c, rng)
            return s0

        # Scale initial step sizes inversely with sqrt(beta_m / beta_min) for smooth mixing
        for c in range(c_ind):
            rng = np.random.default_rng(self.pt_cfg.base_rng_seed + c * 9973)
            rngs.append(rng)
            chain_states: list[SignalState] = []
            chain_steps: list[ProposalStepSizes] = []
            for m in range(m_rep):
                scale_factor = math.sqrt(self.pt_cfg.beta_min / float(base_betas[m]))
                st_steps = ProposalStepSizes(
                    sigma_phi=float(
                        np.clip(self.pt_cfg.init_sigma_phi * (0.35 + 1.35 * scale_factor), 0.01, 0.35)
                    ),
                    sigma_s=float(
                        np.clip(self.pt_cfg.init_sigma_s * (0.35 + 1.35 * scale_factor), 0.01, 0.35)
                    ),
                    sigma_c=float(
                        np.clip(self.pt_cfg.init_sigma_c * (0.35 + 1.35 * scale_factor), 1.0, 20.0)
                    ),
                )
                chain_steps.append(st_steps)
                chain_states.append(_sample_init_state(rng, scale_factor, shrink=1.0))
            init_states_all.append(chain_states)
            init_steps_all.append(chain_steps)

        # Evaluate all C_ind * M initial states in one single parallel batch
        flat_states = [s for ch in init_states_all for s in ch]
        flat_results = list(self.batch_eval_fn(flat_states))

        # Screen out any t=0 cliff states (H > 2.5 or collisions > 0) so no replica
        # begins stranded behind an insurmountable swap(0, 1) barrier.
        # Each chain independently re-anchors bad replicas around its own cleanest
        # viable state (avoiding shrinking back onto a colliding Field baseline,
        # e.g., in saturated high 1.2x demand).
        max_init_h = 2.5
        for retry in range(4):
            bad_indices: list[tuple[int, int, int]] = []
            clean_anchors: dict[int, list[SignalState]] = {c: [] for c in range(c_ind)}
            for flat_idx, res in enumerate(flat_results):
                c_idx = flat_idx // m_rep
                m_idx = flat_idx % m_rep
                n_col = float(res.mean_metrics.get("delta_collisions", 0.0))
                if float(res.hamiltonian) > max_init_h or n_col > 0.0:
                    bad_indices.append((flat_idx, c_idx, m_idx))
                else:
                    clean_anchors[c_idx].append(init_states_all[c_idx][m_idx])
            if not bad_indices:
                break
            shrink = 0.6 ** (retry + 1)
            redraw_states: list[SignalState] = []
            for _, c_idx, m_idx in bad_indices:
                sf = math.sqrt(self.pt_cfg.beta_min / float(base_betas[m_idx]))
                c_clean = clean_anchors[c_idx]
                if c_clean:
                    anchor = c_clean[int(rngs[c_idx].integers(0, len(c_clean)))]
                    s_new = _sample_init_state(rngs[c_idx], sf, shrink=shrink, anchor=anchor)
                else:
                    # Keep moderate dispersion away from a colliding Field baseline
                    s_new = _sample_init_state(rngs[c_idx], sf, shrink=1.0, anchor=field_state)
                init_states_all[c_idx][m_idx] = s_new
                redraw_states.append(s_new)
            redraw_results = list(self.batch_eval_fn(redraw_states))
            for (flat_idx, _, _), new_res in zip(bad_indices, redraw_results):
                flat_results[flat_idx] = new_res

        chains: list[_PTDEOChain] = []
        cursor = 0
        for c in range(c_ind):
            res_slice = flat_results[cursor : cursor + m_rep]
            cursor += m_rep
            energies = [float(r.hamiltonian) for r in res_slice]
            chain = _PTDEOChain(
                chain_id=c,
                spec=self.spec,
                pt_cfg=self.pt_cfg,
                rng=rngs[c],
                states=init_states_all[c],
                energies=energies,
                betas=base_betas.copy(),
                steps=init_steps_all[c],
            )
            best_idx = int(np.argmin(energies))
            chain.best_metrics = dict(res_slice[best_idx].mean_metrics)
            chains.append(chain)
        return chains

    def _save_checkpoint(
        self,
        completed_sweeps: int,
        chains: Sequence[_PTDEOChain],
        elapsed_wall_s: float,
    ) -> None:
        if self.checkpoint_path is None:
            return
        payload = {
            "version": 1,
            "weights": self.weights.to_dict(),
            "pt_cfg": self.pt_cfg.to_dict(),
            "ref_baseline": self.ref_baseline.to_dict() if self.ref_baseline is not None else None,
            "completed_sweeps": int(completed_sweeps),
            "elapsed_wall_s": float(elapsed_wall_s),
            "chains": [c.to_checkpoint_dict() for c in chains],
        }
        _atomic_write_json(self.checkpoint_path, payload)

    def _load_checkpoint(self) -> tuple[int, list[_PTDEOChain], float]:
        assert self.checkpoint_path is not None
        with self.checkpoint_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        completed_sweeps = int(data["completed_sweeps"])
        elapsed_wall_s = float(data.get("elapsed_wall_s", 0.0))
        chains = [
            _PTDEOChain.from_checkpoint_dict(c_data, spec=self.spec, pt_cfg=self.pt_cfg)
            for c_data in data["chains"]
        ]
        if len(chains) != self.pt_cfg.n_independent_runs:
            raise ValueError(
                f"Checkpoint chain count {len(chains)} != configured {self.pt_cfg.n_independent_runs}"
            )
        return completed_sweeps, chains, elapsed_wall_s

    def run(
        self,
        resume: bool = True,
        max_sweeps_override: int | None = None,
    ) -> dict[str, Any]:
        """Execute PT-DEO (or resume from atomic checkpoint) up to total_sweeps."""
        t_start = time.perf_counter()
        target_sweeps = (
            int(max_sweeps_override)
            if max_sweeps_override is not None
            else self.pt_cfg.total_sweeps
        )

        if resume and self.checkpoint_path is not None and self.checkpoint_path.exists():
            completed_sweeps, chains, prior_wall_s = self._load_checkpoint()
            if self.verbose:
                print(
                    f"  [PT-DEO] Resumed from checkpoint {self.checkpoint_path.name} "
                    f"at sweep {completed_sweeps}/{target_sweeps}",
                    flush=True,
                )
        else:
            chains = self._init_fresh_chains()
            completed_sweeps = 0
            prior_wall_s = 0.0
            self._save_checkpoint(completed_sweeps, chains, prior_wall_s)

        burnin = self.pt_cfg.burnin_sweeps
        k_swap = self.pt_cfg.swap_interval
        adapt_int = self.pt_cfg.adapt_interval
        ckpt_int = self.pt_cfg.checkpoint_interval

        # Snapshot frozen parameters upon entering sampling to guarantee strict ergodicity
        frozen_betas_snapshot: list[np.ndarray] | None = None
        frozen_steps_snapshot: list[list[ProposalStepSizes]] | None = None

        for sweep in range(completed_sweeps, target_sweeps):
            in_sampling = sweep >= burnin
            if in_sampling:
                for ch in chains:
                    ch.frozen = True
                if frozen_betas_snapshot is None:
                    frozen_betas_snapshot = [ch.betas.copy() for ch in chains]
                    frozen_steps_snapshot = [list(ch.steps) for ch in chains]

            # 1. Generate symmetric proposals for all C_ind * M replicas
            proposals: list[SignalState] = []
            move_types: list[str] = []
            for ch in chains:
                for m in range(self.pt_cfg.n_replicas):
                    q_prop, mv = self.kernel.propose(ch.states[m], ch.steps[m], ch.rng)
                    proposals.append(q_prop)
                    move_types.append(mv)

            # 2. Evaluate all proposals in ONE parallel spawn batch
            eval_results = list(self.batch_eval_fn(proposals))

            # 3. Exact Metropolis-Hastings intra-replica accept/reject (Hastings ratio == 1)
            cursor = 0
            for ch in chains:
                for m in range(self.pt_cfg.n_replicas):
                    q_prop = proposals[cursor]
                    mv = move_types[cursor]
                    res = eval_results[cursor]
                    cursor += 1

                    h_prop = float(res.hamiltonian)
                    h_curr = float(ch.energies[m])
                    beta_m = float(ch.betas[m])

                    ch.win_intra_att[m][mv] += 1
                    if in_sampling:
                        ch.samp_intra_att[m] += 1

                    # Track global optimum across all replicas
                    if h_prop < ch.best_energy:
                        ch.best_energy = h_prop
                        ch.best_state = q_prop.copy()
                        ch.best_metrics = dict(res.mean_metrics)

                    log_acc = -beta_m * (h_prop - h_curr)
                    if log_acc >= 0.0 or math.log(max(float(ch.rng.random()), 1e-300)) < log_acc:
                        ch.states[m] = q_prop
                        ch.energies[m] = h_prop
                        ch.win_intra_acc[m][mv] += 1
                        if in_sampling:
                            ch.samp_intra_acc[m] += 1

            # 4. Deterministic Even-Odd (DEO) non-reversible replica swap every K_swap sweeps
            if (sweep + 1) % k_swap == 0:
                for ch in chains:
                    ch.perform_deo_swap(in_sampling=in_sampling)

            # 5. Burn-in adaptation (strictly forbidden once sweep >= burnin)
            if (not in_sampling) and ((sweep + 1) % adapt_int == 0) and ((sweep + 1) <= burnin):
                for ch in chains:
                    ch.adapt_during_burnin()

            # 6. Record stationary sample after freeze
            if in_sampling:
                for ch in chains:
                    ch.record_stationary_sample()

            completed_sweeps = sweep + 1
            total_elapsed = prior_wall_s + (time.perf_counter() - t_start)

            # 7. Atomic checkpoint
            if (completed_sweeps % ckpt_int == 0) or (completed_sweeps == target_sweeps):
                self._save_checkpoint(completed_sweeps, chains, total_elapsed)

            if self.verbose and (completed_sweeps % max(1, ckpt_int // 2) == 0 or completed_sweeps == target_sweeps):
                best_h_all = min(ch.best_energy for ch in chains)
                cold_hs = [round(ch.energies[-1], 4) for ch in chains]
                phase_tag = "SAMP" if in_sampling else "BURN"
                print(
                    f"  [PT-DEO {self.weights.name}] sweep {completed_sweeps:4d}/{target_sweeps} "
                    f"[{phase_tag}] | cold_H={cold_hs} | best_H={best_h_all:.4f} | "
                    f"elapsed={total_elapsed:.1f}s",
                    flush=True,
                )

        # Verify strict ergodicity freeze invariant
        if frozen_betas_snapshot is not None and frozen_steps_snapshot is not None:
            for ch, b0, s0 in zip(chains, frozen_betas_snapshot, frozen_steps_snapshot):
                assert np.array_equal(ch.betas, b0), "Beta ladder mutated during stationary sampling!"
                assert ch.steps == s0, "Step sizes mutated during stationary sampling!"

        self.last_chains = list(chains)
        return self._build_summary(chains, completed_sweeps, prior_wall_s + (time.perf_counter() - t_start))

    def _build_summary(
        self,
        chains: Sequence[_PTDEOChain],
        completed_sweeps: int,
        total_wall_s: float,
    ) -> dict[str, Any]:
        # Global optimum q* across all independent runs
        best_chain = min(chains, key=lambda ch: ch.best_energy)
        best_plan = realize_plan(best_chain.best_state, self.spec)

        per_chain_stats: list[dict[str, Any]] = []
        for ch in chains:
            intra_rates = [
                ch.samp_intra_acc[m] / max(1, ch.samp_intra_att[m])
                for m in range(self.pt_cfg.n_replicas)
            ]
            swap_rates = [
                ch.samp_swap_acc[m] / max(1, ch.samp_swap_att[m])
                for m in range(self.pt_cfg.n_replicas - 1)
            ]
            rt = count_round_trips(
                np.asarray(ch.walker_temp_history, dtype=np.int64)
                if ch.walker_temp_history
                else np.empty((0, self.pt_cfg.n_replicas), dtype=np.int64),
                n_replicas=self.pt_cfg.n_replicas,
            )
            cb = communication_barrier(swap_rates)
            cold_e = np.asarray(ch.trace_energy_cold, dtype=np.float64)
            per_chain_stats.append(
                {
                    "chain_id": ch.chain_id,
                    "best_energy": float(ch.best_energy),
                    "cold_energy_mean": float(np.mean(cold_e)) if cold_e.size else None,
                    "cold_energy_std": float(np.std(cold_e, ddof=1)) if cold_e.size > 1 else None,
                    "cold_energy_q05_q50_q95": (
                        [float(x) for x in np.percentile(cold_e, [5, 50, 95])]
                        if cold_e.size
                        else None
                    ),
                    "frozen_betas": [float(b) for b in ch.betas],
                    "frozen_steps": [st.to_dict() for st in ch.steps],
                    "intra_accept_rates": [round(r, 4) for r in intra_rates],
                    "swap_accept_rates": [round(r, 4) for r in swap_rates],
                    "round_trips": rt,
                    "communication_barrier": cb,
                }
            )

        # Multi-chain Split-Rhat & Bulk-ESS diagnostics (requires >= 4 stationary samples)
        convergence: dict[str, Any] | None = None
        if all(len(ch.trace_energy_cold) >= 4 for ch in chains):
            n_min = min(len(ch.trace_energy_cold) for ch in chains)
            e_arr = np.array([ch.trace_energy_cold[:n_min] for ch in chains], dtype=np.float64)
            c_arr = np.array([ch.trace_cycle_cold[:n_min] for ch in chains], dtype=np.float64)
            phi_arr = np.array([ch.trace_phi_cold[:n_min] for ch in chains], dtype=np.float64)
            split_arrs = [
                np.array(
                    [[ch.trace_splits_cold[t][i] for t in range(n_min)] for ch in chains],
                    dtype=np.float64,
                )
                for i in range(self.spec.num_intersections)
            ]
            convergence = diagnose_pt_deo_runs(
                energy_chains=e_arr,
                cycle_chains=c_arr,
                phi_tilde_chains=phi_arr,
                split_chains=split_arrs,
                rhat_threshold=self.pt_cfg.rhat_threshold,
            )

        best_single_seed = {
            "chain_id": best_chain.chain_id,
            "energy": float(best_chain.best_energy),
            "state": best_chain.best_state.to_dict(),
            "plan": best_plan.to_summary_dict(),
            "metrics": dict(best_chain.best_metrics),
        }

        return {
            "weights": self.weights.to_dict(),
            "pt_cfg": self.pt_cfg.to_dict(),
            "completed_sweeps": int(completed_sweeps),
            "stationary_samples_per_chain": len(chains[0].trace_energy_cold),
            "total_wall_time_s": round(total_wall_s, 2),
            "ref_baseline": self.ref_baseline.to_dict() if self.ref_baseline is not None else None,
            "best": dict(best_single_seed),
            "best_single_seed_map": dict(best_single_seed),
            "chains": per_chain_stats,
            "convergence": convergence,
        }


# =============================================================================
# Leak-Free Post-MCMC Robust Plan Selection on S_train
# =============================================================================


@dataclass(frozen=True)
class ColdPlanCandidate:
    """Unique discrete 1-second signal plan extracted from the stationary cold trace."""

    cold_rank: int
    chain_id: int
    sample_index: int
    single_seed_energy: float
    state: SignalState
    plan: DiscreteSignalPlan


def discrete_plan_key(plan: DiscreteSignalPlan) -> tuple[Any, ...]:
    """Canonical hashable key uniquely identifying a 1-second deterministic plan."""
    return (
        int(plan.cycle),
        tuple(
            (ip.tls_id, int(ip.offset), tuple(int(g) for g in ip.green_durations))
            for ip in plan.intersections
        ),
    )


def extract_top_unique_cold_candidates(
    chains: Sequence[_PTDEOChain],
    spec: CorridorSpec,
    top_k: int = 15,
) -> list[ColdPlanCandidate]:
    """Extract top-K lowest-H unique discrete plans from the combined stationary cold trace.

    Deduplicates continuous states that map to the exact same 1-second discrete
    Cycle-Split-Offset table, retaining the lowest-energy representative for each
    unique plan. Strictly uses only stationary post-burn-in cold samples.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")

    best_by_key: dict[tuple[Any, ...], tuple[float, int, int, SignalState, DiscreteSignalPlan]] = {}

    for ch in chains:
        n_samp = len(ch.trace_energy_cold)
        for t in range(n_samp):
            energy = float(ch.trace_energy_cold[t])
            state = SignalState(
                cycle=float(ch.trace_cycle_cold[t]),
                phi_tilde=np.asarray(ch.trace_phi_cold[t], dtype=np.float64),
                splits=[np.asarray(s, dtype=np.float64) for s in ch.trace_splits_cold[t]],
            )
            plan = realize_plan(state, spec)
            key = discrete_plan_key(plan)
            prev = best_by_key.get(key)
            if prev is None or energy < prev[0]:
                best_by_key[key] = (energy, ch.chain_id, t, state, plan)

    ranked = sorted(best_by_key.values(), key=lambda item: item[0])[:top_k]
    return [
        ColdPlanCandidate(
            cold_rank=rank_idx + 1,
            chain_id=int(chain_id),
            sample_index=int(sample_idx),
            single_seed_energy=float(energy),
            state=state,
            plan=plan,
        )
        for rank_idx, (energy, chain_id, sample_idx, state, plan) in enumerate(ranked)
    ]


def select_robust_plan_on_train_seeds(
    candidates: Sequence[ColdPlanCandidate],
    batch_eval_fn: BatchEvalFn,
    train_seeds: Sequence[int],
) -> tuple[ColdPlanCandidate, EvaluationResult, dict[str, Any]]:
    """Re-evaluate top unique cold plans on all S_train seeds in strict eval mode.

    Prioritizes physically clean plans (zero teleports and zero collisions across
    every seed in S_train) and selects the minimum multi-seed Hamiltonian H
    computed with the exact same ReferenceBaseline. Strictly leak-free: never
    touches S_test.
    """
    if not candidates:
        raise ValueError("candidates cannot be empty for robust post-MCMC selection")

    states = [c.state for c in candidates]
    eval_results = list(batch_eval_fn(states))
    if len(eval_results) != len(candidates):
        raise RuntimeError(
            f"Expected {len(candidates)} evaluation results, got {len(eval_results)}"
        )

    scored: list[tuple[tuple[int, int, int, float], ColdPlanCandidate, EvaluationResult, int, int]] = []
    n_clean = 0
    for cand, res in zip(candidates, eval_results):
        if res.per_seed:
            total_tp = int(sum(m.delta_teleports for m in res.per_seed))
            total_col = int(sum(m.delta_collisions for m in res.per_seed))
        else:
            total_tp = int(round(res.mean_metrics.get("delta_teleports", 0.0) * len(train_seeds)))
            total_col = int(round(res.mean_metrics.get("delta_collisions", 0.0) * len(train_seeds)))

        is_dirty = 1 if (total_tp > 0 or total_col > 0) else 0
        if is_dirty == 0:
            n_clean += 1
        sort_key = (is_dirty, total_col, total_tp, float(res.hamiltonian))
        scored.append((sort_key, cand, res, total_tp, total_col))

    scored.sort(key=lambda item: item[0])
    _, winner_cand, winner_res, win_tp, win_col = scored[0]

    per_seed_breakdown = [m.to_dict() for m in winner_res.per_seed]
    leaderboard = [
        {
            "cold_rank": cand.cold_rank,
            "cycle_s": int(cand.plan.cycle),
            "single_seed_energy": round(cand.single_seed_energy, 6),
            "robust_train_hamiltonian": round(float(res.hamiltonian), 6),
            "total_teleports": int(tp),
            "total_collisions": int(col),
        }
        for _, cand, res, tp, col in scored
    ]

    report: dict[str, Any] = {
        "train_seeds": [int(s) for s in train_seeds],
        "mode": "eval",
        "time_to_teleport_s": -1,
        "n_candidates_evaluated": len(candidates),
        "n_clean_candidates": int(n_clean),
        "selected_from_cold_rank": int(winner_cand.cold_rank),
        "source_chain_id": int(winner_cand.chain_id),
        "source_sample_index": int(winner_cand.sample_index),
        "single_seed_energy": float(winner_cand.single_seed_energy),
        "energy": float(winner_res.hamiltonian),
        "hamiltonian": float(winner_res.hamiltonian),
        "objective_core": float(winner_res.objective_core),
        "guardrail_penalty": float(winner_res.guardrail_penalty),
        "guardrail_breakdown": dict(winner_res.guardrail_breakdown),
        "total_teleports": int(win_tp),
        "total_collisions": int(win_col),
        "state": winner_cand.state.to_dict(),
        "plan": winner_cand.plan.to_summary_dict(),
        "metrics": dict(winner_res.mean_metrics),
        "per_seed": per_seed_breakdown,
        "candidate_leaderboard": leaderboard,
    }
    return winner_cand, winner_res, report
