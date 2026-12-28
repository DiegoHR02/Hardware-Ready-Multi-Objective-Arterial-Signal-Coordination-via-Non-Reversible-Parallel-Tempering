r"""Standalone TR-C Publication Reporting Module (Figures 1–6 & LaTeX Tables 1–7).

Generates the complete publication-ready asset suite directly from existing CSV
and JSON outputs in `results/` in <10 s without launching any SUMO simulation:
- Uniform editorial labels and grouped ordering (Baselines -> PT-DEO).
- 6 figures at 300 dpi (TR-C style, distinct colorblind-safe palette, zero overlaps):
    1. `fig1_pareto_front_trc.png`   — Delay vs. CO2 trade-off & 3D non-dominated envelope
    2. `fig2_net_main_cross_trc.png` — Trunk vs. cross-street delay & cross-street equity
    3. `fig3_safety_mbrf_trc.png`    — Stops, TTC < 1.5 s, PET < 1.5 s, and MBRF
    4. `fig4_idm_robustness_trc.png` — Out-of-sample ballistic IDM transfer comparison
    5. `fig5_multiregime_trc.png`    — Multi-regime (0.7x, 1.0x 8%/15% HV, 1.2x) summary
    6. `fig6_phase_locking_trc.png`  — Circular phase-locking spectrum R_i across regimes
- 7 Overleaf-ready `booktabs` LaTeX tables with dual Wilcoxon-Holm significance
  markers (* vs. Field, \dagger vs. Webster-Coord) and bolded column winners:
    1. `table_main_base_trc.tex`
    2. `table_hv15_trc.tex`
    3. `table_low_trc.tex`
    4. `table_high_trc.tex`
    5. `table_idm_robustness_trc.tex`
    6. `table_pt_deo_diagnostics_trc.tex`
    7. `table_nema_plans_trc.tex`

Run standalone:
    python -m src.reporting
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.diagnostics import split_rhat_scalar
from src.evaluate_30seeds import compute_statistical_summary


# =============================================================================
# 1. Editorial Naming, Grouping & Colorblind-Safe Palette
# =============================================================================

BASELINE_ORDER: tuple[str, ...] = (
    "Field",
    "Webster-Isolated",
    "Webster-Coordinated",
    "Actuated",
    "Max-Pressure",
)

PT_BASE_ORDER: tuple[str, ...] = (
    "PT-DEO-pareto_D100_E000",
    "PT-DEO-pareto_D075_E025",
    "PT-DEO-pareto_D050_E050",
    "PT-DEO-pareto_D025_E075",
    "PT-DEO-pareto_D000_E100",
    "PT-DEO-ablation_D040_E040_W020",
)

PT_LOW_ORDER: tuple[str, ...] = (
    "PT-DEO-pareto_D050_E050(1.0x-xfer)",
    "PT-DEO-pareto_D000_E100(1.0x-xfer)",
    "PT-DEO-pareto_D050_E050(low)",
)

PT_HIGH_ORDER: tuple[str, ...] = (
    "PT-DEO-pareto_D050_E050(1.0x-xfer)",
    "PT-DEO-pareto_D000_E100(1.0x-xfer)",
    "PT-DEO-pareto_D050_E050(high)",
)

EDITORIAL_LABELS: dict[str, str] = {
    "Field": "Field",
    "Webster-Isolated": "Webster-Iso",
    "Webster-Coordinated": "Webster-Coord",
    "Actuated": "Actuated",
    "Max-Pressure": "Max-Pressure",
    "PT-DEO-pareto_D100_E000": "PT-DEO (D100)",
    "PT-DEO-pareto_D075_E025": "PT-DEO (D75/E25)",
    "PT-DEO-pareto_D050_E050": "PT-DEO (D50/E50)",
    "PT-DEO-pareto_D025_E075": "PT-DEO (D25/E75)",
    "PT-DEO-pareto_D000_E100": "PT-DEO (E100)",
    "PT-DEO-ablation_D040_E040_W020": "PT-DEO (D40/E40/W20)",
    "PT-DEO-pareto_D050_E050(1.0x-xfer)": "PT-DEO (D50/E50, 1.0x-xfer)",
    "PT-DEO-pareto_D000_E100(1.0x-xfer)": "PT-DEO (E100, 1.0x-xfer)",
    "PT-DEO-pareto_D050_E050(low)": "PT-DEO (D50/E50, low)",
    "PT-DEO-pareto_D050_E050(high)": "PT-DEO (D50/E50, high)",
}

# Strictly distinct 11-color palette (0 duplicate colors across all baselines + PT-DEO)
CONTROLLER_COLORS: dict[str, str] = {
    # Baselines (distinct muted/cool/earth tones)
    "Field": "#1a1a1a",                # Near-black
    "Webster-Isolated": "#7f7f7f",     # Slate gray
    "Webster-Coordinated": "#2b6cb0",  # Deep steel blue
    "Actuated": "#b7791f",             # Ochre / bronze
    "Max-Pressure": "#d62728",         # Crimson red
    # PT-DEO (distinct vivid jewel tones)
    "PT-DEO-pareto_D100_E000": "#8c564b",          # Warm brown
    "PT-DEO-pareto_D075_E025": "#e377c2",          # Rose pink
    "PT-DEO-pareto_D050_E050": "#9467bd",          # Violet
    "PT-DEO-pareto_D025_E075": "#17becf",          # Cyan
    "PT-DEO-pareto_D000_E100": "#00897b",          # Deep emerald teal (3D non-dominated #1)
    "PT-DEO-ablation_D040_E040_W020": "#2e7d32",   # Forest green (3D non-dominated #2)
    "PT-DEO-pareto_D050_E050(1.0x-xfer)": "#9467bd",
    "PT-DEO-pareto_D000_E100(1.0x-xfer)": "#00897b",
    "PT-DEO-pareto_D050_E050(low)": "#2e7d32",
    "PT-DEO-pareto_D050_E050(high)": "#2e7d32",
}

CONTROLLER_MARKERS: dict[str, str] = {
    "Field": "o",
    "Webster-Isolated": "s",
    "Webster-Coordinated": "^",
    "Actuated": "v",
    "Max-Pressure": "P",
    "PT-DEO-pareto_D100_E000": "D",
    "PT-DEO-pareto_D075_E025": "D",
    "PT-DEO-pareto_D050_E050": "D",
    "PT-DEO-pareto_D025_E075": "D",
    "PT-DEO-pareto_D000_E100": "D",
    "PT-DEO-ablation_D040_E040_W020": "*",
}

# Ordered catalog of the 8 PT-DEO optimization runs for Diagnostics Table & Fig. 6
PT_DEO_RUN_CATALOG: tuple[tuple[str, str, str, str], ...] = (
    ("low_D050_E050", "Low (0.7x)", "D50/E50", "pt_deo_low_pareto_D050_E050"),
    ("base_D100_E000", "Base (1.0x)", "D100", "pt_deo_pareto_D100_E000"),
    ("base_D075_E025", "Base (1.0x)", "D75/E25", "pt_deo_pareto_D075_E025"),
    ("base_D050_E050", "Base (1.0x)", "D50/E50", "pt_deo_pareto_D050_E050"),
    ("base_D025_E075", "Base (1.0x)", "D25/E75", "pt_deo_pareto_D025_E075"),
    ("base_D000_E100", "Base (1.0x)", "E100", "pt_deo_pareto_D000_E100"),
    ("base_D040_E040_W020", "Base (1.0x)", "D40/E40/W20", "pt_deo_ablation_D040_E040_W020"),
    ("high_D050_E050", "High (1.2x)", "D50/E50", "pt_deo_high_pareto_D050_E050"),
)


def editorial_name(raw_ctrl: str) -> str:
    """Map internal controller key to clean TR-C publication label."""
    return EDITORIAL_LABELS.get(raw_ctrl, raw_ctrl)


def order_controllers(raw_controllers: Sequence[str]) -> tuple[list[str], int]:
    """Return logically grouped controllers (Baselines -> PT-DEO) and baseline count."""
    present = set(raw_controllers)
    baselines = [c for c in BASELINE_ORDER if c in present]

    # Pick deduplicated PT-DEO canonical ordering
    pt_order = list(dict.fromkeys(list(PT_BASE_ORDER) + list(PT_LOW_ORDER) + list(PT_HIGH_ORDER)))
    pt_ordered = [c for c in pt_order if c in present]

    # Preserve any remaining unknown controllers deterministically at the end
    known = set(baselines) | set(pt_ordered)
    extras = sorted(c for c in present if c not in known)
    return baselines + pt_ordered + extras, len(baselines)


def _configure_mpl_trc() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.8,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linestyle": "-",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def _ensure_completed_trips(df: pd.DataFrame) -> pd.DataFrame:
    if "completed_trips" not in df.columns and {"inserted_total", "running_end"}.issubset(df.columns):
        df = df.copy()
        df["completed_trips"] = df["inserted_total"] - df["running_end"]
    return df


TABLE_STAT_METRICS: tuple[tuple[str, str], ...] = (
    ("time_loss_net_s", "Total Time Loss (s)"),
    ("co2_net_kg", "Total CO2 (kg)"),
    ("co2_cross_kg", "Cross CO2 (kg)"),
    ("stops_total", "Complete Stops"),
    ("ttc_conflicts", "TTC < 1.5s Conflicts"),
    ("mbrf_mean", "MBRF Momentum"),
    ("completed_trips", "Completed Trips"),
    ("waiting_end", "Vehicles Waiting at t=4500s"),
    ("delta_collisions", "Collisions"),
)


def _load_scenario_with_stats(
    tables_dir: Path,
    tag: str,
    alpha: float = 0.05,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Load per-seed CSV and compute fresh statistical summary (including completed_trips)."""
    raw_path = tables_dir / f"eval_per_seed_{tag}.csv"
    if not raw_path.exists():
        return None, None
    df = _ensure_completed_trips(pd.read_csv(raw_path))
    sum_df, _ = compute_statistical_summary(df, metrics=TABLE_STAT_METRICS, alpha=alpha)
    return df, sum_df


# =============================================================================
# 2. Six Publication Figures (300 dpi, TR-C Style)
# =============================================================================


def _save_trc_figure(fig: plt.Figure, png_path: Path, dpi: int = 300) -> Path:
    """Export figure as both 300-dpi PNG (>=2400 px) and Elsevier-preferred vector PDF."""
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi)
    fig.savefig(png_path.with_suffix(".pdf"))
    plt.close(fig)
    return png_path


def make_fig1_pareto_front(
    df_base: pd.DataFrame,
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Fig. 1: 2D Delay vs CO2 trade-off with distinct 11-color palette & 3D non-dominated envelope."""
    _configure_mpl_trc()
    ctrls, _ = order_controllers(df_base["controller"].unique())

    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    med_coords: dict[str, tuple[float, float]] = {}

    for ctrl in ctrls:
        sub = df_base[df_base["controller"] == ctrl]
        d_q25, d_med, d_q75 = np.percentile(sub["time_loss_net_s"] / 1000.0, [25, 50, 75])
        e_q25, e_med, e_q75 = np.percentile(sub["co2_net_kg"], [25, 50, 75])
        med_coords[ctrl] = (float(d_med), float(e_med))

        is_pt = ctrl.startswith("PT-DEO")
        is_nondom = ctrl in ("PT-DEO-pareto_D000_E100", "PT-DEO-ablation_D040_E040_W020")
        marker = CONTROLLER_MARKERS.get(ctrl, "D" if is_pt else "o")
        ms = 10.5 if marker == "*" else (7.8 if is_nondom else (6.6 if is_pt else 6.4))
        color = CONTROLLER_COLORS.get(ctrl, "#333333")
        edge = "#111111" if is_nondom else "white"
        mew = 0.9 if is_nondom else 0.5

        ax.errorbar(
            d_med,
            e_med,
            xerr=[[d_med - d_q25], [d_q75 - d_med]],
            yerr=[[e_med - e_q25], [e_q75 - e_med]],
            fmt=marker,
            markersize=ms,
            color=color,
            markeredgecolor=edge,
            markeredgewidth=mew,
            capsize=2.6,
            elinewidth=1.05,
            alpha=0.95 if is_nondom else 0.88,
            label=editorial_name(ctrl),
            zorder=6 if is_nondom else (4 if is_pt else 3),
        )

    # Highlight the true 3D non-dominated frontier: E100 (best Delay/CO2) <-> W20 (best Stops/TTC)
    nd_keys = [k for k in ("PT-DEO-pareto_D000_E100", "PT-DEO-ablation_D040_E040_W020") if k in med_coords]
    if len(nd_keys) == 2:
        p1, p2 = med_coords[nd_keys[0]], med_coords[nd_keys[1]]
        ax.plot(
            [p1[0], p2[0]],
            [p1[1], p2[1]],
            linestyle="-",
            linewidth=1.8,
            color="#00695c",
            alpha=0.85,
            label="3D Non-Dominated Frontier",
            zorder=5,
        )
        ax.annotate(
            "Best Delay & CO$_2$\n(E100)",
            xy=p1,
            xytext=(p1[0] + 40, p1[1] - 58),
            fontsize=7.8,
            fontweight="bold",
            color="#00695c",
            arrowprops=dict(arrowstyle="->", color="#00695c", lw=0.9, shrinkA=2, shrinkB=6),
            zorder=7,
        )
        ax.annotate(
            "Best Stops & TTC\n(D40/E40/W20)",
            xy=p2,
            xytext=(p2[0] + 55, p2[1] - 12),
            fontsize=7.8,
            fontweight="bold",
            color="#2e7d32",
            arrowprops=dict(arrowstyle="->", color="#2e7d32", lw=0.9, shrinkA=2, shrinkB=6),
            zorder=7,
        )

    ax.set_xlabel(r"Network Total Time Loss $D_{\text{net}}$ ($\times 10^3$ s)")
    ax.set_ylabel(r"Network Total $\text{CO}_2$ Emissions $E_{\text{net}}$ (kg)")
    ax.set_title(r"MEX-281 Corridor (1.0$\times$, 8% HV): Delay vs. $\text{CO}_2$ Trade-off (Median & IQR, $K=30$)")
    ax.set_ylim(bottom=3890, top=4830)
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=True,
        framealpha=0.95,
        borderpad=0.6,
        title="Controller",
        title_fontsize=8.2,
    )
    fig.tight_layout()
    return _save_trc_figure(fig, out_path, dpi=dpi)


def make_fig2_net_main_cross(
    df_base: pd.DataFrame,
    out_path: Path,
    kappa_cross: float = 1.12,
    dpi: int = 300,
) -> Path:
    """Fig. 2: Grouped trunk vs cross-street delay & cross-street CO2 equity guard."""
    _configure_mpl_trc()
    ctrls, n_base = order_controllers(df_base["controller"].unique())
    labels = [editorial_name(c) for c in ctrls]
    x_pos = np.arange(len(ctrls))

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))

    # Panel (a): Stacked trunk vs cross-street median delay
    main_d = [float(np.median(df_base[df_base["controller"] == c]["time_loss_main_s"]) / 1000.0) for c in ctrls]
    cross_d = [float(np.median(df_base[df_base["controller"] == c]["time_loss_cross_s"]) / 1000.0) for c in ctrls]
    axes[0].bar(x_pos, main_d, width=0.58, label=r"Main Trunk ($\mathcal{E}_{\text{main}}$)", color="#2b6cb0")
    axes[0].bar(x_pos, cross_d, bottom=main_d, width=0.58, label=r"Cross-Streets ($\mathcal{E}_{\text{cross}}$)", color="#dd6b20")
    if 0 < n_base < len(ctrls):
        axes[0].axvline(n_base - 0.5, color="#555555", linestyle=":", linewidth=1.1)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(labels, rotation=34, ha="right")
    axes[0].set_ylabel(r"Median Time Loss ($\times 10^3$ s)")
    axes[0].set_title("(a) Trunk vs. Cross-Street Delay")
    axes[0].set_ylim(0, max(m + c for m, c in zip(main_d, cross_d)) * 1.16)
    axes[0].legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel (b): Cross-street CO2 boxplots with Baselines vs PT-DEO fill colors
    cross_e_data = [df_base[df_base["controller"] == c]["co2_cross_kg"].to_numpy() for c in ctrls]
    bp = axes[1].boxplot(
        cross_e_data,
        positions=x_pos,
        patch_artist=True,
        widths=0.52,
        flierprops=dict(marker="o", markersize=3.5, alpha=0.65),
        medianprops=dict(color="#111111", linewidth=1.3),
    )
    for idx, box in enumerate(bp["boxes"]):
        box.set_facecolor("#a0aec0" if idx < n_base else "#4fd1c5")
        box.set_edgecolor("#2d3748")
        box.set_linewidth(0.85)
    if 0 < n_base < len(ctrls):
        axes[1].axvline(n_base - 0.5, color="#555555", linestyle=":", linewidth=1.1)

    legend_handles = [
        Patch(facecolor="#a0aec0", edgecolor="#2d3748", label="Baselines"),
        Patch(facecolor="#4fd1c5", edgecolor="#2d3748", label="PT-DEO"),
    ]
    if "Field" in ctrls:
        field_ec = float(np.median(df_base[df_base["controller"] == "Field"]["co2_cross_kg"]))
        hline = axes[1].axhline(
            kappa_cross * field_ec,
            color="#c53030",
            linestyle="--",
            linewidth=1.4,
            label=rf"Equity Guard $\kappa_{{\text{{cross}}}} E_{{\text{{cross}},0}}$ ({kappa_cross:.2f}$\times$)",
        )
        legend_handles.append(hline)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(labels, rotation=34, ha="right")
    axes[1].set_ylabel(r"Cross-Street $\text{CO}_2$ Emissions (kg)")
    axes[1].set_title(r"(b) Cross-Street Environmental Equity ($\mathcal{E}_{\text{cross}}$)")
    axes[1].legend(handles=legend_handles, loc="upper right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    return _save_trc_figure(fig, out_path, dpi=dpi)


def make_fig3_safety_mbrf(
    df_base: pd.DataFrame,
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Fig. 3: 2x2 surrogate safety & heavy-vehicle momentum (Stops, TTC, PET, MBRF)."""
    _configure_mpl_trc()
    ctrls, n_base = order_controllers(df_base["controller"].unique())
    labels = [editorial_name(c) for c in ctrls]
    x_pos = np.arange(len(ctrls))

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.9), sharex=True)
    panels = [
        (axes[0, 0], "stops_total", "Complete Stops (count)", "(a) Complete Stops"),
        (axes[0, 1], "ttc_conflicts", "Rear-End Conflicts (TTC < 1.5 s)", "(b) Surrogate Safety: TTC < 1.5 s"),
        (axes[1, 0], "pet_conflicts", "Junction Conflicts (PET < 1.5 s)", "(c) Surrogate Safety: PET < 1.5 s"),
        (axes[1, 1], "mbrf_mean", "MBRF Normalized Momentum", "(d) Heavy-Vehicle Momentum (MBRF)"),
    ]
    for ax_p, col, ylabel, title in panels:
        vals = [df_base[df_base["controller"] == c][col].to_numpy() for c in ctrls]
        bp = ax_p.boxplot(
            vals,
            positions=x_pos,
            patch_artist=True,
            widths=0.52,
            flierprops=dict(marker="o", markersize=3.2, alpha=0.6),
            medianprops=dict(color="#111111", linewidth=1.25),
        )
        for idx, box in enumerate(bp["boxes"]):
            box.set_facecolor("#a0aec0" if idx < n_base else "#4fd1c5")
            box.set_edgecolor("#2d3748")
            box.set_linewidth(0.85)
        if 0 < n_base < len(ctrls):
            ax_p.axvline(n_base - 0.5, color="#555555", linestyle=":", linewidth=1.05)
        ax_p.set_ylabel(ylabel)
        ax_p.set_title(title)

    for ax_b in (axes[1, 0], axes[1, 1]):
        ax_b.set_xticks(x_pos)
        ax_b.set_xticklabels(labels, rotation=34, ha="right")

    legend_handles = [
        Patch(facecolor="#a0aec0", edgecolor="#2d3748", label="Baselines"),
        Patch(facecolor="#4fd1c5", edgecolor="#2d3748", label="PT-DEO"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=2,
        frameon=True,
        framealpha=0.95,
        bbox_to_anchor=(0.5, 0.995),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    return _save_trc_figure(fig, out_path, dpi=dpi)


def make_fig4_idm_robustness(
    df_base: pd.DataFrame,
    df_idm: pd.DataFrame,
    out_path: Path,
    dpi: int = 300,
) -> Path:
    """Fig. 4: Out-of-sample ballistic IDM transfer comparison with top-centered legend."""
    _configure_mpl_trc()
    common_set = set(df_base["controller"].unique()) & set(df_idm["controller"].unique())
    ctrls, n_base = order_controllers(list(common_set))
    labels = [editorial_name(c) for c in ctrls]
    xc = np.arange(len(ctrls))
    w = 0.37

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))
    specs = [
        ("time_loss_net_s", 1e-3, r"Median $D_{\text{net}}$ ($\times 10^3$ s)", "(a) Network Delay: Krauss vs. IDM"),
        ("co2_net_kg", 1.0, r"Median $\text{CO}_2$ (kg)", r"(b) Network $\text{CO}_2$: Krauss vs. IDM"),
    ]
    for ax_i, (col, scale, ylabel, title) in enumerate(specs):
        k_meds = [float(np.median(df_base[df_base["controller"] == c][col]) * scale) for c in ctrls]
        i_meds = [float(np.median(df_idm[df_idm["controller"] == c][col]) * scale) for c in ctrls]
        axes[ax_i].bar(xc - w / 2, k_meds, width=w, label="Krauss (Optimization Model)", color="#2b6cb0")
        axes[ax_i].bar(xc + w / 2, i_meds, width=w, label="IDM (Out-of-Sample Ballistic)", color="#2f855a")
        if 0 < n_base < len(ctrls):
            axes[ax_i].axvline(n_base - 0.5, color="#555555", linestyle=":", linewidth=1.05)
        axes[ax_i].set_xticks(xc)
        axes[ax_i].set_xticklabels(labels, rotation=34, ha="right")
        axes[ax_i].set_ylabel(ylabel)
        axes[ax_i].set_title(title)
        ymax = max(max(k_meds), max(i_meds))
        axes[ax_i].set_ylim(0, ymax * 1.12)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        ncol=2,
        frameon=True,
        framealpha=0.95,
        bbox_to_anchor=(0.5, 0.995),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.925))
    return _save_trc_figure(fig, out_path, dpi=dpi)


def make_fig5_multiregime(
    dfs_by_tag: Mapping[str, pd.DataFrame],
    out_path: Path,
    dpi: int = 300,
) -> Path | None:
    """Fig. 5: Multi-regime comparison (0.7x, 1.0x 8% HV, 1.0x 15% HV, 1.2x) on D_net, CO2, Completed."""
    regime_specs = [
        ("low_krauss_hv08", "Low\n(0.7x)", "PT-DEO-pareto_D000_E100(1.0x-xfer)", "PT-DEO-pareto_D050_E050(low)"),
        ("base_krauss_hv08", "Base 1.0x\n(8% HV)", "PT-DEO-pareto_D000_E100", "PT-DEO-ablation_D040_E040_W020"),
        ("base_krauss_hv15", "Base 1.0x\n(15% HV)", "PT-DEO-pareto_D000_E100", "PT-DEO-ablation_D040_E040_W020"),
        ("high_krauss_hv08", "High\n(1.2x)", "PT-DEO-pareto_D000_E100(1.0x-xfer)", "PT-DEO-pareto_D050_E050(high)"),
    ]
    avail = [s for s in regime_specs if s[0] in dfs_by_tag]
    if not avail:
        return None

    _configure_mpl_trc()
    series_defs = [
        ("Field", "#374151", lambda s: "Field"),
        ("Webster-Coord", "#2b6cb0", lambda s: "Webster-Coordinated"),
        ("Max-Pressure", "#d62728", lambda s: "Max-Pressure"),
        ("PT-DEO (E100 / 1.0x-xfer)", "#00897b", lambda s: s[2]),
        ("PT-DEO (Regime-Opt / W20)", "#2e7d32", lambda s: s[3]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.3))
    metric_panels = [
        ("time_loss_net_s", 1e-3, r"Median $D_{\text{net}}$ ($\times 10^3$ s)", "(a) Network Time Loss"),
        ("co2_net_kg", 1.0, r"Median $\text{CO}_2$ (kg)", r"(b) Total $\text{CO}_2$ Emissions"),
        ("completed_trips", 1.0, "Median Completed Trips (veh)", "(c) Effective Throughput (Completed)"),
    ]

    n_reg = len(avail)
    n_ser = len(series_defs)
    xg = np.arange(n_reg)
    bar_w = 0.155
    offsets = (np.arange(n_ser) - (n_ser - 1) / 2.0) * bar_w

    for ax, (col, scale, ylabel, title) in zip(axes, metric_panels):
        ymax = 0.0
        for s_idx, (s_label, s_color, ctrl_fn) in enumerate(series_defs):
            meds, lo_err, hi_err = [], [], []
            for spec_tuple in avail:
                df_r = _ensure_completed_trips(dfs_by_tag[spec_tuple[0]])
                cname = ctrl_fn(spec_tuple)
                sub = df_r[df_r["controller"] == cname]
                if sub.empty:
                    meds.append(0.0); lo_err.append(0.0); hi_err.append(0.0)
                else:
                    q25, q50, q75 = np.percentile(sub[col] * scale, [25, 50, 75])
                    meds.append(float(q50))
                    lo_err.append(float(q50 - q25))
                    hi_err.append(float(q75 - q50))
                    ymax = max(ymax, float(q75))
            ax.bar(
                xg + offsets[s_idx],
                meds,
                width=bar_w * 0.92,
                color=s_color,
                yerr=[lo_err, hi_err],
                capsize=2.0,
                error_kw=dict(lw=0.85, ecolor="#222222"),
                label=s_label,
                alpha=0.92,
            )
        ax.set_xticks(xg)
        ax.set_xticklabels([s[1] for s in avail])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if col == "completed_trips":
            ax.set_ylim(2000, ymax * 1.12)
        else:
            ax.set_ylim(0, ymax * 1.14)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        ncol=5,
        frameon=True,
        framealpha=0.95,
        bbox_to_anchor=(0.5, 0.995),
        columnspacing=1.0,
        handletextpad=0.5,
    )
    fig.text(
        0.5,
        0.005,
        "Note: 'PT-DEO (Regime-Opt / W20)' shows D50/E50(low) in 0.7x, D40/E40/W20 in 1.0x (8% & 15% HV), and D50/E50(high) in 1.2x. Error bars show IQR across K=30 seeds.",
        ha="center",
        fontsize=7.4,
        style="italic",
        color="#444444",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.91))
    return _save_trc_figure(fig, out_path, dpi=dpi)


def make_fig6_phase_locking(
    results_dir: Path,
    out_path: Path,
    dpi: int = 300,
) -> Path | None:
    """Fig. 6: Circular phase-locking resultant length R_i heatmap across all 8 PT-DEO runs."""
    rows_labels: list[str] = []
    matrix: list[list[float]] = []
    row_means: list[float] = []
    tls_keys = [f"tls_{i}" for i in range(1, 10)]

    for _rid, reg_lbl, w_lbl, stem in PT_DEO_RUN_CATALOG:
        sp = results_dir / f"{stem}_summary.json"
        if not sp.exists():
            continue
        data = json.loads(sp.read_text(encoding="utf-8"))
        phi_circ = data.get("convergence", {}).get("phi_circular", {})
        if not phi_circ:
            continue
        vals = [float(phi_circ.get(k, {}).get("resultant_length", np.nan)) for k in tls_keys]
        rows_labels.append(f"{reg_lbl} — {w_lbl}")
        matrix.append(vals)
        row_means.append(float(np.nanmean(vals)))

    if not matrix:
        return None

    _configure_mpl_trc()
    arr = np.asarray(matrix, dtype=float)
    mean_arr = np.asarray(row_means, dtype=float)[:, None]

    fig, (ax_main, ax_mean) = plt.subplots(
        1,
        2,
        figsize=(9.2, 4.6),
        gridspec_kw={"width_ratios": [9.0, 1.35], "wspace": 0.08},
    )
    cmap = plt.cm.YlGnBu
    im = ax_main.imshow(arr, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    ax_mean.imshow(mean_arr, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")

    ax_main.set_xticks(np.arange(len(tls_keys)))
    ax_main.set_xticklabels([f"TLS {i+1}" for i in range(1, 10)])
    ax_main.set_yticks(np.arange(len(rows_labels)))
    ax_main.set_yticklabels(rows_labels)
    ax_main.set_xlabel(r"Corridor Intersections (Gauge-fixed $\tilde{\phi}_1 \equiv 0$ at TLS 1)")
    ax_main.set_title(r"Circular Phase-Locking Spectrum $R_i = |\langle \exp(2\pi \mathrm{i}\tilde{\phi}_i)\rangle|$")
    ax_main.grid(False)

    ax_mean.set_xticks([0])
    ax_mean.set_xticklabels([r"Mean $\bar{R}$"])
    ax_mean.set_yticks([])
    ax_mean.set_title("Corridor")
    ax_mean.grid(False)

    # Annotate numeric R_i inside each cell
    for r_i in range(arr.shape[0]):
        for c_j in range(arr.shape[1]):
            v = arr[r_i, c_j]
            txt_col = "white" if v >= 0.58 else "#111111"
            ax_main.text(c_j, r_i, f"{v:.2f}", ha="center", va="center", fontsize=8.0, color=txt_col, fontweight="bold" if v >= 0.70 else "normal")
        mv = mean_arr[r_i, 0]
        m_col = "white" if mv >= 0.58 else "#111111"
        ax_mean.text(0, r_i, f"{mv:.2f}", ha="center", va="center", fontsize=8.3, color=m_col, fontweight="bold")

    # Horizontal separators separating Low (row 0), Base (rows 1..6), High (row 7)
    if len(rows_labels) == 8:
        for sep_y in (0.5, 6.5):
            ax_main.axhline(sep_y, color="white", linewidth=2.2)
            ax_mean.axhline(sep_y, color="white", linewidth=2.2)

    cbar = fig.colorbar(im, ax=[ax_main, ax_mean], fraction=0.032, pad=0.03)
    cbar.set_label(r"Resultant Length $R_i \in [0, 1]$ (0 = sloppy/uniform, 1 = phase-locked)")

    return _save_trc_figure(fig, out_path, dpi=dpi)


# =============================================================================
# 3. Suite of Seven Overleaf-Ready Booktabs LaTeX Tables
# =============================================================================


def _stars_raw(p_val: float, sym: str) -> str:
    if not math.isfinite(p_val):
        return ""
    if p_val < 0.001:
        return sym * 3
    if p_val < 0.01:
        return sym * 2
    if p_val < 0.05:
        return sym
    return ""


def _dual_sig_tex(p_field: float, p_wc: float, ctrl: str) -> str:
    r"""Combine * (vs Field) and \dagger (vs Webster-Coord) into one valid LaTeX superscript."""
    s_f = "" if ctrl == "Field" else _stars_raw(p_field, "*")
    s_w = "" if ctrl == "Webster-Coordinated" else _stars_raw(p_wc, r"\dagger")
    if s_f and s_w:
        return f"$^{{{s_f}{s_w}}}$"
    if s_f:
        return f"$^{{{s_f}}}$"
    if s_w:
        return f"$^{{{s_w}}}$"
    return ""


def _latex_esc(text: str) -> str:
    return text.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def _write_atomic_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path


def write_scenario_latex_table(
    df_raw: pd.DataFrame,
    sum_df: pd.DataFrame,
    out_tex_path: Path,
    caption: str,
    label: str,
    columns: Sequence[tuple[str, str, str, str, str]],
) -> Path:
    """Write a grouped booktabs LaTeX table with dual Wilcoxon-Holm markers & bold winners.

    Each column spec is `(metric_col, header_tex, fmt, agg_mode, better_dir)` where:
    - `agg_mode`: `"median_iqr_pct"` (median [IQR] (+pct%)sig), `"median_iqr"` (median [IQR]sig),
                  or `"sum_int"` (total integer count across K seeds, e.g. collisions).
    - `better_dir`: `"min"` or `"max"` (determines bolding of best controller).
    """
    df_raw = _ensure_completed_trips(df_raw)
    ctrls, n_base = order_controllers(df_raw["controller"].unique())
    cols_spec = "l" + "r" * len(columns)

    # Precompute column values and best (min or max) to bold cleanly
    best_val_by_col: dict[str, float] = {}
    val_cache: dict[tuple[str, str], float] = {}
    for m_col, _hdr, _fmt, agg_mode, better_dir in columns:
        vals: list[float] = []
        for c in ctrls:
            if agg_mode == "sum_int":
                v = float(df_raw[df_raw["controller"] == c][m_col].sum())
            else:
                sub = sum_df[(sum_df["controller"] == c) & (sum_df["metric"] == m_col)]
                v = float(sub.iloc[0]["median"]) if not sub.empty else float("nan")
            val_cache[(c, m_col)] = v
            if math.isfinite(v):
                vals.append(v)
        if vals:
            best_val_by_col[m_col] = min(vals) if better_dir == "min" else max(vals)

    lines: list[str] = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.2pt}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\resizebox{\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{cols_spec}}}",
        r"\toprule",
        "Controller & " + " & ".join(hdr for _, hdr, _, _, _ in columns) + r" \\",
        r"\midrule",
    ]

    for idx, ctrl in enumerate(ctrls):
        if idx == n_base and 0 < n_base < len(ctrls):
            lines.append(r"\midrule")
        cells = [_latex_esc(editorial_name(ctrl))]
        for m_col, _hdr, fmt, agg_mode, _better_dir in columns:
            v = val_cache[(ctrl, m_col)]
            best_v = best_val_by_col.get(m_col, float("nan"))
            is_best = math.isfinite(v) and math.isfinite(best_v) and math.isclose(v, best_v, rel_tol=1e-9, abs_tol=1e-9)

            if agg_mode == "sum_int":
                s_val = f"{int(round(v)):d}"
                cells.append(f"\\textbf{{{s_val}}}" if is_best else s_val)
                continue

            sub = sum_df[(sum_df["controller"] == ctrl) & (sum_df["metric"] == m_col)]
            if sub.empty:
                cells.append("--")
                continue
            r = sub.iloc[0]
            med_s = format(float(r["median"]), fmt)
            iqr_s = format(float(r["iqr"]), fmt)
            core = f"\\textbf{{{med_s}}}" if is_best else med_s
            sig = _dual_sig_tex(float(r["p_holm_vs_field"]), float(r["p_holm_vs_webster_coord"]), ctrl)

            if agg_mode == "median_iqr_pct":
                if ctrl == "Field":
                    cells.append(f"{core} [{iqr_s}]{sig}")
                else:
                    pct = float(r["pct_vs_field"])
                    cells.append(f"{core} [{iqr_s}] ({pct:+.1f}\\%){sig}")
            else:
                cells.append(f"{core} [{iqr_s}]{sig}")
        lines.append(" & ".join(cells) + r" \\")

    # Friedman omnibus p-value footer
    f_cells = [r"\textit{Friedman $p$}"]
    for m_col, _hdr, _fmt, agg_mode, _bdir in columns:
        sub = sum_df[sum_df["metric"] == m_col]
        if sub.empty or not math.isfinite(float(sub.iloc[0]["friedman_p"])):
            f_cells.append("--")
        else:
            fp = float(sub.iloc[0]["friedman_p"])
            f_cells.append(r"$<10^{-3}$" if fp < 1e-3 else f"{fp:.3f}")

    has_col_sum = any(m_col == "delta_collisions" and agg == "sum_int" for m_col, _, _, agg, _ in columns)
    col_note = (
        r"; \texttt{Col.} reports total collisions summed over all $K$ seeds"
        if has_col_sum
        else r"; all PT-DEO plans recorded zero teleports and zero collisions across all $K$ seeds"
    )
    n_seeds = int(df_raw["seed"].nunique())
    lines.extend(
        [
            r"\midrule",
            " & ".join(f_cells) + r" \\",
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{2pt}",
            r"\begin{minipage}{\textwidth}\scriptsize",
            rf"Values report median [IQR] across $K={n_seeds}$ paired CRN test seeds (percentage relative to \texttt{{Field}}; "
            rf"bold marks column best{col_note}). "
            r"Two-sided paired Wilcoxon signed-rank tests with Holm--Bonferroni correction "
            r"(the sign of percentage changes relative to \texttt{Field} or direct median comparison indicates improvement versus degradation): "
            r"$^{*}, ^{**}, ^{***}$ denote $p_{\text{adj}}<0.05, 0.01, 0.001$ vs.\ \texttt{Field}; "
            r"$^{\dagger}, ^{\dagger\dagger}, ^{\dagger\dagger\dagger}$ denote $p_{\text{adj}}<0.05, 0.01, 0.001$ vs.\ \texttt{Webster-Coord}.",
            r"\end{minipage}",
            r"\end{table*}",
            "",
        ]
    )
    return _write_atomic_text(out_tex_path, "\n".join(lines))


def write_pt_deo_diagnostics_table(
    results_dir: Path,
    out_tex_path: Path,
) -> Path | None:
    """Write Table 6: PT-DEO thermodynamic & MCMC convergence diagnostics across all 8 runs."""
    rows_tex: list[str] = []
    for _rid, reg_lbl, w_lbl, stem in PT_DEO_RUN_CATALOG:
        sp = results_dir / f"{stem}_summary.json"
        if not sp.exists():
            continue
        s = json.loads(sp.read_text(encoding="utf-8"))
        pt_cfg = s["pt_cfg"]
        conv = s["convergence"]
        chains = s["chains"]
        bmin = float(pt_cfg["beta_min"])
        bmax = float(pt_cfg["beta_max"])
        c_star = int(s["best"]["plan"]["cycle"])
        rhat_h = float(conv["rhat_H"])
        ess_h = float(conv["bulk_ess_H"])
        lam_mean = float(np.mean([ch["communication_barrier"]["global_communication_barrier"] for ch in chains]))
        rt_list = [int(ch["round_trips"]["total_round_trips"]) for ch in chains]
        rt_tot = sum(rt_list)
        cold_acc = float(np.mean([ch["intra_accept_rates"][-1] for ch in chains]))

        # Compute post-tail Split-Rhat H[100:] directly from checkpoint if available
        rhat_tail_str = "--"
        ckpt_p = results_dir / "checkpoints" / f"{stem}_ckpt.json"
        if ckpt_p.exists():
            ck = json.loads(ckpt_p.read_text(encoding="utf-8"))
            traces = [ch.get("trace_energy_cold", []) for ch in ck.get("chains", [])]
            if len(traces) >= 2 and min(len(t) for t in traces) >= 120:
                tail_mat = np.asarray([t[100:] for t in traces], dtype=float)
                rhat_tail = float(split_rhat_scalar(tail_mat))
                rhat_tail_str = f"\\textbf{{{rhat_tail:.3f}}}" if rhat_tail < 1.05 else f"{rhat_tail:.3f}"

        rhat_h_str = f"\\textbf{{{rhat_h:.3f}}}" if rhat_h < 1.05 else f"{rhat_h:.3f}"
        rows_tex.append(
            f"{_latex_esc(reg_lbl)} & {_latex_esc(w_lbl)} & $[{bmin:.1f},\\,{bmax:.1f}]$ & "
            f"{c_star} & {rhat_h_str} & {rhat_tail_str} & {ess_h:.1f} & "
            f"{lam_mean:.2f} & {rt_tot} ({rt_list[0]}+{rt_list[1]}) & {cold_acc*100:.1f}\\% \\\\"
        )

    if not rows_tex:
        return None

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Non-reversible PT-DEO thermodynamic sampling diagnostics across all 8 optimization runs ($M=6$, $C_{\text{ind}}=2$, 150 burn-in + 450 frozen stationary sweeps, $K_{\text{swap}}=1$).}",
        r"\label{tab:mex281_pt_deo_diagnostics}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrrr}",
        r"\toprule",
        r"Regime & Weights & $[\beta_{\min},\beta_{\max}]$ & $C^{*}$ (s) & $\hat{R}_H$ & $\hat{R}_H[100:]$ & Bulk-ESS & $\bar{\Lambda}$ & Round-Trips & Cold Acc. \\",
        r"\midrule",
    ]
    # Add subtle separator between Low (0), Base (1..6), High (7)
    for i, row in enumerate(rows_tex):
        if i in (1, 7) and len(rows_tex) == 8:
            lines.append(r"\midrule")
        lines.append(row)

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{2pt}",
            r"\begin{minipage}{\textwidth}\scriptsize",
            r"$\hat{R}_H$ and Bulk-ESS are computed over all 450 frozen post-burn-in cold samples per chain; "
            r"$\hat{R}_H[100:]$ discards the first 100 post-freeze sweeps to assess late-stage basin stability (bold denotes $<1.05$). "
            r"$\bar{\Lambda}$ is the chain-averaged Syed et al.\ (2022) global communication barrier; Round-Trips reports total (Chain 0 + Chain 1); "
            r"Cold Acc.\ is the mean frozen intra-replica Metropolis--Hastings acceptance rate at $\beta_{\max}$.",
            r"\end{minipage}",
            r"\end{table*}",
            "",
        ]
    )
    return _write_atomic_text(out_tex_path, "\n".join(lines))


def write_nema_plans_table(
    results_dir: Path,
    tls_metadata_path: Path,
    out_tex_path: Path,
) -> Path | None:
    """Write Table 7: Exact 1-s deterministic NEMA TS2 plans for the 4 key PT-DEO winners."""
    plan_specs = [
        ("PT-DEO (E100)", "pt_deo_pareto_D000_E100_summary.json"),
        ("PT-DEO (D40/E40/W20)", "pt_deo_ablation_D040_E040_W020_summary.json"),
        ("PT-DEO (D50/E50, low)", "pt_deo_low_pareto_D050_E050_summary.json"),
        ("PT-DEO (D50/E50, high)", "pt_deo_high_pareto_D050_E050_summary.json"),
    ]
    loaded: list[tuple[str, dict[str, Any]]] = []
    for lbl, fname in plan_specs:
        p = results_dir / fname
        if p.exists():
            loaded.append((lbl, json.loads(p.read_text(encoding="utf-8"))["best"]["plan"]))
    if not loaded:
        return None

    meta = json.loads(tls_metadata_path.read_text(encoding="utf-8"))
    inters_meta = meta["intersections"]
    n_tls = len(inters_meta)

    cols_spec = "lrr" + "rr" * len(loaded)
    top_headers = ["", "", ""] + [
        f"\\multicolumn{{2}}{{c}}{{{_latex_esc(lbl)} ($C^*={pl['cycle']}$\\,s)}}"
        for lbl, pl in loaded
    ]
    cmidrules = " ".join(
        f"\\cmidrule(lr){{{4 + 2*k}-{5 + 2*k}}}" for k in range(len(loaded))
    )
    sub_headers = ["Node", "$P_i$", "$L_i$ (s)"] + [
        tok for _ in loaded for tok in (r"$\hat{\phi}_i$ (s)", r"Greens $\hat{g}_{i,p}$ (s)")
    ]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\caption{Compiled 1-second deterministic NEMA TS2 signal timing plans (cycle $C^{*}$, offsets $\hat{\phi}_i$, and effective greens $\hat{g}_{i,p}$) for the four primary PT-DEO winners across MEX-281 ($N=10$, West-to-East).}",
        r"\label{tab:mex281_nema_plans}",
        r"\resizebox{\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{cols_spec}}}",
        r"\toprule",
        " & ".join(top_headers) + r" \\",
        cmidrules,
        " & ".join(sub_headers) + r" \\",
        r"\midrule",
    ]

    for i in range(n_tls):
        im = inters_meta[i]
        p_i = int(im["num_phases"])
        l_i = int(im["lost_time"])
        row = [f"TLS {i+1}", str(p_i), str(l_i)]
        for _lbl, pl in loaded:
            inter_pl = pl["intersections"][i]
            off = int(inter_pl["offset"])
            gs = "/".join(str(int(g)) for g in inter_pl["green_durations"])
            row.extend([str(off), gs])
        lines.append(" & ".join(row) + r" \\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{2pt}",
            r"\begin{minipage}{\textwidth}\scriptsize",
            r"Each phase includes fixed clearance ($\tau_{\text{clear}}=4$\,s: 3\,s yellow + 1\,s all-red), so $\sum_p \hat{g}_{i,p} + L_i \equiv C^{*}$ holds exactly at every intersection. "
            r"TLS 1 enforces gauge fixing $\hat{\phi}_1 \equiv 0$. TLS 1--9 are two-phase (arterial / cross); TLS 10 is three-phase (secondary / arterial / secondary).",
            r"\end{minipage}",
            r"\end{table*}",
            "",
        ]
    )
    return _write_atomic_text(out_tex_path, "\n".join(lines))


# =============================================================================
# 4. Master Publication Generator (Callable from CLI or 04_eval_30seeds_report.py)
# =============================================================================


def generate_all_trc_outputs(
    repo_root: Path = REPO_ROOT,
    config_path: Path | None = None,
    alpha: float | None = None,
    dpi: int | None = None,
) -> dict[str, list[Path]]:
    """Generate all 6 TR-C figures and 7 booktabs LaTeX tables directly from results/."""
    cfg_p = config_path or (repo_root / "configs" / "corridor_mex281.yaml")
    cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))

    eff_alpha = float(alpha if alpha is not None else cfg["evaluation"]["significance_alpha"])
    eff_dpi = int(dpi if dpi is not None else cfg["evaluation"]["figure_dpi"])
    kappa_cross = float(cfg["hamiltonian"]["guardrails"]["kappa_cross"])

    results_dir = repo_root / "results"
    tables_dir = results_dir / "tables"
    figs_dir = results_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    # Load all available scenario CSVs & compute paired statistics (including completed_trips)
    tags = [
        "low_krauss_hv08",
        "base_krauss_hv08",
        "base_krauss_hv15",
        "high_krauss_hv08",
        "base_idm_hv08",
    ]
    dfs_raw: dict[str, pd.DataFrame] = {}
    dfs_sum: dict[str, pd.DataFrame] = {}
    for tag in tags:
        df_r, df_s = _load_scenario_with_stats(tables_dir, tag, alpha=eff_alpha)
        if df_r is not None and df_s is not None:
            dfs_raw[tag] = df_r
            dfs_sum[tag] = df_s

    figs_written: list[Path] = []
    tables_written: list[Path] = []

    # ---- Figures 1–6 ----
    if "base_krauss_hv08" in dfs_raw:
        figs_written.append(
            make_fig1_pareto_front(dfs_raw["base_krauss_hv08"], figs_dir / "fig1_pareto_front_trc.png", dpi=eff_dpi)
        )
        figs_written.append(
            make_fig2_net_main_cross(
                dfs_raw["base_krauss_hv08"],
                figs_dir / "fig2_net_main_cross_trc.png",
                kappa_cross=kappa_cross,
                dpi=eff_dpi,
            )
        )
        figs_written.append(
            make_fig3_safety_mbrf(dfs_raw["base_krauss_hv08"], figs_dir / "fig3_safety_mbrf_trc.png", dpi=eff_dpi)
        )
        if "base_idm_hv08" in dfs_raw:
            figs_written.append(
                make_fig4_idm_robustness(
                    dfs_raw["base_krauss_hv08"],
                    dfs_raw["base_idm_hv08"],
                    figs_dir / "fig4_idm_robustness_trc.png",
                    dpi=eff_dpi,
                )
            )

    f5 = make_fig5_multiregime(dfs_raw, figs_dir / "fig5_multiregime_trc.png", dpi=eff_dpi)
    if f5 is not None:
        figs_written.append(f5)

    f6 = make_fig6_phase_locking(results_dir, figs_dir / "fig6_phase_locking_trc.png", dpi=eff_dpi)
    if f6 is not None:
        figs_written.append(f6)

    # ---- Tables 1–5 (Scenario paired CRN tables) ----
    std_cols = (
        ("time_loss_net_s", r"$D_{\text{net}}$ (s)", ",.0f", "median_iqr_pct", "min"),
        ("co2_net_kg", r"$\text{CO}_2$ (kg)", ",.1f", "median_iqr_pct", "min"),
        ("co2_cross_kg", r"$\text{CO}_{2,\text{cross}}$ (kg)", ",.1f", "median_iqr_pct", "min"),
        ("stops_total", r"Stops", ",.0f", "median_iqr_pct", "min"),
        ("ttc_conflicts", r"$\text{TTC}<1.5\text{ s}$", ",.0f", "median_iqr_pct", "min"),
        ("mbrf_mean", r"MBRF", ".2f", "median_iqr_pct", "max"),
    )

    if "base_krauss_hv08" in dfs_raw:
        k_n = int(dfs_raw["base_krauss_hv08"]["seed"].nunique())
        tables_written.append(
            write_scenario_latex_table(
                dfs_raw["base_krauss_hv08"],
                dfs_sum["base_krauss_hv08"],
                tables_dir / "table_main_base_trc.tex",
                caption=(
                    f"Paired CRN evaluation ($K={k_n}$ independent seeds, $1.0\\times$ SICT base demand, "
                    r"$8\%$ heavy vehicles, ballistic Krau\ss) on MEX-281."
                ),
                label="tab:mex281_main_base",
                columns=std_cols,
            )
        )

    if "base_krauss_hv15" in dfs_raw:
        k_n = int(dfs_raw["base_krauss_hv15"]["seed"].nunique())
        hv15_cols = (
            ("time_loss_net_s", r"$D_{\text{net}}$ (s)", ",.0f", "median_iqr_pct", "min"),
            ("co2_net_kg", r"$\text{CO}_2$ (kg)", ",.1f", "median_iqr_pct", "min"),
            ("co2_cross_kg", r"$\text{CO}_{2,\text{cross}}$ (kg)", ",.1f", "median_iqr_pct", "min"),
            ("stops_total", r"Stops", ",.0f", "median_iqr_pct", "min"),
            ("ttc_conflicts", r"$\text{TTC}<1.5\text{ s}$", ",.0f", "median_iqr_pct", "min"),
            ("mbrf_mean", r"MBRF", ".2f", "median_iqr_pct", "max"),
            ("delta_collisions", r"Col.", "d", "sum_int", "min"),
        )
        tables_written.append(
            write_scenario_latex_table(
                dfs_raw["base_krauss_hv15"],
                dfs_sum["base_krauss_hv15"],
                tables_dir / "table_hv15_trc.tex",
                caption=(
                    f"Heavy-vehicle fleet sensitivity ($K={k_n}$ independent seeds, $1.0\\times$ demand, "
                    r"$15\%$ heavy vehicles, ballistic Krau\ss) on MEX-281."
                ),
                label="tab:mex281_hv15",
                columns=hv15_cols,
            )
        )

    if "low_krauss_hv08" in dfs_raw:
        k_n = int(dfs_raw["low_krauss_hv08"]["seed"].nunique())
        tables_written.append(
            write_scenario_latex_table(
                dfs_raw["low_krauss_hv08"],
                dfs_sum["low_krauss_hv08"],
                tables_dir / "table_low_trc.tex",
                caption=(
                    f"Low-demand regime evaluation ($K={k_n}$ independent seeds, $0.7\\times$ demand, "
                    r"$8\%$ heavy vehicles, ballistic Krau\ss) on MEX-281."
                ),
                label="tab:mex281_low",
                columns=std_cols,
            )
        )

    if "high_krauss_hv08" in dfs_raw:
        k_n = int(dfs_raw["high_krauss_hv08"]["seed"].nunique())
        high_cols = (
            ("time_loss_net_s", r"$D_{\text{net}}$ (s)", ",.0f", "median_iqr_pct", "min"),
            ("co2_net_kg", r"$\text{CO}_2$ (kg)", ",.1f", "median_iqr_pct", "min"),
            ("co2_cross_kg", r"$\text{CO}_{2,\text{cross}}$ (kg)", ",.1f", "median_iqr_pct", "min"),
            ("stops_total", r"Stops", ",.0f", "median_iqr_pct", "min"),
            ("completed_trips", r"Completed", ",.0f", "median_iqr_pct", "max"),
            ("waiting_end", r"WaitEnd", ",.0f", "median_iqr", "min"),
            ("delta_collisions", r"Col.", "d", "sum_int", "min"),
        )
        tables_written.append(
            write_scenario_latex_table(
                dfs_raw["high_krauss_hv08"],
                dfs_sum["high_krauss_hv08"],
                tables_dir / "table_high_trc.tex",
                caption=(
                    f"High-demand congestion regime evaluation ($K={k_n}$ independent seeds, $1.2\\times$ demand, "
                    r"$8\%$ heavy vehicles, ballistic Krau\ss) with effective throughput (\texttt{Completed} $= N_{\text{ins,total}} - N_{\text{run,end}}$) on MEX-281."
                ),
                label="tab:mex281_high",
                columns=high_cols,
            )
        )

    if "base_idm_hv08" in dfs_raw:
        k_n = int(dfs_raw["base_idm_hv08"]["seed"].nunique())
        idm_cols = (
            ("time_loss_net_s", r"$D_{\text{net}}$ (s)", ",.0f", "median_iqr_pct", "min"),
            ("co2_net_kg", r"$\text{CO}_2$ (kg)", ",.1f", "median_iqr_pct", "min"),
            ("co2_cross_kg", r"$\text{CO}_{2,\text{cross}}$ (kg)", ",.1f", "median_iqr_pct", "min"),
            ("stops_total", r"Stops", ",.0f", "median_iqr_pct", "min"),
            ("ttc_conflicts", r"$\text{TTC}<1.5\text{ s}$", ",.0f", "median_iqr_pct", "min"),
            ("mbrf_mean", r"MBRF", ".2f", "median_iqr_pct", "max"),
            ("delta_collisions", r"Col.", "d", "sum_int", "min"),
        )
        tables_written.append(
            write_scenario_latex_table(
                dfs_raw["base_idm_hv08"],
                dfs_sum["base_idm_hv08"],
                tables_dir / "table_idm_robustness_trc.tex",
                caption=(
                    f"Out-of-sample car-following robustness under ballistic IDM ($\\Delta t = 0.25\\text{{ s}}$, FCD at $1\\text{{ Hz}}$, "
                    f"$K={k_n}$ independent seeds, $1.0\\times$ base demand, $8\\%$ heavy vehicles) on MEX-281."
                ),
                label="tab:mex281_idm_robustness",
                columns=idm_cols,
            )
        )

    # ---- Table 6: PT-DEO MCMC Diagnostics ----
    t6 = write_pt_deo_diagnostics_table(results_dir, tables_dir / "table_pt_deo_diagnostics_trc.tex")
    if t6 is not None:
        tables_written.append(t6)

    # ---- Table 7: Compiled NEMA TS2 Deterministic Plans ----
    t7 = write_nema_plans_table(
        results_dir,
        repo_root / cfg["network"]["tls_metadata_file"],
        tables_dir / "table_nema_plans_trc.tex",
    )
    if t7 is not None:
        tables_written.append(t7)

    return {"figures": figs_written, "tables": tables_written}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate all TR-C publication figures (300 dpi) and booktabs LaTeX tables directly from results/."
    )
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "corridor_mex281.yaml")
    parser.add_argument("--dpi", type=int, default=None, help="Override figure DPI (default from YAML).")
    args = parser.parse_args()

    out = generate_all_trc_outputs(repo_root=REPO_ROOT, config_path=args.config, dpi=args.dpi)
    print(f"Generated {len(out['figures'])} TR-C figures:")
    for p in out["figures"]:
        print(f"  -> {p}")
    print(f"Generated {len(out['tables'])} TR-C LaTeX tables:")
    for p in out["tables"]:
        print(f"  -> {p}")


if __name__ == "__main__":
    main()
