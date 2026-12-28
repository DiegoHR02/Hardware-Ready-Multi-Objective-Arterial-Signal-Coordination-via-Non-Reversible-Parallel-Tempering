#!/usr/bin/env python3
"""Deterministic 3-panel horizontal Graphical Abstract generator for TR-C.

Reads actual MEX-281 geometry (`data/network/canek.net.xml`, `edge_partitions.json`,
`tls_metadata.json`) and paired 30-seed statistical results (`results/tables/summary_*.csv`,
`eval_per_seed_*.csv`) directly from disk to produce a publication-ready,
non-AI-generated Graphical Abstract meeting Elsevier TR-C artwork specifications
(>= 2400 x 1050 px at 300 dpi, legible at 13 cm width).

Exports:
  - results/figures/graphical_abstract_trc.pdf  (vector PDF)
  - results/figures/graphical_abstract_trc.png  (300 dpi PNG)
  - results/figures/graphical_abstract_trc.tiff (300 dpi LZW TIFF)
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_shape(shape_str: str) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for tok in shape_str.strip().split():
        parts = tok.split(",")
        if len(parts) >= 2:
            pts.append((float(parts[0]), float(parts[1])))
    return pts


def _load_corridor_geometry(repo_root: Path) -> tuple[list[np.ndarray], list[np.ndarray], list[dict]]:
    net_path = repo_root / "data" / "network" / "canek.net.xml"
    parts_path = repo_root / "data" / "network" / "edge_partitions.json"
    tls_path = repo_root / "data" / "network" / "tls_metadata.json"

    parts = json.loads(parts_path.read_text(encoding="utf-8"))
    tls_meta = json.loads(tls_path.read_text(encoding="utf-8"))
    e_main = set(parts["E_main"])
    e_cross = set(parts["E_cross"])

    main_segs: list[np.ndarray] = []
    cross_segs: list[np.ndarray] = []

    tree = ET.parse(net_path)
    root = tree.getroot()
    for edge in root.findall("edge"):
        if edge.attrib.get("function") == "internal":
            continue
        eid = edge.attrib.get("id", "")
        if eid not in e_main and eid not in e_cross:
            continue
        shape_str = edge.attrib.get("shape")
        if not shape_str:
            lane = edge.find("lane")
            if lane is not None:
                shape_str = lane.attrib.get("shape")
        if not shape_str:
            continue
        pts = _parse_shape(shape_str)
        if len(pts) < 2:
            continue
        arr = np.asarray(pts, dtype=float)
        if eid in e_main:
            main_segs.append(arr)
        else:
            cross_segs.append(arr)

    return main_segs, cross_segs, tls_meta["intersections"]


def _load_headline_metrics(repo_root: Path) -> list[dict[str, object]]:
    """Read exact headline percentages & collision counts directly from results/tables/."""
    tables_dir = repo_root / "results" / "tables"

    def get_pct(summary_file: str, controller: str, metric: str) -> float:
        df = pd.read_csv(tables_dir / summary_file)
        row = df[(df["controller"] == controller) & (df["metric"] == metric)]
        if row.empty:
            raise ValueError(f"Missing {controller}/{metric} in {summary_file}")
        return float(row.iloc[0]["pct_vs_field"])

    def get_total_col(per_seed_file: str, controller: str) -> int:
        df = pd.read_csv(tables_dir / per_seed_file)
        sub = df[df["controller"] == controller]
        return int(round(float(sub["delta_collisions"].sum())))

    def get_completed_pct(per_seed_file: str, controller: str) -> float:
        df = pd.read_csv(tables_dir / per_seed_file)
        df["completed_trips"] = df["inserted_total"] - df["running_end"]
        f_med = float(np.median(df[df["controller"] == "Field"]["completed_trips"]))
        c_med = float(np.median(df[df["controller"] == controller]["completed_trips"]))
        return 100.0 * (c_med - f_med) / f_med

    base_d = get_pct("summary_base_krauss_hv08.csv", "PT-DEO-pareto_D000_E100", "time_loss_net_s")
    base_e = get_pct("summary_base_krauss_hv08.csv", "PT-DEO-pareto_D000_E100", "co2_net_kg")
    base_col = get_total_col("eval_per_seed_base_krauss_hv08.csv", "PT-DEO-pareto_D000_E100")
    base_stops_w20 = get_pct("summary_base_krauss_hv08.csv", "PT-DEO-ablation_D040_E040_W020", "stops_total")

    hv15_d = get_pct("summary_base_krauss_hv15.csv", "PT-DEO-ablation_D040_E040_W020", "time_loss_net_s")
    hv15_e = get_pct("summary_base_krauss_hv15.csv", "PT-DEO-ablation_D040_E040_W020", "co2_net_kg")
    hv15_col = get_total_col("eval_per_seed_base_krauss_hv15.csv", "PT-DEO-ablation_D040_E040_W020")

    high_d = get_pct("summary_high_krauss_hv08.csv", "PT-DEO-pareto_D050_E050(high)", "time_loss_net_s")
    high_e = get_pct("summary_high_krauss_hv08.csv", "PT-DEO-pareto_D050_E050(high)", "co2_net_kg")
    high_col = get_total_col("eval_per_seed_high_krauss_hv08.csv", "PT-DEO-pareto_D050_E050(high)")
    high_comp = get_completed_pct("eval_per_seed_high_krauss_hv08.csv", "PT-DEO-pareto_D050_E050(high)")

    idm_d = get_pct("summary_base_idm_hv08.csv", "PT-DEO-ablation_D040_E040_W020", "time_loss_net_s")
    idm_e = get_pct("summary_base_idm_hv08.csv", "PT-DEO-ablation_D040_E040_W020", "co2_net_kg")
    idm_col = get_total_col("eval_per_seed_base_idm_hv08.csv", "PT-DEO-ablation_D040_E040_W020")
    idm_field_col = get_total_col("eval_per_seed_base_idm_hv08.csv", "Field")

    return [
        {
            "label": "1.0x Base\n(8% HV)",
            "delay_red": -base_d,
            "co2_red": -base_e,
            "badge": f"{base_col} col. | {base_stops_w20:.1f}% stops*",
        },
        {
            "label": "1.0x Heavy\n(15% HV)",
            "delay_red": -hv15_d,
            "co2_red": -hv15_e,
            "badge": f"{hv15_col} col. (vs 12-67 base)",
        },
        {
            "label": "1.2x Peak\n(Congested)",
            "delay_red": -high_d,
            "co2_red": -high_e,
            "badge": f"+{high_comp:.1f}% trips | {high_col} col.",
        },
        {
            "label": "IDM 0.25 s\n(Transfer)",
            "delay_red": -idm_d,
            "co2_red": -idm_e,
            "badge": f"{idm_col} col. (vs {idm_field_col} Field)",
        },
    ]


def build_graphical_abstract(repo_root: Path = REPO_ROOT, dpi: int = 300) -> dict[str, Path]:
    main_segs, cross_segs, tls_list = _load_corridor_geometry(repo_root)
    metrics = _load_headline_metrics(repo_root)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
        }
    )

    # 11.2 x 4.6 in at 300 dpi -> 3360 x 1380 px (well above 2400 x 1050 px, clean 2.43:1)
    fig = plt.figure(figsize=(11.2, 4.6), dpi=dpi, facecolor="white")

    # Top title banner
    banner_ax = fig.add_axes([0.012, 0.875, 0.976, 0.112])
    banner_ax.set_xlim(0, 1)
    banner_ax.set_ylim(0, 1)
    banner_ax.axis("off")
    banner_ax.add_patch(
        FancyBboxPatch(
            (0.0, 0.04),
            1.0,
            0.92,
            boxstyle="round,pad=0.0,rounding_size=0.015",
            facecolor="#0f2942",
            edgecolor="none",
        )
    )
    banner_ax.text(
        0.5,
        0.64,
        "Hardware-Ready Multi-Objective Arterial Signal Coordination via Non-Reversible Parallel Tempering (PT-DEO)",
        color="white",
        fontsize=11.4,
        fontweight="bold",
        ha="center",
        va="center",
    )
    banner_ax.text(
        0.5,
        0.24,
        "Exact Conservative Manifold Optimization  |  Direct 1-s NEMA TS2 / Type 170 / 2070 Compilation  |  MEX-281 Corridor Benchmark (K = 30 CRN Seeds)",
        color="#bfdbfe",
        fontsize=8.6,
        ha="center",
        va="center",
    )

    # Helper to draw clean card frame & panel header
    def add_panel_card(rect: list[float], step_num: str, title: str, accent: str) -> plt.Axes:
        card_ax = fig.add_axes(rect)
        card_ax.set_xlim(0, 1)
        card_ax.set_ylim(0, 1)
        card_ax.axis("off")
        card_ax.add_patch(
            FancyBboxPatch(
                (0.0, 0.0),
                1.0,
                1.0,
                boxstyle="round,pad=0.0,rounding_size=0.025",
                facecolor="#f8fafc",
                edgecolor="#cbd5e1",
                linewidth=1.1,
            )
        )
        # Header pill
        card_ax.add_patch(
            FancyBboxPatch(
                (0.025, 0.885),
                0.95,
                0.09,
                boxstyle="round,pad=0.0,rounding_size=0.018",
                facecolor=accent,
                edgecolor="none",
            )
        )
        card_ax.text(
            0.5,
            0.93,
            f"{step_num}  {title}",
            color="white",
            fontsize=9.4,
            fontweight="bold",
            ha="center",
            va="center",
        )
        return card_ax

    # Three panel cards (left, center, right)
    card1 = add_panel_card([0.012, 0.025, 0.312, 0.832], "1.", "Real MEX-281 Corridor (SUMO)", "#1e3a5f")
    card2 = add_panel_card([0.338, 0.025, 0.304, 0.832], "2.", "PT-DEO Manifold Compiler", "#0f766e")
    card3 = add_panel_card([0.656, 0.025, 0.332, 0.832], "3.", "30-Seed Multi-Stress Gains", "#166534")

    # =========================================================================
    # PANEL 1: Actual MEX-281 Road Network + 10 Active TLS
    # =========================================================================
    ax1 = fig.add_axes([0.022, 0.150, 0.292, 0.600], facecolor="#ffffff")
    for spine in ax1.spines.values():
        spine.set_edgecolor("#e2e8f0")
        spine.set_linewidth(0.8)

    if cross_segs:
        lc_cross = LineCollection(cross_segs, colors="#cbd5e1", linewidths=0.7, alpha=0.9, zorder=1)
        ax1.add_collection(lc_cross)
    if main_segs:
        lc_main = LineCollection(main_segs, colors="#0f4c81", linewidths=2.6, alpha=0.98, zorder=3)
        ax1.add_collection(lc_main)

    xs = np.array([float(t["x"]) for t in tls_list])
    ys = np.array([float(t["y"]) for t in tls_list])

    # Plot TLS 1..9 (2-phase circles) and TLS 10 (3-phase diamond)
    ax1.scatter(xs[:-1], ys[:-1], s=54, c="#0d9488", edgecolors="white", linewidths=1.0, zorder=5)
    ax1.scatter(xs[-1:], ys[-1:], s=72, marker="D", c="#d97706", edgecolors="white", linewidths=1.0, zorder=6)

    # Smart alternating offsets perpendicular to the NW->SE corridor diagonal (zero overlaps)
    offsets_pts = [
        (4, -14),   # TLS 1 (below trunk, clear of W label)
        (8, 11),    # TLS 2
        (-10, -13), # TLS 3
        (8, 11),    # TLS 4
        (-10, -13), # TLS 5
        (8, 11),    # TLS 6
        (-11, -13), # TLS 7
        (9, 11),    # TLS 8
        (-13, -11), # TLS 9
        (6, 13),    # TLS 10 (3-phase)
    ]
    for idx, (tx, ty) in enumerate(zip(xs, ys), 1):
        dx, dy = offsets_pts[idx - 1]
        lbl = f"T{idx}" if idx not in (1, 10) else ("TLS 1" if idx == 1 else "TLS 10 (3φ)")
        ha = "center" if idx in (1, 10) else ("left" if dx > 0 else "right")
        ax1.annotate(
            lbl,
            xy=(tx, ty),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3 if idx not in (1, 10) else 7.6,
            fontweight="bold",
            color="#0f172a" if idx != 10 else "#b45309",
            ha=ha,
            va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.84),
            zorder=7,
        )

    # Tight bounding box around the corridor with generous vertical headroom
    pad_x = 560.0
    pad_y = 660.0
    xmin, xmax = float(xs.min()) - pad_x, float(xs.max()) + pad_x + 300.0
    ymin, ymax = float(ys.min()) - pad_y, float(ys.max()) + pad_y
    ax1.set_xlim(xmin, xmax)
    ax1.set_ylim(ymin, ymax)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xticks([])
    ax1.set_yticks([])

    # Scale bar (1 km) in lower-left of map
    sb_x0 = xmin + 240.0
    sb_y0 = ymin + 210.0
    ax1.plot([sb_x0, sb_x0 + 1000.0], [sb_y0, sb_y0], color="#0f172a", lw=2.2, zorder=8)
    ax1.plot([sb_x0, sb_x0], [sb_y0 - 55, sb_y0 + 55], color="#0f172a", lw=1.4, zorder=8)
    ax1.plot([sb_x0 + 1000.0, sb_x0 + 1000.0], [sb_y0 - 55, sb_y0 + 55], color="#0f172a", lw=1.4, zorder=8)
    ax1.text(sb_x0 + 500.0, sb_y0 + 95.0, "1 km", fontsize=7.6, fontweight="bold", ha="center", va="bottom", color="#0f172a")

    # Compass N in top-right of map
    nx, ny = xmax - 340.0, ymax - 320.0
    ax1.annotate(
        "N",
        xy=(nx, ny + 260.0),
        xytext=(nx, ny - 60.0),
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#1e293b",
        arrowprops=dict(arrowstyle="-|>", color="#1e293b", lw=1.3),
        zorder=8,
    )

    # Corridor direction labels cleanly placed in opposite corners
    ax1.text(
        xmin + 140.0,
        ymax - 110.0,
        "W (Ucú)",
        fontsize=7.6,
        fontweight="bold",
        color="#334155",
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.85),
        zorder=8,
    )
    ax1.text(
        xmax - 120.0,
        ymin + 110.0,
        "E (Canek / Periférico)",
        fontsize=7.5,
        fontweight="bold",
        color="#334155",
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.85),
        zorder=8,
    )

    # Compact legend inside map (lower-left above scale bar)
    ax1.plot([], [], color="#0f4c81", lw=2.6, label="MEX-281 trunk")
    ax1.scatter([], [], s=32, c="#0d9488", label="2-phase TLS (1-9)")
    ax1.scatter([], [], s=36, marker="D", c="#d97706", label="3-phase TLS (10)")
    ax1.legend(loc="lower left", bbox_to_anchor=(0.01, 0.14), frameon=True, framealpha=0.94, fontsize=6.9, borderpad=0.35, handlelength=1.4)

    # Bottom summary pill inside Card 1
    card1.add_patch(
        FancyBboxPatch(
            (0.032, 0.022),
            0.936,
            0.108,
            boxstyle="round,pad=0.0,rounding_size=0.018",
            facecolor="#e0f2fe",
            edgecolor="#7dd3fc",
            linewidth=0.9,
        )
    )
    card1.text(
        0.5,
        0.094,
        "6.18 km  |  10 active signals  |  GEH 0.96–1.23",
        fontsize=8.1,
        fontweight="bold",
        color="#0c4a6e",
        ha="center",
        va="center",
    )
    card1.text(
        0.5,
        0.048,
        "Legacy NEMA TS2 / 170 / 2070 cabinets  |  0 sensors",
        fontsize=7.8,
        color="#0369a1",
        ha="center",
        va="center",
    )

    # =========================================================================
    # PANEL 2: Clean 3-Stage Methodology Flowchart
    # =========================================================================
    def draw_stage(ax: plt.Axes, y_bot: float, h: float, fc: str, ec: str, title_col: str, title: str, line1: str, line2: str) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (0.055, y_bot),
                0.89,
                h,
                boxstyle="round,pad=0.0,rounding_size=0.028",
                facecolor=fc,
                edgecolor=ec,
                linewidth=1.35,
            )
        )
        ax.text(0.5, y_bot + h * 0.76, title, fontsize=8.8, fontweight="bold", color=title_col, ha="center", va="center")
        ax.text(0.5, y_bot + h * 0.46, line1, fontsize=7.6, color="#1e293b", ha="center", va="center")
        ax.text(0.5, y_bot + h * 0.16, line2, fontsize=7.4, color="#475569", ha="center", va="center")

    draw_stage(
        card2,
        y_bot=0.635,
        h=0.220,
        fc="#eff6ff",
        ec="#2563eb",
        title_col="#1e3a8a",
        title=r"Conservative Manifold $\mathcal{Q}$ (21 DOF)",
        line1=r"$C \in [60, 120]\,\mathrm{s} \;\times\; \mathbb{T}^{9}\;(\tilde{\phi}_1 \equiv 0) \;\times\; \prod \Delta^{P_i-1}$",
        line2="Symmetric reflected & wrapped MH kernels",
    )
    draw_stage(
        card2,
        y_bot=0.335,
        h=0.235,
        fc="#f0fdfa",
        ec="#0d9488",
        title_col="#115e59",
        title=r"Non-Reversible PT-DEO ($M=6$, $C_{\mathrm{ind}}=2$)",
        line1=r"Ballistic DEO swaps ($K_{\mathrm{swap}}=1$) & Syed barrier $\Lambda$",
        line2=r"SUMO 1.29 HBEFA3: Delay + $\mathrm{CO}_2$ + Stops + Equity",
    )
    draw_stage(
        card2,
        y_bot=0.030,
        h=0.235,
        fc="#f0fdf4",
        ec="#16a34a",
        title_col="#14532d",
        title="1-s Exact LRM Compiler (NEMA TS2)",
        line1=r"Exact conservation $\sum_p \hat{g}_{i,p} + L_i \equiv C^*$",
        line2=r"Leak-free $\mathcal{S}_{\mathrm{train}}$ selection | 1.6–4.0 h on laptop",
    )

    # Crisp downward flow arrows between stages
    for y_top, y_low in [(0.632, 0.573), (0.332, 0.268)]:
        card2.add_patch(
            FancyArrowPatch(
                (0.5, y_top),
                (0.5, y_low),
                arrowstyle="-|>,head_length=6,head_width=4.2",
                color="#334155",
                linewidth=1.8,
            )
        )

    # =========================================================================
    # PANEL 3: Multi-Stress 30-Seed Results Bar Chart (Live from CSVs)
    # =========================================================================
    ax3 = fig.add_axes([0.744, 0.162, 0.232, 0.525], facecolor="white")
    y_idx = np.arange(len(metrics))[::-1]  # top-to-bottom: Base, Heavy, Peak, IDM
    bar_h = 0.28

    delay_vals = [float(m["delay_red"]) for m in metrics]
    co2_vals = [float(m["co2_red"]) for m in metrics]

    b1 = ax3.barh(y_idx + bar_h / 2 + 0.02, delay_vals, height=bar_h, color="#1d4ed8", alpha=0.92, label="Delay Reduction (%)")
    b2 = ax3.barh(y_idx - bar_h / 2 - 0.02, co2_vals, height=bar_h, color="#0d9488", alpha=0.92, label=r"$\mathrm{CO}_2$ Reduction (%)")

    # Direct numeric labels at bar ends
    for rect in b1:
        w = rect.get_width()
        ax3.text(w + 1.4, rect.get_y() + rect.get_height() / 2, f"-{w:.1f}%", va="center", ha="left", fontsize=7.5, fontweight="bold", color="#1e3a8a")
    for rect in b2:
        w = rect.get_width()
        ax3.text(w + 1.4, rect.get_y() + rect.get_height() / 2, f"-{w:.1f}%", va="center", ha="left", fontsize=7.5, fontweight="bold", color="#115e59")

    # Clean safety/throughput badge below each scenario pair
    for y_pos, m in zip(y_idx, metrics):
        ax3.text(
            1.2,
            y_pos - 0.39,
            str(m["badge"]),
            va="top",
            ha="left",
            fontsize=6.8,
            fontweight="bold",
            color="#15803d",
            bbox=dict(boxstyle="round,pad=0.14", fc="#dcfce7", ec="#86efac", lw=0.6),
        )

    ax3.set_yticks(y_idx)
    ax3.set_yticklabels([str(m["label"]) for m in metrics], fontsize=7.7, fontweight="bold", color="#0f172a")
    ax3.set_xlim(0, 76)
    ax3.set_ylim(-0.75, len(metrics) - 0.42)
    ax3.set_xlabel("Reduction vs. Field Baseline (%)", fontsize=7.9, fontweight="bold", color="#1e293b", labelpad=3)
    ax3.xaxis.grid(True, alpha=0.25, linestyle="--")
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.tick_params(axis="x", labelsize=7.4)
    ax3.legend(
        loc="lower center",
        bbox_to_anchor=(0.42, 1.02),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.85,
        handletextpad=0.35,
    )

    # Bottom caption cleanly separated below x-axis label inside Card 3
    card3.text(
        0.5,
        0.036,
        r"$K=30$ paired CRN seeds ($p_{\mathrm{adj}} < 10^{-7}$ vs. Field)  |  *D40/E40/W20",
        fontsize=7.0,
        style="italic",
        color="#334155",
        ha="center",
        va="center",
    )

    # Save PDF, PNG, and LZW-compressed 300 dpi TIFF
    figs_dir = repo_root / "results" / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = figs_dir / "graphical_abstract_trc.pdf"
    png_path = figs_dir / "graphical_abstract_trc.png"
    tiff_path = figs_dir / "graphical_abstract_trc.tiff"

    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=dpi)
    plt.close(fig)

    # Convert PNG -> RGB LZW-compressed TIFF at 300 dpi
    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        rgb.save(tiff_path, compression="tiff_lzw", dpi=(dpi, dpi))
        w_px, h_px = rgb.size

    if w_px < 2400 or h_px < 1050:
        raise RuntimeError(f"Graphical abstract size {w_px}x{h_px} below TR-C minimum 2400x1050")

    print(f"Graphical Abstract exported ({w_px}x{h_px} px @ {dpi} dpi):")
    print(f"  PDF : {pdf_path} ({pdf_path.stat().st_size // 1024} KB)")
    print(f"  PNG : {png_path} ({png_path.stat().st_size // 1024} KB)")
    print(f"  TIFF: {tiff_path} ({tiff_path.stat().st_size // 1024} KB)")
    return {"pdf": pdf_path, "png": png_path, "tiff": tiff_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate reproducible 3-panel TR-C Graphical Abstract.")
    parser.add_argument("--dpi", type=int, default=300, help="Raster export DPI (default 300).")
    args = parser.parse_args()
    build_graphical_abstract(repo_root=REPO_ROOT, dpi=args.dpi)


if __name__ == "__main__":
    main()
