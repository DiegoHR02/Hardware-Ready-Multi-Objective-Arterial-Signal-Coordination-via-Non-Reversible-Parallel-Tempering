#!/usr/bin/env python3
"""Deterministic 3-panel horizontal Graphical Abstract generator for TR-C.

Designed at Elsevier's exact 13 x 5.2 cm target physical width (5.12 x 2.05 in)
exported at 600 dpi (3072 x 1230 px) so every Matplotlib font size maps 1:1 to
printed typographical points, with zero top title banner per Elsevier Graphical
Abstract guidelines.

Reads actual MEX-281 geometry (`data/network/canek.net.xml`, `edge_partitions.json`,
`tls_metadata.json`) and paired 30-seed results (`results/tables/summary_*.csv`,
`eval_per_seed_*.csv`) directly from disk.

Exports:
  - results/figures/graphical_abstract_trc.pdf  (vector PDF)
  - results/figures/graphical_abstract_trc.png  (600 dpi PNG, 3072 x 1230 px)
  - results/figures/graphical_abstract_trc.tiff (600 dpi LZW TIFF, 3072 x 1230 px)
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


def _load_headline_metrics(repo_root: Path) -> tuple[list[dict[str, object]], dict[str, float]]:
    """Read exact headline reductions, peak throughput gain, and collision bounds from CSVs."""
    tables_dir = repo_root / "results" / "tables"

    def get_pct(summary_file: str, controller: str, metric: str) -> float:
        df = pd.read_csv(tables_dir / summary_file)
        row = df[(df["controller"] == controller) & (df["metric"] == metric)]
        if row.empty:
            raise ValueError(f"Missing {controller}/{metric} in {summary_file}")
        return float(row.iloc[0]["pct_vs_field"])

    def get_completed_pct(per_seed_file: str, controller: str) -> float:
        df = pd.read_csv(tables_dir / per_seed_file)
        df["completed_trips"] = df["inserted_total"] - df["running_end"]
        f_med = float(np.median(df[df["controller"] == "Field"]["completed_trips"]))
        c_med = float(np.median(df[df["controller"] == controller]["completed_trips"]))
        return 100.0 * (c_med - f_med) / f_med

    def get_max_baseline_col(per_seed_file: str) -> int:
        df = pd.read_csv(tables_dir / per_seed_file)
        base_df = df[~df["controller"].str.startswith("PT-DEO")]
        return int(round(float(base_df.groupby("controller")["delta_collisions"].sum().max())))

    base_d = get_pct("summary_base_krauss_hv08.csv", "PT-DEO-pareto_D000_E100", "time_loss_net_s")
    base_e = get_pct("summary_base_krauss_hv08.csv", "PT-DEO-pareto_D000_E100", "co2_net_kg")

    hv15_d = get_pct("summary_base_krauss_hv15.csv", "PT-DEO-ablation_D040_E040_W020", "time_loss_net_s")
    hv15_e = get_pct("summary_base_krauss_hv15.csv", "PT-DEO-ablation_D040_E040_W020", "co2_net_kg")

    high_d = get_pct("summary_high_krauss_hv08.csv", "PT-DEO-pareto_D050_E050(high)", "time_loss_net_s")
    high_e = get_pct("summary_high_krauss_hv08.csv", "PT-DEO-pareto_D050_E050(high)", "co2_net_kg")
    high_comp = get_completed_pct("eval_per_seed_high_krauss_hv08.csv", "PT-DEO-pareto_D050_E050(high)")

    idm_d = get_pct("summary_base_idm_hv08.csv", "PT-DEO-ablation_D040_E040_W020", "time_loss_net_s")
    idm_e = get_pct("summary_base_idm_hv08.csv", "PT-DEO-ablation_D040_E040_W020", "co2_net_kg")

    max_base_col = max(
        get_max_baseline_col("eval_per_seed_base_krauss_hv08.csv"),
        get_max_baseline_col("eval_per_seed_base_krauss_hv15.csv"),
        get_max_baseline_col("eval_per_seed_high_krauss_hv08.csv"),
    )

    rows = [
        {"label": "1.0x Base", "delay_red": -base_d, "co2_red": -base_e},
        {"label": "1.0x Heavy\n(15% HV)", "delay_red": -hv15_d, "co2_red": -hv15_e},
        {"label": "1.2x Peak", "delay_red": -high_d, "co2_red": -high_e},
        {"label": "IDM 0.25 s", "delay_red": -idm_d, "co2_red": -idm_e},
    ]
    summary_stats = {"high_comp_pct": high_comp, "max_base_col": float(max_base_col)}
    return rows, summary_stats


def build_graphical_abstract(repo_root: Path = REPO_ROOT, dpi: int = 600) -> dict[str, Path]:
    main_segs, cross_segs, tls_list = _load_corridor_geometry(repo_root)
    metrics, stats = _load_headline_metrics(repo_root)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 6.5,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.6,
        }
    )

    # Exact physical target size: 13.0 x 5.2 cm = 5.12 x 2.05 in -> 3072 x 1230 px @ 600 dpi
    fig = plt.figure(figsize=(5.12, 2.05), dpi=dpi, facecolor="white")

    def add_panel_card(rect: list[float], title: str, accent: str) -> plt.Axes:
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
                linewidth=0.7,
            )
        )
        card_ax.add_patch(
            FancyBboxPatch(
                (0.022, 0.875),
                0.956,
                0.105,
                boxstyle="round,pad=0.0,rounding_size=0.018",
                facecolor=accent,
                edgecolor="none",
            )
        )
        card_ax.text(
            0.5,
            0.927,
            title,
            color="white",
            fontsize=7.8,
            fontweight="bold",
            ha="center",
            va="center",
        )
        return card_ax

    # 3 full-height panels (zero outer title banner)
    card1 = add_panel_card([0.008, 0.018, 0.320, 0.964], "1. MEX-281 Corridor", "#1e3a5f")
    card2 = add_panel_card([0.336, 0.018, 0.288, 0.964], "2. PT-DEO Compiler", "#0f766e")
    card3 = add_panel_card([0.632, 0.018, 0.360, 0.964], "3. 30-Seed Gains", "#166534")

    # =========================================================================
    # PANEL 1: Clean Real MEX-281 Map (W, TLS 1, TLS 10, E, N, 1 km)
    # =========================================================================
    ax1 = fig.add_axes([0.016, 0.215, 0.304, 0.635], facecolor="#ffffff")
    for spine in ax1.spines.values():
        spine.set_edgecolor("#e2e8f0")
        spine.set_linewidth(0.55)

    if cross_segs:
        lc_cross = LineCollection(cross_segs, colors="#cbd5e1", linewidths=0.42, alpha=0.9, zorder=1)
        ax1.add_collection(lc_cross)
    if main_segs:
        lc_main = LineCollection(main_segs, colors="#0f4c81", linewidths=1.8, alpha=0.98, zorder=3)
        ax1.add_collection(lc_main)

    xs = np.array([float(t["x"]) for t in tls_list])
    ys = np.array([float(t["y"]) for t in tls_list])

    # 9 two-phase signals (teal) + 1 three-phase signal (amber diamond)
    ax1.scatter(xs[:-1], ys[:-1], s=16, c="#0d9488", edgecolors="white", linewidths=0.5, zorder=5)
    ax1.scatter(xs[-1:], ys[-1:], s=26, marker="D", c="#d97706", edgecolors="white", linewidths=0.55, zorder=6)

    xmin = float(xs.min()) - 680.0
    xmax = float(xs.max()) + 1050.0
    ymin = float(ys.min()) - 860.0
    ymax = float(ys.max()) + 760.0
    ax1.set_xlim(xmin, xmax)
    ax1.set_ylim(ymin, ymax)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xticks([])
    ax1.set_yticks([])

    # TLS 1 label (cleanly below node 1)
    ax1.annotate(
        "TLS 1",
        xy=(xs[0], ys[0]),
        xytext=(3, -9.5),
        textcoords="offset points",
        fontsize=6.2,
        fontweight="bold",
        color="#0f172a",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.9),
        zorder=7,
    )

    # TLS 10 (3-phase) cleanly placed in empty upper-right space with crisp leader arrow (zero node overlap)
    ax1.annotate(
        "TLS 10 (3φ)",
        xy=(xs[-1], ys[-1]),
        xytext=(xs[-1] + 90.0, ys[-1] + 1080.0),
        fontsize=6.0,
        fontweight="bold",
        color="#b45309",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#f59e0b", lw=0.5, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>", color="#b45309", lw=0.7, shrinkA=2, shrinkB=3.5),
        zorder=8,
    )

    # W (Ucú) and E (Canek / Periférico) cleanly inside opposite corners
    ax1.text(
        xmin + 140.0,
        ymax - 110.0,
        "W (Ucú)",
        fontsize=6.2,
        fontweight="bold",
        color="#334155",
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.9),
        zorder=8,
    )
    ax1.text(
        xmax - 120.0,
        ymin + 115.0,
        "E (Canek / Periférico)",
        fontsize=5.8,
        fontweight="bold",
        color="#334155",
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.92),
        zorder=8,
    )

    # Compass N in upper-right corner
    nx, ny = xmax - 380.0, ymax - 430.0
    ax1.annotate(
        "N",
        xy=(nx, ny + 340.0),
        xytext=(nx, ny - 40.0),
        ha="center",
        va="center",
        fontsize=6.6,
        fontweight="bold",
        color="#1e293b",
        arrowprops=dict(arrowstyle="-|>", color="#1e293b", lw=0.85),
        zorder=8,
    )

    # 1 km scale bar in lower-left
    sb_x0 = xmin + 260.0
    sb_y0 = ymin + 240.0
    ax1.plot([sb_x0, sb_x0 + 1000.0], [sb_y0, sb_y0], color="#0f172a", lw=1.25, zorder=8)
    ax1.plot([sb_x0, sb_x0], [sb_y0 - 70, sb_y0 + 70], color="#0f172a", lw=0.85, zorder=8)
    ax1.plot([sb_x0 + 1000.0, sb_x0 + 1000.0], [sb_y0 - 70, sb_y0 + 70], color="#0f172a", lw=0.85, zorder=8)
    ax1.text(sb_x0 + 500.0, sb_y0 + 100.0, "1 km", fontsize=6.1, fontweight="bold", ha="center", va="bottom", color="#0f172a")

    # Compact legend in lower-left above scale bar
    ax1.plot([], [], color="#0f4c81", lw=1.6, label="MEX-281")
    ax1.scatter([], [], s=12, c="#0d9488", label="2-phase (1–9)")
    ax1.scatter([], [], s=15, marker="D", c="#d97706", label="3-phase (10)")
    ax1.legend(
        loc="lower left",
        bbox_to_anchor=(0.005, 0.160),
        frameon=True,
        framealpha=0.95,
        fontsize=5.5,
        borderpad=0.22,
        handlelength=1.1,
        labelspacing=0.20,
        handletextpad=0.35,
    )

    # Bottom 2-line KPI box inside Card 1 (fits with generous inner padding)
    card1.add_patch(
        FancyBboxPatch(
            (0.025, 0.022),
            0.950,
            0.165,
            boxstyle="round,pad=0.0,rounding_size=0.02",
            facecolor="#e0f2fe",
            edgecolor="#7dd3fc",
            linewidth=0.7,
        )
    )
    card1.text(
        0.5,
        0.132,
        "6.18 km | 10 Signals (GEH < 1.25)",
        fontsize=5.7,
        fontweight="bold",
        color="#0c4a6e",
        ha="center",
        va="center",
    )
    card1.text(
        0.5,
        0.064,
        "NEMA TS2 / 170 / 2070 | 0 Sensors",
        fontsize=5.7,
        fontweight="bold",
        color="#0369a1",
        ha="center",
        va="center",
    )

    # =========================================================================
    # PANEL 2: Clean 3-Box Conceptual Flowchart (Zero Dense Formulas)
    # =========================================================================
    def draw_stage(ax: plt.Axes, y_bot: float, h: float, fc: str, ec: str, title_col: str, title: str, subtitle: str) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (0.040, y_bot),
                0.920,
                h,
                boxstyle="round,pad=0.0,rounding_size=0.032",
                facecolor=fc,
                edgecolor=ec,
                linewidth=1.05,
            )
        )
        ax.text(0.5, y_bot + h * 0.66, title, fontsize=5.15, fontweight="bold", color=title_col, ha="center", va="center")
        ax.text(0.5, y_bot + h * 0.28, subtitle, fontsize=5.15, color="#1e293b", ha="center", va="center")

    draw_stage(
        card2,
        y_bot=0.618,
        h=0.220,
        fc="#eff6ff",
        ec="#2563eb",
        title_col="#1e3a8a",
        title="Conservative Manifold (21 DOF)",
        subtitle="Cycle, offsets & splits conservation",
    )
    draw_stage(
        card2,
        y_bot=0.322,
        h=0.220,
        fc="#f0fdfa",
        ec="#0d9488",
        title_col="#115e59",
        title="Non-Reversible PT-DEO",
        subtitle="Delay, CO₂, Stops & Equity",
    )
    draw_stage(
        card2,
        y_bot=0.026,
        h=0.220,
        fc="#f0fdf4",
        ec="#16a34a",
        title_col="#14532d",
        title="1-s NEMA TS2 Compiler",
        subtitle="Direct hardware-ready signal plans",
    )

    for y_top, y_low in [(0.614, 0.546), (0.318, 0.250)]:
        card2.add_patch(
            FancyArrowPatch(
                (0.5, y_top),
                (0.5, y_low),
                arrowstyle="-|>,head_length=4.0,head_width=2.8",
                color="#334155",
                linewidth=1.35,
            )
        )

    # =========================================================================
    # PANEL 3: Clean 30-Seed Bar Chart + Single Prominent Bottom Highlight Strip
    # =========================================================================
    ax3 = fig.add_axes([0.742, 0.318, 0.238, 0.440], facecolor="white")
    y_idx = np.arange(len(metrics))[::-1]
    bar_h = 0.34

    delay_vals = [float(m["delay_red"]) for m in metrics]
    co2_vals = [float(m["co2_red"]) for m in metrics]

    b1 = ax3.barh(y_idx + bar_h / 2 + 0.02, delay_vals, height=bar_h, color="#1d4ed8", alpha=0.94, label="Delay")
    b2 = ax3.barh(y_idx - bar_h / 2 - 0.02, co2_vals, height=bar_h, color="#0d9488", alpha=0.94, label="CO₂")

    for rect in b1:
        w = rect.get_width()
        ax3.text(w + 1.5, rect.get_y() + rect.get_height() / 2, f"-{w:.1f}%", va="center", ha="left", fontsize=6.0, fontweight="bold", color="#1e3a8a")
    for rect in b2:
        w = rect.get_width()
        ax3.text(w + 1.5, rect.get_y() + rect.get_height() / 2, f"-{w:.1f}%", va="center", ha="left", fontsize=6.0, fontweight="bold", color="#115e59")

    ax3.set_yticks(y_idx)
    ax3.set_yticklabels([str(m["label"]) for m in metrics], fontsize=5.9, fontweight="bold", color="#0f172a")
    ax3.set_xlim(0, 82)
    ax3.set_xticks([0, 20, 40, 60])
    ax3.set_ylim(-0.55, len(metrics) - 0.45)
    ax3.set_xlabel("Reduction vs. Field (%)", fontsize=6.0, fontweight="bold", color="#1e293b", labelpad=1.5)
    ax3.xaxis.grid(True, alpha=0.25, linestyle="--", linewidth=0.5)
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.tick_params(axis="x", labelsize=5.9, pad=1.5)
    ax3.tick_params(axis="y", pad=2.0)

    ax3.legend(
        loc="lower center",
        bbox_to_anchor=(0.36, 1.03),
        ncol=2,
        frameon=False,
        fontsize=6.1,
        columnspacing=1.0,
        handlelength=1.1,
        handletextpad=0.35,
    )

    # Single prominent, zero-overflow green highlight strip inside Card 3
    card3.add_patch(
        FancyBboxPatch(
            (0.025, 0.022),
            0.950,
            0.165,
            boxstyle="round,pad=0.0,rounding_size=0.02",
            facecolor="#dcfce7",
            edgecolor="#22c55e",
            linewidth=0.75,
        )
    )
    max_col = int(round(stats["max_base_col"]))
    peak_trips = stats["high_comp_pct"]
    card3.text(
        0.5,
        0.132,
        f"0 collisions in 1.0x–1.2x (up to {max_col} in baselines)",
        fontsize=4.45,
        fontweight="bold",
        color="#14532d",
        ha="center",
        va="center",
    )
    card3.text(
        0.5,
        0.064,
        f"+{peak_trips:.1f}% peak trips  |  K = 30 seeds",
        fontsize=5.8,
        fontweight="bold",
        color="#166534",
        ha="center",
        va="center",
    )

    figs_dir = repo_root / "results" / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = figs_dir / "graphical_abstract_trc.pdf"
    png_path = figs_dir / "graphical_abstract_trc.png"
    tiff_path = figs_dir / "graphical_abstract_trc.tiff"

    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=dpi)
    plt.close(fig)

    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        rgb.save(tiff_path, compression="tiff_lzw", dpi=(dpi, dpi))
        w_px, h_px = rgb.size

    if w_px < 2400 or h_px < 1050:
        raise RuntimeError(f"Graphical abstract size {w_px}x{h_px} below TR-C minimum 2400x1050")

    print(f"Graphical Abstract exported ({w_px}x{h_px} px @ {dpi} dpi, 13.0 x 5.2 cm):")
    print(f"  PDF : {pdf_path} ({pdf_path.stat().st_size // 1024} KB)")
    print(f"  PNG : {png_path} ({png_path.stat().st_size // 1024} KB)")
    print(f"  TIFF: {tiff_path} ({tiff_path.stat().st_size // 1024} KB)")
    return {"pdf": pdf_path, "png": png_path, "tiff": tiff_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate reproducible 13 x 5.2 cm TR-C Graphical Abstract.")
    parser.add_argument("--dpi", type=int, default=600, help="Raster export DPI (default 600).")
    args = parser.parse_args()
    build_graphical_abstract(repo_root=REPO_ROOT, dpi=args.dpi)


if __name__ == "__main__":
    main()
