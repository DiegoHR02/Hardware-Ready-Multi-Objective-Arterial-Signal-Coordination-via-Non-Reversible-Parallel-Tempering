"""Unit tests for src/evaluate_30seeds.py (FCD streaming parser, tables, and 300 dpi figures)."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluate_30seeds import (
    compute_statistical_summary,
    generate_trc_figures,
    parse_fcd_stream,
    write_trc_latex_table,
)


def test_parse_fcd_stream_exact_stops_ttc_pet_and_mbrf(tmp_path: Path) -> None:
    """Synthetic 5-second FCD trajectory with exact analytically known stops, TTC, PET, MBRF."""
    fcd_xml = tmp_path / "synthetic_fcd.xml"
    # Vehicle v_light (main_e) decelerates to a complete stop at t=901, stays stopped at 902, resumes at 903.
    # Vehicle v_heavy (main_e) follows v_light with leaderGap=6m, speed=10, leaderSpeed=2 -> TTC=6/8=0.75s < 1.5s at t=901 & 902 (1 distinct episode, 2 conflict-seconds!).
    # Vehicle v_light crosses junction cell (100,100) on internal lane :j1_0 at t=900 and exits at t=901;
    # Vehicle v_cross (from cross_e) enters same cell (100.5, 100.5) on :j1_1 at t=902 -> PET = 902 - 901 = 1.0s < 1.5s -> 1 PET conflict!
    fcd_xml.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<fcd-export>\n"
        '  <timestep time="900.00">\n'
        '    <vehicle id="v_light" type="ligero" lane="main_e_0" x="95.0" y="100.0" speed="8.0" acceleration="-2.0" leaderID="" leaderSpeed="-1" leaderGap="-1"/>\n'
        '    <vehicle id="v_heavy" type="pesado" lane="main_e_0" x="70.0" y="100.0" speed="10.0" acceleration="0.0" leaderID="v_light" leaderSpeed="8.0" leaderGap="20.0"/>\n'
        '    <vehicle id="v_cross" type="ligero" lane="cross_e_0" x="100.5" y="90.0" speed="5.0" acceleration="0.0" leaderID="" leaderSpeed="-1" leaderGap="-1"/>\n'
        "  </timestep>\n"
        '  <timestep time="901.00">\n'
        '    <vehicle id="v_light" type="ligero" lane=":j1_0" x="100.2" y="100.2" speed="0.0" acceleration="-4.0" leaderID="" leaderSpeed="-1" leaderGap="-1"/>\n'
        '    <vehicle id="v_heavy" type="pesado" lane="main_e_0" x="80.0" y="100.0" speed="10.0" acceleration="-2.0" leaderID="v_light" leaderSpeed="2.0" leaderGap="6.0"/>\n'
        '    <vehicle id="v_cross" type="ligero" lane="cross_e_0" x="100.5" y="95.0" speed="5.0" acceleration="0.0" leaderID="" leaderSpeed="-1" leaderGap="-1"/>\n'
        "  </timestep>\n"
        '  <timestep time="902.00">\n'
        '    <vehicle id="v_light" type="ligero" lane="main_e_0" x="108.0" y="100.0" speed="0.05" acceleration="0.0" leaderID="" leaderSpeed="-1" leaderGap="-1"/>\n'
        '    <vehicle id="v_heavy" type="pesado" lane="main_e_0" x="88.0" y="100.0" speed="9.0" acceleration="-2.0" leaderID="v_light" leaderSpeed="1.0" leaderGap="8.0"/>\n'
        '    <vehicle id="v_cross" type="ligero" lane=":j1_1" x="100.5" y="100.5" speed="6.0" acceleration="0.0" leaderID="" leaderSpeed="-1" leaderGap="-1"/>\n'
        "  </timestep>\n"
        '  <timestep time="903.00">\n'
        '    <vehicle id="v_light" type="ligero" lane="main_e_0" x="115.0" y="100.0" speed="4.0" acceleration="2.0" leaderID="" leaderSpeed="-1" leaderGap="-1"/>\n'
        '    <vehicle id="v_heavy" type="pesado" lane="main_e_0" x="94.0" y="100.0" speed="4.0" acceleration="0.0" leaderID="v_light" leaderSpeed="4.0" leaderGap="15.0"/>\n'
        '    <vehicle id="v_cross" type="ligero" lane="cross_e_0" x="100.5" y="110.0" speed="6.0" acceleration="0.0" leaderID="" leaderSpeed="-1" leaderGap="-1"/>\n'
        "  </timestep>\n"
        "</fcd-export>\n",
        encoding="utf-8",
    )

    gz_path = tmp_path / "archive.csv.gz"
    res = parse_fcd_stream(
        fcd_xml,
        e_main_set={"main_e"},
        ttc_threshold_s=1.5,
        pet_threshold_s=1.5,
        export_csv_gz_path=gz_path,
    )

    # Hysteresis ensures v_light's 2 stopped frames (0.0 -> 0.05) count as exactly 1 complete stop
    assert res.stops_total == 1
    assert res.stops_main == 1
    assert res.stops_cross == 0
    assert res.stops_light == 1
    assert res.stops_heavy == 0

    # TTC < 1.5s at t=901 (0.75s) and t=902 (1.0s) for same pair => 1 conflict episode, 2 conflict-seconds
    assert res.ttc_conflicts == 1
    assert res.ttc_conflict_seconds == 2

    # PET = 902 - 901 = 1.0s < 1.5s on cell (33, 33) between v_light (main_e) and v_cross (cross_e)
    assert res.pet_conflicts == 1

    assert res.mbrf_mean > 0.0
    assert res.heavy_inertial_asymmetry > 1.0
    assert res.fcd_records == 12
    assert gz_path.exists()
    with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
        lines = fh.readlines()
    assert len(lines) == 13  # header + 12 records


def test_tables_and_300dpi_figures_generation(tmp_path: Path) -> None:
    rng = np.random.default_rng(88)
    rows = []
    for seed in range(1001, 1011):
        base = rng.normal(450000, 10000)
        for ctrl, mult in [
            ("Field", 1.0),
            ("Webster-Coordinated", 0.88),
            ("PT-DEO-D050_E050", 0.76),
        ]:
            rows.append(
                {
                    "seed": seed,
                    "controller": ctrl,
                    "time_loss_net_s": base * mult,
                    "time_loss_main_s": 0.8 * base * mult,
                    "time_loss_cross_s": 0.2 * base * mult,
                    "co2_net_kg": 4400.0 * (0.5 + 0.5 * mult),
                    "co2_main_kg": 3900.0 * (0.5 + 0.5 * mult),
                    "co2_cross_kg": 500.0 * (0.95 + 0.05 * mult),
                    "fuel_net_kg": 1400.0 * (0.5 + 0.5 * mult),
                    "waiting_net_s": 200000.0 * mult,
                    "speed_net_mps": 10.0 / mult,
                    "stops_total": int(5000 * mult),
                    "stops_heavy": int(450 * mult),
                    "ttc_conflicts": int(120 * mult),
                    "pet_conflicts": int(35 * mult),
                    "mbrf_mean": 14.0 / mult,
                    "heavy_inertial_asymmetry": 4.2,
                    "delta_teleports": 0,
                    "delta_collisions": 0,
                }
            )
    df = pd.DataFrame(rows)
    sum_df, _ = compute_statistical_summary(df)
    tex_path = write_trc_latex_table(
        sum_df,
        tmp_path / "table_test.tex",
        caption="Test TR-C table",
        label="tab:test",
    )
    assert tex_path.exists()
    content = tex_path.read_text(encoding="utf-8")
    assert r"\toprule" in content and r"Friedman" in content

    figs = generate_trc_figures(df, tmp_path / "figs", df_idm=df, dpi=300)
    assert len(figs) == 4
    assert all(p.exists() and p.stat().st_size > 10_000 for p in figs)


def test_reporting_ordering_distinct_palette_and_dual_significance() -> None:
    """Verify TR-C reporting helper invariants: deduplicated ordering, distinct colors, valid LaTeX superscripts."""
    from src.reporting import (
        BASELINE_ORDER,
        CONTROLLER_COLORS,
        PT_BASE_ORDER,
        _dual_sig_tex,
        editorial_name,
        order_controllers,
    )

    # Deduplicated grouped order across high/low transfer controllers
    raw_high = [
        "PT-DEO-pareto_D050_E050(high)",
        "Max-Pressure",
        "PT-DEO-pareto_D000_E100(1.0x-xfer)",
        "Field",
        "PT-DEO-pareto_D050_E050(1.0x-xfer)",
        "Webster-Coordinated",
    ]
    ordered, n_base = order_controllers(raw_high)
    assert len(ordered) == len(raw_high) == len(set(ordered))
    assert n_base == 3
    assert ordered[:3] == ["Field", "Webster-Coordinated", "Max-Pressure"]
    assert ordered[-1] == "PT-DEO-pareto_D050_E050(high)"

    # All 11 base controllers must have strictly distinct colors (no Field/Actuated collision)
    all_base = list(BASELINE_ORDER) + list(PT_BASE_ORDER)
    base_colors = [CONTROLLER_COLORS[c] for c in all_base]
    assert len(base_colors) == len(set(base_colors)) == 11
    assert editorial_name("PT-DEO-ablation_D040_E040_W020") == "PT-DEO (D40/E40/W20)"

    # Valid single-superscript dual Wilcoxon-Holm markers
    assert _dual_sig_tex(1e-6, 1e-5, "PT-DEO-pareto_D000_E100") == r"$^{***\dagger\dagger\dagger}$"
    assert _dual_sig_tex(1e-6, 1e-5, "Field") == r"$^{\dagger\dagger\dagger}$"
    assert _dual_sig_tex(1e-6, 1e-5, "Webster-Coordinated") == r"$^{***}$"
    assert _dual_sig_tex(0.4, 0.8, "PT-DEO-pareto_D100_E000") == ""
