"""Unit tests for src/sumo_evaluator.py Hamiltonian, guardrails, and XML parsing."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.sumo_evaluator import (
    GuardrailParams,
    HamiltonianWeights,
    ReferenceBaseline,
    SeedMetrics,
    _parse_edgedata_partitioned,
    compute_hamiltonian,
    parse_sumo_version,
)


def _dummy_metrics(
    seed: int = 101,
    d_net: float = 10000.0,
    e_net: float = 500.0,
    e_cross: float = 100.0,
    w_net: float = 2000.0,
    tp: int = 0,
    col: int = 0,
    ins: int = 3500,
) -> SeedMetrics:
    return SeedMetrics(
        seed=seed,
        time_loss_net_s=d_net,
        time_loss_main_s=0.8 * d_net,
        time_loss_cross_s=0.2 * d_net,
        co2_net_kg=e_net,
        co2_main_kg=e_net - e_cross,
        co2_cross_kg=e_cross,
        fuel_net_kg=e_net / 3.14,
        fuel_main_kg=(e_net - e_cross) / 3.14,
        fuel_cross_kg=e_cross / 3.14,
        waiting_net_s=w_net,
        waiting_main_s=0.7 * w_net,
        waiting_cross_s=0.3 * w_net,
        speed_net_mps=10.0,
        speed_main_mps=11.0,
        speed_cross_mps=7.0,
        delta_teleports=tp,
        delta_collisions=col,
        delta_inserted=ins,
        inserted_total=ins + 850,
        running_end=400,
        waiting_end=0,
        wall_time_s=1.0,
    )


def test_parse_sumo_version() -> None:
    assert parse_sumo_version("1.29.0.1") == (1, 29, 0)
    assert parse_sumo_version("1.28.0") >= (1, 28, 0)
    assert parse_sumo_version("1.27.2") < (1, 28, 0)


def test_hamiltonian_normalization_at_reference_equals_one() -> None:
    m0 = _dummy_metrics()
    ref = ReferenceBaseline.from_seed_metrics([m0])
    guard = GuardrailParams(lambda_tp=10.0, lambda_col=5.0, lambda_ins=20.0, lambda_cross=15.0, kappa_cross=1.12)
    for w_d, w_e, w_w in ((1.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.4, 0.4, 0.2)):
        res = compute_hamiltonian([m0], ref, HamiltonianWeights(w_d, w_e, w_w), guard)
        assert res.objective_core == pytest.approx(1.0)
        assert res.guardrail_penalty == pytest.approx(0.0)
        assert res.hamiltonian == pytest.approx(1.0)


def test_hamiltonian_guardrails_penalize_tp_col_ins_and_cross_asphyxiation() -> None:
    ref = ReferenceBaseline(D0=10000.0, E0=500.0, W0=2000.0, E_cross0=100.0, N_ins0=3500.0)
    guard = GuardrailParams(lambda_tp=10.0, lambda_col=5.0, lambda_ins=20.0, lambda_cross=15.0, kappa_cross=1.12)
    weights = HamiltonianWeights(0.5, 0.5, 0.0)

    # Cross-street CO2 = 1.32 * E_cross0 -> excess = 0.20 -> 15 * 0.04 = 0.60
    # Insertion = 3150 -> shortfall = 0.10 -> 20 * 0.01 = 0.20
    # Teleports = 35 -> 10 * (35 / 3150)
    # Collisions = 2 -> 5 * 2 = 10.0
    bad = _dummy_metrics(d_net=9000.0, e_net=450.0, e_cross=132.0, tp=35, col=2, ins=3150)
    res = compute_hamiltonian([bad], ref, weights, guard)

    assert res.objective_core == pytest.approx(0.90)
    assert res.guardrail_breakdown["cross"] == pytest.approx(15.0 * (0.20 ** 2))
    assert res.guardrail_breakdown["ins"] == pytest.approx(20.0 * (0.10 ** 2))
    assert res.guardrail_breakdown["tp"] == pytest.approx(10.0 * (35.0 / 3150.0))
    assert res.guardrail_breakdown["col"] == pytest.approx(10.0)
    assert res.hamiltonian == pytest.approx(res.objective_core + res.guardrail_penalty)


def test_edgedata_partitioning_and_mg_to_kg_conversion(tmp_path: Path) -> None:
    xml_path = tmp_path / "ed.xml"
    xml_path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<meandata>\n"
        '  <interval begin="900.0" end="4500.0" id="obs">\n'
        '    <edge id="main_1" sampledSeconds="100.0" speed="12.0" timeLoss="40.0" waitingTime="5.0" CO2_abs="2000000.0" fuel_abs="600000.0"/>\n'
        '    <edge id="cross_1" sampledSeconds="50.0" speed="6.0" timeLoss="25.0" waitingTime="15.0" CO2_abs="500000.0" fuel_abs="150000.0"/>\n'
        "  </interval>\n"
        "</meandata>\n",
        encoding="utf-8",
    )
    agg = _parse_edgedata_partitioned(xml_path, e_main_set={"main_1"})
    assert agg["time_loss_main_s"] == pytest.approx(40.0)
    assert agg["time_loss_cross_s"] == pytest.approx(25.0)
    assert agg["time_loss_net_s"] == pytest.approx(65.0)
    assert agg["co2_main_kg"] == pytest.approx(2.0)
    assert agg["co2_cross_kg"] == pytest.approx(0.5)
    assert agg["co2_net_kg"] == pytest.approx(2.5)
    assert agg["fuel_main_kg"] == pytest.approx(0.6)
    assert agg["fuel_cross_kg"] == pytest.approx(0.15)
    assert agg["fuel_net_kg"] == pytest.approx(0.75)
    assert agg["speed_net_mps"] == pytest.approx((100.0 * 12.0 + 50.0 * 6.0) / 150.0)
