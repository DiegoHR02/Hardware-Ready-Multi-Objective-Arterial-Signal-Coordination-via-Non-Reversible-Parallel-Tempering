"""Network Inspector for MEX-281 Corridor Benchmark.

Reads `canek.net.xml` (`withLatestPrograms=True`), partitions all drivable edges
into disjoint trunk vs. cross-street sets (`E = E_main U E_cross`), maps SICT
anchor stations to exact directional edges, extracts and audits active corridor
TLS programs, verifies spatial separation (>= 25 m), enforces dynamic C_min, and
serializes:
  - `data/network/edge_partitions.json`
  - `data/network/tls_metadata.json`
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import sumolib

from src.signal_operator import CorridorSpec, IntersectionSpec, PhaseSpec


# =============================================================================
# Geometry & Network Helpers
# =============================================================================


def edge_heading_deg(edge: Any) -> float:
    """Return heading angle in degrees in (-180, 180] from edge start to end."""
    shape = edge.getShape()
    if len(shape) < 2:
        p0 = edge.getFromNode().getCoord()
        p1 = edge.getToNode().getCoord()
    else:
        p0, p1 = shape[0], shape[-1]
    return math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))


def is_eastbound(edge: Any) -> bool:
    """True if edge points generally West -> East (heading in [-90, 90] deg)."""
    hdg = edge_heading_deg(edge)
    return -90.0 <= hdg <= 90.0


def is_drivable_edge(edge: Any) -> bool:
    """True for normal (non-internal) edges permitting passenger cars."""
    if edge.isSpecial():
        return False
    return bool(edge.allows("passenger"))


def _point_to_segment_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    seg_len2 = dx * dx + dy * dy
    if seg_len2 <= 1e-12:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / seg_len2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def edge_distance_to_point(edge: Any, x: float, y: float) -> float:
    """Minimum Euclidean distance from point (x, y) to edge polyline."""
    shape = edge.getShape()
    if len(shape) < 2:
        p0 = edge.getFromNode().getCoord()
        p1 = edge.getToNode().getCoord()
        return _point_to_segment_dist(x, y, p0[0], p0[1], p1[0], p1[1])
    best = float("inf")
    for p0, p1 in zip(shape[:-1], shape[1:]):
        d = _point_to_segment_dist(x, y, p0[0], p0[1], p1[0], p1[1])
        if d < best:
            best = d
    return best


def find_nearest_trunk_edge(
    net: Any,
    lon: float,
    lat: float,
    eastbound: bool,
    search_radius_m: float = 150.0,
) -> tuple[Any, float]:
    """Find nearest primary/trunk drivable edge matching direction near (lon, lat)."""
    x, y = net.convertLonLat2XY(lon, lat)
    candidates: list[tuple[float, Any]] = []
    for edge in net.getEdges():
        if not is_drivable_edge(edge):
            continue
        etype = edge.getType() or ""
        if "primary" not in etype and "trunk" not in etype:
            continue
        if is_eastbound(edge) != eastbound:
            continue
        dist = edge_distance_to_point(edge, x, y)
        if dist <= search_radius_m:
            candidates.append((dist, edge))

    if not candidates:
        raise RuntimeError(
            f"No {'EB' if eastbound else 'WB'} primary/trunk edge within {search_radius_m}m "
            f"of ({lat}, {lon})"
        )
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1], candidates[0][0]


def _extend_trunk_chain(edge: Any, upstream: bool, steps: int = 3) -> list[Any]:
    """Follow primary/trunk continuation upstream or downstream for lead-in/exit."""
    chain: list[Any] = []
    curr = edge
    visited = {curr.getID()}
    eb_flag = is_eastbound(curr)
    for _ in range(steps):
        neighbors = curr.getIncoming() if upstream else curr.getOutgoing()
        cands = [
            nb
            for nb in neighbors
            if is_drivable_edge(nb)
            and nb.getID() not in visited
            and ("primary" in (nb.getType() or "") or "trunk" in (nb.getType() or ""))
            and is_eastbound(nb) == eb_flag
        ]
        if not cands:
            break
        # Prefer primary over primary_link and higher speed/lanes
        cands.sort(
            key=lambda e: (
                0 if e.getType() == "highway.primary" else 1,
                -e.getLaneNumber(),
                -e.getSpeed(),
            )
        )
        nxt = cands[0]
        visited.add(nxt.getID())
        chain.append(nxt)
        curr = nxt
    if upstream:
        chain.reverse()
    return chain


# =============================================================================
# 1. Edge Partitioning: E = E_main \sqcup E_cross & SICT Mapping
# =============================================================================


def partition_corridor_edges(
    net: Any,
    sict_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Partition all drivable edges into disjoint E_main (MEX-281 trunk) and E_cross.

    Also resolves exact directional entry/exit edges and SICT station detector edges.
    """
    stations_cfg = sict_cfg["stations"]
    ucu_cfg = stations_cfg["MEX-281-Ucu"]
    p1_cfg = stations_cfg["MEX-281-Canek-P1"]
    p2_cfg = stations_cfg["MEX-281-Canek-P2"]

    e_ucu_eb, d_ucu_eb = find_nearest_trunk_edge(net, ucu_cfg["lon"], ucu_cfg["lat"], eastbound=True)
    e_ucu_wb, d_ucu_wb = find_nearest_trunk_edge(net, ucu_cfg["lon"], ucu_cfg["lat"], eastbound=False)
    e_canek_eb, d_canek_eb = find_nearest_trunk_edge(net, p2_cfg["lon"], p2_cfg["lat"], eastbound=True)
    e_canek_wb, d_canek_wb = find_nearest_trunk_edge(net, p1_cfg["lon"], p1_cfg["lat"], eastbound=False)

    path_eb, _ = net.getShortestPath(e_ucu_eb, e_canek_eb)
    path_wb, _ = net.getShortestPath(e_canek_wb, e_ucu_wb)
    if not path_eb or not path_wb:
        raise RuntimeError("Disconnected MEX-281 trunk path between Ucu and Canek stations")

    # Extend lead-in and lead-out edges so vehicles reach cruise speed before SICT counters
    eb_lead_in = _extend_trunk_chain(e_ucu_eb, upstream=True, steps=2)
    eb_lead_out = _extend_trunk_chain(e_canek_eb, upstream=False, steps=2)
    wb_lead_in = _extend_trunk_chain(e_canek_wb, upstream=True, steps=2)
    wb_lead_out = _extend_trunk_chain(e_ucu_wb, upstream=False, steps=2)

    full_eb = eb_lead_in + list(path_eb) + eb_lead_out
    full_wb = wb_lead_in + list(path_wb) + wb_lead_out

    eb_ids = [e.getID() for e in full_eb]
    wb_ids = [e.getID() for e in full_wb]
    main_set: set[str] = set(eb_ids) | set(wb_ids)

    # Also include adjacent parallel primary/primary_link segments within 35m of trunk nodes
    trunk_coords = np.array(
        [
            e.getFromNode().getCoord()
            for e in (full_eb + full_wb)
        ]
        + [e.getToNode().getCoord() for e in (full_eb + full_wb)],
        dtype=np.float64,
    )
    for edge in net.getEdges():
        if not is_drivable_edge(edge) or edge.getID() in main_set:
            continue
        etype = edge.getType() or ""
        if "primary" not in etype:
            continue
        mid_x = 0.5 * (edge.getFromNode().getCoord()[0] + edge.getToNode().getCoord()[0])
        mid_y = 0.5 * (edge.getFromNode().getCoord()[1] + edge.getToNode().getCoord()[1])
        dists = np.hypot(trunk_coords[:, 0] - mid_x, trunk_coords[:, 1] - mid_y)
        if float(np.min(dists)) <= 35.0:
            main_set.add(edge.getID())

    all_drivable = sorted(e.getID() for e in net.getEdges() if is_drivable_edge(e))
    e_main = sorted(main_set & set(all_drivable))
    e_cross = sorted(set(all_drivable) - set(e_main))

    # Strict disjointness check
    assert set(e_main).isdisjoint(e_cross)
    assert set(e_main) | set(e_cross) == set(all_drivable)

    eb_length_m = float(sum(e.getLength() for e in path_eb))
    wb_length_m = float(sum(e.getLength() for e in path_wb))

    station_edges = {
        "MEX-281-Canek-P1": {
            "direction": str(p1_cfg["direction"]),
            "target_flow_veh_h": float(p1_cfg["target_flow_veh_h"]),
            "edges": [e_canek_wb.getID()],
            "snap_distance_m": round(float(d_canek_wb), 2),
        },
        "MEX-281-Canek-P2": {
            "direction": str(p2_cfg["direction"]),
            "target_flow_veh_h": float(p2_cfg["target_flow_veh_h"]),
            "edges": [e_canek_eb.getID()],
            "snap_distance_m": round(float(d_canek_eb), 2),
        },
        "MEX-281-Ucu": {
            "direction": str(ucu_cfg["direction"]),
            "target_flow_veh_h": float(ucu_cfg["target_flow_veh_h"]),
            "edges": [e_ucu_eb.getID(), e_ucu_wb.getID()],
            "snap_distance_m": round(float(max(d_ucu_eb, d_ucu_wb)), 2),
        },
    }

    return {
        "total_drivable_edges": len(all_drivable),
        "num_main_edges": len(e_main),
        "num_cross_edges": len(e_cross),
        "corridor_length_eb_km": round(eb_length_m / 1000.0, 3),
        "corridor_length_wb_km": round(wb_length_m / 1000.0, 3),
        "trunk_eb_path": eb_ids,
        "trunk_wb_path": wb_ids,
        "trunk_eb_entry": eb_ids[0],
        "trunk_eb_exit": eb_ids[-1],
        "trunk_wb_entry": wb_ids[0],
        "trunk_wb_exit": wb_ids[-1],
        "sict_stations": station_edges,
        "E_main": e_main,
        "E_cross": e_cross,
    }


# =============================================================================
# 2. Dynamic TLS Parsing, Arterial Phase Detection & Spatial Audit
# =============================================================================


def _tls_centroid(tls: Any) -> tuple[float, float]:
    """Compute geometric centroid (x, y) of nodes controlled by a SUMO TLS."""
    links = tls.getLinks()
    nodes = set()
    for conns in links.values():
        for conn in conns:
            nodes.add(conn[0].getEdge().getToNode())
    if not nodes:
        return (0.0, 0.0)
    xs = [n.getCoord()[0] for n in nodes]
    ys = [n.getCoord()[1] for n in nodes]
    return (float(np.mean(xs)), float(np.mean(ys)))


def _synthesize_yellow_state(green_state: str) -> str:
    return "".join("y" if ch in ("G", "g") else ch for ch in green_state)


def _synthesize_all_red_state(green_state: str) -> str:
    return "r" * len(green_state)


def _parse_tls_phases(
    tls: Any,
    e_main_set: set[str],
    g_min_arterial: int = 8,
    g_min_secondary: int = 6,
    clearance_bounds: tuple[int, int] = (3, 5),
) -> tuple[tuple[PhaseSpec, ...], int, int, tuple[int, ...]]:
    """Parse latest static SUMO TLS program into structured green+clearance PhaseSpecs.

    Returns (phases, default_cycle, default_offset, default_green_durations).
    """
    progs = tls.getPrograms()
    if not progs:
        raise ValueError(f"TLS {tls.getID()} has no signal programs")
    # Prefer default/latest program ('0' if present, else last)
    prog = progs.get("0", list(progs.values())[-1])
    raw_phases = list(prog.getPhases())
    if not raw_phases:
        raise ValueError(f"TLS {tls.getID()} program has zero phases")

    default_offset = int(round(float(getattr(prog, "_offset", 0))))

    # Group raw phases into (green_phase, yellow_phase?, all_red_phase?)
    grouped: list[dict[str, Any]] = []
    idx = 0
    while idx < len(raw_phases):
        ph = raw_phases[idx]
        st = ph.state
        has_green = ("G" in st) or ("g" in st)
        if not has_green:
            idx += 1
            continue

        green_dur = max(1, int(round(float(ph.duration))))
        y_state: str | None = None
        y_dur = 0
        r_state: str | None = None
        r_dur = 0

        nxt = idx + 1
        while nxt < len(raw_phases):
            nxt_st = raw_phases[nxt].state
            if ("G" in nxt_st) or ("g" in nxt_st):
                break
            nxt_dur = max(0, int(round(float(raw_phases[nxt].duration))))
            if "y" in nxt_st or "Y" in nxt_st:
                if y_state is None:
                    y_state = nxt_st
                    y_dur = nxt_dur
                else:
                    y_dur += nxt_dur
            else:
                if r_state is None:
                    r_state = nxt_st
                    r_dur = nxt_dur
                else:
                    r_dur += nxt_dur
            nxt += 1

        # Enforce clearance duration tau_clear = y + r in [3, 5] s
        c_min_clr, c_max_clr = clearance_bounds
        if y_dur == 0:
            y_state = _synthesize_yellow_state(st)
            y_dur = 3
        total_clr = y_dur + r_dur
        if total_clr < c_min_clr:
            r_state = r_state or _synthesize_all_red_state(st)
            r_dur += c_min_clr - total_clr
        elif total_clr > c_max_clr:
            excess = total_clr - c_max_clr
            reduce_r = min(r_dur, excess)
            r_dur -= reduce_r
            excess -= reduce_r
            if excess > 0:
                y_dur = max(3, y_dur - excess)
        if r_dur == 0:
            r_state = None
        elif r_state is None:
            r_state = _synthesize_all_red_state(st)

        grouped.append(
            {
                "green_state": st,
                "green_dur": green_dur,
                "yellow_state": y_state,
                "yellow_dur": int(y_dur),
                "all_red_state": r_state,
                "all_red_dur": int(r_dur),
            }
        )
        idx = nxt

    if len(grouped) < 2:
        raise ValueError(
            f"TLS {tls.getID()} has only {len(grouped)} green phase(s); requires P_i >= 2"
        )

    distinct_green_states = {item["green_state"] for item in grouped}
    if len(distinct_green_states) < 2:
        raise ValueError(
            f"TLS {tls.getID()} has degenerate identical green phases ({distinct_green_states})"
        )
    if all(("r" not in st and "s" not in st) for st in distinct_green_states):
        raise ValueError(
            f"TLS {tls.getID()} has non-conflicting all-green phases ({distinct_green_states})"
        )

    # Identify dominant arterial through phase automatically via tls.getLinks() x E_main
    # Weight main-to-main through links highest so protected left-turn phases remain secondary (g_min=6s).
    links = tls.getLinks()
    link_weights: dict[int, int] = {}
    eb_through_links: set[int] = set()
    wb_through_links: set[int] = set()
    min_main_lanes = 99
    for link_idx, conns in links.items():
        w = 0
        for conn in conns:
            in_edge = conn[0].getEdge()
            out_edge = conn[1].getEdge()
            in_edge_id = in_edge.getID()
            out_edge_id = out_edge.getID()
            if in_edge_id in e_main_set and out_edge_id in e_main_set:
                w += 3  # Arterial through movement (E_main -> E_main)
                min_main_lanes = min(min_main_lanes, int(in_edge.getLaneNumber()))
                if is_eastbound(in_edge):
                    eb_through_links.add(int(link_idx))
                else:
                    wb_through_links.add(int(link_idx))
            elif in_edge_id in e_main_set:
                w += 1  # Turning movement departing E_main
        if w > 0:
            link_weights[int(link_idx)] = w

    # HCM capacity guard: reject split-phased 1-lane bidirectional arterial clusters
    # where EB and WB through movements never receive green simultaneously.
    if eb_through_links and wb_through_links and min_main_lanes <= 1:
        has_concurrent = any(
            any(k < len(item["green_state"]) and item["green_state"][k] in ("G", "g") for k in eb_through_links)
            and any(k < len(item["green_state"]) and item["green_state"][k] in ("G", "g") for k in wb_through_links)
            for item in grouped
        )
        if not has_concurrent:
            raise ValueError(
                f"TLS {tls.getID()} split-phases 1-lane EB/WB arterial through movements (capacity infeasible)"
            )

    scores: list[int] = []
    for item in grouped:
        st = item["green_state"]
        score = 0
        for link_idx, lw in link_weights.items():
            if link_idx < len(st):
                ch = st[link_idx]
                if ch == "G":
                    score += 2 * lw
                elif ch == "g":
                    score += lw
        scores.append(score)

    best_idx = int(np.argmax(scores)) if scores and max(scores) > 0 else -1
    phase_specs: list[PhaseSpec] = []
    default_greens: list[int] = []
    for p_idx, item in enumerate(grouped):
        is_art = bool(p_idx == best_idx)
        g_min = int(g_min_arterial if is_art else g_min_secondary)
        phase_specs.append(
            PhaseSpec(
                index=p_idx,
                green_state=item["green_state"],
                g_min=g_min,
                is_arterial=is_art,
                yellow_state=item["yellow_state"],
                yellow_duration=item["yellow_dur"],
                all_red_state=item["all_red_state"],
                all_red_duration=item["all_red_dur"],
            )
        )
        default_greens.append(max(g_min, int(item["green_dur"])))

    default_cycle = int(sum(int(round(float(ph.duration))) for ph in raw_phases))
    return tuple(phase_specs), default_cycle, default_offset, tuple(default_greens)


def inspect_network(
    net_path: str | Path,
    cfg: Mapping[str, Any],
    allowed_tls_ids: Sequence[str] | None = None,
    save_artifacts: bool = True,
    repo_root: str | Path | None = None,
) -> tuple[CorridorSpec, dict[str, Any], dict[str, Any]]:
    """Inspect compiled `canek.net.xml`, audit TLS geometry, and produce metadata.

    Returns
    -------
    (corridor_spec, edge_partitions, audit_report)
    """
    net = sumolib.net.readNet(str(net_path), withLatestPrograms=True)
    partitions = partition_corridor_edges(net, cfg["sict"])
    e_main_set = set(partitions["E_main"])

    sig_cfg = cfg["signal_operator"]
    net_cfg = cfg["network"]
    g_min_art = int(sig_cfg["g_min_arterial_s"])
    g_min_sec = int(sig_cfg["g_min_secondary_s"])
    clr_bounds = (int(sig_cfg["clearance_bounds_s"][0]), int(sig_cfg["clearance_bounds_s"][1]))
    min_sep_m = float(net_cfg["min_tls_separation_m"])

    # Corridor West -> East projection axis (Ucu -> Canek-P1)
    ucu_xy = net.convertLonLat2XY(
        cfg["sict"]["stations"]["MEX-281-Ucu"]["lon"],
        cfg["sict"]["stations"]["MEX-281-Ucu"]["lat"],
    )
    canek_xy = net.convertLonLat2XY(
        cfg["sict"]["stations"]["MEX-281-Canek-P1"]["lon"],
        cfg["sict"]["stations"]["MEX-281-Canek-P1"]["lat"],
    )
    axis_vec = np.array([canek_xy[0] - ucu_xy[0], canek_xy[1] - ucu_xy[1]], dtype=np.float64)
    axis_norm = float(np.linalg.norm(axis_vec))
    axis_unit = axis_vec / max(axis_norm, 1e-9)

    allowed_set = set(allowed_tls_ids) if allowed_tls_ids is not None else None
    raw_intersections: list[tuple[float, IntersectionSpec]] = []
    skipped_tls: list[dict[str, Any]] = []

    for tls in net.getTrafficLights():
        tls_id = tls.getID()
        if allowed_set is not None and tls_id not in allowed_set:
            skipped_tls.append({"tls_id": tls_id, "reason": "not_in_allowed_set"})
            continue

        links = tls.getLinks()
        in_edges = {conn[0].getEdge().getID() for conns in links.values() for conn in conns}
        touches_main = bool(in_edges & e_main_set)
        if not touches_main:
            skipped_tls.append({"tls_id": tls_id, "reason": "off_corridor_no_main_edge"})
            continue

        try:
            phases, def_cycle, def_offset, def_greens = _parse_tls_phases(
                tls,
                e_main_set=e_main_set,
                g_min_arterial=g_min_art,
                g_min_secondary=g_min_sec,
                clearance_bounds=clr_bounds,
            )
        except ValueError as exc:
            skipped_tls.append({"tls_id": tls_id, "reason": str(exc)})
            continue

        cx, cy = _tls_centroid(tls)
        proj_s = float(np.dot(np.array([cx - ucu_xy[0], cy - ucu_xy[1]]), axis_unit))
        raw_intersections.append(
            (
                proj_s,
                IntersectionSpec(
                    tls_id=tls_id,
                    order_index=0,  # assigned after West->East sort
                    x=cx,
                    y=cy,
                    phases=phases,
                    default_cycle=def_cycle,
                    default_offset=def_offset,
                    default_green_durations=def_greens,
                ),
            )
        )

    if not raw_intersections:
        raise RuntimeError("No valid corridor TLS found along MEX-281")

    # Sort strictly West -> East along the corridor axis
    raw_intersections.sort(key=lambda item: item[0])
    ordered_inters = tuple(
        IntersectionSpec(
            tls_id=inter.tls_id,
            order_index=idx,
            x=inter.x,
            y=inter.y,
            phases=inter.phases,
            default_cycle=inter.default_cycle,
            default_offset=inter.default_offset,
            default_green_durations=inter.default_green_durations,
        )
        for idx, (_, inter) in enumerate(raw_intersections)
    )

    # Spatial separation audit: strictly forbid unjoined twin TLS < 25 m
    min_pair_dist = float("inf")
    close_pairs: list[dict[str, Any]] = []
    for i in range(len(ordered_inters)):
        for j in range(i + 1, len(ordered_inters)):
            d = math.hypot(
                ordered_inters[i].x - ordered_inters[j].x,
                ordered_inters[i].y - ordered_inters[j].y,
            )
            if d < min_pair_dist:
                min_pair_dist = d
            if d < min_sep_m:
                close_pairs.append(
                    {
                        "tls_a": ordered_inters[i].tls_id,
                        "tls_b": ordered_inters[j].tls_id,
                        "distance_m": round(d, 2),
                    }
                )

    spec = CorridorSpec(
        intersections=ordered_inters,
        c_min_floor=int(sig_cfg["c_min_floor_s"]),
        c_min_margin=int(sig_cfg["c_min_margin_s"]),
        c_max=int(sig_cfg["c_max_s"]),
    )

    # Adjacent spacings along West->East sequence
    spacings_m = [
        round(
            math.hypot(
                ordered_inters[i + 1].x - ordered_inters[i].x,
                ordered_inters[i + 1].y - ordered_inters[i].y,
            ),
            1,
        )
        for i in range(len(ordered_inters) - 1)
    ]

    audit_report = {
        "num_active_tls": spec.num_intersections,
        "c_min_computed_s": spec.c_min,
        "c_max_s": spec.c_max,
        "min_pairwise_tls_distance_m": round(min_pair_dist, 2) if math.isfinite(min_pair_dist) else None,
        "close_tls_pairs_below_threshold": close_pairs,
        "spatial_audit_passed": len(close_pairs) == 0,
        "adjacent_spacings_m": spacings_m,
        "skipped_tls": skipped_tls,
    }

    if save_artifacts:
        root = Path(repo_root) if repo_root is not None else Path(net_path).resolve().parents[2]
        tls_meta_path = root / net_cfg["tls_metadata_file"]
        edge_part_path = root / net_cfg["edge_partitions_file"]
        spec.to_json(tls_meta_path)
        edge_part_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = edge_part_path.with_suffix(".json.tmp")
        with tmp_p.open("w", encoding="utf-8") as fh:
            json.dump(partitions, fh, indent=2)
        os.replace(tmp_p, edge_part_path)

    return spec, partitions, audit_report
