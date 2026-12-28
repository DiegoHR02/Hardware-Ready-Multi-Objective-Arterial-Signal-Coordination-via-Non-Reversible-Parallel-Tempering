"""Scenario Builder for MEX-281 Corridor Benchmark.

Implements Section 3.1 and Section 3.2:
1. Extracts the real MEX-281 corridor from OpenStreetMap (Overpass raw XML with
   OSMnx polygon geometry and automatic fallback), preserving real road geometry,
   refs, and signal tags.
2. Runs a 2-pass `netconvert` compilation:
   - Pass 1 (`canek_raw.net.xml`): standard OSM import with `--geometry.remove`,
     `--roundabouts.guess`, `--ramps.guess`, `--junctions.join`, `--tls.guess`,
     `--tls.guess-signals`, `--tls.join`, `--tls.default-type static`.
   - Spatial intersection selection along MEX-281 (fixing the prototype's
     unfiltered `candidatos[:20]` bug): selects only real arterial crossings on
     E_main with genuine navigable cross-street approaches, groups divided
     carriageway pairs so they join cleanly, enforces minimum spacing, and
     removes peripheral off-corridor zero-flow TLS.
   - Pass 2 (`canek.net.xml`): freezes the clean, immutable SUMO network with
     exact static TLS programs (`--tls.yellow.time 3 --tls.allred.time 1`).
3. Generates stochastic, reproducible heterogeneous demand (`ligero`/`pesado`)
   across the FULL `[0, 4500] s` horizon (never truncated at `3600 s`) with:
   - Continuous trunk arrivals calibrated to SICT Datos Viales (`1773 veh/h`
     base across `0.7x`, `1.0x`, `1.2x` and `8%` / `15%` heavy-vehicle share),
   - Explicit competitive cross-street demand across every active TLS,
   - 100% route compilation & validation via `duarouter` producing explicit
     `<vehicle><route edges="..."/></vehicle>` files compatible with
     `tlsCycleAdaptation.py` and `tlsCoordinator.py` (with `<vType>` decoupled
     so `vtypes_krauss.add.xml` and `vtypes_idm.add.xml` swap cleanly).
4. Verifies macroscopic GEH against SICT (`sumolib.statistics.geh`: `< 5` per
   station, `< 4` global) and non-zero traffic across every active TLS using
   `libsumo` with ballistic integration on `[900, 4500] s`.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import multiprocessing as mp
import os
import subprocess
import tempfile
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Mapping, Sequence

import geopandas as gpd
import numpy as np
import requests
import sumo
import sumolib
from shapely.geometry import LineString

from src.diagnostics import compute_geh, evaluate_geh_report
from src.network_inspector import (
    inspect_network,
    is_drivable_edge,
    partition_corridor_edges,
)
from src.signal_operator import CorridorSpec, SignalState, realize_plan


OVERPASS_ENDPOINTS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)


def sumo_binary(name: str) -> str:
    """Resolve an executable inside the installed `eclipse-sumo` package."""
    candidate = Path(sumo.SUMO_HOME) / "bin" / name
    if candidate.exists():
        return str(candidate)
    return str(sumolib.checkBinary(name))


# =============================================================================
# 1. Corridor OSM Extraction & 2-Pass netconvert Compilation
# =============================================================================


def build_corridor_polygon(cfg: Mapping[str, Any]) -> Any:
    """Build a simplified WGS84 corridor polygon buffering MEX-281 (~6.4 km)."""
    stations = cfg["sict"]["stations"]
    p_ucu = (float(stations["MEX-281-Ucu"]["lon"]), float(stations["MEX-281-Ucu"]["lat"]))
    p_p2 = (float(stations["MEX-281-Canek-P2"]["lon"]), float(stations["MEX-281-Canek-P2"]["lat"]))
    p_p1 = (float(stations["MEX-281-Canek-P1"]["lon"]), float(stations["MEX-281-Canek-P1"]["lat"]))

    # Extend ~350 m beyond both SICT endpoints for clean entry/exit lead-ins
    dx = p_p1[0] - p_ucu[0]
    dy = p_p1[1] - p_ucu[1]
    west_ext = (p_ucu[0] - 0.05 * dx, p_ucu[1] - 0.05 * dy)
    east_ext = (p_p1[0] + 0.09 * dx, p_p1[1] + 0.09 * dy)

    line = LineString([west_ext, p_ucu, p_p2, p_p1, east_ext])
    buffer_m = float(cfg["network"].get("corridor_buffer_m", 420.0))
    gdf = gpd.GeoDataFrame(geometry=[line], crs="EPSG:4326").to_crs(epsg=32616)
    poly_wgs84 = gdf.buffer(buffer_m, quad_segs=2).to_crs(epsg=4326).geometry.iloc[0]
    return poly_wgs84


def fetch_corridor_osm(
    cfg: Mapping[str, Any],
    osm_path: Path,
    force: bool = False,
) -> Path:
    """Download raw OSM XML for the MEX-281 corridor (with mirror retry & OSMnx fallback)."""
    osm_path.parent.mkdir(parents=True, exist_ok=True)
    if osm_path.exists() and osm_path.stat().st_size > 10_000 and not force:
        return osm_path

    poly_wgs84 = build_corridor_polygon(cfg)
    coords_str = " ".join(f"{lat:.6f} {lon:.6f}" for lon, lat in poly_wgs84.exterior.coords)
    ql = (
        "[out:xml][timeout:60];\n"
        "(\n"
        '  way["highway"~"^(trunk|trunk_link|primary|primary_link|secondary|secondary_link|'
        f'tertiary|tertiary_link|unclassified|residential)$"](poly:"{coords_str}");\n'
        ");\n"
        "(._;>;);\n"
        "out body;\n"
    )

    headers = {"User-Agent": "mex281_benchmark/0.1 (scientific research; TR-C)"}
    last_err: Exception | None = None
    for endpoint in OVERPASS_ENDPOINTS:
        for _attempt in range(2):
            try:
                resp = requests.post(endpoint, data={"data": ql}, headers=headers, timeout=60)
                if resp.status_code == 200 and b"<osm" in resp.content[:512]:
                    tmp = osm_path.with_suffix(".osm.tmp")
                    tmp.write_bytes(resp.content)
                    os.replace(tmp, osm_path)
                    return osm_path
            except Exception as exc:
                last_err = exc

    # Fallback via OSMnx XML writer
    import osmnx as ox

    ox.settings.all_oneway = True
    graph = ox.graph_from_polygon(poly_wgs84, network_type="drive", simplify=False)
    ox.io.save_graph_xml(graph, filepath=str(osm_path))
    if not osm_path.exists():
        raise RuntimeError(f"Failed to acquire OSM corridor data: {last_err}")
    return osm_path


def _find_cross_street_od_for_node(
    net: Any,
    node: Any,
    e_main_set: set[str],
    min_approach_len_m: float = 25.0,
) -> list[tuple[str, str]]:
    """Find navigable cross-street OD edge pairs crossing/entering a trunk node."""
    inc_cross = [
        e
        for e in node.getIncoming()
        if is_drivable_edge(e) and e.getID() not in e_main_set and e.getLength() >= min_approach_len_m
    ]
    out_all = [e for e in node.getOutgoing() if is_drivable_edge(e)]
    out_cross = [e for e in out_all if e.getID() not in e_main_set and e.getLength() >= min_approach_len_m]

    pairs: list[tuple[str, str]] = []
    # Prefer true cross-street through movements (cross -> cross)
    for e_in in inc_cross:
        # Walk 1 edge upstream if possible so vehicles have buffer room before stop line
        origin = e_in
        up_cands = [
            u
            for u in e_in.getIncoming()
            if is_drivable_edge(u) and u.getID() not in e_main_set and u.getID() != e_in.getID()
        ]
        if up_cands:
            up_cands.sort(key=lambda e: -e.getLength())
            origin = up_cands[0]

        for e_out in out_cross:
            if e_out.getToNode().getID() == e_in.getFromNode().getID():
                continue  # skip immediate U-turn
            path, _ = net.getShortestPath(origin, e_out)
            if path and len(path) >= 2:
                pairs.append((origin.getID(), e_out.getID()))

    # If T-junction (no opposite cross exit), allow cross -> trunk exit (short turn)
    if not pairs:
        for e_in in inc_cross:
            for e_out in out_all:
                if e_out.getToNode().getID() == e_in.getFromNode().getID():
                    continue
                path, _ = net.getShortestPath(e_in, e_out)
                if path and len(path) >= 2:
                    pairs.append((e_in.getID(), e_out.getID()))
    return pairs


def _select_corridor_signal_junctions(
    raw_net_path: Path,
    cfg: Mapping[str, Any],
) -> tuple[list[str], list[str]]:
    """Select well-spaced major arterial intersections strictly along MEX-281.

    Fixes the prototype bug (`candidatos[:20]` without spatial filtering):
    - Restricts strictly to junctions on the E_main EB/WB trunk paths between
      MEX-281-Ucu and MEX-281-Canek-P1/P2.
    - Requires genuine navigable cross-street incoming approaches.
    - Groups divided-carriageway twin nodes (< 60 m) into a single cluster so
      `--tls.join` unifies them into one TLS (zero twin TLS < 25 m).
    - Enforces minimum inter-intersection spacing along the arterial axis.
    - Returns `(tls_set_node_ids, tls_unset_node_ids)`.
    """
    net = sumolib.net.readNet(str(raw_net_path), withLatestPrograms=True)
    partitions = partition_corridor_edges(net, cfg["sict"])
    e_main_set = set(partitions["E_main"])

    # Corridor axis Ucu -> Canek-P1
    ucu_xy = net.convertLonLat2XY(
        cfg["sict"]["stations"]["MEX-281-Ucu"]["lon"],
        cfg["sict"]["stations"]["MEX-281-Ucu"]["lat"],
    )
    canek_xy = net.convertLonLat2XY(
        cfg["sict"]["stations"]["MEX-281-Canek-P1"]["lon"],
        cfg["sict"]["stations"]["MEX-281-Canek-P1"]["lat"],
    )
    axis_vec = np.array([canek_xy[0] - ucu_xy[0], canek_xy[1] - ucu_xy[1]], dtype=np.float64)
    corridor_span = float(np.linalg.norm(axis_vec))
    axis_unit = axis_vec / max(corridor_span, 1e-9)

    # Collect nodes on EB/WB trunk paths strictly inside the corridor span
    trunk_nodes: dict[str, Any] = {}
    for eid in partitions["trunk_eb_path"] + partitions["trunk_wb_path"]:
        edge = net.getEdge(eid)
        for node in (edge.getFromNode(), edge.getToNode()):
            trunk_nodes[node.getID()] = node

    # Score every trunk node that has genuine cross-street traffic potential
    candidates: list[dict[str, Any]] = []
    for nid, node in trunk_nodes.items():
        x, y = node.getCoord()
        proj_s = float(np.dot(np.array([x - ucu_xy[0], y - ucu_xy[1]]), axis_unit))
        # Stay inside [150 m, corridor_span - 150 m] so SICT stations sit on free trunk links
        if proj_s < 150.0 or proj_s > (corridor_span - 150.0):
            continue

        inc_main = [e for e in node.getIncoming() if is_drivable_edge(e) and e.getID() in e_main_set]
        inc_cross = [e for e in node.getIncoming() if is_drivable_edge(e) and e.getID() not in e_main_set]
        out_all = [e for e in node.getOutgoing() if is_drivable_edge(e)]
        out_main = [e for e in out_all if e.getID() in e_main_set]
        if not inc_main or not inc_cross:
            continue
        # Reject pure freeway on-ramp merges (only 1 outgoing edge) and micro-stub exits (< 10 m)
        if len(out_all) < 2:
            continue
        if any(e.getLength() < 10.0 for e in inc_main + out_main):
            continue

        cross_ods = _find_cross_street_od_for_node(net, node, e_main_set)
        if not cross_ods:
            continue

        # Hierarchy priority score: secondary > tertiary > 4-way residential
        cross_types = {e.getType() or "" for e in inc_cross}
        priority = 1.0
        if any("secondary" in t for t in cross_types):
            priority += 4.0
        elif any("tertiary" in t for t in cross_types):
            priority += 2.5
        if len(inc_cross) >= 2:
            priority += 2.0  # Full 4-way crossing
        if len(inc_main) >= 2:
            priority += 1.5  # Bidirectional single-body junction
        priority += 0.2 * min(len(cross_ods), 6)

        candidates.append(
            {
                "node_id": nid,
                "x": float(x),
                "y": float(y),
                "proj_s": proj_s,
                "priority": priority,
                "num_inc_cross": len(inc_cross),
            }
        )

    if not candidates:
        raise RuntimeError("No signalizable arterial intersections found along MEX-281")

    # Group divided-carriageway twin nodes within 60 m into unified candidate clusters
    candidates.sort(key=lambda c: c["proj_s"])
    clusters: list[dict[str, Any]] = []
    for cand in candidates:
        placed = False
        for cl in clusters:
            if math.hypot(cand["x"] - cl["x"], cand["y"] - cl["y"]) <= 60.0:
                cl["node_ids"].append(cand["node_id"])
                cl["priority"] = max(cl["priority"], cand["priority"]) + 0.5
                cl["x"] = float(np.mean([cl["x"], cand["x"]]))
                cl["y"] = float(np.mean([cl["y"], cand["y"]]))
                cl["proj_s"] = float(np.mean([cl["proj_s"], cand["proj_s"]]))
                placed = True
                break
        if not placed:
            clusters.append(
                {
                    "node_ids": [cand["node_id"]],
                    "x": cand["x"],
                    "y": cand["y"],
                    "proj_s": cand["proj_s"],
                    "priority": cand["priority"],
                }
            )

    # Greedy priority selection with strict minimum corridor spacing
    min_spacing_m = float(cfg["network"].get("cluster_spacing_m", 320.0))
    max_tls = int(cfg["network"].get("max_corridor_tls", 12))
    clusters_by_prio = sorted(clusters, key=lambda c: (-c["priority"], c["proj_s"]))

    selected_clusters: list[dict[str, Any]] = []
    for cl in clusters_by_prio:
        if len(selected_clusters) >= max_tls:
            break
        if all(
            math.hypot(cl["x"] - sel["x"], cl["y"] - sel["y"]) >= min_spacing_m
            for sel in selected_clusters
        ):
            selected_clusters.append(cl)

    selected_clusters.sort(key=lambda c: c["proj_s"])
    tls_set_ids = [nid for cl in selected_clusters for nid in cl["node_ids"]]
    tls_set_lookup = set(tls_set_ids)

    # Unset any peripheral / off-corridor TLS guessed during Pass 1
    tls_unset_ids: list[str] = []
    for tls in net.getTrafficLights():
        tid = tls.getID()
        if tid not in tls_set_lookup:
            tls_unset_ids.append(tid)

    return tls_set_ids, tls_unset_ids


def compile_corridor_network(
    cfg: Mapping[str, Any],
    repo_root: Path,
    force: bool = False,
) -> tuple[Path, CorridorSpec, dict[str, Any], dict[str, Any]]:
    """Build immutable `data/network/canek.net.xml`, `tls_metadata.json`, `edge_partitions.json`."""
    net_cfg = cfg["network"]
    osm_path = repo_root / net_cfg["raw_osm_file"]
    raw_net_path = repo_root / net_cfg["raw_net_file"]
    final_net_path = repo_root / net_cfg["net_file"]

    fetch_corridor_osm(cfg, osm_path, force=force)
    netconvert = sumo_binary("netconvert")
    base_opts = [str(opt) for opt in net_cfg["netconvert_options"]]

    # Pass 1: Compile raw authentic OSM corridor network (exact real-world OSM lane counts)
    if force or not raw_net_path.exists():
        raw_net_path.parent.mkdir(parents=True, exist_ok=True)
        cmd_pass1 = [
            netconvert,
            "--osm-files",
            str(osm_path),
            "-o",
            str(raw_net_path),
            *base_opts,
            "--no-turnarounds",
            "true",
            "--no-warnings",
            "true",
        ]
        subprocess.run(cmd_pass1, check=True, stdout=subprocess.DEVNULL)

    # Select clean corridor intersections (no twin <25m, no peripheral zero-flow)
    tls_set_ids, _ = _select_corridor_signal_junctions(raw_net_path, cfg)

    def _run_pass2(node_ids: Sequence[str], extra_tll_file: Path | None = None) -> None:
        cmd_pass2 = [
            netconvert,
            "--sumo-net-file",
            str(raw_net_path),
            "-o",
            str(final_net_path),
            "--tls.discard-loaded",
            "true",
            "--tls.join",
            "--tls.join-dist",
            "65",
            "--tls.default-type",
            "static",
            "--tls.left-green.time",
            "0",
            "--tls.yellow.time",
            "3",
            "--tls.allred.time",
            "1",
            "--no-turnarounds",
            "true",
            "--no-warnings",
            "true",
        ]
        if node_ids:
            cmd_pass2 += ["--tls.set", ",".join(node_ids)]
        if extra_tll_file is not None:
            cmd_pass2 += ["--tllogic-files", str(extra_tll_file)]
        subprocess.run(cmd_pass2, check=True, stdout=subprocess.DEVNULL)

    # Pass 2: Compile clean corridor TLS, prune any degenerate non-conflicting merges,
    # and initialize Field/Default (programID="0", C=90s, offset=0) with realistic
    # arterial-dominant municipal splits (~76% surplus to MEX-281 trunk, ~24% cross-streets).
    built_fresh = force or not final_net_path.exists()
    if built_fresh:
        _run_pass2(tls_set_ids)

    spec, partitions, audit = inspect_network(
        final_net_path,
        cfg=cfg,
        save_artifacts=True,
        repo_root=repo_root,
    )

    if built_fresh:
        if audit["skipped_tls"]:
            bad_ids = {entry["tls_id"] for entry in audit["skipped_tls"]}
            net_tmp = sumolib.net.readNet(str(final_net_path), withLatestPrograms=True)
            bad_node_ids: set[str] = set(bad_ids)
            for tls in net_tmp.getTrafficLights():
                if tls.getID() in bad_ids:
                    for conns in tls.getLinks().values():
                        for conn in conns:
                            bad_node_ids.add(conn[0].getEdge().getToNode().getID())
            filtered_set_ids = [nid for nid in tls_set_ids if nid not in bad_node_ids]
            if len(filtered_set_ids) < len(tls_set_ids):
                tls_set_ids = filtered_set_ids
                _run_pass2(tls_set_ids)
                spec, partitions, audit = inspect_network(
                    final_net_path,
                    cfg=cfg,
                    save_artifacts=True,
                    repo_root=repo_root,
                )

        # Build realistic uncoordinated Field/Default plan (C=90s, offset=0, arterial-dominant splits)
        field_splits: list[np.ndarray] = []
        for inter in spec.intersections:
            art_indices = [p.index for p in inter.phases if p.is_arterial]
            sec_indices = [p.index for p in inter.phases if not p.is_arterial]
            w = np.zeros(inter.num_phases, dtype=np.float64)
            if art_indices and sec_indices:
                # 82% of assignable surplus to MEX-281 arterial through phase; 18% split across minor phases
                for idx in art_indices:
                    w[idx] = 0.82 / len(art_indices)
                for idx in sec_indices:
                    w[idx] = 0.18 / len(sec_indices)
            else:
                w[:] = 1.0 / inter.num_phases
            field_splits.append(w)

        field_state = SignalState(
            cycle=90.0,
            phi_tilde=np.zeros(spec.num_intersections, dtype=np.float64),
            splits=field_splits,
        )
        field_plan = realize_plan(field_state, spec)
        tmp_tll = final_net_path.with_name(f".field_default_{uuid.uuid4().hex}.tll.xml")
        tmp_net_out = final_net_path.with_name(f".canek_field_{uuid.uuid4().hex}.net.xml")
        try:
            field_plan.write_additional_xml(tmp_tll, program_id="0")
            subprocess.run(
                [
                    netconvert,
                    "--sumo-net-file",
                    str(final_net_path),
                    "--tllogic-files",
                    str(tmp_tll),
                    "-o",
                    str(tmp_net_out),
                    "--no-warnings",
                    "true",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            os.replace(tmp_net_out, final_net_path)
        finally:
            tmp_tll.unlink(missing_ok=True)
            tmp_net_out.unlink(missing_ok=True)

        # Re-inspect final immutable canek.net.xml so tls_metadata.json reflects Field/Default exactly
        spec, partitions, audit = inspect_network(
            final_net_path,
            cfg=cfg,
            save_artifacts=True,
            repo_root=repo_root,
        )
    if not audit["spatial_audit_passed"]:
        raise RuntimeError(
            f"Spatial TLS audit FAILED (pairs < 25m): {audit['close_tls_pairs_below_threshold']}"
        )

    return final_net_path, spec, partitions, audit


# =============================================================================
# 2. Demand Generation (Full [0, 4500] s + Cross-Street) & 100% duarouter Check
# =============================================================================


def _discover_tls_cross_ods(
    net: Any,
    spec: CorridorSpec,
    partitions: Mapping[str, Any],
) -> dict[str, list[tuple[str, str]]]:
    """For every active TLS, discover navigable cross-street OD pairs."""
    e_main_set = set(partitions["E_main"])
    tls_map = {tls.getID(): tls for tls in net.getTrafficLights()}
    result: dict[str, list[tuple[str, str]]] = {}

    for inter in spec.intersections:
        tls = tls_map[inter.tls_id]
        links = tls.getLinks()
        nodes = {conn[0].getEdge().getToNode() for conns in links.values() for conn in conns}
        pairs: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for node in nodes:
            for orig, dest in _find_cross_street_od_for_node(net, node, e_main_set, min_approach_len_m=15.0):
                if (orig, dest) not in seen:
                    seen.add((orig, dest))
                    pairs.append((orig, dest))
        if not pairs:
            # Fallback: use any incoming non-main edge controlled by the TLS -> any reachable outgoing edge
            inc_cross = sorted(
                {
                    conn[0].getEdge().getID()
                    for conns in links.values()
                    for conn in conns
                    if conn[0].getEdge().getID() not in e_main_set and is_drivable_edge(conn[0].getEdge())
                }
            )
            out_all = sorted(
                {
                    conn[1].getEdge().getID()
                    for conns in links.values()
                    for conn in conns
                    if is_drivable_edge(conn[1].getEdge())
                }
            )
            for orig in inc_cross:
                for dest in out_all:
                    if orig == dest:
                        continue
                    path, _ = net.getShortestPath(net.getEdge(orig), net.getEdge(dest))
                    if path and len(path) >= 2:
                        pairs.append((orig, dest))
        if not pairs:
            raise RuntimeError(
                f"Active TLS {inter.tls_id} has zero navigable cross-street OD pairs!"
            )
        result[inter.tls_id] = pairs

    return result


def _sample_poisson_times(
    rate_veh_h: float,
    horizon_s: float,
    rng: np.random.Generator,
) -> list[float]:
    """Sample homogeneous Poisson arrival times across [0, horizon_s)."""
    if rate_veh_h <= 0.0:
        return []
    mean_headway = 3600.0 / float(rate_veh_h)
    times: list[float] = []
    t = float(rng.exponential(mean_headway))
    while t < horizon_s:
        times.append(t)
        t += float(rng.exponential(mean_headway))
    return times


def _strip_vtypes_from_route_file(rou_path: Path) -> int:
    """Remove embedded <vType> elements so Krauss/IDM vTypes swap cleanly via --additional-files.

    Returns total number of compiled <vehicle> elements.
    """
    tree = ET.parse(rou_path)
    root = tree.getroot()
    for vt in list(root.findall("vType")):
        root.remove(vt)
    vehicles = root.findall("vehicle")
    tmp = rou_path.with_suffix(".rou.xml.tmp")
    tree.write(tmp, encoding="utf-8", xml_declaration=True)
    os.replace(tmp, rou_path)
    return len(vehicles)


def generate_single_route_file(args: dict[str, Any]) -> dict[str, Any]:
    """Worker-safe generator compiling one seeded `.rou.xml` over [0, 4500] s via duarouter."""
    net_path = Path(args["net_path"])
    vtypes_path = Path(args["vtypes_path"])
    out_rou_path = Path(args["out_rou_path"])
    seed = int(args["seed"])
    scale = float(args["scale"])
    heavy_share = float(args["heavy_share"])
    horizon_s = float(args["horizon_s"])
    eb_rate_base = float(args["eb_rate_base"])
    wb_rate_base = float(args["wb_rate_base"])
    cross_rate_per_tls = float(args["cross_rate_per_tls"])
    eb_od = tuple(args["eb_od"])
    wb_od = tuple(args["wb_od"])
    tls_cross_ods: dict[str, list[tuple[str, str]]] = args["tls_cross_ods"]
    force = bool(args.get("force", False))

    if out_rou_path.exists() and not force:
        tree = ET.parse(out_rou_path)
        n_veh = len(tree.getroot().findall("vehicle"))
        return {
            "route_file": str(out_rou_path),
            "seed": seed,
            "scale": scale,
            "heavy_share": heavy_share,
            "n_trips": n_veh,
            "n_compiled": n_veh,
            "success_rate": 1.0,
            "cached": True,
        }

    rng = np.random.default_rng(seed * 10007 + int(round(scale * 100)) * 31 + int(round(heavy_share * 1000)))
    trips: list[tuple[float, str, str, str, str]] = []

    # 1. Eastbound trunk stream (Ucu -> Canek)
    for idx, t in enumerate(_sample_poisson_times(eb_rate_base * scale, horizon_s, rng)):
        vtype = "pesado" if float(rng.random()) < heavy_share else "ligero"
        trips.append((t, f"eb_{seed}_{idx}", vtype, eb_od[0], eb_od[1]))

    # 2. Westbound trunk stream (Canek -> Ucu)
    for idx, t in enumerate(_sample_poisson_times(wb_rate_base * scale, horizon_s, rng)):
        vtype = "pesado" if float(rng.random()) < heavy_share else "ligero"
        trips.append((t, f"wb_{seed}_{idx}", vtype, wb_od[0], wb_od[1]))

    # 3. Competitive cross-street demand at every active TLS
    for tls_idx, (tls_id, od_list) in enumerate(sorted(tls_cross_ods.items())):
        n_ods = len(od_list)
        for idx, t in enumerate(_sample_poisson_times(cross_rate_per_tls * scale, horizon_s, rng)):
            od_from, od_to = od_list[int(rng.integers(0, n_ods))]
            vtype = "pesado" if float(rng.random()) < heavy_share else "ligero"
            trips.append((t, f"cr_{tls_idx}_{seed}_{idx}", vtype, od_from, od_to))

    trips.sort(key=lambda item: (item[0], item[1]))

    out_rou_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/dev/shm/mex281_benchmark") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_trips = tmp_dir / f"trips_{os.getpid()}_{uuid.uuid4().hex}.trips.xml"
    tmp_rou = tmp_dir / f"routes_{os.getpid()}_{uuid.uuid4().hex}.rou.xml"
    tmp_alt = tmp_dir / f"routes_{os.getpid()}_{uuid.uuid4().hex}.rou.alt.xml"

    try:
        root = ET.Element("routes")
        for depart, vid, vtype, e_from, e_to in trips:
            ET.SubElement(
                root,
                "trip",
                attrib={
                    "id": vid,
                    "type": vtype,
                    "depart": f"{depart:.2f}",
                    "departLane": "best",
                    "departSpeed": "max",
                    "from": e_from,
                    "to": e_to,
                },
            )
        ET.ElementTree(root).write(tmp_trips, encoding="utf-8", xml_declaration=True)

        duarouter = sumo_binary("duarouter")
        cmd = [
            duarouter,
            "--net-file",
            str(net_path),
            "--route-files",
            str(tmp_trips),
            "--additional-files",
            str(vtypes_path),
            "--output-file",
            str(tmp_rou),
            "--alternatives-output",
            str(tmp_alt),
            "--seed",
            str(seed),
            "--ignore-errors",
            "false",
            "--no-warnings",
            "true",
            "--no-step-log",
            "true",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        n_compiled = _strip_vtypes_from_route_file(tmp_rou)
        if n_compiled != len(trips):
            raise RuntimeError(
                f"duarouter dropped trips for seed={seed}: compiled={n_compiled} != trips={len(trips)}"
            )
        # Copy atomically from /dev/shm to destination filesystem
        dst_tmp = out_rou_path.with_suffix(".rou.xml.tmp")
        dst_tmp.write_bytes(tmp_rou.read_bytes())
        os.replace(dst_tmp, out_rou_path)
    finally:
        for p in (tmp_trips, tmp_rou, tmp_alt):
            p.unlink(missing_ok=True)

    return {
        "route_file": str(out_rou_path),
        "seed": seed,
        "scale": scale,
        "heavy_share": heavy_share,
        "n_trips": len(trips),
        "n_compiled": n_compiled,
        "success_rate": float(n_compiled / max(1, len(trips))),
        "cached": False,
    }


def route_file_path(
    repo_root: Path,
    regime_name: str,
    seed: int,
    heavy_share: float = 0.08,
) -> Path:
    heavy_tag = f"hv{int(round(heavy_share * 100)):02d}"
    return repo_root / "data" / "demand" / f"{regime_name}_{heavy_tag}" / f"mex281_s{seed}.rou.xml"


def generate_all_demand_scenarios(
    cfg: Mapping[str, Any],
    repo_root: Path,
    net_path: Path,
    spec: CorridorSpec,
    partitions: Mapping[str, Any],
    max_workers: int = 8,
    force: bool = False,
) -> dict[str, Any]:
    """Generate and 100%-validate all calibration, train, test, and heavy-sensitivity routes."""
    net = sumolib.net.readNet(str(net_path), withLatestPrograms=True)
    tls_cross_ods = _discover_tls_cross_ods(net, spec, partitions)

    vtypes_path = repo_root / cfg["demand"]["vtypes_krauss"]
    horizon_s = float(cfg["demand"]["horizon_s"])
    sict_stations = cfg["sict"]["stations"]
    eb_rate_base = float(sict_stations["MEX-281-Canek-P2"]["target_flow_veh_h"])
    wb_rate_base = float(sict_stations["MEX-281-Canek-P1"]["target_flow_veh_h"])
    cross_rate_per_tls = float(cfg["demand"]["cross_street_flow_per_tls_veh_h"])
    heavy_base = float(cfg["sict"]["heavy_share_base"])
    eb_od = (partitions["trunk_eb_entry"], partitions["trunk_eb_exit"])
    wb_od = (partitions["trunk_wb_entry"], partitions["trunk_wb_exit"])

    jobs: list[dict[str, Any]] = []

    def _add_job(regime_name: str, scale: float, seed: int, heavy_share: float) -> None:
        jobs.append(
            {
                "net_path": str(net_path),
                "vtypes_path": str(vtypes_path),
                "out_rou_path": str(route_file_path(repo_root, regime_name, seed, heavy_share)),
                "seed": int(seed),
                "scale": float(scale),
                "heavy_share": float(heavy_share),
                "horizon_s": horizon_s,
                "eb_rate_base": eb_rate_base,
                "wb_rate_base": wb_rate_base,
                "cross_rate_per_tls": cross_rate_per_tls,
                "eb_od": eb_od,
                "wb_od": wb_od,
                "tls_cross_ods": tls_cross_ods,
                "force": force,
            }
        )

    # Calibration seeds at base 1.0x (8% heavy)
    for seed in cfg["seeds"]["calibration"]:
        _add_job("base", 1.0, seed, heavy_base)

    # Train and test seeds across all 3 demand regimes (0.7x, 1.0x, 1.2x) at 8% heavy
    all_eval_seeds = list(cfg["seeds"]["train"]) + list(cfg["seeds"]["test"])
    for regime_name, scale in cfg["demand"]["regimes"].items():
        for seed in all_eval_seeds:
            _add_job(str(regime_name), float(scale), seed, heavy_base)

    # Heavy-vehicle sensitivity (15% heavy) at 1.0x on test seeds
    for heavy_alt in cfg["sict"]["heavy_share_sensitivity"]:
        if not math.isclose(float(heavy_alt), heavy_base, abs_tol=1e-6):
            for seed in cfg["seeds"]["test"]:
                _add_job("base", 1.0, seed, float(heavy_alt))

    ctx = mp.get_context("spawn")
    n_workers = max(1, min(max_workers, os.cpu_count() or 1, len(jobs)))
    results: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
        for res in pool.map(generate_single_route_file, jobs):
            results.append(res)

    total_trips = sum(r["n_trips"] for r in results)
    total_compiled = sum(r["n_compiled"] for r in results)
    return {
        "num_route_files": len(results),
        "total_trips": int(total_trips),
        "total_compiled": int(total_compiled),
        "duarouter_validation_rate": float(total_compiled / max(1, total_trips)),
        "tls_cross_od_counts": {k: len(v) for k, v in tls_cross_ods.items()},
    }


# =============================================================================
# 3. Macroscopic GEH & Active-TLS Flow Audit in libsumo
# =============================================================================


def _run_calibration_seed_worker(args: dict[str, Any]) -> dict[str, Any]:
    """Run one ballistic libsumo simulation [0, 4500] s and extract [900, 4500] s flows."""
    import libsumo

    net_path = str(args["net_path"])
    rou_path = str(args["rou_path"])
    vtypes_path = str(args["vtypes_path"])
    seed = int(args["seed"])
    horizon_s = int(args["horizon_s"])
    eval_begin = int(args["eval_begin_s"])
    eval_end = int(args["eval_end_s"])
    shm_dir = Path(args["shm_dir"])
    shm_dir.mkdir(parents=True, exist_ok=True)

    uid = f"cal_{os.getpid()}_{uuid.uuid4().hex}"
    edgedata_def = shm_dir / f"{uid}_def.add.xml"
    edgedata_out = shm_dir / f"{uid}_out.xml"

    try:
        edgedata_def.write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            "<additional>\n"
            f'    <edgeData id="cal_flow" begin="{eval_begin}" end="{eval_end}" '
            f'file="{edgedata_out}" excludeEmpty="true"/>\n'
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
            f"{vtypes_path},{edgedata_def}",
            "--begin",
            "0",
            "--end",
            str(horizon_s),
            "--step-length",
            "1.0",
            "--step-method.ballistic",
            "true",
            "--collision.action",
            "warn",
            "--collision.check-junctions",
            "true",
            "--time-to-teleport",
            "-1",
            "--seed",
            str(seed),
            "--no-step-log",
            "true",
            "--no-warnings",
            "true",
        ]
        libsumo.start(cmd)
        try:
            libsumo.simulation.step(float(horizon_s))
        finally:
            libsumo.close()

        edge_entered: dict[str, float] = {}
        tree = ET.parse(edgedata_out)
        for interval in tree.getroot().findall("interval"):
            for e_elem in interval.findall("edge"):
                eid = e_elem.attrib["id"]
                entered = float(e_elem.attrib.get("entered", 0.0))
                departed = float(e_elem.attrib.get("departed", 0.0))
                edge_entered[eid] = edge_entered.get(eid, 0.0) + entered + departed
        return {"seed": seed, "edge_flows": edge_entered}
    finally:
        edgedata_def.unlink(missing_ok=True)
        edgedata_out.unlink(missing_ok=True)


def run_geh_and_tls_flow_audit(
    cfg: Mapping[str, Any],
    repo_root: Path,
    net_path: Path,
    spec: CorridorSpec,
    partitions: Mapping[str, Any],
    max_workers: int = 5,
) -> dict[str, Any]:
    """Simulate calibration seeds on [900, 4500] s and verify GEH & non-zero TLS flows."""
    cal_seeds = [int(s) for s in cfg["seeds"]["calibration"]]
    heavy_base = float(cfg["sict"]["heavy_share_base"])
    vtypes_path = repo_root / cfg["demand"]["vtypes_krauss"]
    sim_cfg = cfg["simulation"]

    jobs = [
        {
            "net_path": str(net_path),
            "rou_path": str(route_file_path(repo_root, "base", seed, heavy_base)),
            "vtypes_path": str(vtypes_path),
            "seed": seed,
            "horizon_s": int(sim_cfg["horizon_s"]),
            "eval_begin_s": int(sim_cfg["eval_begin_s"]),
            "eval_end_s": int(sim_cfg["eval_end_s"]),
            "shm_dir": str(sim_cfg["shm_dir"]),
        }
        for seed in cal_seeds
    ]

    ctx = mp.get_context("spawn")
    n_workers = max(1, min(max_workers, len(jobs)))
    seed_outputs: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
        for out in pool.map(_run_calibration_seed_worker, jobs):
            seed_outputs.append(out)

    # Aggregate mean hourly flow per edge across calibration seeds (T_eval = 3600 s => 1 hour!)
    eval_hours = (float(sim_cfg["eval_end_s"]) - float(sim_cfg["eval_begin_s"])) / 3600.0
    all_eids: set[str] = set()
    for out in seed_outputs:
        all_eids.update(out["edge_flows"].keys())

    mean_edge_flow = {
        eid: float(np.mean([out["edge_flows"].get(eid, 0.0) for out in seed_outputs])) / eval_hours
        for eid in all_eids
    }

    # Evaluate GEH at all 3 SICT stations (cross-checking sumolib.statistics.geh)
    station_flows: dict[str, tuple[float, float]] = {}
    sumolib_geh_check: dict[str, float] = {}
    for st_name, st_info in partitions["sict_stations"].items():
        modeled = sum(mean_edge_flow.get(eid, 0.0) for eid in st_info["edges"])
        observed = float(st_info["target_flow_veh_h"])
        station_flows[st_name] = (modeled, observed)
        sumolib_geh_check[st_name] = float(sumolib.statistics.geh(modeled, observed))

    geh_cfg = cfg["sict"]["geh_thresholds"]
    geh_report = evaluate_geh_report(
        station_flows,
        station_max=float(geh_cfg["station_max"]),
        global_max=float(geh_cfg["global_max"]),
    )
    geh_report["sumolib_geh_verification"] = sumolib_geh_check
    for st_name, g_sumolib in sumolib_geh_check.items():
        assert math.isclose(
            g_sumolib, geh_report["stations"][st_name]["geh"], rel_tol=1e-9, abs_tol=1e-9
        )

    # Audit every active TLS for non-zero trunk AND cross-street traffic flow
    net = sumolib.net.readNet(str(net_path), withLatestPrograms=True)
    tls_map = {tls.getID(): tls for tls in net.getTrafficLights()}
    e_main_set = set(partitions["E_main"])
    min_flow = float(cfg["network"].get("min_tls_eval_flow_veh_h", 50.0))

    tls_flow_audit: list[dict[str, Any]] = []
    all_tls_nonzero = True
    for inter in spec.intersections:
        tls = tls_map[inter.tls_id]
        in_edges = {conn[0].getEdge().getID() for conns in tls.getLinks().values() for conn in conns}
        main_flow = sum(mean_edge_flow.get(eid, 0.0) for eid in in_edges if eid in e_main_set)
        cross_flow = sum(mean_edge_flow.get(eid, 0.0) for eid in in_edges if eid not in e_main_set)
        total_flow = main_flow + cross_flow
        passed = bool(main_flow >= min_flow and cross_flow > 0.0)
        if not passed:
            all_tls_nonzero = False
        tls_flow_audit.append(
            {
                "order_index": inter.order_index,
                "tls_id": inter.tls_id,
                "num_phases": inter.num_phases,
                "lost_time_s": inter.lost_time,
                "main_inflow_veh_h": round(main_flow, 1),
                "cross_inflow_veh_h": round(cross_flow, 1),
                "total_inflow_veh_h": round(total_flow, 1),
                "passed": passed,
            }
        )

    return {
        "calibration_seeds": cal_seeds,
        "eval_window_s": [int(sim_cfg["eval_begin_s"]), int(sim_cfg["eval_end_s"])],
        "geh": geh_report,
        "tls_flow_audit": tls_flow_audit,
        "all_tls_nonzero_flow": all_tls_nonzero,
    }
