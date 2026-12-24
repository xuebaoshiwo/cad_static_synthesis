"""4-Gate Multi-Host Operator Verification Oracle for TopoOp-CAD."""
from __future__ import annotations

import ast
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from concurrent.futures.process import BrokenProcessPool
from functools import lru_cache
import math
import multiprocessing as mp
from pathlib import Path
import random
import re
import threading
import traceback
from typing import Any

import cadquery as cq
import numpy as np

from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.ElSLib import ElSLib
from OCP.GeomAbs import GeomAbs_Plane
from OCP.gp import gp_Pnt, gp_Pnt2d
from OCP.TopAbs import TopAbs_IN

from compobrep.descriptors import (
    compute_oh48_max_iou_matrix,
    extract_code_descriptors,
    voxelize_32,
)
from compobrep.witness import (
    ExecResult,
    audit_cadquery_noop,
    exec_cadquery_isolated,
    test_parametric_editability,
)

from .compiler import (
    _eval_sym_hints,
    _geometric_delta_ok,
    _port_qualifier,
    assemble_code,
    check_hygiene,
    filter_edge_ports_for_op,
    filter_planar_ports_for_op,
    fuse_l0_and_l1,
    normalize_program_r100,
    rename_emission_symbols,
)
from .ports import extract_live_ports
from .protocol import (
    L0Emission,
    LoadedOperator,
    OpEmission,
    PlanarPort,
    load_operator_module,
)


# --------------------------------------------------------------------------- Canonical L0 Test Fixtures

def _fix_l0_stadium(rng: random.Random, scale_hint: float = 40.0) -> L0Emission:
    w = round(scale_hint * rng.uniform(0.75, 1.05), 2)
    l = round(w * rng.uniform(1.55, 2.15), 2)
    return L0Emission(
        kind="profile_2d",
        op_id="fix_l0_stadium",
        prefix="stad",
        linear_params={"stad_l": l, "stad_w": w},
        wire_expr=".slot2D(stad_l, stad_w)",
        bbox_2d=(l, w),
    )


def _fix_l0_chamfer_poly(rng: random.Random, scale_hint: float = 40.0) -> L0Emission:
    hx = round(scale_hint * rng.uniform(0.85, 1.15), 2)
    hy = round(scale_hint * rng.uniform(0.65, 0.95), 2)
    ch = round(min(hx, hy) * rng.uniform(0.22, 0.36), 2)
    return L0Emission(
        kind="profile_2d",
        op_id="fix_l0_chamfer_poly",
        prefix="poly",
        linear_params={"poly_hx": hx, "poly_hy": hy, "poly_ch": ch},
        wire_expr=(
            ".moveTo(-poly_hx + poly_ch, -poly_hy)"
            ".lineTo(poly_hx - poly_ch, -poly_hy)"
            ".lineTo(poly_hx, -poly_hy + poly_ch)"
            ".lineTo(poly_hx, poly_hy - poly_ch)"
            ".lineTo(poly_hx - poly_ch, poly_hy)"
            ".lineTo(-poly_hx + poly_ch, poly_hy)"
            ".lineTo(-poly_hx, poly_hy - poly_ch)"
            ".lineTo(-poly_hx, -poly_hy + poly_ch)"
            ".close()"
        ),
        bbox_2d=(2.0 * hx, 2.0 * hy),
    )


def _fix_l0_lobed_spline(rng: random.Random, scale_hint: float = 40.0) -> L0Emission:
    base_r = round(scale_hint * rng.uniform(0.80, 1.05), 2)
    lobe_amp = round(base_r * rng.uniform(0.10, 0.18), 2)
    n_lobes = rng.choice([3, 4, 5])
    return L0Emission(
        kind="profile_2d",
        op_id="fix_l0_lobed_spline",
        prefix="lobe",
        linear_params={"lobe_r": base_r, "lobe_amp": lobe_amp},
        aux_params={"lobe_cnt": n_lobes},
        setup_stmts=[
            "lobe_pts = []",
            "for i in range(24):",
            "    ang = 2 * math.pi * i / 24",
            "    rr = lobe_r + lobe_amp * math.cos(lobe_cnt * ang)",
            "    lobe_pts.append((rr * math.cos(ang), rr * math.sin(ang)))",
        ],
        wire_expr=".spline(lobe_pts, periodic=True).close()",
        bbox_2d=(2.0 * (base_r + lobe_amp), 2.0 * (base_r + lobe_amp)),
        uses_math=True,
    )


def _fix_l0_elbow_path(rng: random.Random, scale_hint: float = 80.0) -> L0Emission:
    leg_z = round(scale_hint * rng.uniform(0.42, 0.58), 2)
    bend_r = round(scale_hint * rng.uniform(0.32, 0.44), 2)
    return L0Emission(
        kind="path_3d",
        op_id="fix_l0_elbow_path",
        prefix="elb",
        linear_params={"elb_leg": leg_z, "elb_r": bend_r},
        path_var="elb_path",
        path_stmts=[
            'elb_path = cq.Workplane("XZ").moveTo(0, 0).lineTo(0, elb_leg).tangentArcPoint((elb_r, elb_leg + elb_r))',
        ],
        start_plane="XY",
        start_origin=(0.0, 0.0, 0.0),
        max_section_r=round(0.45 * bend_r, 2),
    )


def _fix_l0_sbend_path(rng: random.Random, scale_hint: float = 85.0) -> L0Emission:
    span_z = round(scale_hint * rng.uniform(0.85, 1.10), 2)
    shift_x = round(span_z * rng.uniform(0.26, 0.40), 2)
    return L0Emission(
        kind="path_3d",
        op_id="fix_l0_sbend_path",
        prefix="sbend",
        linear_params={"sbend_h": span_z, "sbend_dx": shift_x},
        path_var="sbend_path",
        path_stmts=[
            "sbend_pts = [(0, 0), (0, sbend_h * 0.25), (sbend_dx * 0.5, sbend_h * 0.5), (sbend_dx, sbend_h * 0.75), (sbend_dx, sbend_h)]",
            'sbend_path = cq.Workplane("XZ").spline(sbend_pts)',
        ],
        start_plane="XY",
        start_origin=(0.0, 0.0, 0.0),
        max_section_r=round(0.22 * span_z, 2),
    )


CANONICAL_L0_PROFILES = (
    ("fix_l0_stadium", _fix_l0_stadium),
    ("fix_l0_chamfer_poly", _fix_l0_chamfer_poly),
    ("fix_l0_lobed_spline", _fix_l0_lobed_spline),
)

CANONICAL_L0_PATHS = (
    ("fix_l0_elbow_path", _fix_l0_elbow_path),
    ("fix_l0_sbend_path", _fix_l0_sbend_path),
)


# --------------------------------------------------------------------------- 5 Canonical Diverse Host Bodies

_HOST_SPECS: tuple[dict[str, Any], ...] = (
    {
        "host_id": "host_thin_plate",
        "description": "Thin rectangular mounting plate",
        "linear_params": {"plate_l": 140.0, "plate_w": 88.0, "plate_t": 9.0},
        "aux_params": {},
        "derived_exprs": [],
        "stmts": [
            'result = cq.Workplane("XY").box(plate_l, plate_w, plate_t)',
        ],
        "sym_hints": {"depth": "plate_t"},
    },
    {
        "host_id": "host_cyl_hub",
        "description": "Stepped cylindrical drum hub",
        "linear_params": {"hub_r": 42.0, "hub_h": 44.0, "collar_r": 28.0, "collar_h": 18.0},
        "aux_params": {},
        "derived_exprs": [],
        "stmts": [
            'result = cq.Workplane("XY").circle(hub_r).extrude(hub_h)',
            'result = result.faces(">Z").workplane().circle(collar_r).extrude(collar_h)',
        ],
        "sym_hints": {"radius": "hub_r"},
    },
    {
        "host_id": "host_stepped_block",
        "description": "Asymmetric stepped machined block",
        "linear_params": {"blk_l": 110.0, "blk_w": 78.0, "base_h": 24.0, "step_l": 52.0, "step_h": 26.0},
        "aux_params": {},
        "derived_exprs": [("step_x", "(blk_l - step_l) / 2")],
        "stmts": [
            'result = cq.Workplane("XY").box(blk_l, blk_w, base_h)',
            'step_blk = cq.Workplane("XY").workplane(offset=base_h / 2).center(-step_x, 0).box(step_l, blk_w, step_h, centered=(True, True, False))',
            "result = result.union(step_blk)",
        ],
        "sym_hints": {"depth": "base_h"},
    },
    {
        "host_id": "host_lofted_duct",
        "description": "Freeform lofted tapered asymmetric duct body",
        "linear_params": {"bot_rx": 44.0, "bot_ry": 34.0, "top_rx": 28.0, "top_ry": 22.0, "duct_h": 68.0, "lean_x": 14.0},
        "aux_params": {},
        "derived_exprs": [],
        "stmts": [
            'result = cq.Workplane("XY").ellipse(bot_rx, bot_ry).workplane(offset=duct_h).center(lean_x, 0).ellipse(top_rx, top_ry).loft(ruled=False)',
        ],
        "sym_hints": {"height": "duct_h"},
    },
    {
        "host_id": "host_tall_housing",
        "description": "Tall machined housing block with side mounting lug",
        "linear_params": {"hs_l": 74.0, "hs_w": 62.0, "hs_h": 92.0, "lug_l": 18.0, "lug_w": 34.0, "lug_h": 22.0},
        "aux_params": {},
        "derived_exprs": [("lug_x", "hs_l / 2 + lug_l * 0.35")],
        "stmts": [
            'result = cq.Workplane("XY").box(hs_l, hs_w, hs_h, centered=(True, True, False))',
            'side_lug = cq.Workplane("XY").center(lug_x, 0).box(lug_l, lug_w, lug_h, centered=(True, True, False))',
            "result = result.union(side_lug)",
        ],
        "sym_hints": {"height": "hs_h"},
    },
)


@lru_cache(maxsize=1)
def get_canonical_hosts() -> tuple[dict[str, Any], ...]:
    """Build and cache the 5 canonical diverse host fixtures with live verified PortBundles."""
    built: list[dict[str, Any]] = []
    for spec in _HOST_SPECS:
        code = assemble_code(
            spec["linear_params"],
            spec["aux_params"],
            spec["derived_exprs"],
            spec["stmts"],
            precision=2,
        )
        res = exec_cadquery_isolated(code, timeout=15.0, keep_shape=True)
        if not res.valid or res.shape is None:
            raise RuntimeError(f"Canonical host {spec['host_id']} failed OCC build: {res.error}")
        sym_vals = _eval_sym_hints(
            spec["linear_params"], spec["aux_params"], spec["derived_exprs"], spec["sym_hints"]
        )
        ports = extract_live_ports(res.shape, sym_hints=spec["sym_hints"], sym_values=sym_vals)
        used_names = (
            set(spec["linear_params"].keys())
            | set(spec["aux_params"].keys())
            | {lhs for lhs, _ in spec["derived_exprs"]}
            | {"step_blk", "side_lug"}
        )
        built.append({
            **spec,
            "code": code,
            "exec_result": res,
            "ports": ports,
            "used_names": used_names,
        })
    return tuple(built)


# --------------------------------------------------------------------------- Novelty Helpers

def _extract_profile_silhouette_2d(solid: cq.Solid, grid_n: int = 48) -> np.ndarray | None:
    """Rasterize the top planar face of an extruded 2D profile onto a normalized [grid_n x grid_n] mask."""
    wp = cq.Workplane(obj=solid)
    try:
        vals = wp.faces(">Z").vals()
        if not vals:
            return None
        face = vals[0]
        ad = BRepAdaptor_Surface(face.wrapped, True)
        if ad.GetType() != GeomAbs_Plane:
            return None
        pln = ad.Plane()
    except Exception:
        return None

    bb = solid.BoundingBox()
    span = max(bb.xlen, bb.ylen, 1e-6)
    cx = 0.5 * (bb.xmin + bb.xmax)
    cy = 0.5 * (bb.ymin + bb.ymax)
    ztop = bb.zmax
    half = 0.52 * span

    coords = np.linspace(-half, half, grid_n)
    mask = np.zeros((grid_n, grid_n), dtype=bool)
    for iy, dy in enumerate(coords):
        for ix, dx in enumerate(coords):
            u, v = ElSLib.Parameters_s(pln, gp_Pnt(float(cx + dx), float(cy + dy), float(ztop)))
            clf = BRepClass_FaceClassifier(face.wrapped, gp_Pnt2d(float(u), float(v)), 1e-5)
            if clf.State() == TopAbs_IN:
                mask[iy, ix] = True
    if not mask.any():
        return None
    return mask


def _d4_max_iou_2d(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    best = 0.0
    for k in range(4):
        rot = np.rot90(mask_b, k)
        for cand in (rot, np.fliplr(rot)):
            inter = int(np.logical_and(mask_a, cand).sum())
            union = int(np.logical_or(mask_a, cand).sum())
            if union > 0:
                iou = inter / float(union)
                if iou > best:
                    best = iou
    return float(best)


def _compute_delta_voxel(
    host_shape: cq.Shape,
    composed_shape: cq.Shape,
) -> tuple[str, np.ndarray | None]:
    """Compute host-independent 3D delta voxel grid and polarity ('add' | 'sub' | 'mixed')."""
    added_vol = 0.0
    removed_vol = 0.0
    added_shape = None
    removed_shape = None
    try:
        a = composed_shape.cut(host_shape)
        if not a.wrapped.IsNull() and a.Solids():
            added_vol = float(a.Volume())
            added_shape = a
    except Exception:
        pass
    try:
        r = host_shape.cut(composed_shape)
        if not r.wrapped.IsNull() and r.Solids():
            removed_vol = float(r.Volume())
            removed_shape = r
    except Exception:
        pass

    if added_vol > 1e-3 and removed_vol > 1e-3:
        ratio = min(added_vol, removed_vol) / max(added_vol, removed_vol)
        polarity = "mixed" if ratio > 0.15 else ("add" if added_vol >= removed_vol else "sub")
    elif added_vol > 1e-3:
        polarity = "add"
    elif removed_vol > 1e-3:
        polarity = "sub"
    else:
        polarity = "surface"

    target = None
    if added_shape is not None and removed_shape is not None:
        target = added_shape if added_vol >= removed_vol else removed_shape
    elif added_shape is not None:
        target = added_shape
    elif removed_shape is not None:
        target = removed_shape
    else:
        target = composed_shape

    try:
        vox = voxelize_32(target)
    except Exception:
        vox = None
    return polarity, vox


def _check_cross_operator_novelty(
    layer: str,
    subtype: str,
    valid_trials: list[dict[str, Any]],
    existing_op_archive: list[dict[str, Any]] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute Gate 4 cross-operator novelty report and build an archive entry for this operator."""
    archive = list(existing_op_archive or [])
    peers = [
        a for a in archive
        if a.get("layer") == layer and (not subtype or a.get("subtype") == subtype)
    ]

    entry: dict[str, Any] = {
        "layer": layer,
        "subtype": subtype,
        "silhouettes_2d": [],
        "voxels_32": [],
        "polarity": None,
        "op_keys": [],
    }

    picked = valid_trials[:3]
    if layer == "L0" and subtype == "profile_2d":
        sils: list[np.ndarray] = []
        for t in picked:
            if t.get("shape") is not None:
                s = _extract_profile_silhouette_2d(t["shape"])
                if s is not None:
                    sils.append(s)
        entry["silhouettes_2d"] = sils

        max_peer_iou = 0.0
        nearest_op = None
        for peer in peers:
            p_sils = peer.get("silhouettes_2d") or []
            if not sils or not p_sils:
                continue
            vals = [max(_d4_max_iou_2d(sa, sb) for sb in p_sils) for sa in sils]
            score = float(sum(vals) / len(vals))
            if score > max_peer_iou:
                max_peer_iou = score
                nearest_op = peer.get("op_id")

        passed = (not peers) or (max_peer_iou <= 0.90)
        return {
            "passed": bool(passed),
            "metric": "d4_2d_silhouette_iou",
            "n_peers": len(peers),
            "max_peer_iou": round(max_peer_iou, 4),
            "threshold": 0.90,
            "nearest_op_id": nearest_op,
        }, entry

    if layer in ("L0", "L1"):
        voxs: list[np.ndarray] = []
        for t in picked:
            if t.get("shape") is not None:
                v = voxelize_32(t["shape"])
                if v is not None:
                    voxs.append(v)
        entry["voxels_32"] = voxs

        max_peer_iou = 0.0
        nearest_op = None
        if voxs:
            arr_a = np.stack(voxs, axis=0)
            for peer in peers:
                p_vox = peer.get("voxels_32") or []
                if not p_vox:
                    continue
                arr_b = np.stack(p_vox, axis=0)
                mat = compute_oh48_max_iou_matrix(arr_a, arr_b)
                score = float(mat.max(axis=1).mean())
                if score > max_peer_iou:
                    max_peer_iou = score
                    nearest_op = peer.get("op_id")

        passed = (not peers) or (max_peer_iou <= 0.88)
        return {
            "passed": bool(passed),
            "metric": "oh48_iou32",
            "n_peers": len(peers),
            "max_peer_iou": round(max_peer_iou, 4),
            "threshold": 0.88,
            "nearest_op_id": nearest_op,
        }, entry

    # L2 / L3: delta voxel Oh48 IoU + polarity + op-set signature
    delta_voxs: list[np.ndarray] = []
    polarities: list[str] = []
    op_keys_set: set[str] = set()
    for t in picked[:2]:
        if t.get("host_shape") is not None and t.get("shape") is not None:
            pol, dv = _compute_delta_voxel(t["host_shape"], t["shape"])
            polarities.append(pol)
            if dv is not None:
                delta_voxs.append(dv)
        if t.get("op_code_fragment"):
            cd = extract_code_descriptors(t["op_code_fragment"])
            op_keys_set.update((cd.get("ops") or {}).keys())

    dom_pol = max(set(polarities), key=polarities.count) if polarities else "mixed"
    entry["voxels_32"] = delta_voxs
    entry["polarity"] = dom_pol
    entry["op_keys"] = sorted(op_keys_set)

    max_peer_iou = 0.0
    nearest_op = None
    l3_edge_sig = {k for k in op_keys_set if k in ("fillet", "chamfer")}
    if delta_voxs:
        arr_a = np.stack(delta_voxs, axis=0)
        for peer in peers:
            if peer.get("polarity") and peer.get("polarity") != dom_pol:
                continue
            if layer == "L3" and subtype == "edge" and l3_edge_sig:
                peer_sig = {k for k in (peer.get("op_keys") or []) if k in ("fillet", "chamfer")}
                if peer_sig and peer_sig != l3_edge_sig:
                    continue
            p_vox = peer.get("voxels_32") or []
            if not p_vox:
                continue
            arr_b = np.stack(p_vox, axis=0)
            mat = compute_oh48_max_iou_matrix(arr_a, arr_b)
            score = float(mat.max(axis=1).mean())
            if score > max_peer_iou:
                max_peer_iou = score
                nearest_op = peer.get("op_id")

    passed = (not peers) or (max_peer_iou <= 0.88)
    return {
        "passed": bool(passed),
        "metric": "delta_oh48_iou32",
        "polarity": dom_pol,
        "n_peers": len(peers),
        "max_peer_iou": round(max_peer_iou, 4),
        "threshold": 0.88,
        "nearest_op_id": nearest_op,
    }, entry


# --------------------------------------------------------------------------- Per-Layer Evaluation Routines

def _check_emission_params_nonzero(linear_params: dict[str, float]) -> list[str]:
    bad: list[str] = []
    for k, v in linear_params.items():
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
            bad.append(f"nonfinite_linear_param:{k}={v!r}")
        elif abs(float(v)) < 1e-6:
            bad.append(f"zero_linear_param:{k}={v}")
    return bad


def _eval_l0(loaded: LoadedOperator, timeout_s: float) -> tuple[list[dict[str, Any]], list[str]]:
    kind = str(loaded.kind)
    trials: list[dict[str, Any]] = []
    hygiene_errors: list[str] = []

    for seed in range(8):
        rng = random.Random(1000 + seed)
        scale_hint = 28.0 + 4.0 * seed if kind == "profile_2d" else 65.0 + 6.0 * seed
        try:
            em = loaded.emit(rng, scale_hint=scale_hint)
            if not isinstance(em, L0Emission):
                raise TypeError(f"Expected L0Emission, got {type(em).__name__}")
            if em.kind != kind:
                raise ValueError(f"Emission kind {em.kind!r} != OP_META kind {kind!r}")
        except Exception as exc:
            trials.append({"seed": seed, "valid": False, "stage": "emit", "error": f"{type(exc).__name__}: {exc}"})
            continue

        bad_p = _check_emission_params_nonzero(em.linear_params)
        if bad_p:
            hygiene_errors.extend(bad_p)

        lin = dict(em.linear_params)
        aux = dict(em.aux_params)
        derived = list(em.derived_exprs)
        op_lin_names = list(em.linear_params.keys())

        if kind == "profile_2d":
            ext_h = round(0.55 * max(em.bbox_2d[0], em.bbox_2d[1], scale_hint), 2)
            h_name = "test_ext_h" if "test_ext_h" not in lin else "test_ext_h_val"
            lin[h_name] = ext_h
            wire = em.wire_expr.strip()
            if not wire.startswith("."):
                wire = "." + wire
            stmts = list(em.setup_stmts) + [f'result = cq.Workplane("XY"){wire}.extrude({h_name})']
        else:
            sec_r = round(min(7.0, max(2.5, 0.42 * float(em.max_section_r))), 2)
            r_name = "test_sec_r" if "test_sec_r" not in lin else "test_sec_r_val"
            lin[r_name] = sec_r
            stmts = list(em.path_stmts) + [
                f'result = cq.Workplane("{em.start_plane}").circle({r_name}).sweep({em.path_var})'
            ]

        raw_code = assemble_code(lin, aux, derived, stmts, precision=3)
        hyg_ok, hyg_issues = check_hygiene(raw_code, list(lin.keys()))
        if not hyg_ok:
            hygiene_errors.extend([f"seed {seed}: {iss}" for iss in hyg_issues])

        norm_code, norm_lin, res, r100 = normalize_program_r100(
            lin, aux, derived, stmts, target_radius=100.0, timeout=timeout_s
        )
        if not res.valid or res.shape is None:
            trials.append({
                "seed": seed,
                "valid": False,
                "stage": r100.get("stage", "exec"),
                "error": r100.get("error") or res.error,
                "code": norm_code,
            })
            continue

        # Check non-collapsed 2D aspect ratio for profile_2d
        dx = res.bbox[3] - res.bbox[0]
        dy = res.bbox[4] - res.bbox[1]
        min_xy_ratio = min(dx, dy) / max(dx, dy, 1e-6)
        if kind == "profile_2d" and min_xy_ratio < 0.08:
            trials.append({
                "seed": seed,
                "valid": False,
                "stage": "collapsed_profile",
                "error": f"min_xy_ratio={min_xy_ratio:.4f} < 0.08",
                "code": norm_code,
            })
            continue

        r100_ok = bool(r100.get("pass_r100") and r100.get("pass_scale_fidelity") and res.faces <= 140)
        trials.append({
            "seed": seed,
            "valid": bool(r100_ok and hyg_ok),
            "stage": "ok" if r100_ok else "r100_or_faces",
            "error": None if r100_ok else f"r100_err={r100.get('r100_rel_err')},scale_err={r100.get('scale_vol_err')},faces={res.faces}",
            "code": norm_code,
            "op_code_fragment": "\n".join(stmts),
            "shape": res.shape,
            "vol": float(res.vol),
            "area": float(res.area),
            "faces": res.faces,
            "r100": r100,
            "op_linear_params": op_lin_names,
            "all_linear_params": list(norm_lin.keys()),
        })

    return trials, hygiene_errors


_MINED_L0_CACHE: dict[tuple[str, int], LoadedOperator] = {}
_PLANAR_NEG_Z_HACK_RE = re.compile(r"\.transformed\s*\(\s*offset\s*=\s*\(\s*0\s*,\s*0\s*,\s*-")


def _load_mined_l0_pool(
    l0_module_paths: list[str] | tuple[str, ...] | None,
) -> tuple[list[LoadedOperator], list[LoadedOperator]]:
    profs: list[LoadedOperator] = []
    paths: list[LoadedOperator] = []
    if not l0_module_paths:
        return profs, paths
    for p_str in l0_module_paths:
        p = Path(p_str)
        if not p.is_file():
            continue
        key = (str(p.resolve()), p.stat().st_mtime_ns)
        op = _MINED_L0_CACHE.get(key)
        if op is None:
            try:
                op, _ = load_operator_module(p)
                _MINED_L0_CACHE[key] = op
            except Exception:
                continue
        if op.layer == "L0":
            if op.kind == "profile_2d":
                profs.append(op)
            elif op.kind == "path_3d":
                paths.append(op)
    return profs, paths


def _check_required_tokens(
    op_code_fragments: list[str],
    required_tokens: list[Any] | None,
) -> list[str]:
    if not required_tokens or not op_code_fragments:
        return []
    joined = "\n".join(op_code_fragments)
    missing: list[str] = []
    for req in required_tokens:
        if isinstance(req, (list, tuple)):
            if not any(str(tok) in joined for tok in req):
                missing.append(f"missing_required_op_any:{list(req)}")
        else:
            if str(req) not in joined:
                missing.append(f"missing_required_op:{req}")
    return missing


def _eval_l1(
    loaded: LoadedOperator,
    timeout_s: float,
    *,
    l0_module_paths: list[str] | tuple[str, ...] | None = None,
    require_thin: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    consumes = loaded.consumes_l0
    trials: list[dict[str, Any]] = []
    hygiene_errors: list[str] = []

    mined_profs, mined_paths = _load_mined_l0_pool(l0_module_paths)
    use_mined_profs = len(mined_profs) > 0
    use_mined_paths = len(mined_paths) > 0

    def _emit_prof(idx: int, rng: random.Random, scale_hint: float) -> L0Emission:
        if use_mined_profs:
            op = mined_profs[idx % len(mined_profs)]
            return op.emit(rng, scale_hint=scale_hint)
        _, fn = CANONICAL_L0_PROFILES[idx % len(CANONICAL_L0_PROFILES)]
        return fn(rng, scale_hint=scale_hint)

    def _emit_path(idx: int, rng: random.Random, scale_hint: float) -> L0Emission:
        if use_mined_paths:
            op = mined_paths[idx % len(mined_paths)]
            return op.emit(rng, scale_hint=scale_hint)
        _, fn = CANONICAL_L0_PATHS[idx % len(CANONICAL_L0_PATHS)]
        return fn(rng, scale_hint=scale_hint)

    for seed in range(8):
        rng = random.Random(2000 + seed)
        l0_ems: list[L0Emission] = []
        l0_quals: list[str | None] = []
        try:
            if consumes == "profile_1":
                l0_ems = [_emit_prof(seed, rng, scale_hint=34.0 + 3.0 * (seed % 4))]
                l0_quals = [None]
            elif consumes == "profile_2_loft":
                l0_ems = [
                    _emit_prof(seed, rng, scale_hint=42.0),
                    _emit_prof(seed + 1, rng, scale_hint=26.0),
                ]
                l0_quals = ["bot", "top"]
            elif consumes == "profile_and_path":
                em_p = _emit_path(seed, rng, scale_hint=82.0)
                sec_hint = min(12.0, max(4.5, 0.45 * float(em_p.max_section_r)))
                em_s = _emit_prof(seed, rng, scale_hint=sec_hint)
                l0_ems = [em_s, em_p]
                l0_quals = ["sec", "path"]
            elif consumes == "profile_2_intersect":
                l0_ems = [
                    _emit_prof(seed, rng, scale_hint=38.0),
                    _emit_prof(seed + 1, rng, scale_hint=38.0),
                ]
                l0_quals = ["xy", "xz"]

            lin, aux, derived, stmts, sym_hints, _ = fuse_l0_and_l1(
                loaded, l0_ems, rng, l0_qualifiers=l0_quals
            )
        except Exception as exc:
            trials.append({"seed": seed, "valid": False, "stage": "emit_fuse", "error": f"{type(exc).__name__}: {exc}"})
            continue

        bad_p = _check_emission_params_nonzero(lin)
        if bad_p:
            hygiene_errors.extend(bad_p)

        raw_code = assemble_code(lin, aux, derived, stmts, precision=3)
        hyg_ok, hyg_issues = check_hygiene(raw_code, list(lin.keys()))
        if not hyg_ok:
            hygiene_errors.extend([f"seed {seed}: {iss}" for iss in hyg_issues])

        norm_code, norm_lin, res, r100 = normalize_program_r100(
            lin, aux, derived, stmts, target_radius=100.0, timeout=timeout_s
        )
        if not res.valid or res.shape is None:
            trials.append({
                "seed": seed,
                "valid": False,
                "stage": r100.get("stage", "exec"),
                "error": r100.get("error") or res.error,
                "code": norm_code,
            })
            continue

        if require_thin:
            dx = res.bbox[3] - res.bbox[0]
            dy = res.bbox[4] - res.bbox[1]
            dz = res.bbox[5] - res.bbox[2]
            aspect = min(dx, dy, dz) / max(dx, dy, dz, 1e-6)
            if aspect >= 0.14:
                trials.append({
                    "seed": seed,
                    "valid": False,
                    "stage": "not_thin",
                    "error": f"min_ext/max_ext={aspect:.4f} >= 0.14 (must be thin sheet/plate < 0.14!)",
                    "code": norm_code,
                })
                continue

        try:
            sym_vals = _eval_sym_hints(norm_lin, aux, derived, sym_hints)
            ports = extract_live_ports(res.shape, sym_hints=sym_hints, sym_values=sym_vals)
            has_ports = (len(ports.planar) >= 2) or (ports.body is not None and ports.body.is_cylindrical_like) or (ports.body is not None and len(ports.planar) >= 1)
            n_planar = len(ports.planar)
        except Exception as exc:
            has_ports = False
            n_planar = 0
            hygiene_errors.append(f"seed {seed}: port_extract_failed:{exc}")

        r100_ok = bool(r100.get("ok") and res.faces <= 185)
        l1_first_params = list(reversed(list(norm_lin.keys())))
        trials.append({
            "seed": seed,
            "valid": bool(r100_ok and has_ports and hyg_ok),
            "stage": "ok" if (r100_ok and has_ports) else ("insufficient_ports" if not has_ports else "r100_or_faces"),
            "error": None if (r100_ok and has_ports) else (
                f"n_planar={n_planar}" if not has_ports else
                f"r100_err={r100.get('r100_rel_err')},datum={r100.get('datum_origin_gap')},scale_err={r100.get('scale_vol_err')},faces={res.faces}"
            ),
            "code": norm_code,
            "op_code_fragment": "\n".join(stmts),
            "shape": res.shape,
            "vol": float(res.vol),
            "area": float(res.area),
            "faces": res.faces,
            "n_planar_ports": n_planar,
            "r100": r100,
            "op_linear_params": l1_first_params,
            "all_linear_params": list(norm_lin.keys()),
        })

    return trials, hygiene_errors


def _eval_l2_or_l3(
    loaded: LoadedOperator,
    timeout_s: float,
) -> tuple[list[dict[str, Any]], list[str]]:
    hosts = get_canonical_hosts()
    req_port = str(loaded.requires_port)
    is_l3 = loaded.layer == "L3"

    # Plan 8 diverse (host, port_idx, seed) trials spanning all compatible hosts
    compatible_hosts = [h for h in hosts if h["ports"].has_port_kind(req_port)]
    if not compatible_hosts:
        return [], [f"No canonical host supports requires_port={req_port!r}"]

    schedule: list[tuple[dict[str, Any], int, int]] = []
    # First cover every compatible host once, then add second varied seeds/ports up to 8 trials
    for idx, h in enumerate(compatible_hosts):
        schedule.append((h, 0, idx))
    extra_idx = 0
    while len(schedule) < 8:
        h = compatible_hosts[extra_idx % len(compatible_hosts)]
        schedule.append((h, 1 + (extra_idx // len(compatible_hosts)), len(schedule)))
        extra_idx += 1

    trials: list[dict[str, Any]] = []
    hygiene_errors: list[str] = []

    for h, port_pick, seed in schedule:
        rng = random.Random(3000 + seed * 17)
        ports = h["ports"]
        if req_port == "planar":
            cands = filter_planar_ports_for_op(ports, loaded, min_depth=1.2)
            if not cands:
                cands = ports.best_planar(min_r=2.5, min_depth=1.2)
            if not cands:
                trials.append({"seed": seed, "host_id": h["host_id"], "valid": False, "stage": "no_port", "error": "no_planar_port"})
                continue
            port = cands[port_pick % len(cands)]
        elif req_port == "edge":
            cands = filter_edge_ports_for_op(ports, loaded)
            if not cands:
                cands = ports.edges
            if not cands:
                trials.append({"seed": seed, "host_id": h["host_id"], "valid": False, "stage": "no_port", "error": "no_edge_port"})
                continue
            port = cands[port_pick % len(cands)]
        else:
            port = ports.body

        try:
            raw_em = loaded.emit(rng, port)
            if not isinstance(raw_em, OpEmission):
                raise TypeError(f"Expected OpEmission, got {type(raw_em).__name__}")
            if raw_em.layer != loaded.layer:
                raise ValueError(f"Emission layer {raw_em.layer!r} != OP_META layer {loaded.layer!r}")
            qual = _port_qualifier(port)
            r_em, _, _ = rename_emission_symbols(raw_em, h["used_names"], qualifier=qual)
            assert isinstance(r_em, OpEmission)
        except Exception as exc:
            trials.append({
                "seed": seed,
                "host_id": h["host_id"],
                "valid": False,
                "stage": "emit",
                "error": f"{type(exc).__name__}: {exc}",
            })
            continue

        if req_port == "planar":
            frag_str = "\n".join(r_em.stmts)
            if _PLANAR_NEG_Z_HACK_RE.search(frag_str):
                hygiene_errors.append(
                    f"{h['host_id']}(seed {seed}): planar_negative_z_overlap_hack (extrude directly from port.wp_expr instead of .transformed(offset=(0, 0, -...)))"
                )

        bad_p = _check_emission_params_nonzero(r_em.linear_params)
        if bad_p:
            hygiene_errors.extend([f"{h['host_id']}(seed {seed}): {b}" for b in bad_p])

        cand_lin = dict(h["linear_params"])
        cand_lin.update(r_em.linear_params)
        cand_aux = dict(h["aux_params"])
        cand_aux.update(r_em.aux_params)
        cand_derived = list(h["derived_exprs"]) + list(r_em.derived_exprs)
        cand_stmts = list(h["stmts"]) + list(r_em.stmts)

        raw_code = assemble_code(cand_lin, cand_aux, cand_derived, cand_stmts, precision=3)
        hyg_ok, hyg_issues = check_hygiene(raw_code, list(cand_lin.keys()))
        if not hyg_ok:
            hygiene_errors.extend([f"{h['host_id']}(seed {seed}): {iss}" for iss in hyg_issues])

        # Execute unscaled first to verify geometric delta directly against the unscaled host!
        raw_res = exec_cadquery_isolated(raw_code, timeout=timeout_s, keep_shape=True)
        if not raw_res.valid or raw_res.shape is None:
            trials.append({
                "seed": seed,
                "host_id": h["host_id"],
                "port": port.selector if isinstance(port, PlanarPort) else req_port,
                "valid": False,
                "stage": "exec",
                "error": raw_res.error,
                "code": raw_code,
            })
            continue

        delta_ok, delta_msg = _geometric_delta_ok(h["exec_result"], raw_res, is_l3=is_l3)
        if not delta_ok:
            trials.append({
                "seed": seed,
                "host_id": h["host_id"],
                "port": port.selector if isinstance(port, PlanarPort) else req_port,
                "valid": False,
                "stage": "delta_check",
                "error": delta_msg,
                "code": raw_code,
            })
            continue

        # Normalize to exact r100 and verify scale equivariance
        norm_code, norm_lin, norm_res, r100 = normalize_program_r100(
            cand_lin, cand_aux, cand_derived, cand_stmts,
            target_radius=100.0,
            timeout=timeout_s,
            precomputed_raw_res=raw_res,
        )
        r100_ok = bool(r100.get("ok") and norm_res.valid and norm_res.faces <= 195)
        op_lin_names = list(r_em.linear_params.keys())

        trials.append({
            "seed": seed,
            "host_id": h["host_id"],
            "port": port.selector if isinstance(port, PlanarPort) else req_port,
            "valid": bool(r100_ok and hyg_ok),
            "stage": "ok" if (r100_ok and hyg_ok) else ("hygiene" if not hyg_ok else "r100_or_faces"),
            "error": None if (r100_ok and hyg_ok) else (
                f"hygiene={hyg_issues[:3]}" if not hyg_ok else
                f"r100_err={r100.get('r100_rel_err')},datum={r100.get('datum_origin_gap')},scale_err={r100.get('scale_vol_err')},faces={norm_res.faces}"
            ),
            "delta": delta_msg,
            "code": norm_code,
            "shape": raw_res.shape,  # unscaled shape aligns with unscaled host_shape for delta voxelization!
            "host_shape": h["exec_result"].shape,
            "op_code_fragment": "\n".join(r_em.stmts),
            "faces": norm_res.faces,
            "r100": r100,
            "op_linear_params": op_lin_names,
            "all_linear_params": list(norm_lin.keys()),
        })

    return trials, hygiene_errors


# --------------------------------------------------------------------------- Main Oracle Entry Point

def _build_feedback(report: dict[str, Any]) -> str:
    if report["passed"]:
        return "ALL 4 TOPOOP OPERATOR GATES PASSED!"
    lines = [f"FAILED GATES: {', '.join(report['failed_gates'])}"]

    g1 = report.get("gate1_hygiene", {})
    if "gate1_hygiene" in report["failed_gates"]:
        lines.append(f"[Gate 1 Hygiene] issues ({len(g1.get('issues', []))}):")
        for iss in g1.get("issues", [])[:10]:
            lines.append(f"  - {iss}")

    g2 = report.get("gate2_geometry_editability", {})
    if "gate2_geometry_editability" in report["failed_gates"]:
        lines.append(
            f"[Gate 2 Geometry/Editability] valid={g2.get('valid_count')}/{g2.get('total_trials')} "
            f"(need >= {g2.get('min_valid')}), distinct_hosts={g2.get('distinct_valid_hosts')} "
            f"(need >= {g2.get('min_hosts')}), dead_param_rate={g2.get('dead_param_rate')} (need == 0.0)"
        )
        for err in g2.get("trial_errors", [])[:6]:
            lines.append(f"  - trial {err.get('seed')} host={err.get('host_id', '-')}: [{err.get('stage')}] {err.get('error')}")
        for pr in g2.get("dead_or_failed_probes", [])[:6]:
            lines.append(f"  - edit probe param `{pr.get('param')}`: {pr.get('reason')}")
        if g2.get("max_scale_err", 0.0) > 0.01:
            lines.append(
                f"  - r100 SCALE EQUIVARIANCE FAILED (max_scale_err={g2.get('max_scale_err')}): "
                "Make sure EVERY non-zero length/offset/radius in stmts is a linear_param or scales linearly with linear_params!"
            )

    g3 = report.get("gate3_noop", {})
    if "gate3_noop" in report["failed_gates"]:
        lines.append(
            f"[Gate 3 Official cadquery-noop] pass={g3.get('pass_count')}/{g3.get('total')} "
            f"(need 3/3), mean_weighted_ineffective={g3.get('mean_weighted_ineffective')} (need <= 0.25)"
        )
        for r in g3.get("runs", []):
            if not r.get("pass_official") or (r.get("weighted_ineffective") or 0.0) > 0.25:
                lines.append(
                    f"  - seed {r.get('seed')} host={r.get('host_id', '-')}: status={r.get('status')}, "
                    f"ineff={r.get('weighted_ineffective')}, findings={r.get('findings', [])[:5]}"
                )

    g4 = report.get("gate4_novelty", {})
    if "gate4_novelty" in report["failed_gates"]:
        lines.append(
            f"[Gate 4 Cross-Operator Novelty] too similar to existing operator `{g4.get('nearest_op_id')}` "
            f"({g4.get('metric')}={g4.get('max_peer_iou')} > {g4.get('threshold')}). "
            "Make the geometry/topology genuinely distinct!"
        )
    return "\n".join(lines)


_ORACLE_POOL: ProcessPoolExecutor | None = None
_ORACLE_POOL_LOCK = threading.Lock()


def _get_oracle_pool() -> ProcessPoolExecutor:
    global _ORACLE_POOL
    with _ORACLE_POOL_LOCK:
        if _ORACLE_POOL is None:
            ctx = mp.get_context("spawn")
            _ORACLE_POOL = ProcessPoolExecutor(max_workers=3, mp_context=ctx)
        return _ORACLE_POOL


def _reset_oracle_pool() -> None:
    global _ORACLE_POOL
    with _ORACLE_POOL_LOCK:
        old = _ORACLE_POOL
        _ORACLE_POOL = None
    if old is not None:
        try:
            old.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass


def shutdown_oracle_pool() -> None:
    """Cleanly shut down the persistent OCC verification process pool."""
    global _ORACLE_POOL
    with _ORACLE_POOL_LOCK:
        old = _ORACLE_POOL
        _ORACLE_POOL = None
    if old is not None:
        try:
            old.shutdown(wait=True, cancel_futures=True)
        except Exception:
            pass


def _verify_operator_inprocess(
    module_path_or_source: str | Path,
    op_spec: dict[str, Any] | None = None,
    existing_op_archive: list[dict[str, Any]] | None = None,
    *,
    l0_module_paths: list[str] | tuple[str, ...] | None = None,
    run_noop: bool = True,
    run_edit: bool = True,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Run all 4 TopoOp-CAD verification gates in-process on the current process main thread."""
    spec = dict(op_spec or {})
    tmp_path: Path | None = None
    try:
        loaded, tmp_path = load_operator_module(module_path_or_source)
    except Exception as exc:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        tb = traceback.format_exc(limit=4)
        rep = {
            "passed": False,
            "failed_gates": ["module_load"],
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": tb,
        }
        rep["feedback_for_agent"] = f"FAILED TO LOAD OPERATOR MODULE:\n{rep['error']}\n{tb}"
        return rep

    try:
        meta = dict(loaded.meta)
        spec_issues: list[str] = []
        for req_k in ("op_id", "layer", "kind", "consumes_l0", "requires_port"):
            if req_k in spec and spec[req_k] is not None:
                if meta.get(req_k) != spec[req_k]:
                    spec_issues.append(f"OP_META[{req_k!r}]={meta.get(req_k)!r} != expected {spec[req_k]!r}")

        layer = loaded.layer
        if layer == "L0":
            trials, hyg_issues = _eval_l0(loaded, timeout_s)
            subtype = str(loaded.kind)
            min_valid = 8
            min_hosts = 0
        elif layer == "L1":
            trials, hyg_issues = _eval_l1(
                loaded,
                timeout_s,
                l0_module_paths=l0_module_paths,
                require_thin=bool(spec.get("require_thin", False)),
            )
            subtype = str(loaded.consumes_l0 or "standalone")
            if l0_module_paths and loaded.consumes_l0 is not None:
                min_valid = 7 if loaded.consumes_l0 == "profile_1" else 6
            else:
                min_valid = 8
            min_hosts = 0
        else:
            trials, hyg_issues = _eval_l2_or_l3(loaded, timeout_s)
            subtype = str(loaded.requires_port)
            min_valid = 6
            min_hosts = 3

        op_frags = [str(t.get("op_code_fragment") or "") for t in trials if t.get("op_code_fragment")]
        req_tok_issues = _check_required_tokens(op_frags, spec.get("required_tokens"))
        all_g1_issues = spec_issues + req_tok_issues + list(dict.fromkeys(hyg_issues))
        valid_trials = [t for t in trials if t.get("valid")]
        valid_count = len(valid_trials)

        # Distinct hosts check for L2/L3
        distinct_hosts = sorted({t["host_id"] for t in valid_trials if "host_id" in t})
        distinct_host_count = len(distinct_hosts)

        # Distinctness across seeds for L0 (ensure not returning identical fixed shape every seed)
        l0_distinct_ok = True
        if layer == "L0" and len(valid_trials) >= 2:
            vols = [round(t["vol"], 1) for t in valid_trials]
            areas = [round(t["area"], 1) for t in valid_trials]
            if len(set(vols)) <= 1 and len(set(areas)) <= 1:
                l0_distinct_ok = False
                all_g1_issues.append("l0_non_parametric_constant_output_across_seeds")

        # Gate 1: Hygiene & Protocol
        g1_ok = (len(all_g1_issues) == 0) and (valid_count > 0)
        gate1 = {
            "passed": bool(g1_ok),
            "issues": all_g1_issues[:15],
        }

        # Gate 2: Multi-Host / Multi-Seed Validity + r100 + Editability
        max_r100_err = max((float((t.get("r100") or {}).get("r100_rel_err", 1.0)) for t in valid_trials), default=1.0)
        max_scale_err = max(
            (
                max(
                    float((t.get("r100") or {}).get("scale_vol_err", 1.0)),
                    float((t.get("r100") or {}).get("scale_area_err", 1.0)),
                    float((t.get("r100") or {}).get("scale_bbox_err", 1.0)),
                )
                for t in valid_trials
            ),
            default=1.0,
        )

        # Parametric editability probes on operator's OWN linear parameters
        edit_runs: list[dict[str, Any]] = []
        total_probed = 0
        total_dead = 0
        total_active = 0
        dead_or_failed: list[dict[str, Any]] = []
        if run_edit and valid_trials:
            picked_edit = _pick_diverse_trials(valid_trials, min(2, len(valid_trials)))
            for t in picked_edit:
                target_params = t.get("op_linear_params") or []
                if not target_params:
                    continue
                res_e = test_parametric_editability(
                    t["code"],
                    target_params,
                    n_probes=min(6, len(target_params)),
                    delta=0.08,
                    timeout=timeout_s,
                )
                res_e["seed"] = t["seed"]
                if "host_id" in t:
                    res_e["host_id"] = t["host_id"]
                edit_runs.append(res_e)
                total_probed += int(res_e.get("n_probed", 0))
                total_active += int(res_e.get("n_passed", 0))
                for pr in res_e.get("probes", []):
                    if pr.get("dead"):
                        total_dead += 1
                    if not pr.get("ok"):
                        dead_or_failed.append({"seed": t["seed"], **pr})

            if total_probed > 0:
                dead_rate = float(total_dead / total_probed)
                active_rate = float(total_active / total_probed)
                edit_ok = (dead_rate == 0.0) and (active_rate >= 0.80)
            else:
                dead_rate = 0.0
                active_rate = 1.0
                edit_ok = True
        else:
            dead_rate = 0.0 if not run_edit else 1.0
            active_rate = 1.0 if not run_edit else 0.0
            edit_ok = not run_edit

        g2_ok = (
            valid_count >= min_valid
            and distinct_host_count >= min_hosts
            and l0_distinct_ok
            and max_r100_err < 0.015
            and max_scale_err <= 0.01
            and edit_ok
        )
        gate2 = {
            "passed": bool(g2_ok),
            "total_trials": len(trials),
            "valid_count": valid_count,
            "min_valid": min_valid,
            "distinct_valid_hosts": distinct_host_count,
            "valid_hosts": distinct_hosts,
            "min_hosts": min_hosts,
            "max_r100_rel_err": round(max_r100_err, 5),
            "max_scale_err": round(max_scale_err, 5),
            "n_probed": total_probed,
            "n_active": total_active,
            "n_dead": total_dead,
            "dead_param_rate": round(dead_rate, 4),
            "active_edit_rate": round(active_rate, 4),
            "dead_or_failed_probes": dead_or_failed[:8],
            "trial_errors": [
                {
                    "seed": t.get("seed"),
                    "host_id": t.get("host_id"),
                    "stage": t.get("stage"),
                    "error": t.get("error"),
                }
                for t in trials if not t.get("valid")
            ][:10],
        }

        # Gate 3: Official bwrap cadquery-noop on 3 diverse valid composed test solids (parallel bwrap!)
        noop_runs: list[dict[str, Any]] = []
        if run_noop and valid_trials:
            picked_noop = _pick_diverse_trials(valid_trials, min(3, len(valid_trials)))

            def _run_noop_one(trial: dict[str, Any]) -> dict[str, Any]:
                nr = audit_cadquery_noop(trial["code"], timeout=45.0, sandbox=True)
                nr["seed"] = trial["seed"]
                if "host_id" in trial:
                    nr["host_id"] = trial["host_id"]
                return nr

            if len(picked_noop) > 1:
                with ThreadPoolExecutor(max_workers=len(picked_noop)) as tex:
                    noop_runs = list(tex.map(_run_noop_one, picked_noop))
            else:
                noop_runs = [_run_noop_one(picked_noop[0])]

            pass_n = sum(1 for r in noop_runs if r.get("pass_official"))
            scores = [float(r["weighted_ineffective"]) for r in noop_runs if r.get("weighted_ineffective") is not None]
            mean_ineff = float(sum(scores) / len(scores)) if len(scores) == len(noop_runs) and scores else 999.0
            g3_ok = (len(noop_runs) == 3 and pass_n == 3 and mean_ineff <= 0.25) if len(valid_trials) >= 3 else False
            gate3 = {
                "passed": bool(g3_ok),
                "checked": True,
                "total": len(noop_runs),
                "pass_count": pass_n,
                "mean_weighted_ineffective": round(mean_ineff, 4) if math.isfinite(mean_ineff) else None,
                "runs": noop_runs,
            }
        else:
            gate3 = {
                "passed": not run_noop,
                "checked": False,
                "total": 0,
                "pass_count": 0,
                "mean_weighted_ineffective": None,
                "runs": [],
            }

        # Gate 4: Cross-Operator Novelty
        gate4, archive_entry = _check_cross_operator_novelty(
            layer, subtype, valid_trials, existing_op_archive
        )
        archive_entry["op_id"] = loaded.op_id

        gates = [
            ("gate1_hygiene", gate1),
            ("gate2_geometry_editability", gate2),
            ("gate3_noop", gate3),
            ("gate4_novelty", gate4),
        ]
        failed_gates = [name for name, g in gates if not g["passed"]]
        report: dict[str, Any] = {
            "passed": len(failed_gates) == 0,
            "failed_gates": failed_gates,
            "op_meta": meta,
            "gate1_hygiene": gate1,
            "gate2_geometry_editability": gate2,
            "gate3_noop": gate3,
            "gate4_novelty": gate4,
            "archive_entry": archive_entry,
            "sample_code": valid_trials[0]["code"] if valid_trials else None,
        }
        report["feedback_for_agent"] = _build_feedback(report)
        return report
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def verify_operator(
    module_path_or_source: str | Path,
    op_spec: dict[str, Any] | None = None,
    existing_op_archive: list[dict[str, Any]] | None = None,
    *,
    l0_module_paths: list[str] | tuple[str, ...] | None = None,
    run_noop: bool = True,
    run_edit: bool = True,
    timeout_s: float = 15.0,
    force_subprocess: bool = False,
) -> dict[str, Any]:
    """Run all 4 TopoOp-CAD verification gates on an L0/L1/L2/L3 operator module.

    Thread-safe: when called from a worker thread (e.g. under `ThreadPoolExecutor(max_workers=3)`),
    automatically dispatches OCC verification to a persistent 3-worker spawned process pool where
    each worker owns an isolated OCC runtime on its main thread (`keep_shape=True` + `SIGALRM`).
    """
    if threading.current_thread() is threading.main_thread() and not force_subprocess:
        return _verify_operator_inprocess(
            module_path_or_source,
            op_spec=op_spec,
            existing_op_archive=existing_op_archive,
            l0_module_paths=l0_module_paths,
            run_noop=run_noop,
            run_edit=run_edit,
            timeout_s=timeout_s,
        )

    src_arg: str = str(module_path_or_source)
    l0_tuple = tuple(str(p) for p in l0_module_paths) if l0_module_paths else None
    archive_snap = list(existing_op_archive) if existing_op_archive else None
    wall_timeout = max(210.0, float(timeout_s) * 16.0)

    try:
        pool = _get_oracle_pool()
        fut = pool.submit(
            _verify_operator_inprocess,
            src_arg,
            op_spec,
            archive_snap,
            l0_module_paths=l0_tuple,
            run_noop=run_noop,
            run_edit=run_edit,
            timeout_s=timeout_s,
        )
        return fut.result(timeout=wall_timeout)
    except BrokenProcessPool as exc:
        _reset_oracle_pool()
        rep = {
            "passed": False,
            "failed_gates": ["occ_worker_crash"],
            "error": f"BrokenProcessPool: {exc}",
        }
        rep["feedback_for_agent"] = (
            "OCC WORKER PROCESS CRASHED (likely C++ segfault or invalid geometry in OCC kernel). "
            "Simplify the geometry and avoid self-intersecting wires/lofts/sweeps/shells."
        )
        return rep
    except FuturesTimeoutError:
        rep = {
            "passed": False,
            "failed_gates": ["oracle_timeout"],
            "error": f"verify_operator exceeded wall timeout {wall_timeout:.0f}s",
        }
        rep["feedback_for_agent"] = (
            f"VERIFICATION TIMEOUT ({wall_timeout:.0f}s): geometry was too slow or complex for OCC/noop. "
            "Reduce face count, simplify spline/loft point counts, and avoid expensive booleans."
        )
        return rep
    except Exception as exc:
        rep = {
            "passed": False,
            "failed_gates": ["oracle_exception"],
            "error": f"{type(exc).__name__}: {exc}",
        }
        rep["feedback_for_agent"] = f"ORACLE EXCEPTION: {type(exc).__name__}: {exc}"
        return rep


def _pick_diverse_trials(valid_trials: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    """Pick up to k valid trials maximizing distinct hosts and seed spread."""
    if len(valid_trials) <= k:
        return list(valid_trials)
    picked: list[dict[str, Any]] = []
    seen_hosts: set[str] = set()
    for t in valid_trials:
        hid = t.get("host_id")
        if hid and hid not in seen_hosts:
            picked.append(t)
            seen_hosts.add(hid)
            if len(picked) >= k:
                return picked
    for t in valid_trials:
        if t not in picked:
            picked.append(t)
            if len(picked) >= k:
                break
    return picked
