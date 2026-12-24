"""Closed-loop Wave-1 -> Deficit Analysis -> Wave-2 operator spec generator for TopoOp-CAD."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FuturesTimeoutError
import json
import multiprocessing as mp
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

from compobrep.descriptors import (
    HARD80_TIERS,
    behavior_cell,
    classify_hard80_tiers_detailed,
    compute_oh48_max_iou_matrix,
    extract_brep_descriptors,
    extract_code_descriptors,
    voxelize_32,
)

from .compiler import compose_one
from .operator_miner import select_seeds_for_op
from .protocol import OperatorLibrary

RARE_OPS_18: tuple[str, ...] = (
    "loft",
    "sweep",
    "shell",
    "revolve",
    "spline",
    "Plane",
    "intersect",
    "cboreHole",
    "cskHole",
    "slot2D",
    "fillet",
    "chamfer",
    "ellipse",
    "offset2D",
    "twistExtrude",
    "mirror",
    "polarArray",
    "rarray",
)

BENCH_NAMES: tuple[str, ...] = (
    "deepcad",
    "fusion360",
    "grabcad_natural",
    "grabcad_hard80",
)

_WORKER_LIB_CACHE: dict[str, OperatorLibrary] = {}


def _get_worker_library(lib_dir: str) -> OperatorLibrary:
    lib = _WORKER_LIB_CACHE.get(lib_dir)
    if lib is None:
        lib = OperatorLibrary.load_from_dir(lib_dir)
        _WORKER_LIB_CACHE[lib_dir] = lib
    return lib


def _op_present_18(op_name: str, code: str, cd_ops: dict[str, Any]) -> bool:
    if op_name == "Plane":
        return "cq.Plane(" in code
    if op_name in ("cboreHole", "cskHole"):
        return f".{op_name}(" in code
    if op_name in cd_ops:
        return True
    return f".{op_name}(" in code


def _quantiles(vals: list[float]) -> dict[str, float] | None:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "min": round(float(arr.min()), 4),
        "p10": round(float(np.quantile(arr, 0.10)), 4),
        "p25": round(float(np.quantile(arr, 0.25)), 4),
        "p50": round(float(np.quantile(arr, 0.50)), 4),
        "p75": round(float(np.quantile(arr, 0.75)), 4),
        "p90": round(float(np.quantile(arr, 0.90)), 4),
        "max": round(float(arr.max()), 4),
        "mean": round(float(arr.mean()), 4),
    }


def build_preview_regime_plan(
    library: OperatorLibrary,
    n_samples: int = 300,
) -> list[tuple[str, str, dict[str, Any]]]:
    """Build a balanced multi-regime composition plan across concise / natural / hard / creative."""
    l1_ids = {op.op_id for op in library.l1_bodies}
    l2_ids = {op.op_id for op in library.l2_features}
    l3_ids = {op.op_id for op in library.l3_finishes}

    def _only_present(ids: list[str], valid_set: set[str]) -> list[str]:
        found = [x for x in ids if x in valid_set]
        return found if found else []

    planar_l2 = [op.op_id for op in library.l2_features if op.requires_port == "planar"]
    edge_l3 = [op.op_id for op in library.l3_finishes if op.requires_port == "edge"]

    n_concise = int(round(0.25 * n_samples))
    n_natural = int(round(0.30 * n_samples))
    n_hard = int(round(0.30 * n_samples))
    n_creative = max(1, n_samples - n_concise - n_natural - n_hard)

    plan: list[tuple[str, str, dict[str, Any]]] = []

    # 1. Concise regime (DeepCAD / Fusion360 concise public distribution)
    concise_l1 = _only_present(
        [
            "l1_b01_thin_plate_extrude",
            "l1_b02_prismatic_extrude",
            "l1_b03_stepped_dual_extrude",
            "l1_b07_revolved_stepped_hub",
        ],
        l1_ids,
    )
    for i in range(n_concise):
        plan.append((
            "concise",
            "concise_public",
            {
                "min_l2": 1,
                "max_l2": 1 if (i % 3 != 0) else 2,
                "try_l3": True,
                "l3_prob": 0.55,
                "max_faces": 55,
                "preferred_l1_ids": concise_l1,
                "preferred_l2_ids": planar_l2,
                "preferred_l3_ids": edge_l3,
            },
        ))

    # 2. Natural industrial regime (balanced thin / medium / blocky)
    thin_l1 = _only_present(["l1_b01_thin_plate_extrude"], l1_ids)
    med_l1 = _only_present(
        [
            "l1_b02_prismatic_extrude",
            "l1_b03_stepped_dual_extrude",
            "l1_b07_revolved_stepped_hub",
            "l1_b10_hollow_channel_frame",
        ],
        l1_ids,
    )
    blocky_l1 = _only_present(
        [
            "l1_b04_freeform_loft_duct",
            "l1_b05_swept_manifold_body",
            "l1_b06_multiview_intersect_sculpt",
            "l1_b08_twist_helical_body",
            "l1_b09_oblique_beveled_housing",
            "l1_b10_hollow_channel_frame",
        ],
        l1_ids,
    )
    thin_planar_l2 = _only_present(
        [
            "l2_f01_cbore_bolt_ring",
            "l2_f02_csk_rect_hole_array",
            "l2_f03_offset2d_stepped_pocket",
            "l2_f04_slotted_mount_cutouts",
            "l2_f05_spline_relief_pocket",
            "l2_f07_twin_mount_ears",
            "l2_f09_ellipse_port_collar",
            "l2_f10_vent_cooling_array",
        ],
        l2_ids,
    )
    for i in range(n_natural):
        sub = i % 3
        if sub == 0 and thin_l1:
            plan.append((
                "natural",
                "natural_thin",
                {
                    "min_l2": 1,
                    "max_l2": 2,
                    "try_l3": True,
                    "l3_prob": 0.70,
                    "max_faces": 150,
                    "preferred_l1_ids": thin_l1,
                    "preferred_l2_ids": thin_planar_l2 or planar_l2,
                },
            ))
        elif sub == 1:
            plan.append((
                "natural",
                "natural_medium",
                {
                    "min_l2": 2,
                    "max_l2": 3,
                    "try_l3": True,
                    "l3_prob": 0.80,
                    "max_faces": 175,
                    "preferred_l1_ids": med_l1,
                },
            ))
        else:
            plan.append((
                "natural",
                "natural_blocky",
                {
                    "min_l2": 2,
                    "max_l2": 3,
                    "try_l3": True,
                    "l3_prob": 0.85,
                    "max_faces": 185,
                    "preferred_l1_ids": blocky_l1,
                },
            ))

    # 3. Hard-80 8-tier targeted regime
    hard_recipes: list[tuple[str, dict[str, Any]]] = [
        (
            "hard_01_oblique",
            {
                "min_l2": 3,
                "max_l2": 4,
                "try_l3": True,
                "l3_prob": 0.90,
                "max_faces": 195,
                "preferred_l1_ids": _only_present(
                    ["l1_b09_oblique_beveled_housing", "l1_b06_multiview_intersect_sculpt", "l1_b04_freeform_loft_duct"],
                    l1_ids,
                ),
                "require_l2_port_kinds": ["body_oblique", "planar"],
            },
        ),
        (
            "hard_02_loft_spline",
            {
                "min_l2": 3,
                "max_l2": 4,
                "try_l3": True,
                "l3_prob": 0.85,
                "max_faces": 195,
                "preferred_l1_ids": _only_present(
                    ["l1_b04_freeform_loft_duct", "l1_b08_twist_helical_body"],
                    l1_ids,
                ),
                "require_l2_ids": _only_present(["l2_f05_spline_relief_pocket"], l2_ids),
            },
        ),
        (
            "hard_03_sweep_manifold",
            {
                "min_l2": 3,
                "max_l2": 4,
                "try_l3": True,
                "l3_prob": 0.85,
                "max_faces": 195,
                "preferred_l1_ids": _only_present(
                    ["l1_b05_swept_manifold_body", "l1_b09_oblique_beveled_housing", "l1_b03_stepped_dual_extrude"],
                    l1_ids,
                ),
                "require_l2_ids": _only_present(["l2_f15_swept_bypass_tube"], l2_ids),
            },
        ),
        (
            "hard_04_revolve_spoked",
            {
                "min_l2": 3,
                "max_l2": 4,
                "try_l3": True,
                "l3_prob": 0.85,
                "max_faces": 195,
                "preferred_l1_ids": _only_present(["l1_b07_revolved_stepped_hub"], l1_ids),
                "require_l2_ids": _only_present(["l2_f14_radial_spokes_or_fins"], l2_ids),
            },
        ),
        (
            "hard_05_shell_cavity",
            {
                "min_l2": 3,
                "max_l2": 4,
                "try_l3": True,
                "l3_prob": 0.85,
                "max_faces": 195,
                "preferred_l1_ids": _only_present(
                    ["l1_b02_prismatic_extrude", "l1_b03_stepped_dual_extrude", "l1_b09_oblique_beveled_housing", "l1_b10_hollow_channel_frame"],
                    l1_ids,
                ),
                "require_l2_port_kinds": ["body_shell", "body_oblique"],
            },
        ),
        (
            "hard_06_multiview_sculpt",
            {
                "min_l2": 3,
                "max_l2": 4,
                "try_l3": True,
                "l3_prob": 0.85,
                "max_faces": 195,
                "preferred_l1_ids": _only_present(
                    ["l1_b06_multiview_intersect_sculpt", "l1_b04_freeform_loft_duct", "l1_b08_twist_helical_body"],
                    l1_ids,
                ),
                "require_l2_port_kinds": ["body_sculpt", "planar"],
            },
        ),
        (
            "hard_07_3axis_mech",
            {
                "min_l2": 3,
                "max_l2": 4,
                "try_l3": True,
                "l3_prob": 0.90,
                "max_faces": 195,
                "preferred_l1_ids": _only_present(
                    ["l1_b10_hollow_channel_frame", "l1_b09_oblique_beveled_housing", "l1_b03_stepped_dual_extrude"],
                    l1_ids,
                ),
                "require_l2_port_kinds": ["body_cross_axis", "planar", "planar"],
            },
        ),
        (
            "hard_08_hybrid_rare",
            {
                "min_l2": 3,
                "max_l2": 4,
                "try_l3": True,
                "l3_prob": 0.90,
                "max_faces": 195,
                "preferred_l1_ids": _only_present(
                    ["l1_b08_twist_helical_body", "l1_b04_freeform_loft_duct", "l1_b07_revolved_stepped_hub", "l1_b05_swept_manifold_body"],
                    l1_ids,
                ),
                "require_l2_ids": _only_present(
                    ["l2_f03_offset2d_stepped_pocket", "l2_f09_ellipse_port_collar"],
                    l2_ids,
                )[:1],
            },
        ),
    ]
    for i in range(n_hard):
        sub_name, cfg = hard_recipes[i % len(hard_recipes)]
        plan.append(("hard", sub_name, dict(cfg)))

    # 4. Creative unconstrained cross-class OOD regime
    for i in range(n_creative):
        plan.append((
            "creative",
            "creative_ood",
            {
                "min_l2": 2,
                "max_l2": 4,
                "try_l3": True,
                "l3_prob": 0.85,
                "max_faces": 195,
                "preferred_l3_ids": list(l3_ids) if l3_ids else [],
            },
        ))

    return plan


def _worker_compose_preview(args: tuple[str, int, str, str, dict[str, Any], float]) -> dict[str, Any]:
    lib_dir, seed, regime, sub_regime, regime_cfg, timeout_s = args
    lib = _get_worker_library(lib_dir)
    rng = random.Random(seed)
    attempts: list[dict[str, Any]] = []

    prog = compose_one(rng, lib, regime_cfg, timeout_s=timeout_s, trace_attempts=attempts)
    if prog is None or prog.exec_result is None or prog.exec_result.shape is None:
        return {
            "ok": False,
            "seed": seed,
            "regime": regime,
            "sub_regime": sub_regime,
            "reason": "compose_failed",
            "attempts": attempts,
        }

    geo = extract_brep_descriptors(prog.exec_result.shape)
    if geo is None:
        return {
            "ok": False,
            "seed": seed,
            "regime": regime,
            "sub_regime": sub_regime,
            "reason": "brep_desc_failed",
            "attempts": attempts,
        }
    cd = extract_code_descriptors(prog.code)
    grid = voxelize_32(prog.exec_result.shape, seed=0)
    if grid is None:
        return {
            "ok": False,
            "seed": seed,
            "regime": regime,
            "sub_regime": sub_regime,
            "reason": "vox_failed",
            "attempts": attempts,
        }

    packed = np.packbits(grid.reshape(-1)).astype(np.uint8)
    tiers = classify_hard80_tiers_detailed(geo, cd)
    bcell = behavior_cell(geo, cd)

    return {
        "ok": True,
        "seed": seed,
        "regime": regime,
        "sub_regime": sub_regime,
        "code": prog.code,
        "linear_params": prog.linear_params,
        "ops_used": prog.ops_used,
        "r100_rel_err": prog.r100_report.get("r100_rel_err"),
        "datum_origin_gap": prog.r100_report.get("datum_origin_gap"),
        "geo": geo,
        "code_desc": cd,
        "hard80_strict": tiers["strict_tiers"],
        "hard80_geo": tiers["geo_tiers"],
        "behavior_cell": list(bcell),
        "packed_vox": packed,
        "attempts": attempts,
    }


def _compute_bench_knn_coverage(
    valid_items: list[dict[str, Any]],
    bench_vox_path: Path,
) -> dict[str, Any]:
    if not valid_items or not bench_vox_path.is_file():
        return {}
    vz = np.load(str(bench_vox_path), allow_pickle=True)
    synth_packed = np.stack([it["packed_vox"] for it in valid_items], axis=0)
    out: dict[str, Any] = {}
    for bname in BENCH_NAMES:
        key = f"{bname}_packed"
        if key not in vz:
            continue
        b_packed = np.asarray(vz[key], dtype=np.uint8)
        iou_mat = compute_oh48_max_iou_matrix(b_packed, synth_packed, chunk_a=32)
        nn_ious = iou_mat.max(axis=1)
        out[bname] = {
            "n_bench": int(len(b_packed)),
            "nn_iou_mean": round(float(nn_ious.mean()), 4),
            "nn_iou_p25": round(float(np.quantile(nn_ious, 0.25)), 4),
            "nn_iou_p50": round(float(np.quantile(nn_ious, 0.50)), 4),
            "nn_iou_p75": round(float(np.quantile(nn_ious, 0.75)), 4),
            "nn_iou_p90": round(float(np.quantile(nn_ious, 0.90)), 4),
            "cov_ge_060": round(float(np.mean(nn_ious >= 0.60)), 4),
            "cov_ge_065": round(float(np.mean(nn_ious >= 0.65)), 4),
            "cov_ge_070": round(float(np.mean(nn_ious >= 0.70)), 4),
            "cov_ge_075": round(float(np.mean(nn_ious >= 0.75)), 4),
            "cov_ge_080": round(float(np.mean(nn_ious >= 0.80)), 4),
        }
    return out


# Catalog of clean Wave-2 deficit-targeted operator templates keyed by deficit target
_TIER_WAVE2_TEMPLATES: dict[str, dict[str, Any]] = {
    "01_oblique_multi_axis": {
        "op_id": "l2_w2_oblique_manifold_ports",
        "layer": "L2",
        "requires_port": "body_oblique",
        "prefix": "obprt",
        "keywords": ["Plane", "transformed", "polygon", "chamfer"],
        "target_tiers": ["01_oblique_multi_axis"],
        "required_tokens": ["cq.Plane("],
        "design_goal": (
            "Add an asymmetric multi-faceted oblique manifold port cluster (2-3 tilted cylindrical/polygonal "
            "nozzle bosses on distinct non-cardinal `cq.Plane` normals at 24-50 deg tilt around the host body, "
            "each with a coaxial blind bore and beveled end flange) deeply anchored inside the host body so "
            "`oblique_area`, `n_dirs`, and `h_dir` jump cleanly across all 5 canonical hosts."
        ),
    },
    "02_freeform_loft_spline": {
        "op_id": "l1_w2_multisection_spline_shroud",
        "layer": "L1",
        "consumes_l0": None,
        "prefix": "shrd",
        "keywords": ["loft", "spline", "ellipse"],
        "target_tiers": ["02_freeform_loft_spline"],
        "required_tokens": [[".loft(", "makeLoft("], ".spline("],
        "design_goal": (
            "Build a freeform 3-station organic aerodynamic shroud / turbine intake housing using periodic "
            "closed `.spline()` cross-sections (16-20 control points with asymmetric lobed/flared transition "
            "and lateral center shift) lofted smoothly with `.loft(ruled=False)`, keeping clean flat planar "
            "end ports (`>Z` and `<Z`) and `(0,0,0)` inside the bounding box. Produces rich `ff_faces >= 4` and `ff_edge >= 0.25`."
        ),
    },
    "03_sweep_torus_manifold": {
        "op_id": "l2_w2_dual_bend_sweep_arm",
        "layer": "L2",
        "requires_port": "body_cross_axis",
        "prefix": "swarm",
        "keywords": ["sweep", "tangentArcPoint", "threePointArc", "revolve"],
        "target_tiers": ["03_sweep_torus_manifold"],
        "required_tokens": [".sweep("],
        "design_goal": (
            "Add a macro-scale dual-bend tubular `.sweep()` manifold arm / arched crossover conduit whose "
            "circular cross-section sweeps smoothly along a tangent-arc S-bend or 180-deg arch path anchored "
            "deeply inside the host body at `(port.cx, port.cy, port.cz)` and re-entering or terminating in "
            "a bolted flange collar (bend radius >= 2.2 * tube_r so zero self-intersection!). Produces high `torus_faces` and `h_dir`."
        ),
    },
    "04_revolve_spoked_hub": {
        "op_id": "l1_w2_revolved_spoked_rotor",
        "layer": "L1",
        "consumes_l0": None,
        "prefix": "rotor",
        "keywords": ["revolve", "polarArray", "spline", "intersect"],
        "target_tiers": ["04_revolve_spoked_hub"],
        "required_tokens": [".revolve("],
        "design_goal": (
            "Build a stepped industrial pulley/flywheel/rotor base body using `.revolve(360, ...)` around Z "
            "with recessed web grooves, thick outer rim, and central hub collar (keeping flat top/bottom planar "
            "ports and `(0,0,0)` inside bbox), PLUS a `for`-loop radial array of 4-6 lightening windows or "
            "curved stiffening spokes intersecting the web to drive `04_revolve_spoked_hub` (`n_dirs >= 11`, `faces` 55-120)."
        ),
    },
    "05_shell_cavity_housing": {
        "op_id": "l1_w2_ribbed_shell_enclosure",
        "layer": "L1",
        "consumes_l0": None,
        "prefix": "encl",
        "keywords": ["shell", "fillet", "mirror", "rect"],
        "target_tiers": ["05_shell_cavity_housing"],
        "required_tokens": [".shell("],
        "design_goal": (
            "Build a stepped industrial electronics/gearbox enclosure core with chamfered/beveled outer "
            "shoulders and mounting feet, hollowed cleanly via `.faces('>Z').shell(-wall_t)` into a thin-walled "
            "open cavity (`solid_fill <= 0.42`, `h_dir >= 1.9`) while preserving clean flat planar mounting faces "
            "on `<Z` and exterior side walls for downstream L2 attachments."
        ),
    },
    "06_multiview_sculpt": {
        "op_id": "l2_w2_spline_multiview_sculpt",
        "layer": "L2",
        "requires_port": "body_sculpt",
        "prefix": "msclp",
        "keywords": ["intersect", "spline", "threePointArc"],
        "target_tiers": ["06_multiview_sculpt"],
        "required_tokens": [".intersect(", [".spline(", ".threePointArc("]],
        "design_goal": (
            "Perform a smooth curved multi-view `.intersect()` silhouette sculpt on the host body using an "
            "orthogonal `XZ` or `YZ` profile whose upper crown and side cheeks are defined by a smooth `.spline()` "
            "or `.threePointArc()` contour enclosing the lower base cleanly (trimming 15-35% of upper/side volume "
            "while leaving flat bottom at `port.zmin` and creating rich curved `ff_faces` and `ff_edge`)."
        ),
    },
    "07_prismatic_3axis_mech": {
        "op_id": "l2_w2_3axis_cnc_port_block",
        "layer": "L2",
        "requires_port": "body_cross_axis",
        "prefix": "cncbx",
        "keywords": ["cut", "chamfer", "box", "cboreHole", "rarray"],
        "target_tiers": ["07_prismatic_3axis_mech"],
        "required_tokens": [".cut(", ".union("],
        "design_goal": (
            "Add genuine 3-axis CNC machined features across BOTH `XZ` and `YZ` orthogonal workplanes "
            "(stepped side mounting pads with bevels fused cleanly into the host body plus orthogonal side "
            "pockets, cross-bores, and counterbored/slotted fastener cuts) to push `n_ax >= 3`, `n_bools`, and `h_dir >= 2.2`."
        ),
    },
    "08_hybrid_rare_ops": {
        "op_id": "l2_w2_hybrid_ellipse_offset_boss",
        "layer": "L2",
        "requires_port": "planar",
        "prefix": "hybfl",
        "keywords": ["ellipse", "offset2D", "cboreHole", "cskHole"],
        "target_tiers": ["08_hybrid_rare_ops"],
        "required_tokens": [".ellipse(", ".offset2D("],
        "design_goal": (
            "On `port.wp_expr`, build a hybrid oval gasket flange collar directly extruded from `.ellipse(rx, ry)` "
            "with a stepped recessed lip created via `.offset2D(-lip_w)` and concentric oval/circular bore cut "
            "(cleanly combining `ellipse` + `offset2D` on planar faces without any negative-Z overlap hacks)."
        ),
    },
}


def _build_wave2_deficit_specs(
    *,
    aspect_fracs: dict[str, float],
    rare_op_doc_freq: dict[str, float],
    strict_tier_counts: dict[str, int],
    geo_tier_counts: dict[str, int],
    bench_cov: dict[str, Any],
    per_op_mount_stats: dict[str, Any],
    all_seeds: list[dict[str, Any]],
    existing_op_ids: set[str],
) -> list[dict[str, Any]]:
    """Generate 4 closed-loop Wave-2 deficit-targeted operator specs from Wave-1 diagnostics."""
    specs: list[dict[str, Any]] = []
    chosen_ids: set[str] = set(existing_op_ids)
    used_tiers: set[str] = set()

    def _finalize_spec(
        raw: dict[str, Any],
        deficit_tag: str,
        deficit_evidence: dict[str, Any],
    ) -> dict[str, Any]:
        op_id = raw["op_id"]
        if op_id in chosen_ids:
            op_id = f"{op_id}_v2"
        chosen_ids.add(op_id)
        matched_seeds = select_seeds_for_op(
            all_seeds,
            keywords=raw.get("keywords"),
            target_tiers=raw.get("target_tiers"),
            max_seeds=2,
        )
        fallback_seeds = select_seeds_for_op(
            all_seeds,
            keywords=raw.get("keywords"),
            target_tiers=None,
            max_seeds=4,
        )
        fb_filtered = [s for s in fallback_seeds if s["uuid"] not in {m["uuid"] for m in matched_seeds}][:2]
        out = {
            **raw,
            "op_id": op_id,
            "wave": 2,
            "deficit_tag": deficit_tag,
            "deficit_evidence": deficit_evidence,
            "seed_uuids": [s["uuid"] for s in matched_seeds],
            "fallback_seed_uuids": [s["uuid"] for s in fb_filtered],
        }
        return out

    # --- Slots 1 & 2: Two lowest-covered Hard-80 tiers (ranked by strict hits, then geo hits) ---
    ranked_tiers = sorted(
        HARD80_TIERS,
        key=lambda t: (strict_tier_counts.get(t, 0), geo_tier_counts.get(t, 0), t),
    )
    for tier in ranked_tiers:
        if len(specs) >= 2:
            break
        tmpl = _TIER_WAVE2_TEMPLATES.get(tier)
        if tmpl is None:
            continue
        used_tiers.add(tier)
        raw = dict(tmpl)
        raw["extra_notes"] = (
            f"CLOSED-LOOP WAVE-2 DEFICIT TARGET: Hard-80 tier `{tier}` had only "
            f"{strict_tier_counts.get(tier, 0)} strict hits and {geo_tier_counts.get(tier, 0)} geo hits "
            f"in Wave-1 preview composition."
        )
        specs.append(
            _finalize_spec(
                raw,
                deficit_tag=f"hard80_tier:{tier}",
                deficit_evidence={
                    "tier": tier,
                    "wave1_strict_hits": strict_tier_counts.get(tier, 0),
                    "wave1_geo_hits": geo_tier_counts.get(tier, 0),
                    "all_strict_hits": strict_tier_counts,
                    "all_geo_hits": geo_tier_counts,
                },
            )
        )

    # --- Slot 3: Lowest-covered rare CadQuery ops among the 18 tracked ops ---
    rare_candidates = [
        "twistExtrude",
        "shell",
        "offset2D",
        "ellipse",
        "cskHole",
        "cboreHole",
        "slot2D",
        "sweep",
        "loft",
        "revolve",
        "mirror",
        "spline",
        "intersect",
        "Plane",
        "polarArray",
        "rarray",
        "fillet",
        "chamfer",
    ]
    ranked_rare = sorted(rare_candidates, key=lambda op: (rare_op_doc_freq.get(op, 0.0), rare_candidates.index(op)))
    top_rare = ranked_rare[:3]
    r0 = top_rare[0]

    if r0 == "twistExtrude":
        rare_raw = {
            "op_id": "l2_w2_twisted_flute_column",
            "layer": "L2",
            "requires_port": "planar",
            "prefix": "twcol",
            "keywords": ["twistExtrude", "polygon", "circle"],
            "target_tiers": ["08_hybrid_rare_ops"],
            "required_tokens": [".twistExtrude("],
            "design_goal": (
                "On `port.wp_expr`, extrude a crisp fluted helical collar/knurled boss directly from the face "
                "using `.polygon(n_sides, boss_d).twistExtrude(boss_h, twist_deg)` (with a clean centered bore "
                "cut afterward) to boost `twistExtrude` coverage across planar hosts with high mount reliability."
            ),
        }
    elif r0 == "shell":
        rare_raw = {
            "op_id": "l2_w2_shelled_cup_hood",
            "layer": "L2",
            "requires_port": "planar",
            "prefix": "shcup",
            "keywords": ["shell", "rect", "circle"],
            "target_tiers": ["05_shell_cavity_housing"],
            "required_tokens": [".shell("],
            "design_goal": (
                "Build a thin-walled hollow rectangular/cylindrical protective hood/cup on `port.wp_expr` by "
                "creating a clean standalone solid cupped with `.faces('>Z').shell(-wall_t)` (or open-top shelled "
                "boss) and fusing cleanly onto `port.wp_expr` so `.shell()` triggers reliably even on complex hosts."
            ),
        }
    elif r0 in ("cskHole", "cboreHole", "rarray", "polarArray"):
        hole_op = "cskHole" if rare_op_doc_freq.get("cskHole", 0.0) <= rare_op_doc_freq.get("cboreHole", 0.0) else "cboreHole"
        rare_raw = {
            "op_id": f"l2_w2_{hole_op.lower()}_flange_pad",
            "layer": "L2",
            "requires_port": "planar",
            "prefix": "fstpd",
            "keywords": [hole_op, "polarArray", "rarray", "slot2D"],
            "target_tiers": ["07_prismatic_3axis_mech"],
            "required_tokens": [f".{hole_op}("],
            "design_goal": (
                f"On `port.wp_expr`, extrude a clean rectangular/octagonal mounting pad directly from the face "
                f"and drill a symmetric fastener pattern using `.{hole_op}(...)` (with `.rarray(...)` or `.polarArray(...)`) "
                f"clamped safely inside 0.72 * port.inscribed_r and port.depth_avail."
            ),
        }
    elif r0 in ("offset2D", "ellipse"):
        rare_raw = {
            "op_id": "l2_w2_offset_ellipse_gasket",
            "layer": "L2",
            "requires_port": "planar",
            "prefix": "elgsk",
            "keywords": ["ellipse", "offset2D", "slot2D"],
            "target_tiers": ["08_hybrid_rare_ops"],
            "required_tokens": [".ellipse(", ".offset2D("],
            "design_goal": (
                "On `port.wp_expr`, build a recessed oval gasket flange combining `.ellipse(rx, ry)` extruded "
                "directly from the face and an inner stepped relief cut using `.offset2D(-wall_w)` (zero overlap hacks)."
            ),
        }
    elif r0 == "mirror":
        rare_raw = {
            "op_id": "l2_w2_mirrored_cheek_lugs",
            "layer": "L2",
            "requires_port": "body_cross_axis",
            "prefix": "mrlug",
            "keywords": ["mirror", "cboreHole", "slot2D"],
            "target_tiers": ["07_prismatic_3axis_mech"],
            "required_tokens": [".mirror("],
            "design_goal": (
                "Add symmetric mirrored side mounting cheek lugs with bolt bores on `+X/-X` or `+Y/-Y` of the host "
                "body built cleanly using `.mirror(mirrorPlane=..., union=True)` on a lug solid before unioning "
                "with `result`, ensuring genuine bilateral symmetry and high mount reliability."
            ),
        }
    else:
        rare_raw = {
            "op_id": "l2_w2_rare_op_combo_flange",
            "layer": "L2",
            "requires_port": "planar",
            "prefix": "rcmb",
            "keywords": list(top_rare),
            "target_tiers": ["08_hybrid_rare_ops"],
            "required_tokens": [f".{r0}("] if r0 != "Plane" else ["cq.Plane("],
            "design_goal": (
                f"On `port.wp_expr`, build a clean industrial feature authentically using `{top_rare[0]}` "
                f"(and optionally `{top_rare[1]}`) sized strictly inside 0.75 * port.inscribed_r."
            ),
        }

    rare_raw["extra_notes"] = (
        f"CLOSED-LOOP WAVE-2 RARE-OP DEFICIT TARGET: Lowest Wave-1 rare-op frequencies were "
        f"{ {k: rare_op_doc_freq.get(k, 0.0) for k in top_rare} }."
    )
    specs.append(
        _finalize_spec(
            rare_raw,
            deficit_tag=f"rare_ops:{'+'.join(top_rare[:2])}",
            deficit_evidence={
                "rarest_ops": {k: rare_op_doc_freq.get(k, 0.0) for k in ranked_rare[:6]},
            },
        )
    )

    # --- Slot 4: Aspect ratio deficit (esp. thin) OR 3rd-lowest Hard-80 tier / public benchmark coverage ---
    thin_frac = float(aspect_fracs.get("thin", 0.0))
    if thin_frac < 0.22:
        slot4_raw = {
            "op_id": "l1_w2_thin_slotted_sheet_plate",
            "layer": "L1",
            "consumes_l0": "profile_1",
            "prefix": "shplt",
            "require_thin": True,
            "keywords": ["slot2D", "extrude", "fillet", "mirror"],
            "target_tiers": ["natural"],
            "design_goal": (
                "Extrude a thin industrial sheet-metal mounting plate / gusseted flange directly from the L0 "
                "`profile_1` contour (`min_ext / max_ext` strictly in `[0.045, 0.125]` on EVERY seed!) with a "
                "subtle stamped stiffening step or lightening cutout while keeping clean large top/bottom `PlanarPort`s."
            ),
            "extra_notes": (
                f"CLOSED-LOOP WAVE-2 ASPECT DEFICIT TARGET: Wave-1 `thin` fraction was {thin_frac:.3f} "
                f"(target ~0.333; full aspect fracs={aspect_fracs}). Keep thickness strictly < 0.125 * max_span!"
            ),
        }
        specs.append(
            _finalize_spec(
                slot4_raw,
                deficit_tag="aspect_bucket:thin",
                deficit_evidence={"wave1_aspect_fracs": aspect_fracs, "target_thin": 0.3333},
            )
        )
    else:
        # Pick 3rd-lowest Hard-80 tier not already used
        next_tier = next((t for t in ranked_tiers if t not in used_tiers and t in _TIER_WAVE2_TEMPLATES), ranked_tiers[2])
        tmpl4 = dict(_TIER_WAVE2_TEMPLATES[next_tier])
        tmpl4["extra_notes"] = (
            f"CLOSED-LOOP WAVE-2 DEFICIT TARGET (3rd lowest Hard-80 tier): `{next_tier}` had "
            f"{strict_tier_counts.get(next_tier, 0)} strict / {geo_tier_counts.get(next_tier, 0)} geo hits "
            f"(bench_cov={ {k: v.get('nn_iou_p50') for k, v in bench_cov.items()} })."
        )
        specs.append(
            _finalize_spec(
                tmpl4,
                deficit_tag=f"hard80_tier:{next_tier}",
                deficit_evidence={
                    "tier": next_tier,
                    "wave1_strict_hits": strict_tier_counts.get(next_tier, 0),
                    "wave1_geo_hits": geo_tier_counts.get(next_tier, 0),
                    "bench_p50": {k: v.get("nn_iou_p50") for k, v in bench_cov.items()},
                },
            )
        )

    return specs


def analyze_wave1_deficits(
    *,
    library_dir: str | Path,
    bench_profiles_path: str | Path,
    bench_voxels_path: str | Path,
    all_seeds: list[dict[str, Any]],
    out_path: str | Path,
    n_samples: int = 300,
    max_workers: int = 20,
    timeout_s: float = 14.0,
    base_seed: int = 50000,
) -> dict[str, Any]:
    """Run a 300-sample multi-regime Wave-1 preview composition and compute full deficits + 4 Wave-2 specs."""
    lib_dir = Path(library_dir).resolve()
    library = OperatorLibrary.load_from_dir(lib_dir)
    existing_op_ids = {op.op_id for op in library.all_operators()}

    plan = build_preview_regime_plan(library, n_samples=n_samples)
    jobs = [
        (str(lib_dir), base_seed + idx, reg, sub, cfg, timeout_s)
        for idx, (reg, sub, cfg) in enumerate(plan)
    ]

    t0 = time.monotonic()
    valid_items: list[dict[str, Any]] = []
    fail_reasons: Counter[str] = Counter()
    regime_attempts: Counter[str] = Counter()
    regime_valid: Counter[str] = Counter()
    op_mount_attempts: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"layer": "", "attempted": 0, "succeeded": 0, "fail_reasons": Counter()}
    )

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(max_workers, 24), mp_context=ctx) as ex:
        futs = [(job[2], ex.submit(_worker_compose_preview, job)) for job in jobs]
        for reg, fut in futs:
            regime_attempts[reg] += 1
            try:
                res = fut.result(timeout=max(60.0, timeout_s * 6.0))
            except FuturesTimeoutError:
                fail_reasons["future_timeout"] += 1
                continue
            except Exception as exc:
                fail_reasons[f"exc:{type(exc).__name__}"] += 1
                continue

            for att in res.get("attempts") or []:
                oid = str(att.get("op_id") or "")
                if not oid:
                    continue
                st = op_mount_attempts[oid]
                st["layer"] = str(att.get("layer") or st["layer"])
                st["attempted"] += 1
                if att.get("ok"):
                    st["succeeded"] += 1
                else:
                    st["fail_reasons"][str(att.get("reason") or "fail")] += 1

            if res.get("ok"):
                valid_items.append(res)
                regime_valid[reg] += 1
            else:
                fail_reasons[str(res.get("reason") or "unknown")] += 1

    elapsed_s = round(time.monotonic() - t0, 2)
    n_val = len(valid_items)

    # 1. Aspect ratio distribution
    aspect_counts = Counter(str(it["geo"].get("aspect_bucket")) for it in valid_items)
    aspect_fracs = {a: round(aspect_counts.get(a, 0) / max(n_val, 1), 4) for a in ("thin", "medium", "blocky")}

    # 2. 8 Hard-80 tier coverage (strict & geo)
    strict_tier_counts = {t: 0 for t in HARD80_TIERS}
    geo_tier_counts = {t: 0 for t in HARD80_TIERS}
    for it in valid_items:
        for t in it.get("hard80_strict", []):
            if t in strict_tier_counts:
                strict_tier_counts[t] += 1
        for t in it.get("hard80_geo", []):
            if t in geo_tier_counts:
                geo_tier_counts[t] += 1

    # 3. 18 rare-op coverage
    bp = json.loads(Path(bench_profiles_path).read_text(encoding="utf-8")) if Path(bench_profiles_path).is_file() else {}
    benchmarks = bp.get("benchmarks") or {}
    nat_bp = benchmarks.get("grabcad_natural") or {}
    h80_bp = benchmarks.get("grabcad_hard80") or {}
    nat_freq = nat_bp.get("api_doc_freq") or {}
    h80_freq = h80_bp.get("api_doc_freq") or {}

    op_hits: Counter[str] = Counter()
    for it in valid_items:
        code = it.get("code", "")
        cd_ops = (it.get("code_desc") or {}).get("ops") or {}
        for op in RARE_OPS_18:
            if _op_present_18(op, code, cd_ops):
                op_hits[op] += 1
    rare_op_doc_freq = {op: round(op_hits[op] / max(n_val, 1), 4) for op in RARE_OPS_18}
    rare_op_report = {
        op: {
            "wave1_count": int(op_hits[op]),
            "wave1_freq": rare_op_doc_freq[op],
            "nat_ref": nat_freq.get("cbore/cskHole" if op in ("cboreHole", "cskHole") else op),
            "h80_ref": h80_freq.get("cbore/cskHole" if op in ("cboreHole", "cskHole") else op),
        }
        for op in RARE_OPS_18
    }

    # 4. 4 real-benchmark Oh48 k-NN coverage
    bench_cov = _compute_bench_knn_coverage(valid_items, Path(bench_voxels_path))

    # 5. Per-operator mount success rate & usage counts
    op_final_usage: Counter[str] = Counter()
    for it in valid_items:
        for step in it.get("ops_used") or []:
            oid = step.get("op_id")
            if oid:
                op_final_usage[str(oid)] += 1

    per_op_mount_stats: dict[str, Any] = {}
    for op in library.all_operators():
        oid = op.op_id
        st = op_mount_attempts.get(oid)
        att_n = int(st["attempted"]) if st else 0
        ok_n = int(st["succeeded"]) if st else 0
        per_op_mount_stats[oid] = {
            "layer": op.layer,
            "attempted": att_n,
            "succeeded": ok_n,
            "mount_rate": round(ok_n / att_n, 4) if att_n > 0 else None,
            "used_in_valid_parts": int(op_final_usage[oid]),
            "top_fails": dict(st["fail_reasons"].most_common(3)) if st else {},
        }

    geo_q = {
        "faces": _quantiles([float(it["geo"]["faces"]) for it in valid_items]),
        "min_ext": _quantiles([float(it["geo"]["min_ext"]) for it in valid_items]),
        "h_dir": _quantiles([float(it["geo"]["h_dir"]) for it in valid_items]),
        "curved_ratio": _quantiles([float(it["geo"]["curved_ratio"]) for it in valid_items]),
        "oblique_area": _quantiles([float(it["geo"]["oblique_area"]) for it in valid_items]),
        "solid_fill": _quantiles([float(it["geo"]["solid_fill"]) for it in valid_items]),
    }

    wave2_specs = _build_wave2_deficit_specs(
        aspect_fracs=aspect_fracs,
        rare_op_doc_freq=rare_op_doc_freq,
        strict_tier_counts=strict_tier_counts,
        geo_tier_counts=geo_tier_counts,
        bench_cov=bench_cov,
        per_op_mount_stats=per_op_mount_stats,
        all_seeds=all_seeds,
        existing_op_ids=existing_op_ids,
    )

    uniq_ast = len({(it.get("code_desc") or {}).get("canonical_ast_hash") for it in valid_items if (it.get("code_desc") or {}).get("canonical_ast_hash")})
    uniq_cells = len({tuple(it.get("behavior_cell") or ()) for it in valid_items})

    report: dict[str, Any] = {
        "preview_meta": {
            "library_dir": str(lib_dir),
            "n_operators_loaded": len(library.all_operators()),
            "counts_by_layer": {
                "L0_profile": len(library.l0_profiles),
                "L0_path": len(library.l0_paths),
                "L1": len(library.l1_bodies),
                "L2": len(library.l2_features),
                "L3": len(library.l3_finishes),
            },
            "attempted": len(jobs),
            "valid": n_val,
            "yield_rate": round(n_val / max(len(jobs), 1), 4),
            "by_regime": {
                reg: {
                    "attempted": int(regime_attempts[reg]),
                    "valid": int(regime_valid[reg]),
                    "yield_rate": round(regime_valid[reg] / max(regime_attempts[reg], 1), 4),
                }
                for reg in ("concise", "natural", "hard", "creative")
            },
            "fail_reasons": dict(fail_reasons),
            "unique_ast_hashes": uniq_ast,
            "unique_ast_ratio": round(uniq_ast / max(n_val, 1), 4),
            "unique_behavior_cells": uniq_cells,
            "elapsed_s": elapsed_s,
        },
        "aspect_distribution": {
            "counts": {a: int(aspect_counts.get(a, 0)) for a in ("thin", "medium", "blocky")},
            "fracs": aspect_fracs,
            "target_natural_fracs": {"thin": 0.3333, "medium": 0.3333, "blocky": 0.3333},
        },
        "geo_quantiles": geo_q,
        "rare_ops_18_coverage": rare_op_report,
        "hard80_tier_coverage": {
            "strict_counts": strict_tier_counts,
            "geo_counts": geo_tier_counts,
            "strict_tiers_hit": sum(1 for v in strict_tier_counts.values() if v > 0),
            "geo_tiers_hit": sum(1 for v in geo_tier_counts.values() if v > 0),
        },
        "benchmark_knn_coverage": bench_cov,
        "per_operator_mount_stats": per_op_mount_stats,
        "wave2_deficit_specs": wave2_specs,
    }

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Also keep preview items in-memory (stripped of packed_vox for lightweight return if caller wants sample scripts)
    report["_preview_samples"] = [
        {k: v for k, v in it.items() if k not in ("packed_vox", "attempts")}
        for it in valid_items
    ]
    return report
