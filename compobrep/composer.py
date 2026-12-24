"""CompoBRep Compositional Synthesizer + Dual-Space MAP-Elites Archive."""
from __future__ import annotations

import ast
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import os
from pathlib import Path
import random
import signal
import time
from typing import Any

import numpy as np

from .compiler import DesignDAG, NameRegistry, compile_dag
from .descriptors import (
    HARD80_TIERS,
    behavior_cell,
    classify_hard80_tiers_detailed,
    compute_oh48_max_iou_matrix,
    extract_brep_descriptors,
    extract_code_descriptors,
    voxelize_32,
)
from .modules.base_registry import load_base_modules
from .modules.feature_registry import load_feature_modules
from .ports import EnvelopePort, EdgePort, PlanarPort, PortBundle, extract_all_ports
from . import regime_a_grammar
from .witness import (
    ExecResult,
    audit_decorations,
    differential_witness,
    exec_cadquery_isolated,
    normalize_dag_to_r100_and_round,
)

REGIME_A = "regime_a_public"
REGIME_B = "regime_b_natural"
REGIME_C = "regime_c_hard"

REGIME_A_FEATURES: tuple[str, ...] = (
    "f06_coaxial_flange_bolt_ring",
    "f07_symmetric_mount_lugs",
    "f08_patterned_cbore_csk_holes",
    "f09_pocket_with_standoff_bosses",
    "f11_cross_axis_bore_keyway",
    "f12_stiffening_gusset_ribs",
    "f14_edge_fillet_chamfer_finish",
)

FINISH_FEATURE = "f14_edge_fillet_chamfer_finish"

R1_BASE_PREFIXES = {f"b{i:02d}" for i in range(1, 11)}
R1_FEAT_PREFIXES = {f"f{i:02d}" for i in range(1, 15)}

R2_THIN_B_FEATURES: tuple[str, ...] = (
    "f07_symmetric_mount_lugs",
    "f08_patterned_cbore_csk_holes",
    "f04_spline_contour_pocket",
    "f11_cross_axis_bore_keyway",
    "f13_rare_op_injector",
    "f14_edge_fillet_chamfer_finish",
)

R2_NATURAL_PRIORITY_FEATURES: tuple[str, ...] = (
    "f17_macro_multiview_chamfer_sculpt",
    "f10_multiview_silhouette_sculpt",
    "f08_patterned_cbore_csk_holes",
    "f07_symmetric_mount_lugs",
    "f11_cross_axis_bore_keyway",
    "f06_coaxial_flange_bolt_ring",
    "f12_stiffening_gusset_ribs",
    "f09_pocket_with_standoff_bosses",
    "f13_rare_op_injector",
    "f14_edge_fillet_chamfer_finish",
)

R2_MACRO_BOOSTERS: tuple[str, ...] = (
    "f15_macro_oblique_faceted_cluster",
    "f16_macro_3d_swept_manifold_arm",
    "f17_macro_multiview_chamfer_sculpt",
    "f01_oblique_angled_branch",
    "f02_swept_pipe_handle",
    "f03_lofted_transition_nozzle",
    "f05_radial_fins_or_spokes",
    "f10_multiview_silhouette_sculpt",
    "f13_rare_op_injector",
)

HIGH_ORDER_FEATURES: tuple[str, ...] = (
    "f01_oblique_angled_branch",
    "f02_swept_pipe_handle",
    "f03_lofted_transition_nozzle",
    "f04_spline_contour_pocket",
    "f05_radial_fins_or_spokes",
    "f06_coaxial_flange_bolt_ring",
    "f10_multiview_silhouette_sculpt",
    "f11_cross_axis_bore_keyway",
    "f12_stiffening_gusset_ribs",
    "f13_rare_op_injector",
    "f14_edge_fillet_chamfer_finish",
    "f15_macro_oblique_faceted_cluster",
    "f16_macro_3d_swept_manifold_arm",
    "f17_macro_multiview_chamfer_sculpt",
)

TIER_BASE_MAP: dict[str, tuple[str, ...]] = {
    "01_oblique_multi_axis": ("b05_oblique_yoke_bracket", "b07_structural_channel_frame"),
    "02_freeform_loft_spline": ("b03_loft_transition_duct", "b09_spline_organic_plate"),
    "03_sweep_torus_manifold": ("b04_sweep_elbow_manifold",),
    "04_revolve_spoked_hub": ("b08_spoked_wheel_hub", "b01_revolved_stepped_hub"),
    "05_shell_cavity_housing": ("b02_shell_rounded_housing",),
    "06_multiview_sculpt": ("b06_multiview_sculpted_body",),
    "07_prismatic_3axis_mech": ("b07_structural_channel_frame", "b05_oblique_yoke_bracket"),
    "08_hybrid_rare_ops": ("b10_hybrid_twist_branched_body", "b09_spline_organic_plate"),
}

TIER_BASE_MAP_R2: dict[str, tuple[str, ...]] = {
    "01_oblique_multi_axis": ("b12_multiaxis_poly_manifold_core", "b05_oblique_yoke_bracket", "b12_multiaxis_poly_manifold_core"),
    "02_freeform_loft_spline": ("b13_freeform_loft_sculpt_housing", "b03_loft_transition_duct", "b13_freeform_loft_sculpt_housing"),
    "03_sweep_torus_manifold": ("b12_multiaxis_poly_manifold_core", "b04_sweep_elbow_manifold", "b12_multiaxis_poly_manifold_core"),
    "04_revolve_spoked_hub": ("b08_spoked_wheel_hub", "b01_revolved_stepped_hub", "b08_spoked_wheel_hub"),
    "05_shell_cavity_housing": ("b13_freeform_loft_sculpt_housing", "b02_shell_rounded_housing"),
    "06_multiview_sculpt": ("b13_freeform_loft_sculpt_housing", "b06_multiview_sculpted_body", "b12_multiaxis_poly_manifold_core"),
    "07_prismatic_3axis_mech": ("b12_multiaxis_poly_manifold_core", "b07_structural_channel_frame", "b05_oblique_yoke_bracket"),
    "08_hybrid_rare_ops": ("b13_freeform_loft_sculpt_housing", "b10_hybrid_twist_branched_body", "b12_multiaxis_poly_manifold_core"),
}

TIER_SYNERGY_FEATURES: dict[str, tuple[str, ...]] = {
    "01_oblique_multi_axis": (
        "f01_oblique_angled_branch",
        "f11_cross_axis_bore_keyway",
        "f12_stiffening_gusset_ribs",
        "f02_swept_pipe_handle",
        "f07_symmetric_mount_lugs",
        "f14_edge_fillet_chamfer_finish",
    ),
    "02_freeform_loft_spline": (
        "f03_lofted_transition_nozzle",
        "f04_spline_contour_pocket",
        "f10_multiview_silhouette_sculpt",
        "f13_rare_op_injector",
        "f01_oblique_angled_branch",
        "f14_edge_fillet_chamfer_finish",
    ),
    "03_sweep_torus_manifold": (
        "f02_swept_pipe_handle",
        "f01_oblique_angled_branch",
        "f06_coaxial_flange_bolt_ring",
        "f13_rare_op_injector",
        "f03_lofted_transition_nozzle",
        "f14_edge_fillet_chamfer_finish",
    ),
    "04_revolve_spoked_hub": (
        "f05_radial_fins_or_spokes",
        "f06_coaxial_flange_bolt_ring",
        "f10_multiview_silhouette_sculpt",
        "f11_cross_axis_bore_keyway",
        "f01_oblique_angled_branch",
        "f14_edge_fillet_chamfer_finish",
    ),
    "05_shell_cavity_housing": (
        "f09_pocket_with_standoff_bosses",
        "f08_patterned_cbore_csk_holes",
        "f11_cross_axis_bore_keyway",
        "f12_stiffening_gusset_ribs",
        "f01_oblique_angled_branch",
        "f14_edge_fillet_chamfer_finish",
    ),
    "06_multiview_sculpt": (
        "f10_multiview_silhouette_sculpt",
        "f04_spline_contour_pocket",
        "f03_lofted_transition_nozzle",
        "f01_oblique_angled_branch",
        "f13_rare_op_injector",
        "f14_edge_fillet_chamfer_finish",
    ),
    "07_prismatic_3axis_mech": (
        "f11_cross_axis_bore_keyway",
        "f12_stiffening_gusset_ribs",
        "f08_patterned_cbore_csk_holes",
        "f07_symmetric_mount_lugs",
        "f09_pocket_with_standoff_bosses",
        "f14_edge_fillet_chamfer_finish",
    ),
    "08_hybrid_rare_ops": (
        "f13_rare_op_injector",
        "f03_lofted_transition_nozzle",
        "f02_swept_pipe_handle",
        "f04_spline_contour_pocket",
        "f05_radial_fins_or_spokes",
        "f14_edge_fillet_chamfer_finish",
    ),
}

TIER_SYNERGY_FEATURES_R2: dict[str, tuple[str, ...]] = {
    "01_oblique_multi_axis": (
        "f15_macro_oblique_faceted_cluster",
        "f17_macro_multiview_chamfer_sculpt",
        "f01_oblique_angled_branch",
        "f11_cross_axis_bore_keyway",
        "f16_macro_3d_swept_manifold_arm",
        "f14_edge_fillet_chamfer_finish",
    ),
    "02_freeform_loft_spline": (
        "f16_macro_3d_swept_manifold_arm",
        "f15_macro_oblique_faceted_cluster",
        "f17_macro_multiview_chamfer_sculpt",
        "f03_lofted_transition_nozzle",
        "f04_spline_contour_pocket",
        "f14_edge_fillet_chamfer_finish",
    ),
    "03_sweep_torus_manifold": (
        "f16_macro_3d_swept_manifold_arm",
        "f15_macro_oblique_faceted_cluster",
        "f02_swept_pipe_handle",
        "f17_macro_multiview_chamfer_sculpt",
        "f06_coaxial_flange_bolt_ring",
        "f14_edge_fillet_chamfer_finish",
    ),
    "04_revolve_spoked_hub": (
        "f15_macro_oblique_faceted_cluster",
        "f16_macro_3d_swept_manifold_arm",
        "f17_macro_multiview_chamfer_sculpt",
        "f05_radial_fins_or_spokes",
        "f06_coaxial_flange_bolt_ring",
        "f14_edge_fillet_chamfer_finish",
    ),
    "05_shell_cavity_housing": (
        "f15_macro_oblique_faceted_cluster",
        "f17_macro_multiview_chamfer_sculpt",
        "f11_cross_axis_bore_keyway",
        "f09_pocket_with_standoff_bosses",
        "f08_patterned_cbore_csk_holes",
        "f14_edge_fillet_chamfer_finish",
    ),
    "06_multiview_sculpt": (
        "f17_macro_multiview_chamfer_sculpt",
        "f15_macro_oblique_faceted_cluster",
        "f16_macro_3d_swept_manifold_arm",
        "f10_multiview_silhouette_sculpt",
        "f04_spline_contour_pocket",
        "f14_edge_fillet_chamfer_finish",
    ),
    "07_prismatic_3axis_mech": (
        "f15_macro_oblique_faceted_cluster",
        "f17_macro_multiview_chamfer_sculpt",
        "f11_cross_axis_bore_keyway",
        "f08_patterned_cbore_csk_holes",
        "f12_stiffening_gusset_ribs",
        "f14_edge_fillet_chamfer_finish",
    ),
    "08_hybrid_rare_ops": (
        "f17_macro_multiview_chamfer_sculpt",
        "f15_macro_oblique_faceted_cluster",
        "f16_macro_3d_swept_manifold_arm",
        "f13_rare_op_injector",
        "f03_lofted_transition_nozzle",
        "f14_edge_fillet_chamfer_finish",
    ),
}

_REPO_ROOT = Path(os.environ.get("CAD_SYNTH_ROOT", str(Path(__file__).resolve().parents[1])))
DEFAULT_BENCHMARK_VOXELS = _REPO_ROOT / "data" / "benchmark_voxels.npz"


class _StageTimeout(TimeoutError):
    pass


def _run_with_alarm(seconds: float, fn, *args, **kwargs):
    """Run an OCC/voxel call with a SIGALRM hard timeout (main thread only)."""
    def _handler(signum, frame):
        raise _StageTimeout(f"stage exceeded {seconds}s")

    prev_handler = signal.getsignal(signal.SIGALRM)
    prev_timer = signal.setitimer(signal.ITIMER_REAL, float(seconds))
    signal.signal(signal.SIGALRM, _handler)
    try:
        return fn(*args, **kwargs)
    finally:
        signal.setitimer(signal.ITIMER_REAL, prev_timer[0], prev_timer[1])
        signal.signal(signal.SIGALRM, prev_handler)


def _clone_registry(reg: NameRegistry) -> NameRegistry:
    return NameRegistry(initial=set(reg._used))


def _registry_from_dag(dag: DesignDAG) -> NameRegistry:
    used: set[str] = set()
    for p in dag.params:
        used.add(p.name)
    for d in dag.derived:
        used.add(d.name)
    for h in dag.helpers:
        used.add(h.name)
    for s in dag.stages:
        used.add(s.stage_id)
        used.add(s.out_var)
    used.add(dag.final_var)
    try:
        code = compile_dag(dag, strip_comments=True)
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                used.add(node.id)
            elif isinstance(node, ast.FunctionDef):
                used.add(node.name)
    except Exception:
        pass
    return NameRegistry(initial=used)


def _naive_untyped_ports(res: ExecResult) -> PortBundle:
    """Envelope-only untyped PortBundle for the `disable_port_typing` ablation."""
    xmin, ymin, zmin, xmax, ymax, zmax = res.bbox
    dx = max(xmax - xmin, 1e-3)
    dy = max(ymax - ymin, 1e-3)
    dz = max(zmax - zmin, 1e-3)
    cx, cy, cz = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.5 * (zmin + zmax)
    env = EnvelopePort(
        xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, zmin=zmin, zmax=zmax,
        dx=dx, dy=dy, dz=dz, cx=cx, cy=cy, cz=cz,
        max_dim=max(dx, dy, dz), vol=res.vol, area=res.area,
    )
    planar = [
        PlanarPort("NP_+Z", (cx, cy, zmax), (1, 0, 0), (0, 1, 0), (0, 0, 1), dx, dy, dz, dx * dy, False, "+Z"),
        PlanarPort("NP_-Z", (cx, cy, zmin), (1, 0, 0), (0, -1, 0), (0, 0, -1), dx, dy, dz, dx * dy, False, "-Z"),
        PlanarPort("NP_+X", (xmax, cy, cz), (0, 1, 0), (0, 0, 1), (1, 0, 0), dy, dz, dx, dy * dz, False, "+X"),
        PlanarPort("NP_-X", (xmin, cy, cz), (0, -1, 0), (0, 0, 1), (-1, 0, 0), dy, dz, dx, dy * dz, False, "-X"),
        PlanarPort("NP_+Y", (cx, ymax, cz), (-1, 0, 0), (0, 0, 1), (0, 1, 0), dx, dz, dy, dx * dz, False, "+Y"),
        PlanarPort("NP_-Y", (cx, ymin, cz), (1, 0, 0), (0, 0, 1), (0, -1, 0), dx, dz, dy, dx * dz, False, "-Y"),
    ]
    edges = [
        EdgePort(selector="|Z", edge_count=4, min_edge_len=dz, max_safe_r=0.05 * min(dx, dy, dz)),
        EdgePort(selector=">Z", edge_count=4, min_edge_len=min(dx, dy), max_safe_r=0.05 * min(dx, dy, dz)),
    ]
    return PortBundle(planar=planar, cylindrical=[], oblique=[], envelope=env, edges=edges)


def _port_compatible(feat_entry: dict[str, Any], ports: PortBundle) -> bool:
    req = tuple(feat_entry["meta"].get("port_types") or ())
    if not req:
        return True
    for pt in req:
        if pt == "planar" and ports.planar:
            return True
        if pt == "cylindrical" and ports.cylindrical:
            return True
        if pt == "oblique" and ports.oblique:
            return True
        if pt == "envelope" and ports.envelope is not None:
            return True
        if pt == "edges" and ports.edges:
            return True
    return False


def _new_witness_stats() -> dict[str, int]:
    return {
        "step_attempts": 0,
        "step_apply_ok": 0,
        "step_exec_ok": 0,
        "step_witness_ok": 0,
        "step_apply_fail": 0,
        "step_exec_fail": 0,
        "step_witness_fail": 0,
        "step_exception": 0,
    }


def _merge_witness_stats(dst: dict[str, int], src: dict[str, int]) -> None:
    for k, v in src.items():
        dst[k] = dst.get(k, 0) + int(v)


def _try_safe_edge_fallback(
    dag: DesignDAG,
    reg: NameRegistry,
    curr_res: ExecResult,
    ports: PortBundle,
    rng: random.Random,
    *,
    disable_differential_witness: bool,
    step_timeout: float,
) -> tuple[bool, DesignDAG, NameRegistry, ExecResult]:
    """Multi-selector conservative fillet/chamfer fallback when f14 cannot apply."""
    if not ports.edges or ports.envelope is None:
        return False, dag, reg, curr_res
    from .compiler import StageBlock
    max_dim = max(ports.envelope.max_dim, 1.0)
    pref_order = ("|Z", ">Z", "<Z", "|X", "|Y")
    ep_map = {ep.selector.strip(): ep for ep in ports.edges if ep.edge_count > 0 and ep.max_safe_r >= 0.4}
    selectors = [s for s in pref_order if s in ep_map]
    if not selectors:
        selectors = [ep.selector.strip() for ep in ports.edges if ep.edge_count > 0 and ep.max_safe_r >= 0.4][:4]
    rng.shuffle(selectors)
    op_choices = ("fillet", "chamfer") if rng.random() < 0.62 else ("chamfer", "fillet")

    for sel in selectors:
        ep = ep_map.get(sel)
        if ep is None:
            continue
        for op in op_choices:
            for frac in (0.42, 0.28):
                rad_v = round(max(0.35, min(frac * ep.max_safe_r, 0.024 * max_dim)), 3)
                snap_dag = dag.clone()
                snap_reg = _clone_registry(reg)
                rname = snap_reg.claim("edge_r" if op == "fillet" else "edge_ch")
                snap_dag.add_param(rname, rad_v, kind="linear", precision=3)
                sid = snap_reg.claim("r2_safe_edge_finish")
                fv = snap_dag.final_var
                snap_dag.stages.append(StageBlock(
                    stage_id=sid,
                    op_tags=[op],
                    stmts=[f"{fv} = {fv}.edges({sel!r}).{op}({rname})"],
                    out_var=fv,
                ))
                try:
                    next_code = compile_dag(snap_dag, strip_comments=True)
                    next_res = exec_cadquery_isolated(next_code, timeout=step_timeout, keep_shape=True)
                except Exception:
                    continue
                if not next_res.valid or next_res.shape is None:
                    continue
                if disable_differential_witness:
                    return True, snap_dag, snap_reg, next_res
                wit_ok, _ = differential_witness(curr_res, next_res)
                if wit_ok:
                    return True, snap_dag, snap_reg, next_res
    return False, dag, reg, curr_res


def _apply_feature_chain(
    dag: DesignDAG,
    reg: NameRegistry,
    curr_res: ExecResult,
    ports: PortBundle,
    candidate_pool: list[str],
    features: dict[str, dict[str, Any]],
    rng: random.Random,
    target_l: int,
    *,
    priority: list[str] | None = None,
    disable_port_typing: bool = False,
    disable_differential_witness: bool = False,
    step_timeout: float = 10.0,
    port_timeout: float = 8.0,
    deadline: float | None = None,
    max_try_features: int = 8,
    finish_prob: float | None = None,
    use_r2_edge_fallback: bool = False,
    preserve_priority_order: bool = False,
) -> tuple[DesignDAG, NameRegistry, ExecResult, PortBundle, list[str], dict[str, int]]:
    """Compose up to `target_l` verified features onto (dag, curr_res, ports)."""
    wstats = _new_witness_stats()
    applied_names: list[str] = []
    tried_names: set[str] = set()
    finish_attempted = False

    non_finish_target = target_l
    fp = finish_prob if finish_prob is not None else (0.72 if priority else 0.55)
    want_finish = (
        FINISH_FEATURE in candidate_pool
        and rng.random() < fp
    )
    if want_finish and target_l >= 2:
        non_finish_target = target_l - 1

    def _next_feature_candidates() -> list[str]:
        ordered: list[str] = []
        if priority:
            p_nf = [n for n in priority if n != FINISH_FEATURE and n not in tried_names and n in features]
            if not preserve_priority_order:
                rng.shuffle(p_nf)
            ordered.extend(p_nf)
        rest = [n for n in candidate_pool if n != FINISH_FEATURE and n not in tried_names and n not in ordered and n in features]
        rng.shuffle(rest)
        ordered.extend(rest)
        if not disable_port_typing:
            return [n for n in ordered if _port_compatible(features[n], ports)]
        return ordered

    attempts_used = 0
    while len(applied_names) < non_finish_target and attempts_used < max_try_features:
        if deadline is not None and time.monotonic() >= deadline:
            break
        cands = _next_feature_candidates()
        if not cands:
            break
        fname = cands[0]
        tried_names.add(fname)
        attempts_used += 1

        fentry = features[fname]
        snap_dag = dag.clone()
        snap_reg = _clone_registry(reg)
        wstats["step_attempts"] += 1
        try:
            ok_apply = bool(fentry["apply_feature"](snap_dag, ports, rng, snap_reg))
        except Exception:
            wstats["step_exception"] += 1
            continue
        if not ok_apply:
            wstats["step_apply_fail"] += 1
            continue
        wstats["step_apply_ok"] += 1

        try:
            next_code = compile_dag(snap_dag, strip_comments=True)
        except Exception:
            wstats["step_exec_fail"] += 1
            continue

        next_res = exec_cadquery_isolated(next_code, timeout=step_timeout, keep_shape=True)
        if not next_res.valid or next_res.shape is None:
            wstats["step_exec_fail"] += 1
            continue
        wstats["step_exec_ok"] += 1

        if not disable_differential_witness:
            wit_ok, _wit_reason = differential_witness(curr_res, next_res)
            if not wit_ok:
                wstats["step_witness_fail"] += 1
                continue
        wstats["step_witness_ok"] += 1

        dag, reg, curr_res = snap_dag, snap_reg, next_res
        applied_names.append(fname)
        try:
            if disable_port_typing:
                ports = _naive_untyped_ports(curr_res)
            else:
                ports = _run_with_alarm(port_timeout, extract_all_ports, curr_res.shape)
        except Exception:
            break

    # Attempt f14 edge finish LAST if requested (or to fill a remaining slot)
    if (
        FINISH_FEATURE in candidate_pool
        and FINISH_FEATURE in features
        and not finish_attempted
        and len(applied_names) < target_l
        and (want_finish or len(applied_names) < max(1, target_l - 1))
        and (deadline is None or time.monotonic() < deadline)
        and (disable_port_typing or _port_compatible(features[FINISH_FEATURE], ports))
    ):
        finish_attempted = True
        snap_dag = dag.clone()
        snap_reg = _clone_registry(reg)
        wstats["step_attempts"] += 1
        try:
            ok_apply = bool(features[FINISH_FEATURE]["apply_feature"](snap_dag, ports, rng, snap_reg))
        except Exception:
            wstats["step_exception"] += 1
            ok_apply = False
        if ok_apply:
            wstats["step_apply_ok"] += 1
            try:
                next_code = compile_dag(snap_dag, strip_comments=True)
                next_res = exec_cadquery_isolated(next_code, timeout=step_timeout, keep_shape=True)
                if next_res.valid and next_res.shape is not None:
                    wstats["step_exec_ok"] += 1
                    if disable_differential_witness:
                        wit_ok = True
                    else:
                        wit_ok, _ = differential_witness(curr_res, next_res)
                    if wit_ok:
                        wstats["step_witness_ok"] += 1
                        dag, reg, curr_res = snap_dag, snap_reg, next_res
                        applied_names.append(FINISH_FEATURE)
                    else:
                        wstats["step_witness_fail"] += 1
                else:
                    wstats["step_exec_fail"] += 1
            except Exception:
                wstats["step_exec_fail"] += 1
        else:
            wstats["step_apply_fail"] += 1

        if (
            use_r2_edge_fallback
            and FINISH_FEATURE not in applied_names
            and (deadline is None or time.monotonic() < deadline)
        ):
            fb_ok, fb_dag, fb_reg, fb_res = _try_safe_edge_fallback(
                dag, reg, curr_res, ports, rng,
                disable_differential_witness=disable_differential_witness,
                step_timeout=step_timeout,
            )
            if fb_ok:
                dag, reg, curr_res = fb_dag, fb_reg, fb_res
                applied_names.append(FINISH_FEATURE)
                wstats["step_witness_ok"] += 1

    elif (
        use_r2_edge_fallback
        and want_finish
        and FINISH_FEATURE not in applied_names
        and (deadline is None or time.monotonic() < deadline)
    ):
        fb_ok, fb_dag, fb_reg, fb_res = _try_safe_edge_fallback(
            dag, reg, curr_res, ports, rng,
            disable_differential_witness=disable_differential_witness,
            step_timeout=step_timeout,
        )
        if fb_ok:
            dag, reg, curr_res = fb_dag, fb_reg, fb_res
            applied_names.append(FINISH_FEATURE)
            wstats["step_witness_ok"] += 1

    return dag, reg, curr_res, ports, applied_names, wstats


# --------------------------------------------------------------------------- worker function

_WORKER_BASES: dict[str, dict[str, Any]] | None = None
_WORKER_FEATURES: dict[str, dict[str, Any]] | None = None


def _get_worker_registries() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    global _WORKER_BASES, _WORKER_FEATURES
    if _WORKER_BASES is None:
        _WORKER_BASES = load_base_modules()
    if _WORKER_FEATURES is None:
        _WORKER_FEATURES = load_feature_modules()
    return _WORKER_BASES, _WORKER_FEATURES


def _filter_module_set(
    bases: dict[str, dict[str, Any]],
    features: dict[str, dict[str, Any]],
    module_set: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    if module_set == "r1":
        b_filt = {k: v for k, v in bases.items() if k.split("_")[0] in R1_BASE_PREFIXES}
        f_filt = {k: v for k, v in features.items() if k.split("_")[0] in R1_FEAT_PREFIXES}
        return b_filt, f_filt
    return bases, features


def generate_candidate_task(task: dict[str, Any]) -> dict[str, Any]:
    """Generate and validate a single CompoBRep candidate in a worker process."""
    t0 = time.monotonic()
    regime = str(task["regime"])
    seed = int(task["seed"])
    target_tier = task.get("target_tier")
    arm = str(task.get("arm", "r1_compobrep"))
    module_set = str(task.get("module_set", "r2"))
    disable_port_typing = bool(task.get("disable_port_typing", False))
    disable_differential_witness = bool(task.get("disable_differential_witness", False))
    step_timeout = float(task.get("step_timeout", 10.0))
    cand_timeout = float(task.get("cand_timeout", 40.0))
    deadline = t0 + cand_timeout

    rng = random.Random(seed)
    all_bases, all_features = _get_worker_registries()
    bases, features = _filter_module_set(all_bases, all_features, module_set)
    all_base_names = sorted(bases.keys())
    all_feat_names = sorted(features.keys())
    wstats = _new_witness_stats()
    is_r2 = (module_set == "r2")

    base_name = ""
    feature_names: list[str] = []
    family_tag = ""

    try:
        if regime == REGIME_A:
            roll = rng.random()
            if roll < 0.60:
                dag, curr_res, ports = _run_with_alarm(
                    15.0, regime_a_grammar.generate_regime_a_sample, rng, "deepcad_f360"
                )
                reg = _registry_from_dag(dag)
                base_name = dag.family_tag
                family_tag = dag.family_tag
            elif roll < 0.80:
                dag, curr_res, ports = _run_with_alarm(
                    15.0, regime_a_grammar.generate_regime_a_sample, rng, "zero2cad_mid"
                )
                reg = _registry_from_dag(dag)
                base_name = dag.family_tag
                family_tag = dag.family_tag
            else:
                dag, curr_res, ports = _run_with_alarm(
                    15.0, regime_a_grammar.generate_regime_a_sample, rng, "deepcad_f360"
                )
                reg = _registry_from_dag(dag)
                base_name = dag.family_tag
                if disable_port_typing:
                    ports = _naive_untyped_ports(curr_res)
                target_l = rng.choice((1, 2))
                dag, reg, curr_res, ports, feature_names, ws = _apply_feature_chain(
                    dag, reg, curr_res, ports,
                    candidate_pool=list(REGIME_A_FEATURES),
                    features=features,
                    rng=rng,
                    target_l=target_l,
                    disable_port_typing=disable_port_typing,
                    disable_differential_witness=disable_differential_witness,
                    step_timeout=step_timeout,
                    deadline=deadline,
                    max_try_features=5,
                )
                _merge_witness_stats(wstats, ws)
                family_tag = base_name + (
                    "+" + "+".join(f.split("_")[0] for f in feature_names) if feature_names else ""
                )

        elif regime == REGIME_B:
            want_thin_b = is_r2 and (seed % 10 < 3)
            if want_thin_b:
                if "b11_thin_flanged_sheet_bracket" in bases and rng.random() < 0.78:
                    base_name = "b11_thin_flanged_sheet_bracket"
                    reg = NameRegistry()
                    dag = bases[base_name]["build_base"](rng, reg)
                    base_code = compile_dag(dag, strip_comments=True)
                    curr_res = exec_cadquery_isolated(base_code, timeout=step_timeout, keep_shape=True)
                    if not curr_res.valid or curr_res.shape is None:
                        return {"ok": False, "regime": regime, "reason": f"base_exec_fail:{curr_res.error}", "witness": wstats}
                    ports = _naive_untyped_ports(curr_res) if disable_port_typing else _run_with_alarm(8.0, extract_all_ports, curr_res.shape)
                else:
                    dag, curr_res, ports = _run_with_alarm(
                        15.0,
                        lambda r, s: regime_a_grammar.generate_regime_a_sample(r, s, thin_target=True),
                        rng,
                        "zero2cad_mid",
                    )
                    reg = _registry_from_dag(dag)
                    base_name = dag.family_tag
                    if disable_port_typing:
                        ports = _naive_untyped_ports(curr_res)
                b_pool = [f for f in R2_THIN_B_FEATURES if f in features] or all_feat_names
                target_l = rng.choice((1, 2, 3))
                b_priority = None
                b_finish_prob = 0.72
            else:
                if rng.random() < 0.88:
                    if is_r2:
                        # Slightly favor revolve/shell/manifold/bracket variety in R2 natural
                        nat_bases = [b for b in all_base_names if b != "b11_thin_flanged_sheet_bracket"]
                        if "b01_revolved_stepped_hub" in nat_bases:
                            nat_bases.append("b01_revolved_stepped_hub")
                        if "b08_spoked_wheel_hub" in nat_bases:
                            nat_bases.append("b08_spoked_wheel_hub")
                        base_name = rng.choice(nat_bases)
                    else:
                        base_name = rng.choice(all_base_names)
                    reg = NameRegistry()
                    dag = bases[base_name]["build_base"](rng, reg)
                    base_code = compile_dag(dag, strip_comments=True)
                    curr_res = exec_cadquery_isolated(base_code, timeout=step_timeout, keep_shape=True)
                    if not curr_res.valid or curr_res.shape is None:
                        return {"ok": False, "regime": regime, "reason": f"base_exec_fail:{curr_res.error}", "witness": wstats}
                    if disable_port_typing:
                        ports = _naive_untyped_ports(curr_res)
                    else:
                        ports = _run_with_alarm(8.0, extract_all_ports, curr_res.shape)
                else:
                    dag, curr_res, ports = _run_with_alarm(
                        15.0,
                        lambda r, s: regime_a_grammar.generate_regime_a_sample(r, s, thin_target=False),
                        rng,
                        "zero2cad_mid",
                    )
                    reg = _registry_from_dag(dag)
                    base_name = dag.family_tag
                    if disable_port_typing:
                        ports = _naive_untyped_ports(curr_res)
                b_pool = all_feat_names
                target_l = rng.choice((2, 3, 4))
                b_priority = [f for f in R2_NATURAL_PRIORITY_FEATURES if f in features] if is_r2 else None
                b_finish_prob = 0.78 if is_r2 else 0.55

            dag, reg, curr_res, ports, feature_names, ws = _apply_feature_chain(
                dag, reg, curr_res, ports,
                candidate_pool=b_pool,
                features=features,
                rng=rng,
                target_l=target_l,
                priority=b_priority,
                disable_port_typing=disable_port_typing,
                disable_differential_witness=disable_differential_witness,
                step_timeout=step_timeout,
                deadline=deadline,
                max_try_features=8,
                finish_prob=b_finish_prob,
                use_r2_edge_fallback=is_r2,
            )
            _merge_witness_stats(wstats, ws)
            if not feature_names:
                return {"ok": False, "regime": regime, "reason": "no_features_applied", "witness": wstats}
            short_base = base_name.split("_")[0] if base_name.startswith("b") else base_name
            family_tag = short_base + "+" + "+".join(f.split("_")[0] for f in feature_names)

        elif regime == REGIME_C:
            tier_map = TIER_BASE_MAP_R2 if is_r2 else TIER_BASE_MAP
            syn_map = TIER_SYNERGY_FEATURES_R2 if is_r2 else TIER_SYNERGY_FEATURES
            if not target_tier or target_tier not in tier_map:
                target_tier = HARD80_TIERS[seed % len(HARD80_TIERS)]
            base_choices = [b for b in tier_map[target_tier] if b in bases] or all_base_names
            base_name = rng.choice(base_choices)
            reg = NameRegistry()
            dag = bases[base_name]["build_base"](rng, reg)
            base_code = compile_dag(dag, strip_comments=True)
            curr_res = exec_cadquery_isolated(base_code, timeout=step_timeout, keep_shape=True)
            if not curr_res.valid or curr_res.shape is None:
                return {"ok": False, "regime": regime, "reason": f"base_exec_fail:{curr_res.error}", "witness": wstats}
            if disable_port_typing:
                ports = _naive_untyped_ports(curr_res)
            else:
                ports = _run_with_alarm(8.0, extract_all_ports, curr_res.shape)

            target_l = rng.choice((4, 5)) if is_r2 else rng.choice((3, 4, 5))
            priority = [f for f in syn_map.get(target_tier, HIGH_ORDER_FEATURES) if f in features]
            pool = list(dict.fromkeys([f for f in HIGH_ORDER_FEATURES if f in features] + all_feat_names))
            dag, reg, curr_res, ports, feature_names, ws = _apply_feature_chain(
                dag, reg, curr_res, ports,
                candidate_pool=pool,
                features=features,
                rng=rng,
                target_l=target_l,
                priority=priority,
                disable_port_typing=disable_port_typing,
                disable_differential_witness=disable_differential_witness,
                step_timeout=step_timeout,
                deadline=deadline,
                max_try_features=12 if is_r2 else 10,
                finish_prob=0.88 if is_r2 else 0.72,
                use_r2_edge_fallback=is_r2,
                preserve_priority_order=is_r2,
            )
            _merge_witness_stats(wstats, ws)
            if len(feature_names) < (3 if is_r2 else 2):
                return {"ok": False, "regime": regime, "reason": "insufficient_hard_features", "witness": wstats}
            short_base = base_name.split("_")[0]
            tier_num = target_tier.split("_")[0]
            family_tag = f"t{tier_num}_{short_base}+" + "+".join(f.split("_")[0] for f in feature_names)
        else:
            return {"ok": False, "regime": regime, "reason": f"unknown_regime:{regime}", "witness": wstats}

        # Normalize to r100 and round (2-3dp) + STEP roundtrip check
        if time.monotonic() >= deadline:
            return {"ok": False, "regime": regime, "reason": "timeout_before_norm", "witness": wstats}

        dag.regime = regime
        dag.family_tag = family_tag

        norm_code, norm_res, norm_report = normalize_dag_to_r100_and_round(
            dag, target_radius=100.0, timeout=15.0
        )
        if not norm_res.valid or norm_res.shape is None:
            return {"ok": False, "regime": regime, "reason": f"norm_exec_fail:{norm_report.get('stage')}:{norm_report.get('error')}", "witness": wstats}

        r100_rel_err = float(norm_report.get("r100_rel_err", 1.0))
        datum_gap = float(norm_report.get("datum_origin_gap", 1.0))
        pass_r100 = r100_rel_err < 0.015
        pass_datum = datum_gap <= 0.02
        pass_step = bool(norm_report.get("pass_step", False))
        pass_scale = bool(norm_report.get("pass_scale_fidelity", False))
        if not (pass_r100 and pass_datum and pass_step and pass_scale):
            fails = []
            if not pass_r100:
                fails.append("r100")
            if not pass_datum:
                fails.append("datum")
            if not pass_step:
                fails.append("step")
            if not pass_scale:
                fails.append("scale")
            return {"ok": False, "regime": regime, "reason": "norm_gate_fail:" + ",".join(fails), "witness": wstats}

        deco_label = audit_decorations(norm_code)
        if deco_label != "no_evidence":
            return {"ok": False, "regime": regime, "reason": f"deco_fail:{deco_label}", "witness": wstats}

        # Extract descriptors, 32^3 voxel grid, Hard-80 tiers, behavior cell
        geo = _run_with_alarm(12.0, extract_brep_descriptors, norm_res.shape)
        if geo is None:
            return {"ok": False, "regime": regime, "reason": "geo_desc_none", "witness": wstats}
        grid32 = _run_with_alarm(12.0, voxelize_32, norm_res.shape)
        if grid32 is None:
            return {"ok": False, "regime": regime, "reason": "voxelize_none", "witness": wstats}
        packed = np.packbits(grid32.astype(np.uint8).reshape(-1))
        if packed.shape != (4096,):
            return {"ok": False, "regime": regime, "reason": "bad_voxel_shape", "witness": wstats}

        code_desc = extract_code_descriptors(norm_code)
        tiers = classify_hard80_tiers_detailed(geo, code_desc)
        cell = list(behavior_cell(geo, code_desc))
        linear_params = [p.name for p in dag.params if p.kind == "linear"]

        return {
            "ok": True,
            "regime": regime,
            "arm": arm,
            "seed": seed,
            "family_tag": family_tag,
            "base_name": base_name,
            "feature_names": feature_names,
            "code": norm_code,
            "linear_params": linear_params,
            "r100_rel_err": r100_rel_err,
            "datum_gap": datum_gap,
            "deco_label": deco_label,
            "geo": geo,
            "code_desc": code_desc,
            "hard80_strict": list(tiers["strict_tiers"]),
            "hard80_geo": list(tiers["geo_tiers"]),
            "behavior_cell": cell,
            "packed_voxel": packed,
            "witness": wstats,
            "elapsed_s": float(time.monotonic() - t0),
        }
    except _StageTimeout:
        return {"ok": False, "regime": regime, "reason": "stage_timeout", "witness": wstats}
    except Exception as exc:
        return {"ok": False, "regime": regime, "reason": f"exception:{type(exc).__name__}:{str(exc)[:120]}", "witness": wstats}


# --------------------------------------------------------------------------- Dual-Space Archive

class DualSpaceArchive:
    """Dual-Space MAP-Elites Archive with exact AST dedup, per-cell Oh48 IoU dedup,
    and pragmatic GrabCAD-Natural anti-leakage (IoU32 >= 0.95).
    """

    def __init__(
        self,
        *,
        cell_iou_thresh: float = 0.90,
        natural_leak_thresh: float = 0.95,
        benchmark_voxels_path: Path | str = DEFAULT_BENCHMARK_VOXELS,
    ) -> None:
        self.cell_iou_thresh = float(cell_iou_thresh)
        self.natural_leak_thresh = float(natural_leak_thresh)
        self.ast_hashes: set[str] = set()
        self.cell_voxels: dict[tuple[str, ...], list[np.ndarray]] = {}
        self.records: list[dict[str, Any]] = []
        self.voxels: list[np.ndarray] = []

        self.natural_packed: np.ndarray | None = None
        bv_path = Path(benchmark_voxels_path)
        if bv_path.is_file():
            data = np.load(str(bv_path), allow_pickle=True)
            if "grabcad_natural_packed" in data:
                self.natural_packed = np.asarray(data["grabcad_natural_packed"], dtype=np.uint8)

    def try_insert(self, cand: dict[str, Any], sample_id: str) -> tuple[bool, str]:
        ahash = str((cand.get("code_desc") or {}).get("canonical_ast_hash") or "")
        if not ahash:
            return False, "missing_ast_hash"
        if ahash in self.ast_hashes:
            return False, "dup_ast_hash"

        packed = np.asarray(cand["packed_voxel"], dtype=np.uint8)
        cell_key = tuple(str(x) for x in cand["behavior_cell"])

        existing = self.cell_voxels.get(cell_key)
        if existing:
            mat = compute_oh48_max_iou_matrix(packed[None, :], np.stack(existing, axis=0))
            if float(mat.max()) >= self.cell_iou_thresh:
                return False, "dup_cell_geo_90"

        if self.natural_packed is not None and len(self.natural_packed) > 0:
            nat_mat = compute_oh48_max_iou_matrix(packed[None, :], self.natural_packed)
            if float(nat_mat.max()) >= self.natural_leak_thresh:
                return False, "leak_grabcad_natural_95"

        self.ast_hashes.add(ahash)
        self.cell_voxels.setdefault(cell_key, []).append(packed)
        self.voxels.append(packed)
        rec = {
            "sample_id": sample_id,
            "arm": cand["arm"],
            "regime": cand["regime"],
            "family_tag": cand["family_tag"],
            "base_name": cand["base_name"],
            "feature_names": cand["feature_names"],
            "code": cand["code"],
            "linear_params": cand["linear_params"],
            "r100_rel_err": float(cand["r100_rel_err"]),
            "datum_gap": float(cand["datum_gap"]),
            "deco_label": cand["deco_label"],
            "geo": cand["geo"],
            "code_desc": cand["code_desc"],
            "hard80_strict": cand["hard80_strict"],
            "hard80_geo": cand["hard80_geo"],
            "behavior_cell": list(cell_key),
        }
        self.records.append(rec)
        return True, "accepted"


# --------------------------------------------------------------------------- Composer orchestrator

class CompoBRepComposer:
    """Parallel CompoBRep synthesizer filling exact per-regime archive quotas."""

    def __init__(
        self,
        *,
        arm: str = "r1_compobrep",
        module_set: str = "r2",
        workers: int = 20,
        seed: int = 20261224,
        disable_port_typing: bool = False,
        disable_differential_witness: bool = False,
        step_timeout: float = 10.0,
        cand_timeout: float = 40.0,
        cell_iou_thresh: float = 0.90,
        natural_leak_thresh: float = 0.95,
        benchmark_voxels_path: Path | str = DEFAULT_BENCHMARK_VOXELS,
    ) -> None:
        self.arm = arm
        self.module_set = str(module_set)
        self.workers = int(workers)
        self.seed = int(seed)
        self.disable_port_typing = bool(disable_port_typing)
        self.disable_differential_witness = bool(disable_differential_witness)
        self.step_timeout = float(step_timeout)
        self.cand_timeout = float(cand_timeout)
        self.archive = DualSpaceArchive(
            cell_iou_thresh=cell_iou_thresh,
            natural_leak_thresh=natural_leak_thresh,
            benchmark_voxels_path=benchmark_voxels_path,
        )

    def run(
        self,
        quotas: dict[str, int],
        *,
        max_attempt_factor: float = 12.0,
        log_every: int = 50,
    ) -> tuple[list[dict[str, Any]], np.ndarray, list[str], dict[str, Any]]:
        """Fill all per-regime quotas in parallel and return records, voxels, ids, stats."""
        t_start = time.monotonic()
        target_n = int(sum(quotas.values()))
        max_attempts = max(target_n * 4, int(target_n * max_attempt_factor))
        counts: dict[str, int] = {r: 0 for r in quotas}
        attempted = 0
        reject_reasons: Counter[str] = Counter()
        witness_stats = _new_witness_stats()
        tier_cursor = 0
        next_seed = self.seed
        accepted_idx = 0

        regime_order = list(quotas.keys())

        def _needed_regimes() -> list[str]:
            return [r for r in regime_order if counts[r] < quotas[r]]

        def _make_task() -> dict[str, Any] | None:
            nonlocal tier_cursor, next_seed, attempted
            needed = _needed_regimes()
            if not needed:
                return None
            regime = max(needed, key=lambda r: (quotas[r] - counts[r]) / max(quotas[r], 1))
            s = next_seed
            next_seed += 1
            attempted += 1
            target_tier = None
            if regime == REGIME_C:
                target_tier = HARD80_TIERS[tier_cursor % len(HARD80_TIERS)]
                tier_cursor += 1
            return {
                "arm": self.arm,
                "module_set": self.module_set,
                "regime": regime,
                "seed": s,
                "target_tier": target_tier,
                "disable_port_typing": self.disable_port_typing,
                "disable_differential_witness": self.disable_differential_witness,
                "step_timeout": self.step_timeout,
                "cand_timeout": self.cand_timeout,
            }

        def _handle_result(res: dict[str, Any]) -> None:
            nonlocal accepted_idx
            _merge_witness_stats(witness_stats, res.get("witness") or {})
            regime = res.get("regime", "unknown")
            if not res.get("ok"):
                reject_reasons[str(res.get("reason", "unknown_fail"))] += 1
                return
            if counts.get(regime, 0) >= quotas.get(regime, 0):
                reject_reasons["quota_already_full"] += 1
                return
            sample_id = f"{self.arm}_{accepted_idx:04d}_{regime.split('_')[1]}"
            inserted, ins_reason = self.archive.try_insert(res, sample_id)
            if not inserted:
                reject_reasons[ins_reason] += 1
                return
            counts[regime] += 1
            accepted_idx += 1
            if log_every > 0 and (accepted_idx % log_every == 0 or accepted_idx == target_n):
                elapsed = time.monotonic() - t_start
                print(
                    f"[{self.arm}] {accepted_idx}/{target_n} accepted "
                    f"(att={attempted}, yield={accepted_idx/max(attempted,1):.3f}, "
                    f"elapsed={elapsed:.1f}s) counts={counts}",
                    flush=True,
                )

        def _remaining_total() -> int:
            return sum(max(0, quotas[r] - counts[r]) for r in regime_order)

        if self.workers <= 1:
            while _needed_regimes() and attempted < max_attempts:
                t = _make_task()
                if t is None:
                    break
                _handle_result(generate_candidate_task(t))
        else:
            with ProcessPoolExecutor(max_workers=self.workers) as pool:
                pending: set = set()
                while len(pending) < min(self.workers * 2, _remaining_total()) and _needed_regimes() and attempted < max_attempts:
                    t = _make_task()
                    if t is None:
                        break
                    pending.add(pool.submit(generate_candidate_task, t))

                while pending and _needed_regimes():
                    done_futs, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in done_futs:
                        try:
                            res = fut.result(timeout=self.cand_timeout + 30.0)
                        except Exception as exc:
                            reject_reasons[f"future_error:{type(exc).__name__}"] += 1
                        else:
                            _handle_result(res)
                    cap = min(self.workers * 2, _remaining_total())
                    while len(pending) < cap and _needed_regimes() and attempted < max_attempts:
                        t = _make_task()
                        if t is None:
                            break
                        pending.add(pool.submit(generate_candidate_task, t))

                for fut in pending:
                    fut.cancel()

        wall_s = time.monotonic() - t_start
        accepted_n = len(self.archive.records)
        if self.archive.voxels:
            packed_grids = np.stack(self.archive.voxels, axis=0).astype(np.uint8)
        else:
            packed_grids = np.zeros((0, 4096), dtype=np.uint8)
        sample_ids = [r["sample_id"] for r in self.archive.records]

        stats = {
            "arm": self.arm,
            "target_n": target_n,
            "accepted_n": accepted_n,
            "attempted_n": attempted,
            "yield_rate": float(accepted_n / max(attempted, 1)),
            "wall_time_s": float(wall_s),
            "workers": self.workers,
            "samples_per_sec_total": float(accepted_n / max(wall_s, 1e-6)),
            "samples_per_sec_per_core": float(accepted_n / max(wall_s * max(self.workers, 1), 1e-6)),
            "quotas": dict(quotas),
            "accepted_by_regime": dict(counts),
            "uniq_behavior_cells": len(self.archive.cell_voxels),
            "reject_reasons": dict(reject_reasons.most_common()),
            "step_witness_stats": witness_stats,
            "flags": {
                "module_set": self.module_set,
                "disable_port_typing": self.disable_port_typing,
                "disable_differential_witness": self.disable_differential_witness,
                "cell_iou_thresh": self.archive.cell_iou_thresh,
                "natural_leak_thresh": self.archive.natural_leak_thresh,
            },
        }
        return self.archive.records, packed_grids, sample_ids, stats
