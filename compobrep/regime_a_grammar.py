"""Generalized 2D loop & multi-plane extrude-boolean grammar for Regime A benchmarks."""
from __future__ import annotations

import math
import random

from .compiler import DesignDAG, NameRegistry, StageBlock, compile_dag
from .ports import PortBundle, extract_all_ports
from .witness import ExecResult, differential_witness, exec_cadquery_isolated


def _build_mode1_primitive_union(
    rng: random.Random,
    dag: DesignDAG,
    reg: NameRegistry,
) -> tuple[StageBlock, dict]:
    """Mode 1: Parametric multi-lobe L / T / U / H / cross / tabbed / slotted plates."""
    variant = rng.choice(("L_plate", "T_plate", "U_plate", "cross_plate", "tabbed_slot", "keyhole"))
    w = reg.claim("base_w")
    d = reg.claim("base_d")
    h = reg.claim("base_h")
    dag.add_param(w, round(rng.uniform(70.0, 120.0), 1), "linear")
    dag.add_param(d, round(rng.uniform(55.0, 100.0), 1), "linear")
    dag.add_param(h, round(rng.uniform(14.0, 28.0), 1), "linear")

    base_var = reg.fresh("body")
    stmts: list[str] = []
    tags = ["extrude", "primitive_union"]
    info = {"mode": "primitive_union", "variant": variant, "w": dag.get_param(w).value, "d": dag.get_param(d).value, "h": dag.get_param(h).value}

    if variant == "L_plate":
        leg_w = reg.claim("leg_w")
        leg_d = reg.claim("leg_d")
        dag.add_param(leg_w, round(rng.uniform(0.32, 0.48) * info["w"], 1), "linear")
        dag.add_param(leg_d, round(rng.uniform(0.32, 0.48) * info["d"], 1), "linear")
        pts = reg.fresh("l_pts")
        stmts = [
            f"{pts} = [(-{w} / 2, -{d} / 2), ({w} / 2, -{d} / 2), ({w} / 2, -{d} / 2 + {leg_d}), "
            f"(-{w} / 2 + {leg_w}, -{d} / 2 + {leg_d}), (-{w} / 2 + {leg_w}, {d} / 2), (-{w} / 2, {d} / 2)]",
            f"{base_var} = cq.Workplane('XY').polyline({pts}).close().extrude({h})",
        ]
        tags.append("polyline")
    elif variant == "T_plate":
        stem_w = reg.claim("stem_w")
        flange_d = reg.claim("flange_d")
        dag.add_param(stem_w, round(rng.uniform(0.28, 0.46) * info["w"], 1), "linear")
        dag.add_param(flange_d, round(rng.uniform(0.28, 0.44) * info["d"], 1), "linear")
        pts = reg.fresh("t_pts")
        stmts = [
            f"{pts} = [(-{stem_w} / 2, -{d} / 2), ({stem_w} / 2, -{d} / 2), ({stem_w} / 2, {d} / 2 - {flange_d}), "
            f"({w} / 2, {d} / 2 - {flange_d}), ({w} / 2, {d} / 2), (-{w} / 2, {d} / 2), "
            f"(-{w} / 2, {d} / 2 - {flange_d}), (-{stem_w} / 2, {d} / 2 - {flange_d})]",
            f"{base_var} = cq.Workplane('XY').polyline({pts}).close().extrude({h})",
        ]
        tags.append("polyline")
    elif variant == "U_plate":
        wall_w = reg.claim("arm_w")
        spine_d = reg.claim("spine_d")
        dag.add_param(wall_w, round(rng.uniform(0.18, 0.28) * info["w"], 1), "linear")
        dag.add_param(spine_d, round(rng.uniform(0.26, 0.42) * info["d"], 1), "linear")
        pts = reg.fresh("u_pts")
        stmts = [
            f"{pts} = [(-{w} / 2, -{d} / 2), ({w} / 2, -{d} / 2), ({w} / 2, {d} / 2), "
            f"({w} / 2 - {wall_w}, {d} / 2), ({w} / 2 - {wall_w}, -{d} / 2 + {spine_d}), "
            f"(-{w} / 2 + {wall_w}, -{d} / 2 + {spine_d}), (-{w} / 2 + {wall_w}, {d} / 2), (-{w} / 2, {d} / 2)]",
            f"{base_var} = cq.Workplane('XY').polyline({pts}).close().extrude({h})",
        ]
        tags.append("polyline")
    elif variant == "cross_plate":
        arm_w = reg.claim("arm_w")
        arm_d = reg.claim("arm_d")
        dag.add_param(arm_w, round(rng.uniform(0.28, 0.46) * info["w"], 1), "linear")
        dag.add_param(arm_d, round(rng.uniform(0.28, 0.46) * info["d"], 1), "linear")
        stmts = [
            f"{base_var} = cq.Workplane('XY').rect({w}, {arm_d}).extrude({h}).union("
            f"cq.Workplane('XY').rect({arm_w}, {d}).extrude({h}))",
        ]
        tags.append("union")
    elif variant == "tabbed_slot":
        tab_r = reg.claim("tab_r")
        dag.add_param(tab_r, round(rng.uniform(0.22, 0.34) * min(info["w"], info["d"]), 1), "linear")
        stmts = [
            f"{base_var} = cq.Workplane('XY').rect({w}, {d}).extrude({h}).union("
            f"cq.Workplane('XY').pushPoints([(-{w} / 2, 0), ({w} / 2, 0)]).circle({tab_r}).extrude({h}))",
        ]
        tags.append("union")
    else:  # keyhole
        dag.params = [p for p in dag.params if p.name != w]
        boss_r = reg.claim("boss_r")
        stem_w = reg.claim("stem_w")
        dag.add_param(boss_r, round(rng.uniform(0.30, 0.42) * info["d"], 1), "linear")
        dag.add_param(stem_w, round(rng.uniform(0.26, 0.42) * info["w"], 1), "linear")
        stmts = [
            f"{base_var} = cq.Workplane('XY').circle({boss_r}).extrude({h}).union("
            f"cq.Workplane('XY').center(0, -{d} * 0.32).rect({stem_w}, {d} * 0.64).extrude({h}))",
        ]
        tags.append("union")

    return StageBlock("base_mode1", tags, stmts, base_var), info


def _build_mode2_general_polygon(
    rng: random.Random,
    dag: DesignDAG,
    reg: NameRegistry,
) -> tuple[StageBlock, dict]:
    """Mode 2: General 6..14 vertex closed symbolic polygon / stepped contour."""
    shape_kind = rng.choice(("stepped_symmetric", "chamfered_octagon", "notched_bracket", "serrated_plate"))
    w = reg.claim("plate_w")
    d = reg.claim("plate_d")
    h = reg.claim("plate_h")
    dag.add_param(w, round(rng.uniform(80.0, 130.0), 1), "linear")
    dag.add_param(d, round(rng.uniform(55.0, 95.0), 1), "linear")
    dag.add_param(h, round(rng.uniform(14.0, 30.0), 1), "linear")

    base_var = reg.fresh("body")
    pts_var = reg.fresh("poly_pts")
    wv = dag.get_param(w).value
    dv = dag.get_param(d).value
    hv = dag.get_param(h).value

    if shape_kind == "stepped_symmetric":
        step_x = reg.claim("step_x")
        step_y = reg.claim("step_y")
        neck_x = reg.claim("neck_x")
        dag.add_param(step_x, round(rng.uniform(0.14, 0.24) * wv, 1), "linear")
        dag.add_param(step_y, round(rng.uniform(0.22, 0.34) * dv, 1), "linear")
        dag.add_param(neck_x, round(rng.uniform(0.24, 0.36) * wv, 1), "linear")
        # 12-vertex stepped symmetric profile
        stmts = [
            f"{pts_var} = ["
            f"(-{w} / 2, -{d} / 2), ({w} / 2, -{d} / 2), "
            f"({w} / 2, -{d} / 2 + {step_y}), ({w} / 2 - {step_x}, -{d} / 2 + {step_y}), "
            f"({w} / 2 - {step_x}, {d} / 2 - {step_y}), ({neck_x} / 2, {d} / 2 - {step_y}), "
            f"({neck_x} / 2, {d} / 2), (-{neck_x} / 2, {d} / 2), "
            f"(-{neck_x} / 2, {d} / 2 - {step_y}), (-{w} / 2 + {step_x}, {d} / 2 - {step_y}), "
            f"(-{w} / 2 + {step_x}, -{d} / 2 + {step_y}), (-{w} / 2, -{d} / 2 + {step_y})]",
            f"{base_var} = cq.Workplane('XY').polyline({pts_var}).close().extrude({h})",
        ]
    elif shape_kind == "chamfered_octagon":
        cx = reg.claim("corner_x")
        cy = reg.claim("corner_y")
        dag.add_param(cx, round(rng.uniform(0.16, 0.28) * wv, 1), "linear")
        dag.add_param(cy, round(rng.uniform(0.18, 0.30) * dv, 1), "linear")
        # 8-vertex chamfered octagon
        stmts = [
            f"{pts_var} = ["
            f"(-{w} / 2 + {cx}, -{d} / 2), ({w} / 2 - {cx}, -{d} / 2), "
            f"({w} / 2, -{d} / 2 + {cy}), ({w} / 2, {d} / 2 - {cy}), "
            f"({w} / 2 - {cx}, {d} / 2), (-{w} / 2 + {cx}, {d} / 2), "
            f"(-{w} / 2, {d} / 2 - {cy}), (-{w} / 2, -{d} / 2 + {cy})]",
            f"{base_var} = cq.Workplane('XY').polyline({pts_var}).close().extrude({h})",
        ]
    elif shape_kind == "notched_bracket":
        nw = reg.claim("notch_w")
        nd = reg.claim("notch_d")
        ch = reg.claim("bevel_s")
        dag.add_param(nw, round(rng.uniform(0.24, 0.38) * wv, 1), "linear")
        dag.add_param(nd, round(rng.uniform(0.22, 0.34) * dv, 1), "linear")
        dag.add_param(ch, round(rng.uniform(0.10, 0.18) * min(wv, dv), 1), "linear")
        # 10-vertex notched bracket with beveled corners
        stmts = [
            f"{pts_var} = ["
            f"(-{w} / 2, -{d} / 2), ({w} / 2, -{d} / 2), "
            f"({w} / 2, {d} / 2 - {ch}), ({w} / 2 - {ch}, {d} / 2), "
            f"({nw} / 2, {d} / 2), ({nw} / 2, {d} / 2 - {nd}), "
            f"(-{nw} / 2, {d} / 2 - {nd}), (-{nw} / 2, {d} / 2), "
            f"(-{w} / 2 + {ch}, {d} / 2), (-{w} / 2, {d} / 2 - {ch})]",
            f"{base_var} = cq.Workplane('XY').polyline({pts_var}).close().extrude({h})",
        ]
    else:  # serrated_plate (12-14 vertices)
        n_teeth = 2 if rng.random() < 0.5 else 3
        tooth_d = reg.claim("tooth_d")
        dag.add_param(tooth_d, round(rng.uniform(0.12, 0.22) * dv, 1), "linear")
        if n_teeth == 2:
            # 12 vertices
            stmts = [
                f"{pts_var} = ["
                f"(-{w} / 2, -{d} / 2), ({w} / 2, -{d} / 2), ({w} / 2, {d} / 2), "
                f"({w} * 0.30, {d} / 2), ({w} * 0.30, {d} / 2 - {tooth_d}), "
                f"({w} * 0.10, {d} / 2 - {tooth_d}), ({w} * 0.10, {d} / 2), "
                f"(-{w} * 0.10, {d} / 2), (-{w} * 0.10, {d} / 2 - {tooth_d}), "
                f"(-{w} * 0.30, {d} / 2 - {tooth_d}), (-{w} * 0.30, {d} / 2), (-{w} / 2, {d} / 2)]",
                f"{base_var} = cq.Workplane('XY').polyline({pts_var}).close().extrude({h})",
            ]
        else:
            # 14 vertices (symmetric top + bottom side notches)
            side_d = reg.claim("side_d")
            dag.add_param(side_d, round(rng.uniform(0.10, 0.16) * wv, 1), "linear")
            stmts = [
                f"{pts_var} = ["
                f"(-{w} / 2, -{d} / 2), ({w} / 2, -{d} / 2), "
                f"({w} / 2, -{d} * 0.15), ({w} / 2 - {side_d}, -{d} * 0.15), "
                f"({w} / 2 - {side_d}, {d} * 0.15), ({w} / 2, {d} * 0.15), ({w} / 2, {d} / 2), "
                f"({w} * 0.22, {d} / 2), ({w} * 0.22, {d} / 2 - {tooth_d}), "
                f"(-{w} * 0.22, {d} / 2 - {tooth_d}), (-{w} * 0.22, {d} / 2), "
                f"(-{w} / 2, {d} / 2), (-{w} / 2, {d} * 0.15), (-{w} / 2 + {side_d}, {d} * 0.15), "
                f"(-{w} / 2 + {side_d}, -{d} * 0.15), (-{w} / 2, -{d} * 0.15)]",
                f"{base_var} = cq.Workplane('XY').polyline({pts_var}).close().extrude({h})",
            ]

    return StageBlock("base_mode2", ["extrude", "polyline", shape_kind], stmts, base_var), {
        "mode": "general_polygon",
        "variant": shape_kind,
        "w": wv,
        "d": dv,
        "h": hv,
    }


def _build_mode3_line_arc_contour(
    rng: random.Random,
    dag: DesignDAG,
    reg: NameRegistry,
) -> tuple[StageBlock, dict]:
    """Mode 3: Mixed line + threePointArc / radiusArc closed contours."""
    variant = rng.choice(("domed_arch", "stadium_ear", "rounded_saddle", "crank_link"))
    w = reg.claim("span_w")
    d = reg.claim("body_d")
    h = reg.claim("body_h")
    dag.add_param(w, round(rng.uniform(75.0, 120.0), 1), "linear")
    dag.add_param(d, round(rng.uniform(44.0, 72.0), 1), "linear")
    dag.add_param(h, round(rng.uniform(14.0, 28.0), 1), "linear")
    wv = dag.get_param(w).value
    dv = dag.get_param(d).value
    hv = dag.get_param(h).value
    base_var = reg.fresh("body")

    if variant == "domed_arch":
        rise = reg.claim("dome_rise")
        dag.add_param(rise, round(rng.uniform(0.28, 0.45) * dv, 1), "linear")
        stmts = [
            f"{base_var} = ("
            f"cq.Workplane('XY')"
            f".moveTo(-{w} / 2, -{d} / 2)"
            f".lineTo({w} / 2, -{d} / 2)"
            f".lineTo({w} / 2, {d} * 0.15)"
            f".threePointArc((0, {d} * 0.15 + {rise}), (-{w} / 2, {d} * 0.15))"
            f".close().extrude({h})"
            f")",
        ]
        tags = ["extrude", "threePointArc", "domed_arch"]
    elif variant == "stadium_ear":
        dag.params = [p for p in dag.params if p.name != d]
        ear_r = reg.claim("ear_r")
        dag.add_param(ear_r, round(rng.uniform(0.32, 0.48) * dv, 1), "linear")
        stmts = [
            f"{base_var} = ("
            f"cq.Workplane('XY')"
            f".moveTo(-{w} / 2, -{ear_r})"
            f".lineTo({w} / 2, -{ear_r})"
            f".threePointArc(({w} / 2 + {ear_r}, 0), ({w} / 2, {ear_r}))"
            f".lineTo(-{w} / 2, {ear_r})"
            f".threePointArc((-{w} / 2 - {ear_r}, 0), (-{w} / 2, -{ear_r}))"
            f".close().extrude({h})"
            f")",
        ]
        tags = ["extrude", "threePointArc", "stadium_ear"]
    elif variant == "rounded_saddle":
        dip = reg.claim("saddle_dip")
        dag.add_param(dip, round(rng.uniform(0.18, 0.30) * dv, 1), "linear")
        stmts = [
            f"{base_var} = ("
            f"cq.Workplane('XY')"
            f".moveTo(-{w} / 2, -{d} / 2)"
            f".lineTo({w} / 2, -{d} / 2)"
            f".lineTo({w} / 2, {d} / 2)"
            f".threePointArc((0, {d} / 2 - {dip}), (-{w} / 2, {d} / 2))"
            f".close().extrude({h})"
            f")",
        ]
        tags = ["extrude", "threePointArc", "rounded_saddle"]
    else:  # crank_link via radiusArc with safe R > half chord
        dag.params = [p for p in dag.params if p.name != d]
        arc_r = reg.claim("lobe_r")
        # Ensure end-to-end distance along Y is 2*end_h; choose R clearly larger than half span
        end_h = reg.claim("end_h")
        dag.add_param(end_h, round(0.45 * dv, 1), "linear")
        dag.add_param(arc_r, round(0.55 * wv, 1), "linear")
        stmts = [
            f"{base_var} = ("
            f"cq.Workplane('XY')"
            f".moveTo(-{w} / 2, -{end_h} / 2)"
            f".radiusArc(({w} / 2, -{end_h} / 2), -{arc_r} * 1.4)"
            f".lineTo({w} / 2, {end_h} / 2)"
            f".radiusArc((-{w} / 2, {end_h} / 2), -{arc_r} * 1.4)"
            f".close().extrude({h})"
            f")",
        ]
        tags = ["extrude", "radiusArc", "crank_link"]

    return StageBlock("base_mode3", tags, stmts, base_var), {
        "mode": "line_arc_contour",
        "variant": variant,
        "w": wv,
        "d": dv,
        "h": hv,
    }


def _build_mode4_windowed_array(
    rng: random.Random,
    dag: DesignDAG,
    reg: NameRegistry,
) -> tuple[StageBlock, dict]:
    """Mode 4: Base plate/ring with concentric / multi-hole / windowed inner cutouts."""
    variant = rng.choice(("ring_polar", "slotted_plate", "windowed_rect"))
    base_var = reg.fresh("body")

    if variant == "ring_polar":
        outer_r = reg.claim("outer_r")
        inner_r = reg.claim("inner_r")
        bolt_r = reg.claim("bolt_r")
        n_holes = reg.claim("n_bolts")
        h = reg.claim("ring_h")
        orv = round(rng.uniform(46.0, 72.0), 1)
        irv = round(rng.uniform(0.32, 0.46) * orv, 1)
        brv = round(rng.uniform(0.08, 0.11) * orv, 1)
        hv = round(rng.uniform(12.0, 24.0), 1)
        dag.add_param(outer_r, orv, "linear")
        dag.add_param(inner_r, irv, "linear")
        dag.add_param(bolt_r, brv, "linear")
        dag.add_param(n_holes, rng.choice((4, 6, 8)), "count")
        dag.add_param(h, hv, "linear")
        pcd = reg.claim("bolt_pcd")
        dag.add_derived(pcd, f"({outer_r} + {inner_r}) * 0.5")
        stmts = [
            f"{base_var} = ("
            f"cq.Workplane('XY').circle({outer_r}).circle({inner_r}).extrude({h})"
            f".faces('>Z').workplane()"
            f".polarArray({pcd}, 0, 360, {n_holes}).circle({bolt_r}).cutThruAll()"
            f")",
        ]
        info = {"mode": "windowed_array", "variant": variant, "w": 2 * orv, "d": 2 * orv, "h": hv}
    elif variant == "slotted_plate":
        w = reg.claim("plate_w")
        d = reg.claim("plate_d")
        h = reg.claim("plate_h")
        slot_l = reg.claim("slot_len")
        slot_w = reg.claim("slot_w")
        wv = round(rng.uniform(85.0, 125.0), 1)
        dv = round(rng.uniform(60.0, 90.0), 1)
        hv = round(rng.uniform(12.0, 22.0), 1)
        dag.add_param(w, wv, "linear")
        dag.add_param(d, dv, "linear")
        dag.add_param(h, hv, "linear")
        dag.add_param(slot_l, round(rng.uniform(0.45, 0.62) * wv, 1), "linear")
        dag.add_param(slot_w, round(rng.uniform(0.14, 0.22) * dv, 1), "linear")
        stmts = [
            f"{base_var} = ("
            f"cq.Workplane('XY').rect({w}, {d}).slot2D({slot_l}, {slot_w}).extrude({h})"
            f")",
        ]
        info = {"mode": "windowed_array", "variant": variant, "w": wv, "d": dv, "h": hv}
    else:  # windowed_rect with rarray
        w = reg.claim("plate_w")
        d = reg.claim("plate_d")
        h = reg.claim("plate_h")
        win_w = reg.claim("win_w")
        win_d = reg.claim("win_d")
        wv = round(rng.uniform(90.0, 130.0), 1)
        dv = round(rng.uniform(65.0, 95.0), 1)
        hv = round(rng.uniform(12.0, 24.0), 1)
        dag.add_param(w, wv, "linear")
        dag.add_param(d, dv, "linear")
        dag.add_param(h, hv, "linear")
        dag.add_param(win_w, round(rng.uniform(0.20, 0.28) * wv, 1), "linear")
        dag.add_param(win_d, round(rng.uniform(0.22, 0.30) * dv, 1), "linear")
        stmts = [
            f"{base_var} = ("
            f"cq.Workplane('XY').rect({w}, {d}).extrude({h})"
            f".faces('>Z').workplane().rarray({w} * 0.44, {d} * 0.44, 2, 2)"
            f".rect({win_w}, {win_d}).cutThruAll()"
            f")",
        ]
        info = {"mode": "windowed_array", "variant": variant, "w": wv, "d": dv, "h": hv}

    return StageBlock("base_mode4", ["extrude", "cutThruAll", variant], stmts, base_var), info


def _build_revolved_hub_base(
    rng: random.Random,
    dag: DesignDAG,
    reg: NameRegistry,
) -> tuple[StageBlock, dict]:
    """Stepped revolved hub / flange / pulley profile for zero2cad_mid diversity."""
    r1 = reg.claim("flange_r")
    r2 = reg.claim("hub_r")
    r3 = reg.claim("bore_r")
    h1 = reg.claim("flange_h")
    h2 = reg.claim("hub_h")
    r1v = round(rng.uniform(44.0, 66.0), 1)
    r2v = round(rng.uniform(0.54, 0.70) * r1v, 1)
    r3v = round(rng.uniform(0.24, 0.36) * r1v, 1)
    h1v = round(rng.uniform(12.0, 20.0), 1)
    h2v = round(rng.uniform(18.0, 34.0), 1)
    dag.add_param(r1, r1v, "linear")
    dag.add_param(r2, r2v, "linear")
    dag.add_param(r3, r3v, "linear")
    dag.add_param(h1, h1v, "linear")
    dag.add_param(h2, h2v, "linear")
    pts = reg.fresh("rev_pts")
    base_var = reg.fresh("body")
    stmts = [
        f"{pts} = [({r3}, 0), ({r1}, 0), ({r1}, {h1}), ({r2}, {h1}), ({r2}, {h1} + {h2}), ({r3}, {h1} + {h2})]",
        f"{base_var} = cq.Workplane('XZ').polyline({pts}).close().revolve(360, (0, 0, 0), (0, 1, 0))",
    ]
    return StageBlock("base_revolve", ["revolve", "polyline", "stepped_hub"], stmts, base_var), {
        "mode": "revolved_hub",
        "variant": "stepped_hub",
        "w": 2 * r1v,
        "d": 2 * r1v,
        "h": h1v + h2v,
    }


def _build_deepcad_simple(
    rng: random.Random,
    dag: DesignDAG,
    reg: NameRegistry,
) -> tuple[StageBlock, dict]:
    """Lightweight 1-stage base for 4-12 face DeepCAD / Fusion360-like solids."""
    variant = rng.choice((
        "rect_block",
        "cyl_disc",
        "tube_ring",
        "hex_prism",
        "pent_prism",
        "l_angle_bar",
        "t_bar",
        "chamf_plate",
        "arch_block",
        "stadium_bar",
        "slot_block",
        "step_block_union",
    ))
    body_var = reg.fresh("body")
    w = reg.claim("base_w")
    d = reg.claim("base_d")
    h = reg.claim("base_h")
    wv = round(rng.uniform(55.0, 120.0), 1)
    dv = round(rng.uniform(40.0, 95.0), 1)
    hv = round(rng.uniform(12.0, 46.0), 1)

    if variant == "rect_block":
        dag.add_param(w, wv, "linear")
        dag.add_param(d, dv, "linear")
        dag.add_param(h, hv, "linear")
        stmts = [f"{body_var} = cq.Workplane('XY').rect({w}, {d}).extrude({h})"]
        tags = ["extrude", "rect"]
    elif variant == "cyl_disc":
        r = reg.claim("outer_r")
        rv = round(rng.uniform(30.0, 62.0), 1)
        dag.add_param(r, rv, "linear")
        dag.add_param(h, hv, "linear")
        stmts = [f"{body_var} = cq.Workplane('XY').circle({r}).extrude({h})"]
        tags = ["extrude", "circle"]
        wv = dv = 2.0 * rv
    elif variant == "tube_ring":
        ro = reg.claim("outer_r")
        ri = reg.claim("inner_r")
        rov = round(rng.uniform(36.0, 68.0), 1)
        riv = round(rng.uniform(0.38, 0.65) * rov, 1)
        dag.add_param(ro, rov, "linear")
        dag.add_param(ri, riv, "linear")
        dag.add_param(h, hv, "linear")
        stmts = [f"{body_var} = cq.Workplane('XY').circle({ro}).circle({ri}).extrude({h})"]
        tags = ["extrude", "circle", "ring"]
        wv = dv = 2.0 * rov
    elif variant in ("hex_prism", "pent_prism"):
        n_sides = 6 if variant == "hex_prism" else 5
        dia = reg.claim("poly_d")
        dv_p = round(rng.uniform(55.0, 115.0), 1)
        dag.add_param(dia, dv_p, "linear")
        dag.add_param(h, hv, "linear")
        stmts = [f"{body_var} = cq.Workplane('XY').polygon({n_sides}, {dia}).extrude({h})"]
        tags = ["extrude", "polygon", variant]
        wv = dv = dv_p
    elif variant == "l_angle_bar":
        leg_w = reg.claim("leg_w")
        leg_d = reg.claim("leg_d")
        dag.add_param(w, wv, "linear")
        dag.add_param(d, dv, "linear")
        dag.add_param(h, hv, "linear")
        dag.add_param(leg_w, round(rng.uniform(0.28, 0.45) * wv, 1), "linear")
        dag.add_param(leg_d, round(rng.uniform(0.28, 0.45) * dv, 1), "linear")
        pts = reg.fresh("l_pts")
        stmts = [
            f"{pts} = [(-{w} / 2, -{d} / 2), ({w} / 2, -{d} / 2), ({w} / 2, -{d} / 2 + {leg_d}), "
            f"(-{w} / 2 + {leg_w}, -{d} / 2 + {leg_d}), (-{w} / 2 + {leg_w}, {d} / 2), (-{w} / 2, {d} / 2)]",
            f"{body_var} = cq.Workplane('XY').polyline({pts}).close().extrude({h})",
        ]
        tags = ["extrude", "polyline", "l_angle"]
    elif variant == "t_bar":
        stem_w = reg.claim("stem_w")
        head_d = reg.claim("head_d")
        dag.add_param(w, wv, "linear")
        dag.add_param(d, dv, "linear")
        dag.add_param(h, hv, "linear")
        dag.add_param(stem_w, round(rng.uniform(0.28, 0.46) * wv, 1), "linear")
        dag.add_param(head_d, round(rng.uniform(0.28, 0.44) * dv, 1), "linear")
        pts = reg.fresh("t_pts")
        stmts = [
            f"{pts} = [(-{stem_w} / 2, -{d} / 2), ({stem_w} / 2, -{d} / 2), ({stem_w} / 2, {d} / 2 - {head_d}), "
            f"({w} / 2, {d} / 2 - {head_d}), ({w} / 2, {d} / 2), (-{w} / 2, {d} / 2), "
            f"(-{w} / 2, {d} / 2 - {head_d}), (-{stem_w} / 2, {d} / 2 - {head_d})]",
            f"{body_var} = cq.Workplane('XY').polyline({pts}).close().extrude({h})",
        ]
        tags = ["extrude", "polyline", "t_bar"]
    elif variant == "chamf_plate":
        bev = reg.claim("bevel_w")
        dag.add_param(w, wv, "linear")
        dag.add_param(d, dv, "linear")
        dag.add_param(h, hv, "linear")
        dag.add_param(bev, round(rng.uniform(0.14, 0.24) * min(wv, dv), 1), "linear")
        pts = reg.fresh("poly_pts")
        stmts = [
            f"{pts} = [(-{w} / 2 + {bev}, -{d} / 2), ({w} / 2 - {bev}, -{d} / 2), "
            f"({w} / 2, -{d} / 2 + {bev}), ({w} / 2, {d} / 2 - {bev}), "
            f"({w} / 2 - {bev}, {d} / 2), (-{w} / 2 + {bev}, {d} / 2), "
            f"(-{w} / 2, {d} / 2 - {bev}), (-{w} / 2, -{d} / 2 + {bev})]",
            f"{body_var} = cq.Workplane('XY').polyline({pts}).close().extrude({h})",
        ]
        tags = ["extrude", "polyline", "chamf_plate"]
    elif variant == "arch_block":
        rise = reg.claim("arch_rise")
        dag.add_param(w, wv, "linear")
        dag.add_param(d, dv, "linear")
        dag.add_param(h, hv, "linear")
        dag.add_param(rise, round(rng.uniform(0.28, 0.45) * dv, 1), "linear")
        stmts = [
            f"{body_var} = cq.Workplane('XY').moveTo(-{w} / 2, -{d} / 2)"
            f".lineTo({w} / 2, -{d} / 2).lineTo({w} / 2, {d} * 0.15)"
            f".threePointArc((0, {d} * 0.15 + {rise}), (-{w} / 2, {d} * 0.15))"
            f".close().extrude({h})"
        ]
        tags = ["extrude", "threePointArc", "arch_block"]
    elif variant == "stadium_bar":
        ear_r = reg.claim("end_r")
        dag.add_param(w, round(rng.uniform(55.0, 95.0), 1), "linear")
        dag.add_param(ear_r, round(rng.uniform(16.0, 28.0), 1), "linear")
        dag.add_param(h, hv, "linear")
        stmts = [
            f"{body_var} = cq.Workplane('XY').moveTo(-{w} / 2, -{ear_r})"
            f".lineTo({w} / 2, -{ear_r})"
            f".threePointArc(({w} / 2 + {ear_r}, 0), ({w} / 2, {ear_r}))"
            f".lineTo(-{w} / 2, {ear_r})"
            f".threePointArc((-{w} / 2 - {ear_r}, 0), (-{w} / 2, -{ear_r}))"
            f".close().extrude({h})"
        ]
        tags = ["extrude", "threePointArc", "stadium_bar"]
    elif variant == "slot_block":
        slot_l = reg.claim("slot_len")
        slot_w = reg.claim("slot_w")
        dag.add_param(w, wv, "linear")
        dag.add_param(d, dv, "linear")
        dag.add_param(h, hv, "linear")
        dag.add_param(slot_l, round(rng.uniform(0.42, 0.62) * wv, 1), "linear")
        dag.add_param(slot_w, round(rng.uniform(0.20, 0.34) * dv, 1), "linear")
        stmts = [f"{body_var} = cq.Workplane('XY').rect({w}, {d}).slot2D({slot_l}, {slot_w}).extrude({h})"]
        tags = ["extrude", "slot2D"]
    else:  # step_block_union (2-primitive union -> 8-10 faces)
        step_w = reg.claim("step_w")
        step_h = reg.claim("step_h")
        dag.add_param(w, wv, "linear")
        dag.add_param(d, dv, "linear")
        dag.add_param(h, round(rng.uniform(10.0, 22.0), 1), "linear")
        dag.add_param(step_w, round(rng.uniform(0.32, 0.56) * wv, 1), "linear")
        dag.add_param(step_h, round(rng.uniform(12.0, 28.0), 1), "linear")
        stmts = [
            f"{body_var} = cq.Workplane('XY').rect({w}, {d}).extrude({h}).union("
            f"cq.Workplane('XY').center(-({w} - {step_w}) / 2, 0).rect({step_w}, {d}).extrude({h} + {step_h}))"
        ]
        tags = ["extrude", "union", "step_block"]

    return StageBlock("base_deepcad_simple", tags, stmts, body_var), {
        "mode": "deepcad_simple",
        "variant": variant,
        "w": wv,
        "d": dv,
        "h": hv,
    }


def _try_append_stage(
    dag: DesignDAG,
    prev_res: ExecResult,
    stage: StageBlock,
    new_params: list[tuple[str, float | int, str]],
    new_derived: list[tuple[str, str]] | None = None,
    *,
    timeout: float = 12.0,
) -> ExecResult | None:
    """Tentatively add a stage, compile, execute, and verify with differential_witness."""
    trial = dag.clone()
    for name, val, kind in new_params:
        trial.add_param(name, val, kind)
    for name, expr in (new_derived or ()):
        trial.add_derived(name, expr)
    trial.stages.append(stage)
    trial.final_var = stage.out_var
    code = compile_dag(trial, strip_comments=True)
    res = exec_cadquery_isolated(code, timeout=timeout, keep_shape=True)
    ok, _reason = differential_witness(prev_res, res)
    if not ok:
        return None
    dag.params = trial.params
    dag.derived = trial.derived
    dag.stages = trial.stages
    dag.final_var = trial.final_var
    return res


def generate_regime_a_sample(
    rng: random.Random,
    sub_regime: str = "deepcad_f360",
    *,
    mode: str | None = None,
    thin_target: bool | None = None,
) -> tuple[DesignDAG, ExecResult, PortBundle]:
    """Generate a single verified Regime-A DesignDAG, executed solid, and typed PortBundle."""
    if sub_regime not in ("deepcad_f360", "zero2cad_mid"):
        raise ValueError(f"Unsupported sub_regime: {sub_regime!r}")

    modes = ["primitive_union", "general_polygon", "line_arc_contour", "windowed_array"]
    if sub_regime == "zero2cad_mid":
        modes.append("revolved_hub")

    for _attempt in range(10):
        use_simple = False
        if sub_regime == "deepcad_f360" and (mode == "deepcad_simple" or (mode is None and rng.random() < 0.55)):
            use_simple = True
            chosen_mode = "deepcad_simple"
        else:
            chosen_mode = mode if mode is not None else rng.choice(modes)
        dag = DesignDAG(regime="regime_a", family_tag=f"{sub_regime}_{chosen_mode}")
        reg = NameRegistry()

        if use_simple:
            base_stage, info = _build_deepcad_simple(rng, dag, reg)
        elif chosen_mode == "primitive_union":
            base_stage, info = _build_mode1_primitive_union(rng, dag, reg)
        elif chosen_mode == "general_polygon":
            base_stage, info = _build_mode2_general_polygon(rng, dag, reg)
        elif chosen_mode == "line_arc_contour":
            base_stage, info = _build_mode3_line_arc_contour(rng, dag, reg)
        elif chosen_mode == "windowed_array":
            base_stage, info = _build_mode4_windowed_array(rng, dag, reg)
        else:
            base_stage, info = _build_revolved_hub_base(rng, dag, reg)

        if thin_target is None:
            want_thin = (rng.random() < 0.44) if sub_regime == "deepcad_f360" else (rng.random() < 0.25)
        else:
            want_thin = bool(thin_target)
        if want_thin and chosen_mode != "revolved_hub":
            span_max = max(float(info.get("w", 100.0)), float(info.get("d", 80.0)), 1.0)
            thin_ratio = rng.uniform(0.048, 0.115)
            new_h = round(max(4.5, thin_ratio * span_max), 1)
            for p in dag.params:
                if p.kind == "linear" and p.name in ("base_h", "body_h", "plate_h", "ring_h"):
                    p.value = new_h
                    info["h"] = new_h
                elif p.kind == "linear" and p.name == "step_h":
                    p.value = round(max(2.0, min(new_h * 0.35, 0.028 * span_max)), 1)

        dag.stages.append(base_stage)
        dag.final_var = base_stage.out_var
        base_code = compile_dag(dag, strip_comments=True)
        curr_res = exec_cadquery_isolated(base_code, timeout=15.0, keep_shape=True)
        if not curr_res.valid or curr_res.shape is None:
            continue

        # Target stage budget: simple mode does 0-1 extra clean op (4-12 faces)
        if use_simple:
            if curr_res.faces < 4:
                target_extra = rng.choice((1, 2))
            elif curr_res.faces >= 10:
                target_extra = 0
            elif curr_res.faces >= 7:
                target_extra = rng.choice((0, 1))
            else:
                target_extra = rng.choice((0, 1, 2))
        else:
            target_extra = rng.randint(1, 3) if sub_regime == "deepcad_f360" else rng.randint(2, 4)
        curr_var = dag.final_var
        ports = extract_all_ports(curr_res.shape)
        has_center_cut = False
        has_edge_finish = False
        used_side_sels: set[str] = set()

        for step_idx in range(target_extra):
            if ports.envelope is None:
                break
            env = ports.envelope
            if use_simple:
                op_choices = ["thru_hole", "top_cut_pocket"] if want_thin else ["thru_hole", "top_cut_pocket", "top_boss"]
                if info["variant"] == "rect_block":
                    op_choices.append("thru_slot")
            else:
                op_choices = [] if want_thin else ["side_boss"]
                if not has_center_cut:
                    op_choices.extend(["top_cut_pocket", "thru_hole"] if want_thin else ["top_boss", "top_cut_pocket", "thru_hole"])
                    if sub_regime == "zero2cad_mid":
                        op_choices.extend(["cbore_hole", "csk_hole"])
                if sub_regime == "zero2cad_mid" and not has_edge_finish:
                    op_choices.extend(["edge_fillet", "edge_chamfer"])
            if not op_choices:
                break
            rng.shuffle(op_choices)

            added = False
            for op in op_choices:
                if op == "thru_slot":
                    if has_center_cut:
                        continue
                    top_p = [p for p in ports.planar if p.cardinal_label == "+Z" and p.safe_u >= 24.0 and p.safe_v >= 16.0]
                    if not top_p or abs(top_p[0].origin[2] - env.zmax) > 0.5:
                        continue
                    tp = top_p[0]
                    sl_v = round(max(12.0, min(0.50 * tp.safe_u, 0.45 * env.dx)), 1)
                    sw_v = round(max(5.0, min(0.32 * tp.safe_v, 0.40 * sl_v)), 1)
                    sl = reg.claim("slot_len")
                    sw = reg.claim("slot_w")
                    out_v = curr_var
                    stmt = f"{out_v} = {curr_var}.faces('>Z').workplane().slot2D({sl}, {sw}).cutThruAll()"
                    st = StageBlock(f"stage_{step_idx}_{op}", ["slot2D", "cutThruAll"], [stmt], out_v)
                    res2 = _try_append_stage(dag, curr_res, st, [(sl, sl_v, "linear"), (sw, sw_v, "linear")])
                    if res2 is not None:
                        has_center_cut = True
                        curr_res, curr_var, added = res2, out_v, True
                        break

                elif op == "top_boss":
                    if has_center_cut:
                        continue
                    top_p = [p for p in ports.planar if p.cardinal_label == "+Z" and p.safe_u >= 16.0 and p.safe_v >= 16.0]
                    if not top_p:
                        continue
                    tp = top_p[0]
                    bw_v = round(max(8.0, min(0.55 * tp.safe_u, 0.45 * env.dx)), 1)
                    bd_v = round(max(8.0, min(0.55 * tp.safe_v, 0.45 * env.dy)), 1)
                    bh_v = round(max(6.0, rng.uniform(0.35, 0.75) * min(env.dz, 30.0)), 1)
                    bw = reg.claim("boss_w")
                    bh = reg.claim("boss_h")
                    out_v = curr_var
                    if rng.random() < 0.45:
                        stmt = f"{out_v} = {curr_var}.faces('>Z').workplane().circle({bw} / 2).extrude({bh})"
                        params = [(bw, bw_v, "linear"), (bh, bh_v, "linear")]
                    else:
                        bd = reg.claim("boss_d")
                        stmt = f"{out_v} = {curr_var}.faces('>Z').workplane().rect({bw}, {bd}).extrude({bh})"
                        params = [(bw, bw_v, "linear"), (bd, bd_v, "linear"), (bh, bh_v, "linear")]
                    st = StageBlock(f"stage_{step_idx}_{op}", ["extrude", "union"], [stmt], out_v)
                    res2 = _try_append_stage(dag, curr_res, st, params)
                    if res2 is not None:
                        reg.mark_used(out_v)
                        curr_res, curr_var, added = res2, out_v, True
                        break

                elif op == "top_cut_pocket":
                    if has_center_cut:
                        continue
                    top_p = [p for p in ports.planar if p.cardinal_label == "+Z" and p.safe_u >= 18.0 and p.safe_v >= 18.0 and p.mat_depth >= 8.0]
                    if not top_p:
                        continue
                    tp = top_p[0]
                    if abs(tp.origin[2] - env.zmax) > 0.5:
                        continue
                    pw_v = round(max(8.0, min(0.50 * tp.safe_u, 0.40 * env.dx)), 1)
                    pd_v = round(max(8.0, min(0.50 * tp.safe_v, 0.40 * env.dy)), 1)
                    cut_d_v = round(max(4.0, min(0.52 * tp.mat_depth, 0.55 * env.dz)), 1)
                    pw = reg.claim("pocket_w")
                    cd = reg.claim("pocket_dpt")
                    out_v = curr_var
                    use_circle = rng.random() < 0.45
                    if use_circle:
                        stmt = f"{out_v} = {curr_var}.faces('>Z').workplane().circle({pw} / 2).cutBlind(-{cd})"
                        params = [(pw, pw_v, "linear"), (cd, cut_d_v, "linear")]
                    else:
                        pd = reg.claim("pocket_d")
                        stmt = f"{out_v} = {curr_var}.faces('>Z').workplane().rect({pw}, {pd}).cutBlind(-{cd})"
                        params = [(pw, pw_v, "linear"), (pd, pd_v, "linear"), (cd, cut_d_v, "linear")]
                    st = StageBlock(f"stage_{step_idx}_{op}", ["cutBlind"], [stmt], out_v)
                    res2 = _try_append_stage(dag, curr_res, st, params)
                    if res2 is not None:
                        reg.mark_used(out_v)
                        has_center_cut = True
                        curr_res, curr_var, added = res2, out_v, True
                        break

                elif op == "side_boss":
                    sel_map = {"+X": ">X", "-X": "<X", "+Y": ">Y", "-Y": "<Y"}
                    side_p = [
                        p for p in ports.planar
                        if p.cardinal_label in sel_map
                        and sel_map[p.cardinal_label] not in used_side_sels
                        and p.safe_u >= 10.0 and p.safe_v >= 10.0
                    ]
                    if not side_p:
                        continue
                    sp = side_p[0]
                    sel = sel_map[sp.cardinal_label]
                    sr_v = round(max(4.0, min(0.32 * min(sp.safe_u, sp.safe_v), 12.0)), 1)
                    sh_v = round(max(6.0, rng.uniform(0.10, 0.24) * env.max_dim), 1)
                    sr = reg.claim("lug_r")
                    sh = reg.claim("lug_h")
                    out_v = curr_var
                    stmt = f"{out_v} = {curr_var}.faces('{sel}').workplane().circle({sr}).extrude({sh})"
                    st = StageBlock(f"stage_{step_idx}_{op}", ["extrude", "side_boss"], [stmt], out_v)
                    res2 = _try_append_stage(dag, curr_res, st, [(sr, sr_v, "linear"), (sh, sh_v, "linear")])
                    if res2 is not None:
                        reg.mark_used(out_v)
                        used_side_sels.add(sel)
                        curr_res, curr_var, added = res2, out_v, True
                        break

                elif op == "thru_hole":
                    if has_center_cut:
                        continue
                    top_p = [p for p in ports.planar if p.cardinal_label == "+Z" and p.safe_u >= 14.0 and p.safe_v >= 14.0]
                    if not top_p or abs(top_p[0].origin[2] - env.zmax) > 0.5:
                        continue
                    tp = top_p[0]
                    hd_v = round(max(5.0, min(0.40 * min(tp.safe_u, tp.safe_v), 18.0)), 1)
                    hd = reg.claim("hole_d")
                    out_v = curr_var
                    stmt = f"{out_v} = {curr_var}.faces('>Z').workplane().hole({hd})"
                    st = StageBlock(f"stage_{step_idx}_{op}", ["hole"], [stmt], out_v)
                    res2 = _try_append_stage(dag, curr_res, st, [(hd, hd_v, "linear")])
                    if res2 is not None:
                        reg.mark_used(out_v)
                        has_center_cut = True
                        curr_res, curr_var, added = res2, out_v, True
                        break

                elif op == "cbore_hole":
                    if has_center_cut:
                        continue
                    top_p = [p for p in ports.planar if p.cardinal_label == "+Z" and p.safe_u >= 20.0 and p.safe_v >= 20.0 and p.mat_depth >= 10.0]
                    if not top_p or abs(top_p[0].origin[2] - env.zmax) > 0.5:
                        continue
                    tp = top_p[0]
                    hd_v = round(max(5.0, min(0.28 * min(tp.safe_u, tp.safe_v), 12.0)), 1)
                    cbd_v = round(hd_v * 1.8, 1)
                    cbh_v = round(max(4.0, min(0.42 * tp.mat_depth, 9.0)), 1)
                    hd = reg.claim("cb_hole_d")
                    cbd = reg.claim("cbore_d")
                    cbh = reg.claim("cbore_h")
                    out_v = curr_var
                    stmt = f"{out_v} = {curr_var}.faces('>Z').workplane().cboreHole({hd}, {cbd}, {cbh})"
                    st = StageBlock(f"stage_{step_idx}_{op}", ["cboreHole"], [stmt], out_v)
                    res2 = _try_append_stage(
                        dag, curr_res, st,
                        [(hd, hd_v, "linear"), (cbd, cbd_v, "linear"), (cbh, cbh_v, "linear")],
                    )
                    if res2 is not None:
                        reg.mark_used(out_v)
                        has_center_cut = True
                        curr_res, curr_var, added = res2, out_v, True
                        break

                elif op == "csk_hole":
                    if has_center_cut:
                        continue
                    top_p = [p for p in ports.planar if p.cardinal_label == "+Z" and p.safe_u >= 20.0 and p.safe_v >= 20.0 and p.mat_depth >= 10.0]
                    if not top_p or abs(top_p[0].origin[2] - env.zmax) > 0.5:
                        continue
                    tp = top_p[0]
                    hd_v = round(max(5.0, min(0.26 * min(tp.safe_u, tp.safe_v), 11.0)), 1)
                    cskd_v = round(hd_v * 1.9, 1)
                    hd = reg.claim("csk_hole_d")
                    cskd = reg.claim("csk_d")
                    out_v = curr_var
                    stmt = f"{out_v} = {curr_var}.faces('>Z').workplane().cskHole({hd}, {cskd}, 90)"
                    st = StageBlock(f"stage_{step_idx}_{op}", ["cskHole"], [stmt], out_v)
                    res2 = _try_append_stage(
                        dag, curr_res, st,
                        [(hd, hd_v, "linear"), (cskd, cskd_v, "linear")],
                    )
                    if res2 is not None:
                        reg.mark_used(out_v)
                        has_center_cut = True
                        curr_res, curr_var, added = res2, out_v, True
                        break

                elif op in ("edge_fillet", "edge_chamfer"):
                    if has_edge_finish:
                        continue
                    cand_edges = [e for e in ports.edges if e.selector in ("|Z", ">Z", "<Z") and e.max_safe_r >= 1.5]
                    if not cand_edges:
                        continue
                    ep = rng.choice(cand_edges)
                    rad_v = round(max(1.5, min(ep.max_safe_r * 0.85, 5.5)), 1)
                    rp = reg.claim("fillet_r" if op == "edge_fillet" else "chamfer_d")
                    out_v = curr_var
                    method = "fillet" if op == "edge_fillet" else "chamfer"
                    stmt = f"{out_v} = {curr_var}.edges('{ep.selector}').{method}({rp})"
                    st = StageBlock(f"stage_{step_idx}_{op}", [method], [stmt], out_v)
                    res2 = _try_append_stage(dag, curr_res, st, [(rp, rad_v, "linear")])
                    if res2 is not None:
                        reg.mark_used(out_v)
                        has_edge_finish = True
                        curr_res, curr_var, added = res2, out_v, True
                        break

            if not added:
                break
            if curr_res.shape is not None:
                ports = extract_all_ports(curr_res.shape)

        # Face-count gate per sub-regime
        if use_simple:
            lo_f, hi_f = (4, 12)
        else:
            lo_f, hi_f = (4, 35) if sub_regime == "deepcad_f360" else (10, 58)
        if lo_f <= curr_res.faces <= hi_f and curr_res.shape is not None:
            return dag, curr_res, ports

    raise RuntimeError(f"Failed to synthesize valid Regime-A sample for sub_regime={sub_regime}")
