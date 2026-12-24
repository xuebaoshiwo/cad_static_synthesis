from __future__ import annotations

import math
import random

from compobrep.compiler import DesignDAG, DerivedSpec, HelperDef, NameRegistry, ParamSpec, StageBlock
from compobrep.ports import PortBundle


MODULE_META = {
    "name": "f09_pocket_with_standoff_bosses",
    "role": "feature",
    "port_types": ["planar"],
    "hard_tiers": ["05_shell_cavity_housing"],
    "op_tags": ["cutBlind", "extrude", "union", "hole"],
}


def apply_feature(
    dag: DesignDAG,
    ports: PortBundle,
    rng: random.Random,
    reg: NameRegistry,
) -> bool:
    candidates = []
    for port in ports.planar:
        if not all(
            math.isfinite(value)
            for value in (
                port.safe_u,
                port.safe_v,
                port.mat_depth,
                *port.origin,
                *port.x_dir,
                *port.normal,
            )
        ):
            continue
        if port.safe_u < 28.0 or port.safe_v < 28.0 or port.mat_depth < 10.0:
            continue
        if abs(sum(v * v for v in port.normal) - 1.0) > 0.001:
            continue
        if abs(sum(v * v for v in port.x_dir) - 1.0) > 0.001:
            continue
        if abs(sum(x * n for x, n in zip(port.x_dir, port.normal))) > 0.001:
            continue
        candidates.append(port)

    if not candidates:
        return False

    port = rng.choice(candidates)
    pocket_u = round(port.safe_u * rng.uniform(0.74, 0.84), 2)
    pocket_v = round(port.safe_v * rng.uniform(0.74, 0.84), 2)
    pocket_depth = round(port.mat_depth * rng.uniform(0.42, 0.51), 2)
    short_side = min(pocket_u, pocket_v)
    boss_count = rng.choice((2, 4))
    boss_radius = round(short_side * rng.uniform(0.105, 0.13), 2)
    boss_height = round(pocket_depth * rng.uniform(0.73, 0.77), 2)
    pilot_diameter = round(boss_radius * rng.uniform(0.72, 0.86), 2)
    pilot_depth = round(boss_height * rng.uniform(0.65, 0.78), 2)
    embed_depth = round(pocket_depth * 0.04, 2)
    entry_clearance = round(pocket_depth * 0.04, 2)

    use_u = boss_count == 4 or pocket_u >= pocket_v
    use_v = boss_count == 4 or pocket_v > pocket_u
    offset_u = round(pocket_u * rng.uniform(0.25, 0.29), 2) if use_u else 0.0
    offset_v = round(pocket_v * rng.uniform(0.25, 0.29), 2) if use_v else 0.0

    if not (
        0.0 < pocket_u < port.safe_u
        and 0.0 < pocket_v < port.safe_v
        and 0.0 < pocket_depth <= 0.55 * port.mat_depth
        and 0.0 < embed_depth < port.mat_depth - pocket_depth
        and 0.0 < entry_clearance < pocket_depth - boss_height
        and 0.0 < pilot_depth < boss_height < pocket_depth
        and 0.0 < pilot_diameter < 2.0 * boss_radius
        and offset_u + boss_radius < 0.5 * pocket_u
        and offset_v + boss_radius < 0.5 * pocket_v
        and (not use_u or offset_u > boss_radius)
        and (not use_v or offset_v > boss_radius)
    ):
        return False

    base_var = dag.final_var

    def linear(preferred: str, value: float) -> str:
        name = reg.claim(preferred)
        dag.add_param(name, round(float(value), 2), kind="linear", precision=2)
        return name

    ox = linear("pocket_origin_x", port.origin[0])
    oy = linear("pocket_origin_y", port.origin[1])
    oz = linear("pocket_origin_z", port.origin[2])
    width = linear("pocket_width", pocket_u)
    length = linear("pocket_length", pocket_v)
    depth = linear("pocket_depth", pocket_depth)
    clearance = linear("pocket_entry_clearance", entry_clearance)
    radius = linear("standoff_radius", boss_radius)
    height = linear("standoff_height", boss_height)
    embed = linear("standoff_embed_depth", embed_depth)
    diameter = linear("standoff_pilot_diameter", pilot_diameter)
    drill_depth = linear("standoff_pilot_depth", pilot_depth)
    du = linear("standoff_offset_u", offset_u) if use_u else "0"
    dv = linear("standoff_offset_v", offset_v) if use_v else "0"

    if boss_count == 4:
        points_expr = (
            f"[(-{du}, -{dv}), ({du}, -{dv}), "
            f"({du}, {dv}), (-{du}, {dv})]"
        )
    elif use_u:
        points_expr = f"[(-{du}, 0), ({du}, 0)]"
    else:
        points_expr = f"[(0, -{dv}), (0, {dv})]"

    x_dir = "(" + ", ".join(f"{v:.4f}" for v in port.x_dir) + ")"
    normal = "(" + ", ".join(f"{v:.4f}" for v in port.normal) + ")"
    plane = reg.claim("pocket_plane")
    centers = reg.claim("standoff_centers")
    bosses = reg.claim("standoff_bosses")

    stmts = [
        f"{plane} = cq.Plane(origin=({ox}, {oy}, {oz}), xDir={x_dir}, normal={normal})",
        f"{centers} = {points_expr}",
        f"{base_var} = (cq.Workplane({plane})"
        f".transformed(offset=(0, 0, {clearance}))"
        f".newObject([{base_var}.val()])"
        f".pushPoints([(0, 0)])"
        f".rect({width}, {length})"
        f".cutBlind(-({depth} + {clearance})))",
        f"{bosses} = (cq.Workplane({plane})"
        f".transformed(offset=(0, 0, -{depth} - {embed}))"
        f".pushPoints({centers})"
        f".circle({radius})"
        f".extrude({height} + {embed}, combine=False))",
        f"{base_var} = {base_var}.union({bosses})",
        f"{base_var} = (cq.Workplane({plane})"
        f".transformed(offset=(0, 0, -{depth} + {height}))"
        f".newObject([{base_var}.val()])"
        f".pushPoints({centers})"
        f".hole({diameter}, depth={drill_depth}))",
    ]

    dag.stages.append(
        StageBlock(
            stage_id=reg.claim(MODULE_META["name"]),
            op_tags=list(MODULE_META["op_tags"]),
            stmts=stmts,
            out_var=base_var,
        )
    )
    dag.final_var = base_var
    return True
