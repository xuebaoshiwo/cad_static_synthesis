from __future__ import annotations

import math
import random

from compobrep.compiler import DesignDAG, DerivedSpec, HelperDef, NameRegistry, ParamSpec, StageBlock
from compobrep.ports import PortBundle


MODULE_META = {
    "name": "f03_lofted_transition_nozzle",
    "role": "feature",
    "port_types": ["planar"],
    "hard_tiers": ["02_freeform_loft_spline"],
    "op_tags": ["loft", "union", "cut"],
}


def apply_feature(dag: DesignDAG, ports: PortBundle, rng: random.Random, reg: NameRegistry) -> bool:
    candidates = [
        p for p in ports.planar
        if p.safe_u >= 16.0
        and p.safe_v >= 16.0
        and p.mat_depth >= 0.5
        and all(math.isfinite(v) for v in (
            p.safe_u, p.safe_v, p.mat_depth,
            *p.origin, *p.x_dir, *p.normal,
        ))
    ]
    if not candidates:
        return False

    port = rng.choice(candidates)
    span = min(port.safe_u, port.safe_v)
    profile = rng.choice(("rectangle", "hexagon", "ellipse"))
    use_offset = rng.choice((False, True))
    use_bore = rng.choice((False, True))

    footprint = span * rng.uniform(0.76, 0.86)
    height_value = span * rng.uniform(0.62, 0.86)
    embed_value = min(span * 0.025, port.mat_depth * 0.12)

    if profile == "hexagon":
        width_value = footprint
        depth_value = footprint * math.sqrt(3.0) / 2.0
    else:
        width_value = min(port.safe_u * 0.86, footprint * 1.12)
        depth_value = min(port.safe_v * 0.82, footprint * 0.90)

    inner_radius = 0.5 * min(width_value, depth_value)
    top_radius_value = inner_radius * rng.uniform(0.52, 0.65)
    offset_value = 0.0
    if use_offset:
        offset_value = (
            rng.choice((-1.0, 1.0))
            * (inner_radius - top_radius_value)
            * rng.uniform(0.35, 0.65)
        )

    if use_bore:
        bore_radius_value = top_radius_value * rng.uniform(0.42, 0.58)
        bore_depth_value = height_value * rng.uniform(0.28, 0.42)

    base_var = dag.final_var

    def linear(name: str, value: float) -> str:
        ident = reg.claim(name)
        dag.add_param(ident, float(value), kind="linear", precision=6)
        return ident

    ox = linear("nozzle_origin_x", port.origin[0])
    oy = linear("nozzle_origin_y", port.origin[1])
    oz = linear("nozzle_origin_z", port.origin[2])
    height = linear("nozzle_height", height_value)
    embed = linear("nozzle_embed", embed_value)
    top_radius = linear("nozzle_top_r", top_radius_value)

    if profile == "rectangle":
        width = linear("nozzle_base_width", width_value)
        depth = linear("nozzle_base_depth", depth_value)
        base_profile = f".rect({width}, {depth})"
    elif profile == "hexagon":
        diameter = linear("nozzle_base_diameter", width_value)
        base_profile = f".polygon(6, {diameter})"
    else:
        radius_u = linear("nozzle_base_ru", width_value * 0.5)
        radius_v = linear("nozzle_base_rv", depth_value * 0.5)
        base_profile = f".ellipse({radius_u}, {radius_v})"

    offset = linear("nozzle_top_offset", offset_value) if use_offset else "0"
    loft_height = reg.claim("nozzle_loft_height")
    dag.add_derived(loft_height, f"{height} + {embed}")

    x_dir = "(" + ", ".join(f"{v:.4f}" for v in port.x_dir) + ")"
    normal = "(" + ", ".join(f"{v:.4f}" for v in port.normal) + ")"

    plane_var = reg.claim("nozzle_plane")
    boss_var = reg.claim("nozzle_boss")
    stage_id = reg.claim("f03_lofted_transition_nozzle")
    op_tags = ["loft", "union"]

    stmts = [
        f"{plane_var} = cq.Plane(origin=({ox}, {oy}, {oz}), xDir={x_dir}, normal={normal})",
        (
            f"{boss_var} = (cq.Workplane({plane_var})"
            f".workplane(offset=-{embed})"
            f"{base_profile}"
            f".transformed(offset=({offset}, 0, {loft_height}))"
            f".circle({top_radius})"
            f".loft(ruled=False, combine=False))"
        ),
        f"{base_var} = {base_var}.union({boss_var})",
    ]

    if use_bore:
        bore_radius = linear("nozzle_bore_r", bore_radius_value)
        bore_depth = linear("nozzle_bore_depth", bore_depth_value)
        bore_var = reg.claim("nozzle_bore")
        stmts.extend([
            (
                f"{bore_var} = (cq.Workplane({plane_var})"
                f".transformed(offset=({offset}, 0, {loft_height}))"
                f".circle({bore_radius})"
                f".extrude(-({bore_depth} + {embed}), combine=False))"
            ),
            f"{base_var} = {base_var}.cut({bore_var})",
        ])
        op_tags.append("cut")

    dag.stages.append(StageBlock(
        stage_id=stage_id,
        op_tags=op_tags,
        stmts=stmts,
        out_var=base_var,
    ))
    dag.final_var = base_var
    return True
