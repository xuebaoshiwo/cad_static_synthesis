from __future__ import annotations

import math
import random

from compobrep.compiler import DesignDAG, DerivedSpec, HelperDef, NameRegistry, ParamSpec, StageBlock
from compobrep.ports import PortBundle


MODULE_META = {
    "name": "f12_stiffening_gusset_ribs",
    "role": "feature",
    "port_types": ["planar"],
    "hard_tiers": ["07_prismatic_3axis_mech"],
    "op_tags": ["polyline", "extrude", "union"],
}


def _direction_literal(direction: tuple[float, float, float]) -> str:
    return "(" + ", ".join(f"{v:.4f}" if abs(v) >= 0.00005 else "0.0000" for v in direction) + ")"


def apply_feature(dag: DesignDAG, ports: PortBundle, rng: random.Random, reg: NameRegistry) -> bool:
    preferred = []
    fallback = []
    env = ports.envelope

    for port in ports.planar:
        if port.is_oblique:
            continue

        u = port.safe_u
        v = port.safe_v
        depth = port.mat_depth
        values = (u, v, depth, *port.origin, *port.x_dir, *port.y_dir, *port.normal)
        if not all(math.isfinite(value) for value in values):
            continue
        if u < 18.0 or v < 14.0 or depth < 0.5:
            continue

        x = port.x_dir
        n = port.normal
        if abs(math.hypot(*x) - 1.0) > 0.001 or abs(math.hypot(*n) - 1.0) > 0.001:
            continue
        if abs(sum(a * b for a, b in zip(x, n))) > 0.001:
            continue

        transverse = (
            x[1] * n[2] - x[2] * n[1],
            x[2] * n[0] - x[0] * n[2],
            x[0] * n[1] - x[1] * n[0],
        )
        transverse_length = math.hypot(*transverse)
        if transverse_length < 0.999:
            continue
        transverse = tuple(c / transverse_length for c in transverse)

        length = 0.80 * u
        thickness = min(0.17 * v, 0.19 * u)
        height = min(0.43 * u, 0.66 * v)
        spacing = 0.50 * v
        embed = min(0.10 * thickness, 0.20 * depth)

        if min(length, thickness, height, spacing, embed) <= 0.0:
            continue
        if spacing + thickness > 0.90 * v or spacing <= thickness:
            continue

        exposed_volume = 1.20 * length * height * thickness
        exposed_area = 2.40 * length * height
        if env is not None:
            volume_ok = env.vol > 0.0 and exposed_volume >= 0.0022 * env.vol
            area_ok = env.area > 0.0 and exposed_area >= 0.0055 * env.area
            if (env.vol > 0.0 or env.area > 0.0) and not (volume_ok or area_ok):
                continue

        candidate = (port, transverse, length, thickness, height, spacing, embed)
        if n[2] > 0.9999 or abs(n[0]) > 0.9999 or abs(n[1]) > 0.9999:
            preferred.append(candidate)
        else:
            fallback.append(candidate)

    candidates = preferred or fallback
    if not candidates:
        return False

    port, transverse, length, thickness, height, spacing, embed = rng.choice(candidates)
    base_var = dag.final_var

    def linear(preferred_name: str, value: float) -> str:
        name = reg.claim(preferred_name)
        dag.add_param(name, round(value, 6), kind="linear", precision=6)
        return name

    ox = linear("gusset_origin_x", port.origin[0])
    oy = linear("gusset_origin_y", port.origin[1])
    oz = linear("gusset_origin_z", port.origin[2])
    rib_length = linear("gusset_length", length)
    rib_thickness = linear("gusset_thickness", thickness)
    rib_height = linear("gusset_height", height)
    rib_spacing = linear("gusset_spacing", spacing)
    rib_embed = linear("gusset_embed", embed)

    half_length = reg.claim("gusset_half_length")
    toe_height = reg.claim("gusset_toe_height")
    dag.add_derived(half_length, f"0.5 * {rib_length}")
    dag.add_derived(toe_height, f"0.20 * {rib_height}")

    plane_var = reg.claim("gusset_plane")
    helper_name = reg.claim("make_gusset_rib")
    offset_arg = reg.claim("gusset_offset")
    profile_var = reg.claim("gusset_profile")
    side_var = reg.claim("gusset_side")
    rib_var = reg.claim("gusset_rib")
    stage_id = reg.claim("f12_stiffening_gusset_ribs")

    x_dir = _direction_literal(port.x_dir)
    plane_normal = _direction_literal(transverse)

    helper_source = (
        f"def {helper_name}({offset_arg}):\n"
        f"    {profile_var} = [\n"
        f"        (-{half_length}, -{rib_embed}),\n"
        f"        ({half_length}, -{rib_embed}),\n"
        f"        ({half_length}, {toe_height}),\n"
        f"        (-{half_length}, {rib_height}),\n"
        f"    ]\n"
        f"    return (\n"
        f"        cq.Workplane({plane_var})\n"
        f"        .transformed(offset=(0, 0, {offset_arg} - 0.5 * {rib_thickness}))\n"
        f"        .polyline({profile_var})\n"
        f"        .close()\n"
        f"        .extrude({rib_thickness})\n"
        f"    )"
    )
    dag.add_helper(HelperDef(name=helper_name, source=helper_source))

    stmts = [
        f"{plane_var} = cq.Plane(origin=({ox}, {oy}, {oz}), xDir={x_dir}, normal={plane_normal})",
        (
            f"for {side_var} in (-1, 1):\n"
            f"    {rib_var} = {helper_name}({side_var} * 0.5 * {rib_spacing})\n"
            f"    {base_var} = {base_var}.union({rib_var})"
        ),
    ]

    dag.stages.append(
        StageBlock(
            stage_id=stage_id,
            op_tags=list(MODULE_META["op_tags"]),
            stmts=stmts,
            out_var=base_var,
        )
    )
    dag.final_var = base_var
    return True
