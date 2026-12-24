from __future__ import annotations

import math
import random

from compobrep.compiler import DesignDAG, DerivedSpec, HelperDef, NameRegistry, ParamSpec, StageBlock
from compobrep.ports import PortBundle


MODULE_META = {"name": "f04_spline_contour_pocket", "role": "feature", "port_types": ["planar"], "hard_tiers": ["02_freeform_loft_spline"], "op_tags": ["spline", "extrude", "cut"]}


def apply_feature(dag: DesignDAG, ports: PortBundle, rng: random.Random, reg: NameRegistry) -> bool:
    candidates = [
        p for p in ports.planar
        if p.safe_u >= 22.0
        and p.safe_v >= 22.0
        and p.mat_depth >= 0.0
        and all(math.isfinite(v) for v in (
            p.safe_u, p.safe_v, p.mat_depth, *p.origin, *p.x_dir, *p.normal
        ))
    ]
    if not candidates:
        return False

    port = rng.choice(candidates)
    span = min(port.safe_u, port.safe_v)
    is_pocket = port.mat_depth >= 8.0
    radius_value = span * rng.uniform(0.32, 0.34)
    if is_pocket:
        depth_value = min(port.mat_depth * 0.45, span * 0.20)
    else:
        depth_value = span * rng.uniform(0.14, 0.18)

    lobes_value = rng.choice((3, 4, 5))
    amplitude_value = rng.uniform(0.085, 0.115)
    phase_value = rng.uniform(0.0, 360.0)
    aspect_value = rng.uniform(0.86, 0.98)
    point_count = 32

    base_var = dag.final_var

    def linear(name: str, value: float) -> str:
        return dag.add_param(reg.claim(name), value, kind="linear", precision=6)

    ox = linear("contour_origin_x", port.origin[0])
    oy = linear("contour_origin_y", port.origin[1])
    oz = linear("contour_origin_z", port.origin[2])
    radius = linear("contour_radius", radius_value)
    depth = linear("contour_depth" if is_pocket else "contour_height", depth_value)
    lobes = dag.add_param(reg.claim("contour_lobes"), lobes_value, kind="count", precision=0)
    amplitude = dag.add_param(reg.claim("contour_amplitude"), amplitude_value, kind="ratio", precision=5)
    phase = dag.add_param(reg.claim("contour_phase"), phase_value, kind="angle", precision=4)
    aspect = dag.add_param(reg.claim("contour_aspect"), aspect_value, kind="ratio", precision=5)

    dag.imports.add("import math")
    helper = reg.claim("spline_contour_points")
    dag.add_helper(HelperDef(
        name=helper,
        source=(
            f"def {helper}(radius, lobes, amplitude, phase, aspect):\n"
            "    points = []\n"
            "    rotation = math.radians(phase)\n"
            f"    for i in range({point_count}):\n"
            f"        theta = 2 * math.pi * i / {point_count}\n"
            "        wave = amplitude * math.cos(lobes * theta + rotation)\n"
            "        wave += 0.035 * math.sin(2 * theta - rotation)\n"
            "        r = radius * (1 + wave)\n"
            "        points.append((r * math.cos(theta), aspect * r * math.sin(theta)))\n"
            "    return points"
        ),
    ))

    x_dir = "(" + ", ".join(f"{v:.4f}" for v in port.x_dir) + ")"
    normal = "(" + ", ".join(f"{v:.4f}" for v in port.normal) + ")"
    plane = reg.claim("contour_plane")
    points = reg.claim("contour_points")
    tool = reg.claim("contour_cutter" if is_pocket else "contour_pad")
    extrusion = f"-{depth}" if is_pocket else depth
    operation = "cut" if is_pocket else "union"

    stmts = [
        f"{plane} = cq.Plane(origin=({ox}, {oy}, {oz}), xDir={x_dir}, normal={normal})",
        f"{points} = {helper}({radius}, {lobes}, {amplitude}, {phase}, {aspect})",
        f"{tool} = cq.Workplane({plane}).spline({points}, periodic=True, makeWire=True).extrude({extrusion})",
        f"{base_var} = {base_var}.{operation}({tool})",
    ]
    dag.stages.append(StageBlock(
        stage_id=reg.claim(MODULE_META["name"]),
        op_tags=["spline", "extrude", operation],
        stmts=stmts,
        out_var=base_var,
    ))
    dag.final_var = base_var
    return True
