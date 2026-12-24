from __future__ import annotations

import math
import random

from compobrep.compiler import DesignDAG, DerivedSpec, HelperDef, NameRegistry, ParamSpec, StageBlock
from compobrep.ports import PortBundle


MODULE_META = {
    "name": "f05_radial_fins_or_spokes",
    "role": "feature",
    "port_types": ["cylindrical"],
    "hard_tiers": ["04_revolve_spoked_hub"],
    "op_tags": ["extrude", "union", "polar_loop"],
}


def apply_feature(
    dag: DesignDAG,
    ports: PortBundle,
    rng: random.Random,
    reg: NameRegistry,
) -> bool:
    candidates = []
    for port in ports.cylindrical:
        if not port.is_outer:
            continue
        if not all(
            math.isfinite(value)
            for value in (
                *port.origin,
                *port.axis,
                *port.x_dir,
                port.radius,
                port.axial_min,
                port.axial_max,
                port.axial_len,
                port.area,
            )
        ):
            continue
        if port.radius < 14.0 or port.axial_len < 10.0:
            continue
        axial_span = port.axial_max - port.axial_min
        if axial_span < 10.0:
            continue
        usable_len = min(port.axial_len, axial_span)
        if port.area < 0.995 * math.tau * port.radius * usable_len:
            continue
        axis_len = math.sqrt(sum(v * v for v in port.axis))
        x_len = math.sqrt(sum(v * v for v in port.x_dir))
        if axis_len < 1e-8 or x_len < 1e-8:
            continue
        dot = sum(a * x for a, x in zip(port.axis, port.x_dir))
        if abs(dot) > 1e-4 * axis_len * x_len:
            continue
        candidates.append(port)

    if not candidates:
        return False

    port = rng.choice(candidates)
    fin_count = rng.choice([4, 6, 8])
    radius = port.radius
    axial_span = port.axial_max - port.axial_min
    usable_len = min(port.axial_len, axial_span)
    fin_overlap = 0.18 * radius
    fin_projection = min(0.32 * radius, 0.85 * usable_len)
    fin_width = min(0.16 * radius, 0.42 * usable_len)
    fin_height = 0.78 * usable_len
    fin_start = -0.5 * fin_height

    axis_len = math.sqrt(sum(v * v for v in port.axis))
    x_len = math.sqrt(sum(v * v for v in port.x_dir))
    axis = tuple(v / axis_len for v in port.axis)
    x_dir = tuple(v / x_len for v in port.x_dir)
    normal_expr = f"({axis[0]:.4f}, {axis[1]:.4f}, {axis[2]:.4f})"
    x_dir_expr = f"({x_dir[0]:.4f}, {x_dir[1]:.4f}, {x_dir[2]:.4f})"

    base_var = dag.final_var

    def linear(preferred: str, value: float) -> str:
        name = reg.claim(preferred)
        dag.add_param(name, value, kind="linear", precision=6)
        return name

    origin_names = []
    for label, value in zip(("ox", "oy", "oz"), port.origin):
        if value == 0.0:
            origin_names.append("0")
        else:
            origin_names.append(linear(f"fin_port_{label}", value))
    ox, oy, oz = origin_names

    radius_name = linear("fin_root_radius", radius)
    overlap_name = linear("fin_overlap", fin_overlap)
    projection_name = linear("fin_projection", fin_projection)
    width_name = linear("fin_width", fin_width)
    height_name = linear("fin_height", fin_height)
    start_name = linear("fin_axial_start", fin_start)
    count_name = reg.claim("fin_count")
    dag.add_param(count_name, fin_count, kind="count", precision=0)

    length_name = reg.claim("fin_radial_length")
    dag.add_derived(length_name, f"{overlap_name} + {projection_name}")
    center_name = reg.claim("fin_radial_center")
    dag.add_derived(
        center_name,
        f"{radius_name} + 0.5 * ({projection_name} - {overlap_name})",
    )

    plane_var = reg.claim("fin_plane")
    index_var = reg.claim("fin_index")
    angle_var = reg.claim("fin_angle")
    fin_var = reg.claim("radial_fin")

    stmts = [
        f"{plane_var} = cq.Plane(origin=({ox}, {oy}, {oz}), xDir={x_dir_expr}, normal={normal_expr})",
        f"for {index_var} in range({count_name}):",
        f"    {angle_var} = 360 * {index_var} / {count_name}",
        f"    {fin_var} = (",
        f"        cq.Workplane({plane_var})",
        f"        .transformed(offset=(0, 0, {start_name}), rotate=(0, 0, {angle_var}))",
        f"        .center({center_name}, 0)",
        f"        .rect({length_name}, {width_name})",
        f"        .extrude({height_name})",
        f"    )",
        f"    {base_var} = {base_var}.union({fin_var})",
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
