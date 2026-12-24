from __future__ import annotations

import math
import random

from compobrep.compiler import DesignDAG, DerivedSpec, HelperDef, NameRegistry, ParamSpec, StageBlock
from compobrep.ports import PortBundle


MODULE_META = {
    "name": "f10_multiview_silhouette_sculpt",
    "role": "feature",
    "port_types": ["envelope"],
    "hard_tiers": ["06_multiview_sculpt"],
    "op_tags": ["intersect", "threePointArc", "polyline"],
}


def apply_feature(
    dag: DesignDAG,
    ports: PortBundle,
    rng: random.Random,
    reg: NameRegistry,
) -> bool:
    env = ports.envelope
    if env is None:
        return False

    bounds = (
        env.xmin, env.xmax, env.ymin, env.ymax, env.zmin, env.zmax,
        env.cx, env.cy, env.cz, env.dx, env.dy, env.dz, env.vol,
    )
    if not all(math.isfinite(value) for value in bounds):
        return False
    if min(env.dx, env.dy) < 8.0 or env.dz < 4.0 or env.vol <= 0.0:
        return False
    if not all(
        math.isclose(upper - lower, extent, rel_tol=1e-5, abs_tol=1e-4)
        for lower, upper, extent in (
            (env.xmin, env.xmax, env.dx),
            (env.ymin, env.ymax, env.dy),
            (env.zmin, env.zmax, env.dz),
        )
    ):
        return False

    fill_ratio = env.vol / (env.dx * env.dy * env.dz)
    if not 0.12 <= fill_ratio <= 1.0001:
        return False

    has_vertical_shell = any(
        port.is_outer
        and abs(port.axis[2]) >= 0.98
        and port.radius >= 0.18 * min(env.dx, env.dy)
        for port in ports.cylindrical
    )
    has_oblique_face = bool(ports.oblique) or any(
        port.is_oblique for port in ports.planar
    )
    has_safe_edges = any(
        port.edge_count > 0 and port.max_safe_r > 0.0
        for port in ports.edges
    )

    candidates = []
    for span, depth, x_dir, normal in (
        (env.dx, env.dy, (1.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
        (env.dy, env.dx, (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
    ):
        if span < 8.0 or depth < 8.0:
            continue
        if span < 0.8 * env.dz or span > 40.0 * env.dz:
            continue
        candidates.append((span, depth, x_dir, normal))

    if not candidates:
        return False

    span, depth, x_dir, normal = rng.choice(candidates)

    if has_vertical_shell or fill_ratio < 0.48:
        crown_fraction = rng.uniform(0.865, 0.895)
        rise_fraction = rng.uniform(0.16, 0.21)
    elif has_oblique_face:
        crown_fraction = rng.uniform(0.905, 0.935)
        rise_fraction = rng.uniform(0.16, 0.215)
    else:
        crown_fraction = rng.uniform(0.90, 0.945)
        rise_fraction = rng.uniform(0.19, 0.265)

    if not has_safe_edges and fill_ratio < 0.65:
        rise_fraction = min(rise_fraction, 0.19)

    crown_fraction = round(crown_fraction, 5)
    rise_fraction = round(min(rise_fraction, 0.32 * span / env.dz), 5)
    shoulder_fraction = crown_fraction - rise_fraction
    if shoulder_fraction < 0.60 or rise_fraction < 0.08:
        return False
    if rise_fraction * env.dz >= 0.48 * span:
        return False

    base_var = dag.final_var

    def linear(preferred: str, value: float) -> str:
        name = reg.claim(preferred)
        return dag.add_param(name, value, kind="linear", precision=6)

    def ratio(preferred: str, value: float) -> str:
        name = reg.claim(preferred)
        return dag.add_param(name, value, kind="ratio", precision=5)

    def derived(preferred: str, expression: str) -> str:
        name = reg.claim(preferred)
        return dag.add_derived(name, expression)

    cx = linear("sculpt_center_x", env.cx)
    cy = linear("sculpt_center_y", env.cy)
    z_base = linear("sculpt_base_z", env.zmin)
    width = linear("sculpt_width", span)
    thickness = linear("sculpt_depth", depth)
    height = linear("sculpt_height", env.dz)
    crown = ratio("sculpt_crown_fraction", crown_fraction)
    rise = ratio("sculpt_rise_fraction", rise_fraction)
    clearance = ratio("sculpt_clearance_fraction", 0.025)

    half_span = derived(
        "sculpt_half_span", f"{width} * (0.5 + {clearance})"
    )
    half_depth = derived(
        "sculpt_half_depth", f"{thickness} * (0.5 + {clearance})"
    )
    floor_z = derived("sculpt_floor_z", f"-{height} * {clearance}")
    crown_z = derived("sculpt_crown_z", f"{height} * {crown}")
    shoulder_z = derived(
        "sculpt_shoulder_z", f"{height} * ({crown} - {rise})"
    )

    plane_var = reg.claim("sculpt_plane")
    silhouette = reg.claim("silhouette")
    stage_id = reg.claim("f10_multiview_silhouette_sculpt")
    x_direction = f"({x_dir[0]:.4f}, {x_dir[1]:.4f}, {x_dir[2]:.4f})"
    plane_normal = f"({normal[0]:.4f}, {normal[1]:.4f}, {normal[2]:.4f})"

    stmts = [
        f"{plane_var} = cq.Plane(origin=({cx}, {cy}, {z_base}), "
        f"xDir={x_direction}, normal={plane_normal})",
        f"{silhouette} = (\n"
        f"    cq.Workplane({plane_var})\n"
        f"    .polyline([\n"
        f"        (-{half_span}, {floor_z}),\n"
        f"        ({half_span}, {floor_z}),\n"
        f"        ({half_span}, {shoulder_z}),\n"
        f"    ])\n"
        f"    .threePointArc((0, {crown_z}), (-{half_span}, {shoulder_z}))\n"
        f"    .close()\n"
        f"    .extrude({half_depth}, both=True)\n"
        f")",
        f"{base_var} = {base_var}.intersect({silhouette})",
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
