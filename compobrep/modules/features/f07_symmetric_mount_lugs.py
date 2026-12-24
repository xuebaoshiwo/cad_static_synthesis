from __future__ import annotations

import math
import random

from compobrep.compiler import DesignDAG, DerivedSpec, HelperDef, NameRegistry, ParamSpec, StageBlock
from compobrep.ports import PortBundle


MODULE_META = {"name": "f07_symmetric_mount_lugs", "role": "feature", "port_types": ["envelope", "planar"], "hard_tiers": ["07_prismatic_3axis_mech"], "op_tags": ["extrude", "union", "hole", "helper_def"]}


def apply_feature(dag: DesignDAG, ports: PortBundle, rng: random.Random, reg: NameRegistry) -> bool:
    env = ports.envelope
    planar = ports.planar
    cylindrical = ports.cylindrical
    oblique = ports.oblique
    edges = ports.edges

    if env is None:
        return False

    bounds = (env.xmin, env.xmax, env.ymin, env.ymax, env.zmin, env.zmax)
    dimensions = (env.dx, env.dy, env.dz)
    if not all(math.isfinite(v) for v in (*bounds, *dimensions, env.cx, env.cy)):
        return False
    if env.xmax <= env.xmin or env.ymax <= env.ymin or env.zmax <= env.zmin:
        return False
    if min(env.dx, env.dy) < 16.0 or env.dz < 4.0:
        return False

    tol = max(dimensions) * 1.0e-5
    center = (env.cx, env.cy)
    footprint = env.dx * env.dy

    bottom_faces = [
        p for p in planar
        if p.normal[2] < -0.9999
        and abs(p.origin[2] - env.zmin) <= tol
        and p.area > 0.0
    ]
    rim_ports = [
        p for p in cylindrical
        if p.is_outer
        and abs(p.axis[2]) > 0.9999
        and abs(p.origin[0] - env.cx) <= tol
        and abs(p.origin[1] - env.cy) <= tol
        and abs(2.0 * p.radius - env.dx) <= 2.0 * tol
        and abs(2.0 * p.radius - env.dy) <= 2.0 * tol
        and p.axial_len > 0.0
    ]
    tilted_faces = [
        p for p in oblique
        if p.safe_u > 0.0 and p.safe_v > 0.0
        and 1.0e-4 < abs(p.normal[2]) < 0.9999
    ]
    usable_edges = [
        p for p in edges
        if p.edge_count > 0 and p.min_edge_len > 0.0 and p.max_safe_r > 0.0
    ]

    rim = max(rim_ports, key=lambda p: p.axial_len, default=None)
    bottom_area = sum(p.area for p in bottom_faces)
    broad_base = bottom_area >= 0.75 * footprint
    if not planar and rim is None and (tilted_faces or usable_edges):
        return False

    candidates = []
    for axis, span, cross in ((0, env.dx, env.dy), (1, env.dy, env.dx)):
        if span < 18.0 or cross < 16.0:
            continue

        half_span = 0.5 * span
        transverse = 1 - axis
        side_faces = [
            p for p in planar
            if abs(p.normal[axis]) > 0.9999
            and abs(p.origin[axis] - center[axis] - p.normal[axis] * half_span) <= tol
            and p.area > 0.0
        ]
        supported = {1 if p.normal[axis] > 0.0 else -1 for p in side_faces}
        paired_faces = len(supported) == 2

        if rim is None and planar and not paired_faces and not broad_base:
            continue

        if rim is None and tilted_faces and not paired_faces:
            obstructed = any(
                abs(p.normal[axis]) > 0.5
                and abs(p.origin[transverse] - center[transverse]) < 0.25 * cross
                and p.origin[2] < env.zmin + 0.35 * env.dz
                for p in tilted_faces
            )
            if obstructed:
                continue

        radius = min(0.155 * cross, 0.145 * span, 0.55 * env.dz)
        if radius < 2.5:
            continue

        thickness = min(0.32 * env.dz, 0.76 * radius)
        overlap = min(0.70 * radius, 0.11 * span)
        extension = 1.05 * radius
        hole_d = 0.72 * radius

        if rim is not None:
            if radius >= rim.radius:
                continue
            thickness = min(thickness, 0.70 * rim.axial_len)
            sagitta = rim.radius - math.sqrt(rim.radius * rim.radius - radius * radius)
            overlap = max(overlap, sagitta + 0.30 * radius)

        if thickness < 1.5 or overlap < 1.0 or hole_d < 1.8:
            continue
        if overlap >= 0.25 * span or radius >= 0.25 * cross:
            continue
        if radius - 0.5 * hole_d < 1.0:
            continue
        if extension - 0.5 * hole_d < 1.0:
            continue

        outside_area = 2.0 * radius * extension + 0.5 * math.pi * radius ** 2
        hole_area = math.pi * (0.5 * hole_d) ** 2
        added_volume = 2.0 * thickness * (outside_area - hole_area)
        if added_volume < 0.0025 * footprint * env.dz:
            continue

        candidates.append((axis, half_span, radius, thickness, overlap, extension, hole_d))

    if not candidates:
        return False

    axis, half_span, radius, thickness, overlap, extension, hole_d = rng.choice(candidates)
    base_var = dag.final_var

    def linear(preferred: str, value: float) -> str:
        name = reg.claim(preferred)
        dag.add_param(name, value, kind="linear", precision=6)
        return name

    cx = linear("lug_cx", env.cx)
    cy = linear("lug_cy", env.cy)
    zmin = linear("lug_zmin", env.zmin)
    half_span_name = linear("lug_half_span", half_span)
    r = linear("lug_r", radius)
    t = linear("lug_t", thickness)
    embed = linear("lug_overlap", overlap)
    reach = linear("lug_extension", extension)
    bore = linear("lug_hole_d", hole_d)

    pitch = reg.claim("lug_pitch")
    root = reg.claim("lug_root")
    dag.add_derived(pitch, f"{half_span_name} + {reach}")
    dag.add_derived(root, f"{reach} + {embed}")

    helper = reg.claim("mount_lug")
    side = reg.claim("side")
    plane = reg.claim("lug_plane")
    ear = reg.claim("lug_solid")
    stage_id = reg.claim("f07_symmetric_mount_lugs")

    if axis == 0:
        origin = f"({cx} + {side} * {pitch}, {cy}, {zmin})"
        x_dir = f"({side}, 0, 0)"
    else:
        origin = f"({cx}, {cy} + {side} * {pitch}, {zmin})"
        x_dir = f"(0, {side}, 0)"

    source = (
        f"def {helper}({side}):\n"
        f"    {plane} = cq.Plane(origin={origin}, xDir={x_dir}, normal=(0, 0, 1))\n"
        f"    {ear} = (cq.Workplane({plane})\n"
        f"           .moveTo(-{root}, -{r})\n"
        f"           .lineTo(0, -{r})\n"
        f"           .threePointArc(({r}, 0), (0, {r}))\n"
        f"           .lineTo(-{root}, {r})\n"
        f"           .close()\n"
        f"           .extrude({t}))\n"
        f"    return {ear}.faces('>Z').workplane(centerOption='ProjectedOrigin').hole({bore})"
    )
    dag.add_helper(HelperDef(helper, source))

    stmts = [
        f"for {side} in (-1, 1):\n    {base_var} = {base_var}.union({helper}({side}))"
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
