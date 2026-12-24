from __future__ import annotations

import math
import random

from compobrep.compiler import DesignDAG, DerivedSpec, HelperDef, NameRegistry, ParamSpec, StageBlock
from compobrep.ports import PortBundle


MODULE_META = {"name": "f11_cross_axis_bore_keyway", "role": "feature", "port_types": ["envelope", "planar"], "hard_tiers": ["07_prismatic_3axis_mech"], "op_tags": ["cut", "extrude", "circle", "rect"]}


def apply_feature(dag: DesignDAG, ports: PortBundle, rng: random.Random, reg: NameRegistry) -> bool:
    env = ports.envelope
    planar = ports.planar
    cylindrical = ports.cylindrical
    oblique = ports.oblique
    edges = ports.edges
    candidates = []

    if env is not None:
        bounds = (
            env.xmin, env.xmax, env.ymin, env.ymax, env.zmin, env.zmax,
            env.dx, env.dy, env.dz, env.cx, env.cy, env.cz,
        )
        if not all(math.isfinite(v) for v in bounds):
            return False
        if min(env.dx, env.dy, env.dz) < 8.0:
            return False
        if env.xmax <= env.xmin or env.ymax <= env.ymin or env.zmax <= env.zmin:
            return False

        vertical_shells = [
            p for p in cylindrical
            if p.is_outer and abs(p.axis[2]) >= 0.9999
            and math.isfinite(p.radius) and p.radius > 0.0
            and math.isfinite(p.axial_len) and p.axial_len > 0.0
            and abs(p.origin[0] - env.cx) <= 0.05 * env.dx
            and abs(p.origin[1] - env.cy) <= 0.05 * env.dy
        ]
        vertical_holes = [
            p for p in cylindrical
            if not p.is_outer and abs(p.axis[2]) >= 0.9999
            and math.isfinite(p.radius) and p.radius > 0.0
            and abs(p.origin[0] - env.cx) <= 0.05 * env.dx
            and abs(p.origin[1] - env.cy) <= 0.05 * env.dy
        ]
        stepped = bool(vertical_shells and vertical_holes)
        heights = (0.64, 0.68) if stepped else (0.5,)

        for axis in (0, 1):
            span = env.dx if axis == 0 else env.dy
            width = env.dy if axis == 0 else env.dx
            normal = (1.0, 0.0, 0.0) if axis == 0 else (0.0, 1.0, 0.0)
            x_dir = (0.0, 1.0, 0.0) if axis == 0 else (-1.0, 0.0, 0.0)
            side_ports = [
                p for p in planar
                if not p.is_oblique and abs(p.normal[axis]) >= 0.9999
                and min(p.safe_u, p.safe_v, p.mat_depth) > 0.0
                and all(math.isfinite(v) for v in (*p.origin, p.safe_u, p.safe_v, p.mat_depth))
            ]
            for height in heights:
                z = env.zmin + height * env.dz
                vertical_room = min(z - env.zmin, env.zmax - z)
                radius_limit = min(0.155 * env.dz, 0.105 * width, 0.22 * span, 0.43 * vertical_room)
                material_length = span

                if stepped:
                    outer_r = min(p.radius for p in vertical_shells)
                    inner_r = max(p.radius for p in vertical_holes)
                    wall = outer_r - inner_r
                    if wall <= 0.0:
                        continue
                    radius_limit = min(radius_limit, 0.30 * wall, 0.20 * outer_r)
                    material_length = min(span, 2.0 * wall)
                elif oblique:
                    radius_limit = min(radius_limit, 0.135 * env.dz)
                    material_length = 0.25 * span

                if not math.isfinite(radius_limit) or radius_limit < 1.25:
                    continue
                radius_min = 0.88 * radius_limit
                witness_volume = math.pi * radius_min * radius_min * material_length
                if math.isfinite(env.vol) and env.vol > 0.0:
                    if witness_volume < 0.0025 * env.vol:
                        continue

                clearance = min(0.08 * span, 0.50 * radius_limit)
                origin = (
                    env.xmin - clearance if axis == 0 else env.cx,
                    env.ymin - clearance if axis == 1 else env.cy,
                    z,
                )
                depth = span + 2.0 * clearance
                candidate = (origin, x_dir, normal, depth, radius_min, radius_limit)
                candidates.append(candidate)

                if side_ports and not stepped:
                    for p in side_ports:
                        lateral = abs(p.origin[1 - axis] - (env.cy if axis == 0 else env.cx))
                        if lateral > 0.08 * width or abs(p.origin[2] - z) > 0.12 * env.dz:
                            continue
                        face_coord = p.origin[axis]
                        low = env.xmin if axis == 0 else env.ymin
                        high = env.xmax if axis == 0 else env.ymax
                        if min(abs(face_coord - low), abs(face_coord - high)) > 0.01 * span:
                            continue
                        if p.mat_depth < 0.15 * span:
                            continue
                        local_limit = min(radius_limit, 0.32 * min(p.safe_u, p.safe_v), 0.40 * p.mat_depth)
                        if local_limit < 1.25:
                            continue
                        local_min = 0.88 * local_limit
                        local_volume = math.pi * local_min * local_min * min(span, p.mat_depth)
                        if math.isfinite(env.vol) and env.vol > 0.0 and local_volume < 0.0025 * env.vol:
                            continue
                        local_origin = (
                            env.xmin - clearance if axis == 0 else p.origin[0],
                            env.ymin - clearance if axis == 1 else p.origin[1],
                            p.origin[2],
                        )
                        candidates.append((local_origin, x_dir, normal, depth, local_min, local_limit))
    else:
        sides = [
            p for p in planar
            if not p.is_oblique
            and max(abs(p.normal[0]), abs(p.normal[1])) >= 0.9999
            and all(math.isfinite(v) for v in (*p.origin, *p.normal, p.safe_u, p.safe_v, p.mat_depth))
            and min(p.safe_u, p.safe_v, p.mat_depth) >= 5.0
        ]
        for i, p in enumerate(sides):
            axis = 0 if abs(p.normal[0]) >= 0.9999 else 1
            for q in sides[i + 1:]:
                if p.normal[axis] * q.normal[axis] > -0.9998:
                    continue
                low, high = sorted((p, q), key=lambda port: port.origin[axis])
                if low.normal[axis] > -0.9999 or high.normal[axis] < 0.9999:
                    continue
                span = high.origin[axis] - low.origin[axis]
                if span < 8.0 or min(low.mat_depth, high.mat_depth) < 0.95 * span:
                    continue
                safe = min(low.safe_u, low.safe_v, high.safe_u, high.safe_v)
                delta = math.hypot(
                    low.origin[1 - axis] - high.origin[1 - axis],
                    low.origin[2] - high.origin[2],
                )
                if delta > 0.15 * safe:
                    continue
                radius_limit = min(0.28 * (safe - delta), 0.18 * span)
                if radius_limit < 1.25:
                    continue
                radius_min = 0.88 * radius_limit
                clearance = min(0.08 * span, 0.50 * radius_limit)
                center = [(a + b) * 0.5 for a, b in zip(low.origin, high.origin)]
                center[axis] = low.origin[axis] - clearance
                normal = (1.0, 0.0, 0.0) if axis == 0 else (0.0, 1.0, 0.0)
                x_dir = (0.0, 1.0, 0.0) if axis == 0 else (-1.0, 0.0, 0.0)
                candidates.append((tuple(center), x_dir, normal, span + 2.0 * clearance, radius_min, radius_limit))

    if not candidates:
        return False

    origin, x_dir, normal, depth, radius_min, radius_limit = rng.choice(candidates)
    radius = rng.uniform(radius_min, radius_limit)
    key_width = radius * rng.uniform(0.62, 0.78)
    key_height = radius * rng.uniform(0.54, 0.66)
    key_offset = radius * 1.04
    dimensions = (*origin, depth, radius, key_width, key_height, key_offset)
    if not all(math.isfinite(v) for v in dimensions):
        return False
    if min(radius, key_width, key_height) < 0.5:
        return False
    if key_offset - 0.5 * key_height >= math.sqrt(radius * radius - 0.25 * key_width * key_width):
        return False

    base_var = dag.final_var
    names = []
    for preferred, value in zip(
        (
            "cross_bore_origin_x",
            "cross_bore_origin_y",
            "cross_bore_origin_z",
            "cross_bore_depth",
            "cross_bore_radius",
            "cross_key_width",
            "cross_key_height",
            "cross_key_offset",
        ),
        dimensions,
    ):
        name = reg.claim(preferred)
        dag.add_param(name, round(value, 6), kind="linear", precision=6)
        names.append(name)

    ox, oy, oz, bore_depth, bore_radius, slot_width, slot_height, slot_offset = names
    plane_var = reg.claim("cross_bore_plane")
    bore_var = reg.claim("cross_bore_tool")
    key_var = reg.claim("cross_key_tool")
    tool_var = reg.claim("cross_keyed_tool")
    stage_id = reg.claim("f11_cross_axis_bore_keyway")
    x_vec = f"({x_dir[0]:.4f}, {x_dir[1]:.4f}, {x_dir[2]:.4f})"
    n_vec = f"({normal[0]:.4f}, {normal[1]:.4f}, {normal[2]:.4f})"

    stmts = [
        f"{plane_var} = cq.Plane(origin=({ox}, {oy}, {oz}), xDir={x_vec}, normal={n_vec})",
        f"{bore_var} = cq.Workplane({plane_var}).circle({bore_radius}).extrude({bore_depth})",
        f"{key_var} = cq.Workplane({plane_var}).center(0, {slot_offset}).rect({slot_width}, {slot_height}).extrude({bore_depth})",
        f"{tool_var} = {bore_var}.union({key_var})",
        f"{base_var} = {base_var}.cut({tool_var})",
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
