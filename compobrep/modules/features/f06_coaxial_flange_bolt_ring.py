from __future__ import annotations

import math
import random

from compobrep.compiler import DesignDAG, DerivedSpec, HelperDef, NameRegistry, ParamSpec, StageBlock
from compobrep.ports import PortBundle


MODULE_META = {
    "name": "f06_coaxial_flange_bolt_ring",
    "role": "feature",
    "port_types": ["cylindrical", "planar"],
    "hard_tiers": ["04_revolve_spoked_hub"],
    "op_tags": ["extrude", "polarArray", "hole", "union"],
}


def apply_feature(dag: DesignDAG, ports: PortBundle, rng: random.Random, reg: NameRegistry) -> bool:
    env = ports.envelope
    planar_ports = ports.planar
    cylindrical_ports = ports.cylindrical
    oblique_ids = {p.port_id for p in ports.oblique}
    edge_ports = ports.edges

    def unit(v):
        length = math.sqrt(sum(c * c for c in v))
        if not math.isfinite(length) or length < 1.0e-9:
            return None
        return tuple(c / length for c in v)

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    def frame_x(x_dir, normal):
        projection = dot(x_dir, normal)
        return unit(tuple(x - projection * n for x, n in zip(x_dir, normal)))

    def direction(v):
        return "(" + ", ".join(f"{c:.4f}" for c in v) + ")"

    def finite(values):
        return all(math.isfinite(v) for v in values)

    if env is not None:
        bounds_min = (env.xmin, env.ymin, env.zmin)
        bounds_max = (env.xmax, env.ymax, env.zmax)
        spans = (env.dx, env.dy, env.dz)
        if not finite((*bounds_min, *bounds_max, *spans)) or min(spans) <= 0:
            return False
        reference_volume = math.prod(spans)
        reference_area = 2.0 * (env.dx * env.dy + env.dy * env.dz + env.dz * env.dx)
        tolerance = max(1.0e-5, max(spans) * 1.0e-5)
    else:
        reference_volume = 0.0
        reference_area = 0.0
        tolerance = 1.0e-5

    candidates = []
    planar_candidates = []

    def candidate(origin, x_dir, normal, outer_r, inner_r, depth):
        if not finite((*origin, *x_dir, *normal, outer_r, inner_r, depth)):
            return None
        if outer_r < 7.0 or depth < 2.0 or inner_r <= 0:
            return None

        ring_width = outer_r - inner_r
        if ring_width < 3.5:
            return None

        height = min(0.30 * outer_r, 0.60 * depth)
        overlap = min(0.08 * height, 0.08 * depth, 0.035 * outer_r)
        pitch_r = 0.5 * (outer_r + inner_r)
        hole_d = min(0.40 * ring_width, 0.22 * outer_r)
        hole_depth = 0.80 * height

        if height < 1.8 or overlap < 0.08 or hole_d < 1.2:
            return None
        if 0.5 * (ring_width - hole_d) < 0.8:
            return None
        if 2.0 * pitch_r * math.sin(math.pi / 8.0) - hole_d < 1.0:
            return None

        annular_area = math.pi * (outer_r * outer_r - inner_r * inner_r)
        removed_area = 8.0 * math.pi * (0.5 * hole_d) ** 2
        added_volume = annular_area * height - removed_area * hole_depth
        added_area = 2.0 * math.pi * (outer_r + inner_r) * height
        added_area += 4.0 * math.pi * hole_d * hole_depth

        if reference_volume > 0 and reference_area > 0:
            if added_volume < 0.0025 * reference_volume and added_area < 0.006 * reference_area:
                return None

        return (
            origin, x_dir, normal, outer_r, inner_r, height, overlap,
            pitch_r, hole_d, hole_depth, added_volume,
        )

    for p in cylindrical_ports:
        if not p.is_outer:
            continue
        if not finite((*p.origin, *p.axis, *p.x_dir, p.radius, p.axial_min, p.axial_max, p.axial_len)):
            continue
        if p.radius < 8.0 or p.axial_len < 3.0 or p.axial_max <= p.axial_min:
            continue

        axis = unit(p.axis)
        if axis is None:
            continue
        x_dir = frame_x(p.x_dir, axis)
        if x_dir is None:
            continue

        depth = min(p.axial_len, p.axial_max - p.axial_min)
        for sign, axial_end in ((1.0, p.axial_max), (-1.0, p.axial_min)):
            normal = tuple(sign * c for c in axis)
            origin = tuple(o + axial_end * a for o, a in zip(p.origin, axis))

            if env is not None:
                if any(o < lo - tolerance or o > hi + tolerance
                       for o, lo, hi in zip(origin, bounds_min, bounds_max)):
                    continue
                support = sum(n * (hi if n >= 0 else lo)
                              for n, lo, hi in zip(normal, bounds_min, bounds_max))
                if support - dot(origin, normal) > tolerance:
                    continue

            outer_r = 0.97 * p.radius
            inner_r = 0.54 * p.radius
            for bore in cylindrical_ports:
                if bore.is_outer or bore.radius <= 0:
                    continue
                bore_axis = unit(bore.axis)
                if bore_axis is None or abs(dot(axis, bore_axis)) < 0.99999:
                    continue
                delta = tuple(o - b for o, b in zip(origin, bore.origin))
                axial = dot(delta, bore_axis)
                radial = math.sqrt(sum((d - axial * a) ** 2 for d, a in zip(delta, bore_axis)))
                if radial > tolerance:
                    continue
                if min(bore.axial_min, bore.axial_max) - tolerance <= axial <= max(bore.axial_min, bore.axial_max) + tolerance:
                    inner_r = max(inner_r, bore.radius + 0.035 * p.radius)

            result = candidate(origin, x_dir, normal, outer_r, inner_r, depth)
            if result is not None:
                candidates.append(result)

    for p in planar_ports:
        if p.is_oblique or p.port_id in oblique_ids:
            continue
        if not finite((*p.origin, *p.normal, *p.x_dir, p.safe_u, p.safe_v, p.mat_depth, p.area)):
            continue
        if min(p.safe_u, p.safe_v) <= 0 or p.mat_depth < 3.0 or p.area <= 0:
            continue

        normal = unit(p.normal)
        if normal is None:
            continue
        cardinal_axis = max(range(3), key=lambda i: abs(normal[i]))
        if abs(normal[cardinal_axis]) < 0.999999:
            continue
        normal = tuple(math.copysign(1.0, normal[i]) if i == cardinal_axis else 0.0
                       for i in range(3))
        x_dir = frame_x(p.x_dir, normal)
        if x_dir is None:
            continue

        outer_r = min(0.46 * min(p.safe_u, p.safe_v), 0.45 * math.sqrt(p.area))
        if env is not None:
            if any(o < lo - tolerance or o > hi + tolerance
                   for o, lo, hi in zip(p.origin, bounds_min, bounds_max)):
                continue
            face_limit = bounds_max[cardinal_axis] if normal[cardinal_axis] > 0 else bounds_min[cardinal_axis]
            if abs(p.origin[cardinal_axis] - face_limit) > tolerance:
                continue
            radial_clearance = min(
                min(p.origin[i] - bounds_min[i], bounds_max[i] - p.origin[i])
                for i in range(3) if i != cardinal_axis
            )
            outer_r = min(outer_r, 0.92 * radial_clearance)

        inner_r = 0.46 * outer_r
        result = candidate(tuple(p.origin), x_dir, normal, outer_r, inner_r, p.mat_depth)
        if result is not None:
            planar_candidates.append(result)

    if not candidates:
        candidates = planar_candidates
    if not candidates:
        return False

    largest = max(c[-1] for c in candidates)
    viable = [c for c in candidates if c[-1] >= 0.35 * largest]
    selected = rng.choice(viable)
    origin, x_dir, normal, outer_r, inner_r, height, overlap, pitch_r, hole_d, hole_depth, _ = selected
    bolt_count = rng.choice((4, 6, 8))
    phase = rng.choice((0.0, 0.5 * 360.0 / bolt_count))

    base_var = dag.final_var

    def linear(preferred, value):
        name = reg.claim(preferred)
        dag.add_param(name, round(float(value), 6), kind="linear", precision=6)
        return name

    ox = linear("flange_ox", origin[0])
    oy = linear("flange_oy", origin[1])
    oz = linear("flange_oz", origin[2])
    flange_r = linear("flange_outer_r", outer_r)
    bore_r = linear("flange_inner_r", inner_r)
    flange_h = linear("flange_height", height)
    embed = linear("flange_overlap", overlap)
    bolt_pitch = linear("bolt_pitch_r", pitch_r)
    bolt_d = linear("bolt_hole_d", hole_d)
    drill_depth = linear("bolt_hole_depth", hole_depth)

    count = reg.claim("bolt_count")
    dag.add_param(count, bolt_count, kind="count", precision=0)
    start_angle = reg.claim("bolt_phase")
    dag.add_param(start_angle, phase, kind="angle", precision=4)

    total_h = reg.claim("flange_total_height")
    dag.add_derived(total_h, f"{flange_h} + {embed}")

    plane = reg.claim("flange_plane")
    ring = reg.claim("bolt_ring")
    stage_id = reg.claim("f06_coaxial_flange_bolt_ring")

    stmts = [
        f"{plane} = cq.Plane(origin=({ox}, {oy}, {oz}), xDir={direction(x_dir)}, normal={direction(normal)})",
        f'{ring} = cq.Workplane("XY").workplane(offset=-{embed}).circle({flange_r}).circle({bore_r}).extrude({total_h})',
        f'{ring} = {ring}.faces(">Z").workplane().polarArray({bolt_pitch}, {start_angle}, 360, {count}).hole({bolt_d}, depth={drill_depth})',
        f"{base_var} = {base_var}.union({ring}.val().located({plane}.location))",
    ]

    dag.stages.append(StageBlock(
        stage_id=stage_id,
        op_tags=list(MODULE_META["op_tags"]),
        stmts=stmts,
        out_var=base_var,
    ))
    dag.final_var = base_var
    return True
