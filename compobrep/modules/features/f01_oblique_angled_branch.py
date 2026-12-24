from __future__ import annotations

import math
import random

from compobrep.compiler import DesignDAG, DerivedSpec, HelperDef, NameRegistry, ParamSpec, StageBlock
from compobrep.ports import PortBundle


MODULE_META = {
    "name": "f01_oblique_angled_branch",
    "role": "feature",
    "port_types": ["oblique", "planar"],
    "hard_tiers": ["01_oblique_multi_axis"],
    "op_tags": ["plane", "extrude", "union", "cut"],
}


def _unit(vector):
    length = math.sqrt(sum(c * c for c in vector))
    if not math.isfinite(length) or length < 1.0e-9:
        return None
    return tuple(c / length for c in vector)


def _direction(vector):
    return "(" + ", ".join(f"{c:.4f}" for c in vector) + ")"


def _frame(port):
    normal = _unit(port.normal)
    if normal is None:
        return None
    projection = sum(a * b for a, b in zip(port.x_dir, normal))
    x_dir = _unit(tuple(a - projection * b for a, b in zip(port.x_dir, normal)))
    if x_dir is None:
        return None
    return x_dir, normal


def apply_feature(dag: DesignDAG, ports: PortBundle, rng: random.Random, reg: NameRegistry) -> bool:
    env = ports.envelope
    size_limit = math.inf
    if env is not None:
        if not math.isfinite(env.max_dim) or env.max_dim <= 0.0:
            return False
        size_limit = 0.095 * env.max_dim

    candidates = []
    for pool, is_oblique in ((ports.oblique, True), (ports.planar, False)):
        for port in pool:
            values = (
                *port.origin,
                *port.x_dir,
                *port.normal,
                port.safe_u,
                port.safe_v,
                port.mat_depth,
            )
            if not all(math.isfinite(v) for v in values):
                continue
            if min(port.safe_u, port.safe_v) < 6.0 or port.mat_depth < 1.5:
                continue

            frame = _frame(port)
            if frame is None:
                continue
            x_dir, normal = frame
            needs_tilt = not is_oblique or max(abs(c) for c in normal) > 0.9999
            span = min(port.safe_u, port.safe_v)
            radius = min(0.39 * span, 1.15 * port.mat_depth, size_limit)
            if radius < 2.2:
                continue

            height = 2.15 * radius
            embed = min(0.38 * radius, 0.42 * port.mat_depth)
            if is_oblique:
                if not math.isfinite(port.embed_depth):
                    continue
                if port.embed_depth > 0.0:
                    embed = min(embed, port.embed_depth)
            if embed < 0.08 * radius:
                continue

            bore_radius = 0.53 * radius
            bore_depth = 0.68 * height
            if env is not None:
                added_volume = math.pi * (radius ** 2 * height - bore_radius ** 2 * bore_depth)
                added_area = 2.0 * math.pi * (radius * height + bore_radius * bore_depth)
                if (
                    env.vol > 0.0
                    and env.area > 0.0
                    and added_volume < 0.0024 * env.vol
                    and added_area < 0.006 * env.area
                ):
                    continue

            candidates.append((port, x_dir, normal, needs_tilt, radius, height, embed))
        if candidates:
            break

    if not candidates:
        return False

    port, x_dir, normal, needs_tilt, radius, height, embed = rng.choice(candidates)
    if needs_tilt:
        angle = math.radians(rng.choice((-18.0, -15.0, 15.0, 18.0)))
        cosine = math.cos(angle)
        sine = math.sin(angle)
        axis = tuple(cosine * n + sine * x for n, x in zip(normal, x_dir))
        plane_x = tuple(cosine * x - sine * n for n, x in zip(normal, x_dir))
    else:
        axis = normal
        plane_x = x_dir

    bore_radius = 0.53 * radius
    bore_depth = 0.68 * height
    clearance = 0.09 * radius
    base_var = dag.final_var

    def linear(preferred, value):
        return dag.add_param(reg.claim(preferred), float(value), kind="linear", precision=6)

    origin = tuple(
        linear(f"branch_o{label}", value) if value != 0.0 else "0"
        for label, value in zip("xyz", port.origin)
    )
    ox, oy, oz = origin
    boss_r = linear("branch_r", radius)
    boss_h = linear("branch_h", height)
    boss_embed = linear("branch_embed", embed)
    bore_r = linear("branch_bore_r", bore_radius)
    bore_d = linear("branch_bore_depth", bore_depth)
    overrun = linear("branch_clearance", clearance)

    plane_var = reg.claim("branch_plane")
    boss_var = reg.claim("branch_boss")
    cutter_var = reg.claim("branch_cutter")
    stage_id = reg.claim("f01_oblique_angled_branch")
    x_text = _direction(plane_x)
    axis_text = _direction(axis)

    stmts = [
        f"{plane_var} = cq.Plane(origin=({ox}, {oy}, {oz}), xDir={x_text}, normal={axis_text})",
        f"{boss_var} = cq.Workplane({plane_var}).workplane(offset=-{boss_embed}).circle({boss_r}).extrude({boss_h} + {boss_embed})",
        f"{base_var} = {base_var}.union({boss_var})",
        f"{cutter_var} = cq.Workplane({plane_var}).workplane(offset={boss_h} + {overrun}).circle({bore_r}).extrude(-({bore_d} + {overrun}))",
        f"{base_var} = {base_var}.cut({cutter_var})",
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
