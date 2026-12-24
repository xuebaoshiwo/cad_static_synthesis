from __future__ import annotations

import math
import random

from compobrep.compiler import DesignDAG, DerivedSpec, HelperDef, NameRegistry, ParamSpec, StageBlock
from compobrep.ports import PortBundle


MODULE_META = {
    "name": "f13_rare_op_injector",
    "role": "feature",
    "port_types": ["planar", "envelope"],
    "hard_tiers": ["08_hybrid_rare_ops"],
    "op_tags": ["ellipse", "offset2D", "twistExtrude", "mirror"],
}


def _unit_vector(values):
    length = math.sqrt(sum(v * v for v in values))
    if not math.isfinite(length) or length < 1e-9:
        return None
    return tuple(v / length for v in values)


def _vector_literal(values):
    return "(" + ", ".join(f"{v if abs(v) >= 0.00005 else 0.0:.4f}" for v in values) + ")"


def apply_feature(dag: DesignDAG, ports: PortBundle, rng: random.Random, reg: NameRegistry) -> bool:
    candidates = []

    for port in ports.planar:
        u = port.safe_u
        v = port.safe_v
        depth = port.mat_depth
        if not all(math.isfinite(t) for t in (u, v, depth, *port.origin)):
            continue
        if u < 18.0 or v < 18.0 or depth < 1.0:
            continue

        normal = _unit_vector(port.normal)
        x_dir = _unit_vector(port.x_dir)
        if normal is None or x_dir is None:
            continue

        projection = sum(a * b for a, b in zip(x_dir, normal))
        x_dir = _unit_vector(tuple(a - projection * b for a, b in zip(x_dir, normal)))
        if x_dir is None:
            continue

        candidates.append((tuple(port.origin), x_dir, normal, u, v, depth, False))

    if not candidates:
        env = ports.envelope
        if env is None:
            return False
        if not all(math.isfinite(t) for t in (
            env.xmin, env.xmax, env.ymin, env.ymax, env.zmin,
            env.cx, env.cy, env.dx, env.dy, env.dz,
        )):
            return False
        if min(env.dx, env.dy) < 18.0 or env.dz < 1.0:
            return False

        x_dir = (1.0, 0.0, 0.0)
        normal = (0.0, 0.0, -1.0)
        depth = env.dz
        if min(env.dx, env.dy) >= 54.0:
            span = min(env.dx, env.dy)
            shift = 0.255 * span
            safe = 0.34 * span
            for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                origin = (env.cx + sx * shift, env.cy + sy * shift, env.zmin)
                candidates.append((origin, x_dir, normal, safe, safe, depth, True))
        else:
            origin = (env.cx, env.cy, env.zmin)
            candidates.append((origin, x_dir, normal, env.dx, env.dy, depth, True))

    if not candidates:
        return False

    origin, x_dir, normal, safe_u, safe_v, depth, fallback = rng.choice(candidates)
    span = min(safe_u, safe_v)
    op = rng.choice(MODULE_META["op_tags"])
    embed_value = min(0.035 * span, 0.12 * depth)
    height_value = min(rng.uniform(0.15, 0.24) * span, 0.65 * depth)
    is_cut = op == "ellipse" and not fallback and depth >= 3.0 and rng.choice((False, True))

    if embed_value < 0.01 or height_value < 0.1:
        return False

    base_var = dag.final_var

    def linear(label, value):
        name = reg.claim(f"rare_{label}")
        dag.add_param(name, round(value, 6), kind="linear", precision=6)
        return name

    ox = linear("origin_x", origin[0])
    oy = linear("origin_y", origin[1])
    oz = linear("origin_z", origin[2])
    embed = linear("embed", embed_value)
    plane = reg.claim("rare_plane")
    tool = reg.claim("rare_tool")
    origin_expr = f"({ox}, {oy}, {oz})"
    x_expr = _vector_literal(x_dir)
    normal_expr = _vector_literal(normal)
    stmts = [
        f"{plane} = cq.Plane(origin={origin_expr}, xDir={x_expr}, normal={normal_expr})"
    ]

    if is_cut:
        cut_depth = linear("slot_depth", min(0.38 * depth, 0.22 * span))
        start = f"cq.Workplane({plane}).workplane(offset={embed})"
        travel = f"-({cut_depth} + {embed})"
    else:
        height = linear("height", height_value)
        start = f"cq.Workplane({plane}).workplane(offset=-{embed})"
        travel = f"{height} + {embed}"

    if op == "ellipse":
        if rng.choice((False, True)):
            rx_value = min(0.36 * safe_u, 0.46 * span)
            ry_value = min(0.23 * safe_v, 0.26 * span)
        else:
            rx_value = min(0.23 * safe_u, 0.26 * span)
            ry_value = min(0.36 * safe_v, 0.46 * span)
        rx = linear("ellipse_radius_u", rx_value)
        ry = linear("ellipse_radius_v", ry_value)
        stmts.append(f"{tool} = {start}.ellipse({rx}, {ry}).extrude({travel})")

    elif op == "offset2D":
        width = linear("rim_inner_width", min(0.52 * safe_u, 0.82 * span))
        length = linear("rim_inner_length", min(0.46 * safe_v, 0.74 * span))
        wall = linear("rim_wall", rng.uniform(0.065, 0.095) * span)
        core = reg.claim("rare_rim_core")
        stmts.extend([
            f"{tool} = {start}.rect({width}, {length}).offset2D({wall}, kind='arc').extrude({travel})",
            f"{core} = cq.Workplane({plane}).workplane(offset=-2 * {embed}).rect({width}, {length}).extrude({height} + 3 * {embed})",
            f"{tool} = {tool}.cut({core})",
        ])

    elif op == "twistExtrude":
        diameter = linear("lug_diameter", rng.uniform(0.62, 0.76) * span)
        angle = reg.claim("rare_twist_angle")
        dag.add_param(angle, round(rng.uniform(20.0, 40.0), 2), kind="angle", precision=2)
        sides = reg.claim("rare_lug_sides")
        dag.add_param(sides, rng.choice((5, 6, 7, 8)), kind="count", precision=0)
        stmts.append(
            f"{tool} = {start}.polygon({sides}, {diameter}).twistExtrude({travel}, {angle})"
        )

    else:
        reach = linear("tab_half_width", min(0.38 * safe_u, 0.48 * span))
        half_length = linear("tab_half_length", min(0.24 * safe_v, 0.32 * span))
        bevel = linear("tab_bevel", 0.075 * span)
        half = reg.claim("rare_tab_half")
        reflected = reg.claim("rare_tab_reflected")
        profile = (
            f"[(0, -{half_length}), ({reach} - {bevel}, -{half_length}), "
            f"({reach}, -{half_length} + {bevel}), ({reach}, {half_length} - {bevel}), "
            f"({reach} - {bevel}, {half_length}), (0, {half_length})]"
        )
        stmts.extend([
            f"{half} = {start}.polyline({profile}).close().extrude({travel})",
            f"{reflected} = {half}.mirror(mirrorPlane={plane}.xDir.toTuple(), basePointVector={origin_expr}, union=False)",
            f"{tool} = {half}.union({reflected})",
        ])

    boolean_op = "cut" if is_cut else "union"
    stmts.append(f"{base_var} = {base_var}.{boolean_op}({tool})")
    dag.stages.append(StageBlock(
        stage_id=reg.claim("f13_rare_op_injector"),
        op_tags=[op],
        stmts=stmts,
        out_var=base_var,
    ))
    dag.final_var = base_var
    return True
