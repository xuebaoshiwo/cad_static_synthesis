from __future__ import annotations

import math
import random

from compobrep.compiler import DesignDAG, DerivedSpec, HelperDef, NameRegistry, ParamSpec, StageBlock
from compobrep.ports import PortBundle


MODULE_META = {
    "name": "f02_swept_pipe_handle",
    "role": "feature",
    "port_types": ["planar", "oblique"],
    "hard_tiers": ["03_sweep_torus_manifold"],
    "op_tags": ["sweep", "spline", "union"],
}


def apply_feature(dag: DesignDAG, ports: PortBundle, rng: random.Random, reg: NameRegistry) -> bool:
    env = ports.envelope
    preferred = []
    planar = []
    oblique = []
    cardinal = {"+Z", "+X", "-X", "+Y", "-Y"}

    for is_oblique, group in ((False, ports.planar), (True, ports.oblique)):
        for port in group:
            u = port.safe_u
            v = port.safe_v
            depth = port.mat_depth
            if not all(math.isfinite(t) for t in (u, v, depth, *port.origin, *port.x_dir, *port.normal)):
                continue
            if u < 18.0 or v < 14.0 or depth < 0.5:
                continue

            nx, ny, nz = port.normal
            xx, xy, xz = port.x_dir
            n_len = math.sqrt(nx * nx + ny * ny + nz * nz)
            x_len = math.sqrt(xx * xx + xy * xy + xz * xz)
            if n_len < 1e-8 or x_len < 1e-8:
                continue
            normal = tuple(t / n_len for t in port.normal)
            dot = sum(a * b for a, b in zip(port.x_dir, normal))
            tangent = tuple(a - dot * b for a, b in zip(port.x_dir, normal))
            tangent_len = math.sqrt(sum(t * t for t in tangent))
            if tangent_len < 1e-8:
                continue
            x_dir = tuple(t / tangent_len for t in tangent)

            tube_r = min(0.13 * u, 0.175 * v)
            if env is not None and env.max_dim > 0.0:
                tube_r = min(tube_r, 0.055 * env.max_dim)
            bend_r = 2.4 * tube_r
            rise = min(0.76 * u, 1.05 * v, 5.8 * tube_r)
            reach = min(0.42 * u, 3.15 * tube_r)
            overlap = min(0.22 * tube_r, 0.25 * depth)
            if is_oblique and port.embed_depth > 0.0:
                overlap = min(overlap, 0.8 * port.embed_depth)

            if tube_r < 1.0 or overlap < 0.05:
                continue
            if bend_r < 2.0 * tube_r or reach - bend_r < 0.3 * tube_r:
                continue
            if rise < 2.0 * tube_r:
                continue

            path_len = rise + 0.5 * math.pi * bend_r + reach - bend_r
            added_vol = math.pi * tube_r * tube_r * path_len
            added_area = 2.0 * math.pi * tube_r * path_len
            if env is not None and env.vol > 0.0 and env.area > 0.0:
                if added_vol < 0.0025 * env.vol and added_area < 0.006 * env.area:
                    continue

            candidate = (port, normal, x_dir, tube_r, bend_r, rise, reach, overlap)
            if is_oblique or getattr(port, "is_oblique", False):
                oblique.append(candidate)
            elif port.cardinal_label in cardinal:
                preferred.append(candidate)
            else:
                planar.append(candidate)

    candidates = preferred or planar or oblique
    if not candidates:
        return False

    port, normal, x_dir, tube_r, bend_r, rise, reach, overlap = rng.choice(candidates)
    side = rng.choice((-1, 1))
    x_dir = tuple(side * t for t in x_dir)
    normal_text = "(" + ", ".join(f"{t:.4f}" for t in normal) + ")"
    x_dir_text = "(" + ", ".join(f"{t:.4f}" for t in x_dir) + ")"

    base_var = dag.final_var
    ox = reg.claim("pipe_origin_x")
    oy = reg.claim("pipe_origin_y")
    oz = reg.claim("pipe_origin_z")
    radius = reg.claim("pipe_radius")
    bend = reg.claim("pipe_bend_radius")
    height = reg.claim("pipe_rise")
    extent = reg.claim("pipe_reach")
    embed = reg.claim("pipe_overlap")

    for name, value in (
        (ox, port.origin[0]),
        (oy, port.origin[1]),
        (oz, port.origin[2]),
        (radius, tube_r),
        (bend, bend_r),
        (height, rise),
        (extent, reach),
        (embed, overlap),
    ):
        dag.add_param(name, float(value), kind="linear", precision=6)

    frame = reg.claim("pipe_frame")
    path_plane = reg.claim("pipe_path_plane")
    path = reg.claim("pipe_path")
    profile = reg.claim("pipe_profile")
    swept = reg.claim("pipe_handle")
    stage_id = reg.claim(MODULE_META["name"])

    stmts = [
        f"{frame} = cq.Plane(origin=({ox}, {oy}, {oz}), xDir={x_dir_text}, normal={normal_text})",
        f"{path_plane} = cq.Plane(origin={frame}.origin, xDir={frame}.zDir, normal={frame}.yDir)",
        (
            f"{path} = (cq.Workplane({path_plane})\n"
            f"    .moveTo(-{embed}, 0)\n"
            f"    .lineTo({height}, 0)\n"
            f"    .tangentArcPoint(({bend}, {bend}), relative=True)\n"
            f"    .lineTo({height} + {bend}, {extent})\n"
            f"    .wire())"
        ),
        f"{profile} = cq.Workplane({frame}).workplane(offset=-{embed}).circle({radius})",
        f"{swept} = {profile}.sweep({path}, isFrenet=False, makeSolid=True, combine=False)",
        f"{base_var} = {base_var}.union({swept})",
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
