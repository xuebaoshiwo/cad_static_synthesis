from __future__ import annotations

import math
import random

from compobrep.compiler import DesignDAG, DerivedSpec, HelperDef, NameRegistry, ParamSpec, StageBlock
from compobrep.ports import PortBundle


MODULE_META = {
    "name": "f08_patterned_cbore_csk_holes",
    "role": "feature",
    "port_types": ["planar"],
    "hard_tiers": ["07_prismatic_3axis_mech"],
    "op_tags": ["rarray", "pushPoints", "cboreHole", "cskHole", "hole"],
}


def _cardinal(normal: tuple[float, float, float]) -> bool:
    components = sorted(abs(c) for c in normal)
    return (
        components[0] <= 1e-6
        and components[1] <= 1e-6
        and abs(components[2] - 1.0) <= 1e-6
    )


def _direction(vector: tuple[float, float, float]) -> str:
    return "(" + ", ".join(
        f"{0.0 if abs(c) < 0.00005 else c:.4f}" for c in vector
    ) + ")"


def apply_feature(
    dag: DesignDAG,
    ports: PortBundle,
    rng: random.Random,
    reg: NameRegistry,
) -> bool:
    env = ports.envelope
    candidates = []

    for port in ports.planar:
        if port.is_oblique or not _cardinal(port.normal):
            continue

        u = port.safe_u
        v = port.safe_v
        thickness = port.mat_depth

        if not all(
            math.isfinite(value)
            for value in (
                u, v, thickness, *port.origin, *port.x_dir, *port.normal
            )
        ):
            continue

        if u < 22.0 or v < 22.0 or thickness < 10.0:
            continue

        if abs(sum(c * c for c in port.x_dir) - 1.0) > 1e-6:
            continue

        if abs(sum(a * b for a, b in zip(port.x_dir, port.normal))) > 1e-6:
            continue

        mouth_d = min(0.30 * u, 0.30 * v, 1.10 * thickness)
        pilot_d = 0.68 * mouth_d
        depth = 0.80 * thickness
        counts = []

        for count in (2, 4):
            removed_volume = count * math.pi * (0.5 * pilot_d) ** 2 * depth
            added_area = count * math.pi * pilot_d * depth

            if env is not None and env.vol > 0.0 and env.area > 0.0:
                if (
                    removed_volume < 0.0022 * env.vol
                    and added_area < 0.0055 * env.area
                ):
                    continue

            counts.append(count)

        if counts:
            candidates.append((port, counts))

    if not candidates:
        return False

    port, counts = rng.choice(candidates)
    count = rng.choice(counts)
    operation = rng.choice(("cboreHole", "cskHole", "hole"))
    along_u = port.safe_u >= port.safe_v
    base_var = dag.final_var

    def linear(preferred: str, value: float) -> str:
        return dag.add_param(
            reg.claim(preferred), float(value), kind="linear", precision=2
        )

    def derived(preferred: str, expr: str) -> str:
        return dag.add_derived(reg.claim(preferred), expr)

    ox, oy, oz = (
        linear(f"hole_origin_{axis}", coordinate) if coordinate != 0.0 else "0"
        for axis, coordinate in zip("xyz", port.origin)
    )

    safe_u = linear("hole_safe_u", port.safe_u)
    safe_v = linear("hole_safe_v", port.safe_v)
    material_depth = linear("hole_material_depth", port.mat_depth)

    mouth_d = derived(
        "hole_outer_d",
        f"min(0.30 * {safe_u}, 0.30 * {safe_v}, 1.10 * {material_depth})",
    )
    depth = derived("hole_depth", f"0.80 * {material_depth}")

    if operation == "hole":
        pilot_d = mouth_d
    else:
        pilot_d = derived("hole_pilot_d", f"0.68 * {mouth_d}")

    if count == 4:
        pitch_u = derived("hole_pitch_u", f"0.68 * {safe_u} - {mouth_d}")
        pitch_v = derived("hole_pitch_v", f"0.68 * {safe_v} - {mouth_d}")
        pattern_tag = "rarray"
        pattern = f".rarray({pitch_u}, {pitch_v}, 2, 2, center=True)"
    else:
        pattern_tag = "pushPoints"
        span = safe_u if along_u else safe_v
        half_pitch = derived(
            "hole_half_pitch", f"0.5 * (0.68 * {span} - {mouth_d})"
        )
        if along_u:
            pattern = f".pushPoints([(-{half_pitch}, 0), ({half_pitch}, 0)])"
        else:
            pattern = f".pushPoints([(0, -{half_pitch}), (0, {half_pitch})])"

    if operation == "cboreHole":
        recess_depth = derived(
            "counterbore_depth", f"min(0.35 * {mouth_d}, 0.30 * {depth})"
        )
        cut = f".cboreHole({pilot_d}, {mouth_d}, {recess_depth}, depth={depth})"
    elif operation == "cskHole":
        angle = dag.add_param(
            reg.claim("countersink_angle"), 90.0, kind="angle", precision=2
        )
        cut = f".cskHole({pilot_d}, {mouth_d}, {angle}, depth={depth})"
    else:
        cut = f".hole({pilot_d}, depth={depth})"

    plane_var = reg.claim("hole_plane")
    x_dir = _direction(port.x_dir)
    normal = _direction(port.normal)

    stmts = [
        f"{plane_var} = cq.Plane(origin=({ox}, {oy}, {oz}), xDir={x_dir}, normal={normal})",
        f"{base_var} = cq.Workplane({plane_var}, obj={base_var}.findSolid()){pattern}{cut}",
    ]

    dag.stages.append(
        StageBlock(
            stage_id=reg.claim(MODULE_META["name"]),
            op_tags=[pattern_tag, operation],
            stmts=stmts,
            out_var=base_var,
        )
    )
    dag.final_var = base_var
    return True
