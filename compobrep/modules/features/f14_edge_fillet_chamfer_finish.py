from __future__ import annotations

import math
import random

from compobrep.compiler import (
    DesignDAG,
    DerivedSpec,
    HelperDef,
    NameRegistry,
    ParamSpec,
    StageBlock,
)
from compobrep.ports import PortBundle


MODULE_META = {
    "name": "f14_edge_fillet_chamfer_finish",
    "role": "feature",
    "port_types": ["edges"],
    "hard_tiers": [
        "01_oblique_multi_axis",
        "05_shell_cavity_housing",
        "07_prismatic_3axis_mech",
    ],
    "op_tags": ["fillet", "chamfer"],
}


_PREFERRED_SELECTORS = ("|Z", ">Z", "<Z", "|X", "|Y")
_MIN_SAFE_RADIUS = 1.2
_MIN_RADIUS_RATIO = 0.45
_MAX_RADIUS_RATIO = 0.72


def apply_feature(
    dag: DesignDAG,
    ports: PortBundle,
    rng: random.Random,
    reg: NameRegistry,
) -> bool:
    if not ports.edges:
        return False

    env = ports.envelope
    vertical_cylinders = sum(
        1
        for cp in ports.cylindrical
        if abs(cp.axis[2]) >= 0.9999
    )
    has_oblique_faces = bool(ports.oblique) or any(
        pp.is_oblique for pp in ports.planar
    )

    preferred = []
    fallback = []

    for ep in ports.edges:
        selector = ep.selector.strip()
        safe_r = ep.max_safe_r
        min_len = ep.min_edge_len

        if not selector or ep.edge_count <= 0:
            continue
        if not math.isfinite(safe_r) or safe_r < _MIN_SAFE_RADIUS:
            continue
        if not math.isfinite(min_len) or min_len <= 0.0:
            continue

        if (
            selector == "|Z"
            and vertical_cylinders
            and ep.edge_count <= vertical_cylinders
        ):
            continue

        lower = _MIN_RADIUS_RATIO * safe_r
        upper = _MAX_RADIUS_RATIO * safe_r

        if upper <= lower:
            continue

        candidate = (ep, selector, lower, upper)

        if selector in _PREFERRED_SELECTORS:
            preferred.append(candidate)
        else:
            fallback.append(candidate)

    candidates = preferred or fallback
    if not candidates:
        return False

    options = []
    visible_options = []

    for ep, selector, lower, upper in candidates:
        edge_length = ep.edge_count * ep.min_edge_len

        for operation in ("fillet", "chamfer"):
            if operation == "fillet":
                volume_factor = 1.0 - math.pi / 4.0
                area_factor = 2.0 - math.pi / 2.0
            else:
                volume_factor = 0.5
                area_factor = 2.0 - math.sqrt(2.0)

            target_r = lower

            if env is not None:
                required_radii = []

                if math.isfinite(env.vol) and env.vol > 0.0:
                    required_radii.append(
                        math.sqrt(
                            0.002 * env.vol / (volume_factor * edge_length)
                        )
                    )

                if math.isfinite(env.area) and env.area > 0.0:
                    required_radii.append(
                        0.005 * env.area / (area_factor * edge_length)
                    )

                if required_radii:
                    target_r = max(lower, 1.08 * min(required_radii))

            option = (ep, selector, operation, lower, upper, target_r)
            options.append(option)

            if target_r <= upper:
                visible_options.append(option)

    pool = visible_options or options
    weighted_pool = []

    for option in pool:
        ep, selector, operation, lower, upper, target_r = option

        if selector in _PREFERRED_SELECTORS:
            weight = len(_PREFERRED_SELECTORS) - _PREFERRED_SELECTORS.index(
                selector
            )
        else:
            weight = 1

        if vertical_cylinders and selector in (">Z", "<Z"):
            weight += 3

        if has_oblique_faces and operation == "chamfer":
            weight += 1

        weighted_pool.extend([option] * weight)

    ep, selector, operation, lower, upper, target_r = rng.choice(
        weighted_pool
    )

    if visible_options:
        radius_floor = max(lower, 0.60 * ep.max_safe_r, target_r)
    else:
        radius_floor = 0.68 * ep.max_safe_r

    radius_floor = min(radius_floor, upper)
    radius = rng.uniform(radius_floor, upper)

    precision = 4
    scale = 10**precision
    rounded_lower = math.ceil(lower * scale) / scale
    rounded_upper = math.floor(upper * scale) / scale

    if rounded_upper < rounded_lower:
        return False

    radius = min(
        rounded_upper,
        max(rounded_lower, round(radius, precision)),
    )

    if not math.isfinite(radius) or radius <= 0.0:
        return False

    base_var = dag.final_var
    preferred_name = (
        "edge_round_r" if operation == "fillet" else "edge_chamfer"
    )
    radius_name = reg.claim(preferred_name)
    dag.add_param(
        radius_name,
        radius,
        kind="linear",
        precision=precision,
    )

    stage_id = reg.claim("f14_edge_finish")
    stmt = (
        f"{base_var} = {base_var}.edges({selector!r})"
        f".{operation}({radius_name})"
    )

    dag.stages.append(
        StageBlock(
            stage_id=stage_id,
            op_tags=[operation],
            stmts=[stmt],
            out_var=base_var,
        )
    )
    dag.final_var = base_var
    return True
