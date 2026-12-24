from topoop.protocol import L0Emission


OP_META = {
    "op_id": "l0_p05_u_channel_profile",
    "layer": "L0",
    "kind": "profile_2d",
    "prefix": "uchan",
    "description": "Symmetric open-top U-channel with twin upright walls, a solid bottom web, and an optional arched channel floor.",
}


def emit(rng, scale_hint: float = 40.0) -> L0Emission:
    width = round(scale_hint * rng.uniform(1.75, 2.25), 2)
    height = round(scale_hint * rng.uniform(1.35, 2.05), 2)
    wall_t = round(width * rng.uniform(0.11, 0.21), 2)
    web_t = round(height * rng.uniform(0.15, 0.27), 2)

    linear_params = {
        "channel_w": width,
        "channel_h": height,
        "wall_t": wall_t,
        "web_t": web_t,
    }
    derived_exprs = [
        ("half_w", "channel_w / 2"),
        ("half_h", "channel_h / 2"),
        ("inner_x", "half_w - wall_t"),
        ("floor_y", "web_t - half_h"),
    ]

    if rng.random() < 0.5:
        half_opening = width / 2 - wall_t
        rise_limit = min(half_opening, height - web_t)
        linear_params["arch_rise"] = round(rise_limit * rng.uniform(0.35, 0.70), 2)
        derived_exprs.append(("spring_y", "floor_y + arch_rise"))
        channel_floor = (
            ".lineTo(inner_x, spring_y)"
            ".threePointArc((0, floor_y), (-inner_x, spring_y))"
        )
    else:
        channel_floor = (
            ".lineTo(inner_x, floor_y)"
            ".lineTo(-inner_x, floor_y)"
        )

    wire_expr = (
        ".moveTo(-half_w, -half_h)"
        ".lineTo(half_w, -half_h)"
        ".lineTo(half_w, half_h)"
        ".lineTo(inner_x, half_h)"
        f"{channel_floor}"
        ".lineTo(-inner_x, half_h)"
        ".lineTo(-half_w, half_h)"
        ".close()"
    )

    return L0Emission(
        kind=OP_META["kind"],
        op_id=OP_META["op_id"],
        prefix=OP_META["prefix"],
        linear_params=linear_params,
        aux_params={},
        derived_exprs=derived_exprs,
        setup_stmts=[],
        wire_expr=wire_expr,
        bbox_2d=(width, height),
        uses_math=False,
    )
