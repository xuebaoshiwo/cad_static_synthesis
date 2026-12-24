from topoop.protocol import L0Emission


OP_META = {
    "op_id": "l0_p03_l_bracket_profile",
    "layer": "L0",
    "kind": "profile_2d",
    "prefix": "lbrk",
    "description": "Concave L-bracket profile with unequal orthogonal legs and a tangent inside elbow fillet.",
}


def emit(rng, scale_hint: float = 40.0) -> L0Emission:
    leg_w = round(scale_hint * rng.uniform(1.80, 2.15), 2)
    leg_h = round(scale_hint * rng.uniform(1.65, 2.10), 2)
    web_t = round(leg_w * rng.uniform(0.28, 0.38), 2)
    foot_t = round(leg_h * rng.uniform(0.28, 0.38), 2)
    elbow_r = round(min(web_t, foot_t) * rng.uniform(0.48, 0.78), 2)

    linear_params = {
        "leg_w": leg_w,
        "leg_h": leg_h,
        "web_t": web_t,
        "foot_t": foot_t,
        "elbow_r": elbow_r,
    }

    derived_exprs = [
        ("left_x", "-0.8 * web_t"),
        ("bottom_y", "-0.8 * foot_t"),
        ("right_x", "left_x + leg_w"),
        ("top_y", "bottom_y + leg_h"),
        ("web_x", "left_x + web_t"),
        ("foot_y", "bottom_y + foot_t"),
        ("arc_inset", "elbow_r * (1 - math.sqrt(0.5))"),
    ]

    wire_expr = (
        ".moveTo(left_x, bottom_y)"
        ".lineTo(right_x, bottom_y)"
        ".lineTo(right_x, foot_y)"
        ".lineTo(web_x + elbow_r, foot_y)"
        ".threePointArc((web_x + arc_inset, foot_y + arc_inset), "
        "(web_x, foot_y + elbow_r))"
        ".lineTo(web_x, top_y)"
        ".lineTo(left_x, top_y)"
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
        bbox_2d=(leg_w, leg_h),
        uses_math=True,
    )
