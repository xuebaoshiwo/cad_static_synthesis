from topoop.protocol import L0Emission


OP_META = {
    "op_id": "l0_p02_dogbone_link_profile",
    "layer": "L0",
    "kind": "profile_2d",
    "prefix": "link",
    "description": "Centered mechanical dogbone link with two circular end bosses joined by a narrower straight waist.",
}


def emit(rng, scale_hint: float = 40.0) -> L0Emission:
    end_r = round(scale_hint * rng.uniform(0.27, 0.36), 2)
    boss_pitch = round(2 * (scale_hint - end_r), 2)
    waist_ratio = round(rng.uniform(0.42, 0.68), 2)

    linear_params = {
        "end_r": end_r,
        "boss_pitch": boss_pitch,
    }
    aux_params = {
        "waist_ratio": waist_ratio,
    }
    derived_exprs = [
        ("half_pitch", "boss_pitch / 2"),
        ("waist_half_w", "waist_ratio * end_r"),
        ("waist_half_l", "half_pitch - math.sqrt(end_r**2 - waist_half_w**2)"),
        ("tip_x", "half_pitch + end_r"),
    ]
    wire_expr = (
        ".moveTo(-waist_half_l, -waist_half_w)"
        ".lineTo(waist_half_l, -waist_half_w)"
        ".threePointArc((tip_x, 0), (waist_half_l, waist_half_w))"
        ".lineTo(-waist_half_l, waist_half_w)"
        ".threePointArc((-tip_x, 0), (-waist_half_l, -waist_half_w))"
        ".close()"
    )

    return L0Emission(
        kind=OP_META["kind"],
        op_id=OP_META["op_id"],
        prefix=OP_META["prefix"],
        linear_params=linear_params,
        aux_params=aux_params,
        derived_exprs=derived_exprs,
        setup_stmts=[],
        wire_expr=wire_expr,
        bbox_2d=(round(boss_pitch + 2 * end_r, 2), round(2 * end_r, 2)),
        uses_math=True,
    )
