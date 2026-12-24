from topoop.protocol import L0Emission


OP_META = {
    "op_id": "l0_p08_chamfered_poly_profile",
    "layer": "L0",
    "kind": "profile_2d",
    "prefix": "cpoly",
    "description": "Centered octagonal mounting plate with asymmetric corner bevels and twin opposing trapezoidal side relief notches.",
}


def emit(rng, scale_hint: float = 40.0) -> L0Emission:
    width = round(scale_hint * rng.uniform(1.85, 2.35), 2)
    height = round(scale_hint * rng.uniform(1.45, 1.95), 2)
    relief_on_x = rng.choice((True, False))
    side_span = height if relief_on_x else width
    cross_span = width if relief_on_x else height
    short_span = min(width, height)

    linear_params = {
        "plate_width": width,
        "plate_height": height,
        "major_bevel": round(short_span * rng.uniform(0.155, 0.215), 2),
        "minor_bevel": round(short_span * rng.uniform(0.075, 0.115), 2),
        "relief_depth": round(cross_span * rng.uniform(0.095, 0.165), 2),
        "relief_mouth": round(side_span * rng.uniform(0.245, 0.335), 2),
    }
    aux_params = {
        "relief_root_ratio": round(rng.uniform(0.55, 0.78), 2),
    }

    derived_exprs = [
        ("half_width", "plate_width / 2"),
        ("half_height", "plate_height / 2"),
        ("mouth_half", "relief_mouth / 2"),
        ("root_half", "mouth_half * relief_root_ratio"),
    ]

    if relief_on_x:
        derived_exprs.append(("relief_floor", "half_width - relief_depth"))
        points = [
            "(-half_width + major_bevel, -half_height)",
            "(half_width - minor_bevel, -half_height)",
            "(half_width, -half_height + minor_bevel)",
            "(half_width, -mouth_half)",
            "(relief_floor, -root_half)",
            "(relief_floor, root_half)",
            "(half_width, mouth_half)",
            "(half_width, half_height - major_bevel)",
            "(half_width - major_bevel, half_height)",
            "(-half_width + minor_bevel, half_height)",
            "(-half_width, half_height - minor_bevel)",
            "(-half_width, mouth_half)",
            "(-relief_floor, root_half)",
            "(-relief_floor, -root_half)",
            "(-half_width, -mouth_half)",
            "(-half_width, -half_height + major_bevel)",
        ]
    else:
        derived_exprs.append(("relief_floor", "half_height - relief_depth"))
        points = [
            "(-half_width + major_bevel, -half_height)",
            "(-mouth_half, -half_height)",
            "(-root_half, -relief_floor)",
            "(root_half, -relief_floor)",
            "(mouth_half, -half_height)",
            "(half_width - minor_bevel, -half_height)",
            "(half_width, -half_height + minor_bevel)",
            "(half_width, half_height - major_bevel)",
            "(half_width - major_bevel, half_height)",
            "(mouth_half, half_height)",
            "(root_half, relief_floor)",
            "(-root_half, relief_floor)",
            "(-mouth_half, half_height)",
            "(-half_width + minor_bevel, half_height)",
            "(-half_width, half_height - minor_bevel)",
            "(-half_width, -half_height + major_bevel)",
        ]

    setup_stmts = ["plate_outline = [" + ", ".join(points) + "]"]

    return L0Emission(
        kind=OP_META["kind"],
        op_id=OP_META["op_id"],
        prefix=OP_META["prefix"],
        linear_params=linear_params,
        aux_params=aux_params,
        derived_exprs=derived_exprs,
        setup_stmts=setup_stmts,
        wire_expr=".polyline(plate_outline).close()",
        bbox_2d=(width, height),
        uses_math=False,
    )
