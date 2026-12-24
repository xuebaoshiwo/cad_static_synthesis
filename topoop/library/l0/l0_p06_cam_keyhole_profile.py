from topoop.protocol import L0Emission


OP_META = {
    "op_id": "l0_p06_cam_keyhole_profile",
    "layer": "L0",
    "kind": "profile_2d",
    "prefix": "cam",
    "description": "Eccentric pear cam with a circular base and smaller offset nose joined by exact common external tangents.",
}


def emit(rng, scale_hint: float = 40.0) -> L0Emission:
    base_r = round(scale_hint * rng.uniform(0.82, 0.96), 2)
    nose_r = round(base_r * rng.uniform(0.39, 0.59), 2)
    center_dist = round(base_r * rng.uniform(0.86, 1.34), 2)

    linear_params = {
        "base_r": base_r,
        "nose_r": nose_r,
        "center_dist": center_dist,
    }

    derived_exprs = [
        ("half_span", "(base_r + center_dist + nose_r) / 2"),
        ("base_cx", "base_r - half_span"),
        ("nose_cx", "half_span - nose_r"),
        ("tangent_cos", "(base_r - nose_r) / center_dist"),
        ("tangent_sin", "math.sqrt(1 - tangent_cos ** 2)"),
        ("base_tx", "base_cx + base_r * tangent_cos"),
        ("base_ty", "base_r * tangent_sin"),
        ("nose_tx", "nose_cx + nose_r * tangent_cos"),
        ("nose_ty", "nose_r * tangent_sin"),
    ]

    wire_expr = (
        ".moveTo(base_tx, base_ty)"
        ".threePointArc((-half_span, 0), (base_tx, -base_ty))"
        ".lineTo(nose_tx, -nose_ty)"
        ".threePointArc((half_span, 0), (nose_tx, nose_ty))"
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
        bbox_2d=(base_r + center_dist + nose_r, 2 * base_r),
        uses_math=True,
    )
