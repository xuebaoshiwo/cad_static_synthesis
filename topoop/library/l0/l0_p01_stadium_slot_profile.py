from topoop.protocol import L0Emission


OP_META = {
    "op_id": "l0_p01_stadium_slot_profile",
    "layer": "L0",
    "kind": "profile_2d",
    "prefix": "stad",
    "description": "Centered elongated stadium mounting contour with semicircular ends and a length-to-width ratio of 2.1 to 3.0.",
}


def emit(rng, scale_hint: float = 40.0) -> L0Emission:
    aspect = rng.uniform(2.1, 3.0)
    stad_w = round(2.0 * scale_hint * rng.uniform(0.90, 1.10) / aspect, 2)
    stad_l = round(stad_w * aspect, 2)

    if stad_l / stad_w < 2.1:
        stad_l = round(stad_l + 0.01, 2)
    elif stad_l / stad_w > 3.0:
        stad_l = round(stad_l - 0.01, 2)

    return L0Emission(
        kind=OP_META["kind"],
        op_id=OP_META["op_id"],
        prefix=OP_META["prefix"],
        linear_params={"stad_l": stad_l, "stad_w": stad_w},
        aux_params={},
        derived_exprs=[],
        setup_stmts=[],
        wire_expr=".slot2D(stad_l, stad_w)",
        bbox_2d=(stad_l, stad_w),
        uses_math=False,
    )
