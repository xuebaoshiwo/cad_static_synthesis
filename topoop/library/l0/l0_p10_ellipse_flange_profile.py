from topoop.protocol import L0Emission


OP_META = {
    "op_id": "l0_p10_ellipse_flange_profile",
    "layer": "L0",
    "kind": "profile_2d",
    "prefix": "elip",
    "description": "Centered elliptical mounting flange contour with a moderate industrial oval aspect ratio.",
}


def emit(rng, scale_hint: float = 40.0) -> L0Emission:
    aspect_ratio = round(rng.uniform(1.26, 1.61), 2)
    elip_rx = round(scale_hint * rng.uniform(0.90, 1.10), 2)
    elip_ry = round(elip_rx / aspect_ratio, 2)

    return L0Emission(
        kind=OP_META["kind"],
        op_id=OP_META["op_id"],
        prefix=OP_META["prefix"],
        linear_params={
            "elip_rx": elip_rx,
            "elip_ry": elip_ry,
        },
        aux_params={},
        derived_exprs=[],
        setup_stmts=[],
        wire_expr=".ellipse(elip_rx, elip_ry)",
        bbox_2d=(2 * elip_rx, 2 * elip_ry),
        uses_math=False,
    )
