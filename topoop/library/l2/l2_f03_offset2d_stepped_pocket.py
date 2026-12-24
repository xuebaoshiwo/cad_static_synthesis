from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l2_f03_offset2d_stepped_pocket",
    "layer": "L2",
    "requires_port": "planar",
    "prefix": "ofpk",
    "description": "Two-depth recessed gasket seat with an inward offset2D pocket and a uniform perimeter ledge.",
}


def emit(rng, port) -> OpEmission:
    outer_r = round(port.inscribed_r * rng.uniform(0.60, 0.72), 2)
    ledge_w = round(outer_r * rng.uniform(0.14, 0.24), 2)
    step_d = round(port.depth_avail * rng.uniform(0.26, 0.34), 2)
    deep_d = round(port.depth_avail * rng.uniform(0.51, 0.66), 2)
    side_count = rng.choice((6, 8, 10))

    linear_params = {
        "outer_r": outer_r,
        "ledge_w": ledge_w,
        "step_d": step_d,
        "deep_d": deep_d,
    }

    aux_params = {
        "side_count": side_count,
    }

    derived_exprs = [
        ("outer_d", "2 * outer_r"),
    ]

    stmts = [
        f"result = result.{port.wp_expr}.polygon(side_count, outer_d).cutBlind(-step_d)",
        f"result = result.{port.wp_expr}.polygon(side_count, outer_d).offset2D(-ledge_w).cutBlind(-deep_d)",
    ]

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params=linear_params,
        aux_params=aux_params,
        derived_exprs=derived_exprs,
        stmts=stmts,
        uses_math=False,
    )
