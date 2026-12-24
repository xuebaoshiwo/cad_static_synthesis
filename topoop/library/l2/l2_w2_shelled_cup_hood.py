from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l2_w2_shelled_cup_hood",
    "layer": "L2",
    "requires_port": "planar",
    "prefix": "shcup",
    "description": "Open-top thin-walled protective cup shelled independently and fused to a planar mounting face.",
}


def emit(rng, port) -> OpEmission:
    seat_r = port.inscribed_r
    cup_r = round(seat_r * rng.uniform(0.60, 0.71), 2)
    cup_h = round(cup_r * rng.uniform(0.78, 1.35), 2)
    wall_t = round(cup_r * rng.uniform(0.10, 0.17), 2)

    linear_params = {
        "cup_r": cup_r,
        "cup_h": cup_h,
        "wall_t": wall_t,
    }

    stmts = [
        f"cup = result.{port.wp_expr}.circle(cup_r).extrude(cup_h, combine=False)",
        "cup = cup.faces(cq.selectors.DirectionSelector(cup.plane.zDir)).shell(-wall_t)",
        "result = result.union(cup)",
    ]

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params=linear_params,
        aux_params={},
        derived_exprs=[],
        stmts=stmts,
        uses_math=False,
    )
