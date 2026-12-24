from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l1_b08_twist_helical_body",
    "layer": "L1",
    "consumes_l0": "profile_1",
    "prefix": "twst",
    "description": "Helical twisted column or fluted rotor with planar end faces.",
}


def emit(rng, l0_items=None) -> OpEmission:
    prof = l0_items[0]
    span = max(prof.bbox_2d)
    twst_h = round(rng.uniform(0.85, 1.55) * span, 2)
    twist_deg = round(rng.uniform(25.0, 58.0), 2)

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params={"twst_h": twst_h},
        aux_params={"twist_deg": twist_deg},
        derived_exprs=[],
        stmts=[
            f'result = cq.Workplane("XY"){prof.wire_expr}.twistExtrude(twst_h, twist_deg)',
        ],
        sym_hints={"height": "twst_h"},
        uses_math=False,
    )
