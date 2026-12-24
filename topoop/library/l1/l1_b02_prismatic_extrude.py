from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l1_b02_prismatic_extrude",
    "layer": "L1",
    "consumes_l0": "profile_1",
    "prefix": "pris",
    "description": "Extrude a closed profile into a substantial structural prism with flat top and bottom mounting faces.",
}


def emit(rng, l0_items=None) -> OpEmission:
    prof = l0_items[0]
    span = max(prof.bbox_2d)
    pris_h = round(rng.uniform(0.60, 1.15) * span, 2)

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params={"pris_h": pris_h},
        aux_params={},
        derived_exprs=[],
        stmts=[
            f'result = cq.Workplane("XY"){prof.wire_expr}.extrude(pris_h)',
        ],
        sym_hints={"depth": "pris_h", "height": "pris_h"},
        uses_math=False,
    )
