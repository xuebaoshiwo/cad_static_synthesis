from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l1_b01_thin_plate_extrude",
    "layer": "L1",
    "consumes_l0": "profile_1",
    "prefix": "tplt",
    "description": "Extrude a closed planar profile along Z into a thin sheet-metal or mounting plate.",
}


def emit(rng, l0_items=None) -> OpEmission:
    prof = l0_items[0]
    span = max(prof.bbox_2d)
    tplt_t = round(rng.uniform(0.06, 0.11) * span, 2)
    tplt_t = max(0.055 * span, min(tplt_t, 0.115 * span))

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params={"tplt_t": tplt_t},
        aux_params={},
        derived_exprs=[],
        stmts=[
            f'result = cq.Workplane("XY"){prof.wire_expr}.extrude(tplt_t)',
        ],
        sym_hints={"depth": "tplt_t"},
        uses_math=False,
    )
