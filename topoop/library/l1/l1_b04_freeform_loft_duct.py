from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l1_b04_freeform_loft_duct",
    "layer": "L1",
    "consumes_l0": "profile_2_loft",
    "prefix": "loft",
    "description": "Smooth freeform lofted duct with a gently offset outlet profile.",
}


def emit(rng, l0_items=None) -> OpEmission:
    p0, p1 = l0_items[0], l0_items[1]
    span = max(p0.bbox_2d)

    loft_h = round(rng.uniform(0.75, 1.35) * span, 2)
    shift_x = round(rng.choice((-1, 1)) * rng.uniform(0.05, 0.12) * span, 2)
    shift_y = round(rng.choice((-1, 1)) * rng.uniform(0.04, 0.09) * span, 2)

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params={
            "loft_h": loft_h,
            "shift_x": shift_x,
            "shift_y": shift_y,
        },
        aux_params={},
        derived_exprs=[],
        stmts=[
            f'result = (cq.Workplane("XY"){p0.wire_expr}'
            f'.workplane(offset=loft_h).center(shift_x, shift_y)'
            f'{p1.wire_expr}.loft(ruled=False))',
        ],
        sym_hints={"height": "loft_h"},
        uses_math=p0.uses_math or p1.uses_math,
    )
