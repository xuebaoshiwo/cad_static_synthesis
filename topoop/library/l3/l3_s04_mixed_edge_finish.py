from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l3_s04_mixed_edge_finish",
    "layer": "L3",
    "requires_port": "edge",
    "requires_alt_edge": True,
    "prefix": "mxef",
    "description": "Apply a fillet and a chamfer to two verified disjoint edge groups.",
}


def emit(rng, port) -> OpEmission:
    if port.alt_selector is None or port.alt_max_safe_r is None:
        raise ValueError("Mixed edge finish requires a verified companion edge group.")

    if rng.choice((True, False)):
        fillet_selector = port.selector
        chamfer_selector = port.alt_selector
        fillet_limit = port.max_safe_r
        chamfer_limit = port.alt_max_safe_r
    else:
        fillet_selector = port.alt_selector
        chamfer_selector = port.selector
        fillet_limit = port.alt_max_safe_r
        chamfer_limit = port.max_safe_r

    fillet_fraction = round(rng.uniform(0.35, 0.58), 2)
    chamfer_fraction = round(rng.uniform(0.35, 0.58), 2)

    mxef_r = round(fillet_limit * fillet_fraction, 2)
    mxef_c = round(chamfer_limit * chamfer_fraction, 2)

    if not 0.35 * fillet_limit <= mxef_r <= 0.58 * fillet_limit:
        mxef_r = fillet_limit * fillet_fraction
    if not 0.35 * chamfer_limit <= mxef_c <= 0.58 * chamfer_limit:
        mxef_c = chamfer_limit * chamfer_fraction

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params={
            "mxef_r": mxef_r,
            "mxef_c": mxef_c,
        },
        aux_params={},
        derived_exprs=[],
        stmts=[
            f"result = result.{fillet_selector}.fillet(mxef_r)",
            f"result = result.{chamfer_selector}.chamfer(mxef_c)",
        ],
        uses_math=False,
    )
