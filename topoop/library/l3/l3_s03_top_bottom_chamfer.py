from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l3_s03_top_bottom_chamfer",
    "layer": "L3",
    "requires_port": "edge",
    "prefix": "tbch",
    "description": "Apply a crisp machined chamfer to a selected extremal edge group.",
    "preferred_edge_selectors": [">Z", "<Z", ">X", "<X", ">Y", "<Y"],
}


def emit(rng, port) -> OpEmission:
    lower = 0.35 * port.max_safe_r
    upper = 0.68 * port.max_safe_r
    tbch_c = min(upper, max(lower, round(rng.uniform(lower, upper), 2)))

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params={"tbch_c": tbch_c},
        aux_params={},
        derived_exprs=[],
        stmts=[
            f"result = result.{port.selector}.chamfer(tbch_c)",
        ],
        uses_math=False,
    )
