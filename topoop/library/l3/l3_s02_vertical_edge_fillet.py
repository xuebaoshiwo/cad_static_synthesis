from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l3_s02_vertical_edge_fillet",
    "layer": "L3",
    "requires_port": "edge",
    "prefix": "vfil",
    "description": "Apply a uniform fillet to selected vertical or axis-aligned edges.",
    "preferred_edge_selectors": ["|Z", "|X", "|Y", "#Z"],
}


def emit(rng, port) -> OpEmission:
    r_min = 0.35 * port.max_safe_r
    r_max = 0.68 * port.max_safe_r
    vfil_r = min(r_max, max(r_min, round(rng.uniform(r_min, r_max), 2)))

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params={"vfil_r": vfil_r},
        aux_params={},
        derived_exprs=[],
        stmts=[
            f"result = result.{port.selector}.fillet(vfil_r)",
        ],
        uses_math=False,
    )
