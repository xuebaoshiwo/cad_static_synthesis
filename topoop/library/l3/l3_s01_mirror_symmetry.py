from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l3_s01_mirror_symmetry",
    "layer": "L3",
    "requires_port": "body_mirror",
    "prefix": "mirr",
    "description": "Mirror and fuse the solid across a verified boundary or asymmetry plane.",
}


def emit(rng, port) -> OpEmission:
    pl = rng.choice(port.mirror_planes)

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params={},
        aux_params={},
        derived_exprs=[],
        stmts=[
            f'result = result.mirror("{pl}", union=True)',
        ],
        uses_math=False,
    )
