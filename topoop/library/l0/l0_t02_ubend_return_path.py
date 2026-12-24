from topoop.protocol import L0Emission


OP_META = {
    "op_id": "l0_t02_ubend_return_path",
    "layer": "L0",
    "kind": "path_3d",
    "prefix": "ubnd",
    "description": "Planar 180-degree U-bend return sweep path with equal straight legs and a tangent semicircular bend.",
}


def emit(rng, scale_hint: float = 40.0) -> L0Emission:
    bend_r = round(scale_hint * rng.uniform(0.75, 1.15), 2)
    leg_z = round(scale_hint * rng.uniform(1.20, 2.40), 2)

    return L0Emission(
        kind=OP_META["kind"],
        op_id=OP_META["op_id"],
        prefix=OP_META["prefix"],
        linear_params={
            "bend_r": bend_r,
            "leg_z": leg_z,
        },
        aux_params={},
        derived_exprs=[],
        setup_stmts=[],
        path_var="return_path",
        path_stmts=[
            'return_path = cq.Workplane("XZ").moveTo(0, 0)'
            '.lineTo(0, leg_z)'
            '.threePointArc((bend_r, leg_z + bend_r), (2 * bend_r, leg_z))'
            '.lineTo(2 * bend_r, 0).wire()',
        ],
        start_plane="XY",
        max_section_r=0.32 * bend_r,
        uses_math=False,
    )
