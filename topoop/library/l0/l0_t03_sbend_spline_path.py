from topoop.protocol import L0Emission


OP_META = {
    "op_id": "l0_t03_sbend_spline_path",
    "layer": "L0",
    "kind": "path_3d",
    "prefix": "sbnd",
    "description": "Smooth S-bend manifold sweep path with parallel vertical end tangents.",
}


def emit(rng, scale_hint: float = 40.0) -> L0Emission:
    span_z = round(scale_hint * rng.uniform(3.8, 5.2), 2)
    offset_x = round(span_z * rng.uniform(0.24, 0.38), 2)

    return L0Emission(
        kind=OP_META["kind"],
        op_id=OP_META["op_id"],
        prefix=OP_META["prefix"],
        linear_params={
            "span_z": span_z,
            "offset_x": offset_x,
        },
        aux_params={},
        derived_exprs=[],
        setup_stmts=[],
        path_var="bend_path",
        path_stmts=[
            "bend_pts = [(0, 0), (0, 0.22 * span_z), "
            "(0.5 * offset_x, 0.5 * span_z), "
            "(offset_x, 0.78 * span_z), (offset_x, span_z)]",
            'bend_path = cq.Workplane("XZ").spline('
            "bend_pts, tangents=[(0, 1), (0, 1)])",
        ],
        start_plane="XY",
        max_section_r=0.10 * span_z,
        uses_math=False,
    )
