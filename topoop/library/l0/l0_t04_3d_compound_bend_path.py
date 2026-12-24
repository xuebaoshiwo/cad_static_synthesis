from topoop.protocol import L0Emission


OP_META = {
    "op_id": "l0_t04_3d_compound_bend_path",
    "layer": "L0",
    "kind": "path_3d",
    "prefix": "cbnd",
    "description": "Three-dimensional compound-bend manifold spline with a vertical inlet and progressively offset multi-plane bends.",
}


def emit(rng, scale_hint: float = 40.0) -> L0Emission:
    h = round(scale_hint * rng.uniform(2.6, 3.4), 2)
    leg_z = round(h * rng.uniform(0.20, 0.27), 2)
    dx = round(h * rng.uniform(0.34, 0.48), 2)
    dy = round(h * rng.uniform(0.26, 0.40), 2)

    linear_params = {
        "h": h,
        "leg_z": leg_z,
        "dx": dx,
        "dy": dy,
    }

    path_stmts = [
        "pts = [(0, 0, 0), (0, 0, leg_z), "
        "(0.55 * dx, 0.35 * dy, 0.55 * h), "
        "(dx, 0.85 * dy, 0.82 * h), (dx, dy, h)]",
        'path = cq.Workplane("XY").spline(pts, tangents=[(0, 0, 1), (0, 0, 1)])',
    ]

    return L0Emission(
        kind=OP_META["kind"],
        op_id=OP_META["op_id"],
        prefix=OP_META["prefix"],
        linear_params=linear_params,
        aux_params={},
        derived_exprs=[],
        path_stmts=path_stmts,
        path_var="path",
        start_plane="XY",
        max_section_r=0.10 * h,
        uses_math=False,
    )
