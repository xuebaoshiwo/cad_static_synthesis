from topoop.protocol import L0Emission


OP_META = {
    "op_id": "l0_t01_arc_elbow_path",
    "layer": "L0",
    "kind": "path_3d",
    "prefix": "elbw",
    "description": "Smooth 65–105 degree circular elbow with tangent straight entry and exit legs on the XZ plane.",
}


def emit(rng, scale_hint: float = 40.0) -> L0Emission:
    bend_r = round(scale_hint * rng.uniform(1.15, 1.65), 2)
    entry_len = round(bend_r * rng.uniform(0.65, 1.15), 2)
    exit_len = round(bend_r * rng.uniform(0.65, 1.15), 2)
    bend_deg = round(rng.uniform(65.0, 105.0), 2)

    linear_params = {
        "bend_r": bend_r,
        "entry_len": entry_len,
        "exit_len": exit_len,
    }

    aux_params = {
        "bend_deg": bend_deg,
    }

    derived_exprs = [
        ("bend_angle", "math.radians(bend_deg)"),
        ("bend_sin", "math.sin(bend_angle)"),
        ("bend_cos", "math.cos(bend_angle)"),
        (
            "arc_mid",
            "(bend_r * (1 - math.cos(bend_angle / 2)), "
            "entry_len + bend_r * math.sin(bend_angle / 2))",
        ),
        (
            "arc_end",
            "(bend_r * (1 - bend_cos), entry_len + bend_r * bend_sin)",
        ),
    ]

    path_stmts = [
        'elbow_path = cq.Workplane("XZ")'
        ".moveTo(0, 0)"
        ".lineTo(0, entry_len)"
        ".threePointArc(arc_mid, arc_end)"
        ".line(exit_len * bend_sin, exit_len * bend_cos)"
        ".wire()",
    ]

    return L0Emission(
        kind=OP_META["kind"],
        op_id=OP_META["op_id"],
        prefix=OP_META["prefix"],
        linear_params=linear_params,
        aux_params=aux_params,
        derived_exprs=derived_exprs,
        path_stmts=path_stmts,
        path_var="elbow_path",
        start_plane="XY",
        max_section_r=0.35 * bend_r,
        uses_math=True,
    )
