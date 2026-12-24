from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l2_f08_stiffening_gusset_ribs",
    "layer": "L2",
    "requires_port": "planar",
    "prefix": "grib",
    "description": "Centered array of two to four parallel structural web ribs extruded directly from a planar mounting face.",
}


def emit(rng, port) -> OpEmission:
    radius = port.inscribed_r
    rib_count = rng.randint(2, 4)

    linear_params = {
        "rib_length": round(radius * rng.uniform(1.04, 1.14), 2),
        "rib_thickness": round(radius * rng.uniform(0.10, 0.14), 2),
        "rib_height": round(radius * rng.uniform(0.24, 0.42), 2),
    }

    aux_params = {
        "rib_count": rib_count,
    }

    derived_exprs = [
        ("rib_pitch", "0.54 * rib_length / (rib_count - 1)"),
    ]

    stmts = [
        f"result = result.{port.wp_expr}"
        ".rarray(rib_length, rib_pitch, 1, rib_count)"
        ".rect(rib_length, rib_thickness)"
        ".extrude(rib_height)",
    ]

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params=linear_params,
        aux_params=aux_params,
        derived_exprs=derived_exprs,
        stmts=stmts,
        uses_math=False,
    )
