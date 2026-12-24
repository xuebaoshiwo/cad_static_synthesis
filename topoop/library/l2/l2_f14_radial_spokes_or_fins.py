from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l2_f14_radial_spokes_or_fins",
    "layer": "L2",
    "requires_port": "body_radial",
    "prefix": "rfin",
    "description": "Add a concentric radial array of vertical cooling fins extending beyond the host perimeter.",
}


def emit(rng, port) -> OpEmission:
    host_r = 0.5 * max(port.dx, port.dy)
    fin_count = rng.choice((4, 6, 8))

    fin_reach = round(host_r * rng.uniform(1.24, 1.29), 2)
    fin_height = round(port.dz * rng.uniform(0.60, 0.80), 2)
    fin_width = round(min(port.dx, port.dy) * rng.uniform(0.055, 0.085), 2)

    if fin_count == 8:
        fin_phase = round(rng.uniform(20.0, 25.0), 2)
    elif fin_count == 6:
        fin_phase = round(rng.uniform(1.0, 3.0), 2)
    else:
        fin_phase = round(rng.uniform(5.0, 15.0), 2)

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params={
            "fin_reach": fin_reach,
            "fin_height": fin_height,
            "fin_width": fin_width,
        },
        aux_params={
            "fin_count": fin_count,
            "fin_phase": fin_phase,
        },
        derived_exprs=[
            ("fin_pitch", "360.0 / fin_count"),
        ],
        stmts=[
            "fin_center = result.val().BoundingBox().center.toTuple()",
            'fin_blank = cq.Workplane("XY").box(fin_reach, fin_width, fin_height, centered=(False, True, True))',
            (
                "for i in range(fin_count):\n"
                "    fin_angle = fin_phase + i * fin_pitch\n"
                "    fin = fin_blank.rotate((0, 0, 0), (0, 0, 1), fin_angle).translate(fin_center)\n"
                "    result = result.union(fin)"
            ),
        ],
        uses_math=False,
    )
