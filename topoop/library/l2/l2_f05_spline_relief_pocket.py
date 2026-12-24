from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l2_f05_spline_relief_pocket",
    "layer": "L2",
    "requires_port": "planar",
    "prefix": "sppk",
    "description": "Smooth three- or four-lobed lightening pocket with a periodic spline boundary and blind floor.",
}


def emit(rng, port) -> OpEmission:
    lobes = rng.choice((3, 4))
    point_count = 18 if lobes == 3 else 20

    linear_params = {
        "pock_r": round(port.inscribed_r * rng.uniform(0.49, 0.56), 2),
        "pock_d": round(port.depth_avail * rng.uniform(0.34, 0.59), 2),
    }

    aux_params = {
        "lobes": lobes,
        "point_count": point_count,
        "lobe_ratio": round(rng.uniform(0.09, 0.16), 2),
        "phase_deg": round(rng.uniform(0.0, 360.0 / lobes), 2),
    }

    derived_exprs = [
        ("angle_step", "2 * math.pi / point_count"),
        ("phase", "math.radians(phase_deg)"),
    ]

    stmts = [
        "pts = []",
        "for i in range(point_count):",
        "    theta = i * angle_step",
        "    radius = pock_r * (1 + lobe_ratio * math.cos(lobes * theta))",
        "    pts.append((radius * math.cos(theta + phase), radius * math.sin(theta + phase)))",
        f"result = result.{port.wp_expr}.spline(pts, periodic=True).close().cutBlind(-pock_d)",
    ]

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params=linear_params,
        aux_params=aux_params,
        derived_exprs=derived_exprs,
        stmts=stmts,
        uses_math=True,
    )
