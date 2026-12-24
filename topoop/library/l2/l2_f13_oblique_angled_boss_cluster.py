from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l2_f13_oblique_angled_boss_cluster",
    "layer": "L2",
    "requires_port": "body_oblique",
    "prefix": "obbs",
    "description": "Cluster of inclined hexagonal port bosses with coaxial blind end bores radiating from the host center.",
}


def emit(rng, port) -> OpEmission:
    boss_count = rng.choice((2, 3))
    boss_length = round(port.max_dim * rng.uniform(0.74, 0.78), 2)
    boss_radius = round(port.max_dim * rng.uniform(0.105, 0.135), 2)
    bore_radius = round(boss_radius * rng.uniform(0.48, 0.62), 2)
    bore_depth = round(boss_length * rng.uniform(0.28, 0.38), 2)

    linear_params = {
        "boss_length": boss_length,
        "boss_radius": boss_radius,
        "bore_radius": bore_radius,
        "bore_depth": bore_depth,
    }

    aux_params = {
        "boss_count": boss_count,
        "tilt_deg": round(rng.uniform(26.0, 30.0), 2),
        "clock_deg": round(rng.uniform(12.0, 48.0), 2),
    }

    derived_exprs = [
        ("tilt_rad", "math.radians(tilt_deg)"),
        ("radial_component", "math.sin(tilt_rad)"),
        ("axial_component", "math.cos(tilt_rad)"),
        ("clock_rad", "math.radians(clock_deg)"),
        ("angular_pitch", "2 * math.pi / boss_count"),
        ("boss_diameter", "2 * boss_radius"),
        ("drill_clearance", "0.15 * bore_radius"),
        ("drill_start", "boss_length + drill_clearance"),
        ("drill_travel", "bore_depth + drill_clearance"),
    ]

    stmts = [
        "cluster_center = result.val().BoundingBox().center.toTuple()",
        (
            "for i in range(boss_count):\n"
            "    azimuth = clock_rad + i * angular_pitch\n"
            "    radial_x = math.cos(azimuth)\n"
            "    radial_y = math.sin(azimuth)\n"
            "    boss_axis = (radial_component * radial_x, radial_component * radial_y, axial_component)\n"
            "    tangent = (-radial_y, radial_x, 0)\n"
            "    boss_plane = cq.Plane(origin=cluster_center, xDir=tangent, normal=boss_axis)\n"
            "    boss = cq.Workplane(boss_plane).polygon(6, boss_diameter).extrude(boss_length)\n"
            "    result = result.union(boss)\n"
            "    drill = cq.Workplane(boss_plane).transformed(offset=(0, 0, drill_start)).circle(bore_radius).extrude(-drill_travel)\n"
            "    result = result.cut(drill)"
        ),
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
