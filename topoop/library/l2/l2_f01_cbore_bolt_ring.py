from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l2_f01_cbore_bolt_ring",
    "layer": "L2",
    "requires_port": "planar",
    "prefix": "cbrg",
    "description": "Polar ring of blind counterbored fastener holes surrounding a coaxial blind bore.",
}


def emit(rng, port) -> OpEmission:
    face_r = port.inscribed_r
    depth = port.depth_avail

    bolt_cnt = rng.randint(4, 6)
    pitch_ratio = round(rng.uniform(1.04, 1.10), 2)
    hole_d = round(face_r * rng.uniform(0.13, 0.16), 2)
    cbore_d = round(hole_d * rng.uniform(1.65, 1.85), 2)
    hole_depth = round(depth * rng.uniform(0.44, 0.63), 2)
    cbore_ratio = round(rng.uniform(0.28, 0.39), 2)
    center_r = round(face_r * rng.uniform(0.19, 0.25), 2)
    center_d = round(depth * rng.uniform(0.36, 0.60), 2)

    linear_params = {
        "hole_d": hole_d,
        "cbore_d": cbore_d,
        "hole_depth": hole_depth,
        "center_r": center_r,
        "center_d": center_d,
    }

    aux_params = {
        "bolt_cnt": bolt_cnt,
        "pitch_ratio": pitch_ratio,
        "cbore_ratio": cbore_ratio,
    }

    derived_exprs = [
        ("bolt_r", "center_r + pitch_ratio * cbore_d"),
        ("cbore_depth", "cbore_ratio * hole_depth"),
    ]

    stmts = [
        f"result = result.{port.wp_expr}.polarArray(bolt_r, 0, 360, bolt_cnt)"
        ".cboreHole(hole_d, cbore_d, cbore_depth, depth=hole_depth)",
        f"result = result.{port.wp_expr}.circle(center_r).cutBlind(-center_d)",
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
