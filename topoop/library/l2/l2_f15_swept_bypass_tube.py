from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l2_f15_swept_bypass_tube",
    "layer": "L2",
    "requires_port": "body_cross_axis",
    "prefix": "swtb",
    "description": "Swept circular-section bypass handle with vertical legs and a tangent semicircular crown fused into the host body.",
}


def emit(rng, port) -> OpEmission:
    span = round(port.dx * rng.uniform(0.19, 0.26), 2)
    tube_limit = min(
        0.32 * port.min_dim,
        0.11 * port.max_dim,
        span / 2.8,
    )
    tube_r = round(tube_limit * rng.uniform(0.68, 0.88), 2)
    arch_h = round(span * rng.uniform(1.42, 1.82), 2)

    linear_params = {
        "span": span,
        "tube_r": tube_r,
        "arch_h": arch_h,
    }

    derived_exprs = [
        ("straight_h", "arch_h - span"),
    ]

    stmts = [
        "host_box = result.findSolid().BoundingBox()",
        "seat = host_box.center",
        "leg_h = host_box.zmax - seat.z + straight_h",
        'arch_path = (cq.Workplane("XZ", origin=seat.toTuple())',
        "             .moveTo(-span, 0)",
        "             .lineTo(-span, leg_h)",
        "             .threePointArc((0, leg_h + span), (span, leg_h))",
        "             .lineTo(span, 0))",
        'bypass = (cq.Workplane("XY", origin=seat.toTuple())',
        "          .center(-span, 0)",
        "          .circle(tube_r)",
        "          .sweep(arch_path, isFrenet=False))",
        "result = result.union(bypass)",
    ]

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params=linear_params,
        aux_params={},
        derived_exprs=derived_exprs,
        stmts=stmts,
        uses_math=False,
    )
