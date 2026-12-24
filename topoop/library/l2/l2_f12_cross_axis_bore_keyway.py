from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l2_f12_cross_axis_bore_keyway",
    "layer": "L2",
    "requires_port": "body_cross_axis",
    "prefix": "xbkw",
    "description": "Orthogonal through-bore with an integral rectangular keyway notch.",
}


def emit(rng, port) -> OpEmission:
    plane = rng.choice(("XZ", "YZ"))
    cross_span_u = port.dx if plane == "XZ" else port.dy
    cross_span_v = port.dz
    span_attr = "ylen" if plane == "XZ" else "xlen"

    bore_r = round(rng.uniform(0.18, 0.24) * min(cross_span_u, cross_span_v), 2)
    key_width = round(rng.uniform(0.42, 0.62) * bore_r, 2)
    key_depth = round(rng.uniform(0.18, 0.30) * bore_r, 2)

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params={
            "bore_r": bore_r,
            "key_width": key_width,
            "key_depth": key_depth,
        },
        aux_params={},
        derived_exprs=[
            ("key_half", "key_width / 2"),
            ("key_root", "math.sqrt(bore_r ** 2 - key_half ** 2)"),
            ("key_tip", "bore_r + key_depth"),
        ],
        stmts=[
            "body_bounds = result.val().BoundingBox()",
            f"host_span = body_bounds.{span_attr}",
            "cut_span = 1.25 * host_span",
            (
                f'keyed_bore = (cq.Workplane("{plane}", origin=body_bounds.center.toTuple())'
                ".moveTo(-key_half, key_root)"
                ".threePointArc((0, -bore_r), (key_half, key_root))"
                ".lineTo(key_half, key_tip)"
                ".lineTo(-key_half, key_tip)"
                ".close()"
                ".extrude(cut_span / 2, both=True))"
            ),
            "result = result.cut(keyed_bore)",
        ],
        uses_math=True,
    )
