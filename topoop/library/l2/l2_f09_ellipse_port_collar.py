from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l2_f09_ellipse_port_collar",
    "layer": "L2",
    "requires_port": "planar",
    "prefix": "elcl",
    "description": "Raised elliptical intake flange collar with a concentric oval bore recessed into the host body.",
}


def emit(rng, port) -> OpEmission:
    out_rx = round(port.inscribed_r * rng.uniform(0.60, 0.70), 2)
    out_ry = round(out_rx * rng.uniform(0.62, 0.76), 2)
    collar_h = round(out_rx * rng.uniform(0.32, 0.52), 2)
    recess_d = round(port.depth_avail * rng.uniform(0.32, 0.55), 2)
    bore_ratio = round(rng.uniform(0.58, 0.72), 2)

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params={
            "out_rx": out_rx,
            "out_ry": out_ry,
            "collar_h": collar_h,
            "recess_d": recess_d,
        },
        aux_params={
            "bore_ratio": bore_ratio,
        },
        derived_exprs=[
            ("bore_rx", "out_rx * bore_ratio"),
            ("bore_ry", "out_ry * bore_ratio"),
            ("bore_depth", "collar_h + recess_d"),
        ],
        stmts=[
            f"result = result.{port.wp_expr}.ellipse(out_rx, out_ry).extrude(collar_h)",
            "result = result.transformed(offset=(0, 0, collar_h)).ellipse(bore_rx, bore_ry).cutBlind(-bore_depth)",
        ],
        uses_math=False,
    )
