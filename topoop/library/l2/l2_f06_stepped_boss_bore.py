from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l2_f06_stepped_boss_bore",
    "layer": "L2",
    "requires_port": "planar",
    "prefix": "sbss",
    "description": "Concentric two-tier stepped pilot boss with a wide seating collar and a coaxial blind bore.",
}


def emit(rng, port) -> OpEmission:
    base_r = round(port.inscribed_r * rng.uniform(0.58, 0.70), 2)
    pilot_r = round(base_r * rng.uniform(0.62, 0.76), 2)
    bore_r = round(pilot_r * rng.uniform(0.42, 0.60), 2)

    base_h = round(base_r * rng.uniform(0.28, 0.42), 2)
    pilot_h = round(pilot_r * rng.uniform(0.38, 0.62), 2)
    bore_depth = round(port.depth_avail * rng.uniform(0.32, 0.55), 2)

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params={
            "base_r": base_r,
            "base_h": base_h,
            "pilot_r": pilot_r,
            "pilot_h": pilot_h,
            "bore_r": bore_r,
            "bore_depth": bore_depth,
        },
        aux_params={},
        derived_exprs=[],
        stmts=[
            f"result = result.{port.wp_expr}.circle(base_r).extrude(base_h)",
            f"result = result.{port.wp_expr}.circle(pilot_r).extrude(pilot_h)",
            f"result = result.{port.wp_expr}.circle(bore_r).cutBlind(-bore_depth)",
        ],
        uses_math=False,
    )
