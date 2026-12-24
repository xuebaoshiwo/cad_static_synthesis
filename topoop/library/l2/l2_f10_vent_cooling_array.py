from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l2_f10_vent_cooling_array",
    "layer": "L2",
    "requires_port": "planar",
    "prefix": "vent",
    "description": "Machine a centered array of three to five rectangular blind cooling vents with uniform separating lands.",
}


def emit(rng, port) -> OpEmission:
    vent_count = rng.randint(3, 5)
    vent_l = round(rng.uniform(0.94, 1.06) * port.inscribed_r, 2)
    vent_w = round(
        rng.uniform(0.46, 0.52) * port.inscribed_r / vent_count, 2
    )
    vent_d = round(rng.uniform(0.36, 0.60) * port.depth_avail, 2)
    pitch_ratio = round(rng.uniform(1.55, 1.72), 2)

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params={
            "vent_l": vent_l,
            "vent_w": vent_w,
            "vent_d": vent_d,
        },
        aux_params={
            "vent_count": vent_count,
            "pitch_ratio": pitch_ratio,
        },
        derived_exprs=[
            ("vent_pitch", "pitch_ratio * vent_w"),
        ],
        stmts=[
            f"result = result.{port.wp_expr}.rarray(vent_l, vent_pitch, 1, vent_count).rect(vent_l, vent_w).cutBlind(-vent_d)",
        ],
        uses_math=False,
    )
