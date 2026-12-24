from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l2_f07_twin_mount_ears",
    "layer": "L2",
    "requires_port": "planar",
    "prefix": "mear",
    "description": "Symmetric twin or quad raised circular mounting ears with concentric blind fastener bores.",
}


def emit(rng, port) -> OpEmission:
    ear_count = rng.choice((2, 4))
    ear_phase = rng.choice((0, 90)) if ear_count == 2 else 45

    ear_r = round(port.inscribed_r * rng.uniform(0.18, 0.22), 2)
    ear_h = round(ear_r * rng.uniform(0.65, 1.10), 2)
    bore_d = round(ear_r * rng.uniform(0.80, 1.10), 2)
    seat_depth = round(port.depth_avail * rng.uniform(0.32, 0.52), 2)
    pitch_ratio = round(rng.uniform(1.92, 2.08), 2)

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params={
            "ear_r": ear_r,
            "ear_h": ear_h,
            "bore_d": bore_d,
            "seat_depth": seat_depth,
        },
        aux_params={
            "ear_count": ear_count,
            "ear_phase": ear_phase,
            "pitch_ratio": pitch_ratio,
        },
        derived_exprs=[
            ("pitch_r", "ear_r * pitch_ratio"),
            ("drill_depth", "ear_h + seat_depth"),
        ],
        stmts=[
            (
                f"result = result.{port.wp_expr}"
                ".polarArray(pitch_r, ear_phase, 360, ear_count)"
                ".circle(ear_r).extrude(ear_h)"
            ),
            (
                "result = result.transformed(offset=(0, 0, ear_h))"
                ".polarArray(pitch_r, ear_phase, 360, ear_count)"
                ".hole(bore_d, depth=drill_depth)"
            ),
        ],
        uses_math=False,
    )
