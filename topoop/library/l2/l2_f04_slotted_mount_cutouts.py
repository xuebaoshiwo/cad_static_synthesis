from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l2_f04_slotted_mount_cutouts",
    "layer": "L2",
    "requires_port": "planar",
    "prefix": "mslt",
    "description": "Machine two or three parallel oblong blind mounting slots on a planar face.",
}


def emit(rng, port) -> OpEmission:
    slot_count = rng.choice((2, 3))
    fit_r = min(port.inscribed_r, 0.5 * port.span_u, 0.5 * port.span_v)

    slot_l = round(fit_r * rng.uniform(0.88, 1.00), 2)
    if slot_count == 2:
        slot_w = round(fit_r * rng.uniform(0.25, 0.29), 2)
        pitch_ratio = round(rng.uniform(1.75, 1.95), 2)
    else:
        slot_w = round(fit_r * rng.uniform(0.17, 0.20), 2)
        pitch_ratio = round(rng.uniform(1.55, 1.70), 2)

    slot_d = round(port.depth_avail * rng.uniform(0.40, 0.64), 2)

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params={
            "slot_l": slot_l,
            "slot_w": slot_w,
            "slot_d": slot_d,
        },
        aux_params={
            "slot_count": slot_count,
            "pitch_ratio": pitch_ratio,
        },
        derived_exprs=[
            ("slot_pitch", "pitch_ratio * slot_w"),
        ],
        stmts=[
            f"result = result.{port.wp_expr}.rarray(slot_l, slot_pitch, 1, slot_count).slot2D(slot_l, slot_w).cutBlind(-slot_d)",
        ],
        uses_math=False,
    )
