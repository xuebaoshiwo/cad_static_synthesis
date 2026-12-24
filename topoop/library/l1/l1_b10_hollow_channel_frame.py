from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l1_b10_hollow_channel_frame",
    "layer": "L1",
    "consumes_l0": None,
    "prefix": "cfrm",
    "description": "Stepped structural housing with raised cheek walls, a recessed interior bay, and orthogonal pass-through windows.",
}


def emit(rng, l0_items=None) -> OpEmission:
    foot_w = 100.0
    foot_d = float(rng.randint(74, 88))
    foot_lip = float(rng.randint(5, 8))
    base_t = float(rng.randint(12, 17))
    wall_h = float(rng.randint(44, 62))
    cheek_t = float(rng.randint(10, 14))
    web_t = float(rng.randint(8, 11))
    bay_recess = float(rng.randint(4, 6))

    bay_w = foot_w - 2 * (foot_lip + cheek_t)
    bay_d = foot_d - 2 * (foot_lip + web_t)

    front_window_w = float(round(bay_w * rng.uniform(0.55, 0.70)))
    front_window_h = float(round(wall_h * rng.uniform(0.42, 0.56)))
    side_window_w = float(round(bay_d * rng.uniform(0.56, 0.70)))
    side_window_h = float(round(wall_h * rng.uniform(0.34, 0.48)))

    linear_params = {
        "foot_w": foot_w,
        "foot_d": foot_d,
        "foot_lip": foot_lip,
        "base_t": base_t,
        "wall_h": wall_h,
        "cheek_t": cheek_t,
        "web_t": web_t,
        "bay_recess": bay_recess,
        "front_window_w": front_window_w,
        "front_window_h": front_window_h,
        "side_window_w": side_window_w,
        "side_window_h": side_window_h,
    }

    derived_exprs = [
        ("frame_w", "foot_w - 2 * foot_lip"),
        ("frame_d", "foot_d - 2 * foot_lip"),
        ("frame_h", "base_t + wall_h"),
        ("bay_w", "frame_w - 2 * cheek_t"),
        ("bay_d", "frame_d - 2 * web_t"),
        ("bay_depth", "wall_h + bay_recess"),
        ("window_z", "(base_t + frame_h) / 2"),
    ]

    stmts = [
        'result = cq.Workplane("XY").rect(foot_w, foot_d).extrude(base_t)',
        'result = result.faces(">Z").workplane().rect(frame_w, frame_d).extrude(wall_h)',
        'result = result.faces(">Z").workplane().rect(bay_w, bay_d).cutBlind(-bay_depth)',
        'front_window = cq.Workplane("XZ").center(0, window_z).rect(front_window_w, front_window_h).extrude(foot_d / 2, both=True)',
        'result = result.cut(front_window)',
        'side_window = cq.Workplane("YZ").center(0, window_z).rect(side_window_w, side_window_h).extrude(foot_w / 2, both=True)',
        'result = result.cut(side_window)',
    ]

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params=linear_params,
        aux_params={},
        derived_exprs=derived_exprs,
        stmts=stmts,
        sym_hints={"height": "frame_h"},
        uses_math=False,
    )
