from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l1_b09_oblique_beveled_housing",
    "layer": "L1",
    "consumes_l0": None,
    "prefix": "obhs",
    "description": "Asymmetric octagonal housing with a stepped mounting plinth, straight sidewalls, and multi-axis beveled shoulders rising to an offset flat deck.",
}


def emit(rng, l0_items=None) -> OpEmission:
    housing_w = round(rng.uniform(62.0, 94.0), 2)
    housing_d = round(housing_w * rng.uniform(1.12, 1.52), 2)

    linear_params = {
        "housing_w": housing_w,
        "housing_d": housing_d,
        "plinth_h": round(housing_w * rng.uniform(0.12, 0.19), 2),
        "wall_h": round(housing_w * rng.uniform(0.38, 0.62), 2),
        "shoulder_h": round(housing_w * rng.uniform(0.22, 0.34), 2),
    }

    aux_params = {
        "plinth_scale": round(rng.uniform(1.10, 1.17), 2),
        "front_clip": round(rng.uniform(0.28, 0.40), 2),
        "rear_clip": round(rng.uniform(0.17, 0.25), 2),
        "deck_scale": round(rng.uniform(0.65, 0.76), 2),
        "deck_bias_x": round(rng.uniform(0.05, 0.11), 2),
        "deck_bias_y": round(rng.uniform(0.08, 0.15), 2),
    }

    derived_exprs = [
        ("half_w", "housing_w / 2"),
        ("half_d", "housing_d / 2"),
        ("front_cut", "front_clip * half_w"),
        ("rear_cut", "rear_clip * half_w"),
        ("deck_shift_x", "deck_bias_x * half_w"),
        ("deck_shift_y", "deck_bias_y * half_d"),
        ("shoulder_z", "plinth_h + wall_h"),
    ]

    stmts = [
        (
            "wall_outline = ["
            "(-half_w + front_cut, -half_d), "
            "(half_w - 0.75 * front_cut, -half_d), "
            "(half_w, -half_d + 1.15 * front_cut), "
            "(half_w, half_d - rear_cut), "
            "(half_w - 1.25 * rear_cut, half_d), "
            "(-half_w + rear_cut, half_d), "
            "(-half_w, half_d - 1.35 * rear_cut), "
            "(-half_w, -half_d + 0.85 * front_cut)"
            "]"
        ),
        (
            "plinth_outline = [(plinth_scale * x, plinth_scale * y) "
            "for x, y in wall_outline]"
        ),
        (
            "deck_outline = [(deck_scale * x + deck_shift_x, "
            "deck_scale * y + deck_shift_y) for x, y in wall_outline]"
        ),
        (
            'result = cq.Workplane("XY").polyline(plinth_outline)'
            ".close().extrude(plinth_h)"
        ),
        (
            'result = result.faces(">Z").workplane()'
            ".polyline(wall_outline).close().extrude(wall_h)"
        ),
        (
            'shoulders = cq.Workplane("XY").workplane(offset=shoulder_z)'
            ".polyline(wall_outline).close()"
            ".workplane(offset=shoulder_h)"
            ".polyline(deck_outline).close().loft(ruled=True)"
        ),
        "result = result.union(shoulders)",
    ]

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params=linear_params,
        aux_params=aux_params,
        derived_exprs=derived_exprs,
        stmts=stmts,
        sym_hints={"height": "shoulder_z + shoulder_h"},
        uses_math=False,
    )
