from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l1_b07_revolved_stepped_hub",
    "layer": "L1",
    "consumes_l0": None,
    "prefix": "rhub",
    "description": "Revolved stepped hub with a wide mounting flange, recessed waist, tapered shoulder and flat boss crown.",
}


def emit(rng, l0_items=None) -> OpEmission:
    flange_r = round(rng.uniform(32.0, 58.0), 2)
    flange_t = round(flange_r * rng.uniform(0.22, 0.34), 2)
    waist_r = round(flange_r * rng.uniform(0.50, 0.58), 2)
    waist_h = round(flange_r * rng.uniform(0.18, 0.30), 2)
    shoulder_h = round(flange_r * rng.uniform(0.14, 0.22), 2)
    crown_r = round(flange_r * rng.uniform(0.70, 0.80), 2)
    crown_h = round(flange_r * rng.uniform(0.38, 0.62), 2)

    linear_params = {
        "flange_r": flange_r,
        "flange_t": flange_t,
        "waist_r": waist_r,
        "waist_h": waist_h,
        "shoulder_h": shoulder_h,
        "crown_r": crown_r,
        "crown_h": crown_h,
    }

    derived_exprs = [
        ("waist_top", "flange_t + waist_h"),
        ("shoulder_top", "waist_top + shoulder_h"),
        ("hub_h", "shoulder_top + crown_h"),
    ]

    stmts = [
        (
            "section = ["
            "(0, 0), "
            "(flange_r, 0), "
            "(flange_r, flange_t), "
            "(waist_r, flange_t), "
            "(waist_r, waist_top), "
            "(crown_r, shoulder_top), "
            "(crown_r, hub_h), "
            "(0, hub_h)"
            "]"
        ),
        (
            'result = cq.Workplane("XZ").polyline(section).close()'
            ".revolve(360, (0, 0, 0), (0, 1, 0))"
        ),
    ]

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params=linear_params,
        aux_params={},
        derived_exprs=derived_exprs,
        stmts=stmts,
        sym_hints={"height": "hub_h"},
        uses_math=False,
    )
