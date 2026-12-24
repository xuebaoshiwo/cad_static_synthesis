from topoop.protocol import L0Emission


OP_META = {
    "op_id": "l0_p04_t_rail_profile",
    "layer": "L0",
    "kind": "profile_2d",
    "prefix": "trail",
    "description": "Symmetric T-section guide rail with a wide upper flange, beveled shoulders, and a narrower central vertical stem.",
}


def emit(rng, scale_hint: float = 40.0) -> L0Emission:
    flange_w = round(scale_hint * rng.uniform(1.80, 2.20), 2)
    rail_h = round(scale_hint * rng.uniform(1.55, 2.05), 2)
    flange_t = round(rail_h * rng.uniform(0.22, 0.32), 2)
    stem_w = round(flange_w * rng.uniform(0.32, 0.46), 2)
    shoulder_bevel = round(
        min((flange_w - stem_w) / 2, rail_h - flange_t)
        * rng.uniform(0.32, 0.52),
        2,
    )

    linear_params = {
        "flange_w": flange_w,
        "rail_h": rail_h,
        "flange_t": flange_t,
        "stem_w": stem_w,
        "shoulder_bevel": shoulder_bevel,
    }

    derived_exprs = [
        ("half_flange", "flange_w / 2"),
        ("half_stem", "stem_w / 2"),
        ("half_height", "rail_h / 2"),
        ("shoulder_y", "half_height - flange_t"),
        ("shoulder_x", "half_stem + shoulder_bevel"),
        ("stem_top_y", "shoulder_y - shoulder_bevel"),
    ]

    wire_expr = (
        ".moveTo(-half_stem, -half_height)"
        ".lineTo(half_stem, -half_height)"
        ".lineTo(half_stem, stem_top_y)"
        ".lineTo(shoulder_x, shoulder_y)"
        ".lineTo(half_flange, shoulder_y)"
        ".lineTo(half_flange, half_height)"
        ".lineTo(-half_flange, half_height)"
        ".lineTo(-half_flange, shoulder_y)"
        ".lineTo(-shoulder_x, shoulder_y)"
        ".lineTo(-half_stem, stem_top_y)"
        ".close()"
    )

    return L0Emission(
        kind=OP_META["kind"],
        op_id=OP_META["op_id"],
        prefix=OP_META["prefix"],
        linear_params=linear_params,
        aux_params={},
        derived_exprs=derived_exprs,
        setup_stmts=[],
        wire_expr=wire_expr,
        bbox_2d=(flange_w, rail_h),
        uses_math=False,
    )
