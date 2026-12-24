from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l2_f16_multiview_chamfer_sculpt",
    "layer": "L2",
    "requires_port": "body_sculpt",
    "prefix": "mvsc",
    "description": "Sculpt an orthogonal side silhouette with paired angled chamfers and a smooth arched crown while preserving the flat base.",
}


def emit(rng, port) -> OpEmission:
    plane = "XZ" if port.dx >= port.dy else "YZ"
    view_span = port.dx if plane == "XZ" else port.dy
    transverse_span = port.dy if plane == "XZ" else port.dx

    linear_params = {
        "crown_span": round(view_span, 2),
        "crown_height": round(port.dz, 2),
    }

    aux_params = {
        "arch_fraction": round(rng.uniform(0.38, 0.46), 2),
        "crest_fraction": round(rng.uniform(0.85, 0.88), 2),
        "shoulder_fraction": round(rng.uniform(0.46, 0.54), 2),
        "rise_fraction": round(rng.uniform(0.04, 0.07), 2),
        "cross_ratio": round(transverse_span / view_span, 2),
    }

    derived_exprs = [
        ("half_span", "0.5 * crown_span"),
        ("arch_half", "arch_fraction * half_span"),
        ("crest_z", "(crest_fraction - 0.5) * crown_height"),
        ("shoulder_z", "(shoulder_fraction - 0.5) * crown_height"),
        ("arch_rise", "min(rise_fraction * crown_height, 0.28 * arch_half)"),
        ("arch_z", "crest_z - arch_rise"),
        ("side_allowance", "0.12 * crown_span"),
        ("outline_half", "half_span + side_allowance"),
        ("flank_slope", "(arch_z - shoulder_z) / (half_span - arch_half)"),
        ("flank_z", "shoulder_z - side_allowance * flank_slope"),
        ("floor_z", "-0.65 * crown_height"),
        ("cross_reach", "0.75 * crown_span * (cross_ratio + 0.02)"),
    ]

    stmts = [
        "stock_center = result.val().BoundingBox().center",
        (
            f'crown_tool = cq.Workplane("{plane}", origin=stock_center.toTuple())'
            ".moveTo(-outline_half, floor_z)"
            ".lineTo(outline_half, floor_z)"
            ".lineTo(outline_half, flank_z)"
            ".lineTo(arch_half, arch_z)"
            ".threePointArc((0, crest_z), (-arch_half, arch_z))"
            ".lineTo(-outline_half, flank_z)"
            ".close()"
            ".extrude(cross_reach, both=True)"
        ),
        "result = result.intersect(crown_tool)",
    ]

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params=linear_params,
        aux_params=aux_params,
        derived_exprs=derived_exprs,
        stmts=stmts,
        uses_math=False,
    )
