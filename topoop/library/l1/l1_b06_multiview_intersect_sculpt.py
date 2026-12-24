from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l1_b06_multiview_intersect_sculpt",
    "layer": "L1",
    "consumes_l0": "profile_2_intersect",
    "prefix": "iscl",
    "description": "Sculpt a single body by intersecting symmetric orthogonal extrusions of plan and elevation profiles.",
}


def emit(rng, l0_items=None) -> OpEmission:
    p0, p1 = l0_items[0], l0_items[1]

    linear_params = {}
    aux_params = {}
    derived_exprs = []

    for profile, extent, ratio in (
        (p1, "half_height", "height_to_leg"),
        (p0, "half_depth", "depth_to_leg"),
    ):
        target = round(profile.bbox_2d[1] * rng.uniform(0.36, 0.43), 2)
        leg_keys = [
            key
            for key in profile.linear_params
            if key in ("leg_w", "leg_h")
            or key.endswith(("_leg_w", "_leg_h"))
        ]

        if leg_keys:
            leg_span = sum(profile.linear_params[key] for key in leg_keys)
            aux_params[ratio] = round(target / leg_span, 2)
            leg_expr = " + ".join(leg_keys)
            derived_exprs.append((extent, f"{ratio} * ({leg_expr})"))
        else:
            linear_params[extent] = target

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params=linear_params,
        aux_params=aux_params,
        derived_exprs=derived_exprs,
        stmts=[
            f'plan_stock = cq.Workplane("XY"){p0.wire_expr}.extrude(half_height, both=True)',
            f'elevation_stock = cq.Workplane("XZ"){p1.wire_expr}.extrude(half_depth, both=True)',
            "result = plan_stock.intersect(elevation_stock)",
        ],
        uses_math=False,
    )
