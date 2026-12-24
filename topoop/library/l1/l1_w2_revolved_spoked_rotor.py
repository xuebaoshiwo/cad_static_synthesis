from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l1_w2_revolved_spoked_rotor",
    "layer": "L1",
    "consumes_l0": None,
    "prefix": "rotor",
    "description": "Stepped revolved flywheel with a raised hub collar, recessed web, grooved outer rim and radial tapered lightening windows.",
}


def emit(rng, l0_items=None) -> OpEmission:
    outer_r = round(rng.uniform(43.0, 68.0), 2)
    rim_width = round(outer_r * rng.uniform(0.16, 0.20), 2)
    hub_r = round(outer_r * rng.uniform(0.28, 0.33), 2)
    rim_h = round(outer_r * rng.uniform(0.29, 0.37), 2)
    web_t = round(rim_h * rng.uniform(0.32, 0.43), 2)
    collar_rise = round(rim_h * rng.uniform(0.17, 0.27), 2)
    groove_depth = round(rim_width * rng.uniform(0.23, 0.34), 2)
    window_count = rng.randint(4, 6)

    linear_params = {
        "outer_r": outer_r,
        "rim_width": rim_width,
        "hub_r": hub_r,
        "rim_h": rim_h,
        "web_t": web_t,
        "collar_rise": collar_rise,
        "groove_depth": groove_depth,
    }

    aux_params = {
        "window_count": window_count,
        "window_fill": round(rng.uniform(0.68, 0.76), 2),
    }

    derived_exprs = [
        ("rim_inner_r", "outer_r - rim_width"),
        ("web_span", "rim_inner_r - hub_r"),
        ("rim_half_h", "rim_h / 2"),
        ("web_half_t", "web_t / 2"),
        ("hub_h", "rim_h + 2 * collar_rise"),
        ("hub_half_h", "hub_h / 2"),
        ("root_run", "0.065 * web_span"),
        ("root_rise", "0.32 * (rim_half_h - web_half_t)"),
        ("rim_bevel", "0.075 * rim_width"),
        ("groove_floor_r", "outer_r - groove_depth"),
        ("groove_half_w", "0.105 * rim_h"),
        ("groove_mouth", "0.265 * rim_h"),
        ("window_inner_r", "hub_r + 0.15 * web_span"),
        ("window_outer_r", "rim_inner_r - 0.15 * web_span"),
        ("window_length", "window_outer_r - window_inner_r"),
        ("window_pitch", "360 / window_count"),
        (
            "window_half_w",
            "min(0.46 * web_span, window_fill * window_inner_r * math.tan(math.pi / window_count))",
        ),
        ("window_cut_h", "0.75 * web_t"),
    ]

    stmts = [
        "rotor_section = [\n"
        "    (0, -hub_half_h),\n"
        "    (hub_r, -hub_half_h),\n"
        "    (hub_r, -web_half_t - root_rise),\n"
        "    (hub_r + root_run, -web_half_t),\n"
        "    (rim_inner_r - root_run, -web_half_t),\n"
        "    (rim_inner_r, -web_half_t - root_rise),\n"
        "    (rim_inner_r, -rim_half_h),\n"
        "    (outer_r - rim_bevel, -rim_half_h),\n"
        "    (outer_r, -rim_half_h + rim_bevel),\n"
        "    (outer_r, -groove_mouth),\n"
        "    (groove_floor_r, -groove_half_w),\n"
        "    (groove_floor_r, groove_half_w),\n"
        "    (outer_r, groove_mouth),\n"
        "    (outer_r, rim_half_h - rim_bevel),\n"
        "    (outer_r - rim_bevel, rim_half_h),\n"
        "    (rim_inner_r, rim_half_h),\n"
        "    (rim_inner_r, web_half_t + root_rise),\n"
        "    (rim_inner_r - root_run, web_half_t),\n"
        "    (hub_r + root_run, web_half_t),\n"
        "    (hub_r, web_half_t + root_rise),\n"
        "    (hub_r, hub_half_h),\n"
        "    (0, hub_half_h),\n"
        "]",
        'result = cq.Workplane("XZ").polyline(rotor_section).close().revolve(360, (0, 0), (0, 1))',
        "window_outline = [\n"
        "    (window_inner_r, -0.38 * window_half_w),\n"
        "    (window_inner_r + 0.11 * window_length, -0.64 * window_half_w),\n"
        "    (window_inner_r + 0.64 * window_length, -0.96 * window_half_w),\n"
        "    (window_inner_r + 0.80 * window_length, -window_half_w),\n"
        "    (window_outer_r, -0.58 * window_half_w),\n"
        "    (window_outer_r, 0.58 * window_half_w),\n"
        "    (window_inner_r + 0.80 * window_length, window_half_w),\n"
        "    (window_inner_r + 0.64 * window_length, 0.96 * window_half_w),\n"
        "    (window_inner_r + 0.11 * window_length, 0.64 * window_half_w),\n"
        "    (window_inner_r, 0.38 * window_half_w),\n"
        "]",
        'window_tool = cq.Workplane("XY").polyline(window_outline).close().extrude(window_cut_h, both=True)',
        "for i in range(window_count):\n"
        "    window_angle = i * window_pitch\n"
        "    result = result.cut(window_tool.rotate((0, 0, 0), (0, 0, 1), window_angle))",
    ]

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params=linear_params,
        aux_params=aux_params,
        derived_exprs=derived_exprs,
        stmts=stmts,
        uses_math=True,
        sym_hints={"height": "hub_h"},
    )
