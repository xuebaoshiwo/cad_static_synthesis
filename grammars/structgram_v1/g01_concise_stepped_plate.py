GRAMMAR_META = {
    "grammar_id": "g01_concise_stepped_plate",
    "family": "concise_stepped_plate",
    "regime": "public_concise",
    "target_tier": None,
    "target_aspect": "thin",
    "description": "Thin mounting plates with stepped load paths, adjustable fastener patterns, access openings and locating features.",
    "layers": {
        "L1_base_topology": [
            "rectangle",
            "stadium",
            "l_step",
            "t_tab",
            "octagon",
            "triangular_gusset",
            "fork",
            "cruciform",
            "offset_step",
            "waisted_bridge",
        ],
        "L2_architecture": [
            "fixed_mount",
            "parallel_adjustment",
            "fixed_and_floating",
            "four_bolt_mount",
        ],
        "L3_features": [
            "clearance_bore",
            "recessed_seat",
            "longitudinal_slot",
            "transverse_slot",
            "edge_notch",
            "access_window",
            "tab_hole",
            "tab_slot",
            "paired_tab_holes",
            "paired_tab_slots",
        ],
        "L4_edge_treatments": [
            "plain",
            "rounded_corners",
            "clipped_corners",
            "rounded_ends",
            "beveled_outline",
        ],
    },
}


def _fmt(value):
    return f"{value:.2f}".rstrip("0").rstrip(".")


def sample_variant(rng) -> tuple[str, list[str], dict]:
    topology = rng.choice(GRAMMAR_META["layers"]["L1_base_topology"])
    span = rng.uniform(125.0, 190.0)
    thickness = rng.uniform(4.0, 12.0)
    dimensions = {}
    body = []
    features = []
    tab_count = 0
    tab_width = 0.0
    tab_length = 0.0
    tab_points = []
    edge = "plain"
    selector = "|Z and <Y"
    edge_count = 2
    treat_edges = True
    broad = topology in ("rectangle", "stadium", "octagon")

    if topology == "rectangle":
        width = span * rng.uniform(0.19, 0.89)
        rail = width
        dimensions.update(length=span, width=width, thickness=thickness)
        body.append('plate = cq.Workplane("XY").box(length, width, thickness)')
        lower_edge = "-width / 2"
        selector = "|Z"
        edge_count = 4
        faces = 6

    elif topology == "stadium":
        width = span * rng.uniform(0.16, 0.61)
        rail = width
        dimensions.update(overall_length=span, end_dia=width, thickness=thickness)
        body.extend([
            'plate = (cq.Workplane("XY")',
            '         .slot2D(overall_length, end_dia)',
            '         .extrude(thickness))',
        ])
        lower_edge = "-end_dia / 2"
        treat_edges = False
        edge = "rounded_ends"
        faces = 6

    elif topology == "l_step":
        height = span * rng.uniform(0.42, 1.04)
        rail = height * rng.uniform(0.21, 0.48)
        leg = span * rng.uniform(0.15, 0.44)
        dimensions.update(
            length=span, height=height, leg_width=leg,
            foot_width=rail, thickness=thickness,
        )
        handedness = rng.choice(("left", "right"))
        body.extend([
            "left = -length / 2",
            "right = length / 2",
            "bottom = -foot_width / 2",
            "shoulder = foot_width / 2",
            "top = bottom + height",
        ])
        if handedness == "left":
            body.extend([
                "step_x = left + leg_width",
                "outline = [",
                "    (left, bottom), (right, bottom), (right, shoulder),",
                "    (step_x, shoulder), (step_x, top), (left, top),",
                "]",
            ])
            tab_x = "left + leg_width / 2"
        else:
            body.extend([
                "step_x = right - leg_width",
                "outline = [",
                "    (left, bottom), (right, bottom), (right, top),",
                "    (step_x, top), (step_x, shoulder), (left, shoulder),",
                "]",
            ])
            tab_x = "right - leg_width / 2"
        body.append('plate = cq.Workplane("XY").polyline(outline).close().extrude(thickness)')
        tab_points = [f"({tab_x}, (shoulder + top) / 2)"]
        tab_count = 1
        tab_width = leg
        tab_length = height - rail
        lower_edge = "bottom"
        features.append(handedness + "_leg")
        faces = 8

    elif topology == "t_tab":
        height = span * rng.uniform(0.46, 1.06)
        rail = height * rng.uniform(0.22, 0.46)
        tab_width = span * rng.uniform(0.16, 0.53)
        offset = (span - tab_width) * rng.uniform(-0.32, 0.32)
        dimensions.update(
            crossbar_length=span, crossbar_width=rail,
            tab_width=tab_width, tab_offset=offset,
            height=height, thickness=thickness,
        )
        body.extend([
            "half_bar = crossbar_length / 2",
            "shoulder = crossbar_width / 2",
            "tab_left = tab_offset - tab_width / 2",
            "tab_right = tab_offset + tab_width / 2",
            "tab_end = height - shoulder",
            "plate = (",
            '    cq.Workplane("XY")',
            "    .moveTo(-half_bar, -shoulder)",
            "    .lineTo(half_bar, -shoulder)",
            "    .lineTo(half_bar, shoulder)",
            "    .lineTo(tab_right, shoulder)",
            "    .lineTo(tab_right, tab_end)",
            "    .lineTo(tab_left, tab_end)",
            "    .lineTo(tab_left, shoulder)",
            "    .lineTo(-half_bar, shoulder)",
            "    .close().extrude(thickness)",
            ")",
        ])
        tab_points = ["(tab_offset, (shoulder + tab_end) / 2)"]
        tab_count = 1
        tab_length = height - rail
        lower_edge = "-shoulder"
        faces = 10

    elif topology == "octagon":
        width = span * rng.uniform(0.38, 0.96)
        clip = width * rng.uniform(0.18, 0.39)
        rail = width
        dimensions.update(
            length=span, width=width, corner_cut=clip, thickness=thickness,
        )
        body.extend([
            "x = length / 2",
            "y = width / 2",
            "outline = [",
            "    (-x + corner_cut, -y), (x - corner_cut, -y),",
            "    (x, -y + corner_cut), (x, y - corner_cut),",
            "    (x - corner_cut, y), (-x + corner_cut, y),",
            "    (-x, y - corner_cut), (-x, -y + corner_cut),",
            "]",
            'plate = cq.Workplane("XY").polyline(outline).close().extrude(thickness)',
        ])
        lower_edge = "-width / 2"
        treat_edges = False
        edge = "beveled_outline"
        faces = 10

    elif topology == "triangular_gusset":
        height = span * rng.uniform(0.43, 1.02)
        apex = span * rng.uniform(-0.31, 0.31)
        rail = 0.28 * height
        dimensions.update(
            base_length=span, height=height, apex_offset=apex,
            thickness=thickness,
        )
        body.extend([
            "half_base = base_length / 2",
            "base_y = -0.14 * height",
            "apex_y = base_y + height",
            "plate = (",
            '    cq.Workplane("XY")',
            "    .moveTo(-half_base, base_y)",
            "    .lineTo(half_base, base_y)",
            "    .lineTo(apex_offset, apex_y)",
            "    .close().extrude(thickness)",
            ")",
        ])
        tab_count = 1
        tab_width = 0.30 * span
        tab_length = 0.39 * height
        tab_points = ["(0.62 * apex_offset, base_y + 0.62 * height)"]
        lower_edge = "base_y"
        faces = 5

    elif topology == "fork":
        height = span * rng.uniform(0.50, 1.03)
        rail = height * rng.uniform(0.21, 0.43)
        arm = span * rng.uniform(0.14, 0.31)
        dimensions.update(
            fork_width=span, fork_height=height, web_width=rail,
            arm_width=arm, thickness=thickness,
        )
        body.extend([
            "outer = fork_width / 2",
            "inner = outer - arm_width",
            "heel = -web_width / 2",
            "throat = web_width / 2",
            "tip = heel + fork_height",
            "profile = [",
            "    (-outer, heel), (outer, heel), (outer, tip),",
            "    (inner, tip), (inner, throat), (-inner, throat),",
            "    (-inner, tip), (-outer, tip),",
            "]",
            'plate = cq.Workplane("XY").polyline(profile).close().extrude(thickness)',
        ])
        tab_count = 2
        tab_width = arm
        tab_length = height - rail
        tab_points = [
            "(-arm_x, arm_y)",
            "(arm_x, arm_y)",
        ]
        lower_edge = "heel"
        selector = "|Z and >Y"
        edge_count = 4
        faces = 10

    elif topology == "cruciform":
        height = span * rng.uniform(0.60, 1.12)
        rail = height * rng.uniform(0.19, 0.43)
        stem = span * rng.uniform(0.16, 0.48)
        upper = (height - rail) * rng.uniform(0.29, 0.71)
        dimensions.update(
            bar_length=span, bar_width=rail, stem_width=stem,
            stem_height=height, upper_reach=upper, thickness=thickness,
        )
        body.extend([
            "end = bar_length / 2",
            "side = stem_width / 2",
            "shoulder = bar_width / 2",
            "top = shoulder + upper_reach",
            "bottom = top - stem_height",
            "outline = [",
            "    (-side, bottom), (side, bottom), (side, -shoulder),",
            "    (end, -shoulder), (end, shoulder), (side, shoulder),",
            "    (side, top), (-side, top), (-side, shoulder),",
            "    (-end, shoulder), (-end, -shoulder), (-side, -shoulder),",
            "]",
            'plate = cq.Workplane("XY").polyline(outline).close().extrude(thickness)',
        ])
        tab_count = 2
        tab_width = stem
        tab_length = min(upper, height - rail - upper)
        tab_points = ["(0, (bottom - shoulder) / 2)", "(0, (top + shoulder) / 2)"]
        lower_edge = "bottom"
        faces = 14

    elif topology == "offset_step":
        height = span * rng.uniform(0.58, 1.06)
        rail = height * rng.uniform(0.20, 0.40)
        pad = span * rng.uniform(0.17, 0.36)
        rise = (height - rail) * rng.uniform(0.35, 0.65)
        dimensions.update(
            overall_length=span, overall_height=height,
            web_width=rail, pad_width=pad, rise=rise, thickness=thickness,
        )
        body.extend([
            "end = overall_length / 2",
            "neck = end - pad_width",
            "web = web_width / 2",
            "top = web + rise",
            "bottom = top - overall_height",
            "outline = [",
            "    (-end, bottom), (-neck, bottom), (-neck, -web),",
            "    (end, -web), (end, top), (neck, top),",
            "    (neck, web), (-end, web),",
            "]",
            'plate = cq.Workplane("XY").polyline(outline).close().extrude(thickness)',
        ])
        tab_count = 2
        tab_width = pad
        tab_length = min(rise, height - rail - rise)
        tab_points = [
            "(-(end + neck) / 2, (bottom - web) / 2)",
            "((end + neck) / 2, (top + web) / 2)",
        ]
        lower_edge = "-web"
        faces = 10

    else:
        height = span * rng.uniform(0.37, 0.96)
        rail = height * rng.uniform(0.22, 0.51)
        pad = span * rng.uniform(0.14, 0.32)
        dimensions.update(
            bridge_length=span, pad_height=height, pad_length=pad,
            neck_width=rail, thickness=thickness,
        )
        body.extend([
            "end = bridge_length / 2",
            "step = end - pad_length",
            "pad = pad_height / 2",
            "neck = neck_width / 2",
            "outline = [",
            "    (-end, -pad), (-step, -pad), (-step, -neck),",
            "    (step, -neck), (step, -pad), (end, -pad),",
            "    (end, pad), (step, pad), (step, neck),",
            "    (-step, neck), (-step, pad), (-end, pad),",
            "]",
            'plate = cq.Workplane("XY").polyline(outline).close().extrude(thickness)',
        ])
        lower_edge = "-neck"
        selector = "|Z and >Y"
        edge_count = 4
        faces = 14

    if treat_edges:
        edge = rng.choice(("plain", "plain", "rounded_corners", "clipped_corners"))
        if edge != "plain":
            size = min(thickness * rng.uniform(0.14, 0.23), 0.09 * rail)
            if edge == "rounded_corners":
                dimensions["corner_radius"] = size
                body.append(f'plate = plate.edges("{selector}").fillet(corner_radius)')
            else:
                dimensions["corner_break"] = size
                body.append(f'plate = plate.edges("{selector}").chamfer(corner_break)')
            faces += edge_count

    architectures = ["fixed_mount", "fixed_and_floating", "parallel_adjustment"]
    if broad or topology == "waisted_bridge":
        architectures.append("four_bolt_mount")
    if topology == "waisted_bridge":
        architectures = ["four_bolt_mount", "four_bolt_mount", "fixed_mount"]
    mount_cost = {
        "fixed_mount": 2,
        "fixed_and_floating": 5,
        "parallel_adjustment": 8,
        "four_bolt_mount": 4,
    }
    architectures = [
        name for name in architectures
        if faces + mount_cost[name] + tab_count + 1 <= 26
    ]
    architecture = rng.choice(architectures)

    if topology == "triangular_gusset":
        pitch = span * rng.uniform(0.39, 0.46)
    elif topology == "stadium":
        pitch = span * rng.uniform(0.49, 0.61)
    elif topology == "waisted_bridge":
        pitch = span - pad
    elif topology == "octagon":
        pitch = span * rng.uniform(0.51, 0.62)
    else:
        pitch = span * rng.uniform(0.55, 0.70)

    fastener = min(rng.choice((5.5, 6.6, 8.5, 9.0, 10.5)), 0.32 * rail, 0.063 * span)
    if topology != "waisted_bridge":
        dimensions["mount_pitch"] = pitch
    dimensions["bolt_dia"] = fastener
    body.append("")
    if topology == "waisted_bridge":
        body.append("mount_pitch = bridge_length - pad_length")

    if architecture in ("parallel_adjustment", "fixed_and_floating"):
        if topology == "triangular_gusset":
            travel = span * rng.uniform(0.105, 0.135)
        else:
            travel = span * rng.uniform(0.115, 0.185)
        dimensions["slot_length"] = travel
    else:
        travel = fastener

    if architecture == "fixed_mount":
        body.extend([
            "mounts = [(-mount_pitch / 2, 0), (mount_pitch / 2, 0)]",
            'plate = plate.faces(">Z").workplane().pushPoints(mounts).hole(bolt_dia)',
        ])
    elif architecture == "parallel_adjustment":
        body.extend([
            "mounts = [(-mount_pitch / 2, 0), (mount_pitch / 2, 0)]",
            "plate = (",
            '    plate.faces(">Z").workplane()',
            "    .pushPoints(mounts).slot2D(slot_length, bolt_dia)",
            "    .cutThruAll()",
            ")",
        ])
    elif architecture == "fixed_and_floating":
        body.extend([
            'plate = plate.faces(">Z").workplane().pushPoints([(-mount_pitch / 2, 0)]).hole(bolt_dia)',
            "plate = (",
            '    plate.faces(">Z").workplane()',
            "    .moveTo(mount_pitch / 2, 0).slot2D(slot_length, bolt_dia)",
            "    .cutThruAll()",
            ")",
        ])
    else:
        if topology == "waisted_bridge":
            row_pitch = height * rng.uniform(0.48, 0.72)
        elif topology == "octagon":
            row_pitch = rail * rng.uniform(0.23, 0.32)
        elif topology == "stadium":
            row_pitch = rail * rng.uniform(0.28, 0.39)
        else:
            row_pitch = rail * rng.uniform(0.34, 0.63)
        dimensions["row_pitch"] = row_pitch
        body.extend([
            "plate = (",
            '    plate.faces(">Z").workplane()',
            "    .rarray(mount_pitch, row_pitch, 2, 2)",
            "    .hole(bolt_dia)",
            ")",
        ])
    faces += mount_cost[architecture]

    if tab_count:
        body.append("")
        if topology == "fork":
            body.extend([
                "arm_x = (outer + inner) / 2",
                "arm_y = (throat + tip) / 2",
            ])
        body.append("tab_centers = [" + ", ".join(tab_points) + "]")
        can_slot = (
            faces + 4 * tab_count + 1 <= 26
            and tab_length > 2.6 * fastener
            and tab_width > 1.9 * fastener
        )
        if can_slot and rng.random() < 0.46:
            dimensions["tab_slot_length"] = min(0.56 * tab_length, 0.25 * span)
            body.extend([
                "plate = (",
                '    plate.faces(">Z").workplane()',
                "    .pushPoints(tab_centers).slot2D(tab_slot_length, bolt_dia, 90)",
                "    .cutThruAll()",
                ")",
            ])
            faces += 4 * tab_count
            features.append("tab_slot" if tab_count == 1 else "paired_tab_slots")
        else:
            dimensions["tab_bore"] = min(
                rng.uniform(8.0, 21.0), 0.49 * tab_length, 0.52 * tab_width,
            )
            body.append('plate = plate.faces(">Z").workplane().pushPoints(tab_centers).hole(tab_bore)')
            faces += tab_count
            features.append("tab_hole" if tab_count == 1 else "paired_tab_holes")

    costs = {
        "clearance_bore": 1,
        "recessed_seat": 3,
        "longitudinal_slot": 4,
        "transverse_slot": 4,
        "edge_notch": 4,
        "access_window": 4,
    }
    options = ["clearance_bore", "recessed_seat", "longitudinal_slot"]
    if rail > 0.24 * span:
        options.append("transverse_slot")
    if topology != "cruciform":
        options.append("edge_notch")
    if broad:
        options.extend(["access_window", "access_window", "edge_notch"])
    if topology == "waisted_bridge":
        options.append("access_window")
    options = [name for name in options if faces + costs[name] <= 26]
    center = rng.choice(options)
    features.append(center)
    body.append("")
    free_span = pitch - travel

    if center == "clearance_bore":
        dimensions["bore_dia"] = min(
            rail * rng.uniform(0.36, 0.76), 0.76 * free_span, 0.38 * span,
        )
        body.append('plate = plate.faces(">Z").workplane().hole(bore_dia)')

    elif center == "recessed_seat":
        seat = min(rail * rng.uniform(0.46, 0.76), 0.72 * free_span, 0.31 * span)
        dimensions.update(
            pilot_dia=seat * rng.uniform(0.49, 0.70),
            seat_dia=seat,
            seat_depth=thickness * rng.uniform(0.26, 0.49),
        )
        body.append('plate = plate.faces(">Z").workplane().cboreHole(pilot_dia, seat_dia, seat_depth)')

    elif center == "longitudinal_slot":
        opening_length = free_span * rng.uniform(0.54, 0.79)
        dimensions.update(
            opening_length=opening_length,
            opening_width=min(rail * rng.uniform(0.31, 0.58), 0.56 * opening_length),
        )
        body.append('plate = plate.faces(">Z").workplane().slot2D(opening_length, opening_width).cutThruAll()')

    elif center == "transverse_slot":
        opening_length = rail * rng.uniform(0.53, 0.78)
        dimensions.update(
            opening_length=opening_length,
            opening_width=min(0.42 * opening_length, 0.31 * free_span),
        )
        body.append('plate = plate.faces(">Z").workplane().slot2D(opening_length, opening_width, 90).cutThruAll()')

    elif center == "access_window":
        window_length = free_span * rng.uniform(0.53, 0.76)
        window_width = rail * rng.uniform(0.42, 0.72)
        if topology == "waisted_bridge":
            window_length = min(window_length, 0.76 * (span - 2 * pad))
        elif topology == "octagon":
            window_length = min(window_length, 0.36 * span)
            window_width = min(window_width, 0.55 * rail)
        elif topology == "stadium":
            window_length = min(window_length, 0.40 * span)
        dimensions.update(window_length=window_length, window_width=window_width)
        body.extend([
            "plate = (",
            '    plate.faces(">Z").workplane()',
            "    .rect(window_length, window_width).cutThruAll()",
            ")",
        ])

    else:
        notch_width = free_span * rng.uniform(0.43, 0.76)
        if topology == "stadium":
            notch_width = min(notch_width, 0.78 * (span - width))
        elif topology == "octagon":
            notch_width = min(notch_width, 0.75 * (span - 2 * clip))
        elif topology in ("waisted_bridge", "offset_step"):
            notch_width = min(notch_width, 0.72 * (span - 2 * pad))
        dimensions.update(
            notch_width=notch_width,
            notch_depth=rail * rng.uniform(0.31, 0.71),
        )
        body.extend([
            "overrun = thickness / 2",
            f"notch_y = {lower_edge} + (notch_depth - overrun) / 2",
            "plate = (",
            '    plate.faces(">Z").workplane()',
            "    .moveTo(0, notch_y).rect(notch_width, notch_depth + overrun)",
            "    .cutThruAll()",
            ")",
        ])

    assignments = [f"{name} = {_fmt(value)}" for name, value in dimensions.items()]
    lines = ["import cadquery as cq", "", *assignments, "", *body, "", "result = plate", ""]
    branch = (topology, architecture, tuple(sorted(features)), edge)
    return "\n".join(lines), list(dimensions), {"branch_config": branch}
