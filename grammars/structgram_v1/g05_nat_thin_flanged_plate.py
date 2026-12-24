GRAMMAR_META = {
    "grammar_id": "g05_nat_thin_flanged_plate",
    "family": "thin flanged mounting plates",
    "regime": "natural",
    "target_tier": None,
    "target_aspect": "thin",
    "description": "Low-profile mounting plates with reinforced fastening lands, adjustable bolt patterns, service openings and edge reliefs.",
    "layers": {
        "L1_base_topology": [
            "bridge_plate",
            "fork_plate",
            "window_frame",
            "tapered_plate",
            "cruciform_plate",
        ],
        "L2_architecture": [
            "continuous_flange_rails",
            "individual_mounting_lands",
            "intermediate_stiffening_ribs",
        ],
        "L3_features": [
            "through_bolts",
            "counterbored_bolts",
            "adjustment_slots",
            "mixed_fasteners",
            "auxiliary_holes",
            "edge_scallops",
            "cross_web_port",
            "web_slots",
            "locating_holes",
        ],
        "L4_edge_treatments": [
            "rounded_outline",
            "clipped_outline",
            "rounded_outline_and_rail_break",
            "clipped_outline_and_rail_break",
        ],
    },
}


def _fmt(value):
    return f"{value:.2f}".rstrip("0").rstrip(".")


def sample_variant(rng) -> tuple[str, list[str], dict]:
    topology = rng.choice(GRAMMAR_META["layers"]["L1_base_topology"])
    architecture = rng.choice(GRAMMAR_META["layers"]["L2_architecture"])
    fastening = rng.choice((
        "through_bolts",
        "counterbored_bolts",
        "adjustment_slots",
        "mixed_fasteners",
    ))
    rounded = rng.random() < 0.72
    break_edges = rng.random() < 0.48
    auxiliary = rng.random() < 0.62
    scallops = rng.random() < 0.55
    locating = rng.random() < 0.45

    if topology == "window_frame":
        web_feature = "open_window"
    elif topology == "fork_plate":
        web_feature = rng.choice(("cross_web_port", "web_slots", "plain_web"))
    else:
        web_feature = rng.choice(("cross_web_port", "web_slots", "plain_web"))

    span = round(rng.uniform(132.0, 194.0), 2)
    width = round(span * rng.uniform(0.47, 0.86), 2)
    thickness = round(span * rng.uniform(0.029, 0.061), 2)
    rise = round(span * rng.uniform(0.021, 0.060), 2)
    params = {}
    body = []

    def dim(name, value):
        params[name] = round(value, 2)

    def emit(*lines):
        body.extend(lines)

    if topology == "bridge_plate":
        dim("rail_span", span)
        dim("plate_width", width)
        dim("bridge_width", span * rng.uniform(0.225, 0.455))
        dim("arm_depth", width * rng.uniform(0.275, 0.315))
        dim("plate_t", thickness)
        emit(
            "end_x = rail_span / 2",
            "outer_y = plate_width / 2",
            "web_x = bridge_width / 2",
            "throat_y = outer_y - arm_depth",
            "outline = [",
            "    (-end_x, -outer_y), (end_x, -outer_y),",
            "    (end_x, -throat_y), (web_x, -throat_y),",
            "    (web_x, throat_y), (end_x, throat_y),",
            "    (end_x, outer_y), (-end_x, outer_y),",
            "    (-end_x, throat_y), (-web_x, throat_y),",
            "    (-web_x, -throat_y), (-end_x, -throat_y),",
            "]",
            'plate = cq.Workplane("XY").polyline(outline).close().extrude(plate_t)',
        )
        length_name = "rail_span"
    elif topology == "fork_plate":
        dim("fork_length", span)
        dim("plate_width", width)
        dim("fork_gap", width * rng.uniform(0.275, 0.425))
        dim("back_length", span * rng.uniform(0.32, 0.53))
        dim("plate_t", thickness)
        emit(
            "end_x = fork_length / 2",
            "outer_y = plate_width / 2",
            "root_x = back_length - end_x",
            "gap_y = fork_gap / 2",
            'plate = (cq.Workplane("XY")',
            "         .moveTo(-end_x, -outer_y)",
            "         .lineTo(end_x, -outer_y)",
            "         .lineTo(end_x, -gap_y)",
            "         .lineTo(root_x, -gap_y)",
            "         .lineTo(root_x, gap_y)",
            "         .lineTo(end_x, gap_y)",
            "         .lineTo(end_x, outer_y)",
            "         .lineTo(-end_x, outer_y)",
            "         .close().extrude(plate_t))",
        )
        length_name = "fork_length"
    elif topology == "window_frame":
        dim("frame_length", span)
        dim("plate_width", width)
        dim("plate_t", thickness)
        dim("window_length", span * rng.uniform(0.43, 0.71))
        dim("window_width", width * rng.uniform(0.255, 0.425))
        emit(
            'plate = (cq.Workplane("XY")',
            "         .rect(frame_length, plate_width)",
            "         .rect(window_length, window_width)",
            "         .extrude(plate_t))",
            "outer_y = plate_width / 2",
        )
        length_name = "frame_length"
    elif topology == "tapered_plate":
        dim("plate_length", span)
        dim("plate_width", width)
        dim("nose_width", width * rng.uniform(0.73, 0.87))
        dim("plate_t", thickness)
        emit(
            "end_x = plate_length / 2",
            "outer_y = plate_width / 2",
            "nose_y = nose_width / 2",
            "corners = [(-end_x, -outer_y), (end_x, -nose_y),",
            "           (end_x, nose_y), (-end_x, outer_y)]",
            'plate = cq.Workplane("XY").polyline(corners).close().extrude(plate_t)',
            "slope = (outer_y - nose_y) / plate_length",
            "mid_y = (outer_y + nose_y) / 2",
        )
        length_name = "plate_length"
    else:
        dim("cross_length", span)
        dim("plate_width", width)
        dim("waist_length", span * rng.uniform(0.31, 0.48))
        dim("end_width", width * rng.uniform(0.765, 0.865))
        dim("plate_t", thickness)
        emit(
            "end_x = cross_length / 2",
            "outer_y = plate_width / 2",
            "shoulder_x = waist_length / 2",
            "end_y = end_width / 2",
            "perimeter = [",
            "    (-end_x, -end_y), (-shoulder_x, -end_y),",
            "    (-shoulder_x, -outer_y), (shoulder_x, -outer_y),",
            "    (shoulder_x, -end_y), (end_x, -end_y),",
            "    (end_x, end_y), (shoulder_x, end_y),",
            "    (shoulder_x, outer_y), (-shoulder_x, outer_y),",
            "    (-shoulder_x, end_y), (-end_x, end_y),",
            "]",
            'plate = cq.Workplane("XY").polyline(perimeter).close().extrude(plate_t)',
        )
        length_name = "cross_length"

    if rounded:
        dim("corner_r", thickness * rng.uniform(0.15, 0.225))
        emit('plate = plate.edges("|Z").fillet(corner_r)')
        edge_style = "rounded_outline"
    else:
        dim("corner_cut", thickness * rng.uniform(0.14, 0.225))
        emit('plate = plate.edges("|Z").chamfer(corner_cut)')
        edge_style = "clipped_outline"

    dim("bolt_pitch", span * rng.uniform(0.725, 0.765))
    dim("flange_h", rise)
    emit(
        "",
        "bolt_x = bolt_pitch / 2",
        "lap = plate_t * 0.2",
        "land_z = plate_t - lap",
        "top_z = plate_t + flange_h",
    )

    if topology == "tapered_plate":
        emit(
            "rear_y = 0.68 * (mid_y + slope * bolt_x)",
            "front_y = 0.68 * (mid_y - slope * bolt_x)",
            "rear_pair = [(-bolt_x, -rear_y), (-bolt_x, rear_y)]",
            "front_pair = [(bolt_x, -front_y), (bolt_x, front_y)]",
            "mounts = rear_pair + front_pair",
        )
    else:
        if topology == "cruciform_plate":
            emit("bolt_y = 0.68 * end_y")
        else:
            emit("bolt_y = 0.68 * outer_y")
        if fastening == "mixed_fasteners":
            emit(
                "rear_pair = [(-bolt_x, -bolt_y), (-bolt_x, bolt_y)]",
                "front_pair = [(bolt_x, -bolt_y), (bolt_x, bolt_y)]",
                "mounts = rear_pair + front_pair",
            )
        else:
            emit("mounts = [(x, y) for x in (-bolt_x, bolt_x) for y in (-bolt_y, bolt_y)]")

    if architecture == "continuous_flange_rails":
        dim("rail_width", width * rng.uniform(0.123, 0.152))
        dim("rail_length", span * rng.uniform(0.906, 0.938))
        if topology == "tapered_plate":
            emit(
                "",
                "rail_x = rail_length / 2",
                "rear_offset = 0.68 * (mid_y + slope * rail_x)",
                "front_offset = 0.68 * (mid_y - slope * rail_x)",
                "half_rail = rail_width / 2",
                "for side in (-1, 1):",
                "    rail_profile = [",
                "        (-rail_x, side * rear_offset - half_rail),",
                "        (rail_x, side * front_offset - half_rail),",
                "        (rail_x, side * front_offset + half_rail),",
                "        (-rail_x, side * rear_offset + half_rail),",
                "    ]",
                '    rail = (cq.Workplane("XY", origin=(0, 0, land_z))',
                "            .polyline(rail_profile).close().extrude(flange_h + lap))",
            )
            if break_edges:
                emit('    rail = rail.edges(">Z").chamfer(0.12 * flange_h)')
            emit("    plate = plate.union(rail)")
        else:
            emit(
                "",
                'rails = (cq.Workplane("XY", origin=(0, 0, land_z))',
                "         .pushPoints([(0, -bolt_y), (0, bolt_y)])",
                "         .rect(rail_length, rail_width).extrude(flange_h + lap))",
            )
            if break_edges:
                emit('rails = rails.edges(">Z").chamfer(0.12 * flange_h)')
            emit("plate = plate.union(rails)")
    elif architecture == "individual_mounting_lands":
        dim("land_width", width * rng.uniform(0.145, 0.165))
        dim("land_length", span * rng.uniform(0.175, 0.196))
        emit(
            "",
            'lands = (cq.Workplane("XY", origin=(0, 0, land_z))',
            "         .pushPoints(mounts).slot2D(land_length, land_width)",
            "         .extrude(flange_h + lap))",
        )
        if break_edges:
            emit('lands = lands.edges(">Z").chamfer(0.12 * flange_h)')
        emit("plate = plate.union(lands)")
    else:
        dim("rib_length", span * rng.uniform(0.405, 0.515))
        dim("rib_width", width * rng.uniform(0.065, 0.102))
        if topology == "tapered_plate":
            emit(
                "",
                "rib_x = rib_length / 2",
                "rib_y = 0.68 * mid_y",
                "drift = 0.68 * slope * rib_x",
                "for side in (-1, 1):",
                "    heel_y = side * (rib_y + drift)",
                "    tip_y = side * (rib_y - drift)",
                '    rib = (cq.Workplane("XY", origin=(0, 0, land_z))',
                "           .polyline([(-rib_x, heel_y - rib_width / 2),",
                "                      (rib_x, tip_y - rib_width / 2),",
                "                      (rib_x, tip_y + rib_width / 2),",
                "                      (-rib_x, heel_y + rib_width / 2)])",
                "           .close().extrude(flange_h + lap))",
            )
            if break_edges:
                emit('    rib = rib.edges(">Z").chamfer(0.12 * flange_h)')
            emit("    plate = plate.union(rib)")
        else:
            emit(
                "",
                'ribs = (cq.Workplane("XY", origin=(0, 0, land_z))',
                "        .pushPoints([(0, -bolt_y), (0, bolt_y)])",
                "        .slot2D(rib_length, rib_width).extrude(flange_h + lap))",
            )
            if break_edges:
                emit('ribs = ribs.edges(">Z").chamfer(0.12 * flange_h)')
            emit("plate = plate.union(ribs)")

    if break_edges:
        edge_style += "_and_rail_break"

    dim("bolt_d", width * rng.uniform(0.045, 0.062))
    emit(
        "",
        "cut_depth = top_z + 2 * lap",
        'drill_plane = cq.Workplane("XY", origin=(0, 0, -lap))',
    )
    if fastening == "through_bolts":
        emit(
            "bolts = drill_plane.pushPoints(mounts).circle(bolt_d / 2).extrude(cut_depth)",
            "plate = plate.cut(bolts)",
        )
    elif fastening == "counterbored_bolts":
        dim("head_d", min(params["bolt_d"] * rng.uniform(1.48, 1.68), width * 0.092))
        if architecture == "intermediate_stiffening_ribs":
            dim("head_depth", thickness * rng.uniform(0.28, 0.52))
            emit("seat_z = plate_t - head_depth")
        else:
            dim("head_depth", rise * rng.uniform(0.40, 0.72))
            emit("seat_z = top_z - head_depth")
        emit(
            "bores = drill_plane.pushPoints(mounts).circle(bolt_d / 2).extrude(cut_depth)",
            'seats = (cq.Workplane("XY", origin=(0, 0, seat_z))',
            "         .pushPoints(mounts).circle(head_d / 2).extrude(head_depth + lap))",
            "plate = plate.cut(bores).cut(seats)",
        )
    elif fastening == "adjustment_slots":
        dim("slot_length", span * rng.uniform(0.095, 0.123))
        emit(
            "slots = (drill_plane.pushPoints(mounts)",
            "         .slot2D(slot_length, bolt_d).extrude(cut_depth))",
            "plate = plate.cut(slots)",
        )
    else:
        dim("slot_length", span * rng.uniform(0.098, 0.125))
        emit(
            "fixed_holes = drill_plane.pushPoints(rear_pair).circle(bolt_d / 2).extrude(cut_depth)",
            "adjusters = drill_plane.pushPoints(front_pair).slot2D(slot_length, bolt_d).extrude(cut_depth)",
            "plate = plate.cut(fixed_holes).cut(adjusters)",
        )

    features = [fastening]
    if auxiliary:
        dim("tie_pitch", span * rng.uniform(0.225, 0.31))
        dim("tie_d", width * rng.uniform(0.033, 0.047))
        emit("", "tie_x = tie_pitch / 2")
        if topology == "tapered_plate":
            emit(
                "tie_points = [(x, side * 0.68 * (mid_y - slope * x))",
                "              for x in (-tie_x, tie_x) for side in (-1, 1)]",
            )
        else:
            emit("tie_points = [(x, y) for x in (-tie_x, tie_x) for y in (-bolt_y, bolt_y)]")
        emit(
            "tie_holes = drill_plane.pushPoints(tie_points).circle(tie_d / 2).extrude(cut_depth)",
            "plate = plate.cut(tie_holes)",
        )
        features.append("auxiliary_holes")

    if scallops:
        dim("scallop_r", width * rng.uniform(0.035, 0.059))
        if topology == "tapered_plate":
            emit("", "edge_points = [(0, -mid_y), (0, mid_y)]")
        else:
            emit("", "edge_points = [(0, -outer_y), (0, outer_y)]")
        emit(
            "reliefs = drill_plane.pushPoints(edge_points).circle(scallop_r).extrude(cut_depth)",
            "plate = plate.cut(reliefs)",
        )
        features.append("edge_scallops")

    if web_feature == "cross_web_port":
        if topology == "bridge_plate":
            port_limit = min(params["bridge_width"] * 0.61, width * 0.31)
        elif topology == "fork_plate":
            port_limit = min(params["back_length"] * 0.57, width * 0.30)
        else:
            port_limit = width * 0.34
        dim("port_d", port_limit * rng.uniform(0.58, 0.96))
        if topology == "fork_plate":
            emit(
                "",
                "port_x = (root_x - end_x) / 2",
                "port = drill_plane.center(port_x, 0).circle(port_d / 2).extrude(cut_depth)",
            )
        else:
            emit("", "port = drill_plane.circle(port_d / 2).extrude(cut_depth)")
        emit("plate = plate.cut(port)")
        features.append(web_feature)
    elif web_feature == "web_slots":
        if topology == "bridge_plate":
            web_span = params["bridge_width"]
        elif topology == "fork_plate":
            web_span = params["back_length"]
        else:
            web_span = span * 0.55
        dim("vent_pitch", web_span * rng.uniform(0.32, 0.46))
        dim("vent_width", min(web_span * 0.13, width * rng.uniform(0.043, 0.068)))
        dim("vent_length", width * rng.uniform(0.19, 0.30))
        if topology == "fork_plate":
            emit(
                "",
                "web_center = (root_x - end_x) / 2",
                "vents = [(web_center - vent_pitch / 2, 0), (web_center + vent_pitch / 2, 0)]",
            )
        else:
            emit("", "vents = [(-vent_pitch / 2, 0), (vent_pitch / 2, 0)]")
        emit(
            "openings = (drill_plane.pushPoints(vents)",
            "            .slot2D(vent_length, vent_width, 90).extrude(cut_depth))",
            "plate = plate.cut(openings)",
        )
        features.append(web_feature)
    elif web_feature == "open_window":
        features.append(web_feature)

    if locating:
        dim("dowel_d", width * rng.uniform(0.027, 0.042))
        if topology == "window_frame":
            emit(
                "",
                "dowel_x = (frame_length + window_length) / 4",
                "dowels = [(-dowel_x, 0), (dowel_x, 0)]",
            )
        elif topology == "fork_plate":
            emit(
                "",
                "dowel_x = -end_x + 0.15 * back_length",
                "dowels = [(dowel_x, -0.19 * plate_width), (dowel_x, 0.19 * plate_width)]",
            )
        elif topology == "bridge_plate":
            emit(
                "",
                "dowel_x = 0.365 * bridge_width",
                "dowels = [(-dowel_x, 0), (dowel_x, 0)]",
            )
        else:
            emit(
                "",
                f"dowel_x = 0.265 * {length_name}",
                "dowels = [(-dowel_x, 0), (dowel_x, 0)]",
            )
        emit(
            "pins = drill_plane.pushPoints(dowels).circle(dowel_d / 2).extrude(cut_depth)",
            "plate = plate.cut(pins)",
        )
        features.append("locating_holes")

    if fastening == "mixed_fasteners" and architecture != "individual_mounting_lands":
        body.remove("mounts = rear_pair + front_pair")

    emit("", "result = plate")
    assignments = [f"{name} = {_fmt(value)}" for name, value in params.items()]
    code = "\n".join(["import cadquery as cq", "", *assignments, "", *body]) + "\n"
    branch = (topology, architecture, tuple(sorted(features)), edge_style)
    return code, list(params), {"branch_config": branch}
