from textwrap import dedent


GRAMMAR_META = {
    "grammar_id": "g21_def_aspect_rebalance",
    "family": "Radiator tube sheets and core support rails",
    "regime": "natural",
    "target_tier": None,
    "target_aspect": "thin",
    "description": (
        "Thin radiator core supports with open and closed load paths, patterned "
        "tube passages, reinforced mounting stations and formed edge rails."
    ),
    "layers": {
        "L1_base_topology": [
            "stadium_header",
            "dogbone_support",
            "offset_bridge",
            "perimeter_frame",
            "forked_carrier",
            "single_ended_header",
            "twin_window_carrier",
            "side_channel_support",
        ],
        "L2_architecture": [
            "inclined_flat_tubes",
            "transverse_flat_tubes",
            "paired_round_tubes",
            "stepped_tube_seats",
        ],
        "L3_features": [
            "clearance_mounts",
            "countersunk_mounts",
            "adjustment_slots",
            "turned_mounting_lands",
            "locating_dowels",
            "upper_edge_rails",
            "lower_edge_rails",
            "cross_ties",
        ],
        "L4_edge_treatments": [
            "upper_edge_round",
            "lower_edge_round",
            "upper_edge_break",
            "double_edge_break",
        ],
    },
}


def _fmt(value):
    return f"{value:.2f}".rstrip("0").rstrip(".")


def sample_variant(rng) -> tuple[str, list[str], dict]:
    layers = GRAMMAR_META["layers"]
    base = rng.choice(layers["L1_base_topology"])
    architecture = rng.choice(layers["L2_architecture"])
    mounting = rng.choice(layers["L3_features"][:4])
    treatment = rng.choice(layers["L4_edge_treatments"])
    reinforcement = rng.choice(("plain", "upper_edge_rails", "lower_edge_rails"))
    locating = rng.random() < 0.48

    dimensions = []
    constants = []
    sections = []

    def dim(name, value):
        value = round(value, 2)
        dimensions.append(name)
        constants.append(f"{name} = {_fmt(value)}")
        return value

    def count(name, value):
        constants.append(f"{name} = {value}")

    def add(source):
        sections.append(dedent(source).strip())

    features = [mounting]
    two_banks = base in (
        "perimeter_frame",
        "forked_carrier",
        "twin_window_carrier",
    )
    split_field = base == "twin_window_carrier"

    if base == "stadium_header":
        length = dim("header_length", rng.uniform(145, 196))
        width = dim("header_width", rng.uniform(23, 43))
        thickness = dim("sheet_thickness", rng.uniform(4.1, 9.2))
        inset = dim("field_inset", rng.uniform(4, 8))
        field = length - width - 2 * inset
        bank_width = width
        add("""
            plate = (
                cq.Workplane("XY")
                .slot2D(header_length, header_width)
                .extrude(sheet_thickness)
            )

            tube_field = header_length - header_width - 2 * field_inset
            mount_x = (header_length - header_width) / 2 + 0.12 * header_width
            mount_points = [(-mount_x, 0), (mount_x, 0)]
        """)
        bank_expression = "header_width"
        center_expression = "0"
        field_center = "0"
        dowel_expression = "[(-mount_x, 0.34 * header_width)]"
        if width < 30:
            locating = False

    elif base == "dogbone_support":
        length = dim("support_length", rng.uniform(145, 192))
        width = dim("end_width", rng.uniform(66, 99))
        bank_width = dim("neck_width", rng.uniform(20, 34))
        pad = dim("pad_length", rng.uniform(19, 29))
        transition = dim("shoulder_length", rng.uniform(10, 19))
        thickness = dim("sheet_thickness", rng.uniform(4.2, 9.8))
        field = length - 2 * (pad + transition)
        add("""
            end_x = support_length / 2
            shoulder_x = end_x - pad_length
            neck_x = shoulder_x - shoulder_length
            end_y = end_width / 2
            neck_y = neck_width / 2
            outline = [
                (-end_x, -end_y), (-shoulder_x, -end_y),
                (-neck_x, -neck_y), (neck_x, -neck_y),
                (shoulder_x, -end_y), (end_x, -end_y),
                (end_x, end_y), (shoulder_x, end_y),
                (neck_x, neck_y), (-neck_x, neck_y),
                (-shoulder_x, end_y), (-end_x, end_y),
            ]
            plate = cq.Workplane("XY").polyline(outline).close().extrude(sheet_thickness)

            tube_field = 2 * neck_x
            mount_x = end_x - pad_length / 2
            mount_y = 0.32 * end_width
            mount_points = [
                (x, y) for x in (-mount_x, mount_x) for y in (-mount_y, mount_y)
            ]
        """)
        bank_expression = "neck_width"
        center_expression = "0"
        field_center = "0"
        dowel_expression = "[(-mount_x, 0), (mount_x, 0)]"

    elif base == "offset_bridge":
        length = dim("bridge_length", rng.uniform(148, 193))
        width = dim("flange_width", rng.uniform(48, 75))
        bank_width = dim("web_width", rng.uniform(19, 31))
        pad = dim("flange_length", rng.uniform(22, 34))
        thickness = dim("sheet_thickness", rng.uniform(4.5, 9.5))
        field = length - 2 * pad
        handedness = rng.choice((-1, 1))
        add("""
            end_x = bridge_length / 2
            web_x = end_x - flange_length
            web_y = web_width / 2
            outer_y = flange_width - web_y
            outline = [
                (-end_x, -web_y), (web_x, -web_y),
                (web_x, -outer_y), (end_x, -outer_y),
                (end_x, web_y), (-web_x, web_y),
                (-web_x, outer_y), (-end_x, outer_y),
            ]
            plate = cq.Workplane("XY").polyline(outline).close().extrude(sheet_thickness)

            tube_field = 2 * web_x
            mount_x = end_x - flange_length / 2
            outer_mount_y = outer_y - flange_length / 2
            mount_points = [
                (-mount_x, 0), (-mount_x, outer_mount_y),
                (mount_x, 0), (mount_x, -outer_mount_y),
            ]
        """)
        if handedness < 0:
            add("""
                plate = plate.mirror("XZ")
                mount_points = [(x, -y) for x, y in mount_points]
            """)
        bank_expression = "web_width"
        center_expression = "0"
        field_center = "0"
        dowel_expression = (
            "[(-mount_x, outer_mount_y / 2)]" if handedness > 0
            else "[(-mount_x, -outer_mount_y / 2)]"
        )
        if width - bank_width / 2 - pad / 2 < 21:
            locating = False
        features.append("left_offset" if handedness > 0 else "right_offset")

    elif base == "perimeter_frame":
        length = dim("frame_length", rng.uniform(140, 195))
        width = dim("frame_width", rng.uniform(65, 118))
        bank_width = dim("rail_width", rng.uniform(13.5, min(24, width * 0.29)))
        pad = dim("end_bar_width", rng.uniform(15, 26))
        radius = dim("corner_radius", rng.uniform(4, 9))
        dim("window_radius", rng.uniform(3, 7))
        thickness = dim("sheet_thickness", rng.uniform(4, 9.8))
        field = length - 2 * pad
        add("""
            blank = (
                cq.Workplane("XY")
                .box(frame_length, frame_width, sheet_thickness, centered=(True, True, False))
                .edges("|Z").fillet(corner_radius)
            )
            tube_field = frame_length - 2 * end_bar_width
            window_width = frame_width - 2 * rail_width
            window = (
                cq.Workplane("XY", origin=(0, 0, -sheet_thickness))
                .box(tube_field, window_width, 3 * sheet_thickness, centered=(True, True, False))
                .edges("|Z").fillet(window_radius)
            )
            plate = blank.cut(window)

            bank_offset = (frame_width - rail_width) / 2
            mount_x = (frame_length - end_bar_width) / 2
            mount_y = 0.28 * frame_width
            mount_points = [
                (x, y) for x in (-mount_x, mount_x) for y in (-mount_y, mount_y)
            ]
        """)
        bank_expression = "rail_width"
        center_expression = "bank_offset"
        field_center = "0"
        dowel_expression = "[(-mount_x, 0), (mount_x, 0)]"

    elif base == "forked_carrier":
        length = dim("carrier_length", rng.uniform(144, 193))
        width = dim("fork_width", rng.uniform(62, 110))
        bank_width = dim("arm_width", rng.uniform(16, min(26, width * 0.31)))
        pad = dim("heel_length", rng.uniform(21, 38))
        tip = dim("tip_land", rng.uniform(16, 22))
        thickness = dim("sheet_thickness", rng.uniform(4, 9.4))
        field = length - pad - tip
        add("""
            end_x = carrier_length / 2
            heel_x = heel_length - end_x
            outer_y = fork_width / 2
            throat_y = outer_y - arm_width
            plate = (
                cq.Workplane("XY")
                .moveTo(-end_x, -outer_y)
                .lineTo(end_x, -outer_y)
                .lineTo(end_x, -throat_y)
                .lineTo(heel_x, -throat_y)
                .lineTo(heel_x, throat_y)
                .lineTo(end_x, throat_y)
                .lineTo(end_x, outer_y)
                .lineTo(-end_x, outer_y)
                .close().extrude(sheet_thickness)
            )

            tube_field = carrier_length - heel_length - tip_land
            field_x = (heel_length - tip_land) / 2
            bank_offset = (fork_width - arm_width) / 2
            heel_mount_x = -end_x + heel_length / 2
            tip_mount_x = end_x - tip_land / 2
            mount_points = [
                (x, y) for x in (heel_mount_x, tip_mount_x)
                for y in (-bank_offset, bank_offset)
            ]
        """)
        bank_expression = "arm_width"
        center_expression = "bank_offset"
        field_center = "field_x"
        dowel_expression = "[(heel_mount_x, 0)]"

    elif base == "single_ended_header":
        length = dim("header_length", rng.uniform(138, 189))
        width = dim("head_width", rng.uniform(76, 122))
        bank_width = dim("stem_width", rng.uniform(21, 38))
        pad = dim("head_length", rng.uniform(22, 39))
        tip = dim("nose_land", rng.uniform(16, 23))
        thickness = dim("sheet_thickness", rng.uniform(4.2, 10.2))
        field = length - pad - tip
        add("""
            head_x = (head_length - header_length) / 2
            head = (
                cq.Workplane("XY")
                .center(head_x, 0)
                .box(head_length, head_width, sheet_thickness, centered=(True, True, False))
            )
            overlap = 0.25 * sheet_thickness
            stem_length = header_length - head_length + overlap
            stem_x = (head_length - overlap) / 2
            stem = (
                cq.Workplane("XY")
                .center(stem_x, 0)
                .box(stem_length, stem_width, sheet_thickness, centered=(True, True, False))
            )
            plate = head.union(stem)

            tube_field = header_length - head_length - nose_land
            field_x = (head_length - nose_land) / 2
            nose_x = (header_length - nose_land) / 2
            head_mount_y = 0.34 * head_width
            mount_points = [(head_x, -head_mount_y), (head_x, head_mount_y), (nose_x, 0)]
        """)
        bank_expression = "stem_width"
        center_expression = "0"
        field_center = "field_x"
        dowel_expression = "[(head_x, 0)]"

    elif base == "twin_window_carrier":
        length = dim("carrier_length", rng.uniform(148, 194))
        width = dim("carrier_width", rng.uniform(78, 123))
        bank_width = dim("side_rail_width", rng.uniform(14, 23))
        pad = dim("end_land", rng.uniform(16, 24))
        tie = dim("tie_width", rng.uniform(14, 31))
        dim("corner_crop", rng.uniform(7, 13))
        dim("opening_radius", rng.uniform(4, 8))
        thickness = dim("sheet_thickness", rng.uniform(4.3, 9.7))
        field = (length - 2 * pad - tie) / 2
        add("""
            stock = cq.Workplane("XY").box(
                carrier_length, carrier_width, sheet_thickness, centered=(True, True, False)
            )
            diagonal = (carrier_length + carrier_width) / 2 - corner_crop
            trimming_profile = [
                (diagonal, 0), (0, diagonal), (-diagonal, 0), (0, -diagonal)
            ]
            trimming_block = (
                cq.Workplane("XY", origin=(0, 0, -sheet_thickness))
                .polyline(trimming_profile).close().extrude(3 * sheet_thickness)
            )
            plate = stock.intersect(trimming_block)

            tube_field = (carrier_length - 2 * end_land - tie_width) / 2
            field_offset = (tube_field + tie_width) / 2
            opening_width = carrier_width - 2 * side_rail_width
            opening = (
                cq.Workplane("XY", origin=(0, 0, -sheet_thickness))
                .box(tube_field, opening_width, 3 * sheet_thickness, centered=(True, True, False))
                .edges("|Z").fillet(opening_radius)
            )
            for x in (-field_offset, field_offset):
                plate = plate.cut(opening.translate((x, 0, 0)))

            bank_offset = (carrier_width - side_rail_width) / 2
            mount_x = (carrier_length - end_land) / 2
            mount_y = 0.25 * carrier_width
            mount_points = [
                (x, y) for x in (-mount_x, mount_x) for y in (-mount_y, mount_y)
            ]
        """)
        features.append("cross_ties")
        bank_expression = "side_rail_width"
        center_expression = "bank_offset"
        field_center = "field_offset"
        dowel_expression = "[(0, -0.18 * carrier_width), (0, 0.18 * carrier_width)]"

    else:
        length = dim("channel_length", rng.uniform(139, 194))
        width = dim("channel_width", rng.uniform(60, 114))
        bank_width = dim("spine_width", rng.uniform(17, min(34, width * 0.42)))
        pad = dim("return_length", rng.uniform(18, 33))
        thickness = dim("sheet_thickness", rng.uniform(4, 10))
        field = length - 2 * pad
        side = rng.choice((-1, 1))
        add("""
            end_x = channel_length / 2
            inside_x = end_x - return_length
            edge_y = channel_width / 2
            inside_y = edge_y - spine_width
            profile = [
                (-end_x, -edge_y), (-inside_x, -edge_y),
                (-inside_x, inside_y), (inside_x, inside_y),
                (inside_x, -edge_y), (end_x, -edge_y),
                (end_x, edge_y), (-end_x, edge_y),
            ]
            plate = cq.Workplane("XY").polyline(profile).close().extrude(sheet_thickness)

            tube_field = 2 * inside_x
            mount_x = end_x - return_length / 2
            mount_y = 0.3 * channel_width
            mount_points = [
                (x, y) for x in (-mount_x, mount_x) for y in (-mount_y, mount_y)
            ]
        """)
        if side > 0:
            add("bank_y = (channel_width - spine_width) / 2")
        else:
            add("""
                plate = plate.mirror("XZ")
                bank_y = (spine_width - channel_width) / 2
            """)
        features.append("upper_spine" if side > 0 else "lower_spine")
        bank_expression = "spine_width"
        center_expression = "bank_y"
        field_center = "0"
        dowel_expression = "[(-mount_x, 0), (mount_x, 0)]"

    if treatment.endswith("round"):
        dim("edge_radius", thickness * rng.uniform(0.08, 0.145))
        face = ">Z" if treatment == "upper_edge_round" else "<Z"
        add(f'plate = plate.faces("{face}").edges().fillet(edge_radius)')
    else:
        dim("edge_break", thickness * rng.uniform(0.075, 0.14))
        face = "|Z" if treatment == "double_edge_break" else ">Z"
        add(f'plate = plate.faces("{face}").edges().chamfer(edge_break)')

    if split_field:
        stations = rng.randint(3, 4)
    elif two_banks:
        stations = rng.randint(5, 8)
    else:
        stations = rng.randint(7, 12)

    count("tube_count", stations)
    pitch = field / stations
    add("tube_pitch = tube_field / tube_count")

    if split_field:
        add("""
            tube_centers = [
                (x + (i - (tube_count - 1) / 2) * tube_pitch, y)
                for x in (-field_offset, field_offset)
                for y in (-bank_offset, bank_offset)
                for i in range(tube_count)
            ]
        """)
    elif two_banks:
        x_expression = "(i - (tube_count - 1) / 2) * tube_pitch"
        if field_center != "0":
            x_expression = f"{field_center} + {x_expression}"
        add(f"""
            tube_centers = [
                ({x_expression}, y)
                for y in (-bank_offset, bank_offset)
                for i in range(tube_count)
            ]
        """)
    else:
        x_expression = "(i - (tube_count - 1) / 2) * tube_pitch"
        if field_center != "0":
            x_expression = f"{field_center} + {x_expression}"
        add(f"""
            tube_centers = [
                ({x_expression}, {center_expression}) for i in range(tube_count)
            ]
        """)

    if architecture == "inclined_flat_tubes":
        dim("tube_width", min(pitch * rng.uniform(0.35, 0.49), bank_width * 0.21))
        dim("tube_span", bank_width * rng.uniform(0.49, 0.61))
        lead = rng.choice((-1, 1))
        orientation = "forward" if lead > 0 else "reverse"
        sign = "" if lead > 0 else "-"
        add(f"""
            straight_span = tube_span - tube_width
            tube_lead = {sign}min(0.31 * tube_pitch, 0.48 * straight_span)
            slot_angle = math.degrees(math.atan2(straight_span, tube_lead))
            slot_length = math.hypot(straight_span, tube_lead) + tube_width
            plate = (
                plate.faces(">Z").workplane()
                .pushPoints(tube_centers)
                .slot2D(slot_length, tube_width, slot_angle)
                .cutThruAll()
            )
        """)

    elif architecture == "transverse_flat_tubes":
        dim("tube_width", min(pitch * rng.uniform(0.44, 0.63), bank_width * 0.24))
        dim("tube_span", bank_width * rng.uniform(0.48, 0.64))
        orientation = "transverse"
        add("""
            plate = (
                plate.faces(">Z").workplane()
                .pushPoints(tube_centers)
                .slot2D(tube_span, tube_width, 90)
                .cutThruAll()
            )
        """)

    elif architecture == "paired_round_tubes":
        row_pitch = dim("row_pitch", bank_width * rng.uniform(0.27, 0.34))
        dim("tube_diameter", min(pitch * 0.67, row_pitch * rng.uniform(0.68, 0.84)))
        orientation = "double_row"
        add("""
            tube_points = [
                (x, y + offset)
                for x, y in tube_centers
                for offset in (-row_pitch / 2, row_pitch / 2)
            ]
            plate = (
                plate.faces(">Z").workplane()
                .pushPoints(tube_points)
                .hole(tube_diameter)
            )
        """)

    else:
        seat = min(pitch * rng.uniform(0.63, 0.79), bank_width * 0.55)
        dim("tube_diameter", seat * rng.uniform(0.61, 0.76))
        dim("seat_diameter", seat)
        dim("seat_depth", thickness * rng.uniform(0.23, 0.43))
        orientation = "stepped"
        add("""
            plate = (
                plate.faces(">Z").workplane()
                .pushPoints(tube_centers)
                .cboreHole(tube_diameter, seat_diameter, seat_depth)
            )
        """)

    if locating:
        features.append("locating_dowels")
        dim("dowel_diameter", rng.uniform(2.5, 3.6))
        add(f"""
            dowel_points = {dowel_expression}
            plate = (
                plate.faces(">Z").workplane()
                .pushPoints(dowel_points)
                .hole(dowel_diameter)
            )
        """)

    mount_d = dim("mount_diameter", rng.uniform(4.1, 5.5))
    land_height = 0.0
    if mounting == "clearance_mounts":
        add("""
            plate = (
                plate.faces(">Z").workplane()
                .pushPoints(mount_points)
                .hole(mount_diameter)
            )
        """)
    elif mounting == "countersunk_mounts":
        dim("head_diameter", mount_d * rng.uniform(1.62, 1.83))
        add("""
            plate = (
                plate.faces(">Z").workplane()
                .pushPoints(mount_points)
                .cskHole(mount_diameter, head_diameter, 90)
            )
        """)
    elif mounting == "adjustment_slots":
        dim("adjustment_travel", rng.uniform(2.8, 4.6))
        add("""
            mount_slot_length = mount_diameter + adjustment_travel
            plate = (
                plate.faces(">Z").workplane()
                .pushPoints(mount_points)
                .slot2D(mount_slot_length, mount_diameter, 90)
                .cutThruAll()
            )
        """)
    else:
        dim("land_diameter", mount_d + rng.uniform(3.1, 4.2))
        land_height = dim("land_height", rng.uniform(2.4, 5.4))
        dim("flare_width", rng.uniform(0.7, 1.15))
        add("""
            land_radius = land_diameter / 2
            foot_radius = land_radius + flare_width
            embed_depth = 0.25 * sheet_thickness
            mounting_land = (
                cq.Workplane("XZ", origin=(0, 0, sheet_thickness))
                .moveTo(0, -embed_depth)
                .lineTo(foot_radius, -embed_depth)
                .lineTo(foot_radius, 0)
                .lineTo(land_radius, 0.55 * land_height)
                .lineTo(land_radius, land_height)
                .lineTo(0, land_height)
                .close().revolve(360, (0, 0), (0, 1))
            )
            for x, y in mount_points:
                plate = plate.union(mounting_land.translate((x, y, 0)))

            plate = (
                plate.faces(">Z").workplane()
                .pushPoints(mount_points)
                .hole(mount_diameter)
            )
        """)

    if reinforcement != "plain":
        features.append(reinforcement)
        dim("rib_width", bank_width * rng.uniform(0.065, 0.088))
        height_limit = 0.134 * length - thickness
        if reinforcement == "lower_edge_rails":
            height_limit -= land_height
        dim("rib_height", rng.uniform(2.2, min(8.4, height_limit)))
        add(f"rib_offset = 0.39 * {bank_expression}")

        if split_field:
            add("""
                rib_centers = [
                    (x, y + offset)
                    for x in (-field_offset, field_offset)
                    for y in (-bank_offset, bank_offset)
                    for offset in (-rib_offset, rib_offset)
                ]
            """)
        elif two_banks:
            add(f"""
                rib_centers = [
                    ({field_center}, y + offset)
                    for y in (-bank_offset, bank_offset)
                    for offset in (-rib_offset, rib_offset)
                ]
            """)
        elif center_expression == "0":
            add(f"rib_centers = [({field_center}, -rib_offset), ({field_center}, rib_offset)]")
        else:
            add("rib_centers = [(0, bank_y - rib_offset), (0, bank_y + rib_offset)]")

        if reinforcement == "upper_edge_rails":
            add("""
                rib_overlap = 0.25 * sheet_thickness
                ribs = (
                    cq.Workplane("XY", origin=(0, 0, sheet_thickness - rib_overlap))
                    .pushPoints(rib_centers)
                    .rect(0.94 * tube_field, rib_width)
                    .extrude(rib_height + rib_overlap)
                )
                result = plate.union(ribs)
            """)
        else:
            add("""
                rib_overlap = 0.25 * sheet_thickness
                ribs = (
                    cq.Workplane("XY", origin=(0, 0, -rib_height))
                    .pushPoints(rib_centers)
                    .rect(0.94 * tube_field, rib_width)
                    .extrude(rib_height + rib_overlap)
                )
                result = plate.union(ribs)
            """)
    else:
        add("result = plate")

    imports = "import cadquery as cq"
    if architecture == "inclined_flat_tubes":
        imports += "\nimport math"
    code = "\n\n".join([imports, "\n".join(constants), *sections]) + "\n"
    branch_config = (
        base,
        architecture,
        orientation,
        tuple(sorted(features)),
        treatment,
    )
    return code, dimensions, {"branch_config": branch_config}
