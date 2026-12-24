import random
from textwrap import dedent


GRAMMAR_META = {
    "grammar_id": "g07_nat_thin_slotted_rail_frame",
    "family": "Slotted instrument rail frames and linkage plates",
    "regime": "natural",
    "target_tier": None,
    "target_aspect": "thin",
    "description": "Thin machined instrument frames and motion links with guide openings, recessed fasteners, projecting mounting ears and precision locating features.",
    "layers": {
        "L1_base_topology": [
            "rectangular_bezel",
            "lugged_capsule_rail",
            "waisted_frame",
            "tapered_link",
        ],
        "L2_architecture": [
            "open_bezel",
            "parallel_guides",
            "tandem_windows",
            "ladder_frame",
        ],
        "L3_features": [
            "counterbored_mounts",
            "countersunk_mounts",
            "recessed_guides",
            "dowel_pair",
            "adjustment_slots",
            "blind_locators",
            "cross_web_bore",
            "cross_web_counterbore",
            "single_mounting_ear",
            "opposed_mounting_ears",
            "journal_eye",
            "open_journal_fork",
        ],
        "L4_edge_treatments": [
            "upper_edge_round",
            "upper_edge_break",
            "double_edge_break",
        ],
    },
}


def _fmt(value: float) -> str:
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _block(source: str) -> str:
    return dedent(source).strip()


def sample_variant(rng: random.Random) -> tuple[str, list[str], dict]:
    topology = rng.choice(GRAMMAR_META["layers"]["L1_base_topology"])
    architecture = rng.choice(GRAMMAR_META["layers"]["L2_architecture"])
    mounting = rng.choice(("counterbored_mounts", "countersunk_mounts"))
    edge = rng.choice(GRAMMAR_META["layers"]["L4_edge_treatments"])
    locator = rng.choice(("none", "dowel_pair", "adjustment_slots", "blind_locators"))
    recessed = rng.random() < 0.55

    web_feature = "none"
    if architecture == "tandem_windows":
        web_feature = rng.choice(("none", "cross_web_bore", "cross_web_counterbore"))
    elif architecture == "ladder_frame":
        web_feature = rng.choice(("none", "cross_web_bore"))

    dimensions = {}
    operations = []
    features = [mounting]
    imports = ["import cadquery as cq"]
    auxiliary_cuts = []
    layout_detail = None

    def dim(name: str, value: float) -> float:
        value = round(value, 3)
        dimensions[name] = value
        return value

    thickness = rng.uniform(3.8, 10.4)
    pitch = rng.uniform(108.0, 144.0)

    if topology == "rectangular_bezel":
        half_width = rng.uniform(24.0, 54.0)
        end_land = rng.uniform(10.0, 16.0)
        dim("frame_length", pitch + 2 * end_land)
        dim("frame_width", 2 * half_width)
        dim("plate_thickness", thickness)
        dim("corner_radius", rng.uniform(4.0, 12.0))
        dim("end_land", end_land)

        operations.append(_block('''
            frame = (cq.Workplane("XY")
                     .box(frame_length, frame_width, plate_thickness,
                          centered=(True, True, False))
                     .edges("|Z").fillet(corner_radius))
        '''))

        layout = _block('''
            mount_x = frame_length / 2 - end_land
            mount_y = 0.37 * frame_width
            mounts = [(x, y) for x in (-mount_x, mount_x)
                      for y in (-mount_y, mount_y)]
        ''')

    elif topology == "lugged_capsule_rail":
        half_width = rng.uniform(14.0, 26.0)
        ear_layout = rng.choice(("single_mounting_ear", "opposed_mounting_ears"))
        features.append(ear_layout)

        dim("end_radius", half_width)
        dim("end_pitch", pitch)
        dim("plate_thickness", thickness)
        ear_width = dim("ear_width", rng.uniform(24.0, 0.34 * pitch))
        projection = dim("ear_projection", rng.uniform(22.0, 52.0))
        dim("ear_radius", rng.uniform(3.0, 0.25 * ear_width))

        if ear_layout == "single_mounting_ear":
            station = rng.choice(("drive_end", "central", "free_end"))
            layout_detail = station
            if station == "central":
                dim("ear_offset", rng.uniform(0.04, 0.12) * pitch)
            else:
                dim("ear_offset", rng.uniform(0.22, 0.29) * pitch)
        else:
            dim("ear_offset", rng.uniform(0.14, 0.29) * pitch)

        operations.append(_block('''
            rail_length = end_pitch + 2 * end_radius
            frame = (cq.Workplane("XY")
                     .slot2D(rail_length, 2 * end_radius)
                     .extrude(plate_thickness))

            ear_overlap = 0.6 * end_radius
            ear_length = ear_projection + ear_overlap
            ear_y = end_radius + (ear_projection - ear_overlap) / 2
            ear = (cq.Workplane("XY")
                   .rect(ear_width, ear_length)
                   .extrude(plate_thickness)
                   .edges("|Z").fillet(ear_radius))
        '''))

        if ear_layout == "single_mounting_ear":
            if station == "drive_end":
                operations.append(_block('''
                    ear_x = -ear_offset
                    frame = frame.union(ear.translate((ear_x, ear_y, 0)))
                '''))
            else:
                operations.append(_block('''
                    ear_x = ear_offset
                    frame = frame.union(ear.translate((ear_x, ear_y, 0)))
                '''))
        else:
            operations.append(_block('''
                ear_centers = [(-ear_offset, ear_y), (ear_offset, -ear_y)]
                for x, y in ear_centers:
                    frame = frame.union(ear.translate((x, y, 0)))
            '''))

        layout = _block('''
            mount_x = end_pitch / 2
            mount_y = 0.55 * end_radius
            mounts = [(x, y) for x in (-mount_x, mount_x)
                      for y in (-mount_y, mount_y)]
        ''')

        dim("ear_slot_length", rng.uniform(0.48, 0.68) * projection)
        dim("ear_slot_width", rng.uniform(4.6, min(8.8, 0.32 * ear_width)))

        if ear_layout == "single_mounting_ear":
            auxiliary_cuts.append(_block('''
                slot_y = end_radius + ear_projection / 2
                frame = (frame.faces(">Z").workplane()
                         .center(ear_x, slot_y)
                         .slot2D(ear_slot_length, ear_slot_width, 90)
                         .cutThruAll())
            '''))
        else:
            auxiliary_cuts.append(_block('''
                slot_y = end_radius + ear_projection / 2
                ear_slots = [(-ear_offset, slot_y), (ear_offset, -slot_y)]
                frame = (frame.faces(">Z").workplane()
                         .pushPoints(ear_slots)
                         .slot2D(ear_slot_length, ear_slot_width, 90)
                         .cutThruAll())
            '''))

    elif topology == "waisted_frame":
        half_width = rng.uniform(12.0, 23.0)
        shoulder = rng.uniform(18.0, 39.0)
        end_land = rng.uniform(10.0, 21.0)

        dim("pad_pitch", pitch)
        dim("pad_width", 2 * (half_width + shoulder))
        dim("web_width", 2 * half_width)
        dim("pad_length", 2 * end_land)
        dim("plate_thickness", thickness)
        dim("shoulder_radius", rng.uniform(2.0, 4.3))

        operations.append(_block('''
            outer_x = (pad_pitch + pad_length) / 2
            shoulder_x = (pad_pitch - pad_length) / 2
            pad_y = pad_width / 2
            web_y = web_width / 2
            outline = [(-outer_x, -pad_y), (-shoulder_x, -pad_y),
                       (-shoulder_x, -web_y), (shoulder_x, -web_y),
                       (shoulder_x, -pad_y), (outer_x, -pad_y),
                       (outer_x, pad_y), (shoulder_x, pad_y),
                       (shoulder_x, web_y), (-shoulder_x, web_y),
                       (-shoulder_x, pad_y), (-outer_x, pad_y)]
            frame = (cq.Workplane("XY").polyline(outline).close()
                     .extrude(plate_thickness)
                     .edges("|Z").fillet(shoulder_radius))
        '''))

        layout = _block('''
            mount_x = pad_pitch / 2
            mount_y = 0.75 * pad_y
            mounts = [(x, y) for x in (-mount_x, mount_x)
                      for y in (-mount_y, mount_y)]
        ''')

    else:
        half_width = rng.uniform(15.0, 21.0)
        head_radius = rng.uniform(35.0, 55.0)
        journal = rng.choice(("journal_eye", "open_journal_fork"))
        features.append(journal)
        alignment = rng.choice(("upper_offset", "inline", "lower_offset"))
        layout_detail = alignment

        dim("head_radius", head_radius)
        dim("tail_radius", half_width)
        dim("pivot_pitch", pitch)
        dim("plate_thickness", thickness)
        imports.append("import math")

        if alignment == "inline":
            operations.append(_block('''
                pivot_x = pivot_pitch / 2
                slope_sine = (head_radius - tail_radius) / pivot_pitch
                slope_cosine = math.sqrt(1 - slope_sine ** 2)
                head_x = -pivot_x + head_radius * slope_sine
                head_y = head_radius * slope_cosine
                tail_x = pivot_x + tail_radius * slope_sine
                tail_y = tail_radius * slope_cosine
                frame = (cq.Workplane("XY")
                         .moveTo(head_x, head_y)
                         .threePointArc((-pivot_x - head_radius, 0), (head_x, -head_y))
                         .lineTo(tail_x, -tail_y)
                         .threePointArc((pivot_x + tail_radius, 0), (tail_x, tail_y))
                         .close().extrude(plate_thickness))
            '''))
            layout = _block('''
                mount_x = pivot_x
                head_row = 0.72 * head_radius
                tail_row = 0.56 * tail_radius
                mounts = [(-mount_x, -head_row), (-mount_x, head_row),
                          (mount_x, -tail_row), (mount_x, tail_row)]
            ''')
            journal_y = "0"
        else:
            dim("head_offset", rng.uniform(0.58, 0.92) * (head_radius - half_width))
            if alignment == "upper_offset":
                operations.append("head_center_y = head_offset")
            else:
                operations.append("head_center_y = -head_offset")

            operations.append(_block('''
                pivot_x = pivot_pitch / 2
                center_distance = math.hypot(pivot_pitch, head_center_y)
                axis_angle = math.atan2(-head_center_y, pivot_pitch)
                tangent_angle = math.acos((head_radius - tail_radius) / center_distance)
                upper_angle = axis_angle + tangent_angle
                lower_angle = axis_angle - tangent_angle

                head_top = (-pivot_x + head_radius * math.cos(upper_angle),
                            head_center_y + head_radius * math.sin(upper_angle))
                head_bottom = (-pivot_x + head_radius * math.cos(lower_angle),
                               head_center_y + head_radius * math.sin(lower_angle))
                tail_top = (pivot_x + tail_radius * math.cos(upper_angle),
                            tail_radius * math.sin(upper_angle))
                tail_bottom = (pivot_x + tail_radius * math.cos(lower_angle),
                               tail_radius * math.sin(lower_angle))

                frame = (cq.Workplane("XY")
                         .moveTo(*head_top)
                         .threePointArc((-pivot_x - head_radius, head_center_y), head_bottom)
                         .lineTo(*tail_bottom)
                         .threePointArc((pivot_x + tail_radius, 0), tail_top)
                         .close().extrude(plate_thickness))
            '''))

            layout = _block('''
                mount_x = pivot_x
                head_row = 0.72 * head_radius
                tail_row = 0.56 * tail_radius
                mounts = [(-mount_x, head_center_y - head_row),
                          (-mount_x, head_center_y + head_row),
                          (mount_x, -tail_row), (mount_x, tail_row)]
            ''')
            journal_y = "head_center_y"

        if journal == "journal_eye":
            dim("journal_diameter", rng.uniform(0.74, 0.96) * head_radius)
            dim("journal_offset", rng.uniform(0.28, 0.36) * head_radius)
            auxiliary_cuts.append(_block(f'''
                journal_x = -mount_x - journal_offset
                frame = (frame.faces(">Z").workplane()
                         .center(journal_x, {journal_y})
                         .hole(journal_diameter))
            '''))
        else:
            dim("fork_width", rng.uniform(0.68, 0.92) * head_radius)
            dim("fork_setback", rng.uniform(0.16, 0.25) * head_radius)
            auxiliary_cuts.append(_block(f'''
                fork_root_x = -mount_x - fork_setback
                fork_length = 1.35 * head_radius + fork_width / 2
                fork_x = fork_root_x - (fork_length - fork_width) / 2
                frame = (frame.faces(">Z").workplane()
                         .center(fork_x, {journal_y})
                         .slot2D(fork_length, fork_width)
                         .cutThruAll())
            '''))

    if edge == "upper_edge_round":
        dim("edge_radius", rng.uniform(0.32, min(0.85, 0.16 * thickness)))
        operations.append('frame = frame.faces(">Z").edges().fillet(edge_radius)')
    elif edge == "upper_edge_break":
        dim("edge_break", rng.uniform(0.28, min(0.8, 0.15 * thickness)))
        operations.append('frame = frame.faces(">Z").edges().chamfer(edge_break)')
    else:
        dim("edge_break", rng.uniform(0.25, min(0.65, 0.13 * thickness)))
        operations.append('frame = frame.faces(">Z or <Z").edges().chamfer(edge_break)')

    operations.append(layout)

    if topology == "rectangular_bezel":
        inset = dim("window_inset", rng.uniform(9.5, 14.0))
    elif topology == "tapered_link":
        inset = dim("window_inset", rng.uniform(16.5, 21.5))
    else:
        inset = dim("window_inset", rng.uniform(11.5, 17.5))

    clear_span = pitch - 2 * inset

    if recessed:
        features.append("recessed_guides")
        dim("seat_margin", rng.uniform(0.85, min(1.65, 0.105 * half_width)))
        dim("seat_depth", rng.uniform(0.16, 0.32) * thickness)

    if architecture == "open_bezel":
        if topology == "rectangular_bezel":
            opening_width = rng.uniform(1.38, 1.68) * half_width
        elif topology == "waisted_frame":
            opening_width = rng.uniform(0.80, 1.25) * half_width
        else:
            opening_width = rng.uniform(0.96, 1.42) * half_width

        dim("opening_width", opening_width)
        dim("opening_radius", rng.uniform(2.5, min(9.0, 0.24 * opening_width)))

        operations.append(_block('''
            opening_length = 2 * (mount_x - window_inset)
            overrun = 0.2 * plate_thickness
            window = (cq.Workplane("XY", origin=(0, 0, -overrun))
                      .rect(opening_length, opening_width)
                      .extrude(plate_thickness + 2 * overrun)
                      .edges("|Z").fillet(opening_radius))
            frame = frame.cut(window)
        '''))

        if recessed:
            operations.append(_block('''
                seat = (cq.Workplane("XY", origin=(0, 0, plate_thickness - seat_depth))
                        .rect(opening_length + 2 * seat_margin,
                              opening_width + 2 * seat_margin)
                        .extrude(seat_depth + overrun)
                        .edges("|Z").fillet(opening_radius + seat_margin))
                frame = frame.cut(seat)
            '''))

    elif architecture == "parallel_guides":
        if topology == "rectangular_bezel":
            guide_width = rng.uniform(0.43, 0.65) * half_width
            guide_pitch = rng.uniform(0.95, 1.06) * half_width
        else:
            guide_width = rng.uniform(0.29, 0.44) * half_width
            guide_pitch = rng.uniform(0.82, 0.96) * half_width

        dim("guide_width", guide_width)
        dim("guide_pitch", guide_pitch)

        operations.append(_block('''
            guide_length = 2 * (mount_x - window_inset)
            guide_centers = [(0, -guide_pitch / 2), (0, guide_pitch / 2)]
            frame = (frame.faces(">Z").workplane()
                     .pushPoints(guide_centers)
                     .slot2D(guide_length, guide_width).cutThruAll())
        '''))

        if recessed:
            operations.append(_block('''
                frame = (frame.faces(">Z").workplane()
                         .pushPoints(guide_centers)
                         .slot2D(guide_length + 2 * seat_margin,
                                 guide_width + 2 * seat_margin)
                         .cutBlind(-seat_depth))
            '''))

    elif architecture == "tandem_windows":
        bridge = dim("bridge_width", rng.uniform(14.0, 22.0))
        window_length = (clear_span - bridge) / 2

        if topology == "rectangular_bezel":
            dim("window_width", rng.uniform(1.25, 1.65) * half_width)
            dim("window_radius", rng.uniform(3.0, min(7.5, 0.22 * window_length)))

            operations.append(_block('''
                window_length = mount_x - window_inset - bridge_width / 2
                window_x = (bridge_width + window_length) / 2
                overrun = 0.2 * plate_thickness
                window = (cq.Workplane("XY", origin=(0, 0, -overrun))
                          .rect(window_length, window_width)
                          .extrude(plate_thickness + 2 * overrun)
                          .edges("|Z").fillet(window_radius))
                for x in (-window_x, window_x):
                    frame = frame.cut(window.translate((x, 0, 0)))
            '''))

            if recessed:
                operations.append(_block('''
                    seat = (cq.Workplane("XY", origin=(0, 0, plate_thickness - seat_depth))
                            .rect(window_length + 2 * seat_margin,
                                  window_width + 2 * seat_margin)
                            .extrude(seat_depth + overrun)
                            .edges("|Z").fillet(window_radius + seat_margin))
                    for x in (-window_x, window_x):
                        frame = frame.cut(seat.translate((x, 0, 0)))
                '''))
        else:
            dim("window_width", min(rng.uniform(0.68, 1.30) * half_width,
                                    0.72 * window_length))

            operations.append(_block('''
                window_length = mount_x - window_inset - bridge_width / 2
                window_x = (bridge_width + window_length) / 2
                window_centers = [(-window_x, 0), (window_x, 0)]
                frame = (frame.faces(">Z").workplane()
                         .pushPoints(window_centers)
                         .slot2D(window_length, window_width).cutThruAll())
            '''))

            if recessed:
                operations.append(_block('''
                    frame = (frame.faces(">Z").workplane()
                             .pushPoints(window_centers)
                             .slot2D(window_length + 2 * seat_margin,
                                     window_width + 2 * seat_margin)
                             .cutBlind(-seat_depth))
                '''))

    else:
        if topology == "rectangular_bezel":
            bay_count = rng.choice((3, 4, 5))
            rib_width = dim("rib_width", rng.uniform(7.8, 10.3))
            bay_width = rng.uniform(1.32, 1.65) * half_width
        else:
            bay_count = 3
            rib_width = dim("rib_width", rng.uniform(9.0, 12.0))
            bay_width = rng.uniform(0.85, 1.32) * half_width

        bay_length = (clear_span - (bay_count - 1) * rib_width) / bay_count
        dim("bay_width", bay_width)
        dim("bay_radius", rng.uniform(1.4, min(3.8, 0.23 * bay_length)))

        operations.append(_block(f'''
            bay_count = {bay_count}
            bay_length = (2 * (mount_x - window_inset) - (bay_count - 1) * rib_width) / bay_count
            bay_pitch = bay_length + rib_width
            bay_positions = [(i - (bay_count - 1) / 2) * bay_pitch for i in range(bay_count)]
            overrun = 0.2 * plate_thickness
            bay_tool = (cq.Workplane("XY", origin=(0, 0, -overrun))
                        .rect(bay_length, bay_width)
                        .extrude(plate_thickness + 2 * overrun)
                        .edges("|Z").fillet(bay_radius))
            for x in bay_positions:
                frame = frame.cut(bay_tool.translate((x, 0, 0)))
        '''))

        if recessed:
            operations.append(_block('''
                seat_tool = (cq.Workplane("XY", origin=(0, 0, plate_thickness - seat_depth))
                             .rect(bay_length + 2 * seat_margin,
                                   bay_width + 2 * seat_margin)
                             .extrude(seat_depth + overrun)
                             .edges("|Z").fillet(bay_radius + seat_margin))
                for x in bay_positions:
                    frame = frame.cut(seat_tool.translate((x, 0, 0)))
            '''))

    bore_d = dim("mount_diameter", rng.uniform(3.2, 4.25))

    if mounting == "counterbored_mounts":
        dim("counterbore_diameter", rng.uniform(1.55, 1.75) * bore_d)
        dim("counterbore_depth", rng.uniform(0.32, 0.54) * thickness)

        operations.append(_block('''
            frame = (frame.faces(">Z").workplane()
                     .pushPoints(mounts)
                     .cboreHole(mount_diameter, counterbore_diameter,
                                counterbore_depth))
        '''))
    else:
        dim("head_diameter", rng.uniform(1.65, 1.82) * bore_d)

        operations.append(_block('''
            frame = (frame.faces(">Z").workplane()
                     .pushPoints(mounts)
                     .cskHole(mount_diameter, head_diameter, 90))
        '''))

    if locator != "none":
        features.append(locator)

        if topology == "tapered_link":
            operations.append("locator_points = [(mount_x, 0)]")
        else:
            operations.append("locator_points = [(-mount_x, 0), (mount_x, 0)]")

        if locator == "dowel_pair":
            dim("dowel_diameter", rng.uniform(2.8, 4.8))

            operations.append(_block('''
                frame = (frame.faces(">Z").workplane()
                         .pushPoints(locator_points).hole(dowel_diameter))
            '''))
        elif locator == "adjustment_slots":
            dim("adjustment_length", rng.uniform(7.5, 11.8))
            dim("adjustment_width", rng.uniform(3.0, 4.5))

            operations.append(_block('''
                frame = (frame.faces(">Z").workplane()
                         .pushPoints(locator_points)
                         .slot2D(adjustment_length, adjustment_width)
                         .cutThruAll())
            '''))
        else:
            dim("locator_diameter", rng.uniform(3.0, 4.8))
            dim("locator_depth", rng.uniform(0.42, 0.68) * thickness)

            operations.append(_block('''
                frame = (frame.faces("<Z").workplane()
                         .pushPoints(locator_points)
                         .hole(locator_diameter, locator_depth))
            '''))

    if web_feature != "none":
        features.append(web_feature)

        if architecture == "tandem_windows":
            dim("pivot_diameter", rng.uniform(3.6, 5.4))

            if web_feature == "cross_web_counterbore":
                dim("pivot_seat_diameter", rng.uniform(7.0, 8.4))
                dim("pivot_seat_depth", rng.uniform(0.24, 0.44) * thickness)

                operations.append(_block('''
                    frame = (frame.faces(">Z").workplane()
                             .cboreHole(pivot_diameter, pivot_seat_diameter,
                                        pivot_seat_depth))
                '''))
            else:
                operations.append('frame = frame.faces(">Z").workplane().hole(pivot_diameter)')
        else:
            dim("rib_bore_diameter", rng.uniform(2.2, 3.2))

            operations.append(_block('''
                rib_centers = [((i - (bay_count - 2) / 2) * bay_pitch, 0)
                               for i in range(bay_count - 1)]
                frame = (frame.faces(">Z").workplane()
                         .pushPoints(rib_centers).hole(rib_bore_diameter))
            '''))

    operations.extend(auxiliary_cuts)

    assignments = "\n".join(
        f"{name} = {_fmt(value)}" for name, value in dimensions.items()
    )
    code = "\n\n".join([
        "\n".join(imports),
        assignments,
        *operations,
        "result = frame",
    ]) + "\n"

    architecture_detail = bay_count if architecture == "ladder_frame" else None
    branch = (
        topology,
        layout_detail,
        architecture,
        architecture_detail,
        tuple(sorted(features)),
        edge,
    )
    return code, list(dimensions), {"branch_config": branch}
