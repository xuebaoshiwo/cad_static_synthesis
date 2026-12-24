from textwrap import dedent


GRAMMAR_META = {
    "grammar_id": "g16_hard_t05_shell_cavity_housing",
    "family": "Panel switch and instrument housings",
    "regime": "hard_tier",
    "target_tier": "05_shell_cavity_housing",
    "target_aspect": None,
    "description": (
        "Thin-walled open switch housings with alternative enclosure profiles, "
        "panel or chassis mounting provisions, cable entries, ventilation and molded reinforcement."
    ),
    "layers": {
        "L1_base_topology": [
            "rounded_rectangular_cup",
            "clipped_corner_cup",
            "racetrack_cup",
            "round_nose_cup",
        ],
        "L2_architecture": [
            "upper_panel_ears",
            "lower_end_lugs",
            "lateral_mounting_feet",
            "twin_chassis_rails",
        ],
        "L3_features": [
            "vertical_vent_bank",
            "horizontal_louvers",
            "paired_connector_windows",
            "cable_gland",
            "stepped_cable_gland",
            "tapered_side_ribs",
            "shouldered_retaining_ribs",
            "rear_socket",
            "rear_terminal_pair",
            "pcb_standoffs",
            "floor_drain_slots",
            "round_mounting_holes",
            "slotted_mounting_holes",
        ],
        "L4_edge_treatments": [
            "radiused_mounts",
            "chamfered_mounts",
            "rounded_gland_lip",
            "chamfered_gland_lip",
        ],
    },
}


def _fmt(value):
    return f"{value:.2f}".rstrip("0").rstrip(".")


def sample_variant(rng) -> tuple[str, list[str], dict]:
    base = rng.choice(GRAMMAR_META["layers"]["L1_base_topology"])
    architecture = rng.choice(GRAMMAR_META["layers"]["L2_architecture"])
    ventilation = rng.choice(
        (
            "vertical_vent_bank",
            "horizontal_louvers",
            "paired_connector_windows",
        )
    )
    rib_style = rng.choice(
        ("tapered_side_ribs", "shouldered_retaining_ribs")
    )
    gland_style = rng.choice(("cable_gland", "stepped_cable_gland"))
    rear_entry = rng.choice(
        ("rear_socket", "rear_terminal_pair", "closed_rear")
    )
    pcb_posts = rng.random() < 0.72
    floor_drains = rng.random() < 0.52
    slotted_mounts = rng.random() < 0.55
    mount_finish = rng.choice(("radiused_mounts", "chamfered_mounts"))
    gland_finish = rng.choice(("rounded_gland_lip", "chamfered_gland_lip"))

    dimensions = {}
    sections = []

    def dimension(name, value):
        dimensions[name] = float(_fmt(value))

    def emit(source):
        sections.append(dedent(source).strip())

    width = rng.uniform(46.0, 76.0)
    height = width * rng.uniform(0.65, 1.24)
    wall = width * rng.uniform(0.035, 0.050)

    needs_rear_datum = (
        architecture != "lateral_mounting_feet"
        or rear_entry != "closed_rear"
    )

    if base == "rounded_rectangular_cup":
        dimension("case_length", width * rng.uniform(1.40, 2.24))
        dimension("case_width", width)
        dimension("case_depth", height)
        dimension("corner_radius", width * rng.uniform(0.105, 0.195))
        dimension("wall_t", wall)
        emit(
            """
            blank = (
                cq.Workplane("XY")
                .rect(case_length, case_width)
                .extrude(case_depth)
                .edges("|Z").fillet(corner_radius)
            )
            housing = blank.faces(">Z").shell(-wall_t)

            nose_x = case_length / 2
            side_y = case_width / 2
            """
        )
        if needs_rear_datum:
            emit("rear_x = -nose_x")

    elif base == "clipped_corner_cup":
        dimension("body_span", width * rng.uniform(1.48, 2.20))
        dimension("body_width", width)
        dimension("corner_cut", width * rng.uniform(0.145, 0.225))
        dimension("case_depth", height)
        dimension("wall_t", wall)
        emit(
            """
            rear_x = -body_span / 2
            nose_x = body_span / 2
            side_y = body_width / 2
            outline = [
                (rear_x + corner_cut, -side_y),
                (nose_x - corner_cut, -side_y),
                (nose_x, -side_y + corner_cut),
                (nose_x, side_y - corner_cut),
                (nose_x - corner_cut, side_y),
                (rear_x + corner_cut, side_y),
                (rear_x, side_y - corner_cut),
                (rear_x, -side_y + corner_cut),
            ]
            housing = (
                cq.Workplane("XY")
                .polyline(outline).close()
                .extrude(case_depth)
                .faces(">Z").shell(-wall_t)
            )
            """
        )

    elif base == "racetrack_cup":
        dimension("end_diameter", width)
        dimension("straight_run", width * rng.uniform(0.94, 1.62))
        dimension("case_depth", height)
        dimension("wall_t", wall)
        emit(
            """
            overall_length = straight_run + end_diameter
            housing = (
                cq.Workplane("XY")
                .slot2D(overall_length, end_diameter)
                .extrude(case_depth)
                .faces(">Z").shell(-wall_t)
            )

            nose_x = overall_length / 2
            side_y = end_diameter / 2
            """
        )
        if needs_rear_datum:
            emit("rear_x = -nose_x")

    else:
        dimension("nose_radius", width / 2)
        dimension("barrel_length", width * rng.uniform(1.04, 1.83))
        dimension("case_depth", height)
        dimension("wall_t", wall)
        emit(
            """
            rear_x = -barrel_length / 2
            tangent_x = barrel_length / 2
            nose_x = tangent_x + nose_radius
            side_y = nose_radius

            housing = (
                cq.Workplane("XY")
                .moveTo(rear_x, -nose_radius)
                .lineTo(tangent_x, -nose_radius)
                .threePointArc((nose_x, 0), (tangent_x, nose_radius))
                .lineTo(rear_x, nose_radius)
                .close()
                .extrude(case_depth)
                .faces(">Z").shell(-wall_t)
            )
            """
        )

    emit(
        """
        overlap = 0.35 * wall_t
        cut_margin = 0.6 * wall_t
        """
    )

    mount_method = "fillet" if mount_finish == "radiused_mounts" else "chamfer"

    if architecture in ("upper_panel_ears", "lower_end_lugs"):
        dimension("ear_projection", width * rng.uniform(0.245, 0.325))
        dimension("ear_width", width * rng.uniform(0.315, 0.395))
        dimension("ear_thickness", width * rng.uniform(0.073, 0.095))
        dimension("mount_diameter", width * rng.uniform(0.068, 0.087))
        dimension("mount_edge", width * rng.uniform(0.011, 0.016))

        if slotted_mounts:
            dimension("mount_slot_length", width * rng.uniform(0.155, 0.207))

        if architecture == "upper_panel_ears":
            emit(
                """
                ear_z = case_depth - ear_thickness
                ear_root = 2 * wall_t
                """
            )
        else:
            emit(
                """
                ear_z = wall_t / 3
                ear_root = 2 * wall_t
                """
            )

        emit(
            f"""
            ear_length = ear_projection + ear_root
            ear_center = (ear_projection - ear_root) / 2
            ear = (
                cq.Workplane("XY", origin=(0, 0, ear_z))
                .center(ear_center, 0)
                .rect(ear_length, ear_width)
                .extrude(ear_thickness)
                .edges("|Z").{mount_method}(mount_edge)
            )
            """
        )

        if slotted_mounts:
            emit(
                """
                fastener_cut = (
                    cq.Workplane("XY", origin=(0, 0, ear_z - cut_margin))
                    .center(ear_projection / 2, 0)
                    .slot2D(mount_slot_length, mount_diameter, 90)
                    .extrude(ear_thickness + 2 * cut_margin)
                )
                ear = ear.cut(fastener_cut)
                """
            )
        else:
            emit(
                """
                fastener_cut = (
                    cq.Workplane("XY", origin=(0, 0, ear_z - cut_margin))
                    .center(ear_projection / 2, 0)
                    .circle(mount_diameter / 2)
                    .extrude(ear_thickness + 2 * cut_margin)
                )
                ear = ear.cut(fastener_cut)
                """
            )

        emit(
            """
            housing = housing.union(ear.translate((nose_x, 0, 0)))
            housing = housing.union(ear.mirror("YZ").translate((rear_x, 0, 0)))
            """
        )

    elif architecture == "lateral_mounting_feet":
        dimension("foot_width", width * rng.uniform(0.35, 0.44))
        dimension("foot_reach", width * rng.uniform(0.245, 0.335))
        dimension("foot_thickness", width * rng.uniform(0.073, 0.095))
        dimension("mount_diameter", width * rng.uniform(0.069, 0.089))
        dimension("mount_edge", width * rng.uniform(0.011, 0.016))

        if slotted_mounts:
            dimension("mount_slot_length", width * rng.uniform(0.17, 0.235))

        emit(
            f"""
            foot_depth = foot_reach + wall_t
            foot_y = side_y + (foot_reach - wall_t) / 2
            bolt_y = side_y + foot_reach / 2
            foot = (
                cq.Workplane("XY")
                .center(0, foot_y)
                .rect(foot_width, foot_depth)
                .extrude(foot_thickness)
                .edges("|Z").{mount_method}(mount_edge)
            )
            """
        )

        if slotted_mounts:
            emit(
                """
                mounting_cut = (
                    cq.Workplane("XY", origin=(0, 0, -cut_margin))
                    .center(0, bolt_y)
                    .slot2D(mount_slot_length, mount_diameter)
                    .extrude(foot_thickness + 2 * cut_margin)
                )
                """
            )
        else:
            emit(
                """
                mounting_cut = (
                    cq.Workplane("XY", origin=(0, 0, -cut_margin))
                    .center(0, bolt_y)
                    .circle(mount_diameter / 2)
                    .extrude(foot_thickness + 2 * cut_margin)
                )
                """
            )

        emit(
            """
            foot = foot.cut(mounting_cut)
            housing = housing.union(foot).union(foot.mirror("XZ"))
            """
        )

    else:
        dimension("rail_overhang", width * rng.uniform(0.245, 0.34))
        dimension("rail_width", width * rng.uniform(0.155, 0.205))
        dimension("rail_pitch", width * rng.uniform(0.49, 0.64))
        dimension("rail_height", width * rng.uniform(0.078, 0.108))
        dimension("mount_diameter", width * rng.uniform(0.063, 0.08))
        dimension("mount_edge", width * rng.uniform(0.011, 0.017))

        if slotted_mounts:
            dimension("mount_slot_length", width * rng.uniform(0.135, 0.175))

        emit(
            f"""
            rail_length = nose_x - rear_x + 2 * rail_overhang
            rail_center = (nose_x + rear_x) / 2
            rail_bottom = overlap - rail_height
            rail = (
                cq.Workplane("XY", origin=(0, 0, rail_bottom))
                .center(rail_center, 0)
                .rect(rail_length, rail_width)
                .extrude(rail_height)
                .edges("|Z").{mount_method}(mount_edge)
            )
            bolt_centers = [
                (rear_x - rail_overhang / 2, 0),
                (nose_x + rail_overhang / 2, 0),
            ]
            """
        )

        if slotted_mounts:
            emit(
                """
                rail_cuts = (
                    cq.Workplane("XY", origin=(0, 0, rail_bottom - cut_margin))
                    .pushPoints(bolt_centers)
                    .slot2D(mount_slot_length, mount_diameter)
                    .extrude(rail_height + 2 * cut_margin)
                )
                """
            )
        else:
            emit(
                """
                rail_cuts = (
                    cq.Workplane("XY", origin=(0, 0, rail_bottom - cut_margin))
                    .pushPoints(bolt_centers)
                    .circle(mount_diameter / 2)
                    .extrude(rail_height + 2 * cut_margin)
                )
                """
            )

        emit(
            """
            rail = rail.cut(rail_cuts)
            for y in (-rail_pitch / 2, rail_pitch / 2):
                housing = housing.union(rail.translate((0, y, 0)))
            """
        )

    dimension("gland_od", width * rng.uniform(0.325, 0.39))
    dimension("cable_bore", width * rng.uniform(0.185, 0.235))
    dimension("gland_projection", width * rng.uniform(0.125, 0.235))
    dimension("gland_edge", width * rng.uniform(0.006, 0.009))

    gland_method = (
        "fillet" if gland_finish == "rounded_gland_lip" else "chamfer"
    )

    if gland_style == "stepped_cable_gland":
        dimension("gland_flange_od", width * rng.uniform(0.425, 0.485))
        dimension("gland_flange_depth", width * rng.uniform(0.045, 0.075))
        emit(
            f"""
            entry_z = case_depth / 2
            gland_root = nose_x - 2.5 * wall_t
            flange_end = nose_x + gland_flange_depth
            gland_flange = (
                cq.Workplane("YZ", origin=(gland_root, 0, entry_z))
                .circle(gland_flange_od / 2)
                .extrude(flange_end - gland_root)
            )
            gland_neck = (
                cq.Workplane("YZ", origin=(flange_end - overlap, 0, entry_z))
                .circle(gland_od / 2)
                .extrude(gland_projection + overlap)
                .faces(">X").edges().{gland_method}(gland_edge)
            )
            housing = housing.union(gland_flange).union(gland_neck)
            gland_tip = flange_end + gland_projection
            """
        )
    else:
        emit(
            f"""
            entry_z = case_depth / 2
            gland_root = nose_x - 2.5 * wall_t
            gland_tip = nose_x + gland_projection
            gland = (
                cq.Workplane("YZ", origin=(gland_root, 0, entry_z))
                .circle(gland_od / 2)
                .extrude(gland_tip - gland_root)
                .faces(">X").edges().{gland_method}(gland_edge)
            )
            housing = housing.union(gland)
            """
        )

    emit(
        """
        cable_cut = (
            cq.Workplane("YZ", origin=(gland_root - cut_margin, 0, entry_z))
            .circle(cable_bore / 2)
            .extrude(gland_tip - gland_root + 2 * cut_margin)
        )
        housing = housing.cut(cable_cut)
        """
    )

    if ventilation == "vertical_vent_bank":
        vent_count = rng.choice((3, 4, 5))
        dimension("vent_height", height * rng.uniform(0.28, 0.445))
        dimension("vent_width", width * rng.uniform(0.038, 0.052))
        dimension("vent_pitch", width * rng.uniform(0.079, 0.098))
        emit(
            f"""
            vent_centers = [
                ((i - ({vent_count} - 1) / 2) * vent_pitch, case_depth * 0.54)
                for i in range({vent_count})
            ]
            vent_cuts = (
                cq.Workplane("XZ", origin=(0, side_y + cut_margin, 0))
                .pushPoints(vent_centers)
                .slot2D(vent_height, vent_width, 90)
                .extrude(2 * (side_y + cut_margin))
            )
            housing = housing.cut(vent_cuts)
            """
        )

    elif ventilation == "horizontal_louvers":
        vent_count = rng.choice((3, 4))
        dimension("louver_length", width * rng.uniform(0.305, 0.45))
        dimension("louver_width", height * rng.uniform(0.042, 0.064))
        dimension("louver_pitch", height * rng.uniform(0.103, 0.133))
        emit(
            f"""
            louver_centers = [
                (0, case_depth * 0.54 + (i - ({vent_count} - 1) / 2) * louver_pitch)
                for i in range({vent_count})
            ]
            louver_cuts = (
                cq.Workplane("XZ", origin=(0, side_y + cut_margin, 0))
                .pushPoints(louver_centers)
                .slot2D(louver_length, louver_width)
                .extrude(2 * (side_y + cut_margin))
            )
            housing = housing.cut(louver_cuts)
            """
        )

    else:
        vent_count = 2
        dimension("window_width", width * rng.uniform(0.135, 0.175))
        dimension("window_height", height * rng.uniform(0.245, 0.385))
        dimension("window_pitch", width * rng.uniform(0.225, 0.265))
        dimension("window_radius", width * rng.uniform(0.018, 0.029))
        emit(
            """
            window_cut = (
                cq.Workplane("XZ", origin=(0, side_y + cut_margin, case_depth * 0.54))
                .rect(window_width, window_height)
                .extrude(2 * (side_y + cut_margin))
                .edges("|Y").fillet(window_radius)
            )
            for x in (-window_pitch / 2, window_pitch / 2):
                housing = housing.cut(window_cut.translate((x, 0, 0)))
            """
        )

    dimension("rib_pitch", width * rng.uniform(0.625, 0.735))
    dimension("rib_thickness", width * rng.uniform(0.043, 0.067))
    dimension("rib_reach", width * rng.uniform(0.073, 0.135))

    if rib_style == "tapered_side_ribs":
        dimension("rib_height", height * rng.uniform(0.42, 0.69))
        emit(
            """
            rib_base = case_depth * 0.13
            rib_top = rib_base + rib_height
            rib_outline = [
                (side_y - overlap, rib_base),
                (side_y + rib_reach, rib_base),
                (side_y + rib_reach, rib_base + rib_height * 0.18),
                (side_y, rib_top),
                (side_y - overlap, rib_top),
            ]
            rib = (
                cq.Workplane("YZ", origin=(-rib_thickness / 2, 0, 0))
                .polyline(rib_outline).close()
                .extrude(rib_thickness)
            )
            """
        )
    else:
        dimension("catch_height", height * rng.uniform(0.405, 0.62))
        dimension("catch_land", height * rng.uniform(0.045, 0.075))
        emit(
            """
            catch_top = case_depth * 0.88
            catch_bottom = catch_top - catch_height
            catch_outline = [
                (side_y - overlap, catch_bottom),
                (side_y, catch_bottom),
                (side_y + rib_reach, catch_top - catch_land),
                (side_y + rib_reach, catch_top),
                (side_y + rib_reach * 0.32, catch_top),
                (side_y + rib_reach * 0.32, catch_top - catch_land * 0.55),
                (side_y - overlap, catch_top - catch_land * 0.55),
            ]
            rib = (
                cq.Workplane("YZ", origin=(-rib_thickness / 2, 0, 0))
                .polyline(catch_outline).close()
                .extrude(rib_thickness)
            )
            """
        )

    emit(
        """
        opposite_rib = rib.mirror("XZ")
        for x in (-rib_pitch / 2, rib_pitch / 2):
            housing = housing.union(rib.translate((x, 0, 0)))
            housing = housing.union(opposite_rib.translate((x, 0, 0)))
        """
    )

    if rear_entry == "rear_socket":
        dimension("socket_width", width * rng.uniform(0.275, 0.385))
        dimension("socket_height", height * rng.uniform(0.185, 0.285))
        dimension("socket_radius", width * rng.uniform(0.014, 0.024))
        emit(
            """
            socket_cut = (
                cq.Workplane("YZ", origin=(rear_x - cut_margin, 0, entry_z))
                .rect(socket_width, socket_height)
                .extrude(4 * wall_t + cut_margin)
                .edges("|X").fillet(socket_radius)
            )
            housing = housing.cut(socket_cut)
            """
        )

    elif rear_entry == "rear_terminal_pair":
        dimension("terminal_pitch", width * rng.uniform(0.255, 0.345))
        dimension("terminal_diameter", width * rng.uniform(0.102, 0.155))
        emit(
            """
            terminal_centers = [
                (-terminal_pitch / 2, entry_z),
                (terminal_pitch / 2, entry_z),
            ]
            terminal_cuts = (
                cq.Workplane("YZ", origin=(rear_x - cut_margin, 0, 0))
                .pushPoints(terminal_centers)
                .circle(terminal_diameter / 2)
                .extrude(5 * wall_t + cut_margin)
            )
            housing = housing.cut(terminal_cuts)
            """
        )

    if pcb_posts:
        dimension("post_pitch_x", width * rng.uniform(0.385, 0.485))
        dimension("post_pitch_y", width * rng.uniform(0.465, 0.57))
        dimension("post_diameter", width * rng.uniform(0.119, 0.151))
        dimension("pilot_diameter", width * rng.uniform(0.044, 0.062))
        dimension("post_height", height * rng.uniform(0.145, 0.235))
        emit(
            """
            post_centers = [
                (x, y)
                for x in (-post_pitch_x / 2, post_pitch_x / 2)
                for y in (-post_pitch_y / 2, post_pitch_y / 2)
            ]
            standoffs = (
                cq.Workplane("XY", origin=(0, 0, wall_t - overlap))
                .pushPoints(post_centers)
                .circle(post_diameter / 2)
                .extrude(post_height + overlap)
            )
            housing = housing.union(standoffs)

            pilot_cuts = (
                cq.Workplane("XY", origin=(0, 0, wall_t))
                .pushPoints(post_centers)
                .circle(pilot_diameter / 2)
                .extrude(post_height + cut_margin)
            )
            housing = housing.cut(pilot_cuts)
            """
        )

    if floor_drains:
        dimension("drain_length", width * rng.uniform(0.17, 0.245))
        dimension("drain_width", width * rng.uniform(0.038, 0.055))
        dimension("drain_pitch", width * rng.uniform(0.295, 0.375))
        emit(
            """
            drain_centers = [(-drain_pitch / 2, 0), (drain_pitch / 2, 0)]
            drain_cuts = (
                cq.Workplane("XY", origin=(0, 0, -cut_margin))
                .pushPoints(drain_centers)
                .slot2D(drain_length, drain_width)
                .extrude(wall_t + 2 * cut_margin)
            )
            housing = housing.cut(drain_cuts)
            """
        )

    emit("result = housing")

    assignments = "\n".join(
        f"{name} = {_fmt(value)}" for name, value in dimensions.items()
    )
    code = (
        "import cadquery as cq\n\n"
        + assignments
        + "\n\n"
        + "\n\n".join(sections)
        + "\n"
    )

    features = [
        ventilation,
        rib_style,
        gland_style,
        rear_entry,
        "slotted_mounting_holes" if slotted_mounts else "round_mounting_holes",
    ]
    if pcb_posts:
        features.append("pcb_standoffs")
    if floor_drains:
        features.append("floor_drain_slots")

    branch_tuple = (
        base,
        architecture,
        tuple(sorted(features)),
        vent_count,
        (mount_finish, gland_finish),
    )
    return code, list(dimensions), {"branch_config": branch_tuple}
