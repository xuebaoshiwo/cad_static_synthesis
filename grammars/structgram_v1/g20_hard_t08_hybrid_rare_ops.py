from math import pi, tan
from textwrap import dedent


GRAMMAR_META = {
    "grammar_id": "g20_hard_t08_hybrid_rare_ops",
    "family": "Faceted multiport instrument distributors",
    "regime": "hard_tier",
    "target_tier": "08_hybrid_rare_ops",
    "target_aspect": None,
    "description": (
        "Flange-mounted instrument distributor housings with faceted pressure "
        "chambers, radial branch connections and stepped oval inspection seats."
    ),
    "layers": {
        "L1_base_topology": [
            "triangular_lug_flange",
            "obround_mounting_rail",
            "cruciform_foot",
            "circular_bolt_flange",
        ],
        "L2_architecture": [
            "gusseted_radial_gallery",
            "staggered_port_tower",
            "stepped_dual_gallery",
        ],
        "L3_features": [
            "recessed_mounting_bolts",
            "branch_socket_registers",
            "inspection_cover_tappings",
            "inlet_register",
            "inspection_seal_land",
        ],
        "L4_edge_treatments": [
            "rolled_flange_beveled_ports",
            "beveled_flange_rolled_ports",
        ],
    },
}


def _fmt(value):
    return f"{value:.3f}".rstrip("0").rstrip(".")


def sample_variant(rng) -> tuple[str, list[str], dict]:
    base = rng.choice(GRAMMAR_META["layers"]["L1_base_topology"])
    architecture = rng.choice(GRAMMAR_META["layers"]["L2_architecture"])
    treatment = rng.choice(GRAMMAR_META["layers"]["L4_edge_treatments"])

    recessed_mounts = rng.random() < 0.61
    socket_registers = rng.random() < 0.57
    cover_tappings = rng.random() < 0.66
    inlet_register = rng.random() < 0.53
    seal_land = rng.random() < 0.65

    if architecture == "stepped_dual_gallery":
        station_count = rng.choice((7, 9))
        if station_count == 9:
            socket_registers = False
    elif architecture == "staggered_port_tower":
        station_count = rng.choice((9, 11, 13))
    else:
        station_count = rng.choice((7, 9, 11))

    features = tuple(
        name
        for enabled, name in (
            (recessed_mounts, "recessed_mounting_bolts"),
            (socket_registers, "branch_socket_registers"),
            (cover_tappings, "inspection_cover_tappings"),
            (inlet_register, "inlet_register"),
            (seal_land, "inspection_seal_land"),
        )
        if enabled
    )

    dimensions = {}
    settings = {}
    blocks = []

    def dimension(name, value):
        dimensions[name] = _fmt(value)

    def setting(name, value):
        settings[name] = str(value)

    def emit(source):
        blocks.append(dedent(source).strip())

    apothem = rng.uniform(26.0, 41.0)
    flange_t = apothem * rng.uniform(0.275, 0.405)
    bolt_d = apothem * rng.uniform(0.145, 0.195)

    if base == "triangular_lug_flange":
        lug_pitch_r = apothem * rng.uniform(1.94, 2.27)
        lug_r = apothem * rng.uniform(0.315, 0.415)
        dimension("lug_pitch_r", lug_pitch_r)
        dimension("lug_r", lug_r)
        dimension("flange_t", flange_t)
        emit(
            """
            lug_centers = [
                (lug_pitch_r * math.cos(i * math.tau / 3),
                 lug_pitch_r * math.sin(i * math.tau / 3))
                for i in range(3)
            ]
            flange = (cq.Workplane("XY", origin=(0, 0, -flange_t))
                      .polyline(lug_centers).close()
                      .offset2D(lug_r, kind="arc")
                      .extrude(flange_t))
            mounting_points = lug_centers
            """
        )

    elif base == "obround_mounting_rail":
        mount_span = apothem * rng.uniform(3.42, 4.38)
        rail_width = apothem * rng.uniform(2.28, 2.68)
        end_margin = apothem * rng.uniform(0.37, 0.50)
        dimension("mount_span", mount_span)
        dimension("rail_width", rail_width)
        dimension("end_margin", end_margin)
        dimension("flange_t", flange_t)
        emit(
            """
            rail_length = mount_span + 2 * end_margin
            flange = (cq.Workplane("XY", origin=(0, 0, -flange_t))
                      .slot2D(rail_length, rail_width)
                      .extrude(flange_t))
            mounting_points = [(-mount_span / 2, 0), (mount_span / 2, 0)]
            """
        )

    elif base == "cruciform_foot":
        x_reach = apothem * rng.uniform(1.77, 2.25)
        y_reach = apothem * rng.uniform(1.68, 2.07)
        arm_width = apothem * rng.uniform(1.63, 1.85)
        foot_round = apothem * rng.uniform(0.185, 0.265)
        dimension("x_reach", x_reach)
        dimension("y_reach", y_reach)
        dimension("arm_width", arm_width)
        dimension("foot_round", foot_round)
        dimension("flange_t", flange_t)
        emit(
            """
            half_arm = arm_width / 2
            foot_outline = [
                (-half_arm, -y_reach), (half_arm, -y_reach),
                (half_arm, -half_arm), (x_reach, -half_arm),
                (x_reach, half_arm), (half_arm, half_arm),
                (half_arm, y_reach), (-half_arm, y_reach),
                (-half_arm, half_arm), (-x_reach, half_arm),
                (-x_reach, -half_arm), (-half_arm, -half_arm)
            ]
            flange = (cq.Workplane("XY", origin=(0, 0, -flange_t))
                      .polyline(foot_outline).close().extrude(flange_t)
                      .edges("|Z").fillet(foot_round))
            foot_inset = 0.43 * half_arm
            mounting_points = [
                (x_reach - foot_inset, 0), (foot_inset - x_reach, 0),
                (0, y_reach - foot_inset), (0, foot_inset - y_reach)
            ]
            """
        )

    else:
        bolt_pitch_r = apothem * rng.uniform(1.32, 1.57)
        flange_r = bolt_pitch_r + apothem * rng.uniform(0.275, 0.365)
        mount_count = rng.choice((5, 6, 8))
        dimension("flange_r", flange_r)
        dimension("bolt_pitch_r", bolt_pitch_r)
        dimension("flange_t", flange_t)
        setting("mount_count", mount_count)
        emit(
            """
            flange = (cq.Workplane("XY", origin=(0, 0, -flange_t))
                      .circle(flange_r).extrude(flange_t))
            mounting_points = [
                (bolt_pitch_r * math.cos(i * math.tau / mount_count),
                 bolt_pitch_r * math.sin(i * math.tau / mount_count))
                for i in range(mount_count)
            ]
            """
        )

    dimension("bolt_d", bolt_d)
    dimension("flange_edge", flange_t * rng.uniform(0.105, 0.175))

    if treatment == "rolled_flange_beveled_ports":
        flange_finish = "fillet"
        port_finish = "chamfer"
    else:
        flange_finish = "chamfer"
        port_finish = "fillet"

    emit(
        f"""
        flange = flange.faces(">Z").edges().{flange_finish}(flange_edge)
        """
    )

    if recessed_mounts:
        dimension("bolt_recess_d", bolt_d * rng.uniform(1.54, 1.77))
        dimension("bolt_recess_depth", flange_t * rng.uniform(0.30, 0.48))
        emit(
            """
            flange = (flange.faces(">Z").workplane()
                      .pushPoints(mounting_points)
                      .cboreHole(bolt_d, bolt_recess_d, bolt_recess_depth))
            """
        )
    else:
        emit(
            """
            flange = (flange.faces(">Z").workplane()
                      .pushPoints(mounting_points).hole(bolt_d))
            """
        )

    dimension("chamber_apothem", apothem)
    setting("station_count", station_count)

    if architecture == "gusseted_radial_gallery":
        chamber_height = apothem * rng.uniform(1.53, 2.23)
        branch_height = chamber_height * rng.uniform(0.51, 0.63)
        crown_bevel = apothem * rng.uniform(0.105, 0.167)
        dimension("chamber_height", chamber_height)
        dimension("branch_height", branch_height)
        dimension("crown_bevel", crown_bevel)
        emit(
            """
            half_sector = math.pi / station_count
            chamber_r = chamber_apothem / math.cos(half_sector)
            corners = [
                (chamber_r * math.cos((2 * i + 1) * half_sector),
                 chamber_r * math.sin((2 * i + 1) * half_sector))
                for i in range(station_count)
            ]
            embed = 0.23 * flange_t
            chamber = (cq.Workplane("XY", origin=(0, 0, -embed))
                       .polyline(corners).close()
                       .extrude(chamber_height + embed)
                       .faces(">Z").edges().chamfer(crown_bevel))
            body = flange.union(chamber)
            """
        )
        crown_ref = "chamber_apothem"
        crown_size = apothem

    elif architecture == "staggered_port_tower":
        chamber_height = apothem * rng.uniform(2.20, 3.18)
        row_pitch = chamber_height * rng.uniform(0.33, 0.47)
        crown_bevel = apothem * rng.uniform(0.125, 0.195)
        dimension("chamber_height", chamber_height)
        dimension("row_pitch", row_pitch)
        dimension("crown_bevel", crown_bevel)
        emit(
            """
            half_sector = math.pi / station_count
            chamber_r = chamber_apothem / math.cos(half_sector)
            tower_outline = [
                (chamber_r * math.cos((2 * i + 1) * half_sector),
                 chamber_r * math.sin((2 * i + 1) * half_sector))
                for i in range(station_count)
            ]
            embed = 0.23 * flange_t
            tower = (cq.Workplane("XY", origin=(0, 0, -embed))
                     .polyline(tower_outline).close()
                     .extrude(chamber_height + embed)
                     .faces(">Z").edges().chamfer(crown_bevel))
            body = flange.union(tower)
            lower_row = (chamber_height - row_pitch) / 2
            upper_row = lower_row + row_pitch
            """
        )
        crown_ref = "chamber_apothem"
        crown_size = apothem

    else:
        lower_height = apothem * rng.uniform(1.22, 1.65)
        upper_height = apothem * rng.uniform(1.05, 1.47)
        upper_apothem = apothem * rng.uniform(0.745, 0.79)
        shoulder_bevel = apothem * rng.uniform(0.055, 0.085)
        crown_bevel = upper_apothem * rng.uniform(0.105, 0.155)
        dimension("lower_height", lower_height)
        dimension("upper_height", upper_height)
        dimension("upper_apothem", upper_apothem)
        dimension("shoulder_bevel", shoulder_bevel)
        dimension("crown_bevel", crown_bevel)
        emit(
            """
            half_sector = math.pi / station_count
            lower_r = chamber_apothem / math.cos(half_sector)
            upper_r = upper_apothem / math.cos(half_sector)
            lower_outline = [
                (lower_r * math.cos((2 * i + 1) * half_sector),
                 lower_r * math.sin((2 * i + 1) * half_sector))
                for i in range(station_count)
            ]
            upper_outline = [
                (upper_r * math.cos(2 * i * half_sector),
                 upper_r * math.sin(2 * i * half_sector))
                for i in range(station_count)
            ]
            embed = 0.23 * flange_t
            lower_deck = (cq.Workplane("XY", origin=(0, 0, -embed))
                          .polyline(lower_outline).close()
                          .extrude(lower_height + embed)
                          .faces(">Z").edges().chamfer(shoulder_bevel))
            upper_deck = (cq.Workplane("XY", origin=(0, 0, lower_height - embed))
                          .polyline(upper_outline).close()
                          .extrude(upper_height + embed)
                          .faces(">Z").edges().chamfer(crown_bevel))
            body = flange.union(lower_deck).union(upper_deck)
            chamber_height = lower_height + upper_height
            """
        )
        crown_ref = "upper_apothem"
        crown_size = upper_apothem

    flat_half_width = apothem * tan(pi / station_count)
    port_r = flat_half_width * rng.uniform(0.625, 0.755)
    projection = apothem * rng.uniform(0.37, 0.70)
    port_bore_d = port_r * rng.uniform(0.535, 0.615)

    dimension("port_r", port_r)
    dimension("port_projection", projection)
    dimension("port_bore_d", port_bore_d)
    dimension("port_edge", port_r * rng.uniform(0.105, 0.17))

    if socket_registers:
        dimension("socket_d", port_r * rng.uniform(1.04, 1.25))
        dimension("socket_depth", projection * rng.uniform(0.22, 0.36))

    if architecture == "gusseted_radial_gallery":
        dimension("web_t", port_r * rng.uniform(0.48, 0.72))
    elif architecture == "stepped_dual_gallery":
        dimension("upper_projection", apothem * rng.uniform(0.32, 0.57))

    gallery_d = apothem * rng.uniform(0.65, 0.695)
    dimension("gallery_d", gallery_d)

    emit(
        """
        overrun = 0.18 * flange_t
        gallery = (cq.Workplane("XY", origin=(0, 0, -flange_t - overrun))
                   .circle(gallery_d / 2)
                   .extrude(chamber_height + flange_t + 2 * overrun))
        body = body.cut(gallery)
        """
    )

    if inlet_register:
        dimension("inlet_register_d", apothem * rng.uniform(0.91, 1.13))
        dimension("inlet_register_depth", flange_t * rng.uniform(0.29, 0.48))
        emit(
            """
            inlet_seat = (cq.Workplane("XY", origin=(0, 0, -flange_t - overrun))
                          .circle(inlet_register_d / 2)
                          .extrude(inlet_register_depth + overrun))
            body = body.cut(inlet_seat)
            """
        )

    opening_x = crown_size * rng.uniform(0.555, 0.615)
    if architecture == "stepped_dual_gallery":
        opening_y = crown_size * rng.uniform(0.485, 0.51)
    else:
        opening_y = crown_size * rng.uniform(0.405, 0.455)
    pocket_depth = crown_size * rng.uniform(0.105, 0.17)

    dimension("opening_x", opening_x)
    dimension("opening_y", opening_y)
    dimension("inspection_depth", pocket_depth)

    if seal_land:
        dimension("land_width", crown_size * rng.uniform(0.095, 0.125))
        dimension("land_height", crown_size * rng.uniform(0.09, 0.155))
        emit(
            """
            land_base = chamber_height - 0.35 * inspection_depth
            inspection_land = (cq.Workplane("XY", origin=(0, 0, land_base))
                               .ellipse(opening_x + land_width, opening_y + land_width)
                               .extrude(land_height + 0.35 * inspection_depth))
            body = body.union(inspection_land)
            inspection_floor = chamber_height - inspection_depth
            inspection_pocket = (cq.Workplane("XY", origin=(0, 0, inspection_floor))
                                 .ellipse(opening_x, opening_y)
                                 .extrude(inspection_depth + land_height + overrun))
            body = body.cut(inspection_pocket)
            """
        )
    else:
        emit(
            """
            inspection_floor = chamber_height - inspection_depth
            inspection_pocket = (cq.Workplane("XY", origin=(0, 0, inspection_floor))
                                 .ellipse(opening_x, opening_y)
                                 .extrude(inspection_depth + overrun))
            body = body.cut(inspection_pocket)
            """
        )

    if cover_tappings:
        dimension("cover_pilot_d", crown_size * rng.uniform(0.076, 0.102))
        dimension("cover_thread_depth", crown_size * rng.uniform(0.205, 0.305))
        emit(
            f"""
            pilot_spacing = 0.715 * {crown_ref}
            cover_holes = (cq.Workplane("XY", origin=(0, 0, chamber_height + overrun))
                           .pushPoints([(0, -pilot_spacing), (0, pilot_spacing)])
                           .circle(cover_pilot_d / 2)
                           .extrude(-cover_thread_depth - overrun))
            body = body.cut(cover_holes)
            """
        )

    if architecture == "gusseted_radial_gallery":
        emit(
            f"""
            port_end = chamber_apothem + port_projection
            port = (cq.Workplane("YZ", origin=(chamber_apothem - embed, 0, branch_height))
                    .circle(port_r).extrude(port_projection + embed)
                    .faces(">X").edges().{port_finish}(port_edge))

            web_reach = chamber_apothem + 0.72 * port_projection
            web_outline = [
                (chamber_apothem - embed, 0.12 * branch_height),
                (web_reach, branch_height - 0.72 * port_r),
                (web_reach, branch_height),
                (chamber_apothem - embed, branch_height)
            ]
            web = (cq.Workplane("XZ", origin=(0, web_t / 2, 0))
                   .polyline(web_outline).close().extrude(web_t))
            branch = port.union(web)

            drill_start = 0.28 * chamber_apothem
            drill = (cq.Workplane("YZ", origin=(drill_start, 0, branch_height))
                     .circle(port_bore_d / 2)
                     .extrude(port_end - drill_start + overrun))
            """
        )

        if socket_registers:
            emit(
                """
                socket = (cq.Workplane("YZ", origin=(port_end - socket_depth, 0, branch_height))
                          .circle(socket_d / 2).extrude(socket_depth + overrun))
                drill = drill.union(socket)
                """
            )

        emit(
            """
            branches = cq.Workplane("XY")
            drills = cq.Workplane("XY")
            for i in range(station_count):
                angle = i * 360 / station_count
                branches = branches.add(branch.rotate((0, 0, 0), (0, 0, 1), angle))
                drills = drills.add(drill.rotate((0, 0, 0), (0, 0, 1), angle))

            result = body.union(branches).cut(drills)
            """
        )

    elif architecture == "staggered_port_tower":
        emit(
            f"""
            port_end = chamber_apothem + port_projection
            branch = (cq.Workplane("YZ", origin=(chamber_apothem - embed, 0, 0))
                      .circle(port_r).extrude(port_projection + embed)
                      .faces(">X").edges().{port_finish}(port_edge))

            drill_start = 0.28 * chamber_apothem
            drill = (cq.Workplane("YZ", origin=(drill_start, 0, 0))
                     .circle(port_bore_d / 2)
                     .extrude(port_end - drill_start + overrun))
            """
        )

        if socket_registers:
            emit(
                """
                socket = (cq.Workplane("YZ", origin=(port_end - socket_depth, 0, 0))
                          .circle(socket_d / 2).extrude(socket_depth + overrun))
                drill = drill.union(socket)
                """
            )

        emit(
            """
            branches = cq.Workplane("XY")
            drills = cq.Workplane("XY")
            row_heights = (lower_row, upper_row)
            for i in range(station_count):
                angle = i * 360 / station_count
                z = row_heights[i % 2]
                outlet = branch.translate((0, 0, z))
                passage = drill.translate((0, 0, z))
                branches = branches.add(outlet.rotate((0, 0, 0), (0, 0, 1), angle))
                drills = drills.add(passage.rotate((0, 0, 0), (0, 0, 1), angle))

            result = body.union(branches).cut(drills)
            """
        )

    else:
        emit(
            f"""
            service_pitch = station_count // 3
            service_stations = (-service_pitch, 0, service_pitch)
            gallery_rows = [
                (chamber_apothem, lower_height / 2, port_projection,
                 0, range(station_count)),
                (upper_apothem, lower_height + upper_height / 2,
                 upper_projection, 180, service_stations)
            ]
            drill_start = 0.28 * chamber_apothem
            branches = cq.Workplane("XY")
            drills = cq.Workplane("XY")
            for wall_x, row_z, reach, phase, stations in gallery_rows:
                size = wall_x / chamber_apothem
                end_x = wall_x + reach
                outlet = (cq.Workplane("YZ", origin=(wall_x - embed, 0, row_z))
                          .circle(size * port_r).extrude(reach + embed)
                          .faces(">X").edges().{port_finish}(size * port_edge))
                passage = (cq.Workplane("YZ", origin=(drill_start, 0, row_z))
                           .circle(size * port_bore_d / 2)
                           .extrude(end_x - drill_start + overrun))
            """
        )

        if socket_registers:
            blocks[-1] += (
                "\n    socket_start = end_x - size * socket_depth"
                '\n    socket = (cq.Workplane("YZ", origin=(socket_start, 0, row_z))'
                "\n              .circle(size * socket_d / 2)"
                "\n              .extrude(size * socket_depth + overrun))"
                "\n    passage = passage.union(socket)"
            )

        blocks[-1] += (
            "\n    for i in stations:"
            "\n        angle = phase + i * 360 / station_count"
            "\n        branches = branches.add(outlet.rotate((0, 0, 0), (0, 0, 1), angle))"
            "\n        drills = drills.add(passage.rotate((0, 0, 0), (0, 0, 1), angle))"
            "\n\nresult = body.union(branches).cut(drills)"
        )

    assignments = [f"{name} = {value}" for name, value in dimensions.items()]
    assignments.extend(f"{name} = {value}" for name, value in settings.items())

    code = (
        "import cadquery as cq\n"
        "import math\n\n"
        + "\n".join(assignments)
        + "\n\n"
        + "\n\n".join(blocks)
        + "\n"
    )

    branch_config = (
        base,
        architecture,
        station_count,
        settings.get("mount_count"),
        features,
        treatment,
    )
    return code, list(dimensions), {"branch_config": branch_config}
