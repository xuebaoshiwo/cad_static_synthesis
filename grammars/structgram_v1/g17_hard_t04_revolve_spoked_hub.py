import math
from textwrap import dedent


GRAMMAR_META = {
    "grammar_id": "g17_hard_t04_revolve_spoked_hub",
    "family": "revolved spoked drive and rotor castings",
    "regime": "hard_tier",
    "target_tier": "04_revolve_spoked_hub",
    "target_aspect": None,
    "family_inspiration": "engine-mount--1",
    "description": (
        "Turned flywheels, belt pulleys, lugged wheel carriers and backed "
        "impellers with tapered radial webs, machined shaft seats and bolt circles."
    ),
    "layers": {
        "L1_base_topology": [
            "flywheel",
            "vee_pulley",
            "lugged_carrier",
            "backed_impeller",
        ],
        "L2_architecture": [
            "radial_tapered_webs",
            "swept_tapered_webs",
            "stepped_journal",
            "tapered_journal",
            "double_shoulder",
        ],
        "L3_features": [
            "shaft_keyway",
            "opposed_keyways",
            "pilot_recess",
            "counterbored_bolts",
            "web_cross_drilling",
            "web_lightening_slots",
            "rim_relief",
        ],
        "L4_edge_treatments": [
            "turned_chamfers",
            "rolled_edges",
            "beveled_webs",
            "rounded_webs",
        ],
    },
}


def _fmt(value):
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _block(source):
    return dedent(source).strip()


def sample_variant(rng):
    topology = rng.choice(
        (
            "flywheel",
            "vee_pulley",
            "lugged_carrier",
            "backed_impeller",
        )
    )

    if topology == "flywheel":
        count = rng.choice((7, 8, 9, 10))
        swept = rng.random() < 0.42
    elif topology == "vee_pulley":
        count = rng.choice((7, 8, 9))
        swept = rng.random() < 0.52
    elif topology == "lugged_carrier":
        count = rng.choice((7, 8, 9))
        swept = rng.random() < 0.46
    else:
        count = rng.choice((8, 9, 10, 11))
        swept = rng.random() < 0.85

    architecture = "swept_tapered_webs" if swept else "radial_tapered_webs"
    journal = rng.choice(
        ("stepped_journal", "tapered_journal", "double_shoulder")
    )
    outer_finish = rng.choice(("turned_chamfers", "rolled_edges"))
    web_finish = rng.choice(
        ("beveled_webs", "beveled_webs", "rounded_webs")
    )
    edge_method = "chamfer" if outer_finish == "turned_chamfers" else "fillet"
    web_method = "chamfer" if web_finish == "beveled_webs" else "fillet"

    opposed_keys = rng.random() < 0.27
    pilot = rng.random() < 0.57
    counterbore = rng.random() < 0.64
    rim_relief = topology == "flywheel" and rng.random() < 0.64

    if topology == "backed_impeller":
        web_feature = rng.choice(
            ("plain", "plain", "web_cross_drilling", "web_lightening_slots")
        )
    else:
        web_feature = rng.choice(
            ("plain", "web_cross_drilling", "web_lightening_slots")
        )

    radius = rng.uniform(58.0, 87.0)
    hub_r = radius * rng.uniform(0.285, 0.365)
    shaft_r = hub_r * rng.uniform(0.345, 0.465)

    dimensions = []
    constants = []
    blocks = []

    def dim(name, value):
        dimensions.append((name, value))

    def constant(name, value):
        constants.append((name, value))

    def emit(source):
        blocks.append(_block(source))

    if topology == "flywheel":
        rim_width = radius * rng.uniform(0.165, 0.285)
        rim_depth = radius * rng.uniform(0.40, 0.75)
        rim_inner = radius - rim_width

        dim("rim_radius", radius)
        dim("rim_width", rim_width)
        dim("rim_depth", rim_depth)
        dim("rim_edge", min(rim_width, rim_depth) * rng.uniform(0.065, 0.115))

        if rim_relief:
            dim("relief_depth", rim_width * rng.uniform(0.12, 0.22))
            dim("relief_width", rim_depth * rng.uniform(0.32, 0.53))

        bolt_r = rim_width * rng.uniform(0.105, 0.145)
        dim("bolt_radius", bolt_r)

        if counterbore:
            dim("bolt_seat_radius", bolt_r * rng.uniform(1.45, 1.70))
            dim("bolt_seat_depth", rim_depth * rng.uniform(0.10, 0.19))

        root_height = rim_depth * rng.uniform(1.02, 1.34)
        tip_height = rim_depth * rng.uniform(0.43, 0.59)

        if rim_relief:
            emit(
                f"""
                rim_inner = rim_radius - rim_width
                rim_half = rim_depth / 2
                relief_half = relief_width / 2
                rim_profile = [
                    (rim_inner, -rim_half),
                    (rim_radius, -rim_half),
                    (rim_radius, -relief_half),
                    (rim_radius - relief_depth, -relief_half),
                    (rim_radius - relief_depth, relief_half),
                    (rim_radius, relief_half),
                    (rim_radius, rim_half),
                    (rim_inner, rim_half),
                ]
                rim = (cq.Workplane("XZ")
                       .polyline(rim_profile).close()
                       .revolve(360, (0, 0), (0, 1)))
                rim = rim.faces(">Z or <Z").edges().{edge_method}(rim_edge)
                """
            )
        else:
            emit(
                f"""
                rim_inner = rim_radius - rim_width
                rim_half = rim_depth / 2
                rim = (cq.Workplane("XZ")
                       .moveTo(rim_inner, -rim_half)
                       .lineTo(rim_radius, -rim_half)
                       .lineTo(rim_radius, rim_half)
                       .lineTo(rim_inner, rim_half)
                       .close().revolve(360, (0, 0), (0, 1)))
                rim = rim.faces(">Z or <Z").edges().{edge_method}(rim_edge)
                """
            )

        emit(
            """
            web_end = rim_inner + 0.24 * rim_width
            bolt_pitch = rim_inner + 0.48 * rim_width
            """
        )

        web_end_value = rim_inner + 0.24 * rim_width
        free_span = rim_inner - hub_r
        bolt_top = "rim_half"
        bolt_bottom = "-rim_half"
        bolt_phase = "180 / spoke_count"
        base_object = "rim"

    elif topology == "vee_pulley":
        rim_width = radius * rng.uniform(0.265, 0.355)
        rim_depth = radius * rng.uniform(0.385, 0.645)
        rim_inner = radius - rim_width
        groove_depth = rim_width * rng.uniform(0.34, 0.43)
        groove_floor = rim_depth * rng.uniform(0.105, 0.16)
        groove_angle = rng.uniform(16.0, 22.0)

        dim("pulley_radius", radius)
        dim("rim_width", rim_width)
        dim("face_width", rim_depth)
        dim("groove_depth", groove_depth)
        dim("groove_floor", groove_floor)
        dim("flange_edge", min(rim_width, rim_depth) * rng.uniform(0.04, 0.065))
        constant("groove_half_angle", groove_angle)

        bolt_r = rim_width * rng.uniform(0.078, 0.105)
        dim("bolt_radius", bolt_r)

        if counterbore:
            dim("bolt_seat_radius", bolt_r * rng.uniform(1.42, 1.63))
            dim("bolt_seat_depth", rim_depth * rng.uniform(0.105, 0.18))

        root_height = rim_depth * rng.uniform(1.05, 1.35)
        tip_height = rim_depth * rng.uniform(0.41, 0.555)

        emit(
            f"""
            rim_inner = pulley_radius - rim_width
            groove_root = pulley_radius - groove_depth
            flange_z = face_width / 2
            floor_z = groove_floor / 2
            mouth_z = floor_z + groove_depth * math.tan(math.radians(groove_half_angle))
            belt_section = [
                (rim_inner, -flange_z),
                (pulley_radius, -flange_z),
                (pulley_radius, -mouth_z),
                (groove_root, -floor_z),
                (groove_root, floor_z),
                (pulley_radius, mouth_z),
                (pulley_radius, flange_z),
                (rim_inner, flange_z),
            ]
            pulley = (cq.Workplane("XZ")
                      .polyline(belt_section).close()
                      .revolve(360, (0, 0), (0, 1)))
            pulley = pulley.faces(">Z or <Z").edges().{edge_method}(flange_edge)
            """
        )

        emit(
            """
            web_end = rim_inner + 0.19 * rim_width
            bolt_pitch = rim_inner + 0.30 * rim_width
            """
        )

        web_end_value = rim_inner + 0.19 * rim_width
        free_span = rim_inner - hub_r
        bolt_top = "flange_z"
        bolt_bottom = "-flange_z"
        bolt_phase = "180 / spoke_count"
        base_object = "pulley"

    elif topology == "lugged_carrier":
        bolt_pitch = radius * rng.uniform(0.785, 0.845)
        lug_r = min(
            radius * rng.uniform(0.135, 0.19),
            bolt_pitch * math.sin(math.pi / count) * 0.78,
        )
        lug_depth = radius * rng.uniform(0.36, 0.69)
        bolt_r = lug_r * rng.uniform(0.245, 0.35)

        dim("bolt_pitch", bolt_pitch)
        dim("lug_radius", lug_r)
        dim("lug_depth", lug_depth)
        dim("lug_edge", lug_r * rng.uniform(0.065, 0.115))
        dim("bolt_radius", bolt_r)

        if counterbore:
            dim("bolt_seat_radius", bolt_r * rng.uniform(1.43, 1.66))
            dim("bolt_seat_depth", lug_depth * rng.uniform(0.12, 0.21))

        root_height = lug_depth * rng.uniform(0.98, 1.18)
        tip_height = lug_depth * rng.uniform(0.35, 0.475)

        if swept:
            lean = rng.choice((-1, 1)) * rng.uniform(7.0, 13.0)
            constant("lug_lead", lean)
            web_end_value = bolt_pitch * math.cos(math.radians(lean))
            emit(
                f"""
                lug_x = bolt_pitch * math.cos(math.radians(lug_lead))
                lug_y = bolt_pitch * math.sin(math.radians(lug_lead))
                lug_half = lug_depth / 2
                lug = (cq.Workplane("XY", origin=(lug_x, lug_y, -lug_half))
                       .circle(lug_radius).extrude(lug_depth))
                lug = lug.faces(">Z or <Z").edges().{edge_method}(lug_edge)
                """
            )
            emit(
                """
                web_end = lug_x
                web_offset = lug_y
                """
            )
            bolt_phase = "lug_lead"
        else:
            web_end_value = bolt_pitch
            emit(
                f"""
                lug_half = lug_depth / 2
                lug = (cq.Workplane("XY", origin=(bolt_pitch, 0, -lug_half))
                       .circle(lug_radius).extrude(lug_depth))
                lug = lug.faces(">Z or <Z").edges().{edge_method}(lug_edge)
                """
            )
            emit(
                """
                web_end = bolt_pitch
                """
            )
            bolt_phase = "0"

        free_span = web_end_value - lug_r - hub_r
        bolt_top = "lug_half"
        bolt_bottom = "-lug_half"
        base_object = "lug"

    else:
        plate_t = radius * rng.uniform(0.075, 0.14)
        lip_width = radius * rng.uniform(0.115, 0.155)
        lip_depth = plate_t * rng.uniform(0.52, 0.9)
        bolt_r = lip_width * rng.uniform(0.16, 0.205)

        dim("shroud_radius", radius)
        dim("plate_thickness", plate_t)
        dim("lip_width", lip_width)
        dim("lip_depth", lip_depth)
        dim("shroud_edge", min(plate_t, lip_depth) * rng.uniform(0.115, 0.18))
        dim("bolt_radius", bolt_r)

        if counterbore:
            dim("bolt_seat_radius", bolt_r * rng.uniform(1.38, 1.55))
            dim("bolt_seat_depth", plate_t * rng.uniform(0.29, 0.43))

        root_height = radius * rng.uniform(0.47, 0.79)
        tip_height = radius * rng.uniform(0.225, 0.365)
        blade_reach = radius * rng.uniform(0.775, 0.825)
        dim("blade_reach", blade_reach)

        emit(
            f"""
            recess_radius = shroud_radius - lip_width
            back_z = -plate_thickness - lip_depth
            shroud_section = [
                (0.78 * hub_radius, 0),
                (shroud_radius, 0),
                (shroud_radius, back_z),
                (recess_radius, back_z),
                (recess_radius, -plate_thickness),
                (0.78 * hub_radius, -plate_thickness),
            ]
            shroud = (cq.Workplane("XZ")
                      .polyline(shroud_section).close()
                      .revolve(360, (0, 0), (0, 1)))
            shroud = shroud.faces("<Z").edges().{edge_method}(shroud_edge)
            """
        )

        emit(
            """
            web_end = blade_reach
            bolt_pitch = shroud_radius - lip_width / 2
            """
        )

        web_end_value = blade_reach
        free_span = blade_reach - hub_r
        bolt_top = "0"
        bolt_bottom = "back_z"
        bolt_phase = "180 / spoke_count"
        base_object = "shroud"

    dim("hub_radius", hub_r)
    dim("shaft_radius", shaft_r)
    dim("root_height", root_height)
    dim("tip_height", tip_height)

    if topology == "backed_impeller":
        back_length = radius * rng.uniform(0.17, 0.34)
        nose_length = radius * rng.uniform(0.105, 0.23)
    else:
        back_length = radius * rng.uniform(0.11, 0.255)
        nose_length = radius * rng.uniform(0.13, 0.30)

    dim("back_length", back_length)
    dim("nose_length", nose_length)

    if journal == "stepped_journal":
        journal_r = hub_r * rng.uniform(0.785, 0.875)
        dim("journal_radius", journal_r)
    elif journal == "tapered_journal":
        journal_r = hub_r * rng.uniform(0.775, 0.87)
        dim("nose_radius", journal_r)
    else:
        journal_r = hub_r * rng.uniform(0.79, 0.88)
        dim("front_register", journal_r)
        dim("rear_register", hub_r * rng.uniform(0.765, 0.86))

    dim("hub_edge", hub_r * rng.uniform(0.027, 0.047))

    if topology == "backed_impeller":
        emit(
            """
            hub_front = root_height + 0.16 * nose_length
            hub_back = -plate_thickness - 0.18 * back_length
            shaft_front = hub_front + nose_length
            shaft_back = hub_back - back_length
            """
        )
    else:
        emit(
            """
            hub_front = root_height / 2 + 0.16 * nose_length
            hub_back = -root_height / 2 - 0.16 * back_length
            shaft_front = hub_front + nose_length
            shaft_back = hub_back - back_length
            """
        )

    if journal == "stepped_journal":
        emit(
            f"""
            hub_section = [
                (shaft_radius, shaft_back),
                (hub_radius, shaft_back),
                (hub_radius, hub_front),
                (journal_radius, hub_front),
                (journal_radius, shaft_front),
                (shaft_radius, shaft_front),
            ]
            hub = (cq.Workplane("XZ")
                   .polyline(hub_section).close()
                   .revolve(360, (0, 0), (0, 1)))
            hub = hub.faces(">Z or <Z").edges().{edge_method}(hub_edge)
            """
        )
    elif journal == "tapered_journal":
        emit(
            f"""
            taper_start = hub_front + 0.12 * nose_length
            hub_section = [
                (shaft_radius, shaft_back),
                (hub_radius, shaft_back),
                (hub_radius, taper_start),
                (nose_radius, shaft_front),
                (shaft_radius, shaft_front),
            ]
            hub = (cq.Workplane("XZ")
                   .polyline(hub_section).close()
                   .revolve(360, (0, 0), (0, 1)))
            hub = hub.faces(">Z or <Z").edges().{edge_method}(hub_edge)
            """
        )
    else:
        emit(
            f"""
            hub_section = [
                (shaft_radius, shaft_back),
                (rear_register, shaft_back),
                (rear_register, hub_back),
                (hub_radius, hub_back),
                (hub_radius, hub_front),
                (front_register, hub_front),
                (front_register, shaft_front),
                (shaft_radius, shaft_front),
            ]
            hub = (cq.Workplane("XZ")
                   .polyline(hub_section).close()
                   .revolve(360, (0, 0), (0, 1)))
            hub = hub.faces(">Z or <Z").edges().{edge_method}(hub_edge)
            """
        )

    root_limit = 2 * 0.835 * hub_r * math.tan(math.pi / count)

    if topology == "backed_impeller":
        root_width = root_limit * rng.uniform(0.43, 0.64)
        tip_width = root_width * rng.uniform(0.54, 0.82)
    elif topology == "lugged_carrier":
        root_width = root_limit * rng.uniform(0.64, 0.80)
        tip_width = min(
            root_width * rng.uniform(0.79, 1.14),
            lug_r * rng.uniform(0.83, 1.12),
        )
    else:
        root_width = root_limit * rng.uniform(0.62, 0.795)
        tip_width = root_width * rng.uniform(0.635, 0.96)

    dim("root_width", root_width)
    dim("tip_width", tip_width)

    if swept and topology != "lugged_carrier":
        if topology == "backed_impeller":
            lead = rng.uniform(10.0, 17.0)
        else:
            lead = rng.uniform(5.5, 11.5)
        lead *= rng.choice((-1, 1))
        constant("web_lead", lead)
        emit(
            """
            web_offset = web_end * math.tan(math.radians(web_lead))
            """
        )

    edge_size = min(root_width, tip_width, tip_height) * rng.uniform(0.12, 0.19)
    dim("web_edge", edge_size)
    constant("spoke_count", count)

    if swept:
        emit(
            """
            web_start = 0.835 * hub_radius
            web_plan = [
                (web_start, -root_width / 2),
                (web_end, web_offset - tip_width / 2),
                (web_end, web_offset + tip_width / 2),
                (web_start, root_width / 2),
            ]
            """
        )
    else:
        emit(
            """
            web_start = 0.835 * hub_radius
            web_plan = [
                (web_start, -root_width / 2),
                (web_end, -tip_width / 2),
                (web_end, tip_width / 2),
                (web_start, root_width / 2),
            ]
            """
        )

    if topology == "backed_impeller":
        emit(
            """
            blade_foot = -0.42 * plate_thickness
            blade_section = [
                (web_start, blade_foot),
                (web_end, blade_foot),
                (web_end, tip_height),
                (web_start, root_height),
            ]
            blank = (cq.Workplane("XY", origin=(0, 0, -plate_thickness))
                     .polyline(web_plan).close()
                     .extrude(root_height + 2 * plate_thickness))
            envelope = (cq.Workplane("XZ", origin=(0, shroud_radius, 0))
                        .polyline(blade_section).close()
                        .extrude(2 * shroud_radius))
            """
        )
    else:
        emit(
            """
            web_section = [
                (web_start, -root_height / 2),
                (web_end, -tip_height / 2),
                (web_end, tip_height / 2),
                (web_start, root_height / 2),
            ]
            blank = (cq.Workplane("XY", origin=(0, 0, -root_height))
                     .polyline(web_plan).close()
                     .extrude(2 * root_height))
            envelope = (cq.Workplane("XZ", origin=(0, web_end, 0))
                        .polyline(web_section).close()
                        .extrude(2 * web_end))
            """
        )

    emit(
        f"""
        web = blank.intersect(envelope)
        web = web.edges("not (|Y or |Z)").{web_method}(web_edge)
        """
    )

    if web_feature != "plain":
        if topology == "lugged_carrier":
            emit(
                """
                clear_span = web_end - lug_radius - hub_radius
                window_x = hub_radius + 0.48 * clear_span
                """
            )
        elif topology == "backed_impeller":
            emit(
                """
                clear_span = web_end - hub_radius
                window_x = hub_radius + 0.49 * clear_span
                """
            )
        else:
            emit(
                """
                clear_span = rim_inner - hub_radius
                window_x = hub_radius + 0.47 * clear_span
                """
            )

        if topology == "backed_impeller":
            emit(
                """
                window_z = 0.48 * tip_height
                """
            )
            window_z = "window_z"
        else:
            window_z = "0"

        if web_feature == "web_cross_drilling":
            cross_radius = min(
                free_span * rng.uniform(0.105, 0.155),
                tip_height * 0.205,
            )
            dim("cross_radius", cross_radius)
            emit(
                f"""
                cross_drill = (cq.Workplane("XZ", origin=(0, web_end, 0))
                               .center(window_x, {window_z})
                               .circle(cross_radius).extrude(2 * web_end))
                web = web.cut(cross_drill)
                """
            )
        else:
            slot_length = free_span * rng.uniform(0.355, 0.485)
            slot_width = min(
                slot_length * rng.uniform(0.385, 0.535),
                tip_height * 0.32,
            )
            dim("window_length", slot_length)
            dim("window_width", slot_width)
            emit(
                f"""
                window = (cq.Workplane("XZ", origin=(0, web_end, 0))
                          .center(window_x, {window_z})
                          .slot2D(window_length, window_width)
                          .extrude(2 * web_end))
                web = web.cut(window)
                """
            )

    if topology == "lugged_carrier":
        emit(
            """
            arm = web.union(lug)
            arms = []
            for i in range(spoke_count):
                angle = i * 360 / spoke_count
                arms.append(arm.val().rotate((0, 0, 0), (0, 0, 1), angle))

            body = hub.union(cq.Compound.makeCompound(arms))
            """
        )
    elif topology == "backed_impeller":
        emit(
            """
            body = hub.union(shroud)
            blades = []
            for i in range(spoke_count):
                angle = i * 360 / spoke_count
                blades.append(web.val().rotate((0, 0, 0), (0, 0, 1), angle))

            body = body.union(cq.Compound.makeCompound(blades))
            """
        )
    else:
        emit(
            f"""
            spokes = []
            for i in range(spoke_count):
                angle = i * 360 / spoke_count
                spokes.append(web.val().rotate((0, 0, 0), (0, 0, 1), angle))

            body = hub.union(cq.Compound.makeCompound(spokes))
            body = body.union({base_object})
            """
        )

    emit(
        f"""
        drill_margin = 0.25 * bolt_radius
        bolt_bottom = {bolt_bottom} - drill_margin
        bolt_top = {bolt_top} + drill_margin
        bolt_holes = (cq.Workplane("XY", origin=(0, 0, bolt_bottom))
                      .polarArray(bolt_pitch, {bolt_phase}, 360, spoke_count)
                      .circle(bolt_radius)
                      .extrude(bolt_top - bolt_bottom))
        body = body.cut(bolt_holes)
        """
    )

    if counterbore:
        emit(
            f"""
            seat_bottom = {bolt_top} - bolt_seat_depth
            bolt_seats = (cq.Workplane("XY", origin=(0, 0, seat_bottom))
                          .polarArray(bolt_pitch, {bolt_phase}, 360, spoke_count)
                          .circle(bolt_seat_radius)
                          .extrude(bolt_seat_depth + drill_margin))
            body = body.cut(bolt_seats)
            """
        )

    key_width = shaft_r * rng.uniform(0.37, 0.51)
    key_depth = shaft_r * rng.uniform(0.165, 0.245)
    dim("key_width", key_width)
    dim("key_depth", key_depth)

    if opposed_keys:
        emit(
            """
            key_bottom = shaft_back - 0.25 * key_width
            key_length = shaft_front - shaft_back + 0.5 * key_width
            keyway = (cq.Workplane("XY", origin=(0, 0, key_bottom))
                      .box(2 * (shaft_radius + key_depth), key_width, key_length,
                           centered=(True, True, False)))
            body = body.cut(keyway)
            """
        )
    else:
        emit(
            """
            key_bottom = shaft_back - 0.25 * key_width
            key_length = shaft_front - shaft_back + 0.5 * key_width
            keyway = (cq.Workplane("XY", origin=(0, 0, key_bottom))
                      .box(shaft_radius + key_depth, key_width, key_length,
                           centered=(False, True, False)))
            body = body.cut(keyway)
            """
        )

    if pilot:
        pilot_radius = min(
            shaft_r * rng.uniform(1.34, 1.44),
            journal_r * 0.83,
        )
        pilot_depth = nose_length * rng.uniform(0.27, 0.55)
        dim("pilot_radius", pilot_radius)
        dim("pilot_depth", pilot_depth)

        emit(
            """
            pilot_start = shaft_front - pilot_depth
            pilot_tool = (cq.Workplane("XY", origin=(0, 0, pilot_start))
                          .circle(pilot_radius)
                          .extrude(pilot_depth + hub_edge))
            result = body.cut(pilot_tool)
            """
        )
    else:
        emit(
            """
            result = body
            """
        )

    features = [
        "opposed_keyways" if opposed_keys else "shaft_keyway",
    ]
    if counterbore:
        features.append("counterbored_bolts")
    if pilot:
        features.append("pilot_recess")
    if web_feature != "plain":
        features.append(web_feature)
    if rim_relief:
        features.append("rim_relief")

    imports = ["import cadquery as cq"]
    if swept or topology == "vee_pulley":
        imports.append("import math")

    assignments = [
        f"{name} = {_fmt(value)}" for name, value in dimensions
    ]
    assignments.extend(
        f"{name} = {_fmt(value)}" for name, value in constants
    )

    code = "\n\n".join(
        [
            "\n".join(imports),
            "\n".join(assignments),
            *blocks,
        ]
    ) + "\n"

    linear_params = [name for name, _ in dimensions]
    branch_tuple = (
        topology,
        (architecture, journal, count),
        tuple(sorted(features)),
        (outer_finish, web_finish),
    )

    return code, linear_params, {"branch_config": branch_tuple}
