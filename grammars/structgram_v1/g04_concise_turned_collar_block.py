GRAMMAR_META = {
    "grammar_id": "g04_concise_turned_collar_block",
    "family": "concise_turned_collar_block",
    "regime": "public_concise",
    "target_tier": None,
    "target_aspect": None,
    "description": "Compact turned and milled shaft hardware with stepped journals, wrench flats, mounting flanges, split clamps and tapered closures.",
    "layers": {
        "L1_base_topology": [
            "stepped_sleeve",
            "hex_nut",
            "flanged_bushing",
            "split_collar",
            "tapered_cap",
        ],
        "L2_architecture": [
            "end_shoulder",
            "central_land",
            "double_shoulder",
            "plain_hex",
            "bearing_flange",
            "register_pilot",
            "long_bushing",
            "thrust_washer",
            "double_register",
            "single_clamp",
            "twin_clamp",
            "relieved_clamp",
            "socket_cap",
            "flanged_cap",
            "crowned_cap",
        ],
        "L3_features": [
            "keyway",
            "radial_oil_hole",
            "cross_drill",
            "bore_register",
            "bolt_circle",
            "opposed_slots",
            "clamp_slit",
            "clamp_drilling",
            "hinge_relief",
            "axial_vent",
            "driver_slot",
            "pin_spanner_holes",
        ],
        "L4_edge_treatments": [
            "top_chamfer",
            "bottom_chamfer",
            "top_round",
            "bottom_round",
            "corner_chamfer",
            "corner_round",
            "rim_chamfer",
        ],
    },
}


def _fmt(value):
    return f"{value:.2f}".rstrip("0").rstrip(".")


def sample_variant(rng) -> tuple[str, list[str], dict]:
    base = rng.choice(GRAMMAR_META["layers"]["L1_base_topology"])
    dimensions = {}
    lines = []
    features = []
    uniform = rng.uniform

    def dim(name, value):
        dimensions[name] = value

    def emit(*statements):
        lines.extend(statements)

    def end_finish(face, treatment):
        operation = "fillet" if treatment.endswith("round") else "chamfer"
        emit(f'body = body.faces("{face}").edges().{operation}(edge_size)')

    def keyway(bore, wall, length_name):
        dim("key_width", uniform(0.22, 0.36) * bore)
        dim("key_depth", uniform(0.25, 0.43) * wall)
        emit(
            'key_cut = (cq.Workplane("XY")',
            '           .center(-bore_d / 2, 0)',
            '           .rect(2 * key_depth, key_width)',
            f'           .extrude({length_name}, both=True))',
            'body = body.cut(key_cut)',
        )
        features.append("keyway")

    if base == "stepped_sleeve":
        arch = rng.choice(("end_shoulder", "central_land", "double_shoulder"))
        journal = uniform(48, 104)
        bore = journal * uniform(0.37, 0.73)
        length = journal * uniform(0.76, 1.85)
        shoulder = journal * uniform(1.23, 1.55)
        wall = (journal - bore) / 2
        dim("journal_d", journal)
        dim("bore_d", bore)
        dim("length", length)
        dim("shoulder_d", shoulder)

        if arch == "end_shoulder":
            land = length * uniform(0.18, 0.41)
            dim("shoulder_len", land)
            emit(
                'body = (cq.Workplane("XZ")',
                '        .moveTo(bore_d / 2, -length / 2)',
                '        .lineTo(shoulder_d / 2, -length / 2)',
                '        .lineTo(shoulder_d / 2, shoulder_len - length / 2)',
                '        .lineTo(journal_d / 2, shoulder_len - length / 2)',
                '        .lineTo(journal_d / 2, length / 2)',
                '        .lineTo(bore_d / 2, length / 2)',
                '        .close().revolve(360, (0, 0), (0, 1)))',
            )
            drill_z = "shoulder_len / 2"
            drill_limit = length - land
        elif arch == "central_land":
            land = length * uniform(0.24, 0.50)
            dim("land_len", land)
            emit(
                'body = (cq.Workplane("XZ")',
                '        .moveTo(bore_d / 2, -length / 2)',
                '        .lineTo(journal_d / 2, -length / 2)',
                '        .lineTo(journal_d / 2, -land_len / 2)',
                '        .lineTo(shoulder_d / 2, -land_len / 2)',
                '        .lineTo(shoulder_d / 2, land_len / 2)',
                '        .lineTo(journal_d / 2, land_len / 2)',
                '        .lineTo(journal_d / 2, length / 2)',
                '        .lineTo(bore_d / 2, length / 2)',
                '        .close().revolve(360, (0, 0), (0, 1)))',
            )
            drill_z = "0"
            drill_limit = land
        else:
            land = length * uniform(0.12, 0.25)
            dim("rim_len", land)
            emit(
                'body = (cq.Workplane("XZ")',
                '        .moveTo(bore_d / 2, -length / 2)',
                '        .lineTo(shoulder_d / 2, -length / 2)',
                '        .lineTo(shoulder_d / 2, rim_len - length / 2)',
                '        .lineTo(journal_d / 2, rim_len - length / 2)',
                '        .lineTo(journal_d / 2, length / 2 - rim_len)',
                '        .lineTo(shoulder_d / 2, length / 2 - rim_len)',
                '        .lineTo(shoulder_d / 2, length / 2)',
                '        .lineTo(bore_d / 2, length / 2)',
                '        .close().revolve(360, (0, 0), (0, 1)))',
            )
            drill_z = "0"
            drill_limit = length - 2 * land

        edge = rng.choice(("top_chamfer", "bottom_chamfer", "top_round", "bottom_round"))
        dim("edge_size", uniform(0.09, 0.18) * min(wall, land))
        end_finish(">Z" if edge.startswith("top") else "<Z", edge)
        detail = rng.choice(("key", "oil", "cross", "key_oil", "register"))
        if detail in ("key", "key_oil"):
            keyway(bore, wall, "length")
        if detail in ("oil", "cross", "key_oil"):
            dim("drill_d", uniform(0.13, 0.25) * min(bore, drill_limit))
            if detail == "cross":
                emit(
                    f'cross_hole = (cq.Workplane("XZ", origin=(0, 0, {drill_z}))',
                    '              .circle(drill_d / 2).extrude(shoulder_d, both=True))',
                    'body = body.cut(cross_hole)',
                )
                features.append("cross_drill")
            else:
                emit(
                    f'oil_hole = (cq.Workplane("XZ", origin=(0, 0, {drill_z}))',
                    '            .circle(drill_d / 2).extrude(shoulder_d))',
                    'body = body.cut(oil_hole)',
                )
                features.append("radial_oil_hole")
        elif detail == "register":
            dim("register_step", uniform(0.29, 0.46) * wall)
            dim("register_depth", uniform(0.18, 0.32) * length)
            face = "<Z" if edge.startswith("top") else ">Z"
            emit(
                f'body = (body.faces("{face}").workplane()',
                '        .circle(bore_d / 2 + register_step)',
                '        .cutBlind(-register_depth))',
            )
            features.append("bore_register")

    elif base == "hex_nut":
        arch = rng.choice(("plain_hex", "bearing_flange", "register_pilot"))
        flats = uniform(55, 132)
        height = flats * uniform(0.28, 0.88)
        bore = flats * uniform(0.31, 0.64)
        wall = (flats - bore) / 2
        dim("across_flats", flats)
        dim("nut_height", height)
        dim("bore_d", bore)
        emit(
            'body = (cq.Workplane("XY")',
            '        .polygon(6, across_flats, circumscribed=True)',
            '        .extrude(nut_height))',
        )
        edge = rng.choice(("corner_chamfer", "corner_round", "top_chamfer"))
        dim("edge_size", uniform(0.07, 0.15) * min(wall, height))
        if edge == "corner_chamfer":
            emit('body = body.edges("|Z").chamfer(edge_size)')
        elif edge == "corner_round":
            emit('body = body.edges("|Z").fillet(edge_size)')
        else:
            end_finish(">Z", edge)

        if arch == "bearing_flange":
            dim("flange_d", flats * uniform(1.34, 1.61))
            dim("flange_t", height * uniform(0.18, 0.39))
            emit(
                'flange = (cq.Workplane("XY", origin=(0, 0, -flange_t))',
                '          .circle(flange_d / 2).extrude(1.25 * flange_t))',
                'body = body.union(flange)',
            )
        elif arch == "register_pilot":
            dim("pilot_wall", wall * uniform(0.42, 0.68))
            dim("pilot_len", height * uniform(0.22, 0.56))
            emit(
                'pilot = (cq.Workplane("XY", origin=(0, 0, -pilot_len))',
                '         .circle(bore_d / 2 + pilot_wall).extrude(1.25 * pilot_len))',
                'body = body.union(pilot)',
            )
        emit('body = body.faces(">Z").workplane().hole(bore_d)')
        detail = rng.choice(("register", "cross", "key", "plain", "register_cross"))
        if detail in ("register", "register_cross"):
            dim("recess_width", wall * uniform(0.27, 0.48))
            dim("recess_depth", height * uniform(0.12, 0.23))
            emit(
                'body = (body.faces(">Z").workplane()',
                '        .circle(bore_d / 2 + recess_width)',
                '        .cutBlind(-recess_depth))',
            )
            features.append("bore_register")
        if detail in ("cross", "register_cross"):
            dim("pin_d", min(bore, height) * uniform(0.14, 0.28))
            emit(
                'pin_hole = (cq.Workplane("YZ", origin=(0, 0, nut_height / 2))',
                '            .circle(pin_d / 2).extrude(across_flats, both=True))',
                'body = body.cut(pin_hole)',
            )
            features.append("cross_drill")
        elif detail == "key":
            key_wall = dimensions.get("pilot_wall", wall)
            dim("key_width", bore * uniform(0.20, 0.34))
            dim("key_depth", key_wall * uniform(0.26, 0.43))
            emit(
                'key_cut = (cq.Workplane("XY")',
                '           .center(0, bore_d / 2)',
                '           .rect(key_width, 2 * key_depth)',
                '           .extrude(1.5 * nut_height, both=True))',
                'body = body.cut(key_cut)',
            )
            features.append("keyway")

    elif base == "flanged_bushing":
        arch = rng.choice(("long_bushing", "thrust_washer", "double_register"))
        flange = uniform(85, 174)
        hub = flange * uniform(0.47, 0.68)
        bore = hub * uniform(0.42, 0.73)
        flange_t = flange * uniform(0.085, 0.17)
        wall = (hub - bore) / 2
        annulus = (flange - hub) / 2
        dim("flange_d", flange)
        dim("flange_t", flange_t)
        dim("hub_d", hub)
        dim("bore_d", bore)
        emit('body = cq.Workplane("XY").circle(flange_d / 2).extrude(flange_t)')
        if arch == "long_bushing":
            hub_len = hub * uniform(0.61, 1.48)
        elif arch == "thrust_washer":
            hub_len = flange_t * uniform(0.52, 1.24)
        else:
            hub_len = hub * uniform(0.26, 0.68)
        dim("hub_len", hub_len)
        emit(
            'body = (body.faces(">Z").workplane()',
            '        .circle(hub_d / 2).extrude(hub_len))',
        )
        if arch == "double_register":
            dim("spigot_len", flange_t * uniform(0.55, 1.28))
            dim("spigot_wall", wall * uniform(0.55, 0.84))
            emit(
                'body = (body.faces("<Z").workplane()',
                '        .circle(bore_d / 2 + spigot_wall).extrude(spigot_len))',
            )
        emit('body = body.faces(">Z").workplane().hole(bore_d)')
        edge = rng.choice(("top_chamfer", "top_round", "bottom_chamfer"))
        limit = min(wall, flange_t, hub_len)
        if arch == "double_register":
            limit = min(limit, dimensions["spigot_wall"], dimensions["spigot_len"])
        dim("edge_size", uniform(0.09, 0.18) * limit)
        end_finish("<Z" if edge.startswith("bottom") else ">Z", edge)
        mounting = rng.choice(("bolts", "bolts", "slots", "plain"))
        if mounting == "bolts":
            count = rng.choice((3, 4, 5, 6))
            dim("bolt_d", annulus * uniform(0.27, 0.46))
            emit(
                'bolt_radius = (flange_d + hub_d) / 4',
                'bolt_holes = (cq.Workplane("XY")',
                f'              .polarArray(bolt_radius, 0, 360, {count})',
                '              .circle(bolt_d / 2).extrude(2 * flange_t, both=True))',
                'body = body.cut(bolt_holes)',
            )
            features.append(("bolt_circle", count))
        elif mounting == "slots":
            dim("slot_width", annulus * uniform(0.28, 0.44))
            dim("slot_length", annulus * uniform(0.78, 1.12))
            emit(
                'slot_radius = (flange_d + hub_d) / 4',
                'slots = (cq.Workplane("XY")',
                '         .pushPoints([(-slot_radius, 0), (slot_radius, 0)])',
                '         .slot2D(slot_length, slot_width, angle=90)',
                '         .extrude(2 * flange_t, both=True))',
                'body = body.cut(slots)',
            )
            features.append("opposed_slots")
        if arch == "long_bushing" and rng.random() < 0.55:
            dim("oil_d", min(bore, hub_len) * uniform(0.12, 0.24))
            emit(
                'oil_hole = (cq.Workplane("XZ", origin=(0, 0, flange_t + hub_len / 2))',
                '            .circle(oil_d / 2).extrude(hub_d))',
                'body = body.cut(oil_hole)',
            )
            features.append("radial_oil_hole")
        elif mounting == "plain" or rng.random() < 0.32:
            key_wall = dimensions.get("spigot_wall", wall)
            dim("key_width", bore * uniform(0.20, 0.33))
            dim("key_depth", key_wall * uniform(0.28, 0.45))
            emit(
                'key_cut = (cq.Workplane("XY")',
                '           .center(-bore_d / 2, 0)',
                '           .rect(2 * key_depth, key_width)',
                '           .extrude(hub_len + 2 * flange_t, both=True))',
                'body = body.cut(key_cut)',
            )
            features.append("keyway")

    elif base == "split_collar":
        arch = rng.choice(("single_clamp", "twin_clamp", "relieved_clamp"))
        outside = uniform(70, 150)
        bore = outside * uniform(0.40, 0.69)
        wall = (outside - bore) / 2
        if arch == "twin_clamp":
            width = outside * uniform(0.51, 0.92)
        else:
            width = outside * uniform(0.22, 0.51)
        dim("collar_d", outside)
        dim("shaft_d", bore)
        dim("width", width)
        dim("slit_width", wall * uniform(0.10, 0.23))
        emit(
            'body = (cq.Workplane("XY", origin=(0, 0, -width / 2))',
            '        .circle(collar_d / 2).circle(shaft_d / 2).extrude(width))',
        )
        edge = rng.choice(("rim_chamfer", "top_round", "bottom_chamfer"))
        dim("edge_size", min(wall, width) * uniform(0.065, 0.13))
        if edge == "rim_chamfer":
            emit('body = body.edges("%Circle").chamfer(edge_size)')
        else:
            end_finish(">Z" if edge == "top_round" else "<Z", edge)
        emit(
            'slit = (cq.Workplane("XY")',
            '        .center(collar_d / 4, 0)',
            '        .rect(0.6 * collar_d, slit_width).extrude(width, both=True))',
            'body = body.cut(slit)',
        )
        features.append("clamp_slit")
        screw = min(wall * uniform(0.27, 0.43), width * 0.26)
        dim("screw_d", screw)
        emit('screw_x = (collar_d + shaft_d) / 4')
        if arch == "twin_clamp":
            dim("screw_pitch", width * uniform(0.40, 0.55))
            emit(
                'clamp_holes = (cq.Workplane("XZ")',
                '               .pushPoints([(screw_x, -screw_pitch / 2),',
                '                            (screw_x, screw_pitch / 2)])',
                '               .circle(screw_d / 2).extrude(collar_d, both=True))',
                'body = body.cut(clamp_holes)',
            )
            features.append(("clamp_drilling", 2))
        else:
            emit(
                'clamp_hole = (cq.Workplane("XZ")',
                '              .center(screw_x, 0).circle(screw_d / 2)',
                '              .extrude(collar_d, both=True))',
                'body = body.cut(clamp_hole)',
            )
            features.append(("clamp_drilling", 1))
        if arch == "relieved_clamp":
            dim("relief_depth", wall * uniform(0.41, 0.65))
            emit(
                'relief = (cq.Workplane("XY")',
                '          .center(-shaft_d / 2, 0)',
                '          .rect(2 * relief_depth, slit_width)',
                '          .extrude(width, both=True))',
                'body = body.cut(relief)',
            )
            features.append("hinge_relief")
        elif rng.random() < 0.49:
            dim("key_width", bore * uniform(0.19, 0.31))
            dim("key_depth", wall * uniform(0.27, 0.43))
            emit(
                'key_cut = (cq.Workplane("XY")',
                '           .center(-shaft_d / 2, 0)',
                '           .rect(2 * key_depth, key_width).extrude(width, both=True))',
                'body = body.cut(key_cut)',
            )
            features.append("keyway")
        if rng.random() < 0.34:
            dim("oil_d", min(width, wall) * uniform(0.16, 0.27))
            emit(
                'oil_hole = cq.Workplane("XZ").circle(oil_d / 2).extrude(collar_d)',
                'body = body.cut(oil_hole)',
            )
            features.append("radial_oil_hole")

    else:
        arch = rng.choice(("socket_cap", "flanged_cap", "crowned_cap"))
        base_d = uniform(64, 145)
        height = base_d * uniform(0.42, 1.13)
        top_d = base_d * uniform(0.48, 0.78)
        socket = top_d * uniform(0.48, 0.74)
        roof = height * uniform(0.22, 0.41)
        dim("base_d", base_d)
        dim("top_d", top_d)
        dim("height", height)
        dim("socket_d", socket)
        dim("roof_t", roof)
        if arch == "socket_cap":
            emit(
                'body = (cq.Workplane("XY").circle(base_d / 2)',
                '        .workplane(offset=height).circle(top_d / 2)',
                '        .loft())',
            )
        elif arch == "flanged_cap":
            dim("foot_d", base_d * uniform(1.19, 1.42))
            dim("foot_t", height * uniform(0.13, 0.27))
            emit(
                'body = (cq.Workplane("XZ")',
                '        .moveTo(0, 0).lineTo(foot_d / 2, 0)',
                '        .lineTo(foot_d / 2, foot_t)',
                '        .lineTo(base_d / 2, foot_t)',
                '        .lineTo(top_d / 2, height)',
                '        .lineTo(0, height).close()',
                '        .revolve(360, (0, 0), (0, 1)))',
            )
        else:
            dim("crown_len", height * uniform(0.18, 0.35))
            emit(
                'body = (cq.Workplane("XZ")',
                '        .moveTo(0, 0).lineTo(base_d / 2, 0)',
                '        .lineTo(top_d / 2, height - crown_len)',
                '        .lineTo(top_d / 2, height)',
                '        .lineTo(0, height).close()',
                '        .revolve(360, (0, 0), (0, 1)))',
            )
        emit(
            'body = (body.faces("<Z").workplane()',
            '        .circle(socket_d / 2).cutBlind(roof_t - height))',
        )
        edge = rng.choice(("top_round", "top_chamfer", "bottom_chamfer"))
        limit = min(roof, (top_d - socket) / 2, dimensions.get("foot_t", height),
                    dimensions.get("crown_len", height))
        dim("edge_size", limit * uniform(0.10, 0.19))
        end_finish("<Z" if edge.startswith("bottom") else ">Z", edge)
        detail = rng.choice(("vent", "slot", "spanner", "vent_spanner", "plain"))
        if detail in ("vent", "vent_spanner"):
            dim("vent_d", socket * uniform(0.15, 0.35))
            emit('body = body.faces(">Z").workplane().hole(vent_d)')
            features.append("axial_vent")
        if detail == "slot":
            dim("slot_width", top_d * uniform(0.105, 0.19))
            dim("slot_depth", min(roof, dimensions.get("crown_len", roof)) * uniform(0.23, 0.44))
            emit(
                'body = (body.faces(">Z").workplane()',
                '        .rect(1.2 * base_d, slot_width).cutBlind(-slot_depth))',
            )
            features.append("driver_slot")
        elif detail in ("spanner", "vent_spanner"):
            dim("pin_d", top_d * uniform(0.095, 0.15))
            dim("pin_depth", roof * uniform(0.30, 0.56))
            emit(
                'pin_radius = 0.31 * top_d',
                'body = (body.faces(">Z").workplane()',
                '        .pushPoints([(-pin_radius, 0), (pin_radius, 0)])',
                '        .hole(pin_d, pin_depth))',
            )
            features.append("pin_spanner_holes")

    for index in range(len(lines) - 1, -1, -1):
        if lines[index].startswith("body = "):
            lines[index] = "result = " + lines[index][7:]
            break

    assignments = [f"{name} = {_fmt(value)}" for name, value in dimensions.items()]
    code = "\n".join(["import cadquery as cq", "", *assignments, "", *lines, ""])
    branch = (base, arch, tuple(features), edge)
    return code, list(dimensions), {"branch_config": branch}
