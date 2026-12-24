from textwrap import dedent


GRAMMAR_META = {
    "grammar_id": "g23_def_rare_ops_booster",
    "family": "Heavy equipment pivot pedestals",
    "regime": "hard_tier",
    "target_tier": "08_hybrid_rare_ops",
    "target_aspect": None,
    "description": (
        "Cast and machined linkage pedestals with contoured mounting shoes, "
        "reinforced pivot eyes, tapered load-bearing webs and service features."
    ),
    "layers": {
        "L1_base_topology": [
            "clipped_rail_shoe",
            "waisted_crosshead",
            "octagonal_turntable",
            "flared_blade_shoe",
        ],
        "L2_architecture": [
            "open_twin_cheeks",
            "box_root_clevis",
            "solid_trunnion",
        ],
        "L3_features": [
            "countersunk_anchors",
            "counterbored_anchors",
            "slotted_anchors",
            "arched_web_relief",
            "faceted_web_relief",
            "paired_buttresses",
            "central_buttresses",
            "locating_register",
            "shear_keys",
            "radial_oil_drilling",
            "helical_oil_groove",
        ],
        "L4_edge_treatments": [
            "rolled_shoe_edge",
            "machined_shoe_chamfer",
            "chamfered_pin_collars",
            "radiused_pin_collars",
        ],
    },
}


def _fmt(value):
    return f"{value:.2f}".rstrip("0").rstrip(".")


def sample_variant(rng) -> tuple[str, list[str], dict]:
    base = rng.choice(GRAMMAR_META["layers"]["L1_base_topology"])
    architecture = rng.choice(GRAMMAR_META["layers"]["L2_architecture"])

    anchor_style = rng.choice(
        ("countersunk_anchors", "counterbored_anchors", "slotted_anchors")
    )
    relief = rng.choices(
        ("arched_web_relief", "faceted_web_relief", "solid_web"),
        weights=(4, 4, 2),
        k=1,
    )[0]
    transverse = rng.random() < 0.46
    shoe_finish = rng.choice(("rolled_shoe_edge", "machined_shoe_chamfer"))
    collar_finish = rng.choice(
        ("chamfered_pin_collars", "radiused_pin_collars")
    )

    if relief == "solid_web":
        buttresses = rng.choice(("central_buttresses", "paired_buttresses"))
    else:
        buttresses = "paired_buttresses"

    underside = rng.choices(
        ("locating_register", "shear_keys", "plain_sole"),
        weights=(4, 3, 3),
        k=1,
    )[0]

    if architecture == "solid_trunnion":
        lubrication = rng.choices(
            ("helical_oil_groove", "radial_oil_drilling", "plain_bore"),
            weights=(4, 4, 2),
            k=1,
        )[0]
    else:
        lubrication = rng.choice(("radial_oil_drilling", "plain_bore"))

    features = [anchor_style, buttresses]
    if relief != "solid_web":
        features.append(relief)
    if underside != "plain_sole":
        features.append(underside)
    if lubrication != "plain_bore":
        features.append(lubrication)

    dimensions = []
    linear_params = []
    sections = []

    def dimension(name, low, high):
        value = rng.uniform(low, high)
        dimensions.append(f"{name} = {_fmt(value)}")
        linear_params.append(name)
        return value

    def number(name, value):
        dimensions.append(f"{name} = {_fmt(value)}")

    def emit(text):
        sections.append(dedent(text).strip())

    if base == "clipped_rail_shoe":
        dimension("rail_length", 139, 184)
        dimension("rail_width", 99, 126)
        dimension("corner_cut", 13, 22)
        dimension("end_inset", 14, 19)
        dimension("side_inset", 14, 18)
        dimension("deck_t", 11.5, 17)
        dimension("rim_allowance", 3.6, 5.8)

        emit(
            """
            half_length = rail_length / 2
            half_width = rail_width / 2
            sole_z = -deck_t / 2
            deck_z = deck_t / 2
            shoe_outline = [
                (-half_length + corner_cut, -half_width),
                (half_length - corner_cut, -half_width),
                (half_length, -half_width + corner_cut),
                (half_length, half_width - corner_cut),
                (half_length - corner_cut, half_width),
                (-half_length + corner_cut, half_width),
                (-half_length, half_width - corner_cut),
                (-half_length, -half_width + corner_cut),
            ]
            shoe = (
                cq.Workplane("XY", origin=(0, 0, sole_z))
                .polyline(shoe_outline).close()
                .offset2D(rim_allowance, kind="arc")
                .extrude(deck_t)
            )
            """
        )
        anchor_layout = """
            bolt_x = half_length - end_inset
            bolt_y = half_width - side_inset
            anchors = [(x, y) for x in (-bolt_x, bolt_x) for y in (-bolt_y, bolt_y)]
        """
        slot_angle = 90

    elif base == "waisted_crosshead":
        dimension("crosshead_span", 127, 166)
        dimension("foot_width", 116, 147)
        dimension("neck_width", 89, 99)
        dimension("foot_depth", 25, 32)
        dimension("haunch_length", 13, 20)
        dimension("bolt_inset", 14, 19)
        dimension("deck_t", 12, 18)
        dimension("rim_allowance", 3.5, 5.4)

        emit(
            """
            foot_x = foot_width / 2
            foot_y = crosshead_span / 2
            neck_x = neck_width / 2
            shoulder_y = foot_y - foot_depth
            waist_y = shoulder_y - haunch_length
            sole_z = -deck_t / 2
            deck_z = deck_t / 2
            crosshead_outline = [
                (-foot_x, -foot_y),
                (foot_x, -foot_y),
                (foot_x, -shoulder_y),
                (neck_x, -waist_y),
                (neck_x, waist_y),
                (foot_x, shoulder_y),
                (foot_x, foot_y),
                (-foot_x, foot_y),
                (-foot_x, shoulder_y),
                (-neck_x, waist_y),
                (-neck_x, -waist_y),
                (-foot_x, -shoulder_y),
            ]
            shoe = (
                cq.Workplane("XY", origin=(0, 0, sole_z))
                .polyline(crosshead_outline).close()
                .offset2D(rim_allowance, kind="arc")
                .extrude(deck_t)
            )
            """
        )
        anchor_layout = """
            bolt_x = foot_x - bolt_inset
            bolt_y = foot_y - foot_depth / 2
            anchors = [(x, y) for x in (-bolt_x, bolt_x) for y in (-bolt_y, bolt_y)]
        """
        slot_angle = 0

    elif base == "octagonal_turntable":
        dimension("flange_radius", 70, 87)
        dimension("bolt_setback", 13, 17)
        dimension("deck_t", 11, 16.5)
        dimension("rim_allowance", 3.8, 6.2)

        emit(
            """
            sole_z = -deck_t / 2
            deck_z = deck_t / 2
            flat_half_length = flange_radius * (2 ** 0.5 - 1)
            flange_outline = [
                (flange_radius, -flat_half_length),
                (flange_radius, flat_half_length),
                (flat_half_length, flange_radius),
                (-flat_half_length, flange_radius),
                (-flange_radius, flat_half_length),
                (-flange_radius, -flat_half_length),
                (-flat_half_length, -flange_radius),
                (flat_half_length, -flange_radius),
            ]
            shoe = (
                cq.Workplane("XY", origin=(0, 0, sole_z))
                .polyline(flange_outline).close()
                .offset2D(rim_allowance, kind="arc")
                .extrude(deck_t)
            )
            """
        )
        anchor_layout = """
            bolt_radius = flange_radius - bolt_setback
            diagonal_bolt = bolt_radius / 2 ** 0.5
            anchors = [
                (bolt_radius, 0),
                (diagonal_bolt, diagonal_bolt),
                (0, bolt_radius),
                (-diagonal_bolt, diagonal_bolt),
                (-bolt_radius, 0),
                (-diagonal_bolt, -diagonal_bolt),
                (0, -bolt_radius),
                (diagonal_bolt, -diagonal_bolt),
            ]
        """
        slot_angle = 90

    else:
        dimension("blade_width", 149, 188)
        dimension("heel_width", 97, 119)
        dimension("shoe_depth", 121, 155)
        dimension("toe_depth", 24, 34)
        dimension("heel_depth", 22, 30)
        dimension("toe_clip", 10, 16)
        dimension("toe_inset", 18, 23)
        dimension("heel_inset", 14, 18)
        dimension("deck_t", 12.5, 18.5)
        dimension("rim_allowance", 3.6, 5.6)

        emit(
            """
            toe_x = blade_width / 2
            heel_x = heel_width / 2
            front_y = -shoe_depth / 2
            rear_y = shoe_depth / 2
            sole_z = -deck_t / 2
            deck_z = deck_t / 2
            blade_outline = [
                (-toe_x + toe_clip, front_y),
                (toe_x - toe_clip, front_y),
                (toe_x, front_y + toe_clip),
                (toe_x, front_y + toe_depth),
                (heel_x, rear_y - heel_depth),
                (heel_x, rear_y),
                (-heel_x, rear_y),
                (-heel_x, rear_y - heel_depth),
                (-toe_x, front_y + toe_depth),
                (-toe_x, front_y + toe_clip),
            ]
            shoe = (
                cq.Workplane("XY", origin=(0, 0, sole_z))
                .polyline(blade_outline).close()
                .offset2D(rim_allowance, kind="arc")
                .extrude(deck_t)
            )
            """
        )
        anchor_layout = """
            toe_bolt_x = toe_x - toe_inset
            heel_bolt_x = heel_x - heel_inset
            toe_bolt_y = front_y + toe_depth / 2
            heel_bolt_y = rear_y - heel_depth / 2
            anchors = [
                (-toe_bolt_x, toe_bolt_y),
                (toe_bolt_x, toe_bolt_y),
                (-heel_bolt_x, heel_bolt_y),
                (heel_bolt_x, heel_bolt_y),
            ]
        """
        slot_angle = 0

    dimensions.append("")

    if shoe_finish == "rolled_shoe_edge":
        dimension("rim_fillet", 0.85, 1.5)
        emit(
            """
            shoe = shoe.faces(">Z").edges().fillet(rim_fillet)
            """
        )
    else:
        dimension("rim_chamfer", 0.95, 1.65)
        emit(
            """
            shoe = shoe.faces(">Z").edges().chamfer(rim_chamfer)
            """
        )

    dimension("anchor_d", 7.2, 9.0)

    if anchor_style == "slotted_anchors" and base == "octagonal_turntable":
        dimension("slot_length", 15, 19)
        emit(
            """
            bolt_radius = flange_radius - bolt_setback
            anchor_slots = (
                cq.Workplane("XY", origin=(0, 0, sole_z - deck_t / 4))
                .polarArray(bolt_radius, 0, 360, 8)
                .slot2D(slot_length, anchor_d, angle=90)
                .extrude(1.5 * deck_t)
            )
            shoe = shoe.cut(anchor_slots)
            """
        )
    else:
        emit(anchor_layout)

        if anchor_style == "countersunk_anchors":
            dimension("anchor_head_d", 13.5, 16)
            emit(
                """
                shoe = (
                    shoe.faces(">Z").workplane()
                    .pushPoints(anchors)
                    .cskHole(anchor_d, anchor_head_d, 90, depth=1.5 * deck_t)
                )
                """
            )
        elif anchor_style == "counterbored_anchors":
            dimension("anchor_head_d", 13, 15.5)
            dimension("head_depth", 3.6, 5.2)
            emit(
                """
                shoe = (
                    shoe.faces(">Z").workplane()
                    .pushPoints(anchors)
                    .cboreHole(anchor_d, anchor_head_d, head_depth, depth=1.5 * deck_t)
                )
                """
            )
        else:
            dimension("slot_length", 15, 19)
            emit(
                f"""
                anchor_slots = (
                    cq.Workplane("XY", origin=(0, 0, sole_z - deck_t / 4))
                    .pushPoints(anchors)
                    .slot2D(slot_length, anchor_d, angle={slot_angle})
                    .extrude(1.5 * deck_t)
                )
                shoe = shoe.cut(anchor_slots)
                """
            )

    if underside == "locating_register":
        dimensions.append("")
        dimension("register_d", 48, 65)
        dimension("register_wall", 5.5, 8.5)
        dimension("register_depth", 4.5, 8.5)
        emit(
            """
            register_r = register_d / 2
            register_overlap = register_depth / 3
            register = (
                cq.Workplane("XY", origin=(0, 0, sole_z - register_depth))
                .circle(register_r)
                .circle(register_r - register_wall)
                .extrude(register_depth + register_overlap)
                .faces("<Z").edges().chamfer(register_wall / 6)
            )
            shoe = shoe.union(register)
            """
        )
    elif underside == "shear_keys":
        dimensions.append("")
        dimension("key_length", 47, 69)
        dimension("key_width", 8, 12)
        dimension("key_depth", 4, 7.5)
        dimension("key_spacing", 43, 59)
        emit(
            """
            key_overlap = key_depth / 3
            keys = (
                cq.Workplane("XY", origin=(0, 0, sole_z - key_depth))
                .pushPoints([(0, -key_spacing / 2), (0, key_spacing / 2)])
                .slot2D(key_length, key_width)
                .extrude(key_depth + key_overlap)
            )
            shoe = shoe.union(keys)
            """
        )

    dimensions.append("")

    if architecture == "open_twin_cheeks":
        dimension("cheek_t", 9.5, 14)
        dimension("clevis_gap", 19, 28)
        dimension("pin_height", 65, 105)
        emit(
            """
            head_span = clevis_gap + 2 * cheek_t
            half_span = head_span / 2
            """
        )
    elif architecture == "box_root_clevis":
        dimension("fork_width", 44, 57)
        dimension("fork_gap", 17, 23)
        dimension("pin_height", 62, 98)
        dimension("fork_throat", 25, 34)
        emit(
            """
            head_span = fork_width
            half_span = head_span / 2
            """
        )
    else:
        dimension("bearing_width", 24, 40)
        dimension("pin_height", 52, 88)
        emit(
            """
            head_span = bearing_width
            half_span = head_span / 2
            """
        )

    dimension("root_depth", 62, 76)
    dimension("eye_setback", 3, 8.5)
    dimension("eye_half_width", 18.5, 21)
    dimension("crown_height", 17.5, 21)
    dimension("crown_width", 19, 25)
    dimension("shoulder_rise", 4.5, 7.5)
    dimension("pin_d", 11, 14.5)
    dimension("pad_radius_y", 15, 17)
    dimension("pad_radius_z", 12.8, 14.5)
    dimension("pad_projection", 3.2, 5.8)
    dimension("collar_radius", 9.8, 11.2)
    dimension("collar_projection", 2.5, 4.5)

    if collar_finish == "chamfered_pin_collars":
        dimension("collar_chamfer", 0.45, 0.8)
    else:
        dimension("collar_fillet", 0.4, 0.7)

    emit(
        """
        root_half_depth = root_depth / 2
        root_embed = deck_t / 4
        root_z = deck_z - root_embed
        eye_z = deck_z + pin_height
        crown_z = eye_z + crown_height
        shoulder_z = eye_z + shoulder_rise
        pin_r = pin_d / 2
        web_outline = [
            (-root_half_depth, root_z),
            (root_half_depth, root_z),
            (eye_setback + eye_half_width, shoulder_z),
            (eye_setback + crown_width / 2, crown_z),
            (eye_setback - crown_width / 2, crown_z),
            (eye_setback - eye_half_width, shoulder_z),
        ]
        pedestal = (
            cq.Workplane("YZ", origin=(-half_span, 0, 0))
            .polyline(web_outline).close()
            .extrude(head_span)
        )
        """
    )

    emit(
        """
        pad_end = half_span + pad_projection
        cheek_pads = (
            cq.Workplane("YZ", origin=(-pad_end, eye_setback, eye_z))
            .ellipse(pad_radius_y, pad_radius_z)
            .extrude(2 * pad_end)
        )
        pedestal = pedestal.union(cheek_pads)
        """
    )

    if collar_finish == "chamfered_pin_collars":
        emit(
            """
            collar_end = pad_end + collar_projection
            collars = (
                cq.Workplane("YZ", origin=(-collar_end, eye_setback, eye_z))
                .circle(collar_radius)
                .extrude(2 * collar_end)
                .edges("%CIRCLE").chamfer(collar_chamfer)
            )
            pedestal = pedestal.union(collars)
            """
        )
    else:
        emit(
            """
            collar_end = pad_end + collar_projection
            collars = (
                cq.Workplane("YZ", origin=(-collar_end, eye_setback, eye_z))
                .circle(collar_radius)
                .extrude(2 * collar_end)
                .edges("%CIRCLE").fillet(collar_fillet)
            )
            pedestal = pedestal.union(collars)
            """
        )

    dimensions.append("")

    if buttresses == "paired_buttresses":
        dimension("rib_t", 5, 7)
        dimension("rib_foot_span", 77, 85)
        number("rib_height_ratio", rng.uniform(0.32, 0.43))
        emit(
            """
            rib_tip = rib_foot_span / 2
            rib_top = deck_z + rib_height_ratio * pin_height
            rib_root = half_span - rib_t / 3
            rib_pitch = 0.51 * root_depth
            for side in (-1, 1):
                rib_profile = [
                    (side * rib_root, root_z),
                    (side * rib_tip, root_z),
                    (side * rib_tip, deck_z + rib_t),
                    (side * rib_root, rib_top),
                ]
                for rib_y in (-rib_pitch / 2, rib_pitch / 2):
                    rib = (
                        cq.Workplane("XZ", origin=(0, rib_y + rib_t / 2, 0))
                        .polyline(rib_profile).close()
                        .extrude(rib_t)
                    )
                    pedestal = pedestal.union(rib)
            """
        )
    else:
        dimension("rib_t", 7.5, 11)
        dimension("rib_foot_span", 78, 86)
        number("rib_height_ratio", rng.uniform(0.43, 0.59))
        emit(
            """
            rib_tip = rib_foot_span / 2
            rib_root = half_span - rib_t / 3
            rib_top = deck_z + rib_height_ratio * pin_height
            for side in (-1, 1):
                rib_profile = [
                    (side * rib_root, root_z),
                    (side * rib_tip, root_z),
                    (side * rib_tip, deck_z + rib_t / 2),
                    (side * rib_root, rib_top),
                ]
                rib = (
                    cq.Workplane("XZ", origin=(0, rib_t / 2, 0))
                    .polyline(rib_profile).close()
                    .extrude(rib_t)
                )
                pedestal = pedestal.union(rib)
            """
        )

    if relief == "arched_web_relief":
        dimensions.append("")
        dimension("window_width", 17, 23)
        dimension("window_sill", 8.5, 12)
        number("window_height_ratio", rng.uniform(0.35, 0.405))
        emit(
            """
            window_half = window_width / 2
            sill_z = deck_z + window_sill
            window_top = deck_z + window_height_ratio * pin_height
            spring_z = sill_z + 0.52 * (window_top - sill_z)
            arch_rise = window_top - spring_z
            window_reach = half_span + rib_t
            window = (
                cq.Workplane("YZ", origin=(-window_reach, 0, 0))
                .moveTo(-window_half, sill_z)
                .lineTo(window_half, sill_z)
                .lineTo(window_half, spring_z)
                .spline([
                    (0.83 * window_half, spring_z + 0.68 * arch_rise),
                    (0.42 * window_half, spring_z + 0.94 * arch_rise),
                    (0, window_top),
                    (-0.42 * window_half, spring_z + 0.94 * arch_rise),
                    (-0.83 * window_half, spring_z + 0.68 * arch_rise),
                    (-window_half, spring_z),
                ], includeCurrent=True)
                .close()
                .extrude(2 * window_reach)
            )
            pedestal = pedestal.cut(window)
            """
        )
    elif relief == "faceted_web_relief":
        dimensions.append("")
        dimension("window_width", 17, 22)
        dimension("window_sill", 8, 11)
        dimension("window_corner_r", 1.2, 2.1)
        number("window_height_ratio", rng.uniform(0.34, 0.4))
        emit(
            """
            window_half = window_width / 2
            sill_z = deck_z + window_sill
            window_top = deck_z + window_height_ratio * pin_height
            window_reach = half_span + rib_t
            window_outline = [
                (-window_half, sill_z),
                (window_half, sill_z),
                (0.67 * window_half, window_top),
                (-0.45 * window_half, window_top),
            ]
            window = (
                cq.Workplane("YZ", origin=(-window_reach, 0, 0))
                .polyline(window_outline).close()
                .offset2D(window_corner_r, kind="arc")
                .extrude(2 * window_reach)
            )
            pedestal = pedestal.cut(window)
            """
        )

    emit(
        """
        drill_reach = collar_end + deck_t / 2
        pin_bore = (
            cq.Workplane("YZ", origin=(-drill_reach, eye_setback, eye_z))
            .circle(pin_r)
            .extrude(2 * drill_reach)
        )
        pedestal = pedestal.cut(pin_bore)
        """
    )

    if lubrication == "helical_oil_groove":
        dimensions.append("")
        dimension("groove_radius", 0.85, 1.25)
        number("groove_sweep", rng.uniform(115, 205))
        emit(
            """
            groove_reach = collar_end + groove_radius
            oil_groove = (
                cq.Workplane("YZ", origin=(-groove_reach, eye_setback, eye_z))
                .moveTo(pin_r, 0)
                .circle(groove_radius)
                .twistExtrude(2 * groove_reach, groove_sweep)
            )
            pedestal = pedestal.cut(oil_groove)
            """
        )

    if architecture == "open_twin_cheeks":
        emit(
            """
            fork_clearance = root_depth + 2 * rib_t
            split_height = crown_z - root_z + deck_t
            cheek_space = (
                cq.Workplane("XY", origin=(0, 0, root_z - deck_t / 2))
                .box(clevis_gap, fork_clearance, split_height, centered=(True, True, False))
            )
            pedestal = pedestal.cut(cheek_space)
            """
        )
    elif architecture == "box_root_clevis":
        emit(
            """
            throat_z = max(eye_z - fork_throat, deck_z + 0.51 * pin_height)
            fork_clearance = root_depth + 2 * rib_t
            fork_slot = (
                cq.Workplane("XY", origin=(0, 0, throat_z))
                .box(fork_gap, fork_clearance, crown_z - throat_z + deck_t,
                     centered=(True, True, False))
            )
            pedestal = pedestal.cut(fork_slot)
            """
        )

    if lubrication == "radial_oil_drilling":
        dimensions.append("")
        dimension("oil_hole_d", 2.8, 4.2)
        if architecture == "solid_trunnion":
            emit(
                """
                oil_drill = (
                    cq.Workplane("XY", origin=(0, eye_setback, eye_z))
                    .circle(oil_hole_d / 2)
                    .extrude(crown_height + oil_hole_d)
                )
                pedestal = pedestal.cut(oil_drill)
                """
            )
        elif architecture == "open_twin_cheeks":
            emit(
                """
                oil_x = half_span - cheek_t / 2
                oil_drills = (
                    cq.Workplane("XY", origin=(0, eye_setback, eye_z))
                    .pushPoints([(-oil_x, 0), (oil_x, 0)])
                    .circle(oil_hole_d / 2)
                    .extrude(crown_height + oil_hole_d)
                )
                pedestal = pedestal.cut(oil_drills)
                """
            )
        else:
            emit(
                """
                oil_x = (fork_width + fork_gap) / 4
                oil_drills = (
                    cq.Workplane("XY", origin=(0, eye_setback, eye_z))
                    .pushPoints([(-oil_x, 0), (oil_x, 0)])
                    .circle(oil_hole_d / 2)
                    .extrude(crown_height + oil_hole_d)
                )
                pedestal = pedestal.cut(oil_drills)
                """
            )

    if transverse:
        emit(
            """
            pedestal = pedestal.rotate((0, 0, 0), (0, 0, 1), 90)
            result = shoe.union(pedestal)
            """
        )
    else:
        emit(
            """
            result = shoe.union(pedestal)
            """
        )

    code = (
        "import cadquery as cq\n\n"
        + "\n".join(dimensions).strip()
        + "\n\n"
        + "\n\n".join(sections)
        + "\n"
    )

    branch_tuple = (
        base,
        architecture,
        "transverse_pin" if transverse else "longitudinal_pin",
        tuple(sorted(features)),
        shoe_finish,
        collar_finish,
    )

    return code, linear_params, {"branch_config": branch_tuple}
