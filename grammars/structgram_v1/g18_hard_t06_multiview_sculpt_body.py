from textwrap import dedent


GRAMMAR_META = {
    "grammar_id": "g18_hard_t06_multiview_sculpt_body",
    "family": "Multiview sculpted bearing pedestals",
    "regime": "hard_tier",
    "target_tier": "06_multiview_sculpt",
    "target_aspect": None,
    "description": (
        "Contoured bearing housings formed by intersecting orthogonal elevation "
        "and draft profiles, with reinforced mounting flanges, machined bearing "
        "registers and service provisions."
    ),
    "layers": {
        "L1_base_topology": [
            "bell_pedestal",
            "mushroom_standard",
            "offset_gooseneck",
            "twin_arch_bridge",
        ],
        "L2_architecture": [
            "front_register",
            "opposed_registers",
            "octagonal_cap",
        ],
        "L3_features": [
            "counterbored_mounts",
            "slotted_mounts",
            "countersunk_mounts",
            "arched_window",
            "kidney_window",
            "blind_web_pocket",
            "bridge_underpass",
            "curved_gussets",
            "inclined_gussets",
            "stepped_shaft_seat",
            "recessed_fasteners",
            "plain_fasteners",
            "angled_oil_boss",
        ],
        "L4_edge_treatments": [
            "chamfered_flange",
            "rolled_flange",
            "chamfered_register",
            "radiused_register",
        ],
    },
}


def _fmt(value):
    return f"{value:.2f}".rstrip("0").rstrip(".")


def sample_variant(rng):
    topology = rng.choice(GRAMMAR_META["layers"]["L1_base_topology"])
    architecture = rng.choice(GRAMMAR_META["layers"]["L2_architecture"])
    twin = topology == "twin_arch_bridge"
    offset = topology == "offset_gooseneck"

    draft = rng.choice(("waisted", "forward_rake", "flared_head"))
    mounting = rng.choice((
        "counterbored_mounts",
        "slotted_mounts",
        "countersunk_mounts",
    ))
    gussets = rng.choice(("curved_gussets", "inclined_gussets"))
    web_feature = (
        "bridge_underpass"
        if twin
        else rng.choice(("arched_window", "kidney_window", "blind_web_pocket"))
    )
    flange_finish = rng.choice(("chamfered_flange", "rolled_flange"))
    register_finish = (
        "chamfered_register"
        if architecture == "octagonal_cap"
        else rng.choice(("chamfered_register", "radiused_register"))
    )
    fasteners = rng.choice(("recessed_fasteners", "plain_fasteners"))
    bolt_count = rng.choice((3, 4)) if twin else rng.choice((4, 5, 6))
    stepped_seat = rng.random() < 0.72
    oil_boss = architecture != "octagonal_cap" and rng.random() < 0.62

    linear_params = []
    constants = []
    blocks = []

    def dimension(name, value):
        value = round(value, 2)
        linear_params.append(name)
        constants.append(f"{name} = {_fmt(value)}")
        return value

    def scalar(name, value):
        constants.append(f"{name} = {_fmt(value)}")

    def add(text):
        blocks.append(dedent(text).strip())

    if topology == "bell_pedestal":
        span = dimension("foot_span", rng.uniform(96, 151))
        w = span / 2
        h = dimension("shaft_height", rng.uniform(42, 67))
        depth = dimension("casting_depth", rng.uniform(30, 58))
        radius = dimension(
            "register_r", min(w * rng.uniform(0.32, 0.405), h * 0.385)
        )
        dimension("shoulder_width", w * rng.uniform(1.20, 1.42))

        add("""
            half_span = foot_span / 2
            half_depth = casting_depth / 2
            shoulder_x = shoulder_width / 2
            crown_z = shaft_height + 1.42 * register_r
            shaft_centers = [(0, shaft_height)]

            elevation = (
                cq.Workplane("XZ", origin=(0, casting_depth, 0))
                .moveTo(-half_span, 0)
                .lineTo(half_span, 0)
                .spline([
                    (0.965 * half_span, 0.13 * shaft_height),
                    (0.865 * half_span, 0.31 * shaft_height),
                    (0.735 * half_span, 0.55 * shaft_height),
                    (shoulder_x, 0.78 * shaft_height),
                    (0.96 * shoulder_x, shaft_height),
                    (0.84 * shoulder_x, shaft_height + 0.63 * register_r),
                ], includeCurrent=True)
                .spline([
                    (0.63 * shoulder_x, shaft_height + 1.04 * register_r),
                    (0.32 * shoulder_x, shaft_height + 1.32 * register_r),
                    (0, crown_z),
                    (-0.32 * shoulder_x, shaft_height + 1.32 * register_r),
                    (-0.63 * shoulder_x, shaft_height + 1.04 * register_r),
                    (-0.84 * shoulder_x, shaft_height + 0.63 * register_r),
                ], includeCurrent=True)
                .spline([
                    (-0.96 * shoulder_x, shaft_height),
                    (-shoulder_x, 0.78 * shaft_height),
                    (-0.735 * half_span, 0.55 * shaft_height),
                    (-0.865 * half_span, 0.31 * shaft_height),
                    (-0.965 * half_span, 0.13 * shaft_height),
                    (-half_span, 0),
                ], includeCurrent=True)
                .close()
                .extrude(2 * casting_depth)
            )
        """)

        rib_positions = "(-0.425 * half_span, 0.425 * half_span)"
        window_center = "0"
        flange_extent = "half_span"

    elif topology == "mushroom_standard":
        span = dimension("head_span", rng.uniform(77, 118))
        w = span / 2
        h = dimension("shaft_height", rng.uniform(68, 96))
        depth = dimension("casting_depth", rng.uniform(32, 64))
        radius = dimension(
            "register_r", min(w * rng.uniform(0.49, 0.61), h * 0.38)
        )
        dimension("stem_width", w * rng.uniform(0.88, 1.06))
        dimension("root_width", w * rng.uniform(1.36, 1.62))

        add("""
            half_span = head_span / 2
            half_depth = casting_depth / 2
            stem_x = stem_width / 2
            root_x = root_width / 2
            crown_z = shaft_height + 1.39 * register_r
            shaft_centers = [(0, shaft_height)]

            elevation = (
                cq.Workplane("XZ", origin=(0, casting_depth, 0))
                .moveTo(-root_x, 0)
                .lineTo(root_x, 0)
                .spline([
                    (0.87 * root_x, 0.12 * shaft_height),
                    (1.08 * stem_x, 0.25 * shaft_height),
                    (stem_x, 0.37 * shaft_height),
                    (1.04 * stem_x, 0.47 * shaft_height),
                    (1.24 * stem_x, 0.57 * shaft_height),
                ], includeCurrent=True)
                .spline([
                    (0.78 * half_span, 0.70 * shaft_height),
                    (0.94 * half_span, 0.85 * shaft_height),
                    (half_span, shaft_height),
                    (0.975 * half_span, shaft_height + 0.37 * register_r),
                    (0.86 * half_span, shaft_height + 0.77 * register_r),
                ], includeCurrent=True)
                .spline([
                    (0.64 * half_span, shaft_height + 1.10 * register_r),
                    (0.32 * half_span, shaft_height + 1.31 * register_r),
                    (0, crown_z),
                    (-0.32 * half_span, shaft_height + 1.31 * register_r),
                    (-0.64 * half_span, shaft_height + 1.10 * register_r),
                    (-0.86 * half_span, shaft_height + 0.77 * register_r),
                ], includeCurrent=True)
                .spline([
                    (-0.975 * half_span, shaft_height + 0.37 * register_r),
                    (-half_span, shaft_height),
                    (-0.94 * half_span, 0.85 * shaft_height),
                    (-0.78 * half_span, 0.70 * shaft_height),
                    (-1.24 * stem_x, 0.57 * shaft_height),
                ], includeCurrent=True)
                .spline([
                    (-1.04 * stem_x, 0.47 * shaft_height),
                    (-stem_x, 0.37 * shaft_height),
                    (-1.08 * stem_x, 0.25 * shaft_height),
                    (-0.87 * root_x, 0.12 * shaft_height),
                    (-root_x, 0),
                ], includeCurrent=True)
                .close()
                .extrude(2 * casting_depth)
            )
        """)

        rib_positions = "(-0.72 * stem_x, 0.72 * stem_x)"
        window_center = "0"
        flange_extent = "root_x"

    elif topology == "offset_gooseneck":
        span = dimension("support_span", rng.uniform(102, 151))
        w = span / 2
        h = dimension("shaft_height", rng.uniform(50, 85))
        depth = dimension("casting_depth", rng.uniform(28, 55))
        radius = dimension(
            "register_r", min(w * rng.uniform(0.31, 0.39), h * 0.38)
        )
        dimension("shaft_offset", w * rng.uniform(0.31, 0.405))
        dimension("toe_reach", w * rng.uniform(0.51, 0.65))

        add("""
            half_span = support_span / 2
            half_depth = casting_depth / 2
            crown_z = shaft_height + 1.43 * register_r
            shaft_centers = [(shaft_offset, shaft_height)]
            heel_x = -half_span
            head_right = shaft_offset + 1.42 * register_r
            head_left = shaft_offset - 1.47 * register_r

            elevation = (
                cq.Workplane("XZ", origin=(0, casting_depth, 0))
                .moveTo(heel_x, 0)
                .lineTo(toe_reach, 0)
                .spline([
                    (0.96 * toe_reach, 0.14 * shaft_height),
                    (0.98 * toe_reach, 0.29 * shaft_height),
                    (1.07 * toe_reach, 0.45 * shaft_height),
                    (0.78 * head_right, 0.61 * shaft_height),
                    (0.92 * head_right, 0.79 * shaft_height),
                    (head_right, shaft_height),
                ], includeCurrent=True)
                .spline([
                    (shaft_offset + 1.32 * register_r, shaft_height + 0.55 * register_r),
                    (shaft_offset + 0.98 * register_r, shaft_height + 1.02 * register_r),
                    (shaft_offset + 0.52 * register_r, shaft_height + 1.34 * register_r),
                    (shaft_offset, crown_z),
                    (shaft_offset - 0.59 * register_r, shaft_height + 1.31 * register_r),
                    (shaft_offset - 1.10 * register_r, shaft_height + 0.95 * register_r),
                ], includeCurrent=True)
                .spline([
                    (head_left, shaft_height + 0.36 * register_r),
                    (head_left - 0.065 * half_span, 0.91 * shaft_height),
                    (-0.34 * half_span, 0.69 * shaft_height),
                    (-0.54 * half_span, 0.48 * shaft_height),
                    (-0.76 * half_span, 0.28 * shaft_height),
                    (-0.92 * half_span, 0.12 * shaft_height),
                    (heel_x, 0),
                ], includeCurrent=True)
                .close()
                .extrude(2 * casting_depth)
            )
        """)

        rib_positions = "(-0.385 * half_span, 0.32 * half_span)"
        window_center = "-0.035 * half_span"
        flange_extent = "half_span"

    else:
        span = dimension("bridge_span", rng.uniform(137, 178))
        w = span / 2
        h = dimension("shaft_height", rng.uniform(40, 62))
        depth = dimension("casting_depth", rng.uniform(29, 53))
        radius = dimension(
            "register_r", min(w * rng.uniform(0.235, 0.285), h * 0.39)
        )
        dimension("shaft_pitch", w * rng.uniform(0.96, 1.085))
        dimension("arch_rise", h * rng.uniform(0.325, 0.45))
        dimension("arch_width", w * rng.uniform(0.56, 0.67))

        add("""
            half_span = bridge_span / 2
            half_depth = casting_depth / 2
            journal_x = shaft_pitch / 2
            arch_x = arch_width / 2
            crown_z = shaft_height + 1.41 * register_r
            shaft_centers = [(-journal_x, shaft_height), (journal_x, shaft_height)]

            elevation = (
                cq.Workplane("XZ", origin=(0, casting_depth, 0))
                .moveTo(-half_span, 0)
                .lineTo(-arch_x, 0)
                .spline([
                    (-0.93 * arch_x, 0.35 * arch_rise),
                    (-0.71 * arch_x, 0.72 * arch_rise),
                    (-0.37 * arch_x, 0.935 * arch_rise),
                    (0, arch_rise),
                    (0.37 * arch_x, 0.935 * arch_rise),
                    (0.71 * arch_x, 0.72 * arch_rise),
                    (0.93 * arch_x, 0.35 * arch_rise),
                ], includeCurrent=True)
                .lineTo(arch_x, 0)
                .lineTo(half_span, 0)
                .spline([
                    (0.976 * half_span, 0.18 * shaft_height),
                    (0.922 * half_span, 0.39 * shaft_height),
                    (0.895 * half_span, 0.60 * shaft_height),
                    (0.907 * half_span, 0.82 * shaft_height),
                    (0.915 * half_span, shaft_height),
                    (0.845 * half_span, shaft_height + 0.70 * register_r),
                ], includeCurrent=True)
                .spline([
                    (0.72 * half_span, shaft_height + 1.13 * register_r),
                    (journal_x, crown_z),
                    (0.36 * half_span, shaft_height + 1.22 * register_r),
                    (0.22 * half_span, shaft_height + 0.86 * register_r),
                    (0.10 * half_span, shaft_height + 0.59 * register_r),
                    (0, shaft_height + 0.53 * register_r),
                ], includeCurrent=True)
                .spline([
                    (-0.10 * half_span, shaft_height + 0.59 * register_r),
                    (-0.22 * half_span, shaft_height + 0.86 * register_r),
                    (-0.36 * half_span, shaft_height + 1.22 * register_r),
                    (-journal_x, crown_z),
                    (-0.72 * half_span, shaft_height + 1.13 * register_r),
                    (-0.845 * half_span, shaft_height + 0.70 * register_r),
                ], includeCurrent=True)
                .spline([
                    (-0.915 * half_span, shaft_height),
                    (-0.907 * half_span, 0.82 * shaft_height),
                    (-0.895 * half_span, 0.60 * shaft_height),
                    (-0.922 * half_span, 0.39 * shaft_height),
                    (-0.976 * half_span, 0.18 * shaft_height),
                    (-half_span, 0),
                ], includeCurrent=True)
                .close()
                .extrude(2 * casting_depth)
            )
        """)

        rib_positions = "(-journal_x, journal_x)"
        window_center = None
        flange_extent = "half_span"

    sole_t = dimension("flange_t", rng.uniform(6.4, 10.2))
    mount_d = dimension("mount_d", rng.uniform(5.3, 7.35))
    dimension("flange_edge", sole_t * rng.uniform(0.105, 0.155))
    dimension("rib_t", min(w * rng.uniform(0.065, 0.086), 6.4))
    dimension("rib_rise", h * rng.uniform(0.345, 0.385))
    dimension("register_projection", radius * rng.uniform(0.67, 0.90))
    dimension("shaft_r", radius * rng.uniform(0.37, 0.455))
    dimension("register_edge", radius * rng.uniform(0.036, 0.049))
    dimension("fastener_d", radius * rng.uniform(0.114, 0.137))
    scalar("fastener_count", bolt_count)

    if draft == "waisted":
        dimension("waist_depth", depth * rng.uniform(0.545, 0.625))
        dimension("head_depth", depth * rng.uniform(0.86, 0.965))

        add("""
            waist_y = waist_depth / 2
            head_y = head_depth / 2
            profile_top = crown_z + 0.24 * register_r
            profile_bottom = -0.35 * flange_t
            profile_reach = 1.35 * half_span

            side_outline = [
                (-half_depth, profile_bottom),
                (-0.805 * half_depth, 0.18 * shaft_height),
                (-0.675 * half_depth, 0.345 * shaft_height),
                (-waist_y, 0.515 * shaft_height),
                (-head_y, profile_top),
                (head_y, profile_top),
                (waist_y, 0.515 * shaft_height),
                (0.675 * half_depth, 0.345 * shaft_height),
                (0.805 * half_depth, 0.18 * shaft_height),
                (half_depth, profile_bottom),
            ]
            side_profile = (
                cq.Workplane("YZ", origin=(-profile_reach, 0, 0))
                .polyline(side_outline)
                .close()
                .extrude(2 * profile_reach)
            )
            casting = elevation.intersect(side_profile)
        """)

    elif draft == "forward_rake":
        dimension("throat_depth", depth * rng.uniform(0.575, 0.65))
        dimension("head_setback", depth * rng.uniform(0.065, 0.105))

        add("""
            throat_y = throat_depth / 2
            profile_top = crown_z + 0.24 * register_r
            profile_bottom = -0.35 * flange_t
            profile_reach = 1.35 * half_span
            front_head = 0.86 * half_depth + head_setback
            back_head = 0.86 * half_depth - head_setback

            side_profile = (
                cq.Workplane("YZ", origin=(-profile_reach, 0, 0))
                .moveTo(-half_depth, profile_bottom)
                .lineTo(-0.835 * half_depth, 0.175 * shaft_height)
                .lineTo(-0.715 * half_depth, 0.335 * shaft_height)
                .lineTo(-throat_y, 0.505 * shaft_height)
                .lineTo(-front_head, profile_top)
                .lineTo(back_head, profile_top)
                .lineTo(0.90 * throat_y, 0.49 * shaft_height)
                .lineTo(0.665 * half_depth, 0.315 * shaft_height)
                .lineTo(0.825 * half_depth, 0.15 * shaft_height)
                .lineTo(half_depth, profile_bottom)
                .close()
                .extrude(2 * profile_reach)
            )
            casting = elevation.intersect(side_profile)
        """)

    else:
        dimension("throat_depth", depth * rng.uniform(0.51, 0.585))
        dimension("crown_depth", depth * rng.uniform(0.91, 1.025))

        add("""
            throat_y = throat_depth / 2
            crown_y = crown_depth / 2
            profile_top = crown_z + 0.24 * register_r
            profile_bottom = -0.35 * flange_t
            profile_reach = 1.35 * half_span

            side_outline = [
                (-half_depth, profile_bottom),
                (-0.78 * half_depth, 0.165 * shaft_height),
                (-0.625 * half_depth, 0.325 * shaft_height),
                (-throat_y, 0.475 * shaft_height),
                (-crown_y, profile_top),
                (0.94 * crown_y, profile_top),
                (1.08 * throat_y, 0.535 * shaft_height),
                (0.70 * half_depth, 0.32 * shaft_height),
                (0.845 * half_depth, 0.145 * shaft_height),
                (half_depth, profile_bottom),
            ]
            side_profile = (
                cq.Workplane("YZ", origin=(-profile_reach, 0, 0))
                .polyline(side_outline)
                .close()
                .extrude(2 * profile_reach)
            )
            casting = elevation.intersect(side_profile)
        """)

    if not twin:
        if topology == "mushroom_standard":
            window_w = w * rng.uniform(0.34, 0.43)
        elif offset:
            window_w = w * rng.uniform(0.375, 0.465)
        else:
            window_w = w * rng.uniform(0.42, 0.54)

        dimension("relief_width", window_w)
        dimension("relief_height", h * rng.uniform(0.215, 0.255))

        if web_feature == "arched_window":
            add(f"""
                relief_x = {window_center}
                relief_base = 0.135 * shaft_height
                relief_a = relief_width / 2

                window = (
                    cq.Workplane("XZ", origin=(relief_x, casting_depth, relief_base))
                    .moveTo(-relief_a, 0)
                    .lineTo(relief_a, 0)
                    .spline([
                        (0.995 * relief_a, 0.19 * relief_height),
                        (0.96 * relief_a, 0.38 * relief_height),
                        (0.87 * relief_a, 0.56 * relief_height),
                        (0.72 * relief_a, 0.735 * relief_height),
                        (0.53 * relief_a, 0.865 * relief_height),
                    ], includeCurrent=True)
                    .spline([
                        (0.27 * relief_a, 0.965 * relief_height),
                        (0, relief_height),
                        (-0.27 * relief_a, 0.965 * relief_height),
                        (-0.53 * relief_a, 0.865 * relief_height),
                        (-0.72 * relief_a, 0.735 * relief_height),
                    ], includeCurrent=True)
                    .spline([
                        (-0.87 * relief_a, 0.56 * relief_height),
                        (-0.96 * relief_a, 0.38 * relief_height),
                        (-0.995 * relief_a, 0.19 * relief_height),
                        (-relief_a, 0.085 * relief_height),
                        (-relief_a, 0),
                    ], includeCurrent=True)
                    .close()
                    .extrude(2 * casting_depth)
                )
                casting = casting.cut(window)
            """)

        elif web_feature == "kidney_window":
            add(f"""
                relief_x = {window_center}
                relief_z = 0.265 * shaft_height
                relief_a = relief_width / 2
                relief_b = relief_height / 2

                window = (
                    cq.Workplane("XZ", origin=(relief_x, casting_depth, relief_z))
                    .moveTo(-relief_a, -0.12 * relief_b)
                    .spline([
                        (-0.91 * relief_a, -0.58 * relief_b),
                        (-0.63 * relief_a, -0.91 * relief_b),
                        (-0.30 * relief_a, -relief_b),
                        (0, -0.935 * relief_b),
                        (0.36 * relief_a, -0.82 * relief_b),
                        (0.72 * relief_a, -0.68 * relief_b),
                    ], includeCurrent=True)
                    .spline([
                        (0.925 * relief_a, -0.42 * relief_b),
                        (relief_a, -0.035 * relief_b),
                        (0.94 * relief_a, 0.38 * relief_b),
                        (0.765 * relief_a, 0.73 * relief_b),
                        (0.51 * relief_a, 0.925 * relief_b),
                    ], includeCurrent=True)
                    .spline([
                        (0.20 * relief_a, relief_b),
                        (-0.13 * relief_a, 0.95 * relief_b),
                        (-0.46 * relief_a, 0.81 * relief_b),
                        (-0.745 * relief_a, 0.59 * relief_b),
                        (-0.94 * relief_a, 0.265 * relief_b),
                        (-relief_a, -0.12 * relief_b),
                    ], includeCurrent=True)
                    .close()
                    .extrude(2 * casting_depth)
                )
                casting = casting.cut(window)
            """)

        else:
            dimension("pocket_floor", depth * rng.uniform(0.075, 0.135))

            add(f"""
                relief_x = {window_center}
                relief_z = 0.265 * shaft_height
                relief_a = relief_width / 2
                relief_b = relief_height / 2

                web_pocket = (
                    cq.Workplane("XZ", origin=(relief_x, -pocket_floor, relief_z))
                    .moveTo(-0.78 * relief_a, -relief_b)
                    .lineTo(0.78 * relief_a, -relief_b)
                    .spline([
                        (0.915 * relief_a, -0.85 * relief_b),
                        (relief_a, -0.53 * relief_b),
                        (0.98 * relief_a, -0.13 * relief_b),
                        (0.86 * relief_a, 0.33 * relief_b),
                        (0.63 * relief_a, 0.71 * relief_b),
                    ], includeCurrent=True)
                    .spline([
                        (0.32 * relief_a, 0.93 * relief_b),
                        (0, relief_b),
                        (-0.32 * relief_a, 0.93 * relief_b),
                        (-0.63 * relief_a, 0.71 * relief_b),
                        (-0.86 * relief_a, 0.33 * relief_b),
                    ], includeCurrent=True)
                    .spline([
                        (-0.98 * relief_a, -0.13 * relief_b),
                        (-relief_a, -0.53 * relief_b),
                        (-0.955 * relief_a, -0.74 * relief_b),
                        (-0.885 * relief_a, -0.91 * relief_b),
                        (-0.78 * relief_a, -relief_b),
                    ], includeCurrent=True)
                    .close()
                    .extrude(casting_depth)
                )
                casting = casting.cut(web_pocket)
            """)

    flange_operation = (
        '.faces("<Z").edges().fillet(flange_edge)'
        if flange_finish == "rolled_flange"
        else '.faces("<Z").edges().chamfer(flange_edge)'
    )

    if offset:
        add(f"""
            flange_left = half_span + 2.65 * mount_d
            flange_right = toe_reach + 2.65 * mount_d
            flange_y = 1.39 * half_depth + 1.38 * mount_d
            wing_y = half_depth + 1.29 * mount_d
            flange_top = 0.13 * flange_t
            overrun = 0.32 * flange_t

            flange_outline = [
                (-flange_left, -wing_y),
                (-0.69 * half_span, -flange_y),
                (0.69 * toe_reach, -flange_y),
                (flange_right, -wing_y),
                (flange_right, wing_y),
                (0.69 * toe_reach, flange_y),
                (-0.69 * half_span, flange_y),
                (-flange_left, wing_y),
            ]
            flange = (
                cq.Workplane("XY", origin=(0, 0, -flange_t))
                .polyline(flange_outline)
                .close()
                .extrude(flange_t + flange_top)
                {flange_operation}
            )

            mount_xs = (-flange_left + 1.32 * mount_d, flange_right - 1.32 * mount_d)
            mount_y = 0.65 * half_depth
            mounting_points = [(x, y) for x in mount_xs for y in (-mount_y, mount_y)]
        """)

    else:
        add(f"""
            flange_x = {flange_extent} + 2.65 * mount_d
            flange_y = 1.39 * half_depth + 1.38 * mount_d
            wing_y = half_depth + 1.29 * mount_d
            shoulder_x = 0.71 * {flange_extent}
            flange_top = 0.13 * flange_t
            overrun = 0.32 * flange_t

            flange_outline = [
                (-flange_x, -wing_y),
                (-shoulder_x, -flange_y),
                (shoulder_x, -flange_y),
                (flange_x, -wing_y),
                (flange_x, wing_y),
                (shoulder_x, flange_y),
                (-shoulder_x, flange_y),
                (-flange_x, wing_y),
            ]
            flange = (
                cq.Workplane("XY", origin=(0, 0, -flange_t))
                .polyline(flange_outline)
                .close()
                .extrude(flange_t + flange_top)
                {flange_operation}
            )

            mount_x = flange_x - 1.32 * mount_d
            mount_y = 0.65 * half_depth
            mounting_points = [
                (sx * mount_x, sy * mount_y)
                for sx in (-1, 1)
                for sy in (-1, 1)
            ]
        """)

    if mounting == "counterbored_mounts":
        dimension("mount_head_d", mount_d * rng.uniform(1.61, 1.79))
        dimension("mount_head_depth", sole_t * rng.uniform(0.32, 0.435))

        add("""
            flange = (
                flange.faces(">Z").workplane()
                .pushPoints(mounting_points)
                .cboreHole(mount_d, mount_head_d, mount_head_depth)
            )
        """)

    elif mounting == "countersunk_mounts":
        dimension("mount_sink_d", mount_d * rng.uniform(1.65, 1.85))

        add("""
            flange = (
                flange.faces(">Z").workplane()
                .pushPoints(mounting_points)
                .cskHole(mount_d, mount_sink_d, 90)
            )
        """)

    else:
        dimension("slot_length", mount_d * rng.uniform(1.65, 1.96))

        add("""
            slots = (
                cq.Workplane("XY", origin=(0, 0, -flange_t - overrun))
                .pushPoints(mounting_points)
                .slot2D(slot_length, mount_d, 90)
                .extrude(flange_t + flange_top + 2 * overrun)
            )
            flange = flange.cut(slots)
        """)

    if gussets == "curved_gussets":
        add(f"""
            rib_positions = {rib_positions}
            rib_root = 0.36 * half_depth
            rib_toe = flange_y - 0.77 * mount_d
            toe_z = flange_top + 0.31 * flange_t
            rib_run = rib_toe - rib_root
            rib_lift = rib_rise - toe_z

            for x in rib_positions:
                rib = (
                    cq.Workplane("YZ", origin=(x - rib_t / 2, 0, 0))
                    .moveTo(-rib_toe, 0)
                    .lineTo(rib_toe, 0)
                    .lineTo(rib_toe, toe_z)
                    .spline([
                        (rib_root + 0.80 * rib_run, toe_z + 0.085 * rib_lift),
                        (rib_root + 0.59 * rib_run, toe_z + 0.245 * rib_lift),
                        (rib_root + 0.39 * rib_run, toe_z + 0.455 * rib_lift),
                        (rib_root + 0.19 * rib_run, toe_z + 0.71 * rib_lift),
                        (rib_root, rib_rise),
                    ], includeCurrent=True)
                    .lineTo(-rib_root, rib_rise)
                    .spline([
                        (-rib_root - 0.19 * rib_run, toe_z + 0.71 * rib_lift),
                        (-rib_root - 0.39 * rib_run, toe_z + 0.455 * rib_lift),
                        (-rib_root - 0.59 * rib_run, toe_z + 0.245 * rib_lift),
                        (-rib_root - 0.80 * rib_run, toe_z + 0.085 * rib_lift),
                        (-rib_toe, toe_z),
                    ], includeCurrent=True)
                    .close()
                    .extrude(rib_t)
                )
                flange = flange.union(rib)

            body = casting.union(flange)
        """)

    else:
        add(f"""
            rib_positions = {rib_positions}
            rib_root = 0.35 * half_depth
            rib_toe = flange_y - 0.77 * mount_d
            toe_z = flange_top + 0.33 * flange_t

            rib_outline = [
                (-rib_toe, 0),
                (rib_toe, 0),
                (rib_toe, toe_z),
                (rib_root, rib_rise),
                (-rib_root, rib_rise),
                (-rib_toe, toe_z),
            ]
            for x in rib_positions:
                rib = (
                    cq.Workplane("YZ", origin=(x - rib_t / 2, 0, 0))
                    .polyline(rib_outline)
                    .close()
                    .extrude(rib_t)
                )
                flange = flange.union(rib)

            body = casting.union(flange)
        """)

    finish_method = (
        "fillet" if register_finish == "radiused_register" else "chamfer"
    )

    if architecture == "opposed_registers":
        dimension("rear_projection", radius * rng.uniform(0.26, 0.46))

        add(f"""
            front_y = -half_depth - register_projection
            rear_y = half_depth + rear_projection

            registers = (
                cq.Workplane("XZ", origin=(0, rear_y, 0))
                .pushPoints(shaft_centers)
                .circle(register_r)
                .extrude(rear_y - front_y)
                .faces("<Y or >Y").edges().{finish_method}(register_edge)
            )
        """)

    elif architecture == "octagonal_cap":
        add("""
            front_y = -half_depth - register_projection

            registers = (
                cq.Workplane("XZ")
                .pushPoints(shaft_centers)
                .polygon(8, 2 * register_r)
                .extrude(-front_y)
                .faces("<Y").edges().chamfer(register_edge)
            )
        """)

    else:
        add(f"""
            front_y = -half_depth - register_projection

            registers = (
                cq.Workplane("XZ")
                .pushPoints(shaft_centers)
                .circle(register_r)
                .extrude(-front_y)
                .faces("<Y").edges().{finish_method}(register_edge)
            )
        """)

    if architecture == "octagonal_cap":
        add("""
            bolt_circle_r = 0.715 * register_r
            fastener_points = []
            for x, z in shaft_centers:
                for i in range(fastener_count):
                    angle = 2 * math.pi * i / fastener_count
                    fastener_points.append((
                        x + bolt_circle_r * math.cos(angle),
                        z + bolt_circle_r * math.sin(angle),
                    ))
        """)
    else:
        add("""
            bolt_circle_r = 0.745 * register_r
            fastener_points = []
            for x, z in shaft_centers:
                for i in range(fastener_count):
                    angle = 2 * math.pi * (i + 0.5) / fastener_count
                    fastener_points.append((
                        x + bolt_circle_r * math.cos(angle),
                        z + bolt_circle_r * math.sin(angle),
                    ))
        """)

    if fasteners == "recessed_fasteners":
        dimension("fastener_head_d", radius * rng.uniform(0.185, 0.214))
        dimension("fastener_seat", radius * rng.uniform(0.071, 0.096))

        add("""
            fastener_depth = 0.345 * register_projection

            registers = (
                registers.faces("<Y").workplane()
                .pushPoints(fastener_points)
                .cboreHole(
                    fastener_d,
                    fastener_head_d,
                    fastener_seat,
                    depth=fastener_depth,
                )
            )
        """)
    else:
        add("""
            fastener_depth = 0.37 * register_projection

            registers = (
                registers.faces("<Y").workplane()
                .pushPoints(fastener_points)
                .hole(fastener_d, depth=fastener_depth)
            )
        """)

    if oil_boss:
        dimension("oil_boss_r", radius * rng.uniform(0.138, 0.167))
        dimension("oil_drill_r", radius * rng.uniform(0.052, 0.071))
        dimension("oil_reach", radius * rng.uniform(1.29, 1.48))
        scalar("oil_angle", rng.uniform(19, 34))

        if twin:
            oil_center = "journal_x"
        elif offset:
            oil_center = "shaft_offset"
        else:
            oil_center = "0"

        add(f"""
            oil_tilt = math.radians(oil_angle)
            oil_axis = (math.sin(oil_tilt), 0, math.cos(oil_tilt))
            oil_y = -half_depth - 0.325 * register_projection
            oil_plane = cq.Plane(
                origin=({oil_center}, oil_y, shaft_height),
                xDir=(0, 1, 0),
                normal=oil_axis,
            )

            oil_boss = (
                cq.Workplane(oil_plane)
                .circle(oil_boss_r)
                .extrude(oil_reach)
            )
            oil_passage = (
                cq.Workplane(oil_plane)
                .circle(oil_drill_r)
                .extrude(oil_reach + overrun)
            )
            registers = registers.union(oil_boss).cut(oil_passage)
        """)

    add("""
        body = body.union(registers)
    """)

    if architecture == "opposed_registers":
        add("""
            drill_start = rear_y + overrun
            drill_length = drill_start - front_y + overrun
        """)
    else:
        add("""
            drill_start = casting_depth + overrun
            drill_length = drill_start - front_y + overrun
        """)

    if stepped_seat:
        dimension("seat_r", radius * rng.uniform(0.525, 0.575))
        dimension("seat_depth", radius * rng.uniform(0.135, 0.205))

        add("""
            shaft_bores = (
                cq.Workplane("XZ", origin=(0, drill_start, 0))
                .pushPoints(shaft_centers)
                .circle(shaft_r)
                .extrude(drill_length)
            )
            body = body.cut(shaft_bores)

            bearing_seats = (
                cq.Workplane("XZ", origin=(0, front_y - overrun, 0))
                .pushPoints(shaft_centers)
                .circle(seat_r)
                .extrude(-(seat_depth + overrun))
            )
            result = body.cut(bearing_seats)
        """)
    else:
        add("""
            shaft_bores = (
                cq.Workplane("XZ", origin=(0, drill_start, 0))
                .pushPoints(shaft_centers)
                .circle(shaft_r)
                .extrude(drill_length)
            )
            result = body.cut(shaft_bores)
        """)

    features = [
        mounting,
        gussets,
        web_feature,
        fasteners,
        f"{bolt_count}_bolt_pattern",
    ]
    if stepped_seat:
        features.append("stepped_shaft_seat")
    if oil_boss:
        features.append("angled_oil_boss")

    branch_config = (
        topology,
        draft,
        architecture,
        tuple(sorted(features)),
        flange_finish,
        register_finish,
    )

    code = (
        "import cadquery as cq\n"
        "import math\n\n"
        + "\n".join(constants)
        + "\n\n"
        + "\n\n".join(blocks)
        + "\n"
    )
    return code, linear_params, {"branch_config": branch_config}
