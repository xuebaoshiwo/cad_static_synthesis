from textwrap import dedent


GRAMMAR_META = {
    "grammar_id": "g22_def_bench_industrial_bridge",
    "family": "inclined spindle support bridge",
    "regime": "hard_tier",
    "target_tier": "01_oblique_multi_axis",
    "target_aspect": None,
    "description": "Machined gantry bridges with inclined bearing housings, stepped spindle seats, mounting feet and transverse service ports.",
    "layers": {
        "L1_base_topology": [
            "portal_bridge",
            "longitudinal_channel",
            "flared_plinth",
            "stepped_saddle",
        ],
        "L2_architecture": [
            "splayed_twin",
            "compound_four_post",
            "central_inclined_cartridge",
        ],
        "L3_features": [
            "socket_counterbores",
            "housing_register",
            "transverse_ports",
            "foot_counterbores",
            "dowel_pair",
        ],
        "L4_edge_treatments": [
            "milled_breaks",
            "radiused_stock",
            "beveled_socket_rims",
            "rounded_socket_rims",
        ],
    },
}


def _fmt(value):
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _block(source):
    return dedent(source).strip()


def sample_variant(rng) -> tuple[str, list[str], dict]:
    topology = rng.choice(GRAMMAR_META["layers"]["L1_base_topology"])
    architecture = rng.choice(GRAMMAR_META["layers"]["L2_architecture"])
    stock_finish = rng.choice(("milled_breaks", "radiused_stock"))
    rim_finish = rng.choice(("beveled_socket_rims", "rounded_socket_rims"))

    features = set()
    for name, probability in (
        ("socket_counterbores", 0.72),
        ("housing_register", 0.64),
        ("transverse_ports", 0.76),
        ("foot_counterbores", 0.63),
        ("dowel_pair", 0.53),
    ):
        if rng.random() < probability:
            features.add(name)

    if architecture == "central_inclined_cartridge":
        features.add("transverse_ports")
        features.add("socket_counterbores")
        features.add("foot_counterbores")

    if len(features) < 2:
        features.add("transverse_ports")
        features.add("housing_register")

    width = rng.uniform(63.0, 100.0)
    if architecture == "central_inclined_cartridge":
        span = width * rng.uniform(1.08, 1.63)
        radius = min(0.365 * width, 0.29 * span)
        reach = radius * rng.uniform(1.45, 2.42)
        inclination = rng.uniform(27.0, 42.0)
        azimuth = rng.uniform(24.0, 56.0)
        sides = rng.choice((8, 10, 12))
    elif architecture == "compound_four_post":
        span = width * rng.uniform(1.13, 1.83)
        radius = min(0.151 * span, 0.181 * width)
        reach = radius * rng.uniform(1.65, 2.85)
        inclination = rng.uniform(25.0, 41.0)
        azimuth = rng.uniform(27.0, 53.0)
        sides = rng.choice((6, 8))
    else:
        span = width * rng.uniform(1.32, 2.12)
        radius = min(0.181 * span, 0.312 * width)
        reach = radius * rng.uniform(1.4, 2.56)
        inclination = rng.uniform(26.0, 42.0)
        azimuth = rng.uniform(18.0, 42.0)
        sides = rng.choice((8, 10))

    deck = radius * rng.uniform(1.52, 1.78)
    dimensions = {}
    angles = {}
    sections = []

    if topology == "portal_bridge":
        dimensions.update(
            span=span,
            width=width,
            deck_thickness=deck,
            leg_height=width * rng.uniform(0.28, 0.67),
            throat_width=span * rng.uniform(0.39, 0.54),
        )
        base = _block('''
            half_span = span / 2
            half_width = width / 2
            bottom = -deck_thickness - leg_height
            throat = throat_width / 2
            haunch = min(0.24 * leg_height, 0.16 * throat_width)
            bridge_section = [
                (-half_span, 0), (half_span, 0),
                (half_span, bottom), (throat, bottom),
                (throat, -deck_thickness - haunch),
                (throat - haunch, -deck_thickness),
                (-throat + haunch, -deck_thickness),
                (-throat, -deck_thickness - haunch),
                (-throat, bottom), (-half_span, bottom),
            ]
            body = (cq.Workplane("XZ", origin=(0, half_width, 0))
                    .polyline(bridge_section).close().extrude(width))
        ''')
        edge_axis = "Y"
        foot_x = "0.40 * span"
        foot_y = "0.31 * width"
        foot_depth = "0.64 * leg_height"
        port_x = "0.31 * span"
    elif topology == "longitudinal_channel":
        dimensions.update(
            width=width,
            runner_depth=width * rng.uniform(0.25, 0.61),
            span=span,
            deck_thickness=deck,
            channel_width=width * rng.uniform(0.35, 0.53),
        )
        base = _block('''
            half_width = width / 2
            bottom = -deck_thickness - runner_depth
            opening = channel_width / 2
            shoulder = min(0.26 * runner_depth, 0.16 * channel_width)
            runner_section = [
                (-half_width, 0), (half_width, 0),
                (half_width, bottom), (opening, bottom),
                (opening, -deck_thickness - shoulder),
                (opening - shoulder, -deck_thickness),
                (-opening + shoulder, -deck_thickness),
                (-opening, -deck_thickness - shoulder),
                (-opening, bottom), (-half_width, bottom),
            ]
            body = (cq.Workplane("YZ", origin=(-span / 2, 0, 0))
                    .polyline(runner_section).close().extrude(span))
        ''')
        edge_axis = "X"
        foot_x = "0.34 * span"
        foot_y = "0.39 * width"
        foot_depth = "0.66 * runner_depth"
        port_x = "0.28 * span"
    elif topology == "flared_plinth":
        dimensions.update(
            deck_thickness=deck,
            span=span,
            base_spread=span * rng.uniform(0.075, 0.19),
            width=width,
            plinth_height=width * rng.uniform(0.17, 0.41),
        )
        base = _block('''
            half_span = span / 2
            foot_end = half_span + base_spread
            bottom = -deck_thickness - plinth_height
            flange_top = bottom + 0.32 * plinth_height
            plinth_section = [
                (-half_span, 0), (half_span, 0),
                (half_span, -deck_thickness),
                (foot_end, flange_top), (foot_end, bottom),
                (-foot_end, bottom), (-foot_end, flange_top),
                (-half_span, -deck_thickness),
            ]
            body = (cq.Workplane("XZ", origin=(0, width / 2, 0))
                    .polyline(plinth_section).close().extrude(width))
        ''')
        edge_axis = "Y"
        foot_x = "0.43 * span + 0.26 * base_spread"
        foot_y = "0.32 * width"
        foot_depth = "0.48 * plinth_height"
        port_x = "0.30 * span"
    else:
        dimensions.update(
            span=span,
            pedestal_width=width * rng.uniform(0.51, 0.69),
            pedestal_drop=width * rng.uniform(0.24, 0.54),
            deck_thickness=deck,
            width=width,
        )
        base = _block('''
            half_width = width / 2
            pedestal = pedestal_width / 2
            bottom = -deck_thickness - pedestal_drop
            toe = min(0.19 * pedestal_drop, 0.10 * pedestal_width)
            saddle_section = [
                (-half_width, 0), (half_width, 0),
                (half_width, -deck_thickness),
                (pedestal, -deck_thickness),
                (pedestal, bottom + toe),
                (pedestal - toe, bottom),
                (-pedestal + toe, bottom),
                (-pedestal, bottom + toe),
                (-pedestal, -deck_thickness),
                (-half_width, -deck_thickness),
            ]
            body = (cq.Workplane("YZ", origin=(-span / 2, 0, 0))
                    .polyline(saddle_section).close().extrude(span))
        ''')
        edge_axis = "X"
        foot_x = "0.35 * span"
        foot_y = "0.29 * pedestal_width"
        foot_depth = "0.58 * pedestal_drop"
        port_x = "0.30 * span"

    dimensions["stock_edge"] = rng.uniform(0.65, 1.25)
    stock_method = "chamfer" if stock_finish == "milled_breaks" else "fillet"
    sections.append(base + f'\nbody = body.edges("|{edge_axis}").{stock_method}(stock_edge)')

    dimensions.update(
        housing_radius=radius,
        housing_reach=reach,
        spindle_d=radius * rng.uniform(0.60, 0.79),
        seat_depth=radius * rng.uniform(0.20, 0.32),
        retaining_d=radius * rng.uniform(0.115, 0.145),
        rim_break=radius * rng.uniform(0.035, 0.057),
    )
    angles.update(inclination=inclination, azimuth=azimuth)

    if architecture == "splayed_twin":
        dimensions["housing_pitch"] = span * rng.uniform(0.415, 0.466)
        layout = rng.choice(("opposed", "parallel_yaw"))
        y_component = "side * ny" if layout == "opposed" else "ny"
        x_direction = "-side * sa" if layout == "opposed" else "-sa"
        layout_code = _block(f'''
            for side in (-1, 1):
                root = (side * housing_pitch / 2, 0, 0)
                axis = (side * nx, {y_component}, ct)
                tangent = ({x_direction}, side * ca, 0)
        ''')
        bolt_count = 4
    elif architecture == "compound_four_post":
        dimensions.update(
            row_pitch=span * rng.uniform(0.418, 0.468),
            rail_pitch=width * rng.uniform(0.439, 0.474),
        )
        layout = "four_quadrants"
        layout_code = _block('''
            stations = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
            for sx, sy in stations:
                root = (sx * row_pitch / 2, sy * rail_pitch / 2, 0)
                axis = (sx * nx, sy * ny, ct)
                tangent = (-sy * sa, sx * ca, 0)
        ''')
        bolt_count = 3 if sides == 6 else 4
    else:
        layout = rng.choice(("forward_cartridge", "reverse_cartridge"))
        sign = "" if layout == "forward_cartridge" else "-"
        layout_code = _block(f'''
            root = (0, 0, 0)
            axis = ({sign}nx, ny, ct)
            tangent = (-sa, {sign}ca, 0)
        ''')
        bolt_count = 6 if sides == 12 else 5 if sides == 10 else 4

    sections.append(_block('''
        tilt = math.radians(inclination)
        yaw = math.radians(azimuth)
        st, ct = math.sin(tilt), math.cos(tilt)
        sa, ca = math.sin(yaw), math.cos(yaw)
        nx, ny = st * ca, st * sa
        embedment = 0.98 * housing_radius
        overrun = 0.06 * housing_radius
        bolt_circle = 0.685 * housing_radius
    '''))

    rim_method = "chamfer" if rim_finish == "beveled_socket_rims" else "fillet"
    machining = _block(f'''
        face_center = tuple(p + housing_reach * n for p, n in zip(root, axis))
        mounting_plane = cq.Plane(origin=face_center, xDir=tangent, normal=axis)
        housing = (cq.Workplane(mounting_plane)
                   .polygon({sides}, 2 * housing_radius)
                   .extrude(-housing_reach - embedment))
        face_selector = cq.selectors.DirectionSelector(cq.Vector(*axis))
        housing = housing.faces(face_selector).edges().{rim_method}(rim_break)
        body = body.union(housing)
        tools = cq.Workplane(mounting_plane).workplane(offset=overrun)
        spindle = tools.circle(spindle_d / 2).extrude(-housing_reach - overrun - 0.28 * housing_radius)
        body = body.cut(spindle)
        seat = tools.circle(0.49 * housing_radius).extrude(-seat_depth - overrun)
        body = body.cut(seat)
    ''')

    if "housing_register" in features:
        machining += "\n" + _block('''
            register = (tools.circle(0.555 * housing_radius)
                        .extrude(-0.38 * seat_depth - overrun))
            body = body.cut(register)
        ''')

    machining += "\n" + _block(f'''
        bolt_points = [
            (bolt_circle * math.cos(2 * math.pi * i / {bolt_count}),
             bolt_circle * math.sin(2 * math.pi * i / {bolt_count}))
            for i in range({bolt_count})
        ]
        retaining_holes = (tools.pushPoints(bolt_points).circle(retaining_d / 2)
                           .extrude(-0.54 * housing_radius - overrun))
        body = body.cut(retaining_holes)
    ''')

    if "socket_counterbores" in features:
        machining += "\n" + _block('''
            screw_seats = (tools.pushPoints(bolt_points).circle(0.76 * retaining_d)
                           .extrude(-0.12 * housing_radius - overrun))
            body = body.cut(screw_seats)
        ''')

    if architecture != "central_inclined_cartridge":
        machining = "\n".join("    " + line if line else "" for line in machining.splitlines())
    sections.append(layout_code + "\n" + machining)

    dimensions["mount_d"] = min(width * rng.uniform(0.057, 0.073), 6.4)
    sections.append(_block(f'''
        foot_x = {foot_x}
        foot_y = {foot_y}
        mounting_depth = {foot_depth}
        feet = [(x, y) for x in (-foot_x, foot_x) for y in (-foot_y, foot_y)]
        sole = cq.Workplane("XY", origin=(0, 0, bottom - overrun))
        mounts = (sole.pushPoints(feet).circle(mount_d / 2)
                  .extrude(mounting_depth + overrun))
        body = body.cut(mounts)
    '''))

    if "foot_counterbores" in features:
        sections.append(_block('''
            head_seats = (sole.pushPoints(feet).circle(0.81 * mount_d)
                          .extrude(0.36 * mounting_depth + overrun))
            body = body.cut(head_seats)
        '''))

    if "dowel_pair" in features:
        dimensions["dowel_d"] = width * rng.uniform(0.038, 0.052)
        if topology == "longitudinal_channel":
            dowel_points = "[(0, -foot_y), (0, foot_y)]"
        else:
            dowel_points = "[(-foot_x, 0), (foot_x, 0)]"
        sections.append(_block(f'''
            locator_points = {dowel_points}
            locators = (sole.pushPoints(locator_points).circle(dowel_d / 2)
                        .extrude(0.73 * mounting_depth + overrun))
            body = body.cut(locators)
        '''))

    if "transverse_ports" in features:
        dimensions["port_d"] = radius * rng.uniform(0.265, 0.39)
        port_style = rng.choice(("paired_service", "stepped_crossfeed"))
        if port_style == "paired_service":
            sections.append(_block(f'''
                port_station = {port_x}
                port_z = -0.53 * deck_thickness
                service_points = [(-port_station, port_z), (port_station, port_z)]
                for side in (-1, 1):
                    side_face = cq.Workplane("XZ", origin=(0, side * (width / 2 + overrun), 0))
                    ports = (side_face.pushPoints(service_points).circle(port_d / 2)
                             .extrude(side * (0.19 * width + overrun)))
                    body = body.cut(ports)
                    spotfaces = (side_face.pushPoints(service_points).circle(0.76 * port_d)
                                 .extrude(side * (0.055 * width + overrun)))
                    body = body.cut(spotfaces)
            '''))
        else:
            sections.append(_block(f'''
                feed_offset = {port_x}
                port_z = -0.58 * deck_thickness
                feed_points = [(-feed_offset, port_z), (feed_offset, port_z)]
                front = cq.Workplane("XZ", origin=(0, width / 2 + overrun, 0))
                feeds = (front.pushPoints(feed_points).circle(port_d / 2)
                         .extrude(width + 2 * overrun))
                body = body.cut(feeds)
                inlets = (front.pushPoints(feed_points).circle(0.79 * port_d)
                          .extrude(0.17 * width + overrun))
                body = body.cut(inlets)
            '''))
    else:
        port_style = "none"

    if architecture == "central_inclined_cartridge":
        dimensions["key_width"] = radius * rng.uniform(0.13, 0.19)
        sections.append(_block('''
            key_center = spindle_d / 2 + 0.025 * housing_radius
            keyway = (cq.Workplane(mounting_plane).workplane(offset=overrun)
                      .center(key_center, 0).rect(0.15 * housing_radius, key_width)
                      .extrude(-0.86 * housing_reach - overrun))
            body = body.cut(keyway)
        '''))

    declarations = [f"{name} = {_fmt(value)}" for name, value in dimensions.items()]
    declarations.extend(f"{name} = {_fmt(value)}" for name, value in angles.items())
    code = "\n\n".join([
        "import cadquery as cq\nimport math",
        "\n".join(declarations),
        *sections,
        "result = body",
    ]) + "\n"
    branch_tuple = (
        topology,
        architecture,
        layout,
        sides,
        tuple(sorted(features)),
        port_style,
        stock_finish,
        rim_finish,
    )
    return code, list(dimensions), {"branch_config": branch_tuple}
