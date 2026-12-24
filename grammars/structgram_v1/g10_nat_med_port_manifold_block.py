from textwrap import dedent


GRAMMAR_META = {
    "grammar_id": "g10_nat_med_port_manifold_block",
    "family": "Vented shrouds and port manifold blocks",
    "regime": "natural",
    "target_tier": None,
    "target_aspect": "medium",
    "description": "Flanged ventilation housings and distribution manifolds with supported hubs, grilles, recessed port chambers and integral mounting lands.",
    "layers": {
        "L1_base_topology": [
            "square_frame",
            "lugged_drum",
            "obround_block",
            "hexagonal_flange",
        ],
        "L2_architecture": [
            "radial_spider",
            "parallel_grille",
            "port_plenum",
            "stepped_throat",
        ],
        "L3_features": [
            "raised_mounting_lands",
            "counterbored_fasteners",
            "inlet_register",
            "bearing_recess",
            "central_feed",
            "annular_seal_groove",
            "cross_stay",
            "twin_service_ports",
        ],
        "L4_edge_treatments": [
            "rounded_corners",
            "clipped_corners",
            "rim_chamfer",
            "rim_round",
        ],
    },
}


def _fmt(value):
    return f"{value:.2f}".rstrip("0").rstrip(".")


def sample_variant(rng) -> tuple[str, list[str], dict]:
    base = rng.choice(GRAMMAR_META["layers"]["L1_base_topology"])
    architecture = rng.choice(GRAMMAR_META["layers"]["L2_architecture"])
    dimensions = {}
    constants = {}
    sections = []
    features = []
    structure = []
    imports = ["import cadquery as cq"]

    def dimension(name, value):
        dimensions[name] = _fmt(value)

    def emit(source):
        sections.append(dedent(source).strip())

    radius = rng.uniform(34.0, 67.0)
    if base == "obround_block":
        length_ratio = rng.uniform(2.85, 3.65)
        depth = radius * length_ratio * rng.uniform(0.185, 0.335)
    elif base == "lugged_drum":
        depth = radius * rng.uniform(0.48, 0.96)
    else:
        depth = radius * rng.uniform(0.39, 0.78)

    raised_lands = rng.random() < 0.53
    counterbores = rng.random() < 0.61
    register = architecture != "stepped_throat" and rng.random() < 0.53
    seal_groove = architecture == "stepped_throat" and rng.random() < 0.58
    service_ports = base == "obround_block" and rng.random() < 0.65

    if base == "square_frame":
        dimension("frame_width", 2 * radius)
        dimension("frame_depth", depth)
        corner_style = rng.choice(("rounded_corners", "clipped_corners"))
        if corner_style == "rounded_corners":
            dimension("corner_radius", radius * rng.uniform(0.18, 0.32))
            emit('''
                body = cq.Workplane("XY").rect(frame_width, frame_width).extrude(frame_depth)
                body = body.edges("|Z").fillet(corner_radius)
            ''')
        else:
            dimension("corner_cut", radius * rng.uniform(0.15, 0.25))
            emit('''
                body = cq.Workplane("XY").rect(frame_width, frame_width).extrude(frame_depth)
                body = body.edges("|Z").chamfer(corner_cut)
            ''')
        dimension("mount_pitch", radius * rng.uniform(1.46, 1.57))
        emit('''
            half_pitch = mount_pitch / 2
            mounts = [(x, y) for x in (-half_pitch, half_pitch)
                             for y in (-half_pitch, half_pitch)]
        ''')
        depth_name = "frame_depth"
        mount_limit = 0.135
        throat_limit = 0.79

    elif base == "lugged_drum":
        imports.append("import math")
        dimension("barrel_diameter", 2 * radius)
        dimension("barrel_depth", depth)
        dimension("lug_diameter", radius * rng.uniform(0.42, 0.53))
        dimension("lug_pitch_diameter", radius * rng.uniform(2.06, 2.19))
        lug_count = rng.choice((3, 4, 5, 6))
        constants["lug_count"] = lug_count
        structure.append(("lugs", lug_count))
        corner_style = rng.choice(("rim_chamfer", "rim_round"))
        dimension("rim_break", radius * rng.uniform(0.018, 0.035))
        edge_method = "chamfer" if corner_style == "rim_chamfer" else "fillet"
        emit(f'''
            body = cq.Workplane("XY").circle(barrel_diameter / 2).extrude(barrel_depth)
            body = body.faces("<Z").edges().{edge_method}(rim_break)
        ''')
        emit('''
            lug_pitch_radius = lug_pitch_diameter / 2
            mounts = []
            for index in range(lug_count):
                angle = 2 * math.pi * index / lug_count
                mounts.append((lug_pitch_radius * math.cos(angle),
                               lug_pitch_radius * math.sin(angle)))

            lugs = (cq.Workplane("XY").pushPoints(mounts)
                    .circle(lug_diameter / 2).extrude(barrel_depth))
            body = body.union(lugs)
        ''')
        depth_name = "barrel_depth"
        mount_limit = 0.157
        throat_limit = 0.79

    elif base == "obround_block":
        dimension("block_length", radius * length_ratio)
        dimension("block_width", 2 * radius)
        dimension("block_depth", depth)
        dimension("bolt_row_spacing", radius * rng.uniform(0.82, 1.07))
        dimension("end_inset", radius * rng.uniform(0.36, 0.44))
        corner_style = rng.choice(("rim_chamfer", "rim_round"))
        dimension("edge_break", radius * rng.uniform(0.022, 0.046))
        edge_method = "chamfer" if corner_style == "rim_chamfer" else "fillet"
        emit(f'''
            body = (cq.Workplane("XY").slot2D(block_length, block_width)
                    .extrude(block_depth))
            body = body.faces("<Z").edges().{edge_method}(edge_break)
        ''')
        emit('''
            bolt_x = block_length / 2 - end_inset
            bolt_y = bolt_row_spacing / 2
            mounts = [(x, y) for x in (-bolt_x, bolt_x)
                             for y in (-bolt_y, bolt_y)]
        ''')
        depth_name = "block_depth"
        mount_limit = 0.14
        throat_limit = 0.77

    else:
        imports.append("import math")
        dimension("across_flats", 2 * radius)
        dimension("flange_depth", depth)
        dimension("bolt_circle", radius * rng.uniform(1.83, 1.9))
        corner_style = rng.choice(("rounded_corners", "clipped_corners"))
        if corner_style == "rounded_corners":
            dimension("corner_radius", radius * rng.uniform(0.09, 0.17))
            edge_expression = 'fillet(corner_radius)'
        else:
            dimension("corner_cut", radius * rng.uniform(0.055, 0.105))
            edge_expression = 'chamfer(corner_cut)'
        emit(f'''
            vertex_diameter = 2 * across_flats / math.sqrt(3)
            body = cq.Workplane("XY").polygon(6, vertex_diameter).extrude(flange_depth)
            body = body.edges("|Z").{edge_expression}
        ''')
        emit('''
            mounts = []
            for index in range(6):
                angle = math.pi * index / 3
                mounts.append((bolt_circle * math.cos(angle) / 2,
                               bolt_circle * math.sin(angle) / 2))
        ''')
        depth_name = "flange_depth"
        mount_limit = 0.125
        throat_limit = 0.705

    if architecture == "radial_spider":
        throat_ratio = rng.uniform(0.585, throat_limit)
        hub_ratio = rng.uniform(0.31, 0.52)
        spoke_count = rng.choice((3, 4, 5, 6))
        spoke_angle = rng.choice((0, 12, 22, 30))
        bearing_recess = rng.random() < 0.64
        dimension("vent_diameter", 2 * radius * throat_ratio)
        dimension("hub_diameter", 2 * radius * throat_ratio * hub_ratio)
        dimension("stay_width", radius * rng.uniform(0.067, 0.115))
        dimension("stay_depth", depth * rng.uniform(0.25, 0.55))
        dimension("shaft_diameter", radius * throat_ratio * hub_ratio * rng.uniform(0.52, 0.91))
        constants["stay_count"] = spoke_count
        if spoke_angle:
            constants["stay_angle"] = spoke_angle
        structure.append(("stays", spoke_count, spoke_angle))
        emit(f'''
            vent_radius = vent_diameter / 2
            opening = cq.Workplane("XY").circle(vent_radius).extrude({depth_name})
            body = body.cut(opening)
        ''')
        angle_expression = "stay_angle + index * 360 / stay_count" if spoke_angle else "index * 360 / stay_count"
        emit(f'''
            stay_length = vent_radius + stay_width
            stay = (cq.Workplane("XY").center(stay_length / 2, 0)
                    .rect(stay_length, stay_width).extrude(stay_depth))
            for index in range(stay_count):
                angle = {angle_expression}
                body = body.union(stay.rotate((0, 0, 0), (0, 0, 1), angle))

            hub = cq.Workplane("XY").circle(hub_diameter / 2).extrude({depth_name})
            body = body.union(hub)
            shaft = cq.Workplane("XY").circle(shaft_diameter / 2).extrude({depth_name})
            body = body.cut(shaft)
        ''')
        if bearing_recess:
            features.append("bearing_recess")
            dimension("bearing_diameter", radius * throat_ratio * hub_ratio * rng.uniform(1.2, 1.55))
            dimension("bearing_depth", depth * rng.uniform(0.16, 0.36))
            emit(f'''
                bearing_seat = (cq.Workplane("XY", origin=(0, 0, {depth_name}))
                                .circle(bearing_diameter / 2).extrude(-bearing_depth))
                body = body.cut(bearing_seat)
            ''')
        opening_name = "vent_diameter"

    elif architecture == "parallel_grille":
        throat_ratio = rng.uniform(0.62, throat_limit)
        bar_count = rng.choice((3, 4, 5, 6))
        bar_angle = rng.choice((0, 30, 45, 60, 90))
        cross_stay = rng.random() < 0.48
        dimension("aperture_diameter", 2 * radius * throat_ratio)
        dimension("bar_width", radius * throat_ratio * rng.uniform(0.075, 0.126))
        dimension("grille_depth", depth * rng.uniform(0.24, 0.52))
        constants["bar_count"] = bar_count
        if bar_angle:
            constants["grille_angle"] = bar_angle
        structure.append(("bars", bar_count, bar_angle))
        emit(f'''
            aperture_radius = aperture_diameter / 2
            aperture = cq.Workplane("XY").circle(aperture_radius).extrude({depth_name})
            body = body.cut(aperture)
        ''')
        emit('''
            bar_pitch = aperture_diameter / (bar_count + 1)
            bar_centers = [(0, (index - (bar_count - 1) / 2) * bar_pitch)
                           for index in range(bar_count)]
            bars = (cq.Workplane("XY").pushPoints(bar_centers)
                    .rect(aperture_diameter + 2 * bar_width, bar_width)
                    .extrude(grille_depth))
            grille_limit = (cq.Workplane("XY").circle(aperture_radius + bar_width / 2)
                            .extrude(grille_depth))
            bars = bars.intersect(grille_limit)
        ''')
        if cross_stay:
            features.append("cross_stay")
            dimension("brace_width", radius * rng.uniform(0.075, 0.12))
            emit('''
                brace = (cq.Workplane("XY").rect(brace_width, aperture_diameter + bar_width)
                         .extrude(grille_depth))
                bars = bars.union(brace)
            ''')
        if bar_angle:
            emit('''
                bars = bars.rotate((0, 0, 0), (0, 0, 1), grille_angle)
            ''')
        emit('''
            body = body.union(bars)
        ''')
        opening_name = "aperture_diameter"

    elif architecture == "port_plenum":
        throat_ratio = rng.uniform(0.53, throat_limit)
        port_count = rng.choice((3, 4, 5, 6, 7, 8))
        central_feed = rng.random() < 0.62
        dimension("chamber_diameter", 2 * radius * throat_ratio)
        dimension("chamber_depth", depth * rng.uniform(0.42, 0.76))
        dimension("port_pitch_diameter", radius * throat_ratio * rng.uniform(1.15, 1.34))
        dimension("port_diameter", radius * throat_ratio * rng.uniform(0.245, 0.345))
        constants["port_count"] = port_count
        structure.append(("ports", port_count))
        emit(f'''
            chamber = (cq.Workplane("XY", origin=(0, 0, {depth_name}))
                       .circle(chamber_diameter / 2).extrude(-chamber_depth))
            body = body.cut(chamber)

            ports = (cq.Workplane("XY")
                     .polarArray(port_pitch_diameter / 2, 0, 360, port_count)
                     .circle(port_diameter / 2).extrude({depth_name}))
            body = body.cut(ports)
        ''')
        if central_feed:
            features.append("central_feed")
            dimension("feed_diameter", radius * throat_ratio * rng.uniform(0.39, 0.65))
            emit(f'''
                feed = cq.Workplane("XY").circle(feed_diameter / 2).extrude({depth_name})
                body = body.cut(feed)
            ''')
        opening_name = "chamber_diameter"

    else:
        throat_ratio = rng.uniform(0.58, throat_limit)
        dimension("inlet_diameter", 2 * radius * throat_ratio)
        dimension("outlet_diameter", 2 * radius * throat_ratio * rng.uniform(0.48, 0.76))
        dimension("shoulder_depth", depth * rng.uniform(0.28, 0.67))
        emit(f'''
            outlet = cq.Workplane("XY").circle(outlet_diameter / 2).extrude({depth_name})
            body = body.cut(outlet)

            inlet = (cq.Workplane("XY", origin=(0, 0, {depth_name}))
                     .circle(inlet_diameter / 2).extrude(-shoulder_depth))
            body = body.cut(inlet)
        ''')
        if seal_groove:
            features.append("annular_seal_groove")
            dimension("groove_width", radius * rng.uniform(0.032, 0.055))
            dimension("groove_depth", depth * rng.uniform(0.055, 0.12))
            emit(f'''
                groove_inner = inlet_diameter / 2 + groove_width
                groove_outer = groove_inner + groove_width
                seal_groove = (cq.Workplane("XY", origin=(0, 0, {depth_name}))
                               .circle(groove_outer).circle(groove_inner)
                               .extrude(-groove_depth))
                body = body.cut(seal_groove)
            ''')
        opening_name = "inlet_diameter"

    if register:
        features.append("inlet_register")
        dimension("register_width", radius * rng.uniform(0.04, 0.069))
        dimension("register_depth", depth * rng.uniform(0.075, 0.17))
        emit(f'''
            register_radius = {opening_name} / 2 + register_width
            register = (cq.Workplane("XY", origin=(0, 0, {depth_name}))
                        .circle(register_radius).circle({opening_name} / 2)
                        .extrude(-register_depth))
            body = body.cut(register)
        ''')

    if service_ports:
        features.append("twin_service_ports")
        dimension("service_diameter", radius * rng.uniform(0.17, 0.25))
        dimension("service_seat_diameter", radius * rng.uniform(0.29, 0.36))
        dimension("service_seat_depth", depth * rng.uniform(0.13, 0.29))
        emit(f'''
            service_centers = [(-bolt_x, 0), (bolt_x, 0)]
            service_bores = (cq.Workplane("XY").pushPoints(service_centers)
                             .circle(service_diameter / 2).extrude({depth_name}))
            body = body.cut(service_bores)

            service_seats = (cq.Workplane("XY", origin=(0, 0, {depth_name}))
                             .pushPoints(service_centers)
                             .circle(service_seat_diameter / 2).extrude(-service_seat_depth))
            body = body.cut(service_seats)
        ''')

    if raised_lands:
        features.append("raised_mounting_lands")
        dimension("land_diameter", 2 * radius * rng.uniform(mount_limit * 0.89, mount_limit))
        dimension("land_height", depth * rng.uniform(0.09, 0.21))
        emit(f'''
            land_overlap = land_height / 3
            land_base = {depth_name} - land_overlap
            lands = (cq.Workplane("XY", origin=(0, 0, land_base)).pushPoints(mounts)
                     .circle(land_diameter / 2).extrude(land_height + land_overlap))
            body = body.union(lands)
            mounting_height = {depth_name} + land_height
        ''')
        mounting_height = "mounting_height"
    else:
        mounting_height = depth_name

    dimension("bolt_diameter", radius * rng.uniform(0.078, 0.108))
    if counterbores:
        features.append("counterbored_fasteners")
        dimension("head_diameter", radius * rng.uniform(0.154, 0.187))
        dimension("head_depth", depth * rng.uniform(0.16, 0.29))
        emit(f'''
            bolt_bores = (cq.Workplane("XY").pushPoints(mounts)
                          .circle(bolt_diameter / 2).extrude({mounting_height}))
            body = body.cut(bolt_bores)

            head_seats = (cq.Workplane("XY", origin=(0, 0, {mounting_height}))
                          .pushPoints(mounts).circle(head_diameter / 2)
                          .extrude(-head_depth))
            result = body.cut(head_seats)
        ''')
    else:
        emit(f'''
            bolt_bores = (cq.Workplane("XY").pushPoints(mounts)
                          .circle(bolt_diameter / 2).extrude({mounting_height}))
            result = body.cut(bolt_bores)
        ''')

    assignments = [f"{name} = {value}" for name, value in dimensions.items()]
    assignments.extend(f"{name} = {value}" for name, value in constants.items())
    code = "\n\n".join(["\n".join(imports), "\n".join(assignments), *sections]) + "\n"
    branch_tuple = (
        base,
        architecture,
        tuple(structure),
        tuple(sorted(features)),
        corner_style,
    )
    return code, list(dimensions), {"branch_config": branch_tuple}
