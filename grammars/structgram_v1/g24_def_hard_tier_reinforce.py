import math


GRAMMAR_META = {
    "grammar_id": "g24_def_hard_tier_reinforce",
    "family": "Faceted servo drive and angled terminal housings",
    "regime": "hard_tier",
    "target_tier": "01_oblique_multi_axis",
    "target_aspect": None,
    "description": "Industrial servo drive housings with faceted motor jackets, inclined terminal sockets, stepped bearing registers and alternative mounting or brake-end structures.",
    "layers": {
        "L1_base_topology": [
            "pedestal_mount",
            "extended_brake_case",
            "finned_end_bell",
            "transverse_trunnion",
        ],
        "L2_architecture": [
            "inclined_power_terminal",
            "opposed_service_terminals",
            "distributed_three_port",
        ],
        "L3_features": [
            "counterbored_bearing_circle",
            "keyed_bearing_seat",
            "hexagonal_socket_register",
            "four_screw_terminal",
            "terminal_counterbores",
            "stepped_bearing_carrier",
        ],
        "L4_edge_treatments": [
            "beveled_bearing_lip",
            "radiused_bearing_lip",
            "beveled_jacket_shoulders",
            "clipped_terminal_pads",
        ],
    },
}


def _fmt(value):
    return f"{value:.3f}".rstrip("0").rstrip(".")


def sample_variant(rng) -> tuple[str, list[str], dict]:
    base = rng.choice(GRAMMAR_META["layers"]["L1_base_topology"])
    architecture = rng.choice(GRAMMAR_META["layers"]["L2_architecture"])

    keyed = rng.random() < 0.58
    bearing_counterbores = rng.random() < 0.61
    hex_socket = rng.random() < 0.43
    four_screws = rng.random() < 0.68
    terminal_counterbores = rng.random() < 0.48
    stepped_carrier = rng.random() < 0.49
    lip = rng.choice(("beveled_bearing_lip", "radiused_bearing_lip"))

    radius = rng.uniform(33.0, 46.0)

    if base == "finned_end_bell":
        jacket_sides = rng.choice((14, 16))
    elif architecture == "distributed_three_port":
        jacket_sides = rng.choice((14, 16, 18))
    else:
        jacket_sides = rng.choice((16, 18, 20))

    bearing_sides = rng.choice((8, 10, 12))
    bearing_bolts = rng.choice((5, 6, 8))
    jacket_clock = rng.uniform(11.0, 39.0)
    carrier_clock = rng.uniform(8.0, 32.0)

    if architecture == "inclined_power_terminal":
        port_count = 1
        pad_width = rng.uniform(1.00, 1.12) * radius
        pad_height = rng.uniform(0.83, 0.91) * radius
        projection = rng.uniform(0.73, 1.02) * radius
        pitch = rng.uniform(23.0, 33.0)
        inclination = rng.choice((-1, 1))
        port_facets = (0,)
        port_pitches = (inclination * pitch,)
    elif architecture == "opposed_service_terminals":
        port_count = 2
        pad_width = rng.uniform(0.88, 1.01) * radius
        pad_height = rng.uniform(0.78, 0.88) * radius
        projection = rng.uniform(0.56, 0.83) * radius
        pitch = rng.uniform(22.0, 34.0)
        second_pitch = rng.uniform(21.0, 33.0)
        inclination = rng.choice((-1, 1))
        port_facets = (0, jacket_sides // 2)
        port_pitches = (inclination * pitch, -inclination * second_pitch)
    else:
        port_count = 3
        pad_width = rng.uniform(0.84, 0.96) * radius
        pad_height = rng.uniform(0.77, 0.85) * radius
        projection = rng.uniform(0.49, 0.70) * radius
        pitch = rng.uniform(21.0, 31.0)
        second_pitch = rng.uniform(23.0, 33.0)
        third_pitch = rng.uniform(20.0, 30.0)
        inclination = rng.choice((-1, 1))
        port_facets = (
            0,
            round(jacket_sides / 3),
            round(2 * jacket_sides / 3),
        )
        port_pitches = (
            inclination * pitch,
            -inclination * second_pitch,
            inclination * third_pitch,
        )

    linear_params = []
    constants = []
    sections = []

    def dimension(name, value):
        linear_params.append(name)
        constants.append(f"{name} = {_fmt(value)}")

    def number(name, value):
        constants.append(f"{name} = {_fmt(value)}")

    def section(text):
        sections.append(text.strip("\n"))

    base_config = ()

    if base == "pedestal_mount":
        dimension("foot_length", rng.uniform(3.04, 3.68) * radius)
        dimension("foot_width", rng.uniform(2.15, 2.57) * radius)
        dimension("foot_thickness", rng.uniform(0.30, 0.46) * radius)
        dimension("foot_corner", rng.uniform(0.15, 0.24) * radius)
        dimension("mount_hole_d", rng.uniform(0.125, 0.165) * radius)
        dimension("stand_height", rng.uniform(0.28, 0.57) * radius)
        dimension("stand_d", rng.uniform(1.27, 1.46) * radius)

        foot_style = rng.choice(("rounded_foot", "clipped_foot"))
        base_config = (foot_style,)

        if foot_style == "rounded_foot":
            section("""
foot_bottom = -stand_height - foot_thickness
foot = (
    cq.Workplane("XY", origin=(0, 0, foot_bottom))
    .rect(foot_length, foot_width)
    .extrude(foot_thickness)
    .edges("|Z")
    .fillet(foot_corner)
)
""")
        else:
            section("""
foot_bottom = -stand_height - foot_thickness
foot = (
    cq.Workplane("XY", origin=(0, 0, foot_bottom))
    .box(foot_length, foot_width, foot_thickness, centered=(True, True, False))
    .edges("|Z")
    .chamfer(foot_corner)
)
""")

        section("""
mount_x = foot_length / 2 - 1.85 * mount_hole_d
mount_y = foot_width / 2 - 1.85 * mount_hole_d
mount_centers = [(sx * mount_x, sy * mount_y) for sx in (-1, 1) for sy in (-1, 1)]
foot = (
    foot.faces(">Z").workplane()
    .pushPoints(mount_centers)
    .cboreHole(mount_hole_d, 1.65 * mount_hole_d, 0.38 * foot_thickness)
)
stand = (
    cq.Workplane("XY", origin=(0, 0, -stand_height - 0.25 * foot_thickness))
    .circle(stand_d / 2)
    .extrude(stand_height + 0.50 * foot_thickness)
)
body = foot.union(stand)
""")

    elif base == "extended_brake_case":
        brake_sides = rng.choice((10, 12, 14))
        brake_bolts = rng.choice((5, 6, 8))
        brake_style = rng.choice(("recessed_cover", "inspection_boss"))
        base_config = (brake_style, brake_sides, brake_bolts)

        dimension("brake_length", rng.uniform(1.18, 2.08) * radius)
        dimension("brake_flat", rng.uniform(0.635, 0.720) * radius)
        dimension("brake_bevel", rng.uniform(0.075, 0.115) * radius)
        dimension("cover_hole_d", rng.uniform(0.070, 0.092) * radius)
        dimension("cover_register_d", rng.uniform(0.53, 0.67) * radius)
        number("brake_sides", brake_sides)
        number("cover_bolts", brake_bolts)
        number("brake_clock", rng.uniform(9.0, 34.0))

        section("""
brake_radius = brake_flat / math.cos(math.pi / brake_sides)
brake_outline = [
    (
        brake_radius * math.cos(math.radians(brake_clock) + 2 * math.pi * i / brake_sides),
        brake_radius * math.sin(math.radians(brake_clock) + 2 * math.pi * i / brake_sides),
    )
    for i in range(brake_sides)
]
body = (
    cq.Workplane("XY", origin=(0, 0, -brake_length))
    .polyline(brake_outline).close()
    .extrude(brake_length + brake_bevel)
    .faces("<Z").edges().chamfer(brake_bevel)
)
""")

        if brake_style == "recessed_cover":
            dimension("cover_recess", rng.uniform(0.115, 0.19) * radius)
            section("""
cover_seat = (
    cq.Workplane("XY", origin=(0, 0, -brake_length - 0.2 * cover_recess))
    .circle(cover_register_d / 2)
    .extrude(1.2 * cover_recess)
)
body = body.cut(cover_seat)
""")
        else:
            dimension("inspection_height", rng.uniform(0.17, 0.31) * radius)
            section("""
inspection_cap = (
    cq.Workplane("XY", origin=(0, 0, -brake_length + 0.25 * inspection_height))
    .circle(cover_register_d / 2)
    .extrude(-1.25 * inspection_height)
    .faces("<Z").edges().chamfer(0.16 * inspection_height)
)
body = body.union(inspection_cap)
inspection_socket = (
    cq.Workplane("XY", origin=(0, 0, -brake_length - 1.1 * inspection_height))
    .polygon(6, 0.50 * cover_register_d)
    .extrude(0.78 * inspection_height)
)
body = body.cut(inspection_socket)
""")

        section("""
cover_pitch = 0.72 * brake_flat
cover_centers = [
    (cover_pitch * math.cos(2 * math.pi * i / cover_bolts),
     cover_pitch * math.sin(2 * math.pi * i / cover_bolts))
    for i in range(cover_bolts)
]
cover_drills = (
    cq.Workplane("XY", origin=(0, 0, -brake_length - 0.25 * cover_hole_d))
    .pushPoints(cover_centers)
    .circle(cover_hole_d / 2)
    .extrude(2.9 * cover_hole_d)
)
body = body.cut(cover_drills)
""")

    elif base == "finned_end_bell":
        fin_count = rng.choice((3, 4))
        fin_sides = rng.choice((8, 10))
        base_config = (fin_count, fin_sides)

        dimension("bell_depth", rng.uniform(0.85, 1.42) * radius)
        dimension("bell_d", rng.uniform(1.27, 1.46) * radius)
        dimension("fin_flat", rng.uniform(0.94, 1.11) * radius)
        dimension("fin_thickness", rng.uniform(0.080, 0.116) * radius)
        dimension("rear_bore_d", rng.uniform(0.49, 0.68) * radius)
        number("fin_count", fin_count)
        number("fin_sides", fin_sides)
        number("fin_clock", rng.uniform(10.0, 36.0))

        section("""
bell = (
    cq.Workplane("XY", origin=(0, 0, -bell_depth))
    .circle(bell_d / 2)
    .extrude(bell_depth + fin_thickness)
    .faces("<Z").edges().chamfer(0.42 * fin_thickness)
)
fin_radius = fin_flat / math.cos(math.pi / fin_sides)
fin_outline = [
    (
        fin_radius * math.cos(math.radians(fin_clock) + 2 * math.pi * i / fin_sides),
        fin_radius * math.sin(math.radians(fin_clock) + 2 * math.pi * i / fin_sides),
    )
    for i in range(fin_sides)
]
fin_pitch = (bell_depth - 2.6 * fin_thickness) / (fin_count - 1)
body = bell
for i in range(fin_count):
    fin_z = -bell_depth + 0.8 * fin_thickness + i * fin_pitch
    fin = (
        cq.Workplane("XY", origin=(0, 0, fin_z))
        .polyline(fin_outline).close()
        .extrude(fin_thickness)
    )
    body = body.union(fin)

rear_socket = (
    cq.Workplane("XY", origin=(0, 0, -bell_depth - 0.2 * fin_thickness))
    .circle(rear_bore_d / 2)
    .extrude(0.46 * bell_depth + 0.2 * fin_thickness)
)
body = body.cut(rear_socket)
""")

    else:
        trunnion_style = rng.choice(("plain_bush", "stepped_bush"))
        base_config = (trunnion_style,)

        dimension("pivot_span", rng.uniform(2.55, 3.63) * radius)
        dimension("pivot_d", rng.uniform(1.34, 1.55) * radius)
        dimension("pivot_bore_d", rng.uniform(0.53, 0.74) * radius)
        dimension("pivot_drop", rng.uniform(1.00, 1.39) * radius)
        dimension("neck_d", rng.uniform(1.08, 1.26) * radius)
        dimension("pivot_bevel", rng.uniform(0.041, 0.067) * radius)

        section("""
pivot = (
    cq.Workplane("YZ", origin=(-pivot_span / 2, 0, -pivot_drop))
    .circle(pivot_d / 2)
    .extrude(pivot_span)
    .edges("%Circle").chamfer(pivot_bevel)
)
neck = (
    cq.Workplane("XY", origin=(0, 0, -pivot_drop))
    .circle(neck_d / 2)
    .extrude(pivot_drop + 2 * pivot_bevel)
)
body = pivot.union(neck)
pivot_clearance = 2 * pivot_bevel
pivot_drill = (
    cq.Workplane("YZ", origin=(-pivot_span / 2 - pivot_clearance, 0, -pivot_drop))
    .circle(pivot_bore_d / 2)
    .extrude(pivot_span + 2 * pivot_clearance)
)
body = body.cut(pivot_drill)
""")

        if trunnion_style == "stepped_bush":
            dimension("bush_depth", rng.uniform(0.145, 0.245) * radius)
            section("""
for side in (-1, 1):
    bush_start = side * (pivot_span / 2 + pivot_clearance)
    bush_seat = (
        cq.Workplane("YZ", origin=(bush_start, 0, -pivot_drop))
        .circle(0.67 * pivot_bore_d)
        .extrude(-side * (bush_depth + pivot_clearance))
    )
    body = body.cut(bush_seat)
""")

    dimension("jacket_flat", radius)
    dimension("jacket_length", rng.uniform(1.91, 2.85) * radius)
    dimension("shoulder_bevel", rng.uniform(0.145, 0.193) * radius)
    number("jacket_sides", jacket_sides)
    number("jacket_clock", jacket_clock)

    section("""
facet_step = 2 * math.pi / jacket_sides
first_normal = math.radians(jacket_clock)
jacket_radius = jacket_flat / math.cos(facet_step / 2)
jacket_outline = [
    (
        jacket_radius * math.cos(first_normal + (i - 0.5) * facet_step),
        jacket_radius * math.sin(first_normal + (i - 0.5) * facet_step),
    )
    for i in range(jacket_sides)
]
jacket = (
    cq.Workplane("XY")
    .polyline(jacket_outline).close()
    .extrude(jacket_length)
    .faces(">Z or <Z").edges().chamfer(shoulder_bevel)
)
body = body.union(jacket)
""")

    dimension("pad_width", pad_width)
    dimension("pad_height", pad_height)
    dimension("terminal_reach", projection)
    dimension("pad_clip", rng.uniform(0.095, 0.133) * radius)
    dimension("socket_d", rng.uniform(0.325, 0.385) * radius)
    dimension("socket_seat_d", rng.uniform(0.485, 0.535) * radius)
    dimension("seat_depth", rng.uniform(0.105, 0.155) * radius)
    dimension("terminal_screw_d", rng.uniform(0.060, 0.078) * radius)

    if port_count == 1:
        number("terminal_pitch", port_pitches[0])
    elif port_count == 2:
        number("power_pitch", port_pitches[0])
        number("feedback_pitch", port_pitches[1])
    else:
        number("power_pitch", port_pitches[0])
        number("feedback_pitch", port_pitches[1])
        number("service_pitch", port_pitches[2])

    section("""
pad_x = pad_width / 2
pad_y = pad_height / 2
pad_outline = [
    (-pad_x + pad_clip, -pad_y),
    (pad_x - pad_clip, -pad_y),
    (pad_x, -pad_y + pad_clip),
    (pad_x, pad_y - pad_clip),
    (pad_x - pad_clip, pad_y),
    (-pad_x + pad_clip, pad_y),
    (-pad_x, pad_y - pad_clip),
    (-pad_x, -pad_y + pad_clip),
]
pad_embed = 0.59 * jacket_flat
drill_overrun = 0.20 * seat_depth
terminal_station = jacket_length / 2
""")

    if four_screws:
        section("""
screw_centers = [
    (sx * 0.70 * pad_x, sy * 0.67 * pad_y)
    for sx in (-1, 1) for sy in (-1, 1)
]
""")
    else:
        section("""
screw_centers = [
    (-0.70 * pad_x, -0.67 * pad_y),
    (0.70 * pad_x, 0.67 * pad_y),
]
""")

    if port_count == 1:
        section("""
azimuth = first_normal
tilt = math.radians(terminal_pitch)
""")
        indent = ""
    elif port_count == 2:
        section("""
terminal_layout = [
    (0, power_pitch),
    (jacket_sides // 2, feedback_pitch),
]
for facet, pitch in terminal_layout:
    azimuth = first_normal + facet * facet_step
    tilt = math.radians(pitch)
""")
        indent = "    "
    else:
        section("""
terminal_layout = [
    (0, power_pitch),
    (round(jacket_sides / 3), feedback_pitch),
    (round(2 * jacket_sides / 3), service_pitch),
]
for facet, pitch in terminal_layout:
    azimuth = first_normal + facet * facet_step
    tilt = math.radians(pitch)
""")
        indent = "    "

    terminal_lines = [
        "radial = cq.Vector(math.cos(azimuth), math.sin(azimuth), 0)",
        "tangent = cq.Vector(-math.sin(azimuth), math.cos(azimuth), 0)",
        "port_axis = cq.Vector(",
        "    math.cos(tilt) * math.cos(azimuth),",
        "    math.cos(tilt) * math.sin(azimuth),",
        "    math.sin(tilt),",
        ")",
        "root = radial * jacket_flat + cq.Vector(0, 0, terminal_station)",
        "pad_plane = cq.Plane(",
        "    origin=root - port_axis * pad_embed,",
        "    xDir=tangent,",
        "    normal=port_axis,",
        ")",
        "terminal = (",
        "    cq.Workplane(pad_plane)",
        "    .polyline(pad_outline).close()",
        "    .extrude(pad_embed + terminal_reach)",
        ")",
        "body = body.union(terminal)",
        "face_center = root + port_axis * terminal_reach",
        "drill_plane = cq.Plane(",
        "    origin=face_center + port_axis * drill_overrun,",
        "    xDir=tangent,",
        "    normal=port_axis,",
        ")",
        "socket = (",
        "    cq.Workplane(drill_plane)",
        "    .circle(socket_d / 2)",
        "    .extrude(-(terminal_reach + 1.20 * seat_depth + drill_overrun))",
        ")",
        "body = body.cut(socket)",
        "register = (",
        "    cq.Workplane(drill_plane)",
    ]

    if hex_socket:
        terminal_lines.append("    .polygon(6, socket_seat_d)")
    else:
        terminal_lines.append("    .circle(socket_seat_d / 2)")

    terminal_lines.extend([
        "    .extrude(-(seat_depth + drill_overrun))",
        ")",
        "body = body.cut(register)",
        "screw_drills = (",
        "    cq.Workplane(drill_plane)",
        "    .pushPoints(screw_centers)",
        "    .circle(terminal_screw_d / 2)",
        "    .extrude(-(3.2 * terminal_screw_d + drill_overrun))",
        ")",
        "body = body.cut(screw_drills)",
    ])

    if terminal_counterbores:
        terminal_lines.extend([
            "screw_seats = (",
            "    cq.Workplane(drill_plane)",
            "    .pushPoints(screw_centers)",
            "    .circle(0.78 * terminal_screw_d)",
            "    .extrude(-(0.62 * terminal_screw_d + drill_overrun))",
            ")",
            "body = body.cut(screw_seats)",
        ])

    sections[-1] += "\n" + "\n".join(
        indent + line for line in terminal_lines
    )

    dimension("carrier_flat", rng.uniform(0.638, 0.698) * radius)
    dimension("carrier_height", rng.uniform(0.40, 0.89) * radius)
    dimension("bearing_bore_d", rng.uniform(0.395, 0.465) * radius)
    dimension("bearing_seat_d", rng.uniform(0.625, 0.685) * radius)
    dimension("bearing_seat_depth", rng.uniform(0.115, 0.185) * radius)
    dimension("bearing_hole_d", rng.uniform(0.065, 0.085) * radius)
    number("carrier_sides", bearing_sides)
    number("carrier_clock", carrier_clock)
    number("bearing_bolts", bearing_bolts)

    if lip == "beveled_bearing_lip":
        dimension("lip_bevel", rng.uniform(0.040, 0.065) * radius)
    else:
        dimension("lip_radius", rng.uniform(0.035, 0.058) * radius)

    if stepped_carrier:
        dimension("collar_height", rng.uniform(0.14, 0.25) * radius)
        dimension("collar_d", rng.uniform(1.465, 1.535) * radius)
        section("""
carrier_overlap = 0.45 * shoulder_bevel
collar = (
    cq.Workplane("XY", origin=(0, 0, jacket_length - carrier_overlap))
    .circle(collar_d / 2)
    .extrude(collar_height + carrier_overlap)
    .faces(">Z").edges().chamfer(0.16 * collar_height)
)
body = body.union(collar)
carrier_base = jacket_length + collar_height
""")
    else:
        section("""
carrier_overlap = 0.45 * shoulder_bevel
carrier_base = jacket_length
""")

    section("""
carrier_radius = carrier_flat / math.cos(math.pi / carrier_sides)
carrier_angle = math.radians(carrier_clock)
carrier_outline = [
    (
        carrier_radius * math.cos(carrier_angle + 2 * math.pi * i / carrier_sides),
        carrier_radius * math.sin(carrier_angle + 2 * math.pi * i / carrier_sides),
    )
    for i in range(carrier_sides)
]
carrier = (
    cq.Workplane("XY", origin=(0, 0, carrier_base - carrier_overlap))
    .polyline(carrier_outline).close()
    .extrude(carrier_height + carrier_overlap)
)
""")

    if lip == "beveled_bearing_lip":
        section("""
carrier = carrier.faces(">Z").edges().chamfer(lip_bevel)
""")
    else:
        section("""
carrier = carrier.faces(">Z").edges().fillet(lip_radius)
""")

    section("""
body = body.union(carrier)
bearing_face = carrier_base + carrier_height
bearing_overrun = 0.20 * bearing_seat_depth
bore_depth = bearing_face - 0.65 * jacket_length
bearing_drill = (
    cq.Workplane("XY", origin=(0, 0, bearing_face + bearing_overrun))
    .circle(bearing_bore_d / 2)
    .extrude(-(bore_depth + bearing_overrun))
)
body = body.cut(bearing_drill)
bearing_register = (
    cq.Workplane("XY", origin=(0, 0, bearing_face + bearing_overrun))
    .circle(bearing_seat_d / 2)
    .extrude(-(bearing_seat_depth + bearing_overrun))
)
body = body.cut(bearing_register)
""")

    if keyed:
        dimension("key_width", rng.uniform(0.080, 0.115) * radius)
        dimension("key_depth", rng.uniform(0.046, 0.067) * radius)
        section("""
key_inner = 0.36 * bearing_bore_d
key_outer = bearing_bore_d / 2 + key_depth
key_slot = (
    cq.Workplane("XY", origin=(0, 0, bearing_face + bearing_overrun))
    .center((key_inner + key_outer) / 2, 0)
    .rect(key_outer - key_inner, key_width)
    .extrude(-(0.82 * bore_depth + bearing_overrun))
)
body = body.cut(key_slot)
""")

    section("""
bearing_pitch = 0.715 * carrier_flat
bolt_phase = carrier_angle + math.pi / carrier_sides
bearing_centers = [
    (
        bearing_pitch * math.cos(bolt_phase + 2 * math.pi * i / bearing_bolts),
        bearing_pitch * math.sin(bolt_phase + 2 * math.pi * i / bearing_bolts),
    )
    for i in range(bearing_bolts)
]
bearing_drills = (
    cq.Workplane("XY", origin=(0, 0, bearing_face + bearing_overrun))
    .pushPoints(bearing_centers)
    .circle(bearing_hole_d / 2)
    .extrude(-(3.5 * bearing_hole_d + bearing_overrun))
)
body = body.cut(bearing_drills)
""")

    if bearing_counterbores:
        section("""
bearing_spotfaces = (
    cq.Workplane("XY", origin=(0, 0, bearing_face + bearing_overrun))
    .pushPoints(bearing_centers)
    .circle(0.82 * bearing_hole_d)
    .extrude(-(0.72 * bearing_hole_d + bearing_overrun))
)
body = body.cut(bearing_spotfaces)
""")

    section("""
result = body
""")

    features = []
    if bearing_counterbores:
        features.append("counterbored_bearing_circle")
    if keyed:
        features.append("keyed_bearing_seat")
    if hex_socket:
        features.append("hexagonal_socket_register")
    if four_screws:
        features.append("four_screw_terminal")
    if terminal_counterbores:
        features.append("terminal_counterbores")
    if stepped_carrier:
        features.append("stepped_bearing_carrier")

    branch_config = (
        base,
        base_config,
        architecture,
        jacket_sides,
        bearing_sides,
        bearing_bolts,
        port_facets,
        tuple(1 if p > 0 else -1 for p in port_pitches),
        tuple(sorted(features)),
        lip,
    )

    code = (
        "import cadquery as cq\n"
        "import math\n\n"
        + "\n".join(constants)
        + "\n\n"
        + "\n\n".join(sections)
        + "\n"
    )

    return code, linear_params, {"branch_config": branch_config}
