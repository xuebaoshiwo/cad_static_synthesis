GRAMMAR_META = {
    "grammar_id": "g19_hard_t07_prismatic_3axis_mech",
    "family": "machined conveyor sensor rack",
    "regime": "hard_tier",
    "target_tier": "07_prismatic_3axis_mech",
    "target_aspect": None,
    "description": "Three-axis machined sensor carriers with faceted structural sections, instrument sockets, transverse connector bosses and drilled end interfaces.",
    "layers": {
        "L1_base_topology": [
            "faceted_spine",
            "flared_mounting_rail",
            "buttressed_backbone",
            "relieved_bridge",
        ],
        "L2_architecture": [
            "gusseted_instrument_tower",
            "paired_sensor_collars",
            "recessed_connector_housing",
        ],
        "L3_features": [
            "single_transverse_connector",
            "paired_transverse_connectors",
            "stepped_end_register",
            "hexagonal_end_register",
            "connector_retaining_holes",
            "rear_service_recess",
            "instrument_face_fasteners",
        ],
        "L4_edge_treatments": [
            "chamfered_instrument_rim",
            "radiused_instrument_rim",
            "faceted_connector_nose",
            "round_connector_nose",
        ],
    },
}


def _fmt(value):
    return f"{value:.2f}".rstrip("0").rstrip(".")


def sample_variant(rng):
    base = rng.choice(
        (
            "faceted_spine",
            "flared_mounting_rail",
            "buttressed_backbone",
            "relieved_bridge",
        )
    )
    architecture = rng.choice(
        (
            "gusseted_instrument_tower",
            "paired_sensor_collars",
            "recessed_connector_housing",
        )
    )

    paired_connectors = rng.random() < 0.55
    hex_register = rng.random() < 0.44
    retaining_holes = rng.random() < 0.72
    rear_recess = rng.random() < 0.62
    instrument_fasteners = rng.random() < 0.66
    rounded_rim = rng.random() < 0.43
    faceted_nose = rng.random() < 0.67

    dimensions = []
    derived = []
    sections = []

    def dim(name, value):
        dimensions.append((name, _fmt(value)))

    def section(text):
        sections.append(text.strip())

    if base == "faceted_spine":
        length = rng.uniform(120, 169)
        width = rng.uniform(48, 76)
        height = rng.uniform(47, 73)
        dim("spine_length", length)
        dim("spine_width", width)
        dim("spine_height", height)
        dim("upper_land", width * rng.uniform(0.62, 0.72))
        dim("lower_land", width * rng.uniform(0.42, 0.68))
        dim("front_flat", height * rng.uniform(0.44, 0.55))
        dim("rear_flat", height * rng.uniform(0.46, 0.62))

        derived.extend(
            [
                "length = spine_length",
                "half_width = spine_width / 2",
                "half_height = spine_height / 2",
            ]
        )

        section(
            """
section_points = [
    (-lower_land / 2, -half_height),
    (lower_land / 2, -half_height),
    (half_width, -rear_flat / 2),
    (half_width, rear_flat / 2),
    (upper_land / 2, half_height),
    (-upper_land / 2, half_height),
    (-half_width, front_flat / 2),
    (-half_width, -front_flat / 2),
]
body = (
    cq.Workplane("YZ", origin=(-length / 2, 0, 0))
    .polyline(section_points).close()
    .extrude(length)
)
"""
        )

    elif base == "flared_mounting_rail":
        length = rng.uniform(125, 177)
        width = rng.uniform(44, 65)
        height = rng.uniform(48, 70)
        dim("rail_length", length)
        dim("web_width", width)
        dim("web_height", height)
        dim("foot_width", width * rng.uniform(1.58, 1.91))
        dim("foot_thickness", height * rng.uniform(0.19, 0.26))
        dim("crown_width", width * rng.uniform(0.63, 0.76))
        dim("foot_hole_diameter", rng.uniform(5.2, 7.4))

        derived.extend(
            [
                "length = rail_length",
                "half_width = web_width / 2",
                "half_height = web_height / 2",
                "foot_bottom = -half_height - 0.55 * foot_thickness",
                "foot_top = foot_bottom + foot_thickness",
                "shoulder_width = half_width + 0.12 * (foot_width - web_width)",
            ]
        )

        section(
            """
rail_profile = [
    (-foot_width / 2, foot_bottom),
    (foot_width / 2, foot_bottom),
    (foot_width / 2, foot_top),
    (shoulder_width, foot_top),
    (half_width, -0.41 * half_height),
    (half_width, 0.48 * half_height),
    (crown_width / 2, half_height),
    (-crown_width / 2, half_height),
    (-half_width, 0.48 * half_height),
    (-half_width, -0.41 * half_height),
    (-shoulder_width, foot_top),
    (-foot_width / 2, foot_top),
]
body = (
    cq.Workplane("YZ")
    .polyline(rail_profile).close()
    .extrude(length / 2, both=True)
)
"""
        )

    elif base == "buttressed_backbone":
        length = rng.uniform(119, 161)
        width = rng.uniform(46, 68)
        height = rng.uniform(45, 65)
        dim("backbone_length", length)
        dim("core_width", width)
        dim("core_height", height)
        dim("back_reach", width * rng.uniform(0.78, 1.00))
        dim("fin_height", height * rng.uniform(0.79, 1.03))
        dim("fin_land", width * rng.uniform(0.15, 0.22))
        dim("bottom_land", width * rng.uniform(0.53, 0.73))

        derived.extend(
            [
                "length = backbone_length",
                "half_width = core_width / 2",
                "half_height = core_height / 2",
                "fin_root = 0.68 * half_width",
                "back_slope = 0.33 * half_height",
                "rear_face = back_reach",
            ]
        )

        section(
            """
backbone_profile = (
    cq.Workplane("YZ", origin=(-length / 2, 0, 0))
    .moveTo(-bottom_land / 2, -half_height)
    .lineTo(bottom_land / 2, -half_height)
    .lineTo(rear_face, -back_slope)
    .lineTo(rear_face, fin_height - 0.28 * half_height)
    .lineTo(rear_face - 0.24 * half_width, fin_height)
    .lineTo(rear_face - 0.24 * half_width - fin_land, fin_height)
    .lineTo(fin_root, half_height)
    .lineTo(-0.66 * half_width, half_height)
    .lineTo(-half_width, 0.46 * half_height)
    .lineTo(-half_width, -0.48 * half_height)
    .close()
)
body = backbone_profile.extrude(length)

window_width = rear_face - fin_root
window_points = [
    (fin_root + 0.29 * window_width, 0.32 * half_height),
    (rear_face - 0.22 * window_width, 0.32 * half_height),
    (rear_face - 0.22 * window_width, 0.70 * fin_height),
    (fin_root + 0.55 * window_width, 0.70 * fin_height),
    (fin_root + 0.29 * window_width, 0.78 * half_height),
]
fin_window = (
    cq.Workplane("YZ", origin=(-length / 2 - overrun, 0, 0))
    .polyline(window_points).close()
    .extrude(length + 2 * overrun)
)
body = body.cut(fin_window)
"""
        )

    else:
        length = rng.uniform(137, 179)
        width = rng.uniform(47, 72)
        height = rng.uniform(54, 78)
        dim("bridge_span", length)
        dim("bridge_depth", width)
        dim("bridge_height", height)
        dim("clear_span", length * rng.uniform(0.39, 0.55))
        dim("haunch_run", length * rng.uniform(0.075, 0.12))
        dim("arch_rise", height * rng.uniform(0.22, 0.265))
        dim("deck_width", width * rng.uniform(0.62, 0.74))

        derived.extend(
            [
                "length = bridge_span",
                "half_width = bridge_depth / 2",
                "half_height = bridge_height / 2",
                "soffit = -half_height + arch_rise",
                "outer_knee = clear_span / 2 + haunch_run",
            ]
        )

        section(
            """
bridge_outline = [
    (-length / 2, -half_height),
    (-outer_knee, -half_height),
    (-clear_span / 2, soffit),
    (clear_span / 2, soffit),
    (outer_knee, -half_height),
    (length / 2, -half_height),
    (length / 2, half_height),
    (-length / 2, half_height),
]
bridge = (
    cq.Workplane("XZ")
    .polyline(bridge_outline).close()
    .extrude(half_width, both=True)
)
deck_section = [
    (-0.68 * half_width, -half_height),
    (0.68 * half_width, -half_height),
    (half_width, -0.57 * half_height),
    (half_width, 0.44 * half_height),
    (deck_width / 2, half_height),
    (-deck_width / 2, half_height),
    (-half_width, 0.44 * half_height),
    (-half_width, -0.57 * half_height),
]
deck_envelope = (
    cq.Workplane("YZ")
    .polyline(deck_section).close()
    .extrude(length / 2 + overrun, both=True)
)
body = bridge.intersect(deck_envelope)
"""
        )

    unit = min(width, height) / 2

    dim("end_bevel", rng.uniform(0.85, 1.55))
    dim("passage_diameter", unit * rng.uniform(0.32, 0.43))
    dim("register_diameter", unit * rng.uniform(0.55, 0.65))
    dim("register_depth", rng.uniform(4.5, 7.3))
    dim("end_screw_diameter", unit * rng.uniform(0.135, 0.171))
    dim("end_head_diameter", unit * rng.uniform(0.24, 0.285))
    dim("end_thread_depth", length * rng.uniform(0.076, 0.102))

    derived.extend(
        [
            "section_radius = min(half_width, half_height)",
            "overrun = 0.12 * end_bevel",
            "engagement = 0.14 * section_radius",
        ]
    )

    section(
        """
body = body.faces("|X").edges().chamfer(end_bevel)
"""
    )

    if base == "flared_mounting_rail":
        section(
            """
mount_y = (foot_width / 2 + shoulder_width) / 2
mount_points = [
    (x, y)
    for x in (-0.36 * length, 0.36 * length)
    for y in (-mount_y, mount_y)
]
foot_drills = (
    cq.Workplane("XY", origin=(0, 0, foot_bottom - overrun))
    .pushPoints(mount_points)
    .circle(foot_hole_diameter / 2)
    .extrude(foot_thickness + 2 * overrun)
)
body = body.cut(foot_drills)
"""
        )

    if architecture == "gusseted_instrument_tower":
        dim("tower_diameter", unit * rng.uniform(1.04, 1.18))
        dim("tower_rise", rng.uniform(22, 42))
        dim("socket_diameter", unit * rng.uniform(0.50, 0.62))
        dim("socket_seat_diameter", unit * rng.uniform(0.75, 0.84))
        dim("web_thickness", unit * rng.uniform(0.23, 0.35))
        dim("web_reach", length * rng.uniform(0.29, 0.37))
        dim("rim_size", rng.uniform(0.85, 1.45))

        derived.extend(
            [
                "instrument_top = half_height + tower_rise",
                "seat_depth = 0.27 * tower_rise",
            ]
        )

        rim_operation = "fillet" if rounded_rim else "chamfer"

        section(
            f"""
tower = (
    cq.Workplane("XY", origin=(0, 0, half_height - engagement))
    .polygon(8, tower_diameter)
    .extrude(tower_rise + engagement)
    .edges(">Z").{rim_operation}(rim_size)
)
body = body.union(tower)

web_root = 0.34 * tower_diameter
web_top = half_height + 0.68 * tower_rise
for side in (-1, 1):
    web_profile = [
        (side * web_root, half_height - engagement),
        (side * web_reach, half_height - engagement),
        (side * web_reach, half_height + 0.08 * tower_rise),
        (side * web_root, web_top),
    ]
    gusset = (
        cq.Workplane("XZ")
        .polyline(web_profile).close()
        .extrude(web_thickness / 2, both=True)
    )
    body = body.union(gusset)

socket = (
    cq.Workplane("XY", origin=(0, 0, instrument_top + overrun))
    .circle(socket_diameter / 2)
    .extrude(-(tower_rise + 0.48 * half_height + overrun))
)
body = body.cut(socket)
seat = (
    cq.Workplane("XY", origin=(0, 0, instrument_top + overrun))
    .circle(socket_seat_diameter / 2)
    .extrude(-(seat_depth + overrun))
)
body = body.cut(seat)
"""
        )

        if instrument_fasteners:
            dim("tower_lock_diameter", unit * rng.uniform(0.105, 0.14))
            section(
                """
lock_height = half_height + 0.43 * tower_rise
lock_drill = (
    cq.Workplane("XZ", origin=(0, -tower_diameter / 2 - overrun, lock_height))
    .circle(tower_lock_diameter / 2)
    .extrude(-(tower_diameter / 2 + overrun))
)
body = body.cut(lock_drill)
"""
            )

    elif architecture == "paired_sensor_collars":
        dim("sensor_pitch", length * rng.uniform(0.355, 0.485))
        dim("collar_diameter", unit * rng.uniform(0.88, 1.06))
        dim("collar_rise", rng.uniform(12, 27))
        dim("probe_diameter", unit * rng.uniform(0.39, 0.49))
        dim("seal_diameter", unit * rng.uniform(0.61, 0.71))
        dim("rim_size", rng.uniform(0.75, 1.35))

        derived.extend(
            [
                "instrument_top = half_height + collar_rise",
                "sensor_centres = [(-sensor_pitch / 2, 0), (sensor_pitch / 2, 0)]",
                "seal_depth = 0.31 * collar_rise",
            ]
        )

        rim_operation = "fillet" if rounded_rim else "chamfer"

        section(
            f"""
collars = (
    cq.Workplane("XY", origin=(0, 0, half_height - engagement))
    .pushPoints(sensor_centres)
    .polygon(8, collar_diameter)
    .extrude(collar_rise + engagement)
    .edges(">Z").{rim_operation}(rim_size)
)
body = body.union(collars)

probe_bores = (
    cq.Workplane("XY", origin=(0, 0, instrument_top + overrun))
    .pushPoints(sensor_centres)
    .circle(probe_diameter / 2)
    .extrude(-(collar_rise + 0.49 * half_height + overrun))
)
body = body.cut(probe_bores)
seal_seats = (
    cq.Workplane("XY", origin=(0, 0, instrument_top + overrun))
    .pushPoints(sensor_centres)
    .circle(seal_diameter / 2)
    .extrude(-(seal_depth + overrun))
)
body = body.cut(seal_seats)
"""
        )

        if instrument_fasteners:
            dim("clamp_diameter", unit * rng.uniform(0.095, 0.131))
            section(
                """
clamp_level = half_height + 0.42 * collar_rise
clamp_drills = (
    cq.Workplane("XZ", origin=(0, -collar_diameter / 2 - overrun, clamp_level))
    .pushPoints(sensor_centres)
    .circle(clamp_diameter / 2)
    .extrude(-(collar_diameter / 2 + overrun))
)
body = body.cut(clamp_drills)
"""
            )

    else:
        dim("housing_length", length * rng.uniform(0.59, 0.72))
        dim("housing_width", width * rng.uniform(0.46, 0.55))
        dim("housing_rise", rng.uniform(13, 29))
        dim("ramp_run", length * rng.uniform(0.065, 0.103))
        dim("connector_opening", unit * rng.uniform(0.41, 0.52))
        dim("rim_size", rng.uniform(0.8, 1.45))

        derived.extend(
            [
                "instrument_top = half_height + housing_rise",
                "housing_foot = housing_length / 2 + ramp_run",
                "opening_length = 0.72 * housing_length",
            ]
        )

        rim_operation = "fillet" if rounded_rim else "chamfer"

        section(
            f"""
housing_profile = [
    (-housing_foot, half_height - engagement),
    (housing_foot, half_height - engagement),
    (housing_foot, half_height + 0.12 * housing_rise),
    (housing_length / 2, instrument_top),
    (-housing_length / 2, instrument_top),
    (-housing_foot, half_height + 0.12 * housing_rise),
]
housing = (
    cq.Workplane("XZ")
    .polyline(housing_profile).close()
    .extrude(housing_width / 2, both=True)
    .faces(">Z").edges().{rim_operation}(rim_size)
)
body = body.union(housing)

connector_pocket = (
    cq.Workplane("XY", origin=(0, 0, instrument_top + overrun))
    .slot2D(opening_length, connector_opening)
    .extrude(-(housing_rise + 0.34 * half_height + overrun))
)
body = body.cut(connector_pocket)

gasket_recess = (
    cq.Workplane("XY", origin=(0, 0, instrument_top + overrun))
    .slot2D(opening_length + 0.17 * section_radius, connector_opening + 0.17 * section_radius)
    .extrude(-(0.23 * housing_rise + overrun))
)
body = body.cut(gasket_recess)
"""
        )

        if instrument_fasteners:
            dim("cover_screw_diameter", unit * rng.uniform(0.092, 0.123))
            section(
                """
cover_pattern = [
    (x, y)
    for x in (-0.415 * housing_length, 0.415 * housing_length)
    for y in (-0.29 * housing_width, 0.29 * housing_width)
]
cover_drills = (
    cq.Workplane("XY", origin=(0, 0, instrument_top + overrun))
    .pushPoints(cover_pattern)
    .circle(cover_screw_diameter / 2)
    .extrude(-(0.74 * housing_rise + overrun))
)
body = body.cut(cover_drills)
"""
            )

    dim("connector_diameter", unit * rng.uniform(0.67, 0.78))
    dim("connector_projection", rng.uniform(9, 23))
    dim("contact_bore_diameter", unit * rng.uniform(0.275, 0.345))
    dim("contact_seat_diameter", unit * rng.uniform(0.435, 0.51))
    dim("nose_bevel", rng.uniform(0.65, 1.13))

    derived.extend(
        [
            "connector_face = -half_width - connector_projection",
            "contact_depth = 0.37 * connector_projection",
        ]
    )

    if paired_connectors:
        dim("connector_pitch", length * rng.uniform(0.36, 0.45))
        derived.append(
            "connector_centres = [(-connector_pitch / 2, 0), (connector_pitch / 2, 0)]"
        )
    else:
        derived.append("connector_centres = [(0, 0)]")

    nose_profile = (
        ".polygon(6, connector_diameter)"
        if faceted_nose
        else ".circle(connector_diameter / 2)"
    )

    section(
        f"""
connectors = (
    cq.Workplane("XZ", origin=(0, -half_width + engagement, 0))
    .pushPoints(connector_centres)
    {nose_profile}
    .extrude(connector_projection + engagement)
    .edges("<Y").chamfer(nose_bevel)
)
body = body.union(connectors)

contact_bores = (
    cq.Workplane("XZ", origin=(0, connector_face - overrun, 0))
    .pushPoints(connector_centres)
    .circle(contact_bore_diameter / 2)
    .extrude(-(connector_projection + 0.59 * half_width + overrun))
)
body = body.cut(contact_bores)
contact_seats = (
    cq.Workplane("XZ", origin=(0, connector_face - overrun, 0))
    .pushPoints(connector_centres)
    .circle(contact_seat_diameter / 2)
    .extrude(-(contact_depth + overrun))
)
body = body.cut(contact_seats)
"""
    )

    if retaining_holes:
        dim("retainer_diameter", unit * rng.uniform(0.105, 0.144))
        section(
            """
retainer_offset = 0.69 * connector_diameter
retainer_points = [
    (x + side * retainer_offset, z)
    for x, z in connector_centres
    for side in (-1, 1)
]
retainer_drills = (
    cq.Workplane("XZ", origin=(0, -half_width - overrun, 0))
    .pushPoints(retainer_points)
    .circle(retainer_diameter / 2)
    .extrude(-(0.34 * half_width + overrun))
)
body = body.cut(retainer_drills)
"""
        )

    if rear_recess:
        dim("service_slot_length", length * rng.uniform(0.41, 0.68))
        dim("service_slot_height", height * rng.uniform(0.15, 0.21))

        if base == "buttressed_backbone":
            section(
                """
service_depth = 0.13 * (rear_face - fin_root)
service_slot = (
    cq.Workplane("XZ", origin=(0, rear_face + overrun, 0))
    .slot2D(service_slot_length, service_slot_height)
    .extrude(service_depth + overrun)
)
body = body.cut(service_slot)
"""
            )
        else:
            section(
                """
service_depth = 0.24 * half_width
service_slot = (
    cq.Workplane("XZ", origin=(0, half_width + overrun, 0))
    .slot2D(service_slot_length, service_slot_height)
    .extrude(service_depth + overrun)
)
body = body.cut(service_slot)
"""
            )

    section(
        """
cable_passage = (
    cq.Workplane("YZ", origin=(-length / 2 - overrun, 0, 0))
    .circle(passage_diameter / 2)
    .extrude(length + 2 * overrun)
)
body = body.cut(cable_passage)
"""
    )

    register_profile = (
        ".polygon(6, register_diameter)"
        if hex_register
        else ".circle(register_diameter / 2)"
    )

    section(
        f"""
end_pattern = [
    (y, z)
    for y in (-0.46 * half_width, 0.46 * half_width)
    for z in (-0.38 * half_height, 0.38 * half_height)
]
head_depth = 0.36 * end_thread_depth
for side in (-1, 1):
    end_x = side * (length / 2 + overrun)
    register = (
        cq.Workplane("YZ", origin=(end_x, 0, 0))
        {register_profile}
        .extrude(-side * (register_depth + overrun))
    )
    body = body.cut(register)

    screw_drills = (
        cq.Workplane("YZ", origin=(end_x, 0, 0))
        .pushPoints(end_pattern)
        .circle(end_screw_diameter / 2)
        .extrude(-side * (end_thread_depth + overrun))
    )
    body = body.cut(screw_drills)

    counterbores = (
        cq.Workplane("YZ", origin=(end_x, 0, 0))
        .pushPoints(end_pattern)
        .circle(end_head_diameter / 2)
        .extrude(-side * (head_depth + overrun))
    )
    body = body.cut(counterbores)

result = body
"""
    )

    features = [
        "paired_transverse_connectors"
        if paired_connectors
        else "single_transverse_connector",
        "hexagonal_end_register" if hex_register else "stepped_end_register",
    ]
    if retaining_holes:
        features.append("connector_retaining_holes")
    if rear_recess:
        features.append("rear_service_recess")
    if instrument_fasteners:
        features.append("instrument_face_fasteners")

    edge_treatments = (
        "radiused_instrument_rim" if rounded_rim else "chamfered_instrument_rim",
        "faceted_connector_nose" if faceted_nose else "round_connector_nose",
    )

    branch_config = (
        base,
        architecture,
        tuple(sorted(features)),
        edge_treatments,
    )

    assignments = "\n".join(f"{name} = {value}" for name, value in dimensions)
    code = "\n\n".join(
        [
            "import cadquery as cq",
            assignments,
            "\n".join(derived),
            *sections,
        ]
    ) + "\n"

    linear_params = [name for name, _ in dimensions]
    return code, linear_params, {"branch_config": branch_config}
