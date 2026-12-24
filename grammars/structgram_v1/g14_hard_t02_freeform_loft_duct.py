GRAMMAR_META = {
    "grammar_id": "g14_hard_t02_freeform_loft_duct",
    "family": "Vacuum transition duct",
    "regime": "hard_tier",
    "target_tier": "02_freeform_loft_spline",
    "target_aspect": None,
    "description": (
        "Hollow multi-station vacuum transition ducts with interchangeable "
        "mounting flanges, sculpted flow passages and reinforced hose connections."
    ),
    "layers": {
        "L1_base_topology": [
            "circular_flange",
            "hexagonal_flange",
            "clipped_mounting_plate",
            "rounded_mounting_plate",
        ],
        "L2_architecture": [
            "swept_reducer",
            "flared_pickup",
            "offset_plenum",
        ],
        "L3_features": [
            "counterbored_fasteners",
            "face_seal_groove",
            "hose_retaining_bead",
            "transverse_lock_pin",
            "socket_root_band",
        ],
        "L4_edge_treatments": [
            "double_bevel",
            "rounded_rim",
            "inlet_bevel",
        ],
    },
}


def _fmt(value):
    return f"{value:.2f}".rstrip("0").rstrip(".")


def sample_variant(rng) -> tuple[str, list[str], dict]:
    base = rng.choice(
        (
            "circular_flange",
            "hexagonal_flange",
            "clipped_mounting_plate",
            "rounded_mounting_plate",
        )
    )
    architecture = rng.choice(
        ("swept_reducer", "flared_pickup", "offset_plenum")
    )
    edge = rng.choice(("double_bevel", "rounded_rim", "inlet_bevel"))

    facets = rng.choice((10, 12, 14))
    rectangular = base in (
        "clipped_mounting_plate",
        "rounded_mounting_plate",
    )

    if base == "circular_flange":
        bolt_count = rng.choice((6, 8, 10))
    elif base == "hexagonal_flange":
        bolt_count = 6
    else:
        bolt_count = 4

    features = set()
    if rng.random() < 0.70:
        features.add("counterbored_fasteners")
    if rng.random() < 0.55:
        features.add("face_seal_groove")
    if rng.random() < 0.62:
        features.add("hose_retaining_bead")
    if rng.random() < 0.44:
        features.add("transverse_lock_pin")
    if architecture != "swept_reducer" and rng.random() < 0.55:
        features.add("socket_root_band")

    if not features:
        features.add(
            rng.choice(
                ("counterbored_fasteners", "face_seal_groove", "hose_retaining_bead")
            )
        )

    inlet_r = rng.uniform(23.0, 37.0)
    flange_t = rng.uniform(10.0, 16.5)
    wall = rng.uniform(3.1, 4.6)
    bolt_d = rng.uniform(4.6, 6.0)

    dimensions = {}
    constants = {}
    lines = []

    def dim(name, value):
        dimensions[name] = _fmt(value)

    def add(*statements):
        lines.extend(statements)

    if base == "circular_flange":
        dim("flange_radius", inlet_r + rng.uniform(19.0, 24.0))
        dim("flange_t", flange_t)
        dim("bolt_circle", 2 * (inlet_r + rng.uniform(11.3, 12.8)))
        constants["bolt_count"] = bolt_count
    elif base == "hexagonal_flange":
        dim("across_flats", 2 * (inlet_r + rng.uniform(19.0, 23.0)))
        dim("flange_t", flange_t)
        dim("bolt_circle", 2 * (inlet_r + rng.uniform(11.3, 12.8)))
    elif base == "clipped_mounting_plate":
        dim("plate_width", 2 * (inlet_r + rng.uniform(22.0, 30.0)))
        dim("plate_depth", 2 * (inlet_r + rng.uniform(11.5, 17.0)))
        dim("corner_cut", rng.uniform(9.0, 15.0))
        dim("flange_t", flange_t)
        dim("mount_pitch_x", 2 * (inlet_r + rng.uniform(10.5, 13.0)))
        dim("mount_pitch_y", 2 * (inlet_r * rng.uniform(0.62, 0.82)))
    else:
        dim("plate_width", 2 * (inlet_r + rng.uniform(21.0, 29.0)))
        dim("plate_depth", 2 * (inlet_r + rng.uniform(11.0, 18.0)))
        dim("flange_t", flange_t)
        dim("corner_radius", rng.uniform(7.0, 13.0))
        dim("mount_pitch_x", 2 * (inlet_r + rng.uniform(10.0, 12.5)))
        dim("mount_pitch_y", 2 * (inlet_r * rng.uniform(0.65, 0.85)))

    dim("bolt_d", bolt_d)

    if "counterbored_fasteners" in features:
        dim("head_d", bolt_d + rng.uniform(3.3, 4.2))
        dim("head_depth", rng.uniform(2.6, 4.0))

    if "face_seal_groove" in features:
        dim("seal_width", rng.uniform(2.0, 2.8))
        dim("seal_depth", rng.uniform(1.2, 1.9))

    if edge == "double_bevel":
        dim("rim_bevel", rng.uniform(1.0, 1.7))
    elif edge == "rounded_rim":
        dim("rim_radius", rng.uniform(1.2, 2.1))
    else:
        dim("rim_bevel", rng.uniform(1.1, 1.9))

    dim("inlet_r", inlet_r)
    dim("wall", wall)
    constants["facets"] = facets

    if architecture == "swept_reducer":
        rise = rng.uniform(53.0, 91.0)
        neck_r = inlet_r * rng.uniform(0.59, 0.82)
        dim("transition_height", rise)
        dim("neck_r", neck_r)
        dim("sweep", rng.uniform(0.48, 1.10) * inlet_r)
        dim("socket_length", rng.uniform(25.0, 43.0))
        dim("shoulder_width", rng.uniform(3.0, 5.5))
        dim("shoulder_height", rng.uniform(5.0, 8.0))
    elif architecture == "flared_pickup":
        rise = rng.uniform(40.0, 72.0)
        dim("transition_height", rise)
        dim("mouth_half_width", inlet_r * rng.uniform(1.28, 1.77))
        dim("mouth_half_depth", inlet_r * rng.uniform(0.53, 0.78))
        dim("socket_length", rng.uniform(19.0, 31.0))
        dim("lip_projection", rng.uniform(2.3, 4.2))
        dim("lip_height", rng.uniform(3.0, 5.2))
    else:
        rise = rng.uniform(58.0, 98.0)
        dim("transition_height", rise)
        dim("neck_r", inlet_r * rng.uniform(0.72, 0.98))
        dim("plenum_width", inlet_r * rng.uniform(1.20, 1.50))
        dim("plenum_depth", inlet_r * rng.uniform(1.03, 1.24))
        dim("offset_x", inlet_r * rng.uniform(0.42, 0.88))
        dim("offset_y", inlet_r * rng.uniform(0.25, 0.60))
        dim("socket_length", rng.uniform(23.0, 38.0))

    dim("socket_wall", wall + rng.uniform(1.2, 2.5))

    if "hose_retaining_bead" in features:
        dim("bead_height", rng.uniform(2.0, 3.5))
        dim("bead_projection", rng.uniform(1.4, 2.5))

    if "transverse_lock_pin" in features:
        dim("pin_d", rng.uniform(3.0, 4.7))

    if "socket_root_band" in features:
        dim("band_height", rng.uniform(3.5, 5.2))
        dim("band_projection", rng.uniform(2.1, 3.5))

    if base == "circular_flange":
        add(
            'flange = (cq.Workplane("XY")',
            "          .circle(flange_radius)",
            "          .extrude(flange_t))",
        )
    elif base == "hexagonal_flange":
        add(
            "corner_diameter = across_flats / math.cos(math.pi / 6)",
            'flange = (cq.Workplane("XY")',
            "          .polygon(6, corner_diameter)",
            "          .extrude(flange_t))",
        )
    elif base == "clipped_mounting_plate":
        add(
            "a = plate_width / 2",
            "b = plate_depth / 2",
            "outline = [",
            "    (-a + corner_cut, -b), (a - corner_cut, -b),",
            "    (a, -b + corner_cut), (a, b - corner_cut),",
            "    (a - corner_cut, b), (-a + corner_cut, b),",
            "    (-a, b - corner_cut), (-a, -b + corner_cut),",
            "]",
            'flange = (cq.Workplane("XY")',
            "          .polyline(outline).close()",
            "          .extrude(flange_t))",
        )
    else:
        add(
            'flange = (cq.Workplane("XY")',
            "          .rect(plate_width, plate_depth)",
            "          .extrude(flange_t)",
            '          .edges("|Z").fillet(corner_radius))',
        )

    if edge == "double_bevel":
        add(
            'flange = flange.faces(">Z or <Z").edges().chamfer(rim_bevel)',
        )
    elif edge == "rounded_rim":
        add(
            'flange = flange.faces(">Z").edges().fillet(rim_radius)',
        )
    else:
        add(
            'flange = flange.faces("<Z").edges().chamfer(rim_bevel)',
        )

    add("")

    if rectangular:
        add(
            'mounts = (flange.faces(">Z").workplane()',
            "          .rect(mount_pitch_x, mount_pitch_y, forConstruction=True)",
            "          .vertices())",
        )
    elif base == "hexagonal_flange":
        add(
            'mounts = (flange.faces(">Z").workplane()',
            "          .polarArray(bolt_circle / 2, 0, 360, 6))",
        )
    else:
        add(
            'mounts = (flange.faces(">Z").workplane()',
            "          .polarArray(bolt_circle / 2, 0, 360, bolt_count))",
        )

    if "counterbored_fasteners" in features:
        add("flange = mounts.cboreHole(bolt_d, head_d, head_depth)")
    else:
        add("flange = mounts.hole(bolt_d)")

    if "face_seal_groove" in features:
        add(
            "",
            "seal_inner_r = inlet_r + 0.4 * wall",
            'seal = (cq.Workplane("XY")',
            "        .circle(seal_inner_r + seal_width)",
            "        .circle(seal_inner_r)",
            "        .extrude(seal_depth))",
            "flange = flange.cut(seal)",
        )

    add(
        "",
        "pitch = 2 * math.pi / facets",
        "angles = [math.pi / 2 + (i + 0.5) * pitch for i in range(facets)]",
        "directions = [(math.cos(a), math.sin(a)) for a in angles]",
        "inlet_sections = [",
        "    [((inlet_r - inset) * u, (inlet_r - inset) * v) for u, v in directions]",
        "    for inset in (0, wall)",
        "]",
        "overlap = 0.25 * wall",
        'inlet_tool = (cq.Workplane("XY", origin=(0, 0, -overlap))',
        "              .polyline(inlet_sections[1]).close()",
        "              .extrude(flange_t + 2 * overlap))",
        "flange = flange.cut(inlet_tool)",
        "",
    )

    if architecture == "swept_reducer":
        add(
            "bend_r = 0.62 * inlet_r + 0.38 * neck_r",
            "bend_sections = [",
            "    [(0.22 * sweep + (bend_r - inset) * u, (bend_r - inset) * v)",
            "     for u, v in directions]",
            "    for inset in (0, wall)",
            "]",
            "exit_sections = [",
            "    [(sweep + (neck_r - inset) * u, (neck_r - inset) * v)",
            "     for u, v in directions]",
            "    for inset in (0, wall)",
            "]",
            "",
            "lofts = []",
            "for inlet, bend, outlet in zip(inlet_sections, bend_sections, exit_sections):",
            '    transition = (cq.Workplane("XY", origin=(0, 0, flange_t))',
            "                  .polyline(inlet).close()",
            "                  .workplane(offset=0.48 * transition_height)",
            "                  .polyline(bend).close()",
            "                  .workplane(offset=0.52 * transition_height)",
            "                  .polyline(outlet).close()",
            "                  .loft(ruled=False))",
            "    lofts.append(transition)",
            "",
            "duct = lofts[0].cut(lofts[1])",
            "socket_z = flange_t + transition_height",
            "socket_r = neck_r - wall + socket_wall",
            "socket_outline = [(sweep + socket_r * u, socket_r * v) for u, v in directions]",
            'socket = (cq.Workplane("XY", origin=(0, 0, socket_z))',
            "          .polyline(socket_outline).close()",
            "          .extrude(socket_length))",
            "",
            "shoulder_r = socket_r + shoulder_width",
            "shoulder_outline = [(sweep + shoulder_r * u, shoulder_r * v)",
            "                    for u, v in directions]",
            'shoulder = (cq.Workplane("XY", origin=(0, 0, socket_z))',
            "            .polyline(shoulder_outline).close()",
            "            .extrude(shoulder_height))",
            "socket = socket.union(shoulder)",
        )
        center_x = "sweep"
        center_y = "0"
        radius_x = "socket_r"
        radius_y = "socket_r"

    elif architecture == "flared_pickup":
        add(
            "throat_x = 0.70 * inlet_r + 0.30 * mouth_half_width",
            "throat_y = 0.35 * inlet_r + 0.65 * mouth_half_depth",
            "throat_sections = [",
            "    [((throat_x - inset) * u, (throat_y - inset) * v)",
            "     for u, v in directions]",
            "    for inset in (0, wall)",
            "]",
            "exit_sections = [",
            "    [((mouth_half_width - inset) * u, (mouth_half_depth - inset) * v)",
            "     for u, v in directions]",
            "    for inset in (0, wall)",
            "]",
            "",
            "lofts = []",
            "for inlet, throat, mouth in zip(inlet_sections, throat_sections, exit_sections):",
            '    diffuser = (cq.Workplane("XY", origin=(0, 0, flange_t))',
            "                .polyline(inlet).close()",
            "                .workplane(offset=0.55 * transition_height)",
            "                .polyline(throat).close()",
            "                .workplane(offset=0.45 * transition_height)",
            "                .polyline(mouth).close()",
            "                .loft(ruled=False))",
            "    lofts.append(diffuser)",
            "",
            "duct = lofts[0].cut(lofts[1])",
            "socket_z = flange_t + transition_height",
            "socket_x = mouth_half_width - wall + socket_wall",
            "socket_y = mouth_half_depth - wall + socket_wall",
            "socket_outline = [(socket_x * u, socket_y * v) for u, v in directions]",
            'socket = (cq.Workplane("XY", origin=(0, 0, socket_z))',
            "          .polyline(socket_outline).close()",
            "          .extrude(socket_length))",
            "",
            "lip_z = socket_z + socket_length - lip_height",
            "lip_outline = [((socket_x + lip_projection) * u,",
            "                (socket_y + lip_projection) * v) for u, v in directions]",
            'lip = (cq.Workplane("XY", origin=(0, 0, lip_z))',
            "       .polyline(lip_outline).close()",
            "       .extrude(lip_height))",
            "socket = socket.union(lip)",
        )
        center_x = "0"
        center_y = "0"
        radius_x = "socket_x"
        radius_y = "socket_y"

    else:
        add(
            "plenum_sections = [",
            "    [(0.38 * offset_x + (plenum_width - inset) * u,",
            "      0.62 * offset_y + (plenum_depth - inset) * v)",
            "     for u, v in directions]",
            "    for inset in (0, wall)",
            "]",
            "exit_sections = [",
            "    [(offset_x + (neck_r - inset) * u,",
            "      offset_y + (neck_r - inset) * v) for u, v in directions]",
            "    for inset in (0, wall)",
            "]",
            "",
            "lofts = []",
            "for inlet, chamber, outlet in zip(inlet_sections, plenum_sections, exit_sections):",
            '    plenum = (cq.Workplane("XY", origin=(0, 0, flange_t))',
            "              .polyline(inlet).close()",
            "              .workplane(offset=0.43 * transition_height)",
            "              .polyline(chamber).close()",
            "              .workplane(offset=0.57 * transition_height)",
            "              .polyline(outlet).close()",
            "              .loft(ruled=False))",
            "    lofts.append(plenum)",
            "",
            "duct = lofts[0].cut(lofts[1])",
            "socket_z = flange_t + transition_height",
            "socket_r = neck_r - wall + socket_wall",
            "socket_outline = [(offset_x + socket_r * u, offset_y + socket_r * v)",
            "                  for u, v in directions]",
            'socket = (cq.Workplane("XY", origin=(0, 0, socket_z))',
            "          .polyline(socket_outline).close()",
            "          .extrude(socket_length))",
        )
        center_x = "offset_x"
        center_y = "offset_y"
        radius_x = "socket_r"
        radius_y = "socket_r"

    def expanded_outline(name, projection):
        x_expr = f"({radius_x} + {projection}) * u"
        y_expr = f"({radius_y} + {projection}) * v"
        if center_x != "0":
            x_expr = f"{center_x} + {x_expr}"
        if center_y != "0":
            y_expr = f"{center_y} + {y_expr}"
        add(
            f"{name} = [",
            f"    ({x_expr},",
            f"     {y_expr}) for u, v in directions",
            "]",
        )

    if "socket_root_band" in features:
        add("")
        expanded_outline("band_outline", "band_projection")
        add(
            'band = (cq.Workplane("XY", origin=(0, 0, socket_z))',
            "        .polyline(band_outline).close()",
            "        .extrude(band_height))",
            "socket = socket.union(band)",
        )

    if "hose_retaining_bead" in features:
        add("")
        if architecture == "flared_pickup":
            add("bead_z = socket_z + 0.57 * socket_length")
        else:
            add("bead_z = socket_z + 0.76 * socket_length")
        expanded_outline("bead_outline", "bead_projection")
        add(
            'bead = (cq.Workplane("XY", origin=(0, 0, bead_z))',
            "        .polyline(bead_outline).close()",
            "        .extrude(bead_height))",
            "socket = socket.union(bead)",
        )

    add("")
    if edge == "rounded_rim":
        add(
            'socket = socket.faces(">Z").edges().fillet(0.18 * socket_wall)',
        )
    elif edge == "double_bevel":
        add(
            'socket = socket.faces(">Z").edges().chamfer(0.22 * socket_wall)',
        )
    else:
        add(
            'socket = socket.faces(">Z").edges().chamfer(0.15 * socket_wall)',
        )

    add(
        'socket_bore = (cq.Workplane("XY", origin=(0, 0, socket_z - overlap))',
        "               .polyline(exit_sections[1]).close()",
        "               .extrude(socket_length + 2 * overlap))",
        "socket = socket.cut(socket_bore)",
    )

    if "transverse_lock_pin" in features:
        add("")
        if architecture == "flared_pickup":
            add("pin_z = socket_z + 0.395 * socket_length")
        else:
            add("pin_z = socket_z + 0.51 * socket_length")

        if center_y == "0":
            pin_start = f"{radius_y} + socket_wall"
        else:
            pin_start = f"{center_y} + {radius_y} + socket_wall"

        add(
            f'pin_tool = (cq.Workplane("XZ", origin=({center_x}, {pin_start}, pin_z))',
            "            .circle(pin_d / 2)",
            f"            .extrude(2 * ({radius_y} + socket_wall)))",
            "socket = socket.cut(pin_tool)",
        )

    add(
        "",
        "result = flange.union(duct).union(socket)",
    )

    header = [
        "import cadquery as cq",
        "import math",
        "",
    ]
    header.extend(f"{name} = {value}" for name, value in dimensions.items())
    header.extend(f"{name} = {value}" for name, value in constants.items())

    code = "\n".join(header + [""] + lines) + "\n"
    branch_config = (
        base,
        architecture,
        facets,
        bolt_count,
        tuple(sorted(features)),
        edge,
    )

    return code, list(dimensions), {"branch_config": branch_config}
