GRAMMAR_META = {
    "grammar_id": "g11_nat_blocky_machined_housing",
    "family": "Flange-mounted cross-bore bearing housings",
    "regime": "natural",
    "target_tier": None,
    "target_aspect": "blocky",
    "description": "Machined single and twin journal housings with continuous or forked bearing supports, relieved mounting foundations, and precision cross-bores.",
    "layers": {
        "L1_base_topology": [
            "cylindrical_barrel",
            "rectangular_tower",
            "tapered_pedestal",
            "twin_journal_bridge",
        ],
        "L2_architecture": [
            "continuous_journal",
            "split_cheeks",
            "projecting_collars",
        ],
        "L3_features": [
            "solid_flange",
            "longitudinal_skids",
            "transverse_feet",
            "counterbored_mounts",
            "countersunk_mounts",
            "slotted_mounts",
            "recessed_bearing_seats",
            "paired_side_gussets",
            "radial_lubrication_ports",
            "broached_keyways",
        ],
        "L4_edge_treatments": [
            "rounded_foot",
            "chamfered_foot",
            "rounded_crown",
            "chamfered_crown",
        ],
    },
}


def _fmt(value):
    return f"{value:.2f}".rstrip("0").rstrip(".")


def sample_variant(rng) -> tuple[str, list[str], dict]:
    topology = rng.choice(
        (
            "cylindrical_barrel",
            "rectangular_tower",
            "tapered_pedestal",
            "twin_journal_bridge",
        )
    )
    architecture = rng.choice(
        ("continuous_journal", "split_cheeks", "projecting_collars")
    )
    foundation = rng.choice(
        ("solid_flange", "longitudinal_skids", "transverse_feet")
    )
    mounts = rng.choice(
        ("counterbored_mounts", "countersunk_mounts", "slotted_mounts")
    )

    bearing_seats = rng.random() < 0.69
    gussets = rng.random() < 0.53
    lubrication = rng.random() < 0.61
    keyway = rng.random() < 0.42

    foot_edge = rng.choice(("rounded_foot", "chamfered_foot"))
    crown_edge = None
    if topology in ("rectangular_tower", "tapered_pedestal"):
        crown_edge = rng.choice(("rounded_crown", "chamfered_crown"))

    features = [foundation, mounts]
    if bearing_seats:
        features.append("recessed_bearing_seats")
    if gussets:
        features.append("paired_side_gussets")
    if lubrication:
        features.append("radial_lubrication_ports")
    if keyway:
        features.append("broached_keyways")

    twin = topology == "twin_journal_bridge"

    if twin:
        size = rng.uniform(49.0, 67.0)
        if architecture == "split_cheeks":
            depth = size * rng.uniform(1.45, 2.04)
        elif architecture == "projecting_collars":
            depth = size * rng.uniform(1.08, 1.61)
        else:
            depth = size * rng.uniform(1.26, 1.97)
    else:
        size = rng.uniform(65.0, 94.0)
        if architecture == "split_cheeks":
            depth = size * rng.uniform(1.04, 1.73)
        elif architecture == "projecting_collars":
            depth = size * rng.uniform(0.77, 1.19)
        else:
            depth = size * rng.uniform(0.87, 1.64)

    if architecture == "projecting_collars":
        bore_d = size * rng.uniform(0.285, 0.465)
    elif topology == "rectangular_tower":
        bore_d = size * rng.uniform(0.35, 0.555)
    elif topology == "tapered_pedestal":
        bore_d = size * rng.uniform(0.29, 0.50)
    else:
        bore_d = size * rng.uniform(0.315, 0.545)

    if foundation == "solid_flange":
        foot_t = size * rng.uniform(0.195, 0.315)
    else:
        foot_t = size * rng.uniform(0.135, 0.205)

    if twin:
        foot_t += 0.075 * size

    mount_d = size * rng.uniform(0.078, 0.108)

    params = {}
    sections = []

    def dimension(name, value):
        params[name] = _fmt(value)

    if topology == "cylindrical_barrel":
        dimension("barrel_d", size)
        dimension("barrel_len", depth)
        depth_name = "barrel_len"

        sections.append(
            """barrel_r = barrel_d / 2
half_width = barrel_r
deck_z = -0.74 * barrel_r

body = (cq.Workplane("XZ", origin=(0, barrel_len / 2, 0))
        .circle(barrel_r)
        .extrude(barrel_len))"""
        )

    elif topology == "rectangular_tower":
        dimension("block_w", size * rng.uniform(0.825, 1.15))
        dimension("block_h", size * rng.uniform(1.12, 1.52))
        dimension("block_depth", depth)
        depth_name = "block_depth"

        sections.append(
            """half_width = block_w / 2
deck_z = -0.35 * block_h
block_bottom = deck_z - foot_t / 4
block_top = deck_z + block_h

body = (cq.Workplane("XY", origin=(0, 0, block_bottom))
        .rect(block_w, block_depth)
        .extrude(block_top - block_bottom))"""
        )

    elif topology == "tapered_pedestal":
        dimension("root_w", size * rng.uniform(1.26, 1.58))
        dimension("crown_w", size * rng.uniform(0.57, 0.795))
        dimension("pedestal_h", size * rng.uniform(0.965, 1.285))
        dimension("pedestal_depth", depth)
        depth_name = "pedestal_depth"

        sections.append(
            """half_width = root_w / 2
deck_z = -0.41 * pedestal_h
root_z = deck_z - foot_t / 4
crown_z = deck_z + pedestal_h

profile = [
    (-half_width, root_z),
    (half_width, root_z),
    (crown_w / 2, crown_z),
    (-crown_w / 2, crown_z),
]
body = (cq.Workplane("XZ", origin=(0, pedestal_depth / 2, 0))
        .polyline(profile).close()
        .extrude(pedestal_depth))"""
        )

    else:
        dimension("journal_d", size)
        dimension("journal_pitch", size * rng.uniform(1.055, 1.345))
        dimension("journal_len", depth)
        dimension("bridge_h", size * rng.uniform(0.36, 0.60))
        depth_name = "journal_len"

        sections.append(
            """journal_r = journal_d / 2
journal_x = (-journal_pitch / 2, journal_pitch / 2)
half_width = (journal_pitch + journal_d) / 2
deck_z = -0.74 * journal_r

journals = (cq.Workplane("XZ", origin=(0, journal_len / 2, 0))
            .pushPoints([(x, 0) for x in journal_x])
            .circle(journal_r)
            .extrude(journal_len))

bridge = (cq.Workplane("XZ", origin=(0, journal_len / 2, 0))
          .rect(journal_pitch, bridge_h)
          .extrude(journal_len))
body = journals.union(bridge)"""
        )

    if crown_edge == "rounded_crown":
        dimension("crown_radius", size * rng.uniform(0.055, 0.115))
        sections.append(
            'body = body.edges("|Y and >Z").fillet(crown_radius)'
        )
    elif crown_edge == "chamfered_crown":
        dimension("crown_chamfer", size * rng.uniform(0.045, 0.095))
        sections.append(
            'body = body.edges("|Y and >Z").chamfer(crown_chamfer)'
        )

    dimension("foot_t", foot_t)

    if twin:
        dimension("foot_extension", size * rng.uniform(0.305, 0.38))
    elif topology == "tapered_pedestal":
        dimension("foot_extension", size * rng.uniform(0.315, 0.405))
    else:
        dimension("foot_extension", size * rng.uniform(0.33, 0.485))

    if foundation == "longitudinal_skids":
        dimension("skid_h", size * rng.uniform(0.215, 0.395))
        dimension("skid_w", size * rng.uniform(0.395, 0.495))
    elif foundation == "transverse_feet":
        dimension("pad_h", size * rng.uniform(0.185, 0.355))
        dimension("pad_depth", depth * rng.uniform(0.315, 0.365))

    dimension("mount_d", mount_d)

    if mounts == "counterbored_mounts":
        dimension("bolt_head_d", mount_d * rng.uniform(1.56, 1.78))
        dimension("head_recess", foot_t * rng.uniform(0.32, 0.53))
    elif mounts == "countersunk_mounts":
        dimension("sink_d", mount_d * rng.uniform(1.64, 1.86))
    else:
        dimension("mount_slot_len", size * rng.uniform(0.158, 0.205))

    if foot_edge == "rounded_foot":
        dimension("corner_radius", foot_t * rng.uniform(0.15, 0.235))
        foot_finish = '.edges("|Z").fillet(corner_radius)'
    else:
        dimension("corner_chamfer", foot_t * rng.uniform(0.13, 0.225))
        foot_finish = '.edges("|Z").chamfer(corner_chamfer)'

    if foundation == "solid_flange":
        sections.append(
            f"""foot_w = 2 * (half_width + foot_extension)
mount_x = half_width + 0.56 * foot_extension
mount_y = 0.295 * {depth_name}

foot = (cq.Workplane("XY", origin=(0, 0, deck_z - foot_t))
        .rect(foot_w, {depth_name})
        .extrude(foot_t)
        {foot_finish})"""
        )

    elif foundation == "longitudinal_skids":
        sections.append(
            f"""foot_w = 2 * (half_width + foot_extension)
mount_x = half_width + 0.56 * foot_extension
mount_y = 0.30 * {depth_name}
sole_z = deck_z - foot_t - skid_h
channel_w = foot_w - 2 * skid_w

foot = (cq.Workplane("XY", origin=(0, 0, sole_z))
        .rect(foot_w, {depth_name})
        .extrude(foot_t + skid_h)
        {foot_finish})

channel = (cq.Workplane("XY", origin=(0, 0, sole_z))
           .rect(channel_w, {depth_name} + foot_t)
           .extrude(skid_h))
foot = foot.cut(channel)"""
        )

    else:
        sections.append(
            f"""foot_w = 2 * (half_width + foot_extension)
mount_x = half_width + 0.56 * foot_extension
mount_y = ({depth_name} - pad_depth) / 2
sole_z = deck_z - foot_t - pad_h
relief_span = {depth_name} - 2 * pad_depth

foot = (cq.Workplane("XY", origin=(0, 0, sole_z))
        .rect(foot_w, {depth_name})
        .extrude(foot_t + pad_h)
        {foot_finish})

relief = (cq.Workplane("XY", origin=(0, 0, sole_z))
          .rect(foot_w + foot_t, relief_span)
          .extrude(pad_h))
foot = foot.cut(relief)"""
        )

    sections.append(
        """mount_points = [(x, y) for x in (-mount_x, mount_x)
                for y in (-mount_y, mount_y)]"""
    )

    if mounts == "counterbored_mounts":
        sections.append(
            """foot = (foot.faces(">Z").workplane()
        .pushPoints(mount_points)
        .cboreHole(mount_d, bolt_head_d, head_recess))"""
        )
    elif mounts == "countersunk_mounts":
        sections.append(
            """foot = (foot.faces(">Z").workplane()
        .pushPoints(mount_points)
        .cskHole(mount_d, sink_d, 90))"""
        )
    else:
        sections.append(
            """foot = (foot.faces(">Z").workplane()
        .pushPoints(mount_points)
        .slot2D(mount_slot_len, mount_d, 90)
        .cutThruAll())"""
        )

    sections.append("housing = body.union(foot)")

    if architecture == "projecting_collars":
        dimension("collar_d", size * rng.uniform(0.655, 0.705))
        dimension("collar_len", size * rng.uniform(0.165, 0.335))

        if twin:
            sections.append(
                f"""collar_overlap = foot_t / 4
end_y = {depth_name} / 2 + collar_len

for side in (-1, 1):
    collar_start = side * ({depth_name} / 2 - collar_overlap)
    collars = (cq.Workplane("XZ", origin=(0, collar_start, 0))
               .pushPoints([(x, 0) for x in journal_x])
               .circle(collar_d / 2)
               .extrude(-side * (collar_len + collar_overlap)))
    housing = housing.union(collars)"""
            )
        else:
            sections.append(
                f"""collar_overlap = foot_t / 4
end_y = {depth_name} / 2 + collar_len

for side in (-1, 1):
    collar_start = side * ({depth_name} / 2 - collar_overlap)
    collar = (cq.Workplane("XZ", origin=(0, collar_start, 0))
              .circle(collar_d / 2)
              .extrude(-side * (collar_len + collar_overlap)))
    housing = housing.union(collar)"""
            )

    elif architecture == "split_cheeks":
        dimension("fork_gap", depth * rng.uniform(0.385, 0.665))

        sections.append(
            f"""end_y = {depth_name} / 2
fork_floor = deck_z + 0.14 * foot_t
fork_cut = (cq.Workplane("XY", origin=(0, 0, fork_floor))
            .rect(foot_w, fork_gap)
            .extrude(foot_w + {depth_name}))
housing = housing.cut(fork_cut)"""
        )

    else:
        sections.append(f"end_y = {depth_name} / 2")

    if gussets:
        dimension("rib_t", size * rng.uniform(0.065, 0.105))

        if topology == "rectangular_tower":
            dimension("rib_h", size * rng.uniform(0.61, 0.91))
        elif topology == "tapered_pedestal":
            dimension("rib_h", size * rng.uniform(0.53, 0.73))
        else:
            dimension("rib_h", size * rng.uniform(0.47, 0.635))

        if architecture == "split_cheeks":
            rib_station = f"({depth_name} + fork_gap) / 4"
        else:
            rib_station = f"0.295 * {depth_name}"

        if twin:
            rib_root = "journal_pitch / 2 + 0.38 * journal_r"
        else:
            rib_root = "0.43 * half_width"

        sections.append(
            f"""rib_y = {rib_station}
rib_root = {rib_root}
rib_toe = half_width + 0.15 * foot_extension
rib_bottom = deck_z - foot_t / 4

for side in (-1, 1):
    rib_outline = [
        (side * rib_root, rib_bottom),
        (side * rib_toe, rib_bottom),
        (side * rib_toe, deck_z),
        (side * rib_root, deck_z + rib_h),
    ]
    for y in (-rib_y, rib_y):
        rib = (cq.Workplane("XZ", origin=(0, y + rib_t / 2, 0))
               .polyline(rib_outline).close()
               .extrude(rib_t))
        housing = housing.union(rib)"""
        )

    dimension("bore_d", bore_d)

    if twin:
        sections.append(
            """bore_r = bore_d / 2
drill_start = end_y + foot_t / 2

bores = (cq.Workplane("XZ", origin=(0, drill_start, 0))
         .pushPoints([(x, 0) for x in journal_x])
         .circle(bore_r)
         .extrude(2 * drill_start))
housing = housing.cut(bores)"""
        )
    else:
        sections.append(
            """bore_r = bore_d / 2
drill_start = end_y + foot_t / 2

bore = (cq.Workplane("XZ", origin=(0, drill_start, 0))
        .circle(bore_r)
        .extrude(2 * drill_start))
housing = housing.cut(bore)"""
        )

    if bearing_seats:
        if architecture == "projecting_collars":
            seat_d = bore_d + size * rng.uniform(0.085, 0.125)
            seat_depth = float(params["collar_len"]) * rng.uniform(0.46, 0.79)
        elif architecture == "split_cheeks":
            seat_d = bore_d + size * rng.uniform(0.085, 0.125)
            cheek_t = (depth - float(params["fork_gap"])) / 2
            seat_depth = cheek_t * rng.uniform(0.245, 0.425)
        else:
            seat_d = bore_d + size * rng.uniform(0.095, 0.135)
            seat_depth = depth * rng.uniform(0.075, 0.165)

        dimension("seat_d", seat_d)
        dimension("seat_depth", seat_depth)

        if twin:
            sections.append(
                """for side in (-1, 1):
    seats = (cq.Workplane("XZ", origin=(0, side * end_y, 0))
             .pushPoints([(x, 0) for x in journal_x])
             .circle(seat_d / 2)
             .extrude(side * seat_depth))
    housing = housing.cut(seats)"""
            )
        else:
            sections.append(
                """for side in (-1, 1):
    seat = (cq.Workplane("XZ", origin=(0, side * end_y, 0))
            .circle(seat_d / 2)
            .extrude(side * seat_depth))
    housing = housing.cut(seat)"""
            )

    if keyway:
        dimension("key_width", bore_d * rng.uniform(0.175, 0.255))
        dimension("key_depth", size * rng.uniform(0.024, 0.036))

        if twin:
            sections.append(
                """key_outer = bore_r + key_depth
key_centers = [(x + key_outer / 2, 0) for x in journal_x]
keyways = (cq.Workplane("XZ", origin=(0, drill_start, 0))
           .pushPoints(key_centers)
           .rect(key_outer, key_width)
           .extrude(2 * drill_start))
housing = housing.cut(keyways)"""
            )
        else:
            sections.append(
                """key_outer = bore_r + key_depth
key_cut = (cq.Workplane("XZ", origin=(0, drill_start, 0))
           .center(key_outer / 2, 0)
           .rect(key_outer, key_width)
           .extrude(2 * drill_start))
housing = housing.cut(key_cut)"""
            )

    if lubrication:
        dimension("oil_d", size * rng.uniform(0.043, 0.068))

        if twin and architecture == "split_cheeks":
            sections.append(
                f"""oil_y = ({depth_name} + fork_gap) / 4
oil_points = [(x, y) for x in journal_x for y in (-oil_y, oil_y)]
oil_ports = (cq.Workplane("XY")
             .pushPoints(oil_points)
             .circle(oil_d / 2)
             .extrude(journal_d))
housing = housing.cut(oil_ports)"""
            )
        elif twin:
            sections.append(
                """oil_ports = (cq.Workplane("XY")
             .pushPoints([(x, 0) for x in journal_x])
             .circle(oil_d / 2)
             .extrude(journal_d))
housing = housing.cut(oil_ports)"""
            )
        elif architecture == "split_cheeks":
            sections.append(
                f"""oil_y = ({depth_name} + fork_gap) / 4
oil_ports = (cq.Workplane("XY")
             .pushPoints([(0, -oil_y), (0, oil_y)])
             .circle(oil_d / 2)
             .extrude(foot_w))
housing = housing.cut(oil_ports)"""
            )
        else:
            sections.append(
                """oil_port = (cq.Workplane("XY")
            .circle(oil_d / 2)
            .extrude(foot_w))
housing = housing.cut(oil_port)"""
            )

    sections.append("result = housing")

    declarations = "\n".join(
        f"{name} = {value}" for name, value in params.items()
    )
    code = (
        "import cadquery as cq\n\n"
        + declarations
        + "\n\n"
        + "\n\n".join(sections)
        + "\n"
    )

    branch_tuple = (
        topology,
        architecture,
        tuple(sorted(features)),
        (foot_edge, crown_edge),
    )

    return code, list(params), {"branch_config": branch_tuple}
