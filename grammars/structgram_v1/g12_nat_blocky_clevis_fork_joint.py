GRAMMAR_META = {
    "grammar_id": "g12_nat_blocky_clevis_fork_joint",
    "family": "Socket-mounted clevis fork joint",
    "regime": "natural",
    "target_tier": None,
    "target_aspect": "blocky",
    "description": "Compact clevis connector with a machined mounting socket, load-bearing bridge, and paired cross-drilled pin ears.",
    "layers": {
        "L1_base_topology": [
            "stepped_round_socket",
            "square_socket",
            "hex_wrench_socket",
            "tapered_bell_socket",
        ],
        "L2_architecture": [
            "round_head_ears",
            "tapered_neck_ears",
            "flat_crown_ears",
        ],
        "L3_features": [
            "pin_bearing_pads",
            "pin_head_counterbore",
            "radial_lock_screw",
            "socket_register",
            "through_socket",
        ],
        "L4_edge_treatments": [
            "rounded_bridge",
            "chamfered_bridge",
            "rounded_ear_rims",
            "chamfered_ear_rims",
            "socket_entry_chamfer",
        ],
    },
}


def _fmt(value):
    return f"{value:.2f}".rstrip("0").rstrip(".")


def sample_variant(rng) -> tuple[str, list[str], dict]:
    base = rng.choice(GRAMMAR_META["layers"]["L1_base_topology"])
    architecture = rng.choice(GRAMMAR_META["layers"]["L2_architecture"])

    bearing_pads = rng.random() < 0.52
    counterbore = rng.random() < 0.49
    lock_screw = rng.random() < 0.54
    socket_register = rng.random() < 0.47
    through_socket = rng.random() < 0.38

    bridge_edge = rng.choice(("rounded_bridge", "chamfered_bridge"))
    ear_edge = rng.choice(("rounded_ear_rims", "chamfered_ear_rims"))
    entry_chamfer = rng.random() < 0.78

    features = tuple(
        name
        for name, enabled in (
            ("pin_bearing_pads", bearing_pads),
            ("pin_head_counterbore", counterbore),
            ("radial_lock_screw", lock_screw),
            ("socket_register", socket_register),
            ("through_socket", through_socket),
        )
        if enabled
    )

    edge_treatments = (bridge_edge, ear_edge)
    if entry_chamfer:
        edge_treatments += ("socket_entry_chamfer",)

    ear_depth = rng.uniform(45.0, 73.0)
    ear_t = ear_depth * rng.uniform(0.24, 0.38)
    fork_gap = ear_depth * rng.uniform(0.48, 0.85)
    fork_span = fork_gap + 2 * ear_t

    bridge_w = fork_span + rng.uniform(8.0, 14.0)
    bridge_d = ear_depth + rng.uniform(9.0, 18.0)
    bridge_t = ear_depth * rng.uniform(0.235, 0.36)
    seat_size = min(bridge_w, bridge_d)

    socket_len = seat_size * rng.uniform(0.34, 0.65)
    socket_bore = seat_size * rng.uniform(0.28, 0.43)
    pin_d = ear_depth * rng.uniform(0.29, 0.415)

    if architecture == "round_head_ears":
        pin_height = ear_depth * rng.uniform(0.57, 0.91)
    elif architecture == "tapered_neck_ears":
        pin_height = ear_depth * rng.uniform(0.69, 1.02)
    else:
        pin_height = ear_depth * rng.uniform(0.58, 0.96)

    params = {}

    if base == "stepped_round_socket":
        params["flange_d"] = seat_size * rng.uniform(1.02, 1.25)
        params["flange_t"] = socket_len * rng.uniform(0.24, 0.34)
        params["neck_d"] = seat_size * rng.uniform(0.67, 0.83)
        params["socket_len"] = socket_len
    elif base == "square_socket":
        params["socket_w"] = seat_size * rng.uniform(0.72, 0.91)
        params["socket_len"] = socket_len
        params["socket_corner"] = seat_size * rng.uniform(0.055, 0.105)
    elif base == "hex_wrench_socket":
        params["hex_d"] = seat_size * rng.uniform(0.82, 0.97)
        params["socket_len"] = socket_len
    else:
        params["bell_d"] = seat_size * rng.uniform(1.02, 1.24)
        params["throat_d"] = seat_size * rng.uniform(0.65, 0.79)
        params["socket_len"] = socket_len
        params["rim_t"] = socket_len * rng.uniform(0.17, 0.28)

    params["socket_bore_d"] = socket_bore

    if not through_socket:
        params["socket_depth"] = socket_len * rng.uniform(0.76, 0.87)

    if socket_register:
        params["register_d"] = socket_bore * rng.uniform(1.22, 1.37)
        params["register_depth"] = socket_len * rng.uniform(0.13, 0.22)

    if lock_screw:
        params["lock_d"] = min(
            socket_len * rng.uniform(0.13, 0.185),
            socket_bore * 0.31,
        )

    if entry_chamfer:
        params["entry_break"] = min(
            socket_len * rng.uniform(0.025, 0.043),
            seat_size * 0.014,
        )

    params["bridge_w"] = bridge_w
    params["bridge_d"] = bridge_d
    params["bridge_t"] = bridge_t

    if bridge_edge == "rounded_bridge":
        params["bridge_radius"] = min(
            bridge_t * rng.uniform(0.16, 0.235),
            0.36 * min(bridge_w - fork_span, bridge_d - ear_depth),
        )
    else:
        params["bridge_chamfer"] = min(
            bridge_t * rng.uniform(0.105, 0.19),
            0.32 * min(bridge_w - fork_span, bridge_d - ear_depth),
        )

    params["ear_depth"] = ear_depth
    params["ear_t"] = ear_t
    params["fork_gap"] = fork_gap
    params["pin_height"] = pin_height
    params["pin_d"] = pin_d

    if architecture == "tapered_neck_ears":
        params["head_radius"] = ear_depth * rng.uniform(0.345, 0.41)
        params["root_height"] = pin_height * rng.uniform(0.15, 0.31)
    elif architecture == "flat_crown_ears":
        params["crown_height"] = ear_depth * rng.uniform(0.335, 0.47)
        params["crown_radius"] = min(
            ear_depth * rng.uniform(0.055, 0.095),
            ear_t * 0.23,
        )

    if ear_edge == "rounded_ear_rims":
        params["ear_round"] = min(
            ear_t * rng.uniform(0.055, 0.10),
            ear_depth * 0.025,
        )
    else:
        params["ear_break"] = min(
            ear_t * rng.uniform(0.045, 0.085),
            ear_depth * 0.022,
        )

    if bearing_pads:
        params["pad_d"] = ear_depth * rng.uniform(0.555, 0.60)
        params["pad_t"] = ear_t * rng.uniform(0.24, 0.46)

    if counterbore:
        params["head_d"] = pin_d * rng.uniform(1.19, 1.28)
        params["head_depth"] = ear_t * rng.uniform(0.15, 0.25)

    lines = ["import cadquery as cq", ""]
    lines.extend(f"{name} = {_fmt(value)}" for name, value in params.items())
    lines.append("")

    if base == "stepped_round_socket":
        lines.extend([
            "flange_r = flange_d / 2",
            "neck_r = neck_d / 2",
            "shoulder_z = flange_t - socket_len",
            "socket_profile = [",
            "    (0, -socket_len),",
            "    (flange_r, -socket_len),",
            "    (flange_r, shoulder_z),",
            "    (neck_r, shoulder_z),",
            "    (neck_r, 0),",
            "    (0, 0),",
            "]",
            "socket = (",
            '    cq.Workplane("XZ")',
            "    .polyline(socket_profile).close()",
            "    .revolve(360, (0, 0), (0, 1))",
            ")",
        ])
    elif base == "square_socket":
        lines.extend([
            "socket = (",
            '    cq.Workplane("XY")',
            "    .rect(socket_w, socket_w)",
            "    .extrude(-socket_len)",
            '    .edges("|Z").fillet(socket_corner)',
            ")",
        ])
    elif base == "hex_wrench_socket":
        lines.extend([
            "socket = (",
            '    cq.Workplane("XY")',
            "    .polygon(6, hex_d)",
            "    .extrude(-socket_len)",
            ")",
        ])
    else:
        lines.extend([
            "bell_r = bell_d / 2",
            "throat_r = throat_d / 2",
            "bell_profile = [",
            "    (0, -socket_len),",
            "    (bell_r, -socket_len),",
            "    (bell_r, rim_t - socket_len),",
            "    (throat_r, 0),",
            "    (0, 0),",
            "]",
            "socket = (",
            '    cq.Workplane("XZ")',
            "    .polyline(bell_profile).close()",
            "    .revolve(360, (0, 0), (0, 1))",
            ")",
        ])

    lines.append("")

    if through_socket:
        lines.append(
            'socket = socket.faces("<Z").workplane().hole(socket_bore_d)'
        )
    else:
        lines.append(
            'socket = socket.faces("<Z").workplane().hole(socket_bore_d, socket_depth)'
        )

    if socket_register:
        lines.extend([
            "socket = (",
            '    socket.faces("<Z").workplane()',
            "    .circle(register_d / 2)",
            "    .cutBlind(-register_depth)",
            ")",
        ])

    if entry_chamfer:
        lines.append(
            'socket = socket.faces("<Z").edges().chamfer(entry_break)'
        )

    if lock_screw:
        lines.append("")
        if base == "stepped_round_socket":
            lines.append("lock_reach = flange_d / 2")
        elif base == "square_socket":
            lines.append("lock_reach = 0.6 * socket_w")
        elif base == "hex_wrench_socket":
            lines.append("lock_reach = hex_d / 2")
        else:
            lines.append("lock_reach = 0.6 * bell_d")

        lines.extend([
            "lock_z = -0.46 * socket_len",
            "lock_drill = (",
            '    cq.Workplane("XZ", origin=(0, 0, lock_z))',
            "    .circle(lock_d / 2)",
            "    .extrude(lock_reach)",
            ")",
            "socket = socket.cut(lock_drill)",
        ])

    lines.extend([
        "",
        "seat_overlap = 0.12 * bridge_t",
        "bridge = (",
        '    cq.Workplane("XY", origin=(0, 0, -seat_overlap))',
        "    .rect(bridge_w, bridge_d)",
        "    .extrude(bridge_t + seat_overlap)",
    ])

    if bridge_edge == "rounded_bridge":
        lines.append('    .edges("|Z").fillet(bridge_radius)')
    else:
        lines.append('    .edges("|Z").chamfer(bridge_chamfer)')

    lines.append(")")

    if through_socket:
        lines.append(
            'bridge = bridge.faces(">Z").workplane().hole(socket_bore_d)'
        )

    lines.extend([
        "body = socket.union(bridge)",
        "",
        "inner_x = fork_gap / 2",
        "outer_x = inner_x + ear_t",
        "pin_z = bridge_t + pin_height",
        "root_z = 0.78 * bridge_t",
    ])

    if architecture == "round_head_ears":
        lines.extend([
            "half_depth = ear_depth / 2",
            "ear = (",
            '    cq.Workplane("YZ", origin=(inner_x, 0, 0))',
            "    .moveTo(-half_depth, root_z)",
            "    .lineTo(half_depth, root_z)",
            "    .lineTo(half_depth, pin_z)",
            "    .threePointArc((0, pin_z + half_depth), (-half_depth, pin_z))",
            "    .close().extrude(ear_t)",
            ")",
        ])
    elif architecture == "tapered_neck_ears":
        lines.extend([
            "half_depth = ear_depth / 2",
            "heel_z = bridge_t + root_height",
            "ear = (",
            '    cq.Workplane("YZ", origin=(inner_x, 0, 0))',
            "    .moveTo(-half_depth, root_z)",
            "    .lineTo(half_depth, root_z)",
            "    .lineTo(half_depth, heel_z)",
            "    .lineTo(head_radius, pin_z)",
            "    .threePointArc((0, pin_z + head_radius), (-head_radius, pin_z))",
            "    .lineTo(-half_depth, heel_z)",
            "    .close().extrude(ear_t)",
            ")",
        ])
    else:
        lines.extend([
            "crown_z = pin_z + crown_height",
            "ear = (",
            '    cq.Workplane("XY", origin=(inner_x + ear_t / 2, 0, root_z))',
            "    .rect(ear_t, ear_depth)",
            "    .extrude(crown_z - root_z)",
            '    .edges("|X and >Z").fillet(crown_radius)',
            ")",
        ])

    if ear_edge == "rounded_ear_rims":
        lines.append('ear = ear.faces(">X").edges().fillet(ear_round)')
    else:
        lines.append('ear = ear.faces(">X").edges().chamfer(ear_break)')

    if bearing_pads:
        lines.extend([
            "",
            "pad_overlap = 0.2 * ear_t",
            "pad = (",
            '    cq.Workplane("YZ", origin=(outer_x - pad_overlap, 0, pin_z))',
            "    .circle(pad_d / 2)",
            "    .extrude(pad_t + pad_overlap)",
            ")",
            "ear = ear.union(pad)",
            "pin_face = outer_x + pad_t",
        ])
    else:
        lines.append("pin_face = outer_x")

    lines.extend([
        "",
        'body = body.union(ear).union(ear.mirror("YZ"))',
        "",
        "drill_allowance = 0.2 * ear_t",
        "drill_start = pin_face + drill_allowance",
        "pin_drill = (",
        '    cq.Workplane("YZ", origin=(-drill_start, 0, pin_z))',
        "    .circle(pin_d / 2)",
        "    .extrude(2 * drill_start)",
        ")",
    ])

    if counterbore:
        lines.extend([
            "body = body.cut(pin_drill)",
            "",
            "head_recess = (",
            '    cq.Workplane("YZ", origin=(drill_start, 0, pin_z))',
            "    .circle(head_d / 2)",
            "    .extrude(-head_depth - drill_allowance)",
            ")",
            "result = body.cut(head_recess)",
        ])
    else:
        lines.append("result = body.cut(pin_drill)")

    code = "\n".join(lines) + "\n"
    branch = (base, architecture, features, edge_treatments)
    return code, list(params), {"branch_config": branch}
