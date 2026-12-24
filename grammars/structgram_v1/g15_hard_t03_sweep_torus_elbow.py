GRAMMAR_META = {
    "grammar_id": "g15_hard_t03_sweep_torus_elbow",
    "family": "Flanged swept-pipe manifolds",
    "regime": "hard_tier",
    "target_tier": "03_sweep_torus_manifold",
    "target_aspect": None,
    "family_inspiration": "freutek-att0011-precision-vise-1",
    "description": (
        "Double-bend hollow pipe manifolds with reinforced polygonal end "
        "flanges, machined sealing interfaces, mounting saddles and service ports."
    ),
    "layers": {
        "L1_base_topology": [
            "planar_return_bend",
            "vertical_offset_bend",
            "rising_spatial_elbow",
            "transverse_spatial_elbow",
        ],
        "L2_architecture": [
            "mounting_saddle",
            "service_branch",
            "saddle_and_service_branch",
        ],
        "L3_features": [
            "hexagonal_bolt_flange",
            "octagonal_bolt_flange",
            "counterbored_fasteners",
            "countersunk_fasteners",
            "radial_hub_gussets",
            "annular_seal_recess",
            "indexed_outlet_flange",
            "slotted_mounting_feet",
            "counterbored_mounting_feet",
            "hexagonal_service_boss",
            "round_service_boss",
            "stepped_service_bore",
        ],
        "L4_edge_treatments": [
            "chamfered_flange_rims",
            "radiused_flange_rims",
            "chamfered_hub_shoulders",
            "radiused_hub_shoulders",
            "rounded_saddle_corners",
            "chamfered_saddle_corners",
        ],
    },
}


def _fmt(value):
    return f"{value:.2f}".rstrip("0").rstrip(".")


def sample_variant(rng) -> tuple[str, list[str], dict]:
    topology = rng.choice(GRAMMAR_META["layers"]["L1_base_topology"])
    architecture = rng.choice(GRAMMAR_META["layers"]["L2_architecture"])

    has_saddle = architecture != "service_branch"
    has_service = architecture != "mounting_saddle"

    bolt_count = rng.choice((6, 8))
    fastening = rng.choice(("counterbore", "countersink"))
    gussets = rng.random() < 0.76
    seal_recess = rng.random() < 0.72
    indexed_outlet = rng.random() < 0.58

    saddle_holes = (
        rng.choice(("slots", "counterbores")) if has_saddle else None
    )
    saddle_edges = (
        rng.choice(("rounded", "chamfered")) if has_saddle else None
    )
    service_shape = (
        rng.choice(("hexagonal", "round")) if has_service else None
    )
    stepped_service = has_service and rng.random() < 0.62

    flange_edges = rng.choice(("chamfered", "radiused"))
    hub_edges = rng.choice(("chamfered", "radiused"))

    features = [
        f"{bolt_count}_bolt_flange",
        fastening,
    ]
    if gussets:
        features.append("radial_hub_gussets")
    if seal_recess:
        features.append("annular_seal_recess")
    if indexed_outlet:
        features.append("indexed_outlet_flange")
    if has_saddle:
        features.append(f"mount_{saddle_holes}")
    if has_service:
        features.append(f"{service_shape}_service_boss")
        if stepped_service:
            features.append("stepped_service_bore")

    treatments = [
        f"{flange_edges}_flange_rims",
        f"{hub_edges}_hub_shoulders",
    ]
    if has_saddle:
        treatments.append(f"{saddle_edges}_saddle_corners")

    branch = (
        topology,
        architecture,
        tuple(sorted(features)),
        tuple(treatments),
    )

    dimensions = []
    linear_params = []

    def dimension(name, value):
        dimensions.append(f"{name} = {_fmt(value)}")
        linear_params.append(name)

    tube_d = round(rng.uniform(17.5, 26.5), 2)
    radius = tube_d / 2

    def scaled(low, high):
        return radius * rng.uniform(low, high)

    if topology == "planar_return_bend":
        dimension("return_radius", scaled(2.65, 4.15))
        dimension("bridge_length", scaled(3.65, 7.65))
        dimension("inlet_length", scaled(3.25, 6.85))
        dimension("return_length", scaled(3.25, 7.45))
    elif topology == "vertical_offset_bend":
        dimension("lower_radius", scaled(2.50, 3.95))
        dimension("upper_radius", scaled(2.55, 4.25))
        dimension("riser_length", scaled(3.75, 7.25))
        dimension("inlet_length", scaled(3.10, 5.85))
        dimension("outlet_length", scaled(3.20, 6.35))
    elif topology == "rising_spatial_elbow":
        dimension("plan_radius", scaled(2.55, 4.40))
        dimension("rise_radius", scaled(2.55, 4.15))
        dimension("cross_length", scaled(3.65, 7.45))
        dimension("inlet_length", scaled(3.20, 6.55))
        dimension("vertical_length", scaled(3.15, 6.95))
    else:
        dimension("lift_radius", scaled(2.60, 4.35))
        dimension("side_radius", scaled(2.55, 4.30))
        dimension("upright_length", scaled(3.70, 7.55))
        dimension("inlet_length", scaled(3.15, 6.25))
        dimension("side_length", scaled(3.20, 7.10))

    dimension("tube_od", tube_d)
    dimension("wall_t", scaled(0.315, 0.385))

    flange_r = scaled(2.22, 2.48)
    dimension("flange_flat_width", 2 * flange_r)
    dimension("flange_t", scaled(0.78, 1.02))
    dimension("hub_length", scaled(0.83, 1.16))
    dimension("hub_od", scaled(2.48, 2.64))
    dimension("bolt_circle_d", 2 * flange_r * rng.uniform(0.765, 0.790))
    dimension("bolt_hole_d", scaled(0.345, 0.415))

    if fastening == "counterbore":
        dimension("bolt_seat_d", scaled(0.545, 0.595))
        dimension("bolt_seat_depth", scaled(0.225, 0.305))
    else:
        dimension("bolt_head_d", scaled(0.555, 0.620))

    if gussets:
        dimension("rib_t", scaled(0.235, 0.325))

    if seal_recess:
        dimension("seal_width", scaled(0.115, 0.165))
        dimension("seal_depth", scaled(0.075, 0.115))

    dimension("rim_break", scaled(0.075, 0.115))
    dimension("hub_break", scaled(0.055, 0.085))

    if has_saddle:
        dimension("saddle_length", scaled(2.15, 2.75))
        dimension("saddle_width", scaled(4.30, 4.95))
        dimension("saddle_t", scaled(0.555, 0.745))
        dimension("mount_hole_d", scaled(0.315, 0.385))

        if saddle_holes == "slots":
            dimension("mount_slot_length", scaled(0.635, 0.875))
        else:
            dimension("mount_seat_d", scaled(0.505, 0.570))
            dimension("mount_seat_depth", scaled(0.175, 0.240))

        dimension("saddle_corner", scaled(0.105, 0.135))

    if has_service:
        dimension("service_od", scaled(1.11, 1.25))
        dimension("service_height", scaled(1.65, 2.25))
        dimension("service_bore_d", scaled(0.435, 0.535))
        dimension("service_break", scaled(0.045, 0.065))

        if stepped_service:
            dimension("service_seat_d", scaled(0.685, 0.765))
            dimension("service_seat_depth", scaled(0.285, 0.415))

    lines = [
        "import cadquery as cq",
        "import math",
        "",
        *dimensions,
        f"bolt_count = {bolt_count}",
        "",
        "tube_r = tube_od / 2",
        "bore_r = tube_r - wall_t",
        "arc_factor = math.sqrt(0.5)",
        "",
    ]

    if topology == "planar_return_bend":
        lines.extend([
            "bend_x = inlet_length + return_radius",
            "far_y = 2 * return_radius + bridge_length",
            "outlet = (inlet_length - return_length, far_y, 0)",
            "bridge_center = (bend_x, far_y / 2, 0)",
            "",
            "path = (cq.Workplane('XY')",
            "        .moveTo(0, 0)",
            "        .lineTo(inlet_length, 0)",
            "        .threePointArc(",
            "            (inlet_length + arc_factor * return_radius,",
            "             return_radius * (1 - arc_factor)),",
            "            (bend_x, return_radius))",
            "        .lineTo(bend_x, return_radius + bridge_length)",
            "        .threePointArc(",
            "            (inlet_length + arc_factor * return_radius,",
            "             far_y - return_radius * (1 - arc_factor)),",
            "            (inlet_length, far_y))",
            "        .lineTo(outlet[0], far_y)",
            "        .wire())",
            "",
            "body = (cq.Workplane('YZ')",
            "        .circle(tube_r).circle(bore_r)",
            "        .sweep(path, isFrenet=False))",
        ])
        outlet_rotation = ".rotate((0, 0, 0), (0, 1, 0), 90)"
        bridge_rotation = ".rotate((0, 0, 0), (0, 0, 1), 90)"

    elif topology == "vertical_offset_bend":
        lines.extend([
            "riser_x = inlet_length + lower_radius",
            "top_z = lower_radius + riser_length + upper_radius",
            "exit_x = riser_x + upper_radius",
            "outlet = (exit_x + outlet_length, 0, top_z)",
            "bridge_center = (riser_x, 0, lower_radius + riser_length / 2)",
            "",
            "path = (cq.Workplane('XZ')",
            "        .moveTo(0, 0)",
            "        .lineTo(inlet_length, 0)",
            "        .threePointArc(",
            "            (inlet_length + lower_radius * arc_factor,",
            "             lower_radius * (1 - arc_factor)),",
            "            (riser_x, lower_radius))",
            "        .lineTo(riser_x, lower_radius + riser_length)",
            "        .threePointArc(",
            "            (exit_x - upper_radius * arc_factor,",
            "             top_z - upper_radius * (1 - arc_factor)),",
            "            (exit_x, top_z))",
            "        .lineTo(outlet[0], top_z)",
            "        .wire())",
            "",
            "body = (cq.Workplane('YZ')",
            "        .circle(tube_r).circle(bore_r)",
            "        .sweep(path, isFrenet=False))",
        ])
        outlet_rotation = ".rotate((0, 0, 0), (0, 1, 0), -90)"
        bridge_rotation = ".rotate((0, 0, 0), (0, 1, 0), -90)"

    elif topology == "rising_spatial_elbow":
        lines.extend([
            "turn_x = inlet_length + plan_radius",
            "rise_y = plan_radius + cross_length",
            "outlet_y = rise_y + rise_radius",
            "outlet = (turn_x, outlet_y, rise_radius + vertical_length)",
            "bridge_center = (turn_x, plan_radius + cross_length / 2, 0)",
            "",
            "plan_run = (cq.Workplane('XY')",
            "            .moveTo(0, 0)",
            "            .lineTo(inlet_length, 0)",
            "            .threePointArc(",
            "                (inlet_length + arc_factor * plan_radius,",
            "                 plan_radius * (1 - arc_factor)),",
            "                (turn_x, plan_radius))",
            "            .lineTo(turn_x, rise_y)",
            "            .wire().val())",
            "",
            "rise_run = (cq.Workplane('YZ', origin=(turn_x, rise_y, 0))",
            "            .moveTo(0, 0)",
            "            .threePointArc(",
            "                (rise_radius * arc_factor,",
            "                 rise_radius * (1 - arc_factor)),",
            "                (rise_radius, rise_radius))",
            "            .lineTo(rise_radius, rise_radius + vertical_length)",
            "            .wire().val())",
            "",
            "path = cq.Wire.assembleEdges(plan_run.Edges() + rise_run.Edges())",
            "body = (cq.Workplane('YZ')",
            "        .circle(tube_r).circle(bore_r)",
            "        .sweep(path, isFrenet=False))",
        ])
        outlet_rotation = ".rotate((0, 0, 0), (1, 0, 0), 180)"
        bridge_rotation = ".rotate((0, 0, 0), (0, 0, 1), 90)"

    else:
        lines.extend([
            "upright_x = inlet_length + lift_radius",
            "turn_z = lift_radius + upright_length",
            "outlet_z = turn_z + side_radius",
            "outlet = (upright_x, -side_radius - side_length, outlet_z)",
            "bridge_center = (upright_x, 0, lift_radius + upright_length / 2)",
            "",
            "lift_run = (cq.Workplane('XZ')",
            "            .moveTo(0, 0)",
            "            .lineTo(inlet_length, 0)",
            "            .threePointArc(",
            "                (inlet_length + lift_radius * arc_factor,",
            "                 lift_radius * (1 - arc_factor)),",
            "                (upright_x, lift_radius))",
            "            .lineTo(upright_x, turn_z)",
            "            .wire().val())",
            "",
            "side_run = (cq.Workplane('YZ', origin=(upright_x, 0, turn_z))",
            "            .moveTo(0, 0)",
            "            .threePointArc(",
            "                (-side_radius * (1 - arc_factor),",
            "                 side_radius * arc_factor),",
            "                (-side_radius, side_radius))",
            "            .lineTo(-side_radius - side_length, side_radius)",
            "            .wire().val())",
            "",
            "path = cq.Wire.assembleEdges(lift_run.Edges() + side_run.Edges())",
            "body = (cq.Workplane('YZ')",
            "        .circle(tube_r).circle(bore_r)",
            "        .sweep(path, isFrenet=False))",
        ])
        outlet_rotation = ".rotate((0, 0, 0), (1, 0, 0), -90)"
        bridge_rotation = ".rotate((0, 0, 0), (0, 1, 0), -90)"

    lines.extend([
        "",
        "flange_d = flange_flat_width / math.cos(math.pi / bolt_count)",
        "hub_r = hub_od / 2",
        "socket_r = tube_r - 0.42 * wall_t",
        "hub_top = flange_t + hub_length",
        "bolt_phase = 180 / bolt_count",
        "",
        "flange = (cq.Workplane('XY')",
        "          .polygon(bolt_count, flange_d)",
        "          .extrude(flange_t)",
    ])

    if flange_edges == "chamfered":
        lines.append("          .edges('#Z').chamfer(rim_break))")
    else:
        lines.append("          .edges('#Z').fillet(rim_break))")

    lines.extend([
        "",
        "hub = (cq.Workplane('XY', origin=(0, 0, flange_t / 2))",
        "       .circle(hub_r)",
        "       .extrude(hub_length + flange_t / 2)",
    ])

    if hub_edges == "chamfered":
        lines.append("       .edges('>Z').chamfer(hub_break))")
    else:
        lines.append("       .edges('>Z').fillet(hub_break))")

    lines.extend([
        "",
        "flange = flange.union(hub)",
    ])

    if gussets:
        lines.extend([
            "",
            "rib_root = hub_r - 0.35 * wall_t",
            "rib_toe = flange_flat_width * 0.445",
            "rib_base = flange_t - 0.25 * wall_t",
            "rib_top = flange_t + 0.78 * hub_length",
            "rib = (cq.Workplane('XZ', origin=(0, rib_t / 2, 0))",
            "       .polyline([(rib_root, rib_base),",
            "                  (rib_toe, rib_base),",
            "                  (rib_toe, flange_t + 0.12 * hub_length),",
            "                  (rib_root, rib_top)])",
            "       .close().extrude(rib_t))",
            "",
            "for i in range(0, bolt_count, 2):",
            "    angle = 360 * i / bolt_count",
            "    flange = flange.union(rib.rotate((0, 0, 0), (0, 0, 1), angle))",
        ])

    lines.extend([
        "",
        "socket = (cq.Workplane('XY', origin=(0, 0, -wall_t))",
        "          .circle(socket_r).extrude(hub_top + 2 * wall_t))",
        "flange = flange.cut(socket)",
        "",
        "flange = (flange.faces('<Z').workplane(centerOption='ProjectedOrigin')",
        "          .polarArray(bolt_circle_d / 2, bolt_phase, 360, bolt_count)",
    ])

    if fastening == "counterbore":
        lines.extend([
            "          .cboreHole(bolt_hole_d, bolt_seat_d, bolt_seat_depth,",
            "                     depth=flange_t + wall_t))",
        ])
    else:
        lines.extend([
            "          .cskHole(bolt_hole_d, bolt_head_d, 90,",
            "                   depth=flange_t + wall_t))",
        ])

    if seal_recess:
        lines.extend([
            "",
            "seal_inner_r = tube_r + 0.23 * wall_t",
            "seal_outer_r = seal_inner_r + seal_width",
            "seal_tool = (cq.Workplane('XY', origin=(0, 0, -wall_t / 2))",
            "             .circle(seal_outer_r).circle(seal_inner_r)",
            "             .extrude(seal_depth + wall_t / 2))",
            "flange = flange.cut(seal_tool)",
        ])

    lines.extend([
        "",
        "inlet_flange = flange.rotate((0, 0, 0), (0, 1, 0), 90)",
    ])

    if indexed_outlet:
        lines.extend([
            "outlet_flange = (flange.rotate((0, 0, 0), (0, 0, 1), bolt_phase)",
            f"                 {outlet_rotation}",
            "                 .translate(outlet))",
        ])
    else:
        lines.extend([
            f"outlet_flange = (flange{outlet_rotation}",
            "                 .translate(outlet))",
        ])

    lines.extend([
        "",
        "body = body.union(inlet_flange).union(outlet_flange)",
    ])

    if has_saddle:
        lines.extend([
            "",
            "saddle_top = -tube_r + 0.48 * wall_t",
            "saddle_bottom = saddle_top - saddle_t",
            "mount_pitch_x = 0.52 * saddle_length",
            "mount_pitch_y = 0.75 * saddle_width",
            "",
            "saddle = (cq.Workplane('XY', origin=(0, 0, saddle_bottom))",
            "          .box(saddle_length, saddle_width, saddle_t,",
            "               centered=(True, True, False))",
        ])

        if saddle_edges == "rounded":
            lines.append("          .edges('|Z').fillet(saddle_corner))")
        else:
            lines.append("          .edges('|Z').chamfer(saddle_corner))")

        if saddle_holes == "slots":
            lines.extend([
                "",
                "mount_slots = (cq.Workplane('XY',",
                "                            origin=(0, 0, saddle_bottom - wall_t))",
                "               .rarray(mount_pitch_x, mount_pitch_y, 2, 2)",
                "               .slot2D(mount_slot_length, mount_hole_d)",
                "               .extrude(saddle_t + 2 * wall_t))",
                "saddle = saddle.cut(mount_slots)",
            ])
        else:
            lines.extend([
                "",
                "saddle = (saddle.faces('>Z').workplane()",
                "          .rarray(mount_pitch_x, mount_pitch_y, 2, 2)",
                "          .cboreHole(mount_hole_d, mount_seat_d,",
                "                     mount_seat_depth, depth=saddle_t + wall_t))",
            ])

        lines.extend([
            "",
            f"saddle = (saddle{bridge_rotation}",
            "          .translate(bridge_center))",
            "body = body.union(saddle)",
        ])

    if has_service:
        lines.extend([
            "",
            "boss_base = tube_r - 0.84 * wall_t",
            "boss_length = service_height - boss_base",
            "",
            "service_boss = (cq.Workplane('XY', origin=(0, 0, boss_base))",
        ])

        if service_shape == "hexagonal":
            lines.append("                .polygon(6, service_od)")
        else:
            lines.append("                .circle(service_od / 2)")

        lines.extend([
            "                .extrude(boss_length)",
            "                .edges('>Z').chamfer(service_break))",
            "",
            f"service_boss = (service_boss{bridge_rotation}",
            "                .translate(bridge_center))",
            "body = body.union(service_boss)",
            "",
            "service_drill = (cq.Workplane('XY')",
            "                 .circle(service_bore_d / 2)",
            "                 .extrude(service_height + wall_t))",
        ])

        if stepped_service:
            lines.extend([
                "seat_bottom = service_height - service_seat_depth",
                "service_seat = (cq.Workplane('XY', origin=(0, 0, seat_bottom))",
                "                .circle(service_seat_d / 2)",
                "                .extrude(service_seat_depth + wall_t))",
                "service_drill = service_drill.union(service_seat)",
            ])

        lines.extend([
            "",
            f"service_drill = (service_drill{bridge_rotation}",
            "                 .translate(bridge_center))",
            "body = body.cut(service_drill)",
        ])

    lines.extend([
        "",
        "result = body",
        "",
    ])

    return "\n".join(lines), linear_params, {"branch_config": branch}
