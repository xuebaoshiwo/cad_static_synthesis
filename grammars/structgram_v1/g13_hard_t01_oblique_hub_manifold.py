from textwrap import dedent, indent


GRAMMAR_META = {
    "grammar_id": "g13_hard_t01_oblique_hub_manifold",
    "family": "oblique_hub_manifold",
    "regime": "hard_tier",
    "target_tier": "01_oblique_multi_axis",
    "target_aspect": None,
    "description": "Multi-axis distribution manifolds with faceted pressure housings, inclined branch necks, drilled connection flanges and a common axial gallery.",
    "layers": {
        "L1_base_topology": [
            "beveled_octagonal_hub",
            "tapered_hexagonal_hub",
            "flanged_drum",
            "clipped_distribution_block",
        ],
        "L2_architecture": [
            "rising_tripod",
            "alternating_cross",
            "splayed_tee",
        ],
        "L3_features": [
            "branch_gussets",
            "recessed_flange_bolts",
            "stepped_port_seats",
            "raised_port_registers",
            "upper_gallery_socket",
            "lower_gallery_socket",
        ],
        "L4_edge_treatments": [
            "chamfered_flange_rims",
            "rounded_flange_rims",
            "beveled_housing",
            "rounded_housing",
        ],
    },
}


def _fmt(value):
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _block(source):
    return dedent(source).strip()


def sample_variant(rng) -> tuple[str, list[str], dict]:
    base = rng.choice(GRAMMAR_META["layers"]["L1_base_topology"])
    architecture = rng.choice(GRAMMAR_META["layers"]["L2_architecture"])

    is_cross = architecture == "alternating_cross"
    neck_sides = rng.choice((6, 8)) if not is_cross else 6
    flange_sides = rng.choice((6, 8)) if not is_cross else 6
    bolt_count = rng.choice((3, 4)) if not is_cross else 3

    gussets = rng.random() < 0.68
    recessed_bolts = rng.random() < 0.53

    if is_cross and gussets and recessed_bolts:
        if rng.random() < 0.5:
            gussets = False
        else:
            recessed_bolts = False

    port_finish = rng.choice(
        ("plain", "stepped_port_seats", "raised_port_registers")
    )
    gallery_finish = rng.choice(
        ("through", "upper_gallery_socket", "lower_gallery_socket")
    )
    rim_finish = rng.choice(
        ("chamfered_flange_rims", "rounded_flange_rims")
    )
    housing_finish = rng.choice(("beveled_housing", "rounded_housing"))

    if base == "tapered_hexagonal_hub":
        housing_finish = "beveled_housing"

    features = []
    if gussets:
        features.append("branch_gussets")
    if recessed_bolts:
        features.append("recessed_flange_bolts")
    if port_finish != "plain":
        features.append(port_finish)
    if gallery_finish != "through":
        features.append(gallery_finish)

    assignments = []
    linear_params = []
    sections = []

    def dimension(name, value):
        assignments.append(f"{name} = {_fmt(value)}")
        linear_params.append(name)

    def number(name, value):
        assignments.append(f"{name} = {_fmt(value)}")

    if base == "beveled_octagonal_hub":
        dimension("hub_d", rng.uniform(57.0, 70.0))
        dimension("hub_h", rng.uniform(39.0, 55.0))
        number("hub_clock", rng.uniform(6.0, 20.0))

        if housing_finish == "beveled_housing":
            dimension("hub_bevel", rng.uniform(3.1, 5.2))
            housing_edge = '.faces(">Z or <Z").edges().chamfer(hub_bevel)'
        else:
            dimension("hub_round", rng.uniform(2.4, 4.1))
            housing_edge = '.faces(">Z or <Z").edges().fillet(hub_round)'

        sections.append(
            _block(
                f"""
                body = (cq.Workplane("XY", origin=(0, 0, -hub_h / 2))
                        .polygon(8, hub_d).extrude(hub_h)
                        {housing_edge}
                        .rotate((0, 0, 0), (0, 0, 1), hub_clock))

                top_z = hub_h / 2
                bottom_z = -hub_h / 2
                """
            )
        )

    elif base == "tapered_hexagonal_hub":
        dimension("foot_d", rng.uniform(64.0, 74.0))
        dimension("crown_d", rng.uniform(43.0, 53.0))
        dimension("casting_h", rng.uniform(42.0, 55.0))
        dimension("crown_bevel", rng.uniform(1.7, 3.0))
        number("casting_clock", rng.uniform(7.0, 28.0))

        sections.append(
            _block(
                """
                body = (cq.Workplane("XY", origin=(0, 0, -casting_h / 2))
                        .polygon(6, foot_d)
                        .workplane(offset=casting_h).polygon(6, crown_d)
                        .loft(ruled=True)
                        .faces(">Z").edges().chamfer(crown_bevel)
                        .rotate((0, 0, 0), (0, 0, 1), casting_clock))

                top_z = casting_h / 2
                bottom_z = -casting_h / 2
                """
            )
        )

    elif base == "flanged_drum":
        dimension("barrel_d", rng.uniform(46.0, 55.0))
        dimension("barrel_h", rng.uniform(35.0, 46.0))
        dimension("base_flange_d", rng.uniform(65.0, 75.0))
        dimension("base_flange_t", rng.uniform(7.5, 10.5))
        number("foot_clock", rng.uniform(8.0, 21.0))

        if housing_finish == "beveled_housing":
            dimension("barrel_bevel", rng.uniform(2.1, 3.4))
            barrel_edge = '.faces(">Z").edges().chamfer(barrel_bevel)'
        else:
            dimension("barrel_round", rng.uniform(2.1, 3.5))
            barrel_edge = '.faces(">Z").edges().fillet(barrel_round)'

        sections.append(
            _block(
                f"""
                barrel = (cq.Workplane("XY", origin=(0, 0, -barrel_h / 2))
                          .circle(barrel_d / 2).extrude(barrel_h)
                          {barrel_edge})

                foot_z = -barrel_h / 2 - 0.75 * base_flange_t
                foot = (cq.Workplane("XY", origin=(0, 0, foot_z))
                        .polygon(8, base_flange_d).extrude(base_flange_t)
                        .faces("<Z").edges().chamfer(0.18 * base_flange_t)
                        .rotate((0, 0, 0), (0, 0, 1), foot_clock))

                body = barrel.union(foot)
                top_z = barrel_h / 2
                bottom_z = foot_z
                """
            )
        )

    else:
        dimension("block_len", rng.uniform(65.0, 77.0))
        dimension("block_w", rng.uniform(43.0, 53.0))
        dimension("block_h", rng.uniform(33.0, 44.0))
        dimension("corner_cut", rng.uniform(9.0, 14.0))
        number("block_clock", rng.uniform(9.0, 34.0))

        if housing_finish == "beveled_housing":
            dimension("deck_bevel", rng.uniform(2.2, 3.7))
            block_edge = '.faces(">Z or <Z").edges().chamfer(deck_bevel)'
        else:
            dimension("deck_round", rng.uniform(1.8, 3.1))
            block_edge = '.faces(">Z or <Z").edges().fillet(deck_round)'

        sections.append(
            _block(
                f"""
                half_len = block_len / 2
                half_w = block_w / 2
                outline = [
                    (-half_len + corner_cut, -half_w),
                    (half_len - corner_cut, -half_w),
                    (half_len, -half_w + corner_cut),
                    (half_len, half_w - corner_cut),
                    (half_len - corner_cut, half_w),
                    (-half_len + corner_cut, half_w),
                    (-half_len, half_w - corner_cut),
                    (-half_len, -half_w + corner_cut),
                ]

                body = (cq.Workplane("XY", origin=(0, 0, -block_h / 2))
                        .polyline(outline).close().extrude(block_h)
                        {block_edge}
                        .rotate((0, 0, 0), (0, 0, 1), block_clock))

                top_z = block_h / 2
                bottom_z = -block_h / 2
                """
            )
        )

    if architecture == "rising_tripod":
        dimension("branch_reach", rng.uniform(48.0, 63.0))
        number("manifold_clock", rng.uniform(4.0, 119.0))
        number("branch_lift", rng.uniform(23.0, 38.0))
        number("lift_offset", rng.uniform(3.0, 7.0))

        layout = _block(
            """
            branches = [
                (manifold_clock, branch_lift, branch_reach),
                (manifold_clock + 120, branch_lift + lift_offset, branch_reach),
                (manifold_clock + 240, branch_lift - lift_offset, branch_reach),
            ]
            """
        )

    elif architecture == "alternating_cross":
        dimension("feed_reach", rng.uniform(51.0, 64.0))
        dimension("return_reach", rng.uniform(47.0, 58.0))
        number("cross_clock", rng.uniform(5.0, 87.0))
        number("feed_lift", rng.uniform(24.0, 42.0))
        number("return_drop", rng.uniform(22.0, 39.0))

        layout = _block(
            """
            branches = [
                (cross_clock, feed_lift, feed_reach),
                (cross_clock + 90, -return_drop, return_reach),
                (cross_clock + 180, feed_lift, feed_reach),
                (cross_clock + 270, -return_drop, return_reach),
            ]
            """
        )

    else:
        dimension("inlet_reach", rng.uniform(53.0, 66.0))
        dimension("outlet_reach", rng.uniform(47.0, 58.0))
        number("inlet_clock", rng.uniform(8.0, 350.0))
        number("inlet_drop", rng.uniform(24.0, 43.0))
        number("outlet_lift", rng.uniform(21.0, 35.0))
        number("fork_angle", rng.uniform(43.0, 61.0))

        layout = _block(
            """
            branches = [
                (inlet_clock, -inlet_drop, inlet_reach),
                (inlet_clock + 180 - fork_angle, outlet_lift, outlet_reach),
                (inlet_clock + 180 + fork_angle, outlet_lift, outlet_reach),
            ]
            """
        )

    neck_radius = rng.uniform(10.3, 12.8)
    flange_radius = neck_radius * rng.uniform(1.84, 1.94)
    flange_thickness = rng.uniform(6.6, 9.2)
    passage_diameter = rng.uniform(7.4, 9.2)
    gallery_diameter = rng.uniform(19.4, 21.4)

    dimension("neck_d", 2 * neck_radius)
    dimension("flange_d", 2 * flange_radius)
    dimension("flange_t", flange_thickness)
    dimension("port_d", passage_diameter)
    dimension("gallery_d", gallery_diameter)
    dimension("bolt_d", neck_radius * rng.uniform(0.215, 0.265))
    number("bolt_clock", rng.uniform(7.0, 29.0))

    if gussets:
        dimension("web_t", rng.uniform(3.5, 5.4))
        dimension("web_depth", neck_radius * rng.uniform(1.48, 1.72))

    if recessed_bolts:
        dimension("bolt_recess_d", neck_radius * rng.uniform(0.34, 0.39))
        dimension("bolt_recess_depth", rng.uniform(1.5, 2.4))

    if port_finish == "stepped_port_seats":
        dimension("seat_d", passage_diameter * rng.uniform(1.38, 1.59))
        dimension("seat_depth", rng.uniform(2.3, 3.8))
    elif port_finish == "raised_port_registers":
        dimension("register_d", neck_radius * rng.uniform(1.38, 1.58))
        dimension("register_h", rng.uniform(2.3, 4.2))

    if gallery_finish != "through":
        dimension("socket_d", gallery_diameter * rng.uniform(1.18, 1.32))
        dimension("socket_depth", rng.uniform(3.5, 6.0))

    if rim_finish == "chamfered_flange_rims":
        dimension("rim_bevel", rng.uniform(0.65, 1.15))
        rim_operation = ".chamfer(rim_bevel)"
    else:
        dimension("rim_round", rng.uniform(0.65, 1.15))
        rim_operation = ".fillet(rim_round)"

    sections.append(layout)

    sections.append(
        _block(
            """
            bolt_circle_r = 0.705 * flange_d / 2
            overlap = 0.25 * flange_t
            tool_clearance = 0.15 * flange_t
            """
        )
    )

    if recessed_bolts:
        sections.append(
            _block(
                f"""
                flange = (cq.Workplane("XY")
                          .polygon({flange_sides}, flange_d).extrude(flange_t)
                          .faces(">Z").edges(){rim_operation})

                flange = (flange.faces(">Z").workplane()
                          .polarArray(bolt_circle_r, bolt_clock, 360, {bolt_count})
                          .cboreHole(bolt_d, bolt_recess_d, bolt_recess_depth,
                                     depth=flange_t + tool_clearance))
                """
            )
        )
    else:
        sections.append(
            _block(
                f"""
                flange = (cq.Workplane("XY")
                          .polygon({flange_sides}, flange_d)
                          .polarArray(bolt_circle_r, bolt_clock, 360, {bolt_count})
                          .circle(bolt_d / 2)
                          .extrude(flange_t)
                          .faces(">Z").edges("%LINE"){rim_operation})
                """
            )
        )

    if port_finish == "stepped_port_seats":
        sections.append(
            _block(
                """
                flange = (flange.faces(">Z").workplane()
                          .hole(seat_d, depth=seat_depth))
                """
            )
        )
    elif port_finish == "raised_port_registers":
        sections.append(
            _block(
                """
                register = (cq.Workplane("XY", origin=(0, 0, flange_t - overlap))
                            .circle(register_d / 2)
                            .extrude(register_h + overlap))

                flange = flange.union(register)
                """
            )
        )

    sections.append(
        _block(
            """
            flange_solid = flange.solids().val()
            neck_start = 0.55 * neck_d
            passage_start = 0.8 * port_d
            branch_solids = []
            passage_tools = []
            """
        )
    )

    branch_body = [
        _block(
            f"""
            azimuth = math.radians(clock)
            pitch = math.radians(elevation)
            radial = cq.Vector(math.cos(azimuth), math.sin(azimuth), 0)
            tangent = cq.Vector(-math.sin(azimuth), math.cos(azimuth), 0)
            axis = radial * math.cos(pitch) + cq.Vector(0, 0, math.sin(pitch))

            neck_plane = cq.Plane(
                origin=axis * neck_start,
                xDir=tangent,
                normal=axis,
            )
            neck = (cq.Workplane(neck_plane)
                    .polygon({neck_sides}, neck_d)
                    .extrude(reach - neck_start + overlap))
            """
        )
    ]

    if gussets:
        if architecture == "rising_tripod":
            web_normal = "tangent"
        else:
            web_normal = "tangent * math.copysign(1, elevation)"

        branch_body.append(
            _block(
                f"""
                web_normal = {web_normal}
                web_plane = cq.Plane(
                    origin=web_normal * (-web_t / 2),
                    xDir=axis,
                    normal=web_normal,
                )
                web = (cq.Workplane(web_plane)
                       .moveTo(neck_start, 0.24 * neck_d)
                       .lineTo(neck_start, web_depth)
                       .lineTo(0.79 * reach, 0.84 * web_depth)
                       .lineTo(0.94 * reach, 0.24 * neck_d)
                       .close().extrude(web_t))

                neck = neck.union(web)
                """
            )
        )

    branch_body.append(
        _block(
            """
            flange_plane = cq.Plane(
                origin=axis * reach,
                xDir=tangent,
                normal=axis,
            )
            branch_solids.append(neck.solids().val())
            branch_solids.append(flange_solid.moved(flange_plane.location))
            """
        )
    )

    if port_finish == "raised_port_registers":
        passage_length = (
            "reach + flange_t + register_h + tool_clearance - passage_start"
        )
    else:
        passage_length = "reach + flange_t + tool_clearance - passage_start"

    branch_body.append(
        _block(
            f"""
            passage = cq.Solid.makeCylinder(
                port_d / 2,
                {passage_length},
                axis * passage_start,
                axis,
            )
            passage_tools.append(passage)
            """
        )
    )

    sections.append(
        "for clock, elevation, reach in branches:\n"
        + indent("\n\n".join(branch_body), "    ")
    )

    sections.append(
        _block(
            """
            body = body.union(cq.Workplane("XY").newObject(branch_solids))

            gallery_start = bottom_z - neck_d
            gallery_length = top_z - bottom_z + 2 * neck_d
            gallery = (cq.Workplane("XY", origin=(0, 0, gallery_start))
                       .circle(gallery_d / 2).extrude(gallery_length))

            body = body.cut(gallery)
            """
        )
    )

    if gallery_finish == "upper_gallery_socket":
        sections.append(
            _block(
                """
                socket = (cq.Workplane("XY", origin=(0, 0, top_z + tool_clearance))
                          .circle(socket_d / 2)
                          .extrude(-socket_depth - tool_clearance))

                body = body.cut(socket)
                """
            )
        )
    elif gallery_finish == "lower_gallery_socket":
        sections.append(
            _block(
                """
                socket = (cq.Workplane("XY", origin=(0, 0, bottom_z - tool_clearance))
                          .circle(socket_d / 2)
                          .extrude(socket_depth + tool_clearance))

                body = body.cut(socket)
                """
            )
        )

    sections.append(
        _block(
            """
            passages = cq.Compound.makeCompound(passage_tools)
            result = body.cut(passages)
            """
        )
    )

    code = (
        "import cadquery as cq\n"
        "import math\n\n"
        + "\n".join(assignments)
        + "\n\n"
        + "\n\n".join(sections)
        + "\n"
    )

    branch_config = (
        base,
        architecture,
        (neck_sides, flange_sides, bolt_count),
        tuple(sorted(features)),
        (housing_finish, rim_finish),
    )

    return code, linear_params, {"branch_config": branch_config}
