from textwrap import dedent


GRAMMAR_META = {
    "grammar_id": "g02_concise_multiplane_bracket",
    "family": "concise_multiplane_bracket",
    "regime": "public_concise",
    "target_tier": None,
    "target_aspect": None,
    "description": "Extruded angle brackets, tee rails, clevis channels, offset supports and stepped mounting blocks with machined attachment interfaces.",
    "layers": {
        "L1_base_topology": [
            "angle_bracket",
            "tee_rail",
            "clevis_channel",
            "offset_bracket",
            "stepped_block",
        ],
        "L2_architecture": [
            "single_station",
            "twin_station",
            "adjustable_mount",
            "cross_pinned",
            "paired_cross_drilling",
        ],
        "L3_features": [
            "mounting_bore",
            "mounting_pair",
            "longitudinal_slot",
            "flange_bolt_pattern",
            "transverse_bore",
            "transverse_pair",
            "upper_flange_bore",
        ],
        "L4_edge_treatments": [
            "square",
            "section_fillet",
            "section_chamfer",
            "end_chamfer",
        ],
    },
}


def _fmt(value):
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _block(text):
    return dedent(text).strip()


# The section coordinates are width and height. The third coordinate runs
# along the extrusion. Each entry supplies the corresponding cutter planes
# and the mapping from section coordinates to a world-space origin.
_PLANES = {
    "XY": ("Z", "XZ", "YZ", (0, 1, 2)),
    "XZ": ("Y", "XY", "YZ", (0, 2, 1)),
    "YZ": ("X", "XY", "XZ", (2, 0, 1)),
}


def _origin(order, width="0", height="0", station="0"):
    coords = (width, height, station)
    return "(" + ", ".join(coords[i] for i in order) + ")"


def sample_variant(rng) -> tuple[str, list[str], dict]:
    topology = rng.choice(GRAMMAR_META["layers"]["L1_base_topology"])
    plane = rng.choice(tuple(_PLANES))
    axis, mount_plane, cross_plane, order = _PLANES[plane]
    params = {}
    sections = []
    features = []

    def dimension(name, low, high):
        value = round(rng.uniform(low, high), 2)
        params[name] = value
        return value

    def add(text):
        sections.append(_block(text))

    if topology == "angle_bracket":
        foot = dimension("foot_width", 48, 108)
        rise = dimension("leg_height", 40, 108)
        length = dimension("length", 44, 148)
        wall = dimension("wall_t", 5.5, min(14, 0.21 * min(foot, rise)))
        mount_x = "(foot_width + wall_t) / 2"
        mount_land = foot - wall
        cross_y = "(leg_height + wall_t) / 2"
        cross_land = rise - wall
        cross_span = "wall_t"
        cross_x = "wall_t / 2"
        min_wall = wall
        profile_edges = 6
        add(f'''
            angle = (
                cq.Workplane("{plane}")
                .moveTo(0, 0)
                .lineTo(foot_width, 0)
                .lineTo(foot_width, wall_t)
                .lineTo(wall_t, wall_t)
                .lineTo(wall_t, leg_height)
                .lineTo(0, leg_height)
                .close()
                .extrude(length / 2, both=True)
            )
        ''')
        body = "angle"

    elif topology == "tee_rail":
        width = dimension("flange_width", 62, 126)
        length = dimension("length", 64, 180)
        rise = dimension("rail_height", 34, 88)
        flange = dimension("flange_t", 5.5, min(13, 0.23 * rise))
        web = dimension("web_t", 5, min(15, 0.2 * width))
        mount_x = "(flange_width + web_t) / 4"
        mount_land = (width - web) / 2
        cross_y = "(rail_height + flange_t) / 2"
        cross_land = rise - flange
        cross_span = "web_t"
        cross_x = "0"
        min_wall = min(flange, web)
        profile_edges = 8
        add(f'''
            half_flange = flange_width / 2
            half_web = web_t / 2

            rail = (
                cq.Workplane("{plane}")
                .polyline([
                    (-half_flange, 0),
                    (half_flange, 0),
                    (half_flange, flange_t),
                    (half_web, flange_t),
                    (half_web, rail_height),
                    (-half_web, rail_height),
                    (-half_web, flange_t),
                    (-half_flange, flange_t),
                ])
                .close()
                .extrude(length / 2, both=True)
            )
        ''')
        body = "rail"

    elif topology == "clevis_channel":
        gap = dimension("fork_gap", 23, 70)
        cheek = dimension("cheek_t", 6, 16)
        rise = dimension("fork_height", 42, 100)
        floor = dimension("floor_t", 6, min(16, 0.23 * rise))
        length = dimension("length", 36, 126)
        mount_x = "0"
        mount_land = gap
        cross_y = "floor_t + 0.62 * (fork_height - floor_t)"
        cross_land = rise - floor
        cross_span = "fork_gap + 2 * cheek_t"
        cross_x = "0"
        min_wall = min(cheek, floor)
        profile_edges = 8
        add(f'''
            inner = fork_gap / 2
            outer = inner + cheek_t

            fork = (
                cq.Workplane("{plane}")
                .moveTo(-outer, fork_height)
                .lineTo(-outer, 0)
                .lineTo(outer, 0)
                .lineTo(outer, fork_height)
                .lineTo(inner, fork_height)
                .lineTo(inner, floor_t)
                .lineTo(-inner, floor_t)
                .lineTo(-inner, fork_height)
                .close()
                .extrude(length / 2, both=True)
            )
        ''')
        body = "fork"

    elif topology == "offset_bracket":
        lower = dimension("lower_reach", 30, 78)
        upper = dimension("upper_reach", 28, 76)
        rise = dimension("offset_height", 34, 92)
        wall = dimension("wall_t", 5, min(12, 0.2 * rise))
        length = dimension("length", 42, 142)
        mount_x = "-lower_reach / 2"
        mount_land = lower
        cross_y = "offset_height / 2"
        cross_land = rise - 2 * wall
        cross_span = "wall_t"
        cross_x = "wall_t / 2"
        min_wall = wall
        profile_edges = 8
        add(f'''
            offset = (
                cq.Workplane("{plane}")
                .polyline([
                    (-lower_reach, 0),
                    (wall_t, 0),
                    (wall_t, offset_height - wall_t),
                    (wall_t + upper_reach, offset_height - wall_t),
                    (wall_t + upper_reach, offset_height),
                    (0, offset_height),
                    (0, wall_t),
                    (-lower_reach, wall_t),
                ])
                .close()
                .extrude(length / 2, both=True)
            )
        ''')
        body = "offset"

    else:
        toe = dimension("toe_width", 25, 62)
        shoulder = dimension("shoulder_width", 14, 38)
        crown = dimension("crown_width", 20, 52)
        base = dimension("base_t", 8, 19)
        step = dimension("step_rise", 9, 25)
        head = dimension("head_rise", 17, 44)
        length = dimension("length", 36, 115)
        mount_x = "toe_width / 2"
        mount_land = toe
        cross_y = "base_t + step_rise + head_rise / 2"
        cross_land = head
        cross_span = "crown_width"
        cross_x = "toe_width + shoulder_width + crown_width / 2"
        min_wall = min(base, step, head, toe, shoulder, crown)
        profile_edges = 8
        add(f'''
            shoulder_end = toe_width + shoulder_width
            block_width = shoulder_end + crown_width
            shoulder_height = base_t + step_rise
            block_height = shoulder_height + head_rise

            block = (
                cq.Workplane("{plane}")
                .moveTo(0, 0)
                .lineTo(block_width, 0)
                .lineTo(block_width, block_height)
                .lineTo(shoulder_end, block_height)
                .lineTo(shoulder_end, shoulder_height)
                .lineTo(toe_width, shoulder_height)
                .lineTo(toe_width, base_t)
                .lineTo(0, base_t)
                .close()
                .extrude(length / 2, both=True)
            )
        ''')
        body = "block"

    if topology == "clevis_channel":
        architecture = rng.choice((
            "cross_pinned", "cross_pinned", "paired_cross_drilling",
            "twin_station", "adjustable_mount",
        ))
    elif topology == "tee_rail":
        architecture = rng.choice((
            "single_station", "twin_station", "cross_pinned",
            "paired_cross_drilling",
        ))
    else:
        architecture = rng.choice((
            "single_station", "twin_station", "adjustable_mount",
            "cross_pinned", "paired_cross_drilling",
        ))

    if architecture == "adjustable_mount":
        mounting = "slot"
        transverse = rng.choice((0, 1))
    elif architecture == "cross_pinned":
        mounting = rng.choice(("single", "pair", "none"))
        transverse = 1
    elif architecture == "paired_cross_drilling":
        mounting = rng.choice(("single", "none"))
        transverse = 2
    elif architecture == "twin_station":
        mounting = "pair"
        transverse = rng.choice((0, 0, 1))
    else:
        mounting = "single"
        transverse = rng.choice((0, 0, 1))

    upper_bore = topology == "offset_bracket" and rng.random() < 0.68
    mirrored = topology == "tee_rail"
    mount_count = {"none": 0, "single": 1, "pair": 2, "slot": 1}[mounting]
    mount_faces = 4 if mounting == "slot" else mount_count * (2 if mirrored else 1)
    cross_faces = transverse * (2 if topology == "clevis_channel" else 1)
    plain_faces = profile_edges + 2 + mount_faces + cross_faces + int(upper_bore)

    treatments = ["square", "section_fillet", "section_chamfer"]
    if plain_faces + 2 * profile_edges <= 28:
        treatments.append("end_chamfer")
    edge = rng.choice(treatments)

    if edge == "section_fillet":
        dimension("corner_r", 0.09 * min_wall, 0.19 * min_wall)
        add(f'''
            {body} = {body}.edges("|{axis}").fillet(corner_r)
        ''')
    elif edge == "section_chamfer":
        dimension("edge_break", 0.08 * min_wall, 0.18 * min_wall)
        add(f'''
            {body} = {body}.edges("|{axis}").chamfer(edge_break)
        ''')
    elif edge == "end_chamfer":
        dimension("end_break", 0.08 * min_wall, 0.17 * min_wall)
        add(f'''
            {body} = {body}.faces("|{axis}").edges().chamfer(end_break)
        ''')

    if topology == "angle_bracket":
        floor_t = "wall_t"
    elif topology == "tee_rail":
        floor_t = "flange_t"
    elif topology == "clevis_channel":
        floor_t = "floor_t"
    elif topology == "offset_bracket":
        floor_t = "wall_t"
    else:
        floor_t = "base_t"

    # The local width and station axes exchange places on a YZ section.
    width_first = plane != "YZ"

    if mounting != "none":
        mount_origin = _origin(order, height=f"{floor_t} / 2")
        if mounting == "slot":
            slot_w = dimension("slot_width", 5, min(14, 0.38 * mount_land, 0.22 * length))
            dimension("slot_length", max(1.65 * slot_w, 0.34 * length), 0.68 * length)
            slot_center = f"{mount_x}, 0" if width_first else f"0, {mount_x}"
            slot_angle = ", angle=90" if width_first else ""
            center_line = "" if mount_x == "0" else f"\n    .center({slot_center})"
            sections.append(
                "slot = (\n"
                f'    cq.Workplane("{mount_plane}", origin={mount_origin})'
                f"{center_line}\n"
                f"    .slot2D(slot_length, slot_width{slot_angle})\n"
                f"    .extrude({floor_t}, both=True)\n"
                ")\n"
                f"{body} = {body}.cut(slot)"
            )
            features.append("longitudinal_slot")
        else:
            dimension("mount_d", 4.5, min(14, 0.39 * mount_land, 0.22 * length))
            layout = []
            if mirrored:
                layout.append(f"bolt_offset = {mount_x}")
            elif mount_x != "0":
                layout.append(f"mount_x = {mount_x}")
            if mounting == "pair":
                dimension("mount_pitch", 0.4 * length, 0.66 * length)

            if mirrored:
                if mounting == "pair":
                    if width_first:
                        pattern = ".rarray(2 * bolt_offset, mount_pitch, 2, 2)"
                    else:
                        pattern = ".rarray(mount_pitch, 2 * bolt_offset, 2, 2)"
                elif width_first:
                    pattern = ".pushPoints([(-bolt_offset, 0), (bolt_offset, 0)])"
                else:
                    pattern = ".pushPoints([(0, -bolt_offset), (0, bolt_offset)])"
                features.append("flange_bolt_pattern")
            elif mounting == "pair":
                x = "0" if mount_x == "0" else "mount_x"
                if width_first:
                    pattern = f".pushPoints([({x}, -mount_pitch / 2), ({x}, mount_pitch / 2)])"
                else:
                    pattern = f".pushPoints([(-mount_pitch / 2, {x}), (mount_pitch / 2, {x})])"
                features.append("mounting_pair")
            else:
                if mount_x == "0":
                    pattern = ""
                elif width_first:
                    pattern = ".center(mount_x, 0)"
                else:
                    pattern = ".center(0, mount_x)"
                features.append("mounting_bore")

            if layout:
                sections.append("\n".join(layout))
            point_line = f"\n    {pattern}" if pattern else ""
            sections.append(
                "mounting_holes = (\n"
                f'    cq.Workplane("{mount_plane}", origin={mount_origin})'
                f"{point_line}\n"
                "    .circle(mount_d / 2)\n"
                f"    .extrude({floor_t}, both=True)\n"
                ")\n"
                f"{body} = {body}.cut(mounting_holes)"
            )

    if transverse:
        max_bore = min(22, 0.43 * cross_land, (0.23 if transverse == 2 else 0.42) * length)
        dimension("pin_d", min(6, 0.66 * max_bore), max_bore)
        placement = [f"pin_height = {cross_y}"]
        pin_origin = _origin(order, width=cross_x, height="pin_height")
        if transverse == 2:
            dimension("pin_pitch", 0.39 * length, 0.63 * length)
            if plane == "XY":
                drill_points = ".pushPoints([(0, -pin_pitch / 2), (0, pin_pitch / 2)])"
            else:
                drill_points = ".pushPoints([(-pin_pitch / 2, 0), (pin_pitch / 2, 0)])"
            features.append("transverse_pair")
        else:
            drill_points = ""
            features.append("transverse_bore")

        if topology == "clevis_channel":
            placement.append(f"fork_width = {cross_span}")
            drill_depth = "0.6 * fork_width"
        else:
            drill_depth = f"0.7 * {cross_span}"
        sections.append("\n".join(placement))
        point_line = f"\n    {drill_points}" if drill_points else ""
        sections.append(
            "pin_drill = (\n"
            f'    cq.Workplane("{cross_plane}", origin={pin_origin})'
            f"{point_line}\n"
            "    .circle(pin_d / 2)\n"
            f"    .extrude({drill_depth}, both=True)\n"
            ")\n"
            f"{body} = {body}.cut(pin_drill)"
        )

    if upper_bore:
        dimension("upper_d", 5, min(16, 0.4 * upper, 0.29 * length))
        upper_origin = _origin(
            order,
            width="wall_t + upper_reach / 2",
            height="offset_height - wall_t / 2",
        )
        add(f'''
            upper_hole = (
                cq.Workplane("{mount_plane}", origin={upper_origin})
                .circle(upper_d / 2)
                .extrude(wall_t, both=True)
            )
            {body} = {body}.cut(upper_hole)
        ''')
        features.append("upper_flange_bore")

    assignments = "\n".join(f"{name} = {_fmt(value)}" for name, value in params.items())
    last = sections[-1]
    final_assignment = f"{body} = {body}.cut("
    if final_assignment in last:
        sections[-1] = last.replace(final_assignment, f"result = {body}.cut(", 1)
    else:
        sections.append(f"result = {body}")

    code = "\n\n".join(["import cadquery as cq", assignments, *sections]) + "\n"
    branch = (topology, plane, architecture, tuple(sorted(features)), edge)
    return code, list(params), {"branch_config": branch}
