from textwrap import dedent


GRAMMAR_META = {
    "grammar_id": "g03_concise_arc_contour_link",
    "family": "arc_contour_link",
    "family_inspiration": "concise_arc_contour_link",
    "regime": "public_concise",
    "target_tier": None,
    "target_aspect": None,
    "description": "Machined arc-contour links, cams, cranks, mounting plates, saddles and flanges with integral bearing seats and functional apertures.",
    "layers": {
        "L1_base_topology": [
            "dogbone_link",
            "pear_cam",
            "slotted_bell_crank",
            "keyhole_plate",
            "arched_saddle",
            "three_lobe_flange",
        ],
        "L2_architecture": [
            "plain_web",
            "raised_journal",
            "underside_journal",
            "opposed_journals",
            "paired_bearing_pads",
            "mounting_shoes",
        ],
        "L3_features": [
            "pivot_bore",
            "pin_bore",
            "counterbored_pivot",
            "adjustment_slot",
            "web_window",
            "balance_bore",
            "keyhole_aperture",
            "mounting_holes",
            "mounting_slots",
            "bolt_circle",
            "counterbored_bolt_circle",
            "register_recess",
        ],
        "L4_edge_treatments": [
            "as_machined",
            "journal_chamfer",
            "journal_round",
            "rim_chamfer",
        ],
    },
}


def _fmt(value):
    return f"{value:.2f}".rstrip("0").rstrip(".")


def sample_variant(rng) -> tuple[str, list[str], dict]:
    topology = rng.choice(GRAMMAR_META["layers"]["L1_base_topology"])
    dimensions = {}
    construction = []
    features = []
    needs_math = False
    edge = "as_machined"

    def dimension(name, low, high):
        value = round(rng.uniform(low, high), 2)
        dimensions[name] = value
        return value

    def emit(block):
        construction.append(dedent(block).strip())

    def journal(architecture, radius, thickness, points=""):
        nonlocal edge
        if architecture == "plain_web":
            return
        boss_r = dimension("journal_r", 0.63 * radius, 0.78 * radius)
        rise = dimension("journal_h", 0.36 * thickness, 1.12 * thickness)
        placement = f".pushPoints({points})" if points else ""
        if architecture == "opposed_journals":
            emit(f'''
                journals = (
                    cq.Workplane("XY", origin=(0, 0, -journal_h))
                    {placement}.circle(journal_r)
                    .extrude(web_t + 2 * journal_h)
                )
                part = part.union(journals)
            ''')
        elif architecture == "underside_journal":
            emit(f'''
                journal = (
                    cq.Workplane("XY", origin=(0, 0, -journal_h))
                    {placement}.circle(journal_r)
                    .extrude(journal_h + 0.3 * web_t)
                )
                part = part.union(journal)
            ''')
        else:
            emit(f'''
                pads = (
                    cq.Workplane("XY", origin=(0, 0, 0.7 * web_t))
                    {placement}.circle(journal_r)
                    .extrude(journal_h + 0.3 * web_t)
                )
                part = part.union(pads)
            ''')
        edge = rng.choice(("as_machined", "journal_chamfer", "journal_round"))
        if edge != "as_machined":
            limit = min(rise, 0.32 * boss_r, thickness)
            selector = "<Z" if architecture == "underside_journal" else ">Z"
            if edge == "journal_chamfer":
                dimension("edge_break", 0.09 * limit, 0.21 * limit)
                operation = "chamfer(edge_break)"
            else:
                dimension("edge_r", 0.12 * limit, 0.23 * limit)
                operation = "fillet(edge_r)"
            emit(f'part = part.faces("{selector}").edges("%Circle").{operation}')
            if architecture == "opposed_journals":
                emit(f'part = part.faces("<Z").edges("%Circle").{operation}')

    def pivot(radius, thickness, point=None, allow_counterbore=True):
        bore = dimension("pivot_d", 0.48 * radius, 0.76 * radius)
        location = f".pushPoints([{point}])" if point else ""
        if allow_counterbore and rng.random() < 0.4:
            dimension("seat_d", 1.22 * bore, min(1.4 * bore, 1.04 * radius))
            dimension("seat_depth", 0.16 * thickness, 0.32 * thickness)
            emit(f'''
                part = (
                    part.faces(">Z").workplane()
                    {location}.cboreHole(pivot_d, seat_d, seat_depth)
                )
            ''')
            features.append("counterbored_pivot")
        else:
            emit(f'part = part.faces(">Z").workplane(){location}.hole(pivot_d)')
            features.append("pivot_bore")

    if topology == "dogbone_link":
        eye = dimension("eye_r", 13, 24)
        pitch = dimension("pitch", 3.5 * eye, 6.1 * eye)
        neck = dimension("neck_half", 0.38 * eye, 0.73 * eye)
        thickness = dimension("web_t", 0.32 * eye, 1.05 * eye)
        needs_math = True
        emit('''
            shoulder = math.sqrt(eye_r ** 2 - neck_half ** 2)
            part = (
                cq.Workplane("XY")
                .moveTo(shoulder, neck_half)
                .lineTo(pitch - shoulder, neck_half)
                .threePointArc((pitch + eye_r, 0), (pitch - shoulder, -neck_half))
                .lineTo(shoulder, -neck_half)
                .threePointArc((-eye_r, 0), (shoulder, neck_half))
                .close()
                .extrude(web_t)
            )
        ''')
        arch = rng.choice(("plain_web", "raised_journal", "paired_bearing_pads", "opposed_journals"))
        pads = "[(0, 0), (pitch, 0)]" if arch == "paired_bearing_pads" else ""
        journal(arch, eye, thickness, pads)
        pivot(eye, thickness)
        dimension("pin_d", 0.48 * eye, 0.92 * eye)
        emit('part = part.faces(">Z").workplane().pushPoints([(pitch, 0)]).hole(pin_d)')
        features.append("pin_bore")
        if rng.random() < 0.63:
            width = dimension("window_w", 0.54 * neck, 1.02 * neck)
            free_span = pitch - 2 * eye
            dimension("window_l", max(1.35 * width, 0.53 * free_span), 0.88 * free_span)
            emit('''
                part = (
                    part.faces(">Z").workplane()
                    .pushPoints([(pitch / 2, 0)])
                    .slot2D(window_l, window_w)
                    .cutThruAll()
                )
            ''')
            features.append("web_window")

    elif topology == "pear_cam":
        heel = dimension("heel_r", 23, 40)
        nose = dimension("nose_r", 0.29 * heel, 0.57 * heel)
        lift = dimension("nose_offset", 1.48 * heel, 2.65 * heel)
        thickness = dimension("web_t", 0.22 * heel, 0.83 * heel)
        needs_math = True
        emit('''
            slope = (heel_r - nose_r) / nose_offset
            normal = math.sqrt(1 - slope ** 2)
            heel_x = heel_r * slope
            heel_y = heel_r * normal
            tip_x = nose_offset + nose_r * slope
            tip_y = nose_r * normal
            part = (
                cq.Workplane("XY")
                .moveTo(heel_x, -heel_y)
                .lineTo(tip_x, -tip_y)
                .threePointArc((nose_offset + nose_r, 0), (tip_x, tip_y))
                .lineTo(heel_x, heel_y)
                .threePointArc((-heel_r, 0), (heel_x, -heel_y))
                .close()
                .extrude(web_t)
            )
        ''')
        arch = rng.choice(("plain_web", "raised_journal", "underside_journal", "opposed_journals"))
        if arch == "plain_web" and rng.random() < 0.65:
            dimension("rim_break", 0.045 * thickness, 0.105 * thickness)
            emit('part = part.faces(">Z").edges().chamfer(rim_break)')
            edge = "rim_chamfer"
        journal(arch, heel, thickness)
        pivot(heel, thickness)
        relief = rng.choice(("solid_nose", "balance_bore", "web_window"))
        if relief == "balance_bore":
            dimension("balance_d", 0.63 * nose, 1.34 * nose)
            emit('''
                part = (
                    part.faces(">Z").workplane()
                    .pushPoints([(nose_offset, 0)])
                    .hole(balance_d)
                )
            ''')
            features.append(relief)
        elif relief == "web_window":
            clear = lift - 0.9 * heel
            width = dimension("window_w", 0.42 * nose, min(0.84 * nose, 0.55 * clear))
            dimension("window_l", max(1.32 * width, 0.65 * clear), 0.96 * clear)
            emit('''
                window_x = (nose_offset + 0.9 * heel_r) / 2
                part = (
                    part.faces(">Z").workplane()
                    .pushPoints([(window_x, 0)])
                    .slot2D(window_l, window_w)
                    .cutThruAll()
                )
            ''')
            features.append(relief)

    elif topology == "slotted_bell_crank":
        arm = dimension("arm_half", 10, 18)
        reach = dimension("drive_reach", 4.1 * arm, 7.3 * arm)
        dimension("return_reach", 2.8 * arm, 5.8 * arm)
        dimension("root_r", 0.38 * arm, 0.95 * arm)
        thickness = dimension("web_t", 0.46 * arm, 1.42 * arm)
        needs_math = True
        emit('''
            root = arm_half + root_r
            corner = arm_half / math.sqrt(2)
            blend = root - root_r / math.sqrt(2)
            part = (
                cq.Workplane("XY")
                .moveTo(0, -arm_half)
                .lineTo(drive_reach, -arm_half)
                .threePointArc((drive_reach + arm_half, 0), (drive_reach, arm_half))
                .lineTo(root, arm_half)
                .threePointArc((blend, blend), (arm_half, root))
                .lineTo(arm_half, return_reach)
                .threePointArc((0, return_reach + arm_half), (-arm_half, return_reach))
                .lineTo(-arm_half, 0)
                .threePointArc((-corner, -corner), (0, -arm_half))
                .close()
                .extrude(web_t)
            )
        ''')
        arch = rng.choice(("plain_web", "raised_journal", "underside_journal", "opposed_journals"))
        journal(arch, arm, thickness)
        pivot(arm, thickness)
        dimension("slot_w", 0.45 * arm, 0.87 * arm)
        dimension("slot_l", 0.33 * reach, 0.59 * reach)
        emit('''
            slot_x = drive_reach - (slot_l - slot_w) / 2
            part = (
                part.faces(">Z").workplane()
                .pushPoints([(slot_x, 0)])
                .slot2D(slot_l, slot_w)
                .cutThruAll()
            )
        ''')
        features.append("adjustment_slot")
        dimension("pin_d", 0.51 * arm, 0.94 * arm)
        if rng.random() < 0.42:
            dimension("return_slot_l", 1.18 * arm, 1.75 * arm)
            emit('''
                pin_y = return_reach - (return_slot_l - pin_d) / 2
                part = (
                    part.faces(">Z").workplane()
                    .pushPoints([(0, pin_y)])
                    .slot2D(return_slot_l, pin_d, angle=90)
                    .cutThruAll()
                )
            ''')
            features.append("return_slot")
        else:
            emit('part = part.faces(">Z").workplane().pushPoints([(0, return_reach)]).hole(pin_d)')
            features.append("pin_bore")

    elif topology == "keyhole_plate":
        head = dimension("head_r", 20, 36)
        tail = dimension("tail_r", 0.42 * head, 0.72 * head)
        dimension("tail_pitch", 1.95 * head, 3.55 * head)
        thickness = dimension("web_t", 0.18 * head, 0.65 * head)
        needs_math = True
        emit('''
            shoulder_y = -math.sqrt(head_r ** 2 - tail_r ** 2)
            part = (
                cq.Workplane("XY")
                .moveTo(-tail_r, -tail_pitch)
                .threePointArc((0, -tail_pitch - tail_r), (tail_r, -tail_pitch))
                .lineTo(tail_r, shoulder_y)
                .threePointArc((0, head_r), (-tail_r, shoulder_y))
                .close()
                .extrude(web_t)
            )
        ''')
        arch = rng.choice(("plain_web", "raised_journal", "underside_journal", "opposed_journals"))
        journal(arch, tail, thickness, "[(0, -tail_pitch)]")
        pivot(tail, thickness, "(0, -tail_pitch)")
        opening = dimension("entry_r", 0.29 * head, 0.49 * head)
        dimension("throat_half", 0.37 * opening, min(0.68 * opening, 0.57 * tail))
        dimension("lock_travel", 0.82 * head, 1.12 * head)
        emit('''
            join_y = -math.sqrt(entry_r ** 2 - throat_half ** 2)
            part = (
                part.faces(">Z").workplane()
                .moveTo(throat_half, join_y)
                .threePointArc((0, entry_r), (-throat_half, join_y))
                .lineTo(-throat_half, -lock_travel)
                .threePointArc((0, -lock_travel - throat_half), (throat_half, -lock_travel))
                .close()
                .cutThruAll()
            )
        ''')
        features.append("keyhole_aperture")
        if rng.random() < 0.54:
            dimension("fastener_d", 0.13 * head, 0.24 * head)
            emit('''
                fixing_pitch = 1.46 * head_r
                part = (
                    part.faces(">Z").workplane()
                    .rarray(fixing_pitch, head_r, 2, 1)
                    .hole(fastener_d)
                )
            ''')
            features.append("mounting_holes")

    elif topology == "arched_saddle":
        bore = dimension("cradle_r", 17, 34)
        wall = dimension("arch_wall", 0.34 * bore, 0.75 * bore)
        foot = dimension("foot_w", 0.65 * bore, 1.3 * bore)
        foot_h = dimension("foot_h", 0.42 * bore, 0.85 * bore)
        thickness = dimension("web_t", 0.42 * bore, 1.45 * bore)
        emit('''
            outer_r = cradle_r + arch_wall
            foot_end = outer_r + foot_w
            foot_x = outer_r + foot_w / 2
            part = (
                cq.Workplane("XY")
                .moveTo(-foot_end, -foot_h)
                .lineTo(-cradle_r, -foot_h)
                .lineTo(-cradle_r, 0)
                .threePointArc((0, cradle_r), (cradle_r, 0))
                .lineTo(cradle_r, -foot_h)
                .lineTo(foot_end, -foot_h)
                .lineTo(foot_end, 0)
                .lineTo(outer_r, 0)
                .threePointArc((0, outer_r), (-outer_r, 0))
                .lineTo(-foot_end, 0)
                .close()
                .extrude(web_t)
            )
        ''')
        arch = rng.choice(("plain_web", "mounting_shoes", "paired_bearing_pads"))
        if arch == "mounting_shoes":
            dimension("shoe_h", 0.28 * thickness, 0.85 * thickness)
            emit('''
                shoes = (
                    cq.Workplane("XY", origin=(0, 0, 0.7 * web_t))
                    .pushPoints([(-foot_x, -foot_h / 2), (foot_x, -foot_h / 2)])
                    .rect(foot_w, foot_h)
                    .extrude(shoe_h + 0.3 * web_t)
                )
                part = part.union(shoes)
            ''')
        elif arch == "paired_bearing_pads":
            journal(arch, min(foot, foot_h) / 2, thickness,
                    "[(-foot_x, -foot_h / 2), (foot_x, -foot_h / 2)]")
        dimension("mount_d", 0.26 * min(foot, foot_h), 0.43 * min(foot, foot_h))
        if arch != "paired_bearing_pads" and rng.random() < 0.56:
            dimension("mount_l", 0.62 * foot, 0.82 * foot)
            emit('''
                part = (
                    part.faces(">Z").workplane()
                    .pushPoints([(-foot_x, -foot_h / 2), (foot_x, -foot_h / 2)])
                    .slot2D(mount_l, mount_d)
                    .cutThruAll()
                )
            ''')
            features.append("mounting_slots")
        else:
            emit('''
                part = (
                    part.faces(">Z").workplane()
                    .pushPoints([(-foot_x, -foot_h / 2), (foot_x, -foot_h / 2)])
                    .hole(mount_d)
                )
            ''')
            features.append("mounting_holes")
        if rng.random() < 0.58:
            dimension("crown_d", 0.28 * wall, 0.56 * wall)
            emit('''
                part = (
                    part.faces(">Z").workplane()
                    .pushPoints([(0, cradle_r + arch_wall / 2)])
                    .hole(crown_d)
                )
            ''')
            features.append("crown_bore")

    else:
        pitch = dimension("bolt_radius", 25, 49)
        lug = dimension("lug_r", 0.31 * pitch, 0.53 * pitch)
        thickness = dimension("web_t", 0.21 * pitch, 0.69 * pitch)
        needs_math = True
        emit('''
            half_lug = lug_r / 2
            tangent_y = math.sqrt(3) * half_lug
            profile = cq.Workplane("XY").moveTo(bolt_radius + half_lug, -tangent_y)
            for i in range(3):
                angle = 2 * math.pi * i / 3
                c, s = math.cos(angle), math.sin(angle)
                nose = ((bolt_radius + lug_r) * c, (bolt_radius + lug_r) * s)
                end = ((bolt_radius + half_lug) * c - tangent_y * s,
                       (bolt_radius + half_lug) * s + tangent_y * c)
                profile = profile.threePointArc(nose, end)
                if i < 2:
                    next_angle = angle + 2 * math.pi / 3
                    u, v = math.cos(next_angle), math.sin(next_angle)
                    profile = profile.lineTo((bolt_radius + half_lug) * u + tangent_y * v,
                                             (bolt_radius + half_lug) * v - tangent_y * u)
            part = profile.close().extrude(web_t)
        ''')
        arch = rng.choice(("plain_web", "raised_journal", "underside_journal", "opposed_journals"))
        hub_limit = 0.69 * pitch
        journal(arch, hub_limit, thickness)
        pivot(hub_limit, thickness, allow_counterbore=False)
        bolt = dimension("bolt_d", 0.46 * lug, 0.84 * lug)
        if arch in ("plain_web", "underside_journal") and rng.random() < 0.65:
            dimension("bolt_seat_d", 1.32 * bolt, 1.61 * bolt)
            dimension("bolt_seat_depth", 0.17 * thickness, 0.37 * thickness)
            emit('''
                part = (
                    part.faces(">Z").workplane()
                    .polarArray(bolt_radius, 0, 360, 3)
                    .cboreHole(bolt_d, bolt_seat_d, bolt_seat_depth)
                )
            ''')
            features.append("counterbored_bolt_circle")
        else:
            emit('''
                part = (
                    part.faces(">Z").workplane()
                    .polarArray(bolt_radius, 0, 360, 3)
                    .hole(bolt_d)
                )
            ''')
            features.append("bolt_circle")
        if rng.random() < 0.52:
            dimension("register_d", 0.64 * pitch, 0.75 * pitch)
            dimension("register_depth", 0.09 * thickness, 0.23 * thickness)
            emit('''
                part = (
                    part.faces(">Z").workplane()
                    .circle(register_d / 2)
                    .cutBlind(-register_depth)
                )
            ''')
            features.append("register_recess")

    imports = "import cadquery as cq"
    if needs_math:
        imports += "\nimport math"
    assignments = "\n".join(f"{name} = {_fmt(value)}" for name, value in dimensions.items())
    construction[-1] = construction[-1].replace("part =", "result =", 1)
    code = "\n\n".join([imports, assignments, *construction]) + "\n"
    branch = (topology, arch, tuple(sorted(features)), edge)
    return code, list(dimensions), {"branch_config": branch}
