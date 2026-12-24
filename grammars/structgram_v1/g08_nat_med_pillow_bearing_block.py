from textwrap import dedent


GRAMMAR_META = {
    'grammar_id': 'g08_nat_med_pillow_bearing_block',
    'family': 'Pillow blocks and flanged bearing housings',
    'regime': 'natural',
    'target_tier': None,
    'target_aspect': 'medium',
    'description': 'Machined pedestal and flange-mounted bearing housings with bored journals, mounting ears, stepped registers and lubrication provisions.',
    'layers': {
        'L1_base_topology': [
            'rectangular_foot',
            'stadium_foot',
            'annular_flange',
            'two_ear_flange',
        ],
        'L2_architecture': [
            'arched_pedestal',
            'twin_cheek_pedestal',
            'web_supported_barrel',
            'stepped_hub',
            'double_register',
            'long_neck',
        ],
        'L3_features': [
            'round_mounts',
            'adjustment_slots',
            'counterbored_mounts',
            'bearing_seat',
            'shaft_keyway',
            'oil_feed',
            'foot_relief',
            'seal_recess',
        ],
        'L4_edge_treatments': [
            'rounded_rim',
            'broken_rim',
            'rounded_journal',
            'chamfered_journal',
        ],
    },
}


def _fmt(value):
    return f'{value:.2f}'.rstrip('0').rstrip('.')


def _block(source):
    return dedent(source).strip()


def sample_variant(rng) -> tuple[str, list[str], dict]:
    topology = rng.choice(GRAMMAR_META['layers']['L1_base_topology'])
    pedestal = topology in ('rectangular_foot', 'stadium_foot')
    if pedestal:
        architecture = rng.choice((
            'arched_pedestal',
            'twin_cheek_pedestal',
            'web_supported_barrel',
        ))
    else:
        architecture = rng.choice((
            'stepped_hub',
            'double_register',
            'long_neck',
        ))

    mount = rng.choice(('round_mounts', 'adjustment_slots', 'counterbored_mounts'))
    rim = rng.choice(('rounded_rim', 'broken_rim'))
    journal = rng.choice(('rounded_journal', 'chamfered_journal'))
    seat = rng.random() < 0.62
    keyway = rng.random() < 0.36
    oil = pedestal and rng.random() < 0.57
    relief = pedestal and rng.random() < 0.46
    seal = not pedestal and rng.random() < 0.47
    features = [mount]
    params = {}
    sections = []

    def dim(name, value):
        params[name] = round(value, 2)

    def add(source):
        sections.append(_block(source))

    span = rng.uniform(104.0, 176.0)
    rim_method = 'fillet' if rim == 'rounded_rim' else 'chamfer'
    journal_method = 'fillet' if journal == 'rounded_journal' else 'chamfer'

    if pedestal:
        width = span * rng.uniform(0.265, 0.415)
        thickness = span * rng.uniform(0.067, 0.109)
        radius = span * rng.uniform(0.147, 0.207)
        axis_height = thickness + radius * rng.uniform(1.18, 1.66)
        bore = radius * rng.uniform(0.83, 1.23)
        mount_d = span * rng.uniform(0.051, 0.073)
        pitch = span * rng.uniform(0.675, 0.735)

        if topology == 'rectangular_foot':
            dim('base_length', span)
            dim('base_width', width)
            dim('base_t', thickness)
            dim('corner_r', min(width * 0.17, span * rng.uniform(0.026, 0.047)))
            dim('rim_size', thickness * rng.uniform(0.105, 0.18))
            add('''
                body = (cq.Workplane('XY')
                        .box(base_length, base_width, base_t, centered=(True, True, False))
                        .edges('|Z').fillet(corner_r))
            ''')
        else:
            dim('foot_length', span)
            dim('foot_width', width)
            dim('base_t', thickness)
            dim('rim_size', thickness * rng.uniform(0.105, 0.18))
            add('''
                body = (cq.Workplane('XY')
                        .slot2D(foot_length, foot_width)
                        .extrude(base_t))
            ''')

        add(f"body = body.faces('>Z').edges().{rim_method}(rim_size)")
        dim('axis_height', axis_height)
        dim('crown_r', radius)
        dim('bore_d', bore)
        dim('journal_break', min(radius - bore / 2, thickness) * rng.uniform(0.085, 0.15))

        if architecture == 'arched_pedestal':
            depth = width * rng.uniform(0.61, 0.84)
            dim('housing_depth', depth)
            add('''
                root_z = 0.75 * base_t
                front_y = housing_depth / 2
                housing = (cq.Workplane('XZ', origin=(0, front_y, 0))
                           .moveTo(-crown_r, root_z)
                           .lineTo(crown_r, root_z)
                           .lineTo(crown_r, axis_height)
                           .threePointArc((0, axis_height + crown_r), (-crown_r, axis_height))
                           .close().extrude(housing_depth))
            ''')
            add(f"housing = housing.faces('|Y').edges().{journal_method}(journal_break)")
            add('body = body.union(housing)')
        elif architecture == 'twin_cheek_pedestal':
            depth = width * rng.uniform(0.76, 0.88)
            cheek_t = depth * rng.uniform(0.245, 0.345)
            dim('outside_depth', depth)
            dim('cheek_t', cheek_t)
            add('''
                root_z = 0.75 * base_t
                front_y = outside_depth / 2
                cheek_centers = (front_y - cheek_t / 2, -front_y + cheek_t / 2)
                for cheek_y in cheek_centers:
                    cheek = (cq.Workplane('XZ', origin=(0, cheek_y + cheek_t / 2, 0))
                             .moveTo(-crown_r, root_z)
                             .lineTo(crown_r, root_z)
                             .lineTo(crown_r, axis_height)
                             .threePointArc((0, axis_height + crown_r), (-crown_r, axis_height))
                             .close().extrude(cheek_t))
            ''')
            sections[-1] += (
                f"\n    cheek = cheek.faces('|Y').edges().{journal_method}(journal_break)"
                '\n    body = body.union(cheek)'
            )
        else:
            depth = width * rng.uniform(0.89, 1.075)
            dim('barrel_length', depth)
            dim('web_width', radius * rng.uniform(1.06, 1.46))
            dim('web_depth', width * rng.uniform(0.45, 0.68))
            dim('web_corner_r', min(width, radius) * rng.uniform(0.065, 0.11))
            add('''
                root_z = 0.75 * base_t
                front_y = barrel_length / 2
                web = (cq.Workplane('XY', origin=(0, 0, root_z))
                       .rect(web_width, web_depth)
                       .extrude(axis_height - root_z)
                       .edges('|Z').fillet(web_corner_r))
                barrel = (cq.Workplane('XZ', origin=(0, front_y, axis_height))
                          .circle(crown_r).extrude(barrel_length))
            ''')
            add(f"barrel = barrel.edges('%CIRCLE').{journal_method}(journal_break)")
            add('body = body.union(web).union(barrel)')

        dim('mount_pitch', pitch)
        dim('mount_d', mount_d)
        add('''
            mount_points = [(-mount_pitch / 2, 0), (mount_pitch / 2, 0)]
            cut_margin = 0.2 * base_t
            mount_plane = cq.Workplane('XY', origin=(0, 0, -cut_margin))
        ''')
        if mount == 'adjustment_slots':
            dim('slot_length', mount_d * rng.uniform(1.48, 1.88))
            add('''
                slots = (mount_plane.pushPoints(mount_points)
                         .slot2D(slot_length, mount_d, angle=90)
                         .extrude(base_t + 2 * cut_margin))
                body = body.cut(slots)
            ''')
        else:
            add('''
                bolt_holes = (mount_plane.pushPoints(mount_points)
                              .circle(mount_d / 2).extrude(base_t + 2 * cut_margin))
                body = body.cut(bolt_holes)
            ''')
            if mount == 'counterbored_mounts':
                dim('head_d', mount_d * rng.uniform(1.45, 1.68))
                dim('head_depth', thickness * rng.uniform(0.28, 0.46))
                add('''
                    head_seats = (cq.Workplane('XY', origin=(0, 0, base_t - head_depth))
                                  .pushPoints(mount_points).circle(head_d / 2)
                                  .extrude(head_depth + cut_margin))
                    body = body.cut(head_seats)
                ''')

        if relief:
            features.append('foot_relief')
            dim('relief_length', span * rng.uniform(0.32, 0.45))
            dim('relief_depth', thickness * rng.uniform(0.21, 0.36))
            width_name = 'base_width' if topology == 'rectangular_foot' else 'foot_width'
            add(f'''
                underside = (cq.Workplane('XY', origin=(0, 0, -cut_margin))
                             .rect(relief_length, {width_name} + 2 * cut_margin)
                             .extrude(relief_depth + cut_margin))
                body = body.cut(underside)
            ''')

        add('''
            bore_plane = cq.Workplane('XZ', origin=(0, front_y + cut_margin, axis_height))
            through_depth = 2 * (front_y + cut_margin)
            bore = bore_plane.circle(bore_d / 2).extrude(through_depth)
            body = body.cut(bore)
        ''')
        if seat:
            features.append('bearing_seat')
            dim('seat_d', bore + (2 * radius - bore) * rng.uniform(0.29, 0.48))
            seat_limit = cheek_t if architecture == 'twin_cheek_pedestal' else depth
            dim('seat_depth', seat_limit * rng.uniform(0.21, 0.38))
            add('''
                seat = bore_plane.circle(seat_d / 2).extrude(seat_depth + cut_margin)
                body = body.cut(seat)
            ''')
        if keyway:
            features.append('shaft_keyway')
            dim('key_width', bore * rng.uniform(0.19, 0.28))
            dim('key_depth', bore * rng.uniform(0.075, 0.115))
            add('''
                key_top = bore_d / 2 + key_depth
                key = (bore_plane.center(0, key_top / 2)
                       .rect(key_width, key_top).extrude(through_depth))
                body = body.cut(key)
            ''')
        if oil:
            features.append('oil_feed')
            oil_limit = cheek_t if architecture == 'twin_cheek_pedestal' else depth
            dim('oil_d', min(bore * rng.uniform(0.115, 0.17), oil_limit * 0.26))
            if architecture == 'twin_cheek_pedestal':
                add('oil_y = -front_y + cheek_t / 2')
            else:
                add('oil_y = -front_y / 3')
            add('''
                oil_hole = (cq.Workplane('XY', origin=(0, oil_y, axis_height))
                            .circle(oil_d / 2).extrude(crown_r + cut_margin))
                body = body.cut(oil_hole)
            ''')
    else:
        flange_t = span * rng.uniform(0.065, 0.103)
        if topology == 'annular_flange':
            flange_r = span / 2
            hub_r = span * rng.uniform(0.228, 0.294)
            pitch_r = span * rng.uniform(0.375, 0.402)
            mount_d = span * rng.uniform(0.046, 0.065)
            bolt_count = rng.choice((4, 5, 6, 8))
            dim('flange_d', span)
            dim('flange_t', flange_t)
            dim('rim_size', flange_t * rng.uniform(0.1, 0.18))
            add('''
                body = (cq.Workplane('XY')
                        .circle(flange_d / 2).extrude(flange_t))
            ''')
            add(f"body = body.edges('%CIRCLE').{rim_method}(rim_size)")
        else:
            flange_r = span * rng.uniform(0.252, 0.308)
            hub_r = flange_r * rng.uniform(0.69, 0.81)
            ear_width = span * rng.uniform(0.198, 0.264)
            pitch_r = (span - ear_width) / 2
            mount_d = ear_width * rng.uniform(0.253, 0.341)
            bolt_count = 2
            dim('ear_span', span)
            dim('ear_width', ear_width)
            dim('flange_t', flange_t)
            dim('pad_d', 2 * flange_r)
            dim('rim_size', flange_t * rng.uniform(0.09, 0.145))
            add('''
                ears = (cq.Workplane('XY')
                        .slot2D(ear_span, ear_width).extrude(flange_t))
                pad = cq.Workplane('XY').circle(pad_d / 2).extrude(flange_t)
                body = ears.union(pad)
            ''')
            add(f"body = body.faces('>Z').edges().{rim_method}(rim_size)")

        bore = hub_r * rng.uniform(0.77, 1.17)
        dim('hub_d', 2 * hub_r)
        dim('bore_d', bore)
        dim('journal_break', min(flange_t, hub_r - bore / 2) * rng.uniform(0.085, 0.145))
        if architecture == 'stepped_hub':
            shoulder_h = span * rng.uniform(0.067, 0.115)
            nose_h = span * rng.uniform(0.081, 0.152)
            nose_r = hub_r * rng.uniform(0.79, 0.88)
            dim('shoulder_h', shoulder_h)
            dim('nose_d', 2 * nose_r)
            dim('nose_h', nose_h)
            add('''
                overlap = 0.25 * flange_t
                shoulder_z = flange_t + shoulder_h
                top_z = shoulder_z + nose_h
                shoulder = (cq.Workplane('XY', origin=(0, 0, flange_t - overlap))
                            .circle(hub_d / 2).extrude(shoulder_h + overlap))
                nose = (cq.Workplane('XY', origin=(0, 0, shoulder_z - overlap))
                        .circle(nose_d / 2).extrude(nose_h + overlap))
                body = body.union(shoulder).union(nose)
            ''')
            seat_radius = nose_r
            seat_length = nose_h
            rear_radius = hub_r
            rear_length = flange_t
        elif architecture == 'double_register':
            hub_h = span * rng.uniform(0.104, 0.181)
            pilot_h = span * rng.uniform(0.048, 0.092)
            pilot_r = hub_r * rng.uniform(0.77, 0.935)
            dim('hub_h', hub_h)
            dim('pilot_d', 2 * pilot_r)
            dim('pilot_h', pilot_h)
            add('''
                overlap = 0.25 * flange_t
                top_z = flange_t + hub_h
                hub = (cq.Workplane('XY', origin=(0, 0, flange_t - overlap))
                       .circle(hub_d / 2).extrude(hub_h + overlap))
                pilot = (cq.Workplane('XY', origin=(0, 0, -pilot_h))
                         .circle(pilot_d / 2).extrude(pilot_h + overlap))
                body = body.union(hub).union(pilot)
            ''')
            seat_radius = hub_r
            seat_length = hub_h
            rear_radius = pilot_r
            rear_length = pilot_h
        else:
            neck_h = span * rng.uniform(0.185, 0.295)
            collar_h = span * rng.uniform(0.038, 0.062)
            neck_r = hub_r * rng.uniform(0.754, 0.86)
            dim('neck_d', 2 * neck_r)
            dim('neck_h', neck_h)
            dim('collar_h', collar_h)
            add('''
                overlap = 0.25 * flange_t
                neck_z = flange_t + neck_h
                top_z = neck_z + collar_h
                neck = (cq.Workplane('XY', origin=(0, 0, flange_t - overlap))
                        .circle(neck_d / 2).extrude(neck_h + overlap))
                collar = (cq.Workplane('XY', origin=(0, 0, neck_z - overlap))
                          .circle(hub_d / 2).extrude(collar_h + overlap))
                body = body.union(neck).union(collar)
            ''')
            seat_radius = hub_r
            seat_length = collar_h
            rear_radius = neck_r
            rear_length = flange_t

        add(f"body = body.faces('>Z').edges().{journal_method}(journal_break)")
        dim('mount_d', mount_d)
        if topology == 'annular_flange':
            dim('bolt_circle_d', 2 * pitch_r)
            add(f'''
                cut_margin = 0.2 * flange_t
                mount_plane = cq.Workplane('XY', origin=(0, 0, -cut_margin))
                mounts = mount_plane.polarArray(bolt_circle_d / 2, 0, 360, {bolt_count})
            ''')
        else:
            add('''
                cut_margin = 0.2 * flange_t
                ear_offset = (ear_span - ear_width) / 2
                mount_points = [(-ear_offset, 0), (ear_offset, 0)]
                mount_plane = cq.Workplane('XY', origin=(0, 0, -cut_margin))
                mounts = mount_plane.pushPoints(mount_points)
            ''')

        if mount == 'adjustment_slots':
            dim('slot_length', mount_d * rng.uniform(1.42, 1.77))
            add('''
                slots = (mounts.slot2D(slot_length, mount_d, angle=90)
                         .extrude(flange_t + 2 * cut_margin))
                body = body.cut(slots)
            ''')
        else:
            add('''
                holes = mounts.circle(mount_d / 2).extrude(flange_t + 2 * cut_margin)
                body = body.cut(holes)
            ''')
            if mount == 'counterbored_mounts':
                dim('head_d', mount_d * rng.uniform(1.42, 1.59))
                dim('head_depth', flange_t * rng.uniform(0.29, 0.43))
                if topology == 'annular_flange':
                    add(f'''
                        head_plane = cq.Workplane('XY', origin=(0, 0, flange_t - head_depth))
                        head_seats = (head_plane.polarArray(bolt_circle_d / 2, 0, 360, {bolt_count})
                                      .circle(head_d / 2).extrude(head_depth + cut_margin))
                        body = body.cut(head_seats)
                    ''')
                else:
                    add('''
                        head_seats = (cq.Workplane('XY', origin=(0, 0, flange_t - head_depth))
                                      .pushPoints(mount_points).circle(head_d / 2)
                                      .extrude(head_depth + cut_margin))
                        body = body.cut(head_seats)
                    ''')

        if architecture == 'double_register':
            add('''
                bottom_z = -pilot_h
                through_depth = top_z - bottom_z + 2 * cut_margin
                bore_plane = cq.Workplane('XY', origin=(0, 0, bottom_z - cut_margin))
            ''')
        else:
            add('''
                through_depth = top_z + 2 * cut_margin
                bore_plane = cq.Workplane('XY', origin=(0, 0, -cut_margin))
            ''')
        add('''
            bore = bore_plane.circle(bore_d / 2).extrude(through_depth)
            body = body.cut(bore)
        ''')
        if seat:
            features.append('bearing_seat')
            dim('seat_d', bore + (2 * seat_radius - bore) * rng.uniform(0.31, 0.49))
            dim('seat_depth', seat_length * rng.uniform(0.37, 0.65))
            add('''
                bearing_seat = (cq.Workplane('XY', origin=(0, 0, top_z - seat_depth))
                                .circle(seat_d / 2).extrude(seat_depth + cut_margin))
                body = body.cut(bearing_seat)
            ''')
        if seal:
            features.append('seal_recess')
            dim('seal_d', bore + (2 * rear_radius - bore) * rng.uniform(0.25, 0.43))
            dim('seal_depth', rear_length * rng.uniform(0.24, 0.46))
            add('''
                seal_pocket = bore_plane.circle(seal_d / 2).extrude(seal_depth + cut_margin)
                body = body.cut(seal_pocket)
            ''')
        if keyway:
            features.append('shaft_keyway')
            dim('key_width', bore * rng.uniform(0.175, 0.255))
            dim('key_depth', bore * rng.uniform(0.063, 0.091))
            add('''
                key_outer = bore_d / 2 + key_depth
                key = (bore_plane.center(key_outer / 2, 0)
                       .rect(key_outer, key_width).extrude(through_depth))
                body = body.cut(key)
            ''')

    add('result = body')
    assignments = '\n'.join(f'{name} = {_fmt(value)}' for name, value in params.items())
    code = '\n\n'.join(['import cadquery as cq', assignments, *sections]) + '\n'
    branch = (
        topology,
        architecture,
        tuple(sorted(features)),
        (rim, journal),
        2 if pedestal else bolt_count,
    )
    return code, list(params), {'branch_config': branch}
