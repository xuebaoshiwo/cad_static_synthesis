GRAMMAR_META = {
    'grammar_id': 'g06_nat_thin_sheet_bracket',
    'family': 'sheet_mounting_bracket',
    'regime': 'natural',
    'target_tier': None,
    'target_aspect': 'thin',
    'family_inspiration': 'aztechs-gear-box-1',
    'description': 'Profiled sheet brackets for gearbox mounting with relieved webs, bearing registers, formed stops and symmetric fastening patterns.',
    'layers': {
        'L1_base_topology': [
            'round_end_link',
            'upright_link',
            'tapered_shield',
            'cross_carrier',
            'open_fork',
            'tee_hanger',
            'annular_flange',
            'waisted_bridge',
        ],
        'L2_architecture': [
            'bearing_register',
            'twin_web_windows',
            'folded_stops',
        ],
        'L3_features': [
            'bolt_array',
            'counterbored_array',
            'adjustment_slots',
            'dowel_pair',
            'oil_ports',
            'wing_mounts',
            'head_mounts',
            'fork_mounts',
            'stem_mounts',
            'end_mounts',
            'rim_ports',
        ],
        'L4_edge_treatments': ['rounded_rim', 'broken_rim', 'plain_rim'],
    },
}


def _fmt(value):
    return f'{value:.2f}'.rstrip('0').rstrip('.')


def sample_variant(rng) -> tuple[str, list[str], dict]:
    topology = rng.choice(GRAMMAR_META['layers']['L1_base_topology'])
    length = rng.uniform(132.0, 194.0)
    thickness = length * rng.uniform(0.029, 0.057)
    params = {}
    lines = []
    features = []
    upright = topology == 'upright_link'
    circular = topology == 'annular_flange'

    if topology == 'round_end_link':
        params.update(
            link_length=length,
            link_width=length * rng.uniform(0.305, 0.525),
            sheet_t=thickness,
        )
        span = 'link_length'
        lines.extend([
            'plate = (',
            '    cq.Workplane("XY")',
            '    .slot2D(link_length, link_width)',
            '    .extrude(sheet_t)',
            ')',
        ])

    elif topology == 'upright_link':
        params.update(
            strap_height=length,
            strap_width=length * rng.uniform(0.31, 0.59),
            sheet_t=thickness,
        )
        span = 'strap_height'
        lines.extend([
            'end_r = strap_width / 2',
            'straight_half = strap_height / 2 - end_r',
            'plate = (',
            '    cq.Workplane("XY")',
            '    .moveTo(end_r, -straight_half)',
            '    .lineTo(end_r, straight_half)',
            '    .threePointArc((0, strap_height / 2), (-end_r, straight_half))',
            '    .lineTo(-end_r, -straight_half)',
            '    .threePointArc((0, -strap_height / 2), (end_r, -straight_half))',
            '    .close().extrude(sheet_t)',
            ')',
        ])

    elif topology == 'tapered_shield':
        params.update(
            shield_length=length,
            head_width=length * rng.uniform(0.61, 0.97),
            nose_r=length * rng.uniform(0.157, 0.225),
            head_land=length * rng.uniform(0.16, 0.295),
            sheet_t=thickness,
            head_corner_r=length * rng.uniform(0.022, 0.052),
        )
        span = 'shield_length'
        lines.extend([
            'head_x = shield_length / 2',
            'nose_x = nose_r - head_x',
            'shoulder_x = head_x - head_land',
            'half_head = head_width / 2',
            'plate = (',
            '    cq.Workplane("XY")',
            '    .moveTo(nose_x, -nose_r)',
            '    .lineTo(shoulder_x, -half_head)',
            '    .lineTo(head_x, -half_head)',
            '    .lineTo(head_x, half_head)',
            '    .lineTo(shoulder_x, half_head)',
            '    .lineTo(nose_x, nose_r)',
            '    .threePointArc((-head_x, 0), (nose_x, -nose_r))',
            '    .close().extrude(sheet_t)',
            ')',
            'plate = plate.edges("|Z and >X").fillet(head_corner_r)',
        ])

    elif topology == 'cross_carrier':
        params.update(
            carrier_span=length,
            rail_width=length * rng.uniform(0.275, 0.445),
            wing_span=length * rng.uniform(0.63, 1.04),
            wing_width=length * rng.uniform(0.225, 0.505),
            sheet_t=thickness,
            root_r=length * rng.uniform(0.016, 0.035),
        )
        span = 'carrier_span'
        lines.extend([
            'rail = cq.Workplane("XY").rect(carrier_span, rail_width).extrude(sheet_t)',
            'wings = cq.Workplane("XY").rect(wing_width, wing_span).extrude(sheet_t)',
            'plate = rail.union(wings)',
            'plate = plate.edges("|Z").fillet(root_r)',
        ])

    elif topology == 'open_fork':
        params.update(
            fork_span=length,
            fork_depth=length * rng.uniform(0.49, 0.79),
            crossbar_width=length * rng.uniform(0.275, 0.365),
            tine_width=length * rng.uniform(0.135, 0.205),
            sheet_t=thickness,
            fork_corner_r=length * rng.uniform(0.022, 0.043),
        )
        span = 'fork_span'
        lines.extend([
            'outer_x = fork_span / 2',
            'inner_x = outer_x - tine_width',
            'bar_y = crossbar_width / 2',
            'tip_y = fork_depth - bar_y',
            'outline = [',
            '    (-outer_x, -bar_y), (outer_x, -bar_y),',
            '    (outer_x, tip_y), (inner_x, tip_y),',
            '    (inner_x, bar_y), (-inner_x, bar_y),',
            '    (-inner_x, tip_y), (-outer_x, tip_y),',
            ']',
            'plate = cq.Workplane("XY").polyline(outline).close().extrude(sheet_t)',
            'plate = plate.edges("|Z").fillet(fork_corner_r)',
        ])

    elif topology == 'tee_hanger':
        params.update(
            header_length=length,
            header_width=length * rng.uniform(0.275, 0.385),
            hanger_height=length * rng.uniform(0.575, 0.97),
            stem_width=length * rng.uniform(0.235, 0.425),
            sheet_t=thickness,
            junction_r=length * rng.uniform(0.019, 0.039),
        )
        span = 'header_length'
        lines.extend([
            'header = cq.Workplane("XY").rect(header_length, header_width).extrude(sheet_t)',
            'stem_r = stem_width / 2',
            'stem_y = header_width / 2 - hanger_height + stem_r',
            'stem = (',
            '    cq.Workplane("XY")',
            '    .moveTo(-stem_r, 0)',
            '    .lineTo(-stem_r, stem_y)',
            '    .threePointArc((0, stem_y - stem_r), (stem_r, stem_y))',
            '    .lineTo(stem_r, 0)',
            '    .close().extrude(sheet_t)',
            ')',
            'plate = header.union(stem)',
            'plate = plate.edges("|Z").fillet(junction_r)',
        ])

    elif topology == 'annular_flange':
        params.update(
            flange_d=length,
            sheet_t=thickness,
        )
        span = 'flange_d'
        lines.extend([
            'flange_r = flange_d / 2',
            'plate = cq.Workplane("XY").circle(flange_r).extrude(sheet_t)',
        ])

    else:
        params.update(
            bridge_length=length,
            end_width=length * rng.uniform(0.58, 1.02),
            waist_width=length * rng.uniform(0.275, 0.415),
            end_land=length * rng.uniform(0.105, 0.225),
            transition=length * rng.uniform(0.065, 0.145),
            sheet_t=thickness,
            shoulder_r=length * rng.uniform(0.013, 0.026),
        )
        span = 'bridge_length'
        lines.extend([
            'end_x = bridge_length / 2',
            'land_x = end_x - end_land',
            'neck_x = land_x - transition',
            'end_y = end_width / 2',
            'neck_y = waist_width / 2',
            'outline = [',
            '    (-end_x, -end_y), (-land_x, -end_y),',
            '    (-neck_x, -neck_y), (neck_x, -neck_y),',
            '    (land_x, -end_y), (end_x, -end_y),',
            '    (end_x, end_y), (land_x, end_y),',
            '    (neck_x, neck_y), (-neck_x, neck_y),',
            '    (-land_x, end_y), (-end_x, end_y),',
            ']',
            'plate = cq.Workplane("XY").polyline(outline).close().extrude(sheet_t)',
            'plate = plate.edges("|Z").fillet(shoulder_r)',
        ])

    architecture = rng.choice(GRAMMAR_META['layers']['L2_architecture'])
    mounting = rng.choice(('bolt_array', 'counterbored_array', 'adjustment_slots'))
    treatment = rng.choices(
        ('rounded_rim', 'broken_rim', 'plain_rim'),
        weights=(4, 4, 2),
    )[0]
    features.append(mounting)

    if treatment == 'rounded_rim':
        params['rim_r'] = thickness * rng.uniform(0.12, 0.20)
        lines.extend([
            '',
            'plate = plate.faces(">Z").edges().fillet(rim_r)',
        ])
    elif treatment == 'broken_rim':
        params['edge_break'] = thickness * rng.uniform(0.12, 0.20)
        lines.extend([
            '',
            'plate = plate.faces(">Z").edges().chamfer(edge_break)',
        ])

    if architecture == 'bearing_register':
        if circular:
            register_d = length * rng.uniform(0.49, 0.625)
            shaft_d = register_d * rng.uniform(0.55, 0.765)
        else:
            register_d = length * rng.uniform(0.195, 0.235)
            shaft_d = register_d * rng.uniform(0.46, 0.68)
        params.update(
            register_d=register_d,
            register_height=length * rng.uniform(0.027, 0.069),
            shaft_d=shaft_d,
        )
        lines.extend([
            '',
            'register_overlap = sheet_t / 4',
            'register = (',
            '    cq.Workplane("XY", origin=(0, 0, sheet_t - register_overlap))',
            '    .circle(register_d / 2)',
            '    .extrude(register_height + register_overlap)',
            ')',
            'plate = plate.union(register)',
            'plate = plate.faces(">Z").workplane().hole(shaft_d)',
            'register_break = 0.12 * sheet_t',
            'plate = plate.faces(">Z").edges().chamfer(register_break)',
        ])
        if rng.random() < 0.72:
            features.append('oil_ports')
            params['port_d'] = (register_d - shaft_d) * rng.uniform(0.15, 0.21)
            port_count = rng.choice((4, 6)) if circular else 2
            lines.extend([
                '',
                'port_radius = (register_d + shaft_d) / 4',
                'plate = (',
                '    plate.faces(">Z").workplane()',
                f'    .polarArray(port_radius, 90, 360, {port_count})',
                '    .hole(port_d)',
                ')',
            ])

    elif architecture == 'twin_web_windows':
        if circular:
            params.update(
                window_length=length * rng.uniform(0.415, 0.515),
                window_width=length * rng.uniform(0.145, 0.205),
                pilot_d=length * rng.uniform(0.085, 0.125),
            )
        else:
            params.update(
                window_length=length * rng.uniform(0.155, 0.215),
                window_width=length * rng.uniform(0.075, 0.115),
                pilot_d=length * rng.uniform(0.042, 0.067),
            )
        lines.extend([
            '',
            'web_width = pilot_d + 0.8 * sheet_t',
            'window_pitch = web_width + window_width',
            'windows = (',
            '    cq.Workplane("XY", origin=(0, 0, -sheet_t / 4))',
        ])
        if upright:
            lines.extend([
                '    .rarray(window_length, window_pitch, 1, 2)',
                '    .slot2D(window_length, window_width)',
            ])
        else:
            lines.extend([
                '    .rarray(window_pitch, window_length, 2, 1)',
                '    .slot2D(window_length, window_width, angle=90)',
            ])
        lines.extend([
            '    .extrude(1.5 * sheet_t)',
            ')',
            'plate = plate.cut(windows)',
            'plate = plate.faces(">Z").workplane().hole(pilot_d)',
        ])

    else:
        if circular:
            params.update(
                stop_width=length * rng.uniform(0.18, 0.285),
                stop_height=length * rng.uniform(0.038, 0.075),
                access_length=length * rng.uniform(0.33, 0.425),
                access_width=length * rng.uniform(0.18, 0.275),
            )
        else:
            params.update(
                stop_width=length * rng.uniform(0.105, 0.185),
                stop_height=length * rng.uniform(0.036, 0.075),
                access_length=length * rng.uniform(0.225, 0.305),
                access_width=length * rng.uniform(0.095, 0.175),
            )
        lines.extend([
            '',
            'stop_overlap = sheet_t / 4',
            'stop_pitch = access_length + 2 * sheet_t',
            'stop_r = 0.2 * sheet_t',
            'stops = (',
            '    cq.Workplane("XY", origin=(0, 0, sheet_t - stop_overlap))',
        ])
        if upright:
            lines.extend([
                '    .rarray(stop_width, stop_pitch, 1, 2)',
                '    .rect(stop_width, sheet_t)',
                '    .extrude(stop_height + stop_overlap)',
                '    .edges("|Y and >Z").fillet(stop_r)',
            ])
        else:
            lines.extend([
                '    .rarray(stop_pitch, stop_width, 2, 1)',
                '    .rect(sheet_t, stop_width)',
                '    .extrude(stop_height + stop_overlap)',
                '    .edges("|X and >Z").fillet(stop_r)',
            ])
        lines.extend([
            ')',
            'plate = plate.union(stops)',
            'access = (',
            '    cq.Workplane("XY", origin=(0, 0, -sheet_t / 4))',
        ])
        if upright:
            lines.append('    .slot2D(access_length, access_width, angle=90)')
        else:
            lines.append('    .slot2D(access_length, access_width)')
        lines.extend([
            '    .extrude(1.5 * sheet_t)',
            ')',
            'plate = plate.cut(access)',
        ])

    if circular:
        bolt_count = rng.choice((6, 8, 10))
        features.append(f'{bolt_count}_bolt_circle')
        params['bolt_d'] = length * rng.uniform(0.039, 0.056)
        lines.extend([
            '',
            'bolt_radius = 0.405 * flange_d',
        ])
        pattern = f'.polarArray(bolt_radius, 0, 360, {bolt_count})'
    else:
        params['bolt_d'] = length * rng.uniform(0.034, 0.048)
        lines.extend([
            '',
            f'bolt_pitch = 0.72 * {span}',
        ])
        if topology == 'round_end_link':
            lines.append('row_pitch = 0.37 * link_width')
        elif upright:
            lines.append('row_pitch = 0.37 * strap_width')
        elif topology == 'tapered_shield':
            lines.append('row_pitch = 0.76 * nose_r')
        elif topology == 'cross_carrier':
            lines.append('row_pitch = 0.46 * rail_width')
        elif topology == 'open_fork':
            lines.append('row_pitch = 0.46 * crossbar_width')
        elif topology == 'tee_hanger':
            lines.append('row_pitch = 0.46 * header_width')
        else:
            lines.append('row_pitch = 0.46 * waist_width')
        pattern = '.rarray(row_pitch, bolt_pitch, 2, 2)' if upright else '.rarray(bolt_pitch, row_pitch, 2, 2)'

    if mounting == 'adjustment_slots':
        params['slot_length'] = length * rng.uniform(0.077, 0.108)
        lines.extend([
            'mount_slots = (',
            '    cq.Workplane("XY", origin=(0, 0, -sheet_t / 4))',
            f'    {pattern}',
        ])
        if upright or circular:
            lines.append('    .slot2D(slot_length, bolt_d, angle=90)')
        else:
            lines.append('    .slot2D(slot_length, bolt_d)')
        lines.extend([
            '    .extrude(1.5 * sheet_t)',
            ')',
            'plate = plate.cut(mount_slots)',
        ])
    else:
        lines.extend([
            'drill_plane = cq.Workplane("XY", origin=(0, 0, sheet_t))',
            'plate = (',
            '    plate.copyWorkplane(drill_plane)',
            f'    {pattern}',
        ])
        if mounting == 'counterbored_array':
            params.update(
                counterbore_d=params['bolt_d'] * rng.uniform(1.43, 1.65),
                counterbore_depth=thickness * rng.uniform(0.31, 0.51),
            )
            lines.append('    .cboreHole(bolt_d, counterbore_d, counterbore_depth)')
        else:
            lines.append('    .hole(bolt_d)')
        lines.append(')')

    if circular:
        if rng.random() < 0.74:
            features.append('rim_ports')
            params['rim_port_d'] = length * rng.uniform(0.027, 0.044)
            lines.extend([
                '',
                'plate = (',
                '    plate.faces("<Z").workplane()',
                f'    .polarArray(bolt_radius, 180 / {bolt_count}, 360, {bolt_count})',
                '    .hole(rim_port_d)',
                ')',
            ])
    elif rng.random() < 0.68:
        features.append('dowel_pair')
        params['dowel_d'] = length * rng.uniform(0.024, 0.039)
        lines.extend([
            '',
            f'dowel_pitch = 0.55 * {span}',
            'plate = (',
            '    plate.faces("<Z").workplane()',
        ])
        if upright:
            lines.append('    .rarray(dowel_d, dowel_pitch, 1, 2)')
        else:
            lines.append('    .rarray(dowel_pitch, dowel_d, 2, 1)')
        lines.extend([
            '    .hole(dowel_d)',
            ')',
        ])

    if topology == 'cross_carrier':
        features.append('wing_mounts')
        params['wing_hole_d'] = length * rng.uniform(0.036, 0.055)
        lines.extend([
            '',
            'wing_pitch = 0.47 * wing_width',
            'wing_row_pitch = wing_span - 3 * wing_hole_d',
            'plate = (',
            '    plate.faces("<Z").workplane()',
            '    .rarray(wing_pitch, wing_row_pitch, 2, 2)',
            '    .hole(wing_hole_d)',
            ')',
        ])

    elif topology == 'waisted_bridge':
        features.append('end_mounts')
        params['end_hole_d'] = length * rng.uniform(0.035, 0.052)
        lines.extend([
            '',
            'end_pitch = bridge_length - end_land',
            'end_row_pitch = end_width - 3 * end_hole_d',
            'plate = (',
            '    plate.faces("<Z").workplane()',
            '    .rarray(end_pitch, end_row_pitch, 2, 2)',
            '    .hole(end_hole_d)',
            ')',
        ])

    elif topology == 'tapered_shield':
        features.append('head_mounts')
        params['head_hole_d'] = length * rng.uniform(0.038, 0.061)
        lines.extend([
            '',
            'head_hole_x = head_x - head_land / 2',
            'head_hole_y = half_head - 1.5 * head_hole_d',
            'head_points = [(head_hole_x, y) for y in (-head_hole_y, head_hole_y)]',
            'plate = plate.faces("<Z").workplane().pushPoints(head_points).hole(head_hole_d)',
        ])

    elif topology == 'open_fork':
        features.append('fork_mounts')
        params['tine_hole_d'] = length * rng.uniform(0.037, 0.059)
        lines.extend([
            '',
            'tine_x = outer_x - tine_width / 2',
            'tine_y = tip_y - tine_width / 2',
            'tine_points = [(x, tine_y) for x in (-tine_x, tine_x)]',
            'tine_plane = cq.Workplane("XY", origin=(0, 0, sheet_t))',
            'plate = plate.copyWorkplane(tine_plane).pushPoints(tine_points).hole(tine_hole_d)',
        ])

    elif topology == 'tee_hanger':
        features.append('stem_mounts')
        params['stem_bore_d'] = length * rng.uniform(0.085, 0.145)
        lines.extend([
            '',
            'stem_plane = cq.Workplane("XY", origin=(0, 0, sheet_t))',
            'plate = plate.copyWorkplane(stem_plane).center(0, stem_y).hole(stem_bore_d)',
        ])

    lines.extend(['', 'result = plate'])
    assignments = [f'{name} = {_fmt(value)}' for name, value in params.items()]
    code = '\n'.join(['import cadquery as cq', '', *assignments, '', '', *lines]) + '\n'
    branch_tuple = (topology, architecture, tuple(sorted(features)), treatment)
    return code, list(params), {'branch_config': branch_tuple}
