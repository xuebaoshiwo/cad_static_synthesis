import random
from textwrap import dedent


GRAMMAR_META = {
    'grammar_id': 'g09_nat_med_stepped_flange_coupling',
    'family': 'Stepped flange coupling',
    'regime': 'natural',
    'target_tier': None,
    'target_aspect': 'medium',
    'description': 'Motor mounting flanges with stepped pilot registers, machined bearing seats, recessed webs and patterned mounting holes.',
    'layers': {
        'L1_base_topology': [
            'rounded_square',
            'circular_flange',
            'two_bolt_oval',
            'four_arm_cross',
            'triangular_flange',
            'rectangular_foot',
        ],
        'L2_architecture': [
            'stepped_hub',
            'double_register',
            'recessed_carrier',
        ],
        'L3_features': [
            'counterbored_mounts',
            'countersunk_mounts',
            'bearing_seat',
            'shaft_keyway',
            'web_pockets',
            'rear_recess',
        ],
        'L4_edge_treatments': [
            'chamfered_flange',
            'rounded_flange',
            'chamfered_pilot',
            'rounded_pilot',
        ],
    },
}


def _fmt(value):
    return f'{value:.2f}'.rstrip('0').rstrip('.')


def sample_variant(rng: random.Random) -> tuple[str, list[str], dict]:
    layers = GRAMMAR_META['layers']
    base = rng.choice(layers['L1_base_topology'])
    architecture = rng.choice(layers['L2_architecture'])
    mount_style = rng.choices(
        ('clearance', 'counterbored_mounts', 'countersunk_mounts'),
        weights=(3, 5, 2),
    )[0]
    flange_edge = rng.choice(('chamfered_flange', 'rounded_flange'))
    pilot_edge = rng.choice(('chamfered_pilot', 'rounded_pilot'))
    bearing_seat = rng.random() < 0.68
    keyway = rng.random() < 0.43
    web_pockets = (
        base in ('rounded_square', 'circular_flange', 'rectangular_foot')
        and architecture != 'recessed_carrier'
        and rng.random() < 0.72
    )
    rear_recess = architecture != 'double_register' and rng.random() < 0.47

    if base == 'circular_flange':
        bolt_count = rng.choice((4, 6, 8))
    elif base == 'two_bolt_oval':
        bolt_count = 2
    elif base == 'triangular_flange':
        bolt_count = 3
    else:
        bolt_count = 4

    span = rng.uniform(88.0, 158.0)
    dimensions = {}
    constants = {}
    blocks = []

    def dim(name, lower, upper):
        value = round(span * rng.uniform(lower, upper), 2)
        dimensions[name] = value
        return value

    def add(source):
        blocks.append(dedent(source).strip())

    if base == 'rounded_square':
        dimensions['flange_width'] = round(span, 2)
        dim('corner_radius', 0.045, 0.185)
        dim('mount_pitch', 0.635, 0.745)
        pattern = '.rarray(mount_pitch, mount_pitch, 2, 2)'
        add('''
            flange = (cq.Workplane('XY')
                      .rect(flange_width, flange_width)
                      .extrude(flange_t)
                      .edges('|Z').fillet(corner_radius))
        ''')
    elif base == 'circular_flange':
        dimensions['flange_d'] = round(span, 2)
        dim('bolt_circle_d', 0.745, 0.805)
        constants['bolt_count'] = bolt_count
        pattern = '.polarArray(bolt_circle_d / 2, 0, 360, bolt_count)'
        add('''
            flange = (cq.Workplane('XY')
                      .circle(flange_d / 2)
                      .extrude(flange_t))
        ''')
    elif base == 'two_bolt_oval':
        dimensions['flange_length'] = round(span, 2)
        dim('flange_width', 0.445, 0.635)
        dim('mount_pitch', 0.725, 0.805)
        pattern = '.pushPoints([(-mount_pitch / 2, 0), (mount_pitch / 2, 0)])'
        add('''
            flange = (cq.Workplane('XY')
                      .slot2D(flange_length, flange_width)
                      .extrude(flange_t))
        ''')
    elif base == 'four_arm_cross':
        dimensions['arm_span'] = round(span, 2)
        dim('arm_width', 0.265, 0.385)
        dim('mount_pitch', 0.745, 0.805)
        dim('root_radius', 0.018, 0.038)
        pattern = '.polarArray(mount_pitch / 2, 0, 360, 4)'
        add('''
            horizontal = (cq.Workplane('XY')
                          .slot2D(arm_span, arm_width)
                          .extrude(flange_t))
            vertical = (cq.Workplane('XY')
                        .slot2D(arm_span, arm_width, 90)
                        .extrude(flange_t))
            flange = (horizontal.union(vertical)
                      .edges('|Z').fillet(root_radius))
        ''')
    elif base == 'triangular_flange':
        dimensions['blank_d'] = round(span, 2)
        dim('lug_radius', 0.048, 0.085)
        dim('bolt_circle_d', 0.565, 0.625)
        pattern = '.polarArray(bolt_circle_d / 2, 0, 360, 3)'
        add('''
            flange = (cq.Workplane('XY')
                      .polygon(3, blank_d)
                      .extrude(flange_t)
                      .edges('|Z').fillet(lug_radius))
        ''')
    else:
        dimensions['foot_length'] = round(span, 2)
        foot_width = dim('foot_width', 0.475, 0.675)
        dim('end_chamfer', 0.035, 0.082)
        dim('pitch_x', 0.735, 0.805)
        dimensions['pitch_y'] = round(foot_width * rng.uniform(0.55, 0.65), 2)
        pattern = '.rarray(pitch_x, pitch_y, 2, 2)'
        add('''
            flange = (cq.Workplane('XY')
                      .box(foot_length, foot_width, flange_t,
                           centered=(True, True, False))
                      .edges('|Z').chamfer(end_chamfer))
        ''')

    if architecture == 'recessed_carrier':
        flange_t = dim('flange_t', 0.165, 0.255)
    elif architecture == 'double_register':
        flange_t = dim('flange_t', 0.072, 0.142)
    else:
        flange_t = dim('flange_t', 0.075, 0.155)

    if flange_edge == 'chamfered_flange':
        dim('edge_break', 0.005, 0.011)
        add('''
            flange = flange.faces('>Z or <Z').edges().chamfer(edge_break)
        ''')
    else:
        dim('edge_round', 0.006, 0.012)
        add('''
            flange = flange.faces('>Z or <Z').edges().fillet(edge_round)
        ''')

    if base == 'triangular_flange':
        hole_d = dim('mount_d', 0.039, 0.054)
    else:
        hole_d = dim('mount_d', 0.045, 0.067)

    if mount_style == 'counterbored_mounts':
        dimensions['head_d'] = round(hole_d * rng.uniform(1.48, 1.68), 2)
        dimensions['head_depth'] = round(flange_t * rng.uniform(0.24, 0.43), 2)
        hole_call = '.cboreHole(mount_d, head_d, head_depth)'
    elif mount_style == 'countersunk_mounts':
        dimensions['sink_d'] = round(hole_d * rng.uniform(1.55, 1.78), 2)
        constants['sink_angle'] = rng.choice((82, 90))
        hole_call = '.cskHole(mount_d, sink_d, sink_angle)'
    else:
        hole_call = '.hole(mount_d)'

    add(f'''
        flange = (flange.faces('>Z').workplane()
                  {pattern}
                  {hole_call})
    ''')

    if web_pockets:
        if base == 'rounded_square':
            dim('window_pitch', 0.375, 0.405)
            dim('window_length', 0.225, 0.355)
            dim('window_width', 0.078, 0.125)
            dimensions['window_depth'] = round(flange_t * rng.uniform(0.42, 0.72), 2)
            add('''
                window = (cq.Workplane('XY', origin=(0, 0, flange_t))
                          .center(0, window_pitch)
                          .slot2D(window_length, window_width)
                          .extrude(-window_depth))
                for angle in range(0, 360, 90):
                    cutter = window.rotate((0, 0, 0), (0, 0, 1), angle)
                    flange = flange.cut(cutter)
            ''')
        elif base == 'circular_flange':
            dim('pocket_circle_d', 0.755, 0.785)
            if bolt_count == 8:
                dim('pocket_d', 0.078, 0.108)
            elif bolt_count == 6:
                dim('pocket_d', 0.105, 0.155)
            else:
                dim('pocket_d', 0.125, 0.165)
            dimensions['pocket_depth'] = round(flange_t * rng.uniform(0.40, 0.72), 2)
            add('''
                flange = (flange.faces('>Z').workplane()
                          .polarArray(pocket_circle_d / 2, 180 / bolt_count, 360, bolt_count)
                          .circle(pocket_d / 2)
                          .cutBlind(-pocket_depth))
            ''')
        else:
            dim('relief_pitch', 0.585, 0.625)
            dim('relief_d', 0.085, 0.115)
            dimensions['relief_depth'] = round(flange_t * rng.uniform(0.38, 0.68), 2)
            add('''
                relief_centers = [(-relief_pitch / 2, 0), (relief_pitch / 2, 0)]
                flange = (flange.faces('>Z').workplane()
                          .pushPoints(relief_centers)
                          .circle(relief_d / 2)
                          .cutBlind(-relief_depth))
            ''')

    if base == 'four_arm_cross':
        pilot_d = dim('pilot_d', 0.215, 0.285)
        register_range = (0.315, 0.345)
        well_range = (0.315, 0.345)
    elif base == 'triangular_flange':
        pilot_d = dim('pilot_d', 0.245, 0.335)
        register_range = (0.365, 0.415)
        well_range = (0.375, 0.425)
    elif base == 'two_bolt_oval':
        pilot_d = dim('pilot_d', 0.235, 0.335)
        register_range = (0.365, 0.405)
        well_range = (0.365, 0.405)
    elif base == 'rectangular_foot':
        pilot_d = dim('pilot_d', 0.255, 0.355)
        register_range = (0.385, 0.425)
        well_range = (0.385, 0.435)
    elif base == 'rounded_square':
        pilot_d = dim('pilot_d', 0.315, 0.475)
        register_range = (0.515, 0.585)
        well_range = (0.615, 0.795)
    else:
        pilot_d = dim('pilot_d', 0.285, 0.445)
        register_range = (0.485, 0.555)
        well_range = (0.515, 0.585)

    if architecture == 'stepped_hub':
        dim('shoulder_d', *register_range)
        dim('shoulder_h', 0.035, 0.095)
        pilot_h = dim('pilot_h', 0.065, 0.180)
        add('''
            shoulder_top = flange_t + shoulder_h
            shoulder = (cq.Workplane('XY', origin=(0, 0, 0.75 * flange_t))
                        .circle(shoulder_d / 2)
                        .extrude(shoulder_h + 0.25 * flange_t))
            body = flange.union(shoulder)
            pilot = (cq.Workplane('XY', origin=(0, 0, shoulder_top - shoulder_h / 3))
                     .circle(pilot_d / 2)
                     .extrude(pilot_h + shoulder_h / 3))
        ''')
    elif architecture == 'double_register':
        dim('rear_register_d', *register_range)
        dim('rear_register_h', 0.055, 0.135)
        pilot_h = dim('pilot_h', 0.065, 0.160)
        dim('rear_break', 0.005, 0.010)
        add('''
            overlap = flange_t / 4
            rear_register = (cq.Workplane('XY', origin=(0, 0, -rear_register_h))
                             .circle(rear_register_d / 2)
                             .extrude(rear_register_h + overlap)
                             .edges('<Z').chamfer(rear_break))
            body = flange.union(rear_register)
            pilot = (cq.Workplane('XY', origin=(0, 0, flange_t - overlap))
                     .circle(pilot_d / 2)
                     .extrude(pilot_h + overlap))
        ''')
    else:
        dim('well_d', *well_range)
        dimensions['well_depth'] = round(flange_t * rng.uniform(0.47, 0.74), 2)
        pilot_h = dim('pilot_h', 0.038, 0.140)
        add('''
            floor_z = flange_t - well_depth
            pilot_top = flange_t + pilot_h
            body = (flange.faces('>Z').workplane()
                    .circle(well_d / 2)
                    .cutBlind(-well_depth))
            pilot = (cq.Workplane('XY', origin=(0, 0, 0.75 * floor_z))
                     .circle(pilot_d / 2)
                     .extrude(pilot_top - 0.75 * floor_z))
        ''')

    if pilot_edge == 'chamfered_pilot':
        dim('pilot_break', 0.004, 0.008)
        add('''
            pilot = pilot.edges('>Z').chamfer(pilot_break)
            body = body.union(pilot)
        ''')
    else:
        dim('pilot_round', 0.004, 0.008)
        add('''
            pilot = pilot.edges('>Z').fillet(pilot_round)
            body = body.union(pilot)
        ''')

    bore_d = round(pilot_d * rng.uniform(0.31, 0.535), 2)
    dimensions['shaft_d'] = bore_d

    if bearing_seat:
        dimensions['seat_d'] = round(pilot_d * rng.uniform(0.685, 0.765), 2)
        dimensions['seat_depth'] = round(pilot_h * rng.uniform(0.45, 0.82), 2)
        add('''
            body = (body.faces('>Z').workplane()
                    .cboreHole(shaft_d, seat_d, seat_depth))
        ''')
    else:
        add('''
            body = body.faces('>Z').workplane().hole(shaft_d)
        ''')

    if rear_recess:
        dimensions['recess_d'] = round(pilot_d * rng.uniform(0.74, 0.94), 2)
        if architecture == 'recessed_carrier':
            remaining = flange_t - dimensions['well_depth']
            dimensions['recess_depth'] = round(remaining * rng.uniform(0.28, 0.52), 2)
        else:
            dimensions['recess_depth'] = round(flange_t * rng.uniform(0.22, 0.50), 2)
        add('''
            body = (body.faces('<Z').workplane()
                    .circle(recess_d / 2)
                    .cutBlind(-recess_depth))
        ''')

    if keyway:
        dimensions['key_width'] = round(bore_d * rng.uniform(0.205, 0.285), 2)
        dimensions['key_depth'] = round(bore_d * rng.uniform(0.080, 0.115), 2)
        if architecture == 'double_register':
            add('''
                key_start = -rear_register_h - flange_t / 5
                key_end = flange_t + pilot_h + flange_t / 5
            ''')
        elif architecture == 'stepped_hub':
            add('''
                key_start = -flange_t / 5
                key_end = shoulder_top + pilot_h + flange_t / 5
            ''')
        else:
            add('''
                key_start = -flange_t / 5
                key_end = pilot_top + flange_t / 5
            ''')
        add('''
            key_reach = shaft_d / 2 + key_depth
            key_cutter = (cq.Workplane('XY', origin=(0, 0, key_start))
                          .center(0, key_reach / 2)
                          .rect(key_width, key_reach)
                          .extrude(key_end - key_start))
            result = body.cut(key_cutter)
        ''')
    else:
        add('''
            result = body
        ''')

    assignments = [
        f'{name} = {_fmt(value)}' for name, value in dimensions.items()
    ]
    assignments.extend(f'{name} = {value}' for name, value in constants.items())
    code = '\n\n'.join([
        'import cadquery as cq',
        '\n'.join(assignments),
        *blocks,
    ]) + '\n'

    features = []
    if mount_style != 'clearance':
        features.append(mount_style)
    if bearing_seat:
        features.append('bearing_seat')
    if keyway:
        features.append('shaft_keyway')
    if web_pockets:
        features.append('web_pockets')
    if rear_recess:
        features.append('rear_recess')

    branch_config = (
        base,
        architecture,
        bolt_count,
        tuple(sorted(features)),
        (flange_edge, pilot_edge),
    )
    return code, list(dimensions), {'branch_config': branch_config}
