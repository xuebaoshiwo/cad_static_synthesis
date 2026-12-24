import random


GEN_META = {
    "name": "m20_automotive_mold_1",
    "seed_group": "hard_tier",
    "target_tier": "06_multiview_sculpt",
    "seed_family": "automotive-mold-1",
}


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    def uniform(low, high):
        return round(rng.uniform(low, high), 4)

    case_width = uniform(176.0, 204.0)
    case_length = uniform(0.495 * case_width, 0.545 * case_width)
    base_depth = uniform(0.445 * case_width, 0.515 * case_width)
    stem_radius = uniform(0.162 * case_length, 0.169 * case_length)
    seat_depth = uniform(0.48 * stem_radius, 0.59 * stem_radius)

    linear = {
        'case_width': case_width,
        'case_length': case_length,
        'base_depth': base_depth,
        'heel_length': uniform(0.215 * case_length, 0.285 * case_length),
        'shoulder_radius': uniform(0.059 * case_length, 0.078 * case_length),
        'edge_radius': uniform(0.017 * case_length, 0.026 * case_length),
        'flange_width': uniform(0.048 * case_length, 0.073 * case_length),
        'flange_depth': uniform(0.061 * case_length, 0.089 * case_length),
        'seat_spacing': uniform(0.397 * case_width, 0.435 * case_width),
        'seat_depth': seat_depth,
        'web_recess': uniform(0.29 * seat_depth, 0.43 * seat_depth),
        'stem_radius': stem_radius,
        'pin_radius': uniform(0.245 * stem_radius, 0.305 * stem_radius),
        'pocket_round': uniform(0.535 * stem_radius, 0.575 * stem_radius),
        'ring_width': uniform(0.165 * stem_radius, 0.205 * stem_radius),
        'web_gap': uniform(0.105 * stem_radius, 0.155 * stem_radius),
        'left_spring': uniform(0.34 * stem_radius, 0.47 * stem_radius),
        'right_spring': uniform(0.49 * stem_radius, 0.64 * stem_radius),
        'crown_radius': uniform(1.85 * stem_radius, 2.05 * stem_radius),
    }
    controls = {
        'ramp_angle': uniform(21.0, 29.0),
        'web_draft': uniform(0.8, 1.6),
        'left_cap_angle': uniform(33.0, 39.0),
        'right_cap_angle': uniform(39.5, 44.0),
        'crown_stations': rng.randint(6, 10),
        'seat_skew': uniform(-2.5, 2.5),
    }
    assignments = '\n'.join(
        f'{name} = {value!r}' for name, value in {**linear, **controls}.items()
    )
    code = 'import cadquery as cq\nimport math\n\n' + assignments + '\n' + r'''

half_width = case_width / 2
nose_y = -case_length * 0.485
rear_y = nose_y + case_length
heel_y = rear_y - heel_length
ramp_slope = math.tan(math.radians(ramp_angle))
nose_z = -base_depth + (heel_y - nose_y) * ramp_slope
stock_extension = edge_radius * 2
stock_z = -base_depth - stock_extension
stock_heel_y = heel_y + stock_extension / ramp_slope
floor_z = -seat_depth
web_height = seat_depth - web_recess
seat_offset = seat_spacing / 2
ring_inner = stem_radius * 1.145
ring_outer = ring_inner + ring_width
web_clearance = stem_radius * 1.465
pin_clearance = stem_radius * 0.485
web_round = stem_radius * 0.425
web_inset = pocket_round - web_round
crown_rise = crown_radius * 0.88
join_depth = seat_depth * 0.06
selection_tol = edge_radius * 0.001


def cylinder(x, y, z, radius, height, draft=0):
    return (cq.Workplane('XY', origin=(x, y, z))
            .circle(radius).extrude(height, taper=draft))


def form_casting():
    profile = [(nose_y, 0), (rear_y, 0), (rear_y, stock_z),
               (stock_heel_y, stock_z), (nose_y, nose_z)]
    stock = (cq.Workplane('YZ', origin=(-half_width, 0, 0))
             .polyline(profile).close().extrude(case_width))
    stock = stock.edges('|Y and >Z').fillet(shoulder_radius)
    rounds = []
    for edge in stock.val().Edges():
        bounds = edge.BoundingBox()
        front = (abs(bounds.ymin - nose_y) < selection_tol and
                 abs(bounds.ymax - nose_y) < selection_tol)
        ramp_side = (edge.geomType() == 'LINE' and
                     bounds.xlen < selection_tol and
                     bounds.ylen > selection_tol and
                     bounds.zlen > selection_tol and
                     abs(abs(edge.Center().x) - half_width) < selection_tol)
        if front or ramp_side:
            rounds.append(edge)
    stock = stock.newObject(rounds).fillet(edge_radius)
    trim = (cq.Workplane('XY', origin=(0, (nose_y + rear_y) / 2, stock_z - edge_radius))
            .box(case_width + flange_width * 4, case_length + edge_radius * 4,
                 stock_extension + edge_radius, centered=(True, True, False)))
    stock = stock.cut(trim)
    flange_overlap = edge_radius * 0.35
    flange_centers = [(sign * (half_width + (flange_width - flange_overlap) / 2), 0)
                      for sign in (-1, 1)]
    flanges = (cq.Workplane('XY', origin=(0, rear_y - flange_depth / 2, -base_depth))
               .pushPoints(flange_centers)
               .rect(flange_width + flange_overlap, flange_depth)
               .extrude(base_depth))
    return stock.union(flanges)


def rounded_plan(points, radius, z):
    core = (cq.Workplane('XY', origin=(0, 0, z))
            .polyline(points).close().val())
    return core.offset2D(radius, kind='arc')[0]


def prism(wire, height, draft=0):
    return cq.Workplane('XY').add(wire).toPending().extrude(height, taper=draft)


def seat_layout(center, sense):
    angle = math.radians(seat_skew * sense)
    cosine = math.cos(angle)
    sine = math.sin(angle)

    def transform(u, v):
        return (center + sense * stem_radius * (u * cosine - v * sine),
                sense * stem_radius * (u * sine + v * cosine))

    outer_pin = transform(-1.25, 1.78)
    inner_pin = transform(1.24, 1.30)
    tip_pin = transform(0, -1.84)
    outline = [outer_pin, transform(-1.24, -0.25), tip_pin,
               transform(1.12, -0.55), inner_pin]
    return outline, [outer_pin, inner_pin, tip_pin]


def form_web(center, outline, pins):
    web_wire = rounded_plan(outline, pocket_round - web_inset, floor_z - join_depth)
    height = web_height + join_depth
    web = prism(web_wire, height, web_draft)
    tool_z = floor_z - join_depth * 2
    tool_height = height + join_depth * 2
    central_tool = cylinder(center, 0, tool_z, web_clearance, tool_height, -web_draft)
    web = web.cut(central_tool)
    for px, py in pins:
        relief = cylinder(px, py, tool_z, pin_clearance, tool_height, -web_draft)
        web = web.cut(relief)
    dx = pins[0][0] - center
    dy = pins[0][1]
    gap_length = math.hypot(dx, dy)
    gap_angle = math.degrees(math.atan2(dy, dx))
    gap = (cq.Workplane('XY', origin=(0, 0, tool_z))
           .rect(gap_length, web_gap).extrude(tool_height)
           .rotate((0, 0, 0), (0, 0, 1), gap_angle)
           .translate((center + dx / 2, dy / 2, 0)))
    return web.cut(gap)


def form_ring(center):
    bottom = floor_z - join_depth
    outer = cylinder(center, 0, bottom, ring_outer, web_height + join_depth, web_draft)
    inner = cylinder(center, 0, bottom - join_depth, ring_inner,
                     web_height + join_depth * 3, -web_draft)
    return outer.cut(inner)


def form_crown(center, spring, sense, cap_angle):
    top = spring + crown_rise
    blank = cylinder(center, 0, floor_z - join_depth, stem_radius,
                     top - floor_z + join_depth)
    profiles = []
    crown_allowance = stem_radius * 0.065
    for index in range(crown_stations + 1):
        fraction = index / crown_stations
        rise = crown_rise * fraction
        shift = crown_radius - math.sqrt(crown_radius ** 2 - rise ** 2)
        profile = (cq.Workplane('XY', origin=(center - sense * shift, 0, spring + rise))
                   .circle(stem_radius + crown_allowance).val())
        profiles.append(profile)
    curved = cq.Workplane('XY').newObject(profiles).toPending().loft(ruled=False)
    lower = cylinder(center, 0, floor_z - join_depth * 2,
                     stem_radius + crown_allowance,
                     spring - floor_z + join_depth * 2)
    envelope = lower.union(curved)
    boss = blank.intersect(envelope)
    slope = sense * math.tan(math.radians(cap_angle))
    cap_z = spring + stem_radius * 0.82
    cap_plane = cq.Plane(origin=(center, 0, cap_z),
                         xDir=(1, 0, slope), normal=(-slope, 0, 1))
    span = crown_radius * 5
    cap_tool = cq.Workplane(cap_plane).rect(span, span).extrude(span)
    return boss.cut(cap_tool)


def machine_seat(casting, center, sense, spring, cap_angle):
    outline, pins = seat_layout(center, sense)
    pocket_wire = rounded_plan(outline, pocket_round, floor_z)
    pocket = prism(pocket_wire, seat_depth + join_depth)
    casting = casting.cut(pocket)
    web = form_web(center, outline, pins)
    ring = form_ring(center)
    pin_group = (cq.Workplane('XY', origin=(0, 0, floor_z - join_depth))
                 .pushPoints(pins).circle(pin_radius).extrude(seat_depth + join_depth))
    crown = form_crown(center, spring, sense, cap_angle)
    casting = casting.union(web)
    casting = casting.union(ring)
    casting = casting.union(pin_group)
    return casting.union(crown)


casting = form_casting()
seat_specs = [(-seat_offset, 1, left_spring, left_cap_angle),
              (seat_offset, -1, right_spring, right_cap_angle)]
for center, sense, spring, cap_angle in seat_specs:
    casting = machine_seat(casting, center, sense, spring, cap_angle)
result = casting.clean()
'''
    linear_param_names = list(linear)
    return code, linear_param_names
