import random


GEN_META = {
    "name": "m13_core_xy_3d_printer_7",
    "seed_group": "hard_tier",
    "target_tier": "01_oblique_multi_axis",
    "seed_family": "core-xy-3d-printer-7",
}


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    def draw(low, high):
        return round(rng.uniform(low, high), 5)

    h = draw(48.0, 63.0)
    length = draw(2.18, 2.43) * h
    pilot = draw(0.122, 0.148) * h
    seat_depth = draw(0.082, 0.116) * h
    tab_reach = draw(1.035, 1.205) * h
    tab_height = draw(0.435, 0.505) * h
    roof_angle = draw(11.0, 15.5)
    dimensions = {
        'length': length,
        'half_width': h,
        'stock_bevel': draw(0.115, 0.148) * h,
        'channel_depth': draw(0.405, 0.495) * h,
        'bolt_pitch': draw(0.724, 0.752) * h,
        'pilot_diameter': pilot,
        'entry_diameter': pilot * draw(1.16, 1.28),
        'seat_radius': draw(0.586, 0.648) * h,
        'seat_span': draw(0.098, 0.148) * h,
        'seat_depth': seat_depth,
        'side_inset': seat_depth + pilot * draw(0.64, 0.86),
        'side_depth': draw(0.232, 0.302) * h,
        'side_pitch': draw(0.385, 0.445) * h,
        'cross_axis_x': draw(0.349, 0.399) * length,
        'cross_axis_z': draw(0.042, 0.125) * h,
        'cross_bore_diameter': draw(0.101, 0.125) * h,
        'crest_radius': draw(0.765, 0.905) * h,
        'crest_rise': draw(0.138, 0.187) * h,
        'crest_width': draw(0.170, 0.225) * h,
        'tab_reach': tab_reach,
        'tab_height': tab_height,
        'tab_round': draw(0.139, 0.175) * h,
        'tab_break': draw(0.017, 0.026) * h,
    }
    linear_param_names = list(dimensions)
    assignments = [f'{name} = {value:.5f}' for name, value in dimensions.items()]
    assignments.append(f'roof_angle = {roof_angle:.5f}')
    assignments.append(f'side_hole_count = {rng.choice((2, 3))}')
    code = 'import cadquery as cq\nimport math\n\n' + '\n'.join(assignments) + '\n\n'
    code += '''h = half_width
root_two = math.sqrt(2)
pad_offset = h * 0.8283
short_stop = length * 0.625
crest_center = length * 0.694
crest_start = crest_center - crest_width / 2
crest_finish = crest_center + crest_width / 2
crest_y = h / 7
crest_chord = math.sqrt(crest_rise * (2 * crest_radius - crest_rise))
cross_steps = (-h, -h * 0.20, h * 0.743, h)
cross_diameters = (cross_bore_diameter * 3, cross_bore_diameter, cross_bore_diameter * 2.5)
wall_radii = tuple(h * ratio for ratio in (0.22857, 0.37143, 0.42857, 0.51429, 0.57143, 0.65714, 0.71429, 0.80000, 0.85714, 0.94286))
wall_slopes = (1, 1, 0.751, 0.751, 0.48, 0.48, 0.221, 0.221)
core_offset = h * 0.18182
core_tip_radius = h * 0.08571
rib_tip = h * 0.57143
tab_left = length * 0.4875
tab_notch = length * 0.625
tab_right = length * 0.8375
tab_end = h + tab_reach
tab_return = h + tab_reach * 0.55
tab_bottom = -h * 0.62857
tab_top = tab_bottom + tab_height
roof_slope = math.tan(math.radians(roof_angle))
edge_tolerance = h * 0.000001


def profile(commands, depth):
    wire = cq.Workplane('YZ').moveTo(*commands[0])
    for command in commands[1:]:
        if len(command) == 2:
            wire = wire.lineTo(*command)
        else:
            wire = wire.threePointArc(command[:2], command[2:])
    return wire.close().extrude(depth)


def drill(part, point, normal, diameter, depth, mouth=None):
    along = (0, 1, 0) if normal[0] else (1, 0, 0)
    plane = cq.Plane(origin=point, xDir=along, normal=normal)
    work = part.copyWorkplane(cq.Workplane(plane))
    if mouth is None:
        return work.hole(diameter, depth)
    return work.cskHole(diameter, mouth, 90, depth)


def cylinder(point, direction, diameter, depth):
    return cq.Solid.makeCylinder(diameter / 2, depth, cq.Vector(*point), cq.Vector(*direction))


def wall(radius, slope, stop):
    angle = math.atan(slope)
    y = radius * math.sin(angle)
    z = -radius * math.cos(angle)
    end_z = z + slope * (stop - y)
    return (stop, end_z), (y, z), (z, y), (end_z, stop)


def channel_strip(index, limit):
    a, b, c, d = wall(wall_radii[index], wall_slopes[index - 1], limit)
    e, f, g, k = wall(wall_radii[index + 1], wall_slopes[index], limit)
    inner_mid = wall_radii[index] / root_two
    outer_mid = wall_radii[index + 1] / root_two
    return profile([a, b, (-inner_mid, -inner_mid, *c), d, k, g, (-outer_mid, -outer_mid, *f), e], channel_depth)


def roof(y):
    return tab_top - (y - h) * roof_slope


def near(a, b):
    return abs(a - b) < edge_tolerance


body = (cq.Workplane('YZ')
        .rect(2 * h, 2 * h)
        .extrude(length)
        .edges('|X').chamfer(stock_bevel))

for index in (2, 4):
    body = body.cut(channel_strip(index, h))

a, b, c, d = wall(wall_radii[1], wall_slopes[0], h)
arc_mid = wall_radii[1] / root_two
core_radius = wall_radii[0]
alpha = math.acos((core_radius - core_tip_radius) / (root_two * core_offset)) - math.pi / 4
p = (-core_radius * math.sin(alpha), core_radius * math.cos(alpha))
q = (core_offset - core_tip_radius * math.sin(alpha), core_offset + core_tip_radius * math.cos(alpha))
tip_mid = core_offset + core_tip_radius / root_two
base_mid = -core_radius / root_two
core = profile([p, q, (tip_mid, tip_mid, *q[::-1]), p[::-1], (base_mid, base_mid, *p)], channel_depth)
pad_mid = pad_offset - (h - pad_offset) / root_two
pad = profile([(h, pad_offset), (pad_mid, pad_mid, pad_offset, h), (h, h)], channel_depth)
inner_pocket = profile([a, b, (-arc_mid, -arc_mid, *c), d, (h, h)], channel_depth)
body = body.cut(inner_pocket.cut(core).cut(pad))

a, b, c, d = wall(wall_radii[6], wall_slopes[5], h)
arc_mid = wall_radii[6] / root_two
outer_radius = wall_radii[-1]
outer_mid = outer_radius / root_two
outer_pocket = profile([a, b, (-arc_mid, -arc_mid, *c), d, (-outer_radius, h), (-outer_radius, 0), (-outer_mid, -outer_mid, 0, -outer_radius), (h, -outer_radius)], channel_depth)
body = body.cut(outer_pocket.cut(channel_strip(7, rib_tip)))

relief_points = [(-pad_offset, -h), (-h * 0.75121, -h * 0.98171), (-h * 0.69053, -h * 0.93071), (-h * 0.59024, -h * 0.86558), (-h * 0.47174, -h * 0.88174), (-h * 0.24317, -h * 0.96998), (0, -h)]
for transpose in (False, True):
    points = [point[::-1] for point in relief_points] if transpose else relief_points
    a, b, c, d, e, f, g = points
    relief = profile([a, (*b, *c), (*d, *e), (*f, *g)], channel_depth)
    body = body.cut(relief)

for sign in (-1, 1):
    body = drill(body, (0, sign * pad_offset, sign * pad_offset), (-1, 0, 0), pilot_diameter, channel_depth)

seat = (cq.Workplane('YZ', origin=(length, 0, -seat_span / 2))
        .slot2D(2 * seat_radius + seat_span, 2 * seat_radius, 90)
        .extrude(-seat_depth))
body = body.cut(seat)

bolt_stops = ((-1, -1, short_stop), (-1, 1, channel_depth), (1, -1, channel_depth), (1, 1, crest_finish))
for sy, sz, stop in bolt_stops:
    body = drill(body, (length, sy * bolt_pitch, sz * bolt_pitch), (1, 0, 0), pilot_diameter, length - stop, entry_diameter)

body = body.cut(cylinder((short_stop, bolt_pitch, bolt_pitch), (1, 0, 0), pilot_diameter, crest_start - short_stop))

side_x = length - side_inset
for side in (-1, 1):
    for index in range(side_hole_count):
        offset = side_pitch * (2 * index / (side_hole_count - 1) - 1)
        body = drill(body, (side_x, offset, side * h), (0, 0, side), pilot_diameter, side_depth)
        body = drill(body, (side_x, side * h, offset), (0, side, 0), pilot_diameter, side_depth)

for diameter, y_start, y_finish in zip(cross_diameters, cross_steps, cross_steps[1:]):
    bore = cylinder((cross_axis_x, y_start, cross_axis_z), (0, 1, 0), diameter, y_finish - y_start)
    body = body.cut(bore)

crest = (cq.Workplane('YZ', origin=(crest_start, 0, 0))
         .moveTo(crest_y - crest_chord, h)
         .threePointArc((crest_y, h + crest_rise), (crest_y + crest_chord, h))
         .close().extrude(crest_width))
body = body.union(crest)

outline = [(tab_left, h), (tab_notch, h), (tab_notch, tab_return), (tab_right, tab_return), (tab_right, tab_end), (tab_left, tab_end)]
tab = (cq.Workplane('XY', origin=(0, 0, tab_bottom))
       .polyline(outline).close()
       .extrude(tab_height + tab_break))
round_edges = [edge for edge in tab.edges('|Z').vals() if near(edge.Center().x, tab_right) or near(edge.Center().y, tab_end)]
tab = tab.newObject(round_edges).fillet(tab_round)

ceiling = tab_top + 2 * tab_break
roof_cut = profile([(h, roof(h)), (tab_end, roof(tab_end)), (tab_end, ceiling), (h, ceiling)], length)
tab = tab.cut(roof_cut)

rim_edges = []
for edge in tab.edges().vals():
    samples = [edge.positionAt(t) for t in (0, 0.5, 1)]
    bottom_edge = all(near(point.z, tab_bottom) for point in samples)
    roof_edge = all(near(point.z, roof(point.y)) for point in samples)
    root_edge = all(near(point.y, h) for point in samples)
    notch_edge = all(near(point.x, tab_notch) for point in samples)
    if (bottom_edge or roof_edge) and not root_edge and not notch_edge:
        rim_edges.append(edge)

tab = tab.newObject(rim_edges).chamfer(tab_break)
result = body.union(tab).clean()
'''
    return code, linear_param_names
