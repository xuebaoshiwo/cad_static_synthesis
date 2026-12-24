import random


GEN_META = {
    "name": "m02_distillation_2",
    "seed_group": "natural",
    "target_tier": "natural",
    "seed_family": "distillation-2",
}


_GEOMETRY = '''
half_width = flange_width / 2
half_height = flange_height / 2
slot_x = half_width - slot_inset_x
slot_y = half_height - slot_inset_y
slot_length = slot_width + slot_travel
bead_outer = bead_radius + bead_half_width
bead_inner = bead_radius - bead_half_width
join_radius = bead_outer + join_land_width * 0.45
outer_join_radius = bead_outer + join_land_width
lip_radius = bore_radius + lip_wall
pad_radius = lip_radius + pad_width
neck_radius = pad_radius + neck_width
lip_height = dish_height + lip_rise
pad_height = dish_height - sheet_thickness
rear_bead_height = bead_height - sheet_thickness - bead_draw
valley_height = valley_rise
rear_valley_height = -sheet_thickness
cut_depth = sheet_thickness * 3
rim_tolerance = sheet_thickness * 0.00001


def profile_span(wire, r_start, z_start, r_end, z_end, stations):
    points = [(r_start + (r_end - r_start) * u,
               z_start + (z_end - z_start) * v) for u, v in stations]
    points.append((r_end, z_end))
    parameters = [0.0] + [u for u, v in stations] + [1.0]
    return wire.spline(points, parameters=parameters, includeCurrent=True)


flange = (cq.Workplane('XY')
          .box(flange_width, flange_height, sheet_thickness,
               centered=(True, True, False))
          .translate((0, 0, -sheet_thickness))
          .edges('|Z').fillet(corner_radius))
flange = flange.faces('>Z').workplane().hole(2 * join_radius)

for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
    slot = (cq.Workplane('XY', origin=(sx * slot_x, sy * slot_y, sheet_thickness))
            .slot2D(slot_length, slot_width, sx * sy * slot_angle)
            .extrude(-cut_depth))
    flange = flange.cut(slot)

front_outer_stations = ((0.08, 0.025), (0.18, 0.105),
                        (0.32, 0.32), (0.49, 0.60),
                        (0.67, 0.82), (0.84, 0.955))
front_inner_stations = ((0.16, 0.04), (0.33, 0.17),
                        (0.51, 0.40), (0.68, 0.69),
                        (0.82, 0.90), (0.92, 0.98))
dish_stations = ((0.06, 0.025), (0.16, 0.135),
                 (0.32, 0.355), (0.50, 0.575),
                 (0.68, 0.76), (0.85, 0.905))
lip_stations = ((0.18, 0.12), (0.38, 0.34),
                (0.60, 0.60), (0.82, 0.835))
rear_dish_stations = ((0.09, 0.012), (0.20, 0.065),
                      (0.36, 0.195), (0.54, 0.39),
                      (0.72, 0.64), (0.86, 0.86),
                      (0.95, 0.975))
rear_inner_stations = ((0.13, 0.025), (0.29, 0.135),
                       (0.43, 0.335), (0.56, 0.61),
                       (0.70, 0.845), (0.85, 0.965))
rear_outer_stations = ((0.15, 0.035), (0.30, 0.155),
                       (0.44, 0.39), (0.57, 0.665),
                       (0.71, 0.865), (0.87, 0.975))

section = (cq.Workplane('XZ')
           .moveTo(outer_join_radius, 0)
           .lineTo(bead_outer, 0))
section = profile_span(section, bead_outer, 0,
                       bead_radius, bead_height, front_outer_stations)
section = profile_span(section, bead_radius, bead_height,
                       bead_inner, valley_height, front_inner_stations)
section = profile_span(section, bead_inner, valley_height,
                       neck_radius, dish_height, dish_stations)
section = profile_span(section, neck_radius, dish_height,
                       lip_radius, lip_height, lip_stations)
section = (section.lineTo(bore_radius, lip_height)
           .lineTo(bore_radius, pad_height)
           .lineTo(pad_radius, pad_height))
section = profile_span(section, pad_radius, pad_height,
                       bead_inner, rear_valley_height, rear_dish_stations)
section = profile_span(section, bead_inner, rear_valley_height,
                       bead_radius, rear_bead_height, rear_inner_stations)
section = profile_span(section, bead_radius, rear_bead_height,
                       bead_outer, -sheet_thickness, rear_outer_stations)
section = section.lineTo(outer_join_radius, -sheet_thickness).close()
pressing = section.revolve(360, (0, 0), (0, 1))
rim_edges = [edge for edge in pressing.val().Edges()
             if edge.geomType() == 'CIRCLE'
             and abs(edge.radius() - bore_radius) < rim_tolerance
             and abs(edge.Center().z - lip_height) < rim_tolerance]
pressing = pressing.newObject(rim_edges).chamfer(lip_chamfer)
body = flange.union(pressing, clean=True)
result = body
'''


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    scale = rng.uniform(0.80, 1.24)
    height = rng.uniform(157.0, 173.0) * scale
    width = height * rng.uniform(1.205, 1.305)
    thickness = height * rng.uniform(0.032, 0.040)
    corner = height * rng.uniform(0.045, 0.078)
    slot_width = height * rng.uniform(0.090, 0.112)
    slot_travel = height * rng.uniform(0.045, 0.075)
    slot_inset_x = height * rng.uniform(0.135, 0.168)
    slot_inset_y = height * rng.uniform(0.145, 0.172)
    slot_angle = rng.choice((30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0))
    bead_radius = height * rng.uniform(0.328, 0.351)
    bead_half_width = height * rng.uniform(0.058, 0.070)
    join_land_width = height * rng.uniform(0.009, 0.017)
    bead_height = thickness * rng.uniform(1.16, 1.42)
    bead_draw = thickness * rng.uniform(0.20, 0.34)
    valley_rise = thickness * rng.uniform(0.055, 0.135)
    dish_height = thickness * rng.uniform(1.67, 1.98)
    bore_radius = height * rng.uniform(0.055, 0.075)
    lip_wall = thickness * rng.uniform(0.26, 0.39)
    pad_width = thickness * rng.uniform(0.38, 0.58)
    neck_width = thickness * rng.uniform(0.24, 0.40)
    lip_rise = thickness * rng.uniform(0.45, 0.68)
    lip_chamfer = lip_wall * rng.uniform(0.30, 0.48)

    dimensions = {
        'flange_width': width,
        'flange_height': height,
        'sheet_thickness': thickness,
        'corner_radius': corner,
        'slot_width': slot_width,
        'slot_travel': slot_travel,
        'slot_inset_x': slot_inset_x,
        'slot_inset_y': slot_inset_y,
        'bead_radius': bead_radius,
        'bead_half_width': bead_half_width,
        'join_land_width': join_land_width,
        'bead_height': bead_height,
        'bead_draw': bead_draw,
        'valley_rise': valley_rise,
        'dish_height': dish_height,
        'bore_radius': bore_radius,
        'lip_wall': lip_wall,
        'pad_width': pad_width,
        'neck_width': neck_width,
        'lip_rise': lip_rise,
        'lip_chamfer': lip_chamfer,
    }
    linear_param_names = list(dimensions)
    assignments = [f'{name} = {value:.5f}' for name, value in dimensions.items()]
    assignments.append(f'slot_angle = {slot_angle:.1f}')
    code = 'import cadquery as cq\n\n' + '\n'.join(assignments) + '\n' + _GEOMETRY
    return code, linear_param_names
