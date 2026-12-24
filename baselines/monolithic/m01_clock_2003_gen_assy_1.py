import random


GEN_META = {
    "name": "m01_clock_2003_gen_assy_1",
    "seed_group": "natural",
    "target_tier": "natural",
    "seed_family": "clock-2003-gen-assy-1",
}


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    def draw(low, high):
        return round(rng.uniform(low, high), 4)

    head_radius = draw(15.8, 19.3)
    tail_radius = draw(0.295 * head_radius, 0.345 * head_radius)
    center_span = draw(7.15 * head_radius, 8.05 * head_radius)
    thickness = draw(0.105 * head_radius, 0.132 * head_radius)
    pocket_width = draw(0.185 * head_radius, 0.205 * head_radius)
    mount_bore_d = draw(0.091 * head_radius, 0.104 * head_radius)
    small_bore_d = draw(0.084 * head_radius, 0.098 * head_radius)
    large_bore_d = draw(0.125 * head_radius, 0.142 * head_radius)
    blind_d = draw(0.024 * head_radius, 0.030 * head_radius)

    lengths = {
        "thickness": thickness,
        "head_radius": head_radius,
        "tail_radius": tail_radius,
        "center_span": center_span,
        "head_offset": draw(0.315 * center_span, 0.355 * center_span),
        "edge_round": draw(0.20 * thickness, 0.285 * thickness),
        "pilot_d": draw(0.052 * head_radius, 0.063 * head_radius),
        "mount_pitch": draw(0.292 * head_radius, 0.322 * head_radius),
        "mount_bore_d": mount_bore_d,
        "mount_counter_d": draw(1.48 * mount_bore_d, 1.61 * mount_bore_d),
        "small_bore_d": small_bore_d,
        "large_bore_d": large_bore_d,
        "bearing_counter_depth": draw(0.53 * thickness, 0.63 * thickness),
        "stepped_bore_d": draw(0.056 * head_radius, 0.067 * head_radius),
        "stepped_lower_depth": draw(0.44 * thickness, 0.54 * thickness),
        "pocket_x": draw(0.555 * head_radius, 0.578 * head_radius),
        "pocket_offset": draw(0.205 * head_radius, 0.245 * head_radius),
        "pocket_width": pocket_width,
        "pocket_length": draw(0.565 * head_radius, 0.615 * head_radius),
        "pocket_depth": draw(0.105 * thickness, 0.145 * thickness),
        "inner_pocket_depth": draw(0.56 * thickness, 0.645 * thickness),
        "blind_d": blind_d,
        "blind_straight_depth": draw(0.54 * thickness, 0.615 * thickness),
        "side_station_offset": draw(0.305 * center_span, 0.355 * center_span),
    }
    small_hole_count = rng.choice((3, 4, 4, 4, 5))
    linear_param_names = list(lengths)
    assignments = [f"{name} = {value}" for name, value in lengths.items()]
    assignments.append(f"small_hole_count = {small_hole_count}")

    geometry = '''head_y = head_offset
tail_y = head_y - center_span
slope_sine = (head_radius - tail_radius) / center_span
slope_cosine = math.sqrt(1.0 - slope_sine * slope_sine)
hx = head_radius * slope_cosine
hy = head_y - head_radius * slope_sine
tx = tail_radius * slope_cosine
ty = tail_y - tail_radius * slope_sine
head_pilot_y = head_y + 0.278 * head_radius
tail_pilot_y = tail_y + 0.24 * tail_radius
mount_half_pitch = mount_pitch / 2.0
mount_x = 0.825 * head_radius
mount_counter_depth = 0.318 * thickness
small_counter_d = 1.255 * small_bore_d
large_counter_d = 1.145 * large_bore_d
large_station_y = 0.558 * head_y
small_start_y = 0.225 * tail_y
small_end_y = 0.72 * tail_y
small_spacing = (small_end_y - small_start_y) / (small_hole_count - 1)
side_y = tail_y + side_station_offset
side_half_width = (tail_radius + side_station_offset * slope_sine) / slope_cosine
side_x = 0.665 * side_half_width
center_step_y = head_y + 0.625 * head_radius
stepped_lower_d = 1.865 * stepped_bore_d
stepped_upper_depth = 0.162 * thickness
side_upper_d = 2.46 * stepped_bore_d
center_upper_d = stepped_lower_d
pocket_y = head_y + pocket_offset
pocket_floor_z = -thickness + pocket_depth
inner_pocket_width = 0.77 * pocket_width
inner_pocket_length = 0.46 * pocket_length
blind_pitch = pocket_length - pocket_width
blind_entry_d = 1.68 * blind_d
blind_entry_depth = 0.08 * thickness
blind_tip_depth = 0.30 * blind_d
blind_shaft_z = pocket_floor_z + blind_entry_depth
blind_tip_z = blind_shaft_z + blind_straight_depth
pilot_points = [(0, head_pilot_y), (0, tail_pilot_y)]
small_points = [(0, small_start_y + i * small_spacing) for i in range(small_hole_count)]
large_points = [(0, 0), (0, large_station_y)]
mount_points = [(0, head_pilot_y - mount_half_pitch), (0, head_pilot_y + mount_half_pitch), (0, tail_pilot_y - mount_half_pitch), (0, tail_pilot_y + mount_half_pitch), (-mount_x, head_y), (mount_x, head_y)]
center_step_points = [(0, center_step_y)]
side_step_points = [(-side_x, side_y), (side_x, side_y)]
stepped_points = center_step_points + side_step_points
pocket_centers = [(-pocket_x, pocket_y), (pocket_x, pocket_y)]
blind_points = [(x, y + sign * blind_pitch / 2.0) for x, y in pocket_centers for sign in (-1, 1)]
bottom_plane = cq.Plane(origin=(0, 0, -thickness), xDir=(1, 0, 0), normal=(0, 0, -1))

def top_drill(part, points, diameter, depth):
    return part.copyWorkplane(cq.Workplane('XY')).pushPoints(points).hole(diameter, depth)

def bottom_drill(part, points, diameter, depth):
    local_points = [(x, -y) for x, y in points]
    return part.copyWorkplane(cq.Workplane(bottom_plane)).pushPoints(local_points).hole(diameter, depth)

def bearing_drill(part, points, diameter, counter_diameter):
    return part.copyWorkplane(cq.Workplane('XY')).pushPoints(points).cboreHole(diameter, counter_diameter, bearing_counter_depth, thickness)

body = (cq.Workplane('XY', origin=(0, 0, -thickness))
        .moveTo(hx, hy)
        .threePointArc((0, head_y + head_radius), (-hx, hy))
        .lineTo(-tx, ty)
        .threePointArc((0, tail_y - tail_radius), (tx, ty))
        .close()
        .extrude(thickness))
body = body.faces('>Z').edges().fillet(edge_round)
body = top_drill(body, pilot_points, pilot_d, thickness)
body = bearing_drill(body, small_points, small_bore_d, small_counter_d)
body = bearing_drill(body, large_points, large_bore_d, large_counter_d)
body = top_drill(body, mount_points, mount_bore_d, thickness)
body = bottom_drill(body, mount_points, mount_counter_d, mount_counter_depth)
body = top_drill(body, stepped_points, stepped_bore_d, thickness)
body = top_drill(body, center_step_points, center_upper_d, stepped_upper_depth)
body = top_drill(body, side_step_points, side_upper_d, stepped_upper_depth)
body = bottom_drill(body, stepped_points, stepped_lower_d, stepped_lower_depth)

for x, y in pocket_centers:
    outer_tool = (cq.Workplane('XY', origin=(x, y, -thickness))
                  .slot2D(pocket_length, pocket_width, 90)
                  .extrude(pocket_depth))
    body = body.cut(outer_tool)
    inner_tool = (cq.Workplane('XY', origin=(x, y, pocket_floor_z))
                  .slot2D(inner_pocket_length, inner_pocket_width, 90)
                  .extrude(inner_pocket_depth))
    body = body.cut(inner_tool)

for x, y in blind_points:
    entry = cq.Solid.makeCone(blind_entry_d / 2.0, blind_d / 2.0, blind_entry_depth, cq.Vector(x, y, pocket_floor_z))
    shaft = cq.Solid.makeCylinder(blind_d / 2.0, blind_straight_depth, cq.Vector(x, y, blind_shaft_z))
    tip = cq.Solid.makeCone(blind_d / 2.0, 0, blind_tip_depth, cq.Vector(x, y, blind_tip_z))
    blind_tool = entry.fuse(shaft).fuse(tip)
    body = body.cut(blind_tool)

result = body
'''
    code = "import cadquery as cq\nimport math\n\n" + "\n".join(assignments) + "\n\n" + geometry
    return code, linear_param_names
