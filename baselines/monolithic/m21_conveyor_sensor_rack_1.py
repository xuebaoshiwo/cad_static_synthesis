import random


GEN_META = {
    "name": "m21_conveyor_sensor_rack_1",
    "seed_group": "hard_tier",
    "target_tier": "07_prismatic_3axis_mech",
    "seed_family": "conveyor-sensor-rack-1",
}


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    unit = rng.uniform(23.5, 32.5)

    def length(low, high):
        return round(unit * rng.uniform(low, high), 5)

    socket_radius = length(0.565, 0.615)
    screw_radius = length(0.225, 0.252)
    dimensions = {
        "end_radius": round(unit, 5),
        "socket_spacing": length(2.12, 2.38),
        "end_station_offset": length(1.065, 1.145),
        "body_half_height": length(1.435, 1.495),
        "body_half_width": length(1.445, 1.505),
        "shoulder_radius": length(1.87, 2.12),
        "neck_radius": length(1.54, 1.76),
        "crown_offset": length(0.255, 0.345),
        "crown_relief": length(0.025, 0.055),
        "vertical_boss_radius": length(0.875, 0.935),
        "horizontal_boss_radius": length(0.88, 0.945),
        "boss_projection": length(0.105, 0.165),
        "boss_edge_radius": length(0.067, 0.095),
        "socket_radius": socket_radius,
        "socket_square": round(socket_radius * rng.uniform(1.605, 1.735), 5),
        "split_width": length(0.155, 0.225),
        "screw_shank_radius": screw_radius,
        "screw_clearance_radius": round(screw_radius * rng.uniform(1.10, 1.18), 5),
        "counterbore_radius": length(0.465, 0.505),
        "web_half_thickness": length(0.445, 0.52),
        "head_height": length(0.435, 0.505),
        "nut_height": length(0.345, 0.415),
    }
    controls = {
        "shoulder_angle": round(rng.uniform(23.0, 27.5), 5),
        "neck_angle": round(rng.uniform(13.5, 16.0), 5),
        "hex_clocking": rng.choice((0, 15, 30, 45)),
    }
    linear_param_names = list(dimensions)
    assignments = "\n".join(
        f"{name} = {value}" for name, value in {**dimensions, **controls}.items()
    )
    code = "import cadquery as cq\nimport math\n" + assignments + "\n" + r'''
left_station = -end_station_offset
right_station = socket_spacing + end_station_offset
left_limit = left_station - end_radius
right_limit = right_station + end_radius
body_length = right_limit - left_limit
vertical_half_length = body_half_height + boss_projection
horizontal_half_length = body_half_width + boss_projection
crown_radius = max(body_half_height, body_half_width) + crown_offset + crown_relief
cut_margin = end_radius * 0.25
cut_span = body_length + 2 * cut_margin
steep_angle = math.radians(shoulder_angle)
shallow_angle = math.radians(neck_angle)
head_radius = counterbore_radius * 0.895
head_edge_radius = min(boss_edge_radius * 0.85, head_height * 0.2)
head_bottom = web_half_thickness + end_radius * 0.145
head_top = head_bottom + head_height
nut_flats = counterbore_radius * 1.54
nut_radius = nut_flats / math.sqrt(3)
nut_top = -web_half_thickness + screw_shank_radius * 0.08
nut_bottom = nut_top - nut_height
screw_bottom = nut_bottom - screw_shank_radius * 0.42
tip_chamfer = screw_shank_radius * 0.19
socket_hex_flats = head_radius * 0.885
socket_hex_radius = socket_hex_flats / math.sqrt(3)
hex_depth = head_height * 0.48
hex_land = head_height * 0.035
hex_floor = head_top - hex_depth
drill_radius = socket_hex_flats * 0.485
drill_base = hex_floor - hex_land
drill_depth = drill_radius / math.tan(math.radians(60))
nut_bevel_width = nut_radius - nut_flats / 2
nut_bevel_height = nut_bevel_width / math.tan(math.radians(72))

def polar(cx, cy, radius, angle):
    return (cx + radius * math.cos(angle), cy + radius * math.sin(angle))

def reflected(point):
    return (point[0], -point[1])

def envelope(plane, half_size, left_radius, right_radius, left_angle, right_angle):
    left_distance = (half_size - end_radius + (left_radius - end_radius) * (1 - math.cos(left_angle))) / math.sin(left_angle)
    right_distance = (half_size - end_radius + (right_radius - end_radius) * (1 - math.cos(right_angle))) / math.sin(right_angle)
    left_center = left_station + left_distance
    right_center = right_station - right_distance
    left_level = half_size - left_radius
    right_level = half_size - right_radius
    quarter = math.pi / 2
    left_tip = (left_limit, 0)
    left_arc_mid = polar(left_station, 0, end_radius, (math.pi + quarter + left_angle) / 2)
    left_end_tangent = polar(left_station, 0, end_radius, quarter + left_angle)
    left_shoulder_tangent = polar(left_center, left_level, left_radius, quarter + left_angle)
    left_shoulder_mid = polar(left_center, left_level, left_radius, quarter + left_angle / 2)
    left_flat = (left_center, half_size)
    right_flat = (right_center, half_size)
    right_shoulder_mid = polar(right_center, right_level, right_radius, quarter - right_angle / 2)
    right_shoulder_tangent = polar(right_center, right_level, right_radius, quarter - right_angle)
    right_end_tangent = polar(right_station, 0, end_radius, quarter - right_angle)
    right_tip = (right_limit, 0)
    return (
        cq.Workplane(plane)
        .moveTo(*left_tip)
        .threePointArc(left_arc_mid, left_end_tangent)
        .lineTo(*left_shoulder_tangent)
        .threePointArc(left_shoulder_mid, left_flat)
        .lineTo(*right_flat)
        .threePointArc(right_shoulder_mid, right_shoulder_tangent)
        .lineTo(*right_end_tangent)
        .threePointArc(right_tip, reflected(right_end_tangent))
        .lineTo(*reflected(right_shoulder_tangent))
        .threePointArc(reflected(right_shoulder_mid), reflected(right_flat))
        .lineTo(*reflected(left_flat))
        .threePointArc(reflected(left_shoulder_mid), reflected(left_shoulder_tangent))
        .lineTo(*reflected(left_end_tangent))
        .threePointArc(reflected(left_arc_mid), left_tip)
        .close()
        .extrude(cut_span / 2, both=True)
    )

def hexagonal_prism(x, z, radius, height, phase):
    points = [polar(0, 0, radius, math.radians(phase + 60 * i)) for i in range(6)]
    return (
        cq.Workplane('XY', origin=(x, 0, z))
        .polyline(points)
        .close()
        .extrude(height)
    )

def axial_tool(plane, origin, radius, depth):
    return cq.Workplane(plane, origin=origin).circle(radius).extrude(depth)

def socket_tool(plane, origin, depth):
    round_core = axial_tool(plane, origin, socket_radius, depth)
    square_core = (
        cq.Workplane(plane, origin=origin)
        .rect(socket_square, socket_square)
        .extrude(depth)
    )
    return round_core.union(square_core)

plan = envelope('XY', body_half_width, neck_radius, shoulder_radius, shallow_angle, steep_angle)
elevation = envelope('XZ', body_half_height, shoulder_radius, neck_radius, steep_angle, shallow_angle)
crown_upper = axial_tool('YZ', (left_limit - cut_margin, 0, -crown_offset), crown_radius, cut_span)
crown_lower = axial_tool('YZ', (left_limit - cut_margin, 0, crown_offset), crown_radius, cut_span)
body = plan.intersect(elevation).intersect(crown_upper).intersect(crown_lower)
vertical_boss = (
    cq.Workplane('XY', origin=(socket_spacing, 0, -vertical_half_length))
    .circle(vertical_boss_radius)
    .extrude(2 * vertical_half_length)
    .edges('%Circle')
    .fillet(boss_edge_radius)
)
horizontal_boss = (
    cq.Workplane('XZ', origin=(0, horizontal_half_length, 0))
    .circle(horizontal_boss_radius)
    .extrude(2 * horizontal_half_length)
    .edges('%Circle')
    .fillet(boss_edge_radius)
)
body = body.union(vertical_boss).union(horizontal_boss)
vertical_tool = socket_tool('XY', (socket_spacing, 0, -vertical_half_length - cut_margin), 2 * (vertical_half_length + cut_margin))
horizontal_tool = socket_tool('XZ', (0, horizontal_half_length + cut_margin, 0), 2 * (horizontal_half_length + cut_margin))
body = body.cut(vertical_tool).cut(horizontal_tool)
right_split_length = right_limit - socket_spacing + cut_margin
left_split_length = -left_limit + cut_margin
right_split = (
    cq.Workplane('XY')
    .box(right_split_length, split_width, 2 * (vertical_half_length + cut_margin))
    .translate((socket_spacing + right_split_length / 2, 0, 0))
)
left_split = (
    cq.Workplane('XY')
    .box(left_split_length, 2 * (horizontal_half_length + cut_margin), split_width)
    .translate((-left_split_length / 2, 0, 0))
)
body = body.cut(right_split).cut(left_split)
clearance = axial_tool('XZ', (right_station, horizontal_half_length + cut_margin, 0), screw_clearance_radius, 2 * (horizontal_half_length + cut_margin))
body = body.cut(clearance)
for side in (-1, 1):
    side_plane = cq.Plane(origin=(right_station, side * web_half_thickness, 0), xDir=(1, 0, 0), normal=(0, side, 0))
    side_pocket = (
        cq.Workplane(side_plane)
        .circle(counterbore_radius)
        .extrude(horizontal_half_length + cut_margin - web_half_thickness)
    )
    body = body.cut(side_pocket)
for side in (-1, 1):
    end_plane = cq.Plane(origin=(left_station, 0, side * web_half_thickness), xDir=(1, 0, 0), normal=(0, 0, side))
    end_pocket = (
        cq.Workplane(end_plane)
        .circle(counterbore_radius)
        .extrude(vertical_half_length + cut_margin - web_half_thickness)
    )
    body = body.cut(end_pocket)
pilot_radius = screw_shank_radius * 0.94
pilot = axial_tool('XY', (left_station, 0, -web_half_thickness - cut_margin), pilot_radius, 2 * (web_half_thickness + cut_margin))
body = body.cut(pilot)
shank = (
    cq.Workplane('XY', origin=(left_station, 0, screw_bottom))
    .circle(screw_shank_radius)
    .extrude(head_bottom - screw_bottom + head_height * 0.08)
    .faces('<Z')
    .edges()
    .chamfer(tip_chamfer)
)
head = (
    cq.Workplane('XY', origin=(left_station, 0, head_bottom))
    .circle(head_radius)
    .extrude(head_height)
    .faces('>Z')
    .edges()
    .fillet(head_edge_radius)
)
hex_recess = hexagonal_prism(left_station, hex_floor, socket_hex_radius, hex_depth + cut_margin, hex_clocking)
head = head.cut(hex_recess)
land_tool = axial_tool('XY', (left_station, 0, drill_base), drill_radius, hex_land + hex_depth * 0.05)
head = head.cut(land_tool)
drill_point = cq.Solid.makeCone(0, drill_radius, drill_depth, cq.Vector(left_station, 0, drill_base - drill_depth), cq.Vector(0, 0, 1))
head = head.cut(drill_point)
nut_stock = hexagonal_prism(left_station, nut_bottom, nut_radius, nut_height, hex_clocking + 30)
nut_blank = (
    cq.Workplane('XY', origin=(left_station, 0, nut_bottom))
    .circle(nut_radius + nut_bevel_width * 0.08)
    .extrude(nut_height)
    .edges('%Circle')
    .chamfer(nut_bevel_height, nut_bevel_width * 1.12)
)
nut = nut_stock.intersect(nut_blank)
fastener = shank.union(head).union(nut)
result = body.union(fastener).clean()
'''
    return code, linear_param_names
