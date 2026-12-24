import random


GEN_META = {
    "name": "m23_honeycomb_bravo_throttle_quadrant",
    "seed_group": "hard_tier",
    "target_tier": "08_hybrid_rare_ops",
    "seed_family": "honeycomb-bravo-throttle-quadrant-1",
}


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    def draw(lo, hi):
        return round(rng.uniform(lo, hi), 6)

    radius = draw(20.8, 24.2)
    length = draw(2.78, 3.04) * radius
    span = draw(1.80, 1.91) * radius
    flute_count = rng.choice((5, 6, 7))
    pitch = length / flute_count
    recess = draw(0.102, 0.119) * radius
    dimensions = {
        "head_radius": radius,
        "head_length": round(length, 6),
        "end_chamfer": draw(0.145 * radius, 0.175 * radius),
        "flat_offset": draw(0.745 * radius, 0.795 * radius),
        "flute_depth": draw(0.295 * radius, 0.345 * radius),
        "flute_width": draw(0.305 * pitch, 0.385 * pitch),
        "stem_radius": draw(0.205 * radius, 0.239 * radius),
        "stem_gap": draw(0.095 * radius, 0.135 * radius),
        "rim_major_radius": draw(0.865 * radius, 0.913 * radius),
        "rim_crown_radius": draw(0.315 * radius, 0.355 * radius),
        "rim_recess_depth": round(recess, 6),
        "flange_extension": draw(1.045 * radius, 1.135 * radius),
        "housing_length": draw(2.96 * radius, 3.18 * radius),
        "housing_height": draw(1.935 * radius, 2.025 * radius),
        "pad_half_span": round(span, 6),
        "pad_thickness": draw(0.148 * radius, 0.181 * radius),
        "notch_depth": draw(0.105 * span, 0.133 * span),
        "mount_pitch": draw(1.385 * span, 1.465 * span),
        "mount_diameter": draw(0.083 * radius, 0.099 * radius),
        "rear_diameter": draw(0.065 * radius, 0.080 * radius),
        "rear_depth": draw(0.220 * radius, 0.275 * radius),
    }
    options = {
        "flute_count": flute_count,
        "flute_start_angle": draw(66.0, 75.0),
        "flute_end_angle": draw(174.0, 186.0),
        "rear_pair_count": rng.choice((2, 3, 4)),
    }
    linear_param_names = list(dimensions)
    assignments = "\n".join(
        f"{name} = {value!r}" for name, value in {**dimensions, **options}.items()
    )
    code = "import cadquery as cq\n\n" + assignments + "\n\n" + _GEOMETRY
    return code, linear_param_names


_GEOMETRY = '''mid_z = -head_length / 2
head_bottom = -head_length - end_chamfer
head_top = end_chamfer
flat_y = -flat_offset
flute_pitch = head_length / flute_count
flute_root = head_radius - flute_depth
flute_bevel_z = min(flute_width * 0.18, (flute_pitch - flute_width) * 0.16)
flute_bevel_r = min(flute_depth * 0.19, flute_width * 0.34)
flute_sweep = flute_end_angle - flute_start_angle
rim_top = head_bottom - stem_gap
rim_thickness = 3 * rim_recess_depth
rim_bottom = rim_top - rim_thickness
rim_mid = (rim_top + rim_bottom) / 2
rim_outer = rim_major_radius + rim_crown_radius
rim_recess_radius = rim_major_radius + 0.49 * rim_crown_radius
rim_fillet = min(0.195 * rim_recess_depth, 0.075 * rim_crown_radius)
neck_root = 0.48 * head_radius
neck_shoulder = 0.755 * head_radius
neck_outer = 1.665 * head_radius
flange_step = 2.33 * head_radius
flange_rear = 2.395 * head_radius
flange_half_length = head_length / 2 + flange_extension
housing_base = 0.225 * head_radius
housing_start = 3.04 * head_radius
housing_end = housing_start + housing_length
housing_half_width = flange_half_length - 0.085 * head_radius
housing_round = 0.047 * head_radius
flange_relief = min(0.84 * head_radius, 0.86 * (housing_base - flat_y))
pad_left = flange_step + 0.055 * head_radius
pad_center = pad_left + pad_half_span
pad_front = housing_base - pad_thickness
pad_corner = 0.058 * pad_half_span
notch_run = 0.525 * pad_half_span
notch_floor = notch_run - notch_depth
notch_round = 0.235 * notch_depth
rear_x = 2.715 * head_radius
rear_extent = 0.785 * flange_half_length
rear_pair_pitch = 2 * rear_extent / rear_pair_count
rear_pair_gap = 0.415 * rear_pair_pitch
selection_tol = head_radius * 0.00001


def cylinder(radius, bottom, height):
    return cq.Workplane("XY", origin=(0, 0, bottom)).circle(radius).extrude(height)


def prism(points, bottom, height):
    return cq.Workplane("XY", origin=(0, 0, bottom)).polyline(points).close().extrude(height)


head = cylinder(head_radius, head_bottom, head_top - head_bottom)
head = head.edges("%Circle").chamfer(end_chamfer)
clip_span = 4 * head_radius
flat_tool = cq.Workplane("XY", origin=(0, flat_y - clip_span / 2, mid_z)).box(clip_span, clip_span, 3 * head_length)
head = head.cut(flat_tool)

half_flute = flute_width / 2
flute_outer = head_radius + flute_depth
flute_profile = [
    (flute_root, -half_flute),
    (head_radius - flute_bevel_r, -half_flute),
    (head_radius, -half_flute - flute_bevel_z),
    (flute_outer, -half_flute - flute_bevel_z),
    (flute_outer, half_flute + flute_bevel_z),
    (head_radius, half_flute + flute_bevel_z),
    (head_radius - flute_bevel_r, half_flute),
    (flute_root, half_flute),
]
flute_tool = cq.Workplane("XZ").polyline(flute_profile).close().revolve(flute_sweep, (0, 0), (0, 1))
flute_tool = flute_tool.rotate((0, 0, 0), (0, 0, 1), flute_start_angle)
for i in range(flute_count):
    flute_z = -(i + 0.5) * flute_pitch
    head = head.cut(flute_tool.translate((0, 0, flute_z)))

rim_core = cylinder(rim_major_radius + 0.38 * rim_crown_radius, rim_bottom, rim_thickness)
rim_torus = cq.Solid.makeTorus(rim_major_radius, rim_crown_radius, (0, 0, rim_mid))
rim = rim_core.union(rim_torus)
rim_envelope = cylinder(rim_outer + rim_crown_radius, rim_bottom, rim_thickness)
rim = rim.intersect(rim_envelope)
rim = rim.cut(cylinder(rim_recess_radius, rim_bottom - rim_recess_depth, 2 * rim_recess_depth))
rim = rim.cut(cylinder(rim_recess_radius, rim_top - rim_recess_depth, 2 * rim_recess_depth))
rim = rim.edges("%Circle").fillet(rim_fillet)
stem_bottom = rim_top - 1.25 * rim_recess_depth
stem = cylinder(stem_radius, stem_bottom, head_bottom - stem_bottom + 0.25 * stem_radius)

neck_outline = [
    (neck_root, flat_y),
    (flange_step, flat_y),
    (flange_step, neck_outer),
    (1.595 * head_radius, neck_outer),
    (1.455 * head_radius, neck_shoulder),
    (neck_root, neck_shoulder),
]
neck = prism(neck_outline, -head_length, head_length)
flange_outline = [
    (1.665 * head_radius, flat_y),
    (flange_step, flat_y),
    (flange_step, housing_base),
    (3.505 * head_radius, housing_base),
    (3.185 * head_radius, flange_rear),
    (2.155 * head_radius, flange_rear),
]
flange = prism(flange_outline, mid_z - flange_half_length, 2 * flange_half_length)
for sign in (-1, 1):
    outer_z = mid_z + sign * flange_half_length
    relief_points = [
        (flat_y - head_radius, outer_z - sign * (flange_relief + head_radius)),
        (flat_y - head_radius, outer_z + sign * head_radius),
        (flat_y + flange_relief + head_radius, outer_z + sign * head_radius),
    ]
    relief_tool = cq.Workplane("YZ").polyline(relief_points).close().extrude(4 * head_radius)
    flange = flange.cut(relief_tool)

section_data = (
    (0.0, ((0.0, 1.0), (0.371, 0.968), (0.575, 0.912), (0.744, 0.811), (0.872, 0.673), (0.941, 0.509), (0.985, 0.256), (1.0, 0.0))),
    (0.275, ((0.0, 0.983), (0.325, 0.949), (0.546, 0.888), (0.734, 0.777), (0.871, 0.626), (0.945, 0.448), (0.982, 0.225), (0.995, 0.0))),
    (0.712, ((0.0, 0.938), (0.239, 0.913), (0.497, 0.844), (0.716, 0.713), (0.873, 0.535), (0.955, 0.326), (0.978, 0.164), (0.986, 0.0))),
    (1.0, ((0.0, 0.895), (0.204, 0.876), (0.477, 0.804), (0.712, 0.669), (0.875, 0.483), (0.957, 0.266), (0.974, 0.133), (0.980, 0.0))),
)


def housing_wire(station, profile):
    x = housing_start + station * housing_length
    upper = [(housing_base + y * housing_height, h * housing_half_width) for y, h in profile]
    contour = upper + [(y, -h) for y, h in reversed(upper[:-1])]
    return cq.Workplane("YZ", origin=(x, 0, mid_z)).spline(contour).close().val()


housing_wires = [housing_wire(station, profile) for station, profile in section_data]
housing_solid = cq.Solid.makeLoft(housing_wires)
housing = cq.Workplane("XY").newObject([housing_solid])
cap_edges = [edge for edge in housing.edges("%BSPLINE").vals() if all(abs(vertex.X - housing_end) < selection_tol for vertex in edge.Vertices())]
housing = housing.newObject(cap_edges).fillet(housing_round)

s = pad_half_span
u = notch_run
v = notch_floor
notch_side = [(-s, s), (-u, s), (-v, s - notch_depth), (v, s - notch_depth), (u, s)]
pad_outline = []
for quarter in range(4):
    for x, z in notch_side:
        for step in range(quarter):
            x, z = z, -x
        pad_outline.append((x, z))
pad = cq.Workplane("XZ", origin=(pad_center, housing_base, mid_z)).polyline(pad_outline).close().extrude(pad_thickness)
corner_edges = [edge for edge in pad.edges("|Y").vals() if abs(abs(edge.Center().x - pad_center) - s) < selection_tol and abs(abs(edge.Center().z - mid_z) - s) < selection_tol]
pad = pad.newObject(corner_edges).fillet(pad_corner)
notch_edges = [edge for edge in pad.edges("|Y").vals() if min(abs(abs(edge.Center().x - pad_center) - q) for q in (u, v)) < selection_tol or min(abs(abs(edge.Center().z - mid_z) - q) for q in (u, v)) < selection_tol]
pad = pad.newObject(notch_edges).fillet(notch_round)

body = head.union(neck).union(flange).union(housing).union(pad).union(stem).union(rim)
front_plane = cq.Plane((pad_center, pad_front, mid_z), (1, 0, 0), (0, -1, 0))
body = body.copyWorkplane(cq.Workplane(front_plane)).rarray(mount_pitch, mount_pitch, 2, 2).hole(mount_diameter, pad_thickness)
rear_points = []
for i in range(rear_pair_count):
    pair_center = mid_z + (i - (rear_pair_count - 1) / 2) * rear_pair_pitch
    for sign in (-1, 1):
        rear_points.append((0, -(pair_center + sign * rear_pair_gap / 2)))
rear_plane = cq.Plane((rear_x, flange_rear, 0), (1, 0, 0), (0, 1, 0))
body = body.copyWorkplane(cq.Workplane(rear_plane)).pushPoints(rear_points).hole(rear_diameter, rear_depth)
result = body.newObject([body.val()])
'''
