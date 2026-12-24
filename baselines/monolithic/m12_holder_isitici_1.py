import random

GEN_META = {
    "name": "m12_holder_isitici_1",
    "seed_group": "hard_tier",
    "target_tier": "01_oblique_multi_axis",
    "seed_family": "holder-isitici-1",
}


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    def draw(low, high):
        return round(rng.uniform(low, high), 4)

    housing_h = draw(70.0, 82.0)
    housing_w = draw(0.385 * housing_h, 0.407 * housing_h)
    rail_r = draw(0.529 * housing_w, 0.544 * housing_w)
    cover_d = draw(0.985 * housing_h, 1.045 * housing_h)
    port_r = draw(0.298 * housing_w, 0.326 * housing_w)
    plug_t = draw(0.031 * housing_h, 0.041 * housing_h)
    lengths = {
        "housing_w": housing_w,
        "housing_h": housing_h,
        "nose_length": draw(1.62 * housing_h, 1.91 * housing_h),
        "heel_offset": draw(0.165 * housing_h, 0.195 * housing_h),
        "heel_rise": draw(0.365 * housing_h, 0.395 * housing_h),
        "corner_r": draw(0.116 * housing_w, 0.145 * housing_w),
        "rail_r": rail_r,
        "rail_gap": draw(0.013 * housing_h, 0.028 * housing_h),
        "rail_round": draw(0.047 * housing_w, 0.063 * housing_w),
        "cover_d": cover_d,
        "cover_t": draw(0.115 * housing_h, 0.151 * housing_h),
        "bolt_d": draw(0.083 * cover_d, 0.099 * cover_d),
        "bolt_h": draw(0.055 * housing_h, 0.078 * housing_h),
        "port_r": port_r,
        "port_wall": draw(0.095 * port_r, 0.164 * port_r),
        "port_h": draw(0.056 * housing_h, 0.082 * housing_h),
        "port_setback": draw(0.221 * housing_h, 0.262 * housing_h),
        "plug_t": plug_t,
        "upper_plug_r": draw(0.755 * rail_r, 0.838 * rail_r),
        "lower_plug_r": draw(0.585 * rail_r, 0.684 * rail_r),
        "rear_neck_length": draw(0.058 * housing_h, 0.082 * housing_h),
        "rear_cap_t": draw(0.058 * housing_h, 0.079 * housing_h),
    }
    settings = {
        "cover_tilt": draw(15.5, 21.5),
        "bolt_count": rng.choice((6, 8, 10)),
        "bolt_clocking": draw(0.5, 14.5),
    }
    linear_param_names = list(lengths)
    assignments = "\n".join(
        f"{name} = {value}" for name, value in (*lengths.items(), *settings.items())
    )
    code = "import cadquery as cq\nimport math\n" + assignments + "\n" + _GEOMETRY
    return code, linear_param_names


_GEOMETRY = '''half_w = housing_w / 2
nose_y = nose_length
bottom_start_y = -heel_offset
rear_y = bottom_start_y - heel_rise
rear_tip_z = heel_rise
rail_start = bottom_start_y + housing_h * 0.022
rail_length = nose_y - rail_start
rail_pitch = 2 * rail_r + rail_gap
lower_rail_z = (housing_h - rail_pitch) / 2
upper_rail_z = housing_h - lower_rail_z
rail_z = (lower_rail_z, upper_rail_z)
port_y = nose_y - port_setback
port_bore = port_r - port_wall
lower_pad_r = rail_r * 0.905
pad_round = min(plug_t * 0.66, (lower_pad_r - lower_plug_r) * 0.58)
rear_neck_r = housing_w * 0.348
rear_cap_r = housing_w * 0.437
rear_cap_round = min(rear_cap_t * 0.45, rear_cap_r * 0.19)
rear_neck_y = bottom_start_y - heel_rise / 2
rear_neck_z = heel_rise / 2
bolt_pitch = cover_d * 0.812
angle_rad = math.radians(cover_tilt)
normal = cq.Vector(0, math.sin(angle_rad), math.cos(angle_rad))
tangent = cq.Vector(0, math.cos(angle_rad), -math.sin(angle_rad))
x_axis = cq.Vector(1, 0, 0)
y_axis = cq.Vector(0, 1, 0)
shoulder_r = housing_h * 0.465
shoulder_y = housing_h * 0.023
shoulder_z = housing_h * 0.812
shoulder_start = math.asin((housing_h - shoulder_z) / shoulder_r)
shoulder_end = math.radians(43.5)
roof_engagement = cover_t * 0.043
roof_front_span = cover_d * 0.358
roof_back_span = cover_d * 0.393
head_knee_y = rear_y - housing_h * 0.186
head_knee_z = rear_tip_z + housing_h * 0.204
rear_ledge_z = head_knee_z - (rear_y - head_knee_y) * math.tan(angle_rad)
head_knee_round = housing_h * 0.105
joint_overlap = housing_h * 0.009

def shoulder_point(theta):
    return (shoulder_y + shoulder_r * math.cos(theta), shoulder_z + shoulder_r * math.sin(theta))

def axial_plane(center, axis):
    return cq.Plane(origin=center, xDir=x_axis, normal=axis)

front_y, front_z = shoulder_point(shoulder_end)
roof_front = cq.Vector(0, front_y, front_z)
roof_center = roof_front - tangent * roof_front_span
roof_back = roof_center - tangent * roof_back_span
cover_base = roof_center - normal * roof_engagement
cover_top = cover_base + normal * cover_t
side = (cq.Workplane('YZ', origin=(-half_w, 0, 0))
        .moveTo(bottom_start_y, 0)
        .lineTo(nose_y, 0)
        .lineTo(nose_y, housing_h)
        .lineTo(*shoulder_point(shoulder_start))
        .threePointArc(shoulder_point((shoulder_start + shoulder_end) / 2), (front_y, front_z))
        .lineTo(roof_back.y, roof_back.z)
        .lineTo(head_knee_y, head_knee_z)
        .lineTo(rear_y, rear_ledge_z)
        .lineTo(rear_y, rear_tip_z)
        .close().extrude(housing_w))
side = side.edges('<Y').fillet(head_knee_round)
edge_tol = housing_h * 0.000001
round_edges = []
for edge in side.val().Edges():
    point = edge.Center()
    on_side = abs(abs(point.x) - half_w) < edge_tol
    on_floor = abs(point.z) < edge_tol
    on_deck = abs(point.z - housing_h) < edge_tol and point.y > front_y
    on_nose = abs(point.y - nose_y) < edge_tol
    if edge.geomType() == 'LINE' and (on_nose or (on_side and (on_floor or on_deck))):
        round_edges.append(edge)
body = side.newObject(round_edges).fillet(corner_r)
for face_z, direction in ((0, -1), (housing_h, 1)):
    tube_start = face_z - direction * joint_overlap
    tube = (cq.Workplane('XY', origin=(0, port_y, tube_start))
            .circle(port_r).extrude(direction * (port_h + joint_overlap)))
    body = body.union(tube)
bore = (cq.Workplane('XY', origin=(0, port_y, -port_h - joint_overlap))
        .circle(port_bore).extrude(housing_h + 2 * (port_h + joint_overlap)))
body = body.cut(bore)
for z in rail_z:
    rail_plane = axial_plane((0, rail_start, z), y_axis)
    rail = (cq.Workplane(rail_plane).circle(rail_r).extrude(rail_length)
            .edges('%CIRCLE').fillet(rail_round))
    body = body.union(rail)
cover_plane = axial_plane(cover_base, normal)
cover = cq.Workplane(cover_plane).circle(cover_d / 2).extrude(cover_t)
body = body.union(cover)
top_plane = axial_plane(cover_top, normal)
for index in range(bolt_count):
    angle = 360 * index / bolt_count
    phi = math.radians(angle + bolt_clocking)
    radial = top_plane.xDir * math.cos(phi) + top_plane.yDir * math.sin(phi)
    center = cover_top + radial * (bolt_pitch / 2) - normal * joint_overlap
    screw_plane = axial_plane(center, normal)
    screw = (cq.Workplane(screw_plane).transformed(rotate=(0, 0, angle))
             .polygon(6, bolt_d).extrude(bolt_h + joint_overlap))
    body = body.union(screw)
end_plane = axial_plane((0, nose_y - joint_overlap, lower_rail_z), y_axis)
pad = (cq.Workplane(end_plane).circle(lower_pad_r).extrude(plug_t + joint_overlap)
       .faces('>Y').edges().fillet(pad_round))
body = body.union(pad)
lower_plane = axial_plane((0, nose_y + plug_t - joint_overlap, lower_rail_z), y_axis)
lower_plug = (cq.Workplane(lower_plane).transformed(rotate=(0, 0, 30))
              .polygon(6, 2 * lower_plug_r).extrude(plug_t + joint_overlap))
body = body.union(lower_plug)
upper_plane = axial_plane((0, nose_y - joint_overlap, upper_rail_z), y_axis)
upper_plug = cq.Workplane(upper_plane).polygon(6, 2 * upper_plug_r).extrude(plug_t + joint_overlap)
body = body.union(upper_plug)
rear_axis = cq.Vector(0, -1, -1).normalized()
neck_origin = cq.Vector(0, rear_neck_y, rear_neck_z)
neck_plane = axial_plane(neck_origin - rear_axis * joint_overlap, rear_axis)
neck = cq.Workplane(neck_plane).circle(rear_neck_r).extrude(rear_neck_length + joint_overlap)
body = body.union(neck)
cap_origin = neck_origin + rear_axis * (rear_neck_length - joint_overlap)
cap_plane = axial_plane(cap_origin, rear_axis)
cap = cq.Workplane(cap_plane).circle(rear_cap_r).extrude(rear_cap_t + joint_overlap)
cap = cap.faces(cq.selectors.DirectionSelector(rear_axis)).edges().fillet(rear_cap_round)
body = body.union(cap)
result = body.clean()
'''
