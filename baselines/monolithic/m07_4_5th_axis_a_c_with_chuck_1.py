import random


GEN_META = {
    "name": "m07_4_5th_axis_a_c_with_chuck_1",
    "seed_group": "natural",
    "target_tier": "natural",
    "seed_family": "4-5th-axis-a-c-with-chuck-1",
}


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    u = rng.uniform
    lobe_r = u(36.5, 48.5)
    plate_t = lobe_r * u(0.84, 1.04)
    bore_d = lobe_r * u(1.13, 1.34)
    body_half_span = lobe_r * u(1.94, 2.12)
    ear_projection = lobe_r * u(0.48, 0.60)
    split_w = lobe_r * u(0.047, 0.078)
    lobe_blend = lobe_r * u(0.13, 0.21)
    pinch_clearance_d = lobe_r * u(0.265, 0.325)
    pinch_head_d = pinch_clearance_d * u(1.55, 1.72)
    pinch_head_depth = (ear_projection - split_w) * u(0.46, 0.63)
    pinch_pilot_d = pinch_clearance_d * u(0.79, 0.88)
    pinch_z = lobe_r + pinch_head_d / 2 + lobe_r * u(0.07, 0.115)
    ear_top = pinch_z + pinch_head_d / 2 + lobe_r * u(0.085, 0.135)
    back_corner_break = min(
        lobe_r * u(0.175, 0.265),
        (body_half_span - ear_top) * u(0.53, 0.72),
    )
    cross_bore_d = lobe_r * u(0.535, 0.665)
    port_pitch = body_half_span * u(1.15, 1.30)
    cross_bore_y = lobe_r * u(1.48, 1.67)
    pinch_pilot_depth = (cross_bore_y - cross_bore_d / 2) * u(0.69, 0.82)
    port_minor_r = lobe_r * u(0.09, 0.113)
    thread_pitch = port_minor_r * rng.choice((0.38, 0.40, 0.42, 0.44))
    thread_depth = thread_pitch * u(0.48, 0.57)
    thread_root_flat = thread_pitch * u(0.082, 0.135)
    thread_crest_flat = thread_pitch * u(0.235, 0.305)
    thread_turns = rng.randint(10, 13)
    thread_phase = thread_pitch * u(0.43, 0.57)

    dimensions = {
        'plate_t': plate_t,
        'body_half_span': body_half_span,
        'lobe_r': lobe_r,
        'bore_d': bore_d,
        'ear_projection': ear_projection,
        'ear_top': ear_top,
        'split_w': split_w,
        'lobe_blend': lobe_blend,
        'back_corner_break': back_corner_break,
        'pinch_z': pinch_z,
        'pinch_head_d': pinch_head_d,
        'pinch_head_depth': pinch_head_depth,
        'pinch_clearance_d': pinch_clearance_d,
        'pinch_pilot_d': pinch_pilot_d,
        'pinch_pilot_depth': pinch_pilot_depth,
        'cross_bore_y': cross_bore_y,
        'port_pitch': port_pitch,
        'cross_bore_d': cross_bore_d,
        'port_minor_r': port_minor_r,
        'thread_pitch': thread_pitch,
        'thread_depth': thread_depth,
        'thread_root_flat': thread_root_flat,
        'thread_crest_flat': thread_crest_flat,
        'thread_phase': thread_phase,
    }
    linear_param_names = list(dimensions)
    assignments = '\n'.join(
        f'{name} = {value:.5f}' for name, value in dimensions.items()
    )
    code = (
        'import cadquery as cq\n'
        'import math\n\n'
        + assignments
        + f'\nthread_turns = {thread_turns}\n'
        + '''
plate_half_t = plate_t / 2
ear_y = -ear_projection
lobe_at_ear = math.sqrt(lobe_r ** 2 - ear_projection ** 2)
port_heights = (-port_pitch / 2, port_pitch / 2)
port_major_r = port_minor_r + thread_depth
thread_length = thread_turns * thread_pitch
thread_runout = thread_pitch * 1.25
back_y = cross_bore_y + cross_bore_d / 2 + thread_runout + thread_length
port_drill_depth = back_y - cross_bore_y
thread_floor = back_y - thread_length
thread_start = thread_floor - thread_phase - thread_pitch
thread_path_height = back_y + thread_pitch - thread_start
half_mouth = (thread_pitch - thread_crest_flat) / 2
half_root = thread_root_flat / 2
thread_overlap = thread_depth / 8
thread_inner_r = port_minor_r - thread_overlap
thread_inner_half_width = half_mouth + (half_mouth - half_root) * thread_overlap / thread_depth
edge_tolerance = lobe_r * 0.000001
cut_margin = split_w / 2


def outline_edges(part, corners):
    selected = []
    for edge in part.edges('|X').vals():
        center = edge.Center()
        if any(math.hypot(center.y - y, center.z - z) < edge_tolerance for y, z in corners):
            selected.append(edge)
    return part.newObject(selected)


def thread_groove():
    lead = cq.Wire.makeHelix(
        thread_pitch,
        thread_path_height,
        port_minor_r,
        center=(0, 0, thread_start),
    )
    section = (
        cq.Workplane('XZ', origin=(0, 0, thread_start))
        .polyline([
            (thread_inner_r, -thread_inner_half_width),
            (port_major_r, -half_root),
            (port_major_r, half_root),
            (thread_inner_r, thread_inner_half_width),
        ])
        .close()
    )
    swept = section.sweep(lead, isFrenet=True)
    limit = (
        cq.Workplane('XY', origin=(0, 0, thread_floor))
        .rect(4 * port_major_r, 4 * port_major_r)
        .extrude(thread_length + thread_pitch / 2)
    )
    return swept.intersect(limit).rotate((0, 0, 0), (plate_t, 0, 0), -90)


body = (
    cq.Workplane('YZ', origin=(-plate_half_t, 0, 0))
    .moveTo(0, -body_half_span)
    .lineTo(0, -lobe_r)
    .threePointArc((-lobe_r, 0), (ear_y, lobe_at_ear))
    .lineTo(ear_y, ear_top)
    .lineTo(0, ear_top)
    .lineTo(0, body_half_span)
    .lineTo(back_y, body_half_span)
    .lineTo(back_y, -body_half_span)
    .close()
    .extrude(plate_t)
)

body = outline_edges(body, [(0, -lobe_r), (ear_y, lobe_at_ear)]).fillet(lobe_blend)
body = outline_edges(body, [(0, -body_half_span), (0, body_half_span)]).chamfer(back_corner_break)

end_plane = cq.Workplane('YZ', origin=(plate_half_t, 0, 0))
body = body.copyWorkplane(end_plane).hole(bore_d, plate_t + cut_margin)
body = (
    body.copyWorkplane(end_plane)
    .pushPoints([(cross_bore_y, z) for z in port_heights])
    .hole(cross_bore_d, plate_t + cut_margin)
)

slit = (
    cq.Workplane('XY', origin=(0, -split_w / 2, 0))
    .rect(plate_t + 2 * cut_margin, split_w)
    .extrude(ear_top + cut_margin)
)
body = body.cut(slit)

ear_plane = cq.Workplane(cq.Plane(
    origin=(0, ear_y, pinch_z),
    xDir=(1, 0, 0),
    normal=(0, -1, 0),
))
body = body.copyWorkplane(ear_plane).cboreHole(
    pinch_clearance_d,
    pinch_head_d,
    pinch_head_depth,
    ear_projection - split_w + cut_margin,
)

fixed_plane = cq.Workplane(cq.Plane(
    origin=(0, 0, pinch_z),
    xDir=(1, 0, 0),
    normal=(0, -1, 0),
))
body = body.copyWorkplane(fixed_plane).hole(pinch_pilot_d, pinch_pilot_depth)

back_plane = cq.Workplane(cq.Plane(
    origin=(0, back_y, 0),
    xDir=(1, 0, 0),
    normal=(0, 1, 0),
))
body = (
    body.copyWorkplane(back_plane)
    .pushPoints([(0, -z) for z in port_heights])
    .hole(2 * port_minor_r, port_drill_depth)
)

groove = thread_groove()
for port_z in port_heights:
    body = body.cut(groove.translate((0, 0, port_z)))

result = body
'''
    )
    return code, linear_param_names
