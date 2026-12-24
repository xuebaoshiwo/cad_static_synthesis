import random


GEN_META = {
    "name": "m16_gm_hei_coil_1",
    "seed_group": "hard_tier",
    "target_tier": "03_sweep_torus_manifold",
    "seed_family": "gm-hei-coil-1",
}


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    radius = rng.uniform(64.0, 83.0)
    length = radius * rng.uniform(1.385, 1.515)
    opening = radius * rng.uniform(0.435, 0.515)
    pod_width = radius * rng.uniform(0.355, 0.395)
    pod_length = radius * rng.uniform(0.615, 0.735)
    parameters = {
        "body_radius": radius,
        "body_length": length,
        "flat_span": radius * rng.uniform(1.865, 1.915),
        "body_round": radius * rng.uniform(0.045, 0.068),
        "opening_side": opening,
        "lip_length": radius * rng.uniform(0.245, 0.305),
        "lip_thickness": radius * rng.uniform(0.043, 0.059),
        "crown_height": radius * rng.uniform(1.125, 1.175),
        "crown_half_width": radius * rng.uniform(0.435, 0.485),
        "heel_depth": radius * rng.uniform(1.075, 1.125),
        "heel_half_width": radius * rng.uniform(0.295, 0.335),
        "ramp_run": length * rng.uniform(0.305, 0.365),
        "ridge_round": radius * rng.uniform(0.105, 0.145),
        "pedestal_width": radius * rng.uniform(0.645, 0.735),
        "pedestal_length": radius * rng.uniform(0.185, 0.225),
        "pin_root_radius": radius * rng.uniform(0.205, 0.235),
        "pin_taper_length": radius * rng.uniform(0.545, 0.635),
        "pin_land_length": radius * rng.uniform(0.155, 0.195),
        "pod_width": pod_width,
        "pod_length": pod_length,
        "pod_gap": radius * rng.uniform(0.105, 0.145),
        "pod_corner": pod_width * rng.uniform(0.37, 0.46),
        "rim_radius": radius * rng.uniform(0.0135, 0.019),
        "socket_depth": pod_length * rng.uniform(0.42, 0.57),
    }
    socket_rows = rng.choice((2, 2, 2, 3))
    linear_param_names = list(parameters)
    assignments = "\n".join(
        f"{name} = {value:.6f}" for name, value in parameters.items()
    )
    code = "import cadquery as cq\n\n" + assignments
    code += f"\nsocket_rows = {socket_rows}\n"
    code += '''
shoulder_y = body_length / 2
rear_y = -shoulder_y
lip_inner = opening_side / 2
lip_outer = lip_inner + lip_thickness
lip_span = flat_span * 0.965
crown_root = body_radius * 0.485
heel_root = body_radius * 0.595
crown_base = body_radius * 0.775
heel_base = body_radius * 0.705
crown_end = shoulder_y - body_length * 0.335
heel_end = shoulder_y - body_length * 0.205
crown_drop = crown_height - body_radius * 0.765
heel_drop = heel_depth - body_radius * 0.785
pedestal_top = body_radius * 1.035
pin_z = pedestal_top - pin_root_radius - body_radius * 0.027
pin_start = shoulder_y + pedestal_length
pin_shoulder_radius = pin_root_radius * 0.735
pin_land_radius = pin_root_radius * 0.465
pin_tip_radius = pin_land_radius * 0.845
neck_break = (pin_land_radius - pin_tip_radius) * 0.72
neck_length = pin_land_radius * 0.79
bead_taper = pin_land_radius * 0.64
bead_land = pin_land_radius * 0.33
pod_pitch = pod_width + pod_gap
pod_top = -body_radius * 0.385
pod_bottom = -body_radius * 1.005
pod_height = pod_top - pod_bottom
pod_z = (pod_top + pod_bottom) / 2
pod_end = shoulder_y + pod_length
rim_width = pod_width * 0.705
rim_length = pod_height * 0.825
socket_width = pod_width * 0.35
socket_height = pod_height * 0.105
socket_pitch = pod_height * 0.395 / (socket_rows - 1)
overcut = body_radius * 0.035
tolerance = body_radius * 0.000001


def block(x, y, z, dx, dy, dz):
    return cq.Workplane('XY').box(dx, dy, dz).translate((x, y, z))


def reinforcement(sign, height, half_width, base_width, root, end, drop):
    outline = [(-base_width, sign * root),
               (base_width, sign * root),
               (half_width, sign * height),
               (-half_width, sign * height)]
    section = (cq.Workplane('XZ', origin=(0, shoulder_y, 0))
               .polyline(outline).close().extrude(shoulder_y - end))
    ridges = section.edges('|Y').filter(
        lambda edge: abs(edge.Center().z - sign * height) < tolerance)
    section = ridges.fillet(ridge_round)
    profile = section.faces('<Y').val().outerWire()
    ramp = cq.Solid.extrudeLinear(profile, [], cq.Vector(0, -ramp_run, -sign * drop))
    return section.union(cq.Workplane(obj=ramp))


body = (cq.Workplane('XZ', origin=(0, shoulder_y, 0))
        .circle(body_radius).extrude(body_length))
body = body.intersect(block(0, 0, 0, flat_span, body_length + 2 * overcut, flat_span))
body = body.edges('|Y').fillet(body_round)
body = body.faces('<Y').edges().fillet(body_round)

crown = reinforcement(1, crown_height, crown_half_width, crown_base,
                      crown_root, crown_end, crown_drop)
heel = reinforcement(-1, heel_depth, heel_half_width, heel_base,
                     heel_root, heel_end, heel_drop)
body = body.union(crown).union(heel)

for sign in (-1, 1):
    lip = block(0, shoulder_y + lip_length / 2,
                sign * (lip_inner + lip_outer) / 2,
                lip_span, lip_length, lip_thickness)
    body = body.union(lip)

passage_length = body_length + lip_length + 2 * overcut
passage = block(0, (rear_y + shoulder_y + lip_length) / 2, 0,
                opening_side, passage_length, opening_side)
body = body.cut(passage)

pedestal = block(0, shoulder_y + pedestal_length / 2,
                 (pedestal_top + lip_outer) / 2,
                 pedestal_width, pedestal_length, pedestal_top - lip_outer)
body = body.union(pedestal)

shoulder_station = pin_start + pin_taper_length
land_station = shoulder_station + pin_land_length
neck_station = land_station + neck_length
bead_start = neck_station + bead_taper
bead_end = bead_start + bead_land
tip_station = bead_end + bead_taper
pin_profile = [(0, pin_start),
               (pin_root_radius, pin_start),
               (pin_shoulder_radius, shoulder_station),
               (pin_land_radius, shoulder_station),
               (pin_land_radius, land_station),
               (pin_tip_radius, land_station),
               (pin_tip_radius, neck_station),
               (pin_land_radius, bead_start),
               (pin_land_radius, bead_end),
               (pin_tip_radius, tip_station),
               (0, tip_station)]
pin = (cq.Workplane('XY', origin=(0, 0, pin_z))
       .polyline(pin_profile).close()
       .revolve(360, (0, 0), (0, body_radius)))
pin = pin.edges().filter(
    lambda edge: edge.geomType() == 'CIRCLE'
    and abs(edge.Center().y - land_station) < tolerance
    and abs(edge.radius() - pin_land_radius) < tolerance).chamfer(neck_break)
body = body.union(pin)

for sign in (-1, 1):
    pod_x = sign * pod_pitch / 2
    outer_x = pod_x + sign * pod_width / 2
    pod = block(pod_x, shoulder_y + pod_length / 2, pod_z,
                pod_width, pod_length, pod_height)
    corner = pod.edges('|Y').filter(
        lambda edge: abs(edge.Center().z - pod_bottom) < tolerance
        and abs(edge.Center().x - outer_x) < tolerance)
    pod = corner.fillet(pod_corner)
    rim_path = (cq.Workplane('XZ', origin=(pod_x, pod_end, pod_z))
                .slot2D(rim_length, rim_width, 90).val())
    start_edge = rim_path.Edges()[0]
    rim_plane = cq.Plane(origin=start_edge.startPoint(),
                         normal=start_edge.tangentAt(0))
    rim = cq.Workplane(rim_plane).circle(rim_radius).sweep(rim_path)
    pod = pod.union(rim)
    for row in range(socket_rows):
        socket_z = pod_z + (row - (socket_rows - 1) / 2) * socket_pitch
        socket = block(pod_x, pod_end - (socket_depth - overcut) / 2,
                       socket_z, socket_width, socket_depth + overcut,
                       socket_height)
        pod = pod.cut(socket)
    body = body.union(pod)

result = body.clean()
'''
    return code, linear_param_names
