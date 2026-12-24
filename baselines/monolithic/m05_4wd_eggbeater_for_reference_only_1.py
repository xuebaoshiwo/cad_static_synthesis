import math
import random


GEN_META = {
    "name": "m05_4wd_eggbeater_for_reference_only_1",
    "seed_group": "natural",
    "target_tier": "natural",
    "seed_family": "4wd-eggbeater-for-reference-only-1",
}


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    radius = rng.uniform(78.0, 128.0)
    unit = radius / 100.0
    bevel_angle = round(rng.uniform(58.0, 62.0), 4)
    slope = math.tan(math.radians(bevel_angle))
    nose = rng.uniform(54.5, 58.0)
    bevel_run = (100.0 - nose) / slope
    land = rng.uniform(13.0, 16.5)
    flange_back = bevel_run + land
    web = bevel_run - rng.uniform(3.2, 5.2)
    arm_half = rng.uniform(20.5, 24.0)
    corner = rng.uniform(14.0, 18.5)
    slot_width = rng.uniform(11.0, 14.5)
    slot_center = nose + slot_width / 2.0 + rng.uniform(2.8, 5.0)
    skirt_outer = rng.uniform(87.5, 90.5)
    skirt_inner = rng.uniform(78.5, 81.0)
    relief_radius = rng.uniform(
        max(64.0, slot_center + 2.5),
        min(75.0, slot_center + 5.5),
    )
    relief_run = (skirt_inner - relief_radius) / slope
    pocket = rng.uniform(
        max(bevel_run + 3.0, web + relief_run + 2.5),
        flange_back - 4.0,
    )
    skirt_length = rng.uniform(17.5, 22.0)
    depth = flange_back + skirt_length
    notch_depth = rng.uniform(0.60, 0.80) * skirt_length
    tooth_count = rng.choice((12, 14, 16, 18))
    notch_fraction = rng.uniform(0.72, 0.87)
    notch_chord = 2.0 * skirt_outer * math.sin(
        math.pi * notch_fraction / tooth_count
    )
    hub_radius = rng.uniform(23.5, 27.0)
    hub_end = rng.uniform(flange_back + 2.0, depth - 8.0)
    bore_radius = rng.uniform(7.0, 10.5)
    port_radius = rng.uniform(5.7, 7.5)
    edge_break = rng.uniform(1.0, 1.85)
    port_pitch_radius = rng.uniform(
        max(37.0, hub_radius + port_radius + 3.5),
        min(42.0, nose - port_radius - edge_break - 4.0),
    )

    lengths = {
        "flange_d": 2.0 * radius,
        "nose_d": 2.0 * nose * unit,
        "flange_land": land * unit,
        "arm_half_width": arm_half * unit,
        "web_corner_r": corner * unit,
        "front_pocket_depth": pocket * unit,
        "slot_width": slot_width * unit,
        "slot_end_center": slot_center * unit,
        "web_thickness": web * unit,
        "skirt_od": 2.0 * skirt_outer * unit,
        "skirt_id": 2.0 * skirt_inner * unit,
        "rear_relief_r": relief_radius * unit,
        "part_depth": depth * unit,
        "notch_chord": notch_chord * unit,
        "notch_depth": notch_depth * unit,
        "hub_d": 2.0 * hub_radius * unit,
        "hub_end_depth": hub_end * unit,
        "bore_d": 2.0 * bore_radius * unit,
        "port_d": 2.0 * port_radius * unit,
        "port_pitch_d": 2.0 * port_pitch_radius * unit,
        "port_edge_break": edge_break * unit,
    }
    linear_param_names = list(lengths)
    assignments = [f"{name} = {value:.6f}" for name, value in lengths.items()]
    assignments.extend([
        f"bevel_angle = {bevel_angle:.4f}",
        f"castellation_count = {tooth_count}",
    ])
    header = "import cadquery as cq\nimport math\n\n" + "\n".join(assignments)
    geometry = '''

bevel_slope = math.tan(math.radians(bevel_angle))
flange_r = flange_d / 2.0
nose_r = nose_d / 2.0
bevel_radial = flange_r - nose_r
bevel_axial = bevel_radial / bevel_slope
flange_back = flange_land + bevel_axial
skirt_outer_r = skirt_od / 2.0
skirt_inner_r = skirt_id / 2.0
skirt_length = part_depth - flange_back
relief_radial = skirt_inner_r - rear_relief_r
relief_axial = relief_radial / bevel_slope
cavity_length = part_depth - web_thickness
hub_length = hub_end_depth - web_thickness
cutter_reach = flange_d
cut_overrun = flange_land / 4.0
arm_angles = (0, 90, 180, 270)
axis_start = (0, 0, 0)
axis_end = (flange_r, 0, 0)
slot_inner_tip = slot_end_center - slot_width / 2.0
slot_length = cutter_reach - slot_inner_tip
slot_midpoint = slot_inner_tip + slot_length / 2.0
notch_half_angle = math.asin(notch_chord / skirt_od)
notch_u = cutter_reach * math.cos(notch_half_angle)
notch_v = cutter_reach * math.sin(notch_half_angle)
port_radius = port_d / 2.0
port_pitch_radius = port_pitch_d / 2.0


def axial_plane(x):
    return cq.Workplane("YZ", origin=(x, 0, 0))


flange = (axial_plane(-flange_back)
          .circle(flange_r)
          .extrude(flange_back))
flange = (flange.faces(">X")
          .edges("%CIRCLE")
          .chamfer(bevel_axial, bevel_radial))
skirt = (axial_plane(-part_depth)
         .circle(skirt_outer_r)
         .extrude(skirt_length))
body = flange.union(skirt)

quadrant = (axial_plane(-front_pocket_depth)
            .moveTo(arm_half_width, arm_half_width)
            .rect(cutter_reach, cutter_reach, centered=False)
            .extrude(front_pocket_depth + cut_overrun))
corner_reference = ((cut_overrun - front_pocket_depth) / 2.0,
                    arm_half_width, arm_half_width)
quadrant = (quadrant.edges("|X")
            .edges(cq.selectors.NearestToPointSelector(corner_reference))
            .fillet(web_corner_r))
slot = (axial_plane(-front_pocket_depth)
        .center(slot_midpoint, 0)
        .slot2D(slot_length, slot_width)
        .extrude(front_pocket_depth + cut_overrun))

for angle in arm_angles:
    rotated_quadrant = quadrant.rotate(axis_start, axis_end, angle)
    rotated_slot = slot.rotate(axis_start, axis_end, angle)
    body = body.cut(rotated_quadrant)
    body = body.cut(rotated_slot)

cavity = (axial_plane(-part_depth - cut_overrun)
          .circle(skirt_inner_r)
          .extrude(cavity_length + cut_overrun))
cavity = (cavity.faces(">X")
          .edges("%CIRCLE")
          .chamfer(relief_axial, relief_radial))
body = body.cut(cavity)

notch = (axial_plane(-part_depth - cut_overrun)
         .polyline([(0, 0), (notch_u, -notch_v), (notch_u, notch_v)])
         .close()
         .extrude(notch_depth + cut_overrun))
for index in range(castellation_count):
    notch_angle = index * 360.0 / castellation_count
    body = body.cut(notch.rotate(axis_start, axis_end, notch_angle))

hub = (axial_plane(-hub_end_depth)
       .circle(hub_d / 2.0)
       .extrude(hub_length + cut_overrun))
body = body.union(hub)
body = (body.copyWorkplane(axial_plane(0))
        .hole(bore_d, hub_end_depth + cut_overrun))
body = (body.copyWorkplane(axial_plane(0))
        .polarArray(port_pitch_radius, 0, 360, len(arm_angles))
        .hole(port_d, web_thickness + cut_overrun))

port_rims = [edge for edge in body.faces(">X").edges("%CIRCLE").vals()
             if math.isclose(edge.radius(), port_radius, rel_tol=1e-7)
             and math.isclose(edge.Length(), 2.0 * math.pi * port_radius,
                              rel_tol=1e-7)]
result = body.newObject(port_rims).chamfer(port_edge_break)
'''
    code = header + geometry
    return code, linear_param_names
