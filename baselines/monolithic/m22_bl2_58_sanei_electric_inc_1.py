import random


GEN_META = {
    "name": "m22_bl2_58_sanei_electric_inc_1",
    "seed_group": "hard_tier",
    "target_tier": "08_hybrid_rare_ops",
    "seed_family": "bl2-58-sanei-electric-inc-1",
}


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    def draw(low, high):
        return round(rng.uniform(low, high), 5)

    lengths = {
        "cover_length": draw(121.0, 137.0),
        "cover_height": draw(91.0, 103.0),
        "rear_width": draw(50.5, 57.5),
        "cover_inset": draw(14.5, 17.0),
        "return_length": draw(26.0, 32.0),
        "crown_setback": draw(8.0, 11.5),
        "base_recess": draw(2.2, 3.4),
        "rim_height": draw(2.7, 3.8),
        "panel_step": draw(5.2, 6.5),
        "step_length": draw(12.0, 15.5),
        "nose_radius": draw(4.2, 5.8),
        "cover_radius": draw(1.9, 2.8),
        "base_radius": draw(1.5, 2.1),
        "pad_diameter": draw(7.1, 8.6),
        "pad_projection": draw(0.85, 1.5),
        "connector_pitch": draw(24.8, 27.5),
        "connector_depth": draw(1.35, 2.05),
        "connector_projection": draw(4.0, 5.6),
        "shield_wall": draw(0.18, 0.34),
        "socket_diameter": draw(6.1, 7.0),
        "socket_depth": draw(9.0, 12.0),
    }
    controls = {
        "face_taper": draw(0.171, 0.207),
        "step_slope": draw(0.205, 0.265),
        "pad_rows": rng.choice((3, 3, 4)),
        "stud_sides": rng.choice((6, 6, 6, 8)),
    }
    linear_param_names = list(lengths)
    assignments = "\n".join(
        f"{name} = {value!r}" for name, value in {**lengths, **controls}.items()
    )
    geometry = '''
cover_half = cover_height / 2
base_half = cover_half - rim_height
panel_half = base_half - panel_step
base_length = cover_length - base_recess
blank_width = rear_width + cover_radius * 3
rear_limit = -return_length * 0.45
front_limit = cover_length + nose_radius * 2
return_width = blank_width - cover_inset
join_depth = shield_wall * 0.4
edge_tolerance = cover_height * 0.00001
step_knee = rear_width * 0.585
step_end = rear_width * 0.715
step_knee_y = step_length - step_knee * step_slope
base_crown_setback = crown_setback + base_recess * 0.28
pad_spacing = panel_half * 0.755
pad_first = cover_length * 0.125
pad_last = cover_length * 0.845
connector_x = rear_width * 0.292
connector_z = panel_half * 0.455
seat_width = connector_pitch * 0.575
seat_height = connector_pitch * 1.265
stud_size = connector_pitch * 0.194
stud_bore = stud_size * 0.475
shield_pitch = connector_pitch * 0.2
shield_long = connector_pitch * 0.512
shield_short = connector_pitch * 0.448
shield_radius = connector_pitch * 0.081
connector_length = connector_depth + connector_projection
power_x = rear_width * 0.274
power_z = -panel_half * 0.71
power_width = socket_diameter * 1.91
power_height = socket_diameter * 1.56
insert_width = power_width * 0.922
insert_height = power_height * 0.906
socket_x = power_x + socket_diameter * 0.165
pin_diameter = socket_diameter * 0.232


def crown_blank(length, half_height, setback, rear, radius):
    stations = ((0, 0), (0.245, 0.043), (0.46, 0.159),
                (0.685, 0.355), (0.835, 0.575),
                (0.925, 0.765), (1, 1))
    upper = [(length - setback * f, half_height * h) for h, f in stations]
    arc = [(y, -z) for y, z in upper[:0:-1]] + upper
    blank = (cq.Workplane('YZ')
             .moveTo(rear, -half_height)
             .lineTo(*arc[0])
             .spline(arc[1:], includeCurrent=True)
             .lineTo(rear, half_height)
             .close().extrude(blank_width))
    nose_edges = blank.edges('|X').filter(lambda e: e.Center().y > length * 0.7)
    return nose_edges.fillet(radius)


def cover_rim_edge(edge):
    box = edge.BoundingBox()
    p = edge.Center()
    return (box.zlen < edge_tolerance and
            abs(abs(p.z) - cover_half) < edge_tolerance and
            p.x < blank_width - edge_tolerance and
            p.y < front_limit - edge_tolerance)


return_stations = ((0.078, 0.305), (0.218, 0.565),
                   (0.387, 0.798), (0.57, 1.003),
                   (0.665, 1.061), (0.77, 1.093),
                   (0.882, 1.097), (1, 1.078))
return_curve = [(cover_inset + return_width * u, return_length * (1 - v))
                for u, v in return_stations]
cover_plan = (cq.Workplane('XY', origin=(0, 0, -cover_half))
              .moveTo(cover_inset, front_limit)
              .lineTo(cover_inset, return_length)
              .spline(return_curve, includeCurrent=True,
                      tangents=[(0, -1)] + [None] * len(return_curve))
              .lineTo(blank_width, front_limit)
              .close().extrude(cover_height))
cover_plan = cover_plan.edges().filter(cover_rim_edge).fillet(cover_radius)
cover_crown = crown_blank(cover_length, cover_half, crown_setback,
                          rear_limit, nose_radius)
cover = cover_plan.intersect(cover_crown)

base_crown = crown_blank(base_length, base_half, base_crown_setback,
                         rear_limit, nose_radius * 0.78)
base_box = (cq.Workplane('XY', origin=(0, 0, -base_half))
            .box(blank_width, front_limit, base_half * 2,
                 centered=(False, False, False)))
base = base_crown.intersect(base_box)
base = base.faces('<X').edges().fillet(base_radius)
step_outline = [(-base_radius * 2, -base_radius * 2),
                (step_end + base_radius * 2, -base_radius * 2),
                (step_end, 0), (step_knee, step_knee_y),
                (0, step_length),
                (-base_radius * 2, step_length + base_radius * 2 * step_slope)]
for side in (-1, 1):
    step_tool = (cq.Workplane('XY', origin=(0, 0, side * panel_half))
                 .polyline(step_outline).close()
                 .extrude(side * (panel_step + rim_height + base_radius)))
    base = base.cut(step_tool)

trim_outline = [(-base_radius, rear_limit),
                (rear_width - face_taper * rear_limit, rear_limit),
                (rear_width - face_taper * front_limit, front_limit),
                (-base_radius, front_limit)]
trim = (cq.Workplane('XY', origin=(0, 0, -cover_half - nose_radius))
        .polyline(trim_outline).close()
        .extrude(cover_height + nose_radius * 2))
body = base.union(cover).intersect(trim)

for row in range(pad_rows):
    fraction = row / (pad_rows - 1)
    pad_y = pad_first + (pad_last - pad_first) * fraction
    spread = pad_spacing * (0.97 + fraction * 0.075)
    pad_radius = pad_diameter * (0.5 if row in (0, pad_rows - 1) else 0.575)
    pads = (cq.Workplane('YZ', origin=(join_depth, 0, 0))
            .pushPoints([(pad_y, -spread), (pad_y, spread)])
            .circle(pad_radius).extrude(-(pad_projection + join_depth)))
    body = body.union(pads)

seat = (cq.Workplane('XZ', origin=(connector_x, -join_depth, connector_z))
        .rect(seat_width, seat_height)
        .extrude(-(connector_depth + join_depth)))
body = body.cut(seat)
post_centers = [(0, -connector_pitch / 2), (0, connector_pitch / 2)]
post_plane = cq.Workplane('XZ', origin=(connector_x, connector_depth + join_depth, connector_z))
posts = (post_plane.transformed(rotate=(0, 0, 90))
         .pushPoints([(-connector_pitch / 2, 0), (connector_pitch / 2, 0)])
         .polygon(stud_sides, stud_size)
         .extrude(connector_length + join_depth))
post_front = cq.Workplane('XZ', origin=(connector_x, -connector_projection, connector_z))
posts = (posts.copyWorkplane(post_front).pushPoints(post_centers)
         .hole(stud_bore, connector_length + join_depth * 2))
body = body.union(posts)


def shield_profile(radius, start_y):
    a = shield_pitch / 2
    b = shield_short / 2
    c = shield_long / 2
    return (cq.Workplane('XZ', origin=(connector_x, start_y, connector_z))
            .polyline([(-a, -b), (a, -c), (a, c), (-a, b)])
            .close().offset2D(radius))


shield_outer = (shield_profile(shield_radius, connector_depth + join_depth)
                .extrude(connector_length + join_depth))
shield_inner = (shield_profile(shield_radius - shield_wall, connector_depth + join_depth * 2)
                .extrude(connector_length + join_depth * 3))
shield = shield_outer.cut(shield_inner)
body = body.union(shield)

power_pocket = (cq.Workplane('XZ', origin=(power_x, -join_depth, power_z))
                .rect(power_width, power_height)
                .extrude(-(socket_depth + join_depth)))
body = body.cut(power_pocket)
insert = (cq.Workplane('XZ', origin=(power_x, socket_depth + join_depth, power_z))
          .rect(insert_width, insert_height)
          .extrude(socket_depth + join_depth))
socket_tool = (cq.Workplane('XZ', origin=(socket_x, -join_depth, power_z))
               .circle(socket_diameter / 2)
               .extrude(-(socket_depth + join_depth * 3)))
insert = insert.cut(socket_tool)
contact = (cq.Workplane('XZ', origin=(socket_x, socket_depth + join_depth, power_z))
           .circle(pin_diameter / 2)
           .extrude(socket_depth + join_depth))
result = body.union(insert).union(contact).clean()
'''
    code = "import cadquery as cq\n\n" + assignments + "\n" + geometry
    return code, linear_param_names
