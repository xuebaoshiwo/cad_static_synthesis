import random


GEN_META = {
    "name": "m17_bicycle_194",
    "seed_group": "hard_tier",
    "target_tier": "04_revolve_spoked_hub",
    "seed_family": "bicycle-194",
}


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    def draw(low, high):
        return round(rng.uniform(low, high), 4)

    radius = draw(46.0, 56.0)
    half_t = draw(0.465, 0.535) * radius
    wall = draw(0.155, 0.185) * radius
    heel_length = draw(1.87, 1.98) * radius
    stem_radius = draw(0.151, 0.174) * radius
    collar_radius = draw(0.227, 0.252) * radius
    dimensions = {
        "bow_radius": radius,
        "frame_half_t": half_t,
        "rim_wall": wall,
        "nose_flat_depth": draw(0.045, 0.072) * radius,
        "nose_bridge_depth": draw(0.298, 0.345) * radius,
        "heel_length": heel_length,
        "heel_return_depth": draw(0.185, 0.225) * radius,
        "heel_gap_width": draw(0.735, 0.845) * radius,
        "rim_round": draw(0.024, 0.035) * radius,
        "rail_projection": draw(0.082, 0.123) * radius,
        "rail_overhang": draw(0.045, 0.082) * radius,
        "rail_end_margin": draw(0.115, 0.165) * radius,
        "pocket_height": draw(1.15, 1.38) * half_t,
        "web_half_waist": draw(0.306, 0.335) * radius,
        "waist_round": draw(0.082, 0.112) * radius,
        "web_top_round": draw(0.168, 0.203) * radius,
        "web_bottom_round": draw(0.052, 0.077) * radius,
        "cross_radius": draw(1.17, 1.31) * radius,
        "nose_bore_d": draw(0.278, 0.355) * radius,
        "journal_radius": draw(0.228, 0.257) * radius,
        "stem_radius": stem_radius,
        "collar_radius": collar_radius,
        "collar_length": draw(0.235, 0.305) * radius,
        "pin_length": draw(0.225, 0.315) * radius,
    }
    linear_param_names = list(dimensions)
    assignments = [
        f"{name} = {round(value, 4)}"
        for name, value in dimensions.items()
    ]
    assignments.append(f"rail_window_count = {rng.choice((1, 1, 1, 2))}")
    code = "import cadquery as cq\nimport math\n\n" + "\n".join(assignments)
    code += '''

inner_radius = bow_radius - rim_wall
nose_y = bow_radius - nose_flat_depth
nose_inside_y = nose_y - nose_bridge_depth
heel_y = -heel_length
heel_inside_y = heel_y + heel_return_depth
half_gap = heel_gap_width / 2
frame_height = 2 * frame_half_t
rail_height = frame_height + 2 * rail_overhang
rail_start_y = heel_y + 0.32 * rim_wall
rail_end_y = -0.195 * bow_radius
rail_center_x = bow_radius + rail_projection / 2
pocket_start_y = rail_start_y + rail_end_margin
pocket_end_y = rail_end_y - rail_end_margin
window_separator = 0.78 * rail_end_margin
window_length = (pocket_end_y - pocket_start_y - (rail_window_count - 1) * window_separator) / rail_window_count
rear_cross_y = -1.425 * bow_radius
front_cross_y = -0.012 * bow_radius
rear_center_y = rear_cross_y - cross_radius
front_center_y = front_cross_y + cross_radius
rear_cross_slope = 0.26
front_cross_slope = 0.23
rear_flare_slope = 0.75
front_flare_slope = 0.54
rear_corner_y = -1.115 * bow_radius
front_corner_y = -0.248 * bow_radius
web_blank_half_width = bow_radius + 2 * web_top_round
web_flare_run = web_blank_half_width - web_half_waist
trim_half_width = (bow_radius + inner_radius) / 2
rear_journal_radius = journal_radius * 0.962
rear_journal_start_y = heel_y + 0.066 * bow_radius
rear_embed_y = rear_cross_y + rear_journal_radius
front_embed_y = front_cross_y - journal_radius
front_journal_end_y = 0.168 * bow_radius
collar_neck_y = heel_y - 0.395 * bow_radius
collar_end_y = collar_neck_y - collar_length
collar_round = min(0.068 * bow_radius, 0.78 * (collar_radius - stem_radius))
pin_radius = 0.805 * stem_radius
pin_end_y = collar_end_y - pin_length
cap_angle = math.asin(nose_y / bow_radius)
nose_half_width = bow_radius * math.cos(cap_angle)
cap_mid_x = bow_radius * math.cos(cap_angle / 2)
cap_mid_y = bow_radius * math.sin(cap_angle / 2)
rear_angle = math.atan(rear_cross_slope)
front_angle = math.atan(front_cross_slope)
rear_tx = cross_radius * math.sin(rear_angle)
rear_ty = rear_center_y + cross_radius * math.cos(rear_angle)
front_tx = cross_radius * math.sin(front_angle)
front_ty = front_center_y - cross_radius * math.cos(front_angle)
rear_trim_y = rear_ty - rear_cross_slope * (trim_half_width - rear_tx)
front_trim_y = front_ty + front_cross_slope * (trim_half_width - front_tx)
tolerance = bow_radius * 0.000002
cut_clearance = rim_round * 0.25


def plate_plane():
    return cq.Workplane('XY', origin=(0, 0, -frame_half_t))


def plate_box(x_min, x_max, y_min, y_max):
    return (plate_plane()
            .center((x_min + x_max) / 2, (y_min + y_max) / 2)
            .rect(x_max - x_min, y_max - y_min)
            .extrude(frame_height))


def level_edge(edge, z):
    bounds = edge.BoundingBox()
    return abs(edge.Center().z - z) < tolerance and bounds.zlen < tolerance


def round_edges(part, radius, predicate):
    return part.edges().filter(predicate).fillet(radius)


def round_plate_end(part, y):
    return round_edges(
        part, rim_round,
        lambda e: level_edge(e, frame_half_t) and abs(e.Center().y - y) < tolerance,
    )


def side_box(x, y_min, y_max, width, height):
    return (cq.Workplane('XY')
            .center(x, (y_min + y_max) / 2)
            .box(width, y_max - y_min, height))


outer_blank = (plate_plane()
               .moveTo(bow_radius, heel_y)
               .lineTo(bow_radius, 0)
               .threePointArc((cap_mid_x, cap_mid_y), (nose_half_width, nose_y))
               .lineTo(-nose_half_width, nose_y)
               .threePointArc((-cap_mid_x, cap_mid_y), (-bow_radius, 0))
               .lineTo(-bow_radius, heel_y)
               .close().extrude(frame_height))

aperture = (plate_plane()
            .moveTo(inner_radius, heel_y - rim_round)
            .lineTo(inner_radius, 0)
            .threePointArc((0, inner_radius), (-inner_radius, 0))
            .lineTo(-inner_radius, heel_y - rim_round)
            .close().extrude(frame_height))

frame = outer_blank.cut(aperture)
frame = round_edges(
    frame, rim_round,
    lambda e: level_edge(e, frame_half_t)
    and heel_y + tolerance < e.Center().y < nose_y - tolerance
    and all(abs(v.X) <= inner_radius + tolerance for v in e.Vertices()),
)

nose_bridge = plate_box(-bow_radius, bow_radius, nose_inside_y, nose_y)
nose_bridge = round_plate_end(nose_bridge, nose_inside_y).intersect(outer_blank)
right_return = plate_box(half_gap, bow_radius, heel_y, heel_inside_y)
left_return = plate_box(-bow_radius, -half_gap, heel_y, heel_inside_y)
right_return = round_plate_end(right_return, heel_inside_y)
left_return = round_plate_end(left_return, heel_inside_y)
frame = frame.union(nose_bridge).union(right_return).union(left_return)

web_side = [
    (web_blank_half_width, rear_corner_y - web_flare_run * rear_flare_slope),
    (web_half_waist, rear_corner_y),
    (web_half_waist, front_corner_y),
    (web_blank_half_width, front_corner_y + web_flare_run * front_flare_slope),
]
web_outline = web_side + [(-x, y) for x, y in reversed(web_side)]
web = plate_plane().polyline(web_outline).close().extrude(frame_height)


def web_flank(edge):
    x = abs(edge.Center().x)
    return web_half_waist - tolerance <= x < web_blank_half_width - tolerance


web = round_edges(
    web, web_top_round,
    lambda e: level_edge(e, frame_half_t) and web_flank(e),
)
web = round_edges(
    web, waist_round,
    lambda e: abs(abs(e.Center().x) - web_half_waist) < tolerance
    and e.BoundingBox().zlen > frame_half_t,
)
web = round_edges(
    web, web_bottom_round,
    lambda e: level_edge(e, -frame_half_t) and web_flank(e),
)

cross_faces = (plate_plane()
               .moveTo(trim_half_width, rear_trim_y)
               .lineTo(rear_tx, rear_ty)
               .threePointArc((0, rear_cross_y), (-rear_tx, rear_ty))
               .lineTo(-trim_half_width, rear_trim_y)
               .lineTo(-trim_half_width, front_trim_y)
               .lineTo(-front_tx, front_ty)
               .threePointArc((0, front_cross_y), (front_tx, front_ty))
               .lineTo(trim_half_width, front_trim_y)
               .close().extrude(frame_height))
cross_faces = round_edges(
    cross_faces, rim_round,
    lambda e: level_edge(e, frame_half_t)
    and abs(e.Center().x) < trim_half_width - tolerance,
)
body = frame.union(web.intersect(cross_faces))

for sign in (-1, 1):
    rail_x = sign * rail_center_x
    rail = side_box(rail_x, rail_start_y, rail_end_y, rail_projection, rail_height)
    for index in range(rail_window_count):
        window_start = pocket_start_y + index * (window_length + window_separator)
        window_end = window_start + window_length
        recess = side_box(
            rail_x, window_start, window_end,
            rail_projection + 2 * cut_clearance, pocket_height,
        )
        rail = rail.cut(recess)
    body = body.union(rail)

rear_profile = [
    (0, pin_end_y),
    (pin_radius, pin_end_y),
    (pin_radius, collar_end_y),
    (collar_radius, collar_end_y),
    (collar_radius, collar_neck_y),
    (stem_radius, collar_neck_y),
    (stem_radius, rear_journal_start_y),
    (rear_journal_radius, rear_journal_start_y),
    (rear_journal_radius, rear_embed_y),
    (0, rear_embed_y),
]
shaft = (cq.Workplane('XY')
         .polyline(rear_profile).close()
         .revolve(360, (0, 0), (0, bow_radius)))
shaft = round_edges(
    shaft, collar_round,
    lambda e: e.geomType() == 'CIRCLE'
    and abs(e.Center().y - collar_neck_y) < tolerance
    and abs(e.radius() - collar_radius) < tolerance,
)
front_journal = (cq.Workplane('XZ', origin=(0, front_journal_end_y, 0))
                 .circle(journal_radius)
                 .extrude(front_journal_end_y - front_embed_y))
body = body.union(shaft).union(front_journal)

drill_plane = cq.Plane(origin=(0, nose_y, 0), xDir=(1, 0, 0), normal=(0, 1, 0))
body = body.copyWorkplane(cq.Workplane(drill_plane)).hole(
    nose_bore_d, nose_bridge_depth + rim_round
)
result = body.clean()
'''
    return code, linear_param_names
