import random


GEN_META = {
    "name": "m15_cover_cutter_1",
    "seed_group": "hard_tier",
    "target_tier": "02_freeform_loft_spline",
    "seed_family": "cover-cutter-1",
}


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    def dimension(low, high):
        return round(rng.uniform(low, high), 4)

    half_width = dimension(11.65, 13.05)
    nose_length = dimension(115.0, 125.0)
    crown_height = dimension(19.65, 21.15)
    crown_radius = dimension(63.5, 72.5)
    side_reduction = dimension(2.25, 3.25)
    fall_start = dimension(0.415 * nose_length, 0.475 * nose_length)
    fall_drop = dimension(2.05, 2.85)
    nose_radius = dimension(2.65, 3.2)
    ramp_offset = dimension(8.45, 9.55)
    ramp_length = dimension(11.65, 13.15)
    heel_length = dimension(7.4, 8.65)
    seat_length = dimension(11.75, 13.25)
    sweep_radius = dimension(14.35, 16.25)
    groove_pitch = dimension(4.65, 5.45)
    groove_width = dimension(1.4, 1.9)
    groove_depth = dimension(0.88, 1.27)
    boss_width = dimension(17.0, min(19.1, 1.53 * half_width))
    boss_height = dimension(4.05, 4.95)
    boss_radius = dimension(2.65, 3.45)
    bore_diameter = dimension(7.05, 8.05)
    bore_depth = dimension(15.5, 17.35)
    mouth_chamfer = dimension(0.85, 1.3)
    ramp_angle = dimension(9.1, 11.65)
    boss_draft = dimension(11.5, 16.5)
    groove_count = rng.choice((3, 4, 4, 5, 6))

    linear = {
        "half_width": half_width,
        "nose_length": nose_length,
        "crown_height": crown_height,
        "crown_radius": crown_radius,
        "side_reduction": side_reduction,
        "fall_start": fall_start,
        "fall_drop": fall_drop,
        "nose_radius": nose_radius,
        "ramp_offset": ramp_offset,
        "ramp_length": ramp_length,
        "heel_length": heel_length,
        "seat_length": seat_length,
        "sweep_radius": sweep_radius,
        "groove_pitch": groove_pitch,
        "groove_width": groove_width,
        "groove_depth": groove_depth,
        "boss_width": boss_width,
        "boss_height": boss_height,
        "boss_radius": boss_radius,
        "bore_diameter": bore_diameter,
        "bore_depth": bore_depth,
        "mouth_chamfer": mouth_chamfer,
    }
    parameters = {
        **linear,
        "ramp_angle": ramp_angle,
        "boss_draft": boss_draft,
        "groove_count": groove_count,
    }
    linear_param_names = list(linear)
    assignments = "\n".join(f"{name} = {value!r}" for name, value in parameters.items())
    code = "import cadquery as cq\nimport math\n\n" + assignments + "\n" + '''
axis_z = crown_height - crown_radius
ramp_end = -ramp_offset
crest_y = ramp_end - ramp_length
heel_y = crest_y - heel_length
ramp_slope = math.tan(math.radians(ramp_angle))
bevel_slope = math.tan(math.radians(40))
flare_slope = math.tan(math.radians(50))
crest_r = crown_radius + ramp_slope * ramp_length
heel_r = crest_r - bevel_slope * heel_length
flare_root = heel_y + heel_r / flare_slope
heel_roll = min(0.32 * heel_length, 0.21 * half_width)
crest_roll = min(0.13 * ramp_length, 0.14 * half_width)
fall_run = nose_length - fall_start
fall_radius = (fall_run * fall_run + fall_drop * fall_drop) / (2 * fall_drop)
fall_center_r = crown_radius - fall_radius
side_origin = heel_y + 0.5 * heel_length
side_run = nose_length - side_origin
side_radius = (side_run * side_run + side_reduction * side_reduction) / (2 * side_reduction)
stock = 1.35 * nose_length
clearance = 0.04 * groove_depth
tolerance = 0.00002 * half_width
sweep_entry = math.radians(43)
sweep_exit = math.radians(5.4)
sweep_center_y = seat_length + sweep_radius * math.sin(sweep_entry)
sweep_center_z = -sweep_radius * math.cos(sweep_entry)
join_y = sweep_center_y - sweep_radius * math.sin(sweep_exit)
join_z = sweep_center_z + sweep_radius * math.cos(sweep_exit)
land_start = nose_length - 2.55 * nose_radius
bow_radius = (land_start - join_y) / math.sin(sweep_exit)
land_z = join_z + bow_radius * (1 - math.cos(sweep_exit))
bow_center_z = land_z - bow_radius
nose_side_sag = crown_radius - math.sqrt(crown_radius ** 2 - half_width ** 2)
end_clearance = crown_height - fall_drop - nose_side_sag - land_z
end_roll = min(nose_radius, 0.41 * end_clearance)
heel_slot_width = min(0.88 * groove_width, 0.13 * ramp_length)
heel_flank = 0.19 * groove_depth
first_slot = -0.5 * groove_pitch
bore_radius = bore_diameter / 2
point_height = bore_radius / math.tan(math.radians(59))
radial_plane = cq.Plane((0, 0, axis_z), (0, 1, 0), (1, 0, 0))
side_plane = cq.Plane((-stock, 0, 0), (0, 1, 0), (1, 0, 0))


def upper_arc(y, center_y, center_z, radius):
    return center_z + math.sqrt(radius * radius - (y - center_y) ** 2)


def side_width(y):
    return upper_arc(y, side_origin, half_width - side_radius, side_radius)


def ramp_radius(y):
    return crown_radius + ramp_slope * (ramp_end - y)


def fall_surface(y):
    return upper_arc(y, fall_start, fall_center_r, fall_radius)


def revolve_section(section):
    turned = section.close().revolve(360, (0, 0), (crown_radius, 0)).val()
    return turned.rotate((0, 0, axis_z), (0, crown_radius, axis_z), 90)


def ring_edges(shape, station, radius):
    return [edge for edge in shape.Edges()
            if edge.geomType() == 'CIRCLE'
            and abs(edge.BoundingBox().ymin - station) < tolerance
            and abs(edge.BoundingBox().ymax - station) < tolerance
            and abs(edge.Length() - 2 * math.pi * radius) < 10 * tolerance]


fall_mid = (fall_start + nose_length) / 2
outer_profile = (cq.Workplane(radial_plane)
                 .moveTo(heel_y, heel_r)
                 .lineTo(crest_y, crest_r)
                 .lineTo(ramp_end, crown_radius)
                 .lineTo(fall_start, crown_radius)
                 .threePointArc((fall_mid, fall_surface(fall_mid)),
                                (nose_length, crown_radius - fall_drop))
                 .lineTo(nose_length, 0)
                 .lineTo(flare_root, 0))
shell = revolve_section(outer_profile)
shell = shell.fillet(heel_roll, ring_edges(shell, heel_y, heel_r))
shell = shell.fillet(crest_roll, ring_edges(shell, crest_y, crest_r))
shell = shell.fillet(end_roll, ring_edges(shell, nose_length, crown_radius - fall_drop))

plan_start = heel_y - half_width
plan_end = nose_length + half_width
stations = [plan_start + (plan_end - plan_start) * i / 12 for i in range(13)]
right_side = [(side_width(y), y) for y in stations]
left_side = [(-side_width(y), y) for y in reversed(stations)]
plan = (cq.Workplane('XY', origin=(0, 0, -stock))
        .moveTo(*right_side[0])
        .spline(right_side[1:], includeCurrent=True)
        .lineTo(*left_side[0])
        .spline(left_side[1:], includeCurrent=True)
        .close().extrude(2 * stock).val())

sweep_mid = (seat_length + join_y) / 2
bow_mid = (join_y + land_start) / 2
lower_round_y = nose_length - end_roll
lower_round_z = land_z + end_roll
round_mid_y = lower_round_y + end_roll / math.sqrt(2)
round_mid_z = lower_round_z - end_roll / math.sqrt(2)
under_profile = (cq.Workplane(side_plane)
                 .moveTo(plan_start, 0)
                 .lineTo(seat_length, 0)
                 .threePointArc((sweep_mid, upper_arc(sweep_mid, sweep_center_y, sweep_center_z, sweep_radius)),
                                (join_y, join_z))
                 .threePointArc((bow_mid, upper_arc(bow_mid, land_start, bow_center_z, bow_radius)),
                                (land_start, land_z))
                 .lineTo(lower_round_y, land_z)
                 .threePointArc((round_mid_y, round_mid_z), (nose_length, lower_round_z))
                 .lineTo(nose_length, stock)
                 .lineTo(plan_start, stock)
                 .close())
under_mask = under_profile.extrude(2 * stock).val()
body = shell.intersect(under_mask).intersect(plan).clean()


def groove_tool(points):
    outer_r = crown_radius + half_width
    profile = (cq.Workplane(radial_plane)
               .polyline(points)
               .lineTo(points[-1][0], outer_r)
               .lineTo(points[0][0], outer_r))
    return revolve_section(profile)


for fraction in (0.31, 0.72):
    center_y = crest_y + fraction * ramp_length
    inner_start = center_y - heel_slot_width / 2
    inner_end = center_y + heel_slot_width / 2
    outer_start = inner_start - heel_flank
    outer_end = inner_end + heel_flank
    flank_extension = heel_flank * clearance / groove_depth
    lead_y = outer_start - flank_extension
    exit_y = outer_end + flank_extension
    slot_points = [(lead_y, ramp_radius(lead_y) + clearance),
                   (inner_start, ramp_radius(inner_start) - groove_depth),
                   (inner_end, ramp_radius(inner_end) - groove_depth),
                   (exit_y, ramp_radius(exit_y) + clearance)]
    body = body.cut(groove_tool(slot_points))

floor_radius = crown_radius - groove_depth
for index in range(groove_count):
    start_y = first_slot + index * groove_pitch
    stop_y = start_y + groove_width
    body = body.cut(groove_tool([(start_y, floor_radius), (stop_y, floor_radius)]))

boss = (cq.Workplane('XY')
        .rect(boss_width, boss_width)
        .extrude(-boss_height, taper=boss_draft).val())
boss_edges = [edge for edge in boss.Edges()
              if edge.BoundingBox().zlen > boss_height - tolerance]
boss = boss.fillet(boss_radius, boss_edges)
body = body.fuse(boss).clean()

bore_plane = cq.Plane((0, 0, -boss_height), (1, 0, 0), (0, 0, -1))
body = (cq.Workplane(bore_plane).newObject([body])
        .pushPoints([(0, 0)])
        .hole(bore_diameter, depth=bore_depth).val())
point_base = bore_depth - boss_height
point_overlap = 0.015 * bore_radius
point_tool = cq.Solid.makeCone(bore_radius, 0, point_height,
                               (0, 0, point_base), (0, 0, 1))
body = body.cut(point_tool).clean()
mouth_edges = [edge for edge in body.Edges()
               if edge.geomType() == 'CIRCLE'
               and abs(edge.BoundingBox().zmin + boss_height) < tolerance
               and abs(edge.BoundingBox().zmax + boss_height) < tolerance
               and abs(edge.Length() - math.pi * bore_diameter) < 10 * tolerance]
body = body.chamfer(mouth_chamfer, None, mouth_edges).clean()
result = body.Solids()[0]
'''
    return code, linear_param_names
