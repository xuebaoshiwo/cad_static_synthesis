import random


GEN_META = {
    "name": "m18_ac_switch_1",
    "seed_group": "hard_tier",
    "target_tier": "05_shell_cavity_housing",
    "seed_family": "ac-switch-1",
}


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    def draw(low, high):
        return round(rng.uniform(low, high), 4)

    case_length = draw(126.0, 154.0)
    case_width = draw(0.415 * case_length, 0.475 * case_length)
    case_depth = draw(0.585 * case_length, 0.705 * case_length)
    bezel_overhang = draw(0.205 * case_width, 0.255 * case_width)
    bezel_height = draw(0.119 * case_width, 0.155 * case_width)
    bezel_round = draw(1.22 * bezel_height, 1.44 * bezel_height)
    opening_inset = draw(0.078 * case_width, 0.102 * case_width)
    catch_width = draw(0.55 * case_width, 0.72 * case_width)
    catch_projection = draw(0.81 * bezel_overhang, 0.97 * bezel_overhang)
    catch_web = draw(0.105 * catch_projection, 0.145 * catch_projection)
    catch_crest_depth = draw(0.265 * case_depth, 0.365 * case_depth)
    rib_thickness = draw(0.075 * case_width, 0.105 * case_width)
    rib_projection = draw(0.076 * case_width, 0.103 * case_width)
    rib_depth = draw(0.165 * case_depth, 0.225 * case_depth)
    rocker_end_gap = draw(0.072 * case_width, 0.105 * case_width)
    rocker_side_gap = draw(0.019 * case_width, 0.032 * case_width)
    rocker_heel_height = draw(0.93 * bezel_height, 1.22 * bezel_height)
    blade_pitch = draw(0.285 * case_length, 0.345 * case_length)
    blade_thickness = draw(0.045 * case_width, 0.062 * case_width)
    blade_width = draw(0.485 * case_width, 0.585 * case_width)
    blade_projection = draw(0.545 * case_depth, 0.685 * case_depth)
    blade_hole_diameter = draw(0.285 * blade_width, 0.365 * blade_width)
    blade_tip_break = draw(0.125 * blade_width, 0.185 * blade_width)

    linear = {
        "case_length": case_length,
        "case_width": case_width,
        "case_depth": case_depth,
        "bezel_overhang": bezel_overhang,
        "bezel_height": bezel_height,
        "bezel_round": bezel_round,
        "opening_inset": opening_inset,
        "catch_width": catch_width,
        "catch_projection": catch_projection,
        "catch_web": catch_web,
        "catch_crest_depth": catch_crest_depth,
        "rib_thickness": rib_thickness,
        "rib_projection": rib_projection,
        "rib_depth": rib_depth,
        "rocker_end_gap": rocker_end_gap,
        "rocker_side_gap": rocker_side_gap,
        "rocker_heel_height": rocker_heel_height,
        "blade_pitch": blade_pitch,
        "blade_thickness": blade_thickness,
        "blade_width": blade_width,
        "blade_projection": blade_projection,
        "blade_hole_diameter": blade_hole_diameter,
        "blade_tip_break": blade_tip_break,
    }
    other = {
        "blade_angle": draw(13.5, 24.5),
        "rib_count": rng.choice((2, 2, 2, 3)),
    }
    assignments = "\n".join(
        f"{name} = {value}" for name, value in {**linear, **other}.items()
    )
    code = "import cadquery as cq\nimport math\n\n" + assignments + "\n\n" + _GEOMETRY
    return code, list(linear)


_GEOMETRY = '''half_length = case_length / 2
half_width = case_width / 2
case_bottom = -case_depth
bezel_length = case_length + 2 * bezel_overhang
bezel_width = case_width + 2 * bezel_overhang
opening_length = case_length - 2 * opening_inset
opening_width = case_width - 2 * opening_inset
rocker_length = opening_length - 2 * rocker_end_gap
rocker_width = opening_width - 2 * rocker_side_gap
rocker_edge_round = min(rocker_side_gap * 0.68, rocker_heel_height * 0.145)
catch_top_gap = catch_projection * 0.25
catch_relief_depth = case_depth - (case_depth - catch_crest_depth) * 0.31
rib_shoulder_depth = rib_depth * 0.21
rib_round = min(rib_projection * 0.88, rib_depth * 0.29)
rib_span = case_length * 0.56
seat_depth = blade_thickness * 0.52
seat_clearance = blade_thickness * 0.38
blade_hole_depth = blade_projection * 0.59

body = cq.Workplane("XY").rect(case_length, case_width).extrude(-case_depth)

crest_x = half_length + catch_projection
top_inner_x = half_length + catch_top_gap
top_outer_x = top_inner_x + catch_web
lower_slope = catch_projection / (case_depth - catch_crest_depth)
web_offset = catch_web * math.hypot(1, lower_slope)
inner_crest_x = crest_x - web_offset
relief_x = half_length + lower_slope * (case_depth - catch_relief_depth) - web_offset
catch_outline = [
    (half_length, case_bottom),
    (crest_x, -catch_crest_depth),
    (top_outer_x, 0),
    (top_inner_x, 0),
    (inner_crest_x, -catch_crest_depth),
    (relief_x, -catch_relief_depth),
    (half_length, -catch_relief_depth),
]
catch = (
    cq.Workplane("XZ")
    .polyline(catch_outline)
    .close()
    .extrude(catch_width / 2, both=True)
)
body = body.union(catch).union(catch.mirror("YZ"))

rib_outer_y = half_width + rib_projection
rib_outline = [
    (half_width, 0),
    (rib_outer_y, 0),
    (rib_outer_y, -rib_shoulder_depth),
    (half_width, -rib_depth),
]
rib = (
    cq.Workplane("YZ")
    .polyline(rib_outline)
    .close()
    .extrude(rib_thickness / 2, both=True)
)
shoulder_edges = [
    edge for edge in rib.edges("|X").vals()
    if abs(edge.Center().z + rib_shoulder_depth) < rib_shoulder_depth * 0.001
]
rib = rib.newObject(shoulder_edges).fillet(rib_round)
back_rib = rib.mirror("XZ")
for index in range(rib_count):
    rib_x = rib_span * (index / (rib_count - 1) - 0.5)
    body = body.union(rib.translate((rib_x, 0, 0)))
    body = body.union(back_rib.translate((rib_x, 0, 0)))

roll_overrun = bezel_round - bezel_height
roll_inset = math.sqrt(bezel_round ** 2 - roll_overrun ** 2)
roll_growth = bezel_round - roll_inset
roll_length = bezel_length + 2 * roll_growth
roll_width = bezel_width + 2 * roll_growth
roll_blank_depth = 2 * bezel_round
roll_base_z = bezel_height - roll_blank_depth
roll_blank = (
    cq.Workplane("XY", origin=(0, 0, roll_base_z))
    .rect(roll_length, roll_width)
    .extrude(roll_blank_depth)
)
long_roll = roll_blank.faces(">Z").edges("|X").fillet(bezel_round)
short_roll = roll_blank.faces(">Z").edges("|Y").fillet(bezel_round)
bezel_slab = cq.Workplane("XY").rect(roll_length, roll_width).extrude(bezel_height)
bezel = long_roll.intersect(short_roll).intersect(bezel_slab)
bezel_opening = (
    cq.Workplane("XY", origin=(0, 0, -bezel_height))
    .rect(opening_length, opening_width)
    .extrude(3 * bezel_height)
)
bezel = bezel.cut(bezel_opening)
body = body.union(bezel)

left_x = -rocker_length / 2
right_x = rocker_length / 2
sweep_angle = math.radians(25)
nose_angle = math.radians(65)
sweep_run = rocker_length * 0.71
nose_run = rocker_length - sweep_run
sweep_radius = sweep_run / math.sin(sweep_angle)
sweep_center_z = rocker_heel_height + sweep_radius
join_x = left_x + sweep_run
join_z = sweep_center_z - sweep_radius * math.cos(sweep_angle)
nose_radius = nose_run / (math.sin(sweep_angle) + math.sin(nose_angle))
nose_center_x = join_x + nose_radius * math.sin(sweep_angle)
nose_center_z = join_z - nose_radius * math.cos(sweep_angle)
right_z = nose_center_z + nose_radius * math.cos(nose_angle)
sweep_mid_angle = sweep_angle / 2
nose_mid_angle = (sweep_angle - nose_angle) / 2
sweep_midpoint = (
    left_x + sweep_radius * math.sin(sweep_mid_angle),
    sweep_center_z - sweep_radius * math.cos(sweep_mid_angle),
)
nose_midpoint = (
    nose_center_x - nose_radius * math.sin(nose_mid_angle),
    nose_center_z + nose_radius * math.cos(nose_mid_angle),
)
rocker = (
    cq.Workplane("XZ")
    .moveTo(left_x, 0)
    .lineTo(left_x, rocker_heel_height)
    .threePointArc(sweep_midpoint, (join_x, join_z))
    .threePointArc(nose_midpoint, (right_x, right_z))
    .lineTo(right_x, 0)
    .close()
    .extrude(rocker_width / 2, both=True)
)
rocker = rocker.edges("%CIRCLE").fillet(rocker_edge_round)
body = body.union(rocker)

angle = math.radians(blade_angle)
stock_half_x = blade_thickness * math.cos(angle) / 2
stock_half_y = blade_thickness * math.sin(angle) / 2
run_half_x = blade_width * math.sin(angle) / 2
run_half_y = blade_width * math.cos(angle) / 2
blade_extent_x = stock_half_x + run_half_x
blade_extent_y = stock_half_y + run_half_y
seat_width = 2 * (blade_extent_x + seat_clearance)
seat_length = 2 * (blade_extent_y + seat_clearance)
seat_margin = opening_inset * 0.86
outer_blade_x = half_length - seat_margin - seat_width / 2
inner_blade_x = outer_blade_x - blade_pitch
empty_seat_x = -outer_blade_x
seat_centers = [(empty_seat_x, 0), (inner_blade_x, 0), (outer_blade_x, 0)]
seats = (
    cq.Workplane("XY", origin=(0, 0, case_bottom - seat_depth))
    .pushPoints(seat_centers)
    .rect(seat_width, seat_length)
    .extrude(2 * seat_depth)
)
body = body.cut(seats)

tip_z = case_bottom - blade_projection
blade = (
    cq.Workplane("XY", origin=(0, 0, tip_z))
    .rect(blade_thickness, blade_width)
    .extrude(blade_projection + 2 * seat_depth)
)
blade = blade.faces("<Z").edges("|X").chamfer(blade_tip_break)
hole_center_z = case_bottom - blade_hole_depth
blade_face = cq.Workplane("YZ", origin=(blade_thickness / 2, 0, hole_center_z))
blade = blade.copyWorkplane(blade_face).hole(blade_hole_diameter)
blade = blade.rotate((0, 0, 0), (0, 0, blade_thickness), blade_angle)
for blade_x in (inner_blade_x, outer_blade_x):
    body = body.union(blade.translate((blade_x, 0, 0)))

result = body.clean()
'''
