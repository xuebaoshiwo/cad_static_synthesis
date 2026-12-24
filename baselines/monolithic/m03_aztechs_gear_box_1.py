import math
import random


GEN_META = {
    "name": "m03_aztechs_gear_box_1",
    "seed_group": "natural",
    "target_tier": "natural",
    "seed_family": "aztechs-gear-box-1",
}


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    scale = rng.uniform(0.78, 1.32)
    plate_w = rng.uniform(135.0, 139.0)
    half_w = plate_w / 2.0
    plate_t = rng.uniform(5.4, 7.7)
    nose_r = rng.uniform(39.5, 41.5)
    flank_angle = round(rng.uniform(21.5, 25.0), 5)
    join_angle = flank_angle - rng.uniform(3.5, 7.0)
    nose_join_drop = nose_r * math.sin(math.radians(join_angle))
    slope = math.tan(math.radians(flank_angle))
    join_x = math.sqrt(nose_r**2 - nose_join_drop**2)
    outer_intercept = join_x + slope * nose_join_drop
    rail_w = rng.uniform(9.4, 11.0)
    inner_intercept = outer_intercept - rail_w * math.hypot(1.0, slope)
    inner_side = half_w - rail_w
    rail_corner_r = rng.uniform(2.4, min(4.4, rail_w * 0.43))
    web_w = rng.uniform(5.6, 8.2)
    lower_relief_r = rng.uniform(max(33.8, inner_intercept + 1.2), 37.0)
    upper_relief_r = rng.uniform(26.0, 29.5)
    main_bore_pitch = rng.uniform(86.0, 92.0)
    main_bore_d = rng.uniform(26.0, 32.0)
    side_bore_pitch = rng.uniform(61.0, 66.0)
    side_bore_y = main_bore_pitch + rng.uniform(22.0, 26.0)
    side_bore_d = rng.uniform(18.4, 23.0)
    side_gap = inner_side - side_bore_pitch / 2.0
    side_relief_r = rng.uniform(max(28.5, side_gap + 2.0), 32.5)
    head_y = side_bore_y + rng.uniform(28.0, 34.0)
    rim_hole_d = rng.uniform(4.4, 5.8)
    rim_hole_inset = rng.uniform(0.48, 0.55) * rail_w
    nose_hole_offset = nose_r - rng.uniform(6.0, 7.8)
    local_hole_d = rng.uniform(3.4, 4.6)
    local_rows = rng.choice((2, 2, 2, 3))
    local_half_height = rng.uniform(11.5, 14.0)
    local_pitch_y = 2.0 * local_half_height / (local_rows - 1)
    local_limit = math.sqrt(
        (lower_relief_r - local_hole_d / 2.0 - 1.8) ** 2
        - local_half_height**2
    )
    local_pitch_x = 2.0 * rng.uniform(23.8, min(27.5, local_limit))

    dimensions = {
        "plate_t": plate_t,
        "plate_w": plate_w,
        "head_y": head_y,
        "nose_r": nose_r,
        "nose_join_drop": nose_join_drop,
        "rail_corner_r": rail_corner_r,
        "rail_w": rail_w,
        "web_w": web_w,
        "lower_relief_r": lower_relief_r,
        "upper_relief_r": upper_relief_r,
        "side_relief_r": side_relief_r,
        "main_bore_d": main_bore_d,
        "main_bore_pitch": main_bore_pitch,
        "side_bore_d": side_bore_d,
        "side_bore_pitch": side_bore_pitch,
        "side_bore_y": side_bore_y,
        "rim_hole_d": rim_hole_d,
        "rim_hole_inset": rim_hole_inset,
        "nose_hole_offset": nose_hole_offset,
        "local_hole_d": local_hole_d,
        "local_pitch_x": local_pitch_x,
        "local_pitch_y": local_pitch_y,
    }
    linear_param_names = list(dimensions)
    assignments = [
        f"{name} = {round(value * scale, 5)}"
        for name, value in dimensions.items()
    ]
    assignments.extend([
        f"flank_angle = {flank_angle}",
        f"local_rows = {local_rows}",
    ])

    code = "import cadquery as cq\nimport math\n\n"
    code += "\n".join(assignments)
    code += '''

half_w = plate_w / 2.0
half_web = web_w / 2.0
flank_slope = math.tan(math.radians(flank_angle))
nose_join_y = -nose_join_drop
nose_join_x = math.sqrt(nose_r**2 - nose_join_drop**2)
outer_flank_x0 = nose_join_x - flank_slope * nose_join_y
shoulder_y = (half_w - outer_flank_x0) / flank_slope
inner_side_x = half_w - rail_w
inner_flank_x0 = outer_flank_x0 - rail_w * math.hypot(1.0, flank_slope)
inner_shoulder_y = (inner_side_x - inner_flank_x0) / flank_slope
inner_shoulder = (inner_side_x, inner_shoulder_y)
lower_center = (0, 0)
upper_center = (0, main_bore_pitch)
side_center = (side_bore_pitch / 2.0, side_bore_y)
web_bottom = (half_web, math.sqrt(lower_relief_r**2 - half_web**2))
web_top = (half_web, main_bore_pitch - math.sqrt(upper_relief_r**2 - half_web**2))
side_dx = inner_side_x - side_center[0]
side_top = (inner_side_x, side_bore_y - math.sqrt(side_relief_r**2 - side_dx**2))
flank_a = 1.0 + flank_slope**2
flank_b = inner_flank_x0 * flank_slope
flank_c = inner_flank_x0**2 - lower_relief_r**2
flank_tip_y = (-flank_b + math.sqrt(flank_b**2 - flank_a * flank_c)) / flank_a
flank_tip = (inner_flank_x0 + flank_slope * flank_tip_y, flank_tip_y)
rim_x = half_w - rim_hole_inset
rim_top_y = head_y - rim_hole_inset
nose_hole_y = -nose_hole_offset


def circle_crossings(center_a, radius_a, center_b, radius_b):
    ax, ay = center_a
    dx = center_b[0] - ax
    dy = center_b[1] - ay
    span = math.hypot(dx, dy)
    ux = dx / span
    uy = dy / span
    along = (radius_a**2 - radius_b**2 + span**2) / (2.0 * span)
    across = math.sqrt(radius_a**2 - along**2)
    base_x = ax + along * ux
    base_y = ay + along * uy
    first = (base_x - across * uy, base_y + across * ux)
    second = (base_x + across * uy, base_y - across * ux)
    return first, second


def arc_middle(center, start, end):
    cx, cy = center
    vx = start[0] - cx
    vy = start[1] - cy
    wx = end[0] - cx
    wy = end[1] - cy
    factor = math.hypot(vx, vy) / math.hypot(vx + wx, vy + wy)
    return (cx + factor * (vx + wx), cy + factor * (vy + wy))


arc_junction = min(
    circle_crossings(upper_center, upper_relief_r, side_center, side_relief_r),
    key=lambda point: point[1],
)
side_arc_mid = arc_middle(side_center, side_top, arc_junction)
upper_arc_mid = arc_middle(upper_center, arc_junction, web_top)
lower_arc_mid = arc_middle(lower_center, web_bottom, flank_tip)

plate = (
    cq.Workplane("XY")
    .moveTo(-nose_join_x, nose_join_y)
    .threePointArc((0, -nose_r), (nose_join_x, nose_join_y))
    .lineTo(half_w, shoulder_y)
    .lineTo(half_w, head_y)
    .lineTo(-half_w, head_y)
    .lineTo(-half_w, shoulder_y)
    .close()
    .extrude(plate_t)
)

rail_edges = plate.edges("|Z").filter(
    lambda edge: abs(edge.Center().x) > half_w - rail_w / 2.0
)
plate = rail_edges.fillet(rail_corner_r)

window = (
    cq.Workplane("XY")
    .moveTo(*flank_tip)
    .lineTo(*inner_shoulder)
    .lineTo(*side_top)
    .threePointArc(side_arc_mid, arc_junction)
    .threePointArc(upper_arc_mid, web_top)
    .lineTo(*web_bottom)
    .threePointArc(lower_arc_mid, flank_tip)
    .close()
    .extrude(plate_t)
)

plate = plate.cut(window).cut(window.mirror("YZ"))

drill_plane = cq.Workplane("XY", origin=(0, 0, plate_t))
main_points = [lower_center, upper_center]
side_points = [side_center, (-side_center[0], side_center[1])]
rim_points = [(x, y) for x in (-rim_x, rim_x) for y in (shoulder_y, rim_top_y)]
rim_points.append((0, nose_hole_y))

plate = plate.copyWorkplane(drill_plane).pushPoints(main_points).hole(main_bore_d)
plate = plate.copyWorkplane(drill_plane).pushPoints(side_points).hole(side_bore_d)
plate = plate.copyWorkplane(drill_plane).pushPoints(rim_points).hole(rim_hole_d)
result = plate.copyWorkplane(drill_plane).rarray(local_pitch_x, local_pitch_y, 2, local_rows).hole(local_hole_d)
'''
    return code, linear_param_names
