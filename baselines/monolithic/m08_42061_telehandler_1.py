import random


GEN_META = {
    "name": "m08_42061_telehandler_1",
    "seed_group": "natural",
    "target_tier": "natural",
    "seed_family": "42061-telehandler-1",
}


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    eye_od = rng.uniform(56.0, 79.0)
    eye_pitch = eye_od * rng.uniform(2.045, 2.195)
    bore_d = eye_od * rng.uniform(0.555, 0.625)
    seat_d = eye_od * rng.uniform(0.735, 0.805)
    window_h = eye_od * rng.uniform(0.645, 0.735)
    roof_thickness = (eye_od - window_h) / 2.0
    seat_depth = roof_thickness * rng.uniform(0.55, 0.79)
    middle_boss_d = eye_od * rng.uniform(0.925, 0.995)
    middle_web_w = eye_od * rng.uniform(0.655, 0.755)
    middle_web_l = eye_od * rng.uniform(0.815, 0.895)
    window_fillet = eye_od * rng.uniform(0.017, 0.032)
    edge_round = eye_od * rng.uniform(0.0085, 0.0145)
    collar_d = eye_od * rng.uniform(0.735, 0.805)
    collar_h = eye_od * rng.uniform(0.085, 0.125)
    spigot_d = eye_od * rng.uniform(0.555, 0.625)
    lip_overhang = eye_od * rng.uniform(0.014, 0.025)
    tip_d = spigot_d + 2.0 * lip_overhang
    spigot_h = eye_od * rng.uniform(0.905, 1.105)
    tip_h = eye_od * rng.uniform(0.085, 0.125)
    socket_d = spigot_d * rng.uniform(0.595, 0.705)
    split_w = spigot_d * rng.uniform(0.135, 0.205)
    split_depth = spigot_h * rng.uniform(0.365, 0.485)
    lip_lower_round = lip_overhang * rng.uniform(0.52, 0.81)
    split_angle = rng.choice((0, 30, 45, 60, 90))
    alternate_split = rng.choice((0, 1))

    parameters = {
        "eye_pitch": eye_pitch,
        "eye_od": eye_od,
        "bore_d": bore_d,
        "seat_d": seat_d,
        "seat_depth": seat_depth,
        "window_h": window_h,
        "middle_boss_d": middle_boss_d,
        "middle_web_w": middle_web_w,
        "middle_web_l": middle_web_l,
        "window_fillet": window_fillet,
        "edge_round": edge_round,
        "collar_d": collar_d,
        "collar_h": collar_h,
        "spigot_d": spigot_d,
        "tip_d": tip_d,
        "spigot_h": spigot_h,
        "tip_h": tip_h,
        "socket_d": socket_d,
        "split_w": split_w,
        "split_depth": split_depth,
        "lip_lower_round": lip_lower_round,
    }

    linear_param_names = list(parameters)
    assignments = [
        f"{name} = {value:.6f}" for name, value in parameters.items()
    ]
    assignments.extend(
        [
            f"split_angle = {split_angle}",
            f"alternate_split = {alternate_split}",
        ]
    )

    geometry = '''
body_side = eye_od / 2.0
body_span = eye_pitch + eye_od
eye_x = (-eye_pitch / 2.0, eye_pitch / 2.0)
eye_points = [(x, 0) for x in eye_x]
half_window = window_h / 2.0
lip_base = spigot_h - tip_h
stem_h = lip_base - collar_h
cut_margin = eye_od / 10.0
window_cut_depth = eye_od + 2.0 * cut_margin
window_origin = (0, body_side + cut_margin, 0)
split_span = tip_d + 2.0 * cut_margin

xy_blank = (
    cq.Workplane("XY", origin=(0, 0, -body_side))
    .slot2D(body_span, eye_od)
    .extrude(eye_od)
)
xz_blank = (
    cq.Workplane("XZ", origin=(0, body_side, 0))
    .slot2D(body_span, eye_od)
    .extrude(eye_od)
)
body = xy_blank.union(xz_blank)
body = body.edges().fillet(edge_round)

window_blank = (
    cq.Workplane("XZ", origin=window_origin)
    .rect(eye_pitch, window_h)
    .extrude(window_cut_depth)
)
end_walls = (
    cq.Workplane("XZ", origin=window_origin)
    .pushPoints(eye_points)
    .circle(body_side)
    .extrude(window_cut_depth)
)
window = window_blank.cut(end_walls)
window = window.edges("|Y").fillet(window_fillet)
body = body.cut(window)

boss_plane = cq.Workplane("XY", origin=(0, 0, -half_window))
round_core = boss_plane.circle(middle_boss_d / 2.0).extrude(window_h)
flat_limit = (
    cq.Workplane("XY", origin=(0, 0, -half_window))
    .rect(middle_boss_d + cut_margin, middle_web_l)
    .extrude(window_h)
)
web = (
    cq.Workplane("XY", origin=(0, 0, -half_window))
    .rect(middle_web_w, middle_web_l)
    .extrude(window_h)
)
middle_boss = round_core.intersect(flat_limit).union(web)
body = body.union(middle_boss)

for sign in (-1, 1):
    lateral_plane = cq.Plane(
        (0, sign * body_side, 0),
        (1, 0, 0),
        (0, sign, 0),
    )
    body = (
        cq.Workplane(lateral_plane, obj=body.val())
        .pushPoints(eye_points)
        .cboreHole(bore_d, seat_d, seat_depth, depth=eye_od + cut_margin)
    )

for sign in (-1, 1):
    axial_plane = cq.Plane(
        (0, 0, sign * body_side),
        (1, 0, 0),
        (0, 0, sign),
    )
    body = (
        cq.Workplane(axial_plane, obj=body.val())
        .pushPoints([(0, 0)])
        .cboreHole(bore_d, seat_d, seat_depth, depth=eye_od + cut_margin)
    )

def split_spigot():
    collar = (
        cq.Workplane("XY")
        .circle(collar_d / 2.0)
        .extrude(collar_h)
    )
    collar = collar.faces(">Z").edges().fillet(edge_round)
    stem = (
        cq.Workplane("XY", origin=(0, 0, collar_h))
        .circle(spigot_d / 2.0)
        .extrude(stem_h)
    )
    lip = (
        cq.Workplane("XY", origin=(0, 0, lip_base))
        .circle(tip_d / 2.0)
        .extrude(tip_h)
    )
    lip = lip.faces("<Z").edges().fillet(lip_lower_round)
    pin = collar.union(stem).union(lip)
    pin = (
        pin.faces(">Z")
        .workplane()
        .hole(socket_d, depth=spigot_h + cut_margin)
    )
    pin = pin.faces(">Z").edges().fillet(edge_round)
    split_tool = (
        cq.Workplane("YZ", origin=(-split_span / 2.0, 0, spigot_h))
        .slot2D(2.0 * split_depth, split_w, 90)
        .extrude(split_span)
    )
    return pin.cut(split_tool)

upper_pin = split_spigot()
lower_pin = upper_pin.mirror("XY")
assembly = body

for sign in (-1, 1):
    pin = upper_pin if sign > 0 else lower_pin
    for index, x in enumerate(eye_x):
        angle = split_angle + index * alternate_split * 90
        oriented_pin = pin.rotate((0, 0, 0), (0, 0, body_side), angle)
        placed_pin = oriented_pin.translate((x, 0, sign * body_side))
        assembly = assembly.union(placed_pin)

result = assembly.clean()
'''

    code = "import cadquery as cq\n\n" + "\n".join(assignments) + "\n" + geometry
    return code, linear_param_names
