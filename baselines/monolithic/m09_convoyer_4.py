import random


GEN_META = {
    "name": "m09_convoyer_4",
    "seed_group": "natural",
    "target_tier": "natural",
    "seed_family": "convoyer-4",
}


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    radius = rng.uniform(68.0, 112.0)

    def length(lo: float, hi: float) -> float:
        return round(radius * rng.uniform(lo, hi), 5)

    dimensions = {
        "flange_r": round(radius, 5),
        "waist_recess": length(0.006, 0.018),
        "base_r": length(0.918, 0.940),
        "flange_t": length(0.112, 0.140),
        "waist_t": length(0.112, 0.140),
        "base_shoulder": length(0.450, 0.475),
        "base_depth": length(1.025, 1.115),
        "base_chamfer": length(0.030, 0.048),
        "crown_h": length(0.435, 0.530),
        "crown_chamfer": length(0.023, 0.038),
        "crown_relief_r": length(0.615, 0.632),
        "scallop_r": length(0.446, 0.480),
        "scallop_pitch_r": length(0.790, 0.815),
        "bore_r": length(0.518, 0.535),
        "bore_step": length(0.255, 0.295),
        "key_width": length(0.255, 0.300),
        "key_end": length(0.568, 0.585),
        "lower_flat": length(0.020, 0.030),
        "blind_r": length(0.050, 0.063),
        "blind_depth": length(0.388, 0.410),
        "cross_pitch": length(0.662, 0.673),
        "cross_depth": length(0.695, 0.735),
        "cross_r": length(0.098, 0.109),
    }
    angles = {
        "cut_angle": round(rng.uniform(1.5, 4.5), 5),
        "drill_angle": rng.choice((118, 120, 125, 130, 135)),
    }

    linear_param_names = list(dimensions)
    assignments = "\n".join(
        f"{name} = {value}" for name, value in {**dimensions, **angles}.items()
    )

    code = "import cadquery as cq\nimport math\n\n" + assignments + "\n\n" + '''waist_r = flange_r - waist_recess
waist_depth = flange_t + waist_t
waist_bottom = -waist_depth
lower_bore_r = bore_r - flange_r * 0.012
upper_flat = lower_flat + flange_r * 0.006
front_shelf = waist_depth - waist_t * 0.22
flat_step = waist_depth + waist_t * 0.28
scallop_phase = cut_angle + 74.0
blind_pitch = scallop_pitch_r
counterbore_r = cross_r + flange_r * 0.069
counterbore_wall = flange_r * 0.305
reach = flange_r * 2.0
clearance = flange_r * 0.025
angle = math.radians(cut_angle)
along = cq.Vector(math.cos(angle), math.sin(angle), 0)
across = cq.Vector(-math.sin(angle), math.cos(angle), 0)
tip_h = blind_r / math.tan(math.radians(drill_angle * 0.5))

section = [
    (0, -base_depth),
    (base_r, -base_depth),
    (base_r, -base_shoulder),
    (flange_r, -base_shoulder),
    (flange_r, waist_bottom),
    (waist_r, waist_bottom),
    (waist_r, -flange_t),
    (flange_r, -flange_t),
    (flange_r, crown_h),
    (0, crown_h),
]
body = cq.Workplane("XZ").polyline(section).close().revolve(360)
body = body.faces(">Z").edges().chamfer(crown_chamfer)
body = body.faces("<Z").edges().chamfer(base_chamfer)

scallops = (
    cq.Workplane("XY")
    .polarArray(scallop_pitch_r, scallop_phase, 360, 4)
    .circle(scallop_r)
    .extrude(crown_h + clearance)
)
body = body.cut(scallops)
crown_relief = cq.Workplane("XY").circle(crown_relief_r).extrude(crown_h + clearance)
body = body.cut(crown_relief)

bore_plane = cq.Workplane("XY", origin=(0, 0, -bore_step))
upper_bore = bore_plane.circle(bore_r).extrude(bore_step + clearance)
body = body.cut(upper_bore)
lower_bore = (
    cq.Workplane("XY", origin=(0, 0, -bore_step))
    .circle(lower_bore_r)
    .extrude(bore_step - base_depth - clearance)
)
body = body.cut(lower_bore)
keyway = (
    cq.Workplane("XY", origin=(0, 0, clearance))
    .center(0, key_end * 0.5)
    .rect(key_width, key_end)
    .extrude(-base_depth - clearance * 2.0)
)
body = body.cut(keyway)

for offset, top, bottom in (
    (upper_flat, -front_shelf, -flat_step),
    (lower_flat, -flat_step, -base_depth - clearance),
):
    front_clearance = (
        cq.Workplane("XY", origin=(0, 0, bottom))
        .center(0, offset - reach * 0.5)
        .rect(reach * 2.0, reach)
        .extrude(top - bottom)
        .rotate((0, 0, 0), (0, 0, flange_r), cut_angle)
    )
    body = body.cut(front_clearance)

drill_points = [
    (pitch * along.x, pitch * along.y)
    for pitch in (-blind_pitch, blind_pitch)
]
body = (
    body.copyWorkplane(cq.Workplane("XY"))
    .pushPoints(drill_points)
    .hole(blind_r * 2.0, blind_depth)
)
for x, y in drill_points:
    drill_tip = cq.Solid.makeCone(
        blind_r, 0, tip_h, (x, y, -blind_depth), (0, 0, -1)
    )
    body = body.cut(drill_tip)

cross_origin = across * reach + cq.Vector(0, 0, -cross_depth)
cross_plane = cq.Plane(origin=cross_origin, xDir=along, normal=across)
cross_points = [(-cross_pitch, 0), (cross_pitch, 0)]
result = (
    body.copyWorkplane(cq.Workplane(cross_plane))
    .pushPoints(cross_points)
    .cboreHole(
        cross_r * 2.0,
        counterbore_r * 2.0,
        reach - counterbore_wall,
        reach + clearance,
    )
)
'''
    return code, linear_param_names
