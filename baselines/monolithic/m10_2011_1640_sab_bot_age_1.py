import math
import random


GEN_META = {
    "name": "m10_2011_1640_sab_bot_age_1",
    "seed_group": "natural",
    "target_tier": "natural",
    "seed_family": "2011-1640-sab-bot-age-1",
}


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    barrel_d = round(rng.uniform(143.0, 198.0), 4)
    land_r = barrel_d / 2.0
    barrel_l = round(barrel_d * rng.uniform(0.565, 0.715), 4)
    journal_d = round(barrel_d * rng.uniform(0.615, 0.745), 4)
    journal_l = round(barrel_d * rng.uniform(0.165, 0.225), 4)
    bore_d = round(journal_d * rng.uniform(0.355, 0.485), 4)
    flute_count = rng.choice((16, 17, 18, 19, 20, 21, 22))
    pitch_deg = 360.0 / flute_count
    flute_mouth_angle = round(pitch_deg * rng.uniform(0.665, 0.765), 5)
    flute_phase = round(flute_mouth_angle * rng.uniform(0.075, 0.285), 5)
    half_mouth = math.radians(flute_mouth_angle / 2.0)
    flute_center_r = land_r * rng.uniform(0.945, 0.978)
    flute_root_r = round(flute_center_r * math.sin(half_mouth), 4)
    tangent_r = flute_root_r / math.tan(half_mouth)
    land_width = land_r * math.radians(pitch_deg - flute_mouth_angle)
    edge_limit = min(
        land_width * 0.175,
        (land_r - tangent_r) * 0.31,
        flute_root_r * 0.115,
    )
    land_edge_r = round(edge_limit * rng.uniform(0.62, 0.94), 4)
    rim_height = round(barrel_d * rng.uniform(0.049, 0.067), 4)
    rim_face_d = round(barrel_d * rng.uniform(1.027, 1.052), 4)
    rim_shoulder_d = round(rim_face_d + barrel_d * rng.uniform(0.009, 0.024), 4)
    rim_lip_d = round(rim_shoulder_d + barrel_d * rng.uniform(0.083, 0.119), 4)
    rim_draft = round(rng.uniform(11.0, 18.0), 5)
    rim_bevel = round(rng.uniform(11.5, 18.5), 5)
    journal_chamfer = round(
        min(journal_l * 0.085, (journal_d - bore_d) * 0.055)
        * rng.uniform(0.48, 0.88),
        4,
    )
    bore_chamfer = round(
        min((journal_d - bore_d) * 0.035, rim_height * 0.19)
        * rng.uniform(0.52, 0.93),
        4,
    )

    parameters = {
        "journal_d": journal_d,
        "journal_l": journal_l,
        "bore_d": bore_d,
        "barrel_d": barrel_d,
        "barrel_l": barrel_l,
        "flute_count": flute_count,
        "flute_phase": flute_phase,
        "flute_root_r": flute_root_r,
        "flute_mouth_angle": flute_mouth_angle,
        "land_edge_r": land_edge_r,
        "rim_height": rim_height,
        "rim_face_d": rim_face_d,
        "rim_shoulder_d": rim_shoulder_d,
        "rim_lip_d": rim_lip_d,
        "rim_draft": rim_draft,
        "rim_bevel": rim_bevel,
        "journal_chamfer": journal_chamfer,
        "bore_chamfer": bore_chamfer,
    }

    linear_param_names = [
        "journal_d",
        "journal_l",
        "bore_d",
        "barrel_d",
        "barrel_l",
        "flute_root_r",
        "land_edge_r",
        "rim_height",
        "rim_face_d",
        "rim_shoulder_d",
        "rim_lip_d",
        "journal_chamfer",
        "bore_chamfer",
    ]

    header = "import cadquery as cq\nimport math\n\n"
    assignments = "\n".join(
        f"{name} = {value!r}" for name, value in parameters.items()
    )
    geometry = '''

land_r = barrel_d / 2.0
journal_r = journal_d / 2.0
bore_r = bore_d / 2.0
face_r = rim_face_d / 2.0
shoulder_r = rim_shoulder_d / 2.0
lip_r = rim_lip_d / 2.0
near_shoulder_y = journal_l + rim_height
far_shoulder_y = near_shoulder_y + barrel_l
far_face_y = far_shoulder_y + rim_height
half_mouth = math.radians(flute_mouth_angle / 2.0)
flute_pitch = 2.0 * math.pi / flute_count
phase_rad = math.radians(flute_phase)
center_r = flute_root_r / math.sin(half_mouth)
tangent_r = center_r * math.cos(half_mouth)
root_r = center_r - flute_root_r
reach_r = land_r + flute_root_r
land_width = land_r * (flute_pitch - 2.0 * half_mouth)
edge_round = min(land_edge_r, land_width * 0.19, (land_r - tangent_r) * 0.33)
bevel_slope = math.tan(math.radians(rim_bevel))
draft_slope = math.tan(math.radians(rim_draft))
lip_y = rim_height + (lip_r - face_r) * bevel_slope
blank_root_r = lip_r + lip_y * draft_slope
shoulder_run = blank_root_r - shoulder_r
shoulder_rise = shoulder_run * bevel_slope / (1.0 + bevel_slope * draft_slope)
shoulder_corner_r = blank_root_r - shoulder_rise * draft_slope
journal_break = min(journal_chamfer, journal_l * 0.1, (journal_r - bore_r) * 0.15)
bore_break = min(bore_chamfer, rim_height * 0.21, (journal_r - bore_r) * 0.12)


def axial_plane(y=0):
    return cq.Workplane("XZ", origin=(0, y, 0))


def polar(radius, angle):
    return radius * math.cos(angle), radius * math.sin(angle)


barrel_blank = axial_plane(near_shoulder_y).circle(land_r).extrude(-barrel_l)
flute_profile = axial_plane(near_shoulder_y - edge_round)
for index in range(flute_count):
    angle = phase_rad + index * flute_pitch
    left_angle = angle - half_mouth
    right_angle = angle + half_mouth
    flute_profile = (
        flute_profile.moveTo(*polar(reach_r, left_angle))
        .lineTo(*polar(tangent_r, left_angle))
        .threePointArc(polar(root_r, angle), polar(tangent_r, right_angle))
        .lineTo(*polar(reach_r, right_angle))
        .close()
    )

flute_tools = flute_profile.extrude(-(barrel_l + 2.0 * edge_round), combine=False)
barrel = barrel_blank.cut(flute_tools)
land_edges = [
    edge for edge in barrel.faces("%Plane").edges("|Y").vals()
    if abs(math.hypot(edge.Center().x, edge.Center().z) - land_r) < edge_round * 0.05
]
barrel = barrel.newObject(land_edges).fillet(edge_round)

rim_section = [
    (0, 0),
    (shoulder_r, 0),
    (shoulder_corner_r, shoulder_rise),
    (lip_r, lip_y),
    (face_r, rim_height),
    (0, rim_height),
]
rim = (
    cq.Workplane("XY")
    .polyline(rim_section)
    .close()
    .revolve(360, (0, 0), (0, rim_height))
)
near_rim = rim.mirror("XZ").translate((0, near_shoulder_y, 0))
far_rim = rim.translate((0, far_shoulder_y, 0))

journal = axial_plane().circle(journal_r).extrude(-journal_l)
journal = journal.faces("<Y").edges("%Circle").chamfer(journal_break)
blank = barrel.union(near_rim).union(far_rim).union(journal)
drilled = blank.copyWorkplane(axial_plane()).hole(bore_d)
bore_edges = [
    edge for edge in drilled.edges("%Circle").vals()
    if abs(edge.radius() - bore_r) < bore_break * 0.05
    and (
        abs(edge.Center().y) < bore_break * 0.05
        or abs(edge.Center().y - far_face_y) < bore_break * 0.05
    )
]
result = drilled.newObject(bore_edges).chamfer(bore_break)
'''
    code = header + assignments + geometry
    return code, linear_param_names
