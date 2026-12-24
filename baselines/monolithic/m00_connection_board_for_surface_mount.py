import random


GEN_META = {
    "name": "m00_connection_board_for_surface_mount",
    "seed_group": "natural",
    "target_tier": "natural",
    "seed_family": "connection-board-for-surface-mounting-5",
}


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    def draw(lo, hi):
        return round(rng.uniform(lo, hi), 5)

    shaft_r = draw(2.02, 2.53)
    foot_t = draw(2.04, 2.55)
    collar_r = draw(6.32, 7.36)
    root_r = draw(1.26, 1.77)
    ring_clearance = draw(0.10, 0.23)
    ring_wall = draw(1.02, 1.32)
    ring_out = shaft_r + ring_clearance + ring_wall
    boss_r = draw(max(4.55, ring_out + 0.85), 5.38)
    shaft_z = draw(max(10.68, foot_t + root_r + boss_r + 1.72), 12.48)
    slot_w = draw(4.86, 5.86)
    slot_pitch = draw(1.65, 2.82)
    notch_gap = draw(0.64, 1.05)
    inner_land = draw(2.42, 3.35)
    outer_land = draw(1.08, 1.65)
    foot_depth = draw(max(12.65, slot_w + slot_pitch + 5.12), 15.18)
    ring_len = draw(1.04, 1.46)
    boss_len = draw(4.87, 6.12)
    tip_ext = draw(0.78, 1.16)

    params = {
        "shaft_r": shaft_r,
        "shaft_z": shaft_z,
        "collar_start": draw(79.5, 94.5),
        "collar_r": collar_r,
        "foot_t": foot_t,
        "foot_depth": foot_depth,
        "front_offset": draw(0.12, 0.42),
        "notch_gap": notch_gap,
        "root_r": root_r,
        "corner_r": draw(1.15, 1.72),
        "slot_w": slot_w,
        "slot_pitch": slot_pitch,
        "inner_land": inner_land,
        "outer_land": outer_land,
        "ring_clearance": ring_clearance,
        "ring_wall": ring_wall,
        "ring_len": ring_len,
        "split_h": draw(0.46, 0.74),
        "boss_r": boss_r,
        "boss_len": boss_len,
        "edge_break": draw(0.22, 0.36),
        "relief_h": draw(0.96, 1.46),
        "relief_depth": draw(1.22, 1.88),
        "tip_ext": tip_ext,
    }
    split_hand = rng.choice((-1, 1))
    linear_param_names = list(params)
    assignments = "\n".join(f"{name} = {value}" for name, value in params.items())
    code = "import cadquery as cq\n\n" + assignments
    code += f"\nsplit_hand = {split_hand}\n"
    code += '''
collar_t = foot_t
shoulder = collar_start + collar_t
heel_r = foot_t + root_r
heel = shoulder + root_r
front = collar_start + front_offset
rear = front + foot_depth
notch = collar_r + notch_gap
slot_x = notch + inner_land + slot_w / 2
slot_y = (front + rear) / 2
foot_w = slot_x + slot_w / 2 + outer_land
slot_length = slot_pitch + slot_w
ring_in = shaft_r + ring_clearance
ring_out = ring_in + ring_wall
boss_start = shoulder + ring_len
boss_end = boss_start + boss_len
tip = boss_end + tip_ext
padding = foot_t / 2
selection_tol = foot_t / 1000


def axial_plane(y):
    return cq.Workplane(cq.Plane((0, y, shaft_z), (1, 0, 0), (0, 1, 0)))


def block(x0, y0, z0, x1, y1, z1):
    return cq.Workplane("XY", origin=(x0, y0, z0)).box(
        x1 - x0, y1 - y0, z1 - z0, centered=(False, False, False)
    )


def near(a, b):
    return abs(a - b) < selection_tol


outline = [
    (-foot_w, front),
    (-notch, front),
    (-notch, heel),
    (notch, heel),
    (notch, front),
    (foot_w, front),
    (foot_w, rear),
    (-foot_w, rear),
]
foot = cq.Workplane("XY").polyline(outline).close().extrude(foot_t)
foot = foot.edges("|Z").filter(
    lambda edge: not near(edge.Center().y, heel)
).fillet(corner_r)
slots = (
    cq.Workplane("XY", origin=(0, 0, -padding))
    .pushPoints([(-slot_x, slot_y), (slot_x, slot_y)])
    .slot2D(slot_length, slot_w, 90)
    .extrude(foot_t + 2 * padding)
)
foot = foot.cut(slots)

neck_blank = block(-collar_r, collar_start, 0, collar_r, rear, shaft_z)
neck_blank = neck_blank.edges("|X").filter(
    lambda edge: near(edge.Center().y, collar_start) and near(edge.Center().z, 0)
).fillet(heel_r)
neck_window = block(
    -collar_r - padding, shoulder, foot_t,
    collar_r + padding, rear + padding, shaft_z + padding
)
neck_blank = neck_blank.cut(neck_window)
neck_blank = neck_blank.edges("|X").filter(
    lambda edge: near(edge.Center().y, shoulder) and near(edge.Center().z, foot_t)
).fillet(root_r)
neck_limit = block(
    -collar_r - padding, collar_start - padding, -padding,
    collar_r + padding, heel + padding, shaft_z + padding
)
neck = neck_blank.intersect(neck_limit)

crown_blank = axial_plane(collar_start).circle(collar_r).extrude(collar_t)
crown_limit = block(
    -collar_r - padding, collar_start - padding, shaft_z,
    collar_r + padding, shoulder + padding, shaft_z + collar_r + padding
)
crown = crown_blank.intersect(crown_limit)
support = foot.union(neck).union(crown)

ring = axial_plane(shoulder).circle(ring_out).circle(ring_in).extrude(ring_len)
ring = ring.rotate((0, shoulder, shaft_z), (0, boss_start, shaft_z), 180)
split_start = shoulder - padding
split_end = boss_start + padding
split_mid = (shoulder + boss_start) / 2
split_z0 = shaft_z + split_hand * (split_mid - split_start)
split_z1 = shaft_z + split_hand * (split_mid - split_end)
split_profile = [
    (split_start, split_z0 - split_h / 2),
    (split_start, split_z0 + split_h / 2),
    (split_end, split_z1 + split_h / 2),
    (split_end, split_z1 - split_h / 2),
]
split_tool = cq.Workplane("YZ").polyline(split_profile).close().extrude(ring_out + padding)
ring = ring.cut(split_tool)

boss = axial_plane(boss_start).circle(boss_r).extrude(boss_len)
boss = boss.edges("%Circle").chamfer(edge_break)
relief = block(
    -boss_r - padding, boss_end - relief_depth, shaft_z - relief_h / 2,
    boss_r + padding, boss_end + padding, shaft_z + relief_h / 2
)
boss = boss.cut(relief)

end_unit = support.union(ring).union(boss)
rod = axial_plane(-tip).circle(shaft_r).extrude(2 * tip)
rod = rod.edges("%Circle").chamfer(edge_break)
opposite_unit = end_unit.mirror("XZ")
result = rod.union(end_unit).union(opposite_unit).clean()
'''
    return code, linear_param_names
