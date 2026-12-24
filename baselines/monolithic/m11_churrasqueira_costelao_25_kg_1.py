import random


GEN_META = {
    "name": "m11_churrasqueira_costelao_25_kg_1",
    "seed_group": "natural",
    "target_tier": "natural",
    "seed_family": "churrasqueira-costelao-25-kg-1",
}


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    def dimension(low: float, high: float) -> float:
        return round(rng.uniform(low, high), 4)

    web_length = dimension(104.0, 143.0)
    web_width = dimension(0.825 * web_length, 0.925 * web_length)
    web_thickness = dimension(0.455 * web_length, 0.545 * web_length)
    pad_width = dimension(0.260 * web_width, 0.315 * web_width)
    pad_length = dimension(0.225 * web_length, 0.275 * web_length)
    pad_height = dimension(0.410 * web_thickness, 0.535 * web_thickness)
    casting_radius = dimension(
        0.090 * min(pad_width, pad_length),
        0.137 * min(pad_width, pad_length, pad_height),
    )
    hole_diameter = dimension(0.165 * min(pad_width, pad_length), 0.225 * min(pad_width, pad_length))
    hole_depth = dimension(0.610 * pad_height, 0.790 * pad_height)
    hole_inset = dimension(0.285 * pad_length, 0.390 * pad_length)
    drill_angle = rng.choice((110.0, 118.0, 120.0, 130.0, 135.0))
    spool_y = dimension(0.265 * web_length, 0.325 * web_length)
    stem_diameter = dimension(0.315 * web_thickness, 0.405 * web_thickness)
    stem_length = dimension(0.135 * web_length, 0.175 * web_length)
    flange_diameter = dimension(0.690 * web_length, 0.815 * web_length)
    flange_land = dimension(0.011 * flange_diameter, 0.021 * flange_diameter)
    flank_length = dimension(0.032 * flange_diameter, 0.052 * flange_diameter)
    track_diameter = dimension(0.755 * flange_diameter, 0.850 * flange_diameter)
    track_width = dimension(0.065 * flange_diameter, 0.100 * flange_diameter)
    outer_journal = dimension(0.120 * web_length, 0.165 * web_length)
    pin_offset = dimension(0.115 * web_length, 0.185 * web_length)
    pin_base_diameter = dimension(0.135 * web_width, 0.185 * web_width)
    pin_base_length = dimension(0.260 * web_length, 0.335 * web_length)
    pin_tip_diameter = dimension(0.490 * pin_base_diameter, 0.680 * pin_base_diameter)
    pin_tip_length = dimension(0.245 * pin_base_length, 0.405 * pin_base_length)

    linear_parameters = {
        "web_width": web_width,
        "web_length": web_length,
        "web_thickness": web_thickness,
        "pad_width": pad_width,
        "pad_length": pad_length,
        "pad_height": pad_height,
        "casting_radius": casting_radius,
        "hole_diameter": hole_diameter,
        "hole_depth": hole_depth,
        "hole_inset": hole_inset,
        "spool_y": spool_y,
        "stem_diameter": stem_diameter,
        "stem_length": stem_length,
        "flange_diameter": flange_diameter,
        "flange_land": flange_land,
        "flank_length": flank_length,
        "track_diameter": track_diameter,
        "track_width": track_width,
        "outer_journal": outer_journal,
        "pin_offset": pin_offset,
        "pin_base_diameter": pin_base_diameter,
        "pin_base_length": pin_base_length,
        "pin_tip_diameter": pin_tip_diameter,
        "pin_tip_length": pin_tip_length,
    }
    linear_param_names = list(linear_parameters)
    assignments = "\n".join(
        f"{name} = {value!r}" for name, value in linear_parameters.items()
    )

    code = (
        "import cadquery as cq\n"
        "import math\n\n"
        + assignments
        + f"\ndrill_angle = {drill_angle!r}\n\n"
        + '''half_width = web_width / 2.0
half_length = web_length / 2.0
web_face = web_thickness / 2.0
pad_end = web_face + pad_height
pad_pitch_x = web_width - pad_width
pad_pitch_y = web_length - pad_length
hole_margin_x = max(0.255 * pad_width, 0.5 * hole_diameter + 0.8 * casting_radius)
hole_pitch_x = web_width - 2.0 * (pad_width - hole_margin_x)
hole_pitch_y = web_length - 2.0 * hole_inset
hole_radius = hole_diameter / 2.0
point_height = hole_radius / math.tan(math.radians(drill_angle / 2.0))
blend_radius = min(casting_radius, 0.15 * pad_width, 0.15 * pad_length, 0.18 * pad_height)
pin_y = -pin_offset
pin_base_radius = pin_base_diameter / 2.0
pin_tip_radius = pin_tip_diameter / 2.0
pin_blend_radius = min(blend_radius, 0.48 * pin_base_radius, 0.18 * pin_base_length)
pin_shoulder_z = -web_face - pin_base_length
stem_radius = stem_diameter / 2.0
axle_radius = 0.835 * stem_radius
inner_journal = 2.0 * flange_land
flange_radius = flange_diameter / 2.0
track_radius = track_diameter / 2.0
stem_end = stem_length
spool_start = stem_end + inner_journal
flank_start = spool_start + flange_land
track_start = flank_start + flank_length
track_end = track_start + track_width
flank_end = track_end + flank_length
spool_end = flank_end + flange_land
shaft_end = spool_end + outer_journal
selection_tolerance = min(web_width, web_length, web_thickness) * 0.000001

body = cq.Workplane("XY").box(web_width, web_length, web_thickness)

for side in (-1, 1):
    pads = (
        cq.Workplane("XY", origin=(0, 0, side * web_face))
        .rarray(pad_pitch_x, pad_pitch_y, 2, 2)
        .rect(pad_width, pad_length)
        .extrude(side * pad_height)
    )
    body = body.union(pads)

casting_edges = [
    edge for edge in body.edges().vals()
    if abs(abs(edge.Center().z) - pad_end) > selection_tolerance
]
body = body.newObject(casting_edges).fillet(blend_radius)

pin_root = cq.Workplane("XY", origin=(0, pin_y, -web_face))
pin_base = pin_root.circle(pin_base_radius).extrude(-pin_base_length)
body = body.union(pin_base)

pin_root_edges = [
    edge for edge in body.edges("%Circle").vals()
    if abs(edge.Center().z + web_face) < selection_tolerance
    and abs(edge.Center().x) < selection_tolerance
    and abs(edge.Center().y - pin_y) < selection_tolerance
    and abs(edge.radius() - pin_base_radius) < selection_tolerance
]
body = body.newObject(pin_root_edges).fillet(pin_blend_radius)

pin_tip = (
    cq.Workplane("XY", origin=(0, pin_y, pin_shoulder_z))
    .circle(pin_tip_radius)
    .extrude(-pin_tip_length)
)
body = body.union(pin_tip)

side_profile = [
    (0, 0),
    (0, stem_radius),
    (stem_end, stem_radius),
    (stem_end, axle_radius),
    (spool_start, axle_radius),
    (spool_start, flange_radius),
    (flank_start, flange_radius),
    (track_start, track_radius),
    (track_end, track_radius),
    (flank_end, flange_radius),
    (spool_end, flange_radius),
    (spool_end, axle_radius),
    (shaft_end, axle_radius),
    (shaft_end, 0),
]
spool = (
    cq.Workplane("XY", origin=(half_width, spool_y, 0))
    .polyline(side_profile)
    .close()
    .revolve(360.0, (0, 0), (shaft_end, 0))
)
body = body.union(spool)

for side in (-1, 1):
    drill_plane = cq.Plane(
        origin=(0, 0, side * pad_end),
        xDir=(1, 0, 0),
        normal=(0, 0, side),
    )
    drill_pattern = (
        cq.Workplane(drill_plane)
        .rarray(hole_pitch_x, hole_pitch_y, 2, 2)
    )
    body = (
        body.copyWorkplane(cq.Workplane(drill_plane))
        .rarray(hole_pitch_x, hole_pitch_y, 2, 2)
        .hole(hole_diameter, hole_depth)
    )
    drill_tips = []
    for point in drill_pattern.vals():
        tip_base = (point.x, point.y, side * (pad_end - hole_depth))
        tip = cq.Solid.makeCone(
            hole_radius,
            0,
            point_height,
            tip_base,
            (0, 0, -side),
        )
        drill_tips.append(tip)
    body = body.cut(cq.Compound.makeCompound(drill_tips))

result = body.clean()
'''
    )
    return code, linear_param_names
