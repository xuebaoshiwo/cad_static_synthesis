import random


GEN_META = {
    "name": "m14_diy_handheld_vacuums_3d_printing_1",
    "seed_group": "hard_tier",
    "target_tier": "02_freeform_loft_spline",
    "seed_family": "diy-handheld-vacuums-3d-printing-1",
}


_GEOMETRY = '''half_width = plate_width / 2.0
half_pad = pad_width / 2.0
pad_point = pad_shoulder + half_pad
angle = math.radians(ramp_angle)
slope = math.tan(angle)
cos_angle = math.cos(angle)
sin_angle = math.sin(angle)
face_height = plate_thickness + pad_rise
ramp_intercept = face_height + ramp_run * slope
crest_height = ramp_intercept - crest_relief
clearance = plate_thickness * 0.22
span = half_pad + clearance
end = pad_point + clearance
bottom = plate_thickness - clearance
tool_height = ramp_intercept * 2.0
groove_centers = [(i - (groove_count - 1) / 2.0) * groove_pitch for i in range(groove_count)]
lip_tolerance = plate_width * 1.0e-6

plate = (cq.Workplane("XY")
         .box(plate_width, plate_thickness, plate_length, centered=(True, False, True))
         .translate((0, 0, plate_offset))
         .edges("|Y").fillet(plate_corner)
         .faces(">Y").edges().chamfer(plate_bevel))

for center_z in groove_centers:
    channel = cq.Solid.makeCylinder(
        groove_radius,
        plate_width + 2.0 * clearance,
        (-half_width - clearance, 0, center_z),
        (1, 0, 0))
    plate = plate.cut(channel)

lip_edges = [edge for edge in plate.edges("|X").vals()
             if abs(edge.Center().y) < lip_tolerance
             and any(abs(abs(edge.Center().z - center_z) - groove_radius) < lip_tolerance
                     for center_z in groove_centers)]
plate = plate.newObject(lip_edges).fillet(groove_lip_radius)

outline = [(half_pad, -pad_shoulder),
           (half_pad, pad_shoulder),
           (0, pad_point),
           (-half_pad, pad_shoulder),
           (-half_pad, -pad_shoulder),
           (0, -pad_point)]
footprint = (cq.Workplane("XZ", origin=(0, plate_thickness, 0))
             .polyline(outline).close()
             .extrude(-(ramp_intercept + clearance - plate_thickness))
             .edges("|Y").fillet(pad_corner))


def root_section(x):
    radius = root_radius
    face_y = face_height - face_radius + math.sqrt(face_radius ** 2 - x ** 2)
    root_z = (ramp_intercept - face_y + radius * (1.0 / cos_angle - 1.0)) / slope
    middle_y = face_y + radius * (1.0 - math.cos(angle / 2.0))
    middle_z = root_z - radius * math.sin(angle / 2.0)
    tangent_y = face_y + radius * (1.0 - cos_angle)
    tangent_z = root_z - radius * sin_angle
    return (cq.Workplane("YZ", origin=(x, 0, 0))
            .moveTo(bottom, -end)
            .lineTo(face_y, -end)
            .lineTo(face_y, -root_z)
            .threePointArc((middle_y, -middle_z), (tangent_y, -tangent_z))
            .lineTo(ramp_intercept, 0)
            .lineTo(tangent_y, tangent_z)
            .threePointArc((middle_y, middle_z), (face_y, root_z))
            .lineTo(face_y, end)
            .lineTo(bottom, end)
            .close().val())


section_positions = [span * (2.0 * i / (loft_sections - 1) - 1.0)
                     for i in range(loft_sections)]
root_wires = [root_section(x) for x in section_positions]
root = cq.Solid.makeLoft(root_wires, ruled=False)

crown_samples = [span * i / 6.0 for i in range(-6, 7)]
crest_curve = [(x, crest_height - crest_fall * (x / half_pad) ** 2)
               for x in crown_samples]
crown = (cq.Workplane("XY", origin=(0, 0, -end))
         .moveTo(-span, 0)
         .lineTo(*crest_curve[0])
         .spline(crest_curve[1:], includeCurrent=True)
         .lineTo(span, 0)
         .close().extrude(2.0 * end))

pad = footprint.intersect(root).intersect(crown)


def symmetric_curve(points):
    return [(-x, z) for x, z in reversed(points[1:])] + points


def signed_curve(points, side):
    return [(x, side * z) for x, z in points]


outer_start = ramp_run * 0.245
outer_rise = ramp_run * 0.475
inner_start = ramp_run * 0.525
inner_span = scallop_span * 0.47
inner_sag = ramp_run * 0.128
inner_radius = (inner_span ** 2 + inner_sag ** 2) / (2.0 * inner_sag)
inner_center = inner_start + inner_radius
outer_lower_half = [(0, outer_start),
                    (scallop_span * 0.25, outer_start + outer_rise * 0.065),
                    (scallop_span * 0.50, outer_start + outer_rise * 0.255),
                    (scallop_span * 0.75, outer_start + outer_rise * 0.565),
                    (scallop_span, outer_start + outer_rise)]
outer_upper_half = [(x, z + scallop_width * (1.0 - 0.38 * (x / scallop_span) ** 2))
                    for x, z in outer_lower_half]
inner_upper_half = [(x, inner_center - math.sqrt(inner_radius ** 2 - x ** 2)
                     + scallop_width * (0.87 - 0.24 * (x / inner_span) ** 2))
                    for x in (0, inner_span * 0.25, inner_span * 0.5,
                              inner_span * 0.75, inner_span)]
outer_lower = symmetric_curve(outer_lower_half)
outer_upper = list(reversed(symmetric_curve(outer_upper_half)))
inner_upper = list(reversed(symmetric_curve(inner_upper_half)))
floor_intercept = ramp_intercept - scallop_depth / cos_angle


def scallop_tool(side, outer):
    if outer:
        lower = signed_curve(outer_lower, side)
        upper = signed_curve(outer_upper, side)
        profile = (cq.Workplane("XZ")
                   .moveTo(*lower[0])
                   .spline(lower[1:], includeCurrent=True)
                   .lineTo(*upper[0])
                   .spline(upper[1:], includeCurrent=True)
                   .close())
    else:
        upper = signed_curve(inner_upper, side)
        tip_z = side * (inner_start + inner_sag)
        profile = (cq.Workplane("XZ")
                   .moveTo(-inner_span, tip_z)
                   .threePointArc((0, side * inner_start), (inner_span, tip_z))
                   .lineTo(*upper[0])
                   .spline(upper[1:], includeCurrent=True)
                   .close())
    blank = profile.extrude(-tool_height)
    limiting_profile = [(floor_intercept, 0),
                        (tool_height, 0),
                        (tool_height, side * end),
                        (floor_intercept - slope * end, side * end)]
    limiter = (cq.Workplane("YZ", origin=(-span, 0, 0))
               .polyline(limiting_profile).close().extrude(2.0 * span))
    return blank.intersect(limiter)


for side in (-1, 1):
    for outer in (True, False):
        pad = pad.cut(scallop_tool(side, outer))

result = plate.union(pad).clean()
'''


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    def between(low: float, high: float) -> float:
        return round(rng.uniform(low, high), 5)

    width = between(78.0, 112.0)
    length = between(1.96 * width, 2.16 * width)
    thickness = between(0.178 * width, 0.222 * width)
    offset = between(0.050 * width, 0.095 * width)
    corner = between(0.165 * width, 0.225 * width)
    bevel = between(0.065 * thickness, 0.115 * thickness)
    groove_count = rng.choice((3, 3, 3, 4, 5))
    groove_radius = between(0.046 * width, 0.063 * width)
    groove_lip_radius = between(0.34 * groove_radius, 0.55 * groove_radius)
    pitch_low = max(0.205 * width, 2.15 * (groove_radius + groove_lip_radius))
    pitch_high = min(0.265 * width,
                     (length / 2.0 - offset - corner - groove_radius
                      - groove_lip_radius - 0.035 * width) * 2.0 / (groove_count - 1))
    groove_pitch = between(pitch_low, pitch_high)
    pad_width = between(0.745 * width, 0.825 * width)
    shoulder_limit = min(0.505 * width,
                         length / 2.0 - offset - pad_width / 2.0 - 0.043 * width)
    pad_shoulder = between(0.425 * width, shoulder_limit)
    pad_corner = between(0.105 * pad_width, 0.168 * pad_width)
    pad_rise = between(0.210 * width, 0.265 * width)
    face_radius = between(2.05 * width, 2.95 * width)
    ramp_angle = between(37.0, 43.0)
    ramp_run = between(0.326 * width, 0.365 * width)
    root_radius = between(0.120 * width, 0.158 * width)
    crest_relief = between(0.010 * width, 0.021 * width)
    crest_fall = between(0.185 * width, 0.222 * width)
    scallop_span = between(0.625 * pad_width / 2.0, 0.715 * pad_width / 2.0)
    scallop_width = between(0.045 * ramp_run, 0.067 * ramp_run)
    scallop_depth = between(0.012 * width, 0.023 * width)
    loft_sections = rng.choice((9, 11))

    linear = {
        "plate_width": width,
        "plate_length": length,
        "plate_thickness": thickness,
        "plate_offset": offset,
        "plate_corner": corner,
        "plate_bevel": bevel,
        "groove_radius": groove_radius,
        "groove_pitch": groove_pitch,
        "groove_lip_radius": groove_lip_radius,
        "pad_width": pad_width,
        "pad_shoulder": pad_shoulder,
        "pad_corner": pad_corner,
        "pad_rise": pad_rise,
        "face_radius": face_radius,
        "ramp_run": ramp_run,
        "root_radius": root_radius,
        "crest_relief": crest_relief,
        "crest_fall": crest_fall,
        "scallop_span": scallop_span,
        "scallop_width": scallop_width,
        "scallop_depth": scallop_depth,
    }
    independent = {
        **linear,
        "ramp_angle": ramp_angle,
        "groove_count": groove_count,
        "loft_sections": loft_sections,
    }
    assignments = "\n".join(f"{name} = {value!r}" for name, value in independent.items())
    code = "import cadquery as cq\nimport math\n\n" + assignments + "\n\n" + _GEOMETRY
    linear_param_names = list(linear)
    return code, linear_param_names
