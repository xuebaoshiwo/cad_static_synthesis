import math
import random


GEN_META = {
    "name": "m06_coriolis_meter_library_1",
    "seed_group": "natural",
    "target_tier": "natural",
    "seed_family": "coriolis-meter-library-1",
}


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    def draw(low: float, high: float) -> float:
        return round(rng.uniform(low, high), 5)

    bar_radius = draw(10.8, 15.2)
    bar_length = draw(5.55, 6.35) * bar_radius
    waist_radius = draw(0.365, 0.435) * bar_radius
    inboard_taper_length = draw(0.32, 0.47) * bar_radius
    outboard_taper_length = draw(0.39, 0.54) * bar_radius
    outboard_taper_deg = draw(11.0, 18.0)
    flange_radius = draw(0.93, 1.075) * bar_radius
    flange_thickness = draw(0.225, 0.32) * bar_radius

    flare_radius = waist_radius + outboard_taper_length * math.tan(
        math.radians(outboard_taper_deg)
    )
    bolt_count = rng.choice((6, 8, 10))
    bolt_hole_diameter = draw(0.165, 0.215) * bar_radius
    bolt_circle_min = flare_radius + bolt_hole_diameter / 2 + 0.065 * bar_radius
    bolt_circle_max = flange_radius - bolt_hole_diameter / 2 - 0.065 * bar_radius
    bolt_circle_radius = draw(bolt_circle_min, bolt_circle_max)

    loop_radius = draw(0.865, 1.035) * bar_radius
    stem_top_radius = draw(0.305, 0.385) * bar_radius
    stem_flare_deg = draw(3.2, 6.2)
    post_inset = draw(0.055, 0.145) * bar_radius + stem_top_radius
    loop_width = bar_length - 2 * post_inset
    loop_foot_z = draw(1.245, 1.435) * bar_radius
    foot_chamfer = draw(0.17, 0.275) * loop_radius

    diagonal_deg = draw(39.0, 51.0)
    post_x = loop_width / 2
    diagonal_run = draw(0.395, 0.525) * post_x
    shoulder_rise = diagonal_run * math.tan(math.radians(diagonal_deg))
    assembly_length = bar_length + 2 * (
        inboard_taper_length + outboard_taper_length + flange_thickness
    )
    assembly_height = draw(1.225, 1.365) * assembly_length
    crown_z = assembly_height - loop_radius - max(bar_radius, flange_radius)
    knee_z = crown_z - shoulder_rise

    linear_params = {
        "bar_radius": bar_radius,
        "bar_length": bar_length,
        "waist_radius": waist_radius,
        "inboard_taper_length": inboard_taper_length,
        "outboard_taper_length": outboard_taper_length,
        "flange_radius": flange_radius,
        "flange_thickness": flange_thickness,
        "bolt_circle_radius": bolt_circle_radius,
        "bolt_hole_diameter": bolt_hole_diameter,
        "loop_width": loop_width,
        "loop_radius": loop_radius,
        "loop_foot_z": loop_foot_z,
        "knee_z": knee_z,
        "crown_z": crown_z,
        "foot_chamfer": foot_chamfer,
        "stem_top_radius": stem_top_radius,
    }
    other_params = {
        "outboard_taper_deg": outboard_taper_deg,
        "bolt_count": bolt_count,
        "diagonal_deg": diagonal_deg,
        "stem_flare_deg": stem_flare_deg,
    }
    linear_param_names = list(linear_params)
    assignments = [
        f"{name} = {round(value, 5)}" for name, value in linear_params.items()
    ]
    assignments.extend(
        f"{name} = {value}" for name, value in other_params.items()
    )

    code = "import cadquery as cq\nimport math\n\n"
    code += "\n".join(assignments)
    code += """

bar_end = bar_length / 2
waist_x = bar_end + inboard_taper_length
flange_inner_x = waist_x + outboard_taper_length
flange_outer_x = flange_inner_x + flange_thickness
flare_radius = waist_radius + outboard_taper_length * math.tan(math.radians(outboard_taper_deg))
bolt_start_deg = 180.0 / bolt_count
post_x = loop_width / 2
shoulder_run = (crown_z - knee_z) / math.tan(math.radians(diagonal_deg))
crown_x = post_x - shoulder_run
stem_bottom_radius = stem_top_radius - loop_foot_z * math.tan(math.radians(stem_flare_deg))

right_profile = [
    (bar_end, bar_radius),
    (waist_x, waist_radius),
    (flange_inner_x, flare_radius),
    (flange_inner_x, flange_radius),
    (flange_outer_x, flange_radius),
    (flange_outer_x, 0),
]
left_profile = [(-x, radius) for x, radius in reversed(right_profile)]
axial_section = left_profile + right_profile
base = (
    cq.Workplane("XY")
    .polyline(axial_section)
    .close()
    .revolve(360, (0, 0), (bar_end, 0))
)

for side in (-1, 1):
    flange_plane = cq.Plane(
        origin=(side * flange_outer_x, 0, 0),
        xDir=(0, 1, 0),
        normal=(side, 0, 0),
    )
    base = (
        base.copyWorkplane(cq.Workplane(flange_plane))
        .polarArray(bolt_circle_radius, bolt_start_deg, 360, bolt_count)
        .hole(bolt_hole_diameter, flange_thickness)
    )

loop_points = [
    (-post_x, loop_foot_z),
    (-post_x, knee_z),
    (-crown_x, crown_z),
    (crown_x, crown_z),
    (post_x, knee_z),
    (post_x, loop_foot_z),
]
loop_path = cq.Workplane("XZ").polyline(loop_points)
loop = (
    cq.Workplane("XY", origin=(-post_x, 0, loop_foot_z))
    .circle(loop_radius)
    .sweep(loop_path, transition="right")
)
loop = loop.faces("<Z").edges("%Circle").chamfer(foot_chamfer)

body = base
for x in (-post_x, post_x):
    stem = cq.Solid.makeCone(
        stem_bottom_radius,
        stem_top_radius,
        loop_foot_z,
        cq.Vector(x, 0, 0),
        cq.Vector(0, 0, 1),
    )
    body = body.union(stem)

result = body.union(loop).clean()
"""
    return code, linear_param_names
