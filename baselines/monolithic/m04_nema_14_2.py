import math
import random


GEN_META = {
    "name": "m04_nema_14_2",
    "seed_group": "natural",
    "target_tier": "natural",
    "seed_family": "nema-14-2",
}


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    width = round(rng.uniform(158.0, 238.0), 5)

    def length(low, high):
        return round(width * rng.uniform(low, high), 5)

    body_height = length(0.207, 0.241)
    floor_height = length(0.050, 0.065)
    spigot_radius = length(0.282, 0.316)
    spigot_height = round((body_height - floor_height) * rng.uniform(0.64, 0.79), 5)
    pocket_apothem = length(0.449, 0.467)
    mount_hole_d = length(0.062, 0.078)
    mount_radius_min = pocket_apothem + mount_hole_d / 2 + width * 0.016
    mount_radius_max = width * 0.539
    mount_pitch = round(rng.uniform(mount_radius_min, mount_radius_max) * math.sqrt(2), 5)
    land_inner_radius = length(0.599, 0.613)
    boss_radius = round(spigot_radius + length(0.010, 0.022), 5)
    pilot_d = length(0.125, 0.158)

    dimensions = {
        'body_width': width,
        'body_height': body_height,
        'corner_clip': length(0.048, 0.070),
        'corner_round': length(0.010, 0.018),
        'floor_height': floor_height,
        'pocket_apothem': pocket_apothem,
        'land_height': length(0.046, 0.068),
        'land_inner_radius': land_inner_radius,
        'land_root_drop': length(0.0065, 0.0095),
        'land_top_radial': length(0.009, 0.014),
        'marked_land_drop': length(0.010, 0.015),
        'mount_pitch': mount_pitch,
        'mount_hole_d': mount_hole_d,
        'spigot_radius': spigot_radius,
        'spigot_height': spigot_height,
        'spigot_round': length(0.010, 0.016),
        'cup_wall': length(0.052, 0.068),
        'cup_bevel_height': length(0.022, 0.030),
        'pilot_d': pilot_d,
        'under_boss_radius': boss_radius,
        'under_boss_depth': length(0.047, 0.067),
        'under_recess_width': length(0.022, 0.034),
        'counterbore_d': round(pilot_d * rng.uniform(1.45, 1.72), 5),
    }
    settings = {
        'cup_bevel_angle': rng.choice((10.0, 12.0, 13.0, 15.0, 17.0)),
        'marked_corner': rng.randrange(4),
    }
    linear_param_names = list(dimensions)
    assignments = '\n'.join(
        f'{name} = {value!r}'
        for name, value in {**dimensions, **settings}.items()
    )
    code = 'import cadquery as cq\nimport math\n\n' + assignments + '\n\n' + '''half = body_width / 2
clip_end = half - corner_clip
land_top = body_height + land_height
root_z = body_height - land_root_drop
root_radial = land_root_drop * math.tan(math.radians(60))
land_top_drop = land_top_radial / math.tan(math.radians(60))
marked_radial = marked_land_drop * math.tan(math.radians(30))
spigot_top = floor_height + spigot_height
cup_radius = spigot_radius - cup_wall
cup_bevel_radial = cup_bevel_height * math.tan(math.radians(cup_bevel_angle))
under_recess_radius = under_boss_radius + under_recess_width
under_recess_depth = floor_height * 0.2
counterbore_depth = under_boss_depth * 0.5
boss_height = under_boss_depth + under_recess_depth
pocket_corner = pocket_apothem * (math.sqrt(2) - 1)
edge_tolerance = body_width * 1e-7
corner_signs = [(-1, 1), (1, 1), (1, -1), (-1, -1)]
mark_x, mark_y = corner_signs[marked_corner]
outline = [
    (-clip_end, -half), (clip_end, -half),
    (half, -clip_end), (half, clip_end),
    (clip_end, half), (-clip_end, half),
    (-half, clip_end), (-half, -clip_end)
]
pocket_points = [
    (pocket_apothem, pocket_corner), (pocket_corner, pocket_apothem),
    (-pocket_corner, pocket_apothem), (-pocket_apothem, pocket_corner),
    (-pocket_apothem, -pocket_corner), (-pocket_corner, -pocket_apothem),
    (pocket_corner, -pocket_apothem), (pocket_apothem, -pocket_corner)
]


def envelope(height):
    return (cq.Workplane('XY')
            .polyline(outline).close().extrude(height)
            .edges('|Z').fillet(corner_round))


def circular_lip(part, radius, elevation):
    edges = [edge for edge in part.edges().vals()
             if edge.geomType() == 'CIRCLE'
             and abs(edge.radius() - radius) < edge_tolerance
             and abs(edge.Center().z - elevation) < edge_tolerance]
    return part.newObject(edges)


def make_land_ring(axial_break, radial_break):
    ring = (cq.Workplane('XY', origin=(0, 0, root_z))
            .circle(body_width).circle(land_inner_radius)
            .extrude(land_top - root_z))
    return circular_lip(ring, land_inner_radius, land_top).chamfer(axial_break, radial_break)


turned_rim = (cq.Workplane('XY')
              .circle(land_inner_radius).extrude(body_height)
              .edges('>Z').chamfer(land_root_drop, root_radial))
base = envelope(root_z).union(turned_rim).intersect(envelope(body_height))
full_blank = envelope(land_top)
standard_ring = make_land_ring(land_top_drop, land_top_radial)
marked_ring = make_land_ring(marked_land_drop, marked_radial)
quadrant = (cq.Workplane('XY')
            .center(mark_x * half / 2, mark_y * half / 2)
            .box(half, half, land_top, centered=(True, True, False)))
standard_lands = full_blank.intersect(standard_ring).cut(quadrant)
marked_land = full_blank.intersect(quadrant).intersect(marked_ring)
lands = standard_lands.union(marked_land)
body = base.union(lands)

pocket = (cq.Workplane('XY', origin=(0, 0, floor_height))
          .polyline(pocket_points).close()
          .extrude(land_top - floor_height))
body = body.cut(pocket)

cup = (cq.Workplane('XY', origin=(0, 0, floor_height))
       .circle(spigot_radius).extrude(spigot_height)
       .edges('>Z').fillet(spigot_round))
cup = cup.faces('>Z').workplane().hole(cup_radius * 2, spigot_height)
cup = circular_lip(cup, cup_radius, spigot_top).chamfer(cup_bevel_radial, cup_bevel_height)
body = body.union(cup)

recess = (cq.Workplane('XY')
          .circle(under_recess_radius).extrude(under_recess_depth))
body = body.cut(recess)
boss = (cq.Workplane('XY', origin=(0, 0, -under_boss_depth))
        .circle(under_boss_radius).extrude(boss_height))
body = body.union(boss)

underside = cq.Plane(origin=(0, 0, -under_boss_depth), xDir=(1, 0, 0), normal=(0, 0, -1))
body = (body.copyWorkplane(cq.Workplane(underside))
        .cboreHole(pilot_d, counterbore_d, counterbore_depth,
                   floor_height + under_boss_depth))
mount_plane = cq.Workplane('XY', origin=(0, 0, body_height))
body = (body.copyWorkplane(mount_plane)
        .rarray(mount_pitch, mount_pitch, 2, 2)
        .hole(mount_hole_d, body_height))
result = body.clean()
'''
    return code, linear_param_names
