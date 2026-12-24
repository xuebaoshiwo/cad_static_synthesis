import random


GEN_META = {
    'name': 'm19_bulldozer_10',
    'seed_group': 'hard_tier',
    'target_tier': '05_shell_cavity_housing',
    'seed_family': 'bulldozer-10',
}


_MODEL = '''
half_body = body_width / 2
nose_y = -ramp_length
nose_base_z = ramp_height * 0.071
nose_roof_z = nose_base_z + arch_radius + ramp_height * 0.027
ramp_top_y = -ramp_length * top_land_ratio
bottom_front = -ramp_length * 0.55
bottom_back = -ramp_length * 0.225
ledge_front_y = nose_y + ramp_length * 0.063
ledge_back_y = ledge_front_y + ledge_depth
ledge_z = nose_base_z + arch_radius * 0.46
bead_radius = nose_base_z * 0.79
mount_hole_y = mount_reach * 0.755
mount_shoulder = mount_reach * 0.26
mount_half_tip = pin_diameter * 1.37
upper_mount_z = ramp_height * mount_level_ratio
saddle_radius = math.sqrt(mount_hole_y ** 2 + (half_body * 0.89) ** 2)
outer_cheek = half_body + cheek_thickness + clevis_gap
side_face = outer_cheek + cheek_thickness
clevis_base = ramp_height * 0.31
clevis_toe = -ramp_height * 0.071
clevis_back = -ramp_height * 0.029
web_depth = ramp_height * 0.025
crown_z = ramp_height + crown_rise
crown_y = clevis_back - crown_radius
elbow_y = -ramp_height * 0.218
elbow_z = ramp_height * 0.715
wing_top = ramp_height * 0.615
wing_front = -ramp_length * 0.715
wing_knee = -ramp_height * 0.157
wing_bottom = ramp_height * 0.185
wing_foot = -ramp_height * 0.017
wing_outer = outer_cheek + wing_span
stop_outer = wing_outer - wing_span * 0.055
stop_width = wing_span * 0.445
stop_depth = ramp_length * 0.077
stop_front = wing_front + ramp_length * 0.035
stop_base = wing_top - wing_thickness * 0.36
stop_top = wing_top + stop_height
stop_rise = stop_top - stop_base
stop_draft = math.tan(math.radians(stop_draft_deg))
stop_border = min(stop_width, stop_depth, stop_height) * 0.105
button_z = ramp_height * 0.905
button_y = -ramp_height * 0.183
button_x = side_face + stem_length
button_height = button_radius * 1.48
stem_center = button_y + button_radius * 0.69
stem_depth = button_radius * 1.05
stem_height = button_radius * 1.39
stem_inset = min(stem_length * math.tan(math.radians(stem_draft_deg)), stem_depth * 0.255)
clearance = cheek_thickness * 0.2


def yz_prism(x, points, width):
    return cq.Workplane('YZ', origin=(x, 0, 0)).polyline(points).close().extrude(width)


def round_cross_edges(part, positions, radius, axis):
    tolerance = radius * 0.0001
    def selected(edge):
        if edge.geomType() != 'LINE':
            return False
        p = edge.Center()
        a, b = (p.y, p.z) if axis == 'X' else (p.x, p.y)
        return any(abs(a - u) < tolerance and abs(b - v) < tolerance for u, v in positions)
    return part.edges('|'+axis).filter(selected).fillet(radius)


ramp_outline = [(nose_y, nose_base_z), (bottom_front, nose_base_z),
                (bottom_back, 0), (0, 0), (0, ramp_height),
                (ramp_top_y, ramp_height), (nose_y, nose_roof_z)]
ramp = yz_prism(-half_body, ramp_outline, body_width)
ramp = round_cross_edges(ramp, [(bottom_front, nose_base_z), (bottom_back, 0)],
                         min(sole_radius, ramp_length * 0.145), 'X')
bead_end = bottom_back - ramp_length * 0.025
bead_start = ledge_back_y - clearance
bead = (cq.Workplane('XZ', origin=(0, bead_end, nose_base_z))
        .circle(bead_radius).extrude(bead_end - bead_start))
ramp = ramp.union(bead)
arch = (cq.Workplane('XZ', origin=(0, ledge_back_y, nose_base_z))
        .circle(arch_radius).extrude(ledge_back_y - nose_y + clearance))
ledge = (cq.Workplane('XY', origin=(0, (ledge_front_y + ledge_back_y) / 2, -arch_radius))
         .box(body_width + 2 * clearance, ledge_depth, ledge_z + arch_radius,
              centered=(True, True, False)))
ramp = ramp.cut(arch).cut(ledge)
saddle = (cq.Workplane('XY', origin=(0, mount_hole_y, upper_mount_z))
          .circle(saddle_radius).extrude(ramp_height - upper_mount_z + clearance))
ramp = ramp.cut(saddle)


def mounting_tab(level):
    outline = [(-half_body, 0), (half_body, 0),
               (half_body, mount_shoulder), (mount_half_tip, mount_reach),
               (-mount_half_tip, mount_reach), (-half_body, mount_shoulder)]
    plate = (cq.Workplane('XY', origin=(0, 0, level))
             .polyline(outline).close().extrude(mount_thickness))
    return (plate.faces('>Z').workplane(centerOption='ProjectedOrigin')
            .pushPoints([(0, mount_hole_y)]).hole(pin_diameter))


ramp = ramp.union(mounting_tab(0)).union(mounting_tab(upper_mount_z - mount_thickness))


def cheek_plate(x):
    crown_front_y = crown_y - crown_radius
    plate = (cq.Workplane('YZ', origin=(x, 0, 0))
             .moveTo(clevis_toe, clevis_base)
             .lineTo(clevis_back, clevis_base)
             .lineTo(clevis_back, crown_z)
             .threePointArc((crown_y, crown_z + crown_radius), (crown_front_y, crown_z))
             .lineTo(elbow_y, elbow_z).close().extrude(cheek_thickness))
    return round_cross_edges(plate, [(elbow_y, elbow_z)], ramp_height * 0.112, 'X')


strap_width = side_face - half_body
strap_center = half_body + strap_width / 2
strap = (cq.Workplane('XY', origin=(strap_center, clevis_toe / 2, clevis_base))
         .rect(strap_width, -clevis_toe).extrude(ramp_height - clevis_base))
strap = round_cross_edges(strap, [(half_body, 0), (side_face, 0)],
                          min(cheek_thickness * 0.32, web_depth * 0.38), 'Z')
slot_depth = -clevis_toe - web_depth + clearance
slot = (cq.Workplane('XY', origin=(strap_center, -web_depth - slot_depth / 2,
                                  clevis_base - clearance))
        .rect(clevis_gap, slot_depth).extrude(ramp_height - clevis_base + 2 * clearance))
slot = round_cross_edges(slot, [(half_body + cheek_thickness, -web_depth),
                                (outer_cheek, -web_depth)],
                         min(web_depth * 0.32, clevis_gap * 0.1), 'Z')
clevis = strap.union(cheek_plate(half_body)).union(cheek_plate(outer_cheek)).cut(slot)
pin_points = [(crown_y, crown_z), (-ramp_height * 0.145, ramp_height * 0.81),
              (-ramp_height * 0.092, ramp_height * 0.505)]
if pin_count == 4:
    pin_points.append((-ramp_height * 0.115, ramp_height * 0.685))

wing_outline = [(wing_front, wing_top), (wing_knee, wing_top),
                (wing_foot, wing_bottom),
                (wing_foot - wing_thickness * 0.76, wing_bottom - wing_thickness * 0.24),
                (wing_knee - wing_thickness * 0.78, wing_top - wing_thickness),
                (wing_front - wing_thickness * 0.54, wing_top - wing_thickness)]
wing = yz_prism(outer_cheek, wing_outline, wing_span)


def stop_section(height):
    left = stop_outer - stop_width + height * stop_draft
    rear = stop_front + stop_depth - height * stop_draft * 0.28
    return [(left, stop_front), (stop_outer, stop_front),
            (stop_outer, rear), (left, rear)]


stop = (cq.Workplane('XY', origin=(0, 0, stop_base))
        .polyline(stop_section(0)).close().workplane(offset=stop_rise)
        .polyline(stop_section(stop_rise)).close().loft(ruled=True))
stop = stop.faces('>Z').edges().fillet(stop_border * 0.43)
panel_low = wing_top + stop_border
panel_high = stop_top - stop_border
panel_left = stop_outer - stop_width + stop_border
panel_outline = [(panel_left + (panel_low - stop_base) * stop_draft, panel_low),
                 (stop_outer - stop_border, panel_low),
                 (stop_outer - stop_border, panel_high),
                 (panel_left + (panel_high - stop_base) * stop_draft, panel_high)]
panel_depth = stop_border * 0.43
panel = (cq.Workplane('XZ', origin=(0, stop_front + panel_depth, 0))
         .polyline(panel_outline).close().extrude(panel_depth + clearance))
wing = wing.union(stop.cut(panel))
side = clevis.union(wing)
pin_drill = (cq.Workplane('YZ', origin=(half_body - clearance, 0, 0))
             .pushPoints(pin_points).circle(pin_diameter / 2)
             .extrude(wing_outer - half_body + 2 * clearance))
side = side.cut(pin_drill)

meridian_ratios = [(0, 1), (0.122, 0.9801), (0.2525, 0.9248),
                   (0.3865, 0.8408), (0.5196, 0.7345), (0.645, 0.6127),
                   (0.7593, 0.4818), (0.857, 0.3485), (0.9331, 0.2194),
                   (0.9824, 0.101), (1, 0)]
meridian = [(button_radius * r, button_height * h) for r, h in meridian_ratios]
dome = (cq.Workplane('XY', origin=(button_x, button_y, button_z))
        .spline(meridian).lineTo(0, 0).close().revolve(360, (0, 0), (0, button_height)))
cup_radius = button_radius * 3.25
cup_rim = button_radius * 0.79
cup_y = button_y - math.sqrt(cup_radius ** 2 - cup_rim ** 2)
cup = cq.Workplane('XY', origin=(button_x, cup_y, button_z)).sphere(cup_radius)
dome = dome.cut(cup)
stem = (cq.Workplane('YZ', origin=(side_face - clearance, stem_center, button_z))
        .rect(stem_depth, stem_height).workplane(offset=stem_length + clearance)
        .rect(stem_depth - 2 * stem_inset, stem_height - 2 * stem_inset).loft(ruled=True))
side = side.union(stem).union(dome)
result = ramp.union(side).union(side.mirror('YZ')).clean()
'''


def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    def draw(low, high):
        return round(rng.uniform(low, high), 5)

    height = draw(142.0, 169.0)
    width = draw(0.505 * height, 0.561 * height)
    length = draw(0.755 * height, 0.822 * height)
    pin = draw(0.033 * height, 0.040 * height)
    cheek = draw(0.022 * height, 0.028 * height)
    wing = draw(0.235 * height, 0.285 * height)
    linear = {
        'body_width': width,
        'ramp_height': height,
        'ramp_length': length,
        'arch_radius': draw(0.133 * height, 0.155 * height),
        'ledge_depth': draw(0.108 * length, 0.144 * length),
        'sole_radius': draw(0.078 * height, 0.106 * height),
        'mount_thickness': draw(0.022 * height, 0.030 * height),
        'mount_reach': draw(0.244 * height, 0.279 * height),
        'pin_diameter': pin,
        'cheek_thickness': cheek,
        'clevis_gap': draw(0.078 * height, 0.103 * height),
        'crown_rise': draw(0.085 * height, 0.117 * height),
        'crown_radius': draw(0.044 * height, 0.053 * height),
        'wing_span': wing,
        'wing_thickness': draw(0.030 * height, 0.039 * height),
        'stop_height': draw(0.067 * height, 0.090 * height),
        'button_radius': draw(0.044 * height, 0.052 * height),
        'stem_length': draw(0.077 * height, 0.098 * height),
    }
    controls = {
        'top_land_ratio': draw(0.235, 0.273),
        'mount_level_ratio': draw(0.443, 0.490),
        'stop_draft_deg': draw(9.0, 16.0),
        'stem_draft_deg': draw(5.5, 8.0),
        'pin_count': rng.choice((3, 3, 4)),
    }
    parameters = {**linear, **controls}
    declarations = '\n'.join(f'{name} = {value}' for name, value in parameters.items())
    code = 'import cadquery as cq\nimport math\n\n' + declarations + '\n' + _MODEL
    return code, list(linear)
