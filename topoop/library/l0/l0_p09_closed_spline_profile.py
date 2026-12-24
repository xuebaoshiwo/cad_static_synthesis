import math

from topoop.protocol import L0Emission


OP_META = {
    "op_id": "l0_p09_closed_spline_profile",
    "layer": "L0",
    "kind": "profile_2d",
    "prefix": "ospl",
    "description": "Asymmetric two-harmonic polar cam-foil with a blunt leading bulb and a tapered curved tail, interpolated by a closed periodic spline.",
}


def emit(rng, scale_hint: float = 40.0) -> L0Emission:
    chord_r = round(scale_hint * rng.uniform(0.80, 0.90), 2)
    section_r = round(scale_hint * rng.uniform(0.52, 0.70), 2)
    bulb = round(rng.uniform(0.22, 0.32), 2)
    elongation = round(rng.uniform(0.13, 0.20), 2)
    camber = round(rng.choice((-1, 1)) * rng.uniform(0.06, 0.12), 2)
    point_count = rng.randint(18, 24)

    linear_params = {
        "chord_r": chord_r,
        "section_r": section_r,
    }
    aux_params = {
        "bulb": bulb,
        "elongation": elongation,
        "camber": camber,
        "point_count": point_count,
    }
    derived_exprs = [
        ("chord_shift", "chord_r * bulb"),
    ]
    setup_stmts = [
        "foil_angles = [2 * math.pi * i / point_count for i in range(point_count)]",
        "foil_factors = [1 + bulb * math.cos(t) + elongation * math.cos(2 * t) + camber * math.sin(2 * t) for t in foil_angles]",
        "foil_pts = [(chord_r * f * math.cos(t) - chord_shift, section_r * f * math.sin(t)) for t, f in zip(foil_angles, foil_factors)]",
    ]

    xs = []
    ys = []
    for i in range(360):
        t = 2 * math.pi * i / 360
        factor = (
            1
            + bulb * math.cos(t)
            + elongation * math.cos(2 * t)
            + camber * math.sin(2 * t)
        )
        xs.append(chord_r * (factor * math.cos(t) - bulb))
        ys.append(section_r * factor * math.sin(t))

    return L0Emission(
        kind=OP_META["kind"],
        op_id=OP_META["op_id"],
        prefix=OP_META["prefix"],
        linear_params=linear_params,
        aux_params=aux_params,
        derived_exprs=derived_exprs,
        setup_stmts=setup_stmts,
        wire_expr=".spline(foil_pts, periodic=True).close()",
        bbox_2d=(max(xs) - min(xs), max(ys) - min(ys)),
        uses_math=True,
    )
