from math import hypot

from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l2_f02_csk_rect_hole_array",
    "layer": "L2",
    "requires_port": "planar",
    "prefix": "cskr",
    "description": "Rectangular 2x2 or 3x2 array of blind 82-degree countersunk fastener holes.",
}


def emit(rng, port) -> OpEmission:
    nx = rng.choice((2, 3))
    ny = 2
    pitch_x_ratio = round(rng.uniform(2.55, 3.35), 2)
    pitch_y_ratio = round(rng.uniform(2.65, 3.55), 2)

    half_x_ratio = 0.5 * (nx - 1) * pitch_x_ratio
    half_y_ratio = 0.5 * (ny - 1) * pitch_y_ratio
    csk_radius_ratio = 0.825

    hole_depth = round(rng.uniform(0.48, 0.63) * port.depth_avail, 2)
    diameter_limit = min(
        0.34 * port.span_u / (half_x_ratio + csk_radius_ratio),
        0.34 * port.span_v / (half_y_ratio + csk_radius_ratio),
        0.68 * port.inscribed_r
        / (hypot(half_x_ratio, half_y_ratio) + csk_radius_ratio),
        hole_depth / csk_radius_ratio,
    )
    hole_d = round(rng.uniform(0.76, 0.89) * diameter_limit, 2)

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params={
            "hole_d": hole_d,
            "hole_depth": hole_depth,
        },
        aux_params={
            "nx": nx,
            "ny": ny,
            "pitch_x_ratio": pitch_x_ratio,
            "pitch_y_ratio": pitch_y_ratio,
            "csk_angle": 82,
        },
        derived_exprs=[
            ("csk_d", "1.65 * hole_d"),
            ("pitch_x", "pitch_x_ratio * hole_d"),
            ("pitch_y", "pitch_y_ratio * hole_d"),
        ],
        stmts=[
            f"result = result.{port.wp_expr}"
            ".rarray(pitch_x, pitch_y, nx, ny)"
            ".cskHole(hole_d, csk_d, csk_angle, depth=hole_depth)",
        ],
        uses_math=False,
    )
