from topoop.protocol import L0Emission


OP_META = {
    "op_id": "l0_p07_trilobe_flange_profile",
    "layer": "L0",
    "kind": "profile_2d",
    "prefix": "tlob",
    "description": "Three- or four-lobe radial bolt-flange contour with rounded ears and concave valleys formed by a periodic polar spline.",
}


def emit(rng, scale_hint: float = 40.0) -> L0Emission:
    n_lobes = rng.choice((3, 4))
    lobe_ratio = round(rng.uniform(0.20, 0.30), 2)
    base_r = round(scale_hint * rng.uniform(0.95, 1.05) / (1 + lobe_ratio), 2)
    n_pts = 30 if n_lobes == 3 else 24
    outer_r = base_r * (1 + lobe_ratio)

    return L0Emission(
        kind=OP_META["kind"],
        op_id=OP_META["op_id"],
        prefix=OP_META["prefix"],
        linear_params={
            "base_r": base_r,
        },
        aux_params={
            "n_lobes": n_lobes,
            "lobe_ratio": lobe_ratio,
            "n_pts": n_pts,
        },
        derived_exprs=[
            ("lobe_amp", "base_r * lobe_ratio"),
            ("angle_step", "2 * math.pi / n_pts"),
        ],
        setup_stmts=[
            "pts = []",
            "for i in range(n_pts):\n"
            "    theta = i * angle_step\n"
            "    radius = base_r + lobe_amp * math.cos(n_lobes * theta)\n"
            "    pts.append((radius * math.cos(theta), radius * math.sin(theta)))",
        ],
        wire_expr=".spline(pts, periodic=True).close()",
        bbox_2d=(2 * outer_r, 2 * outer_r),
        uses_math=True,
    )
