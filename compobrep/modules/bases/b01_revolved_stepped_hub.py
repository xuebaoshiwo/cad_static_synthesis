from __future__ import annotations

import math
import random

from compobrep.compiler import DesignDAG, DerivedSpec, HelperDef, NameRegistry, ParamSpec, StageBlock


MODULE_META = {
    "name": "b01_revolved_stepped_hub",
    "role": "base",
    "target_regimes": ["natural", "hard_tier"],
    "hard_tiers": ["04_revolve_spoked_hub"],
}


def build_base(rng: random.Random, reg: NameRegistry) -> DesignDAG:
    dag = DesignDAG(
        regime="natural",
        family_tag=MODULE_META["name"],
        final_var="body",
    )

    def linear(preferred: str, value: float) -> str:
        return dag.add_param(
            reg.claim(preferred), round(value, 2), kind="linear", precision=2
        )

    def derived(preferred: str, expr: str) -> str:
        return dag.add_derived(reg.claim(preferred), expr)

    flange_radius = rng.uniform(28.0, 68.0)
    flange_thickness = flange_radius * rng.uniform(0.18, 0.32)
    nose_radius = flange_radius * rng.uniform(0.36, 0.51)
    bore_radius = nose_radius * rng.uniform(0.30, 0.58)
    shoulder_count = rng.randint(2, 4)
    detail = rng.choice(("plain", "groove", "chamfer", "groove_chamfer"))

    flange_r = linear("flange_r", flange_radius)
    flange_t = linear("flange_t", flange_thickness)
    nose_r = linear("nose_r", nose_radius)
    bore_r = linear("bore_r", bore_radius)
    steps = dag.add_param(
        reg.claim("shoulder_count"), shoulder_count, kind="count", precision=0
    )
    revolution = dag.add_param(
        reg.claim("hub_revolution"), 360.0, kind="angle", precision=2
    )

    first_radius = flange_radius * rng.uniform(0.69, 0.82)
    first_r = linear("shoulder_1_r", first_radius)
    radii = [first_r]
    heights = []

    for index in range(1, shoulder_count):
        if index < shoulder_count - 1:
            fraction = (index + rng.uniform(-0.16, 0.16)) / (shoulder_count - 1)
            radius = first_radius - (first_radius - nose_radius) * fraction
            radii.append(linear(f"shoulder_{index + 1}_r", radius))
        height = flange_radius * rng.uniform(0.13, 0.25)
        heights.append(linear(f"shoulder_{index}_h", height))

    radii.append(nose_r)
    nose_height = flange_radius * rng.uniform(0.27, 0.58)
    nose_h = linear("nose_h", nose_height)
    heights.append(nose_h)

    top_z = derived("hub_top_z", " + ".join([flange_t, *heights]))
    profile_fn = reg.claim("hub_profile_pts")
    profile = reg.claim("hub_profile")
    shoulder_radii = reg.claim("shoulder_radii")
    shoulder_heights = reg.claim("shoulder_heights")

    helper_lines = [
        f"def {profile_fn}(bore, flange, thickness, radii, heights, count, top):",
        "    pts = [(bore, 0), (flange, 0)]",
    ]

    if detail in ("groove", "groove_chamfer"):
        groove_width = flange_thickness * rng.uniform(0.26, 0.44)
        groove_depth = (flange_radius - first_radius) * rng.uniform(0.22, 0.50)
        groove_w = linear("flange_groove_w", groove_width)
        groove_d = linear("flange_groove_d", groove_depth)
        groove_r = derived("flange_groove_r", f"{flange_r} - {groove_d}")
        groove_lo = derived("flange_groove_lo", f"({flange_t} - {groove_w}) / 2")
        groove_hi = derived("flange_groove_hi", f"{groove_lo} + {groove_w}")
        helper_lines.extend([
            "    pts.extend([",
            f"        (flange, {groove_lo}),",
            f"        ({groove_r}, {groove_lo}),",
            f"        ({groove_r}, {groove_hi}),",
            f"        (flange, {groove_hi}),",
            "    ])",
        ])

    helper_lines.extend([
        "    pts.append((flange, thickness))",
        "    z = thickness",
        "    for i in range(count - 1):",
        "        radius = radii[i]",
        "        pts.append((radius, z))",
        "        z += heights[i]",
        "        pts.append((radius, z))",
        "    nose = radii[count - 1]",
        "    pts.append((nose, z))",
    ])

    if detail in ("chamfer", "groove_chamfer"):
        chamfer_size = min(nose_height, nose_radius - bore_radius) * rng.uniform(0.12, 0.28)
        chamfer = linear("nose_chamfer", chamfer_size)
        helper_lines.extend([
            f"    pts.append((nose, top - {chamfer}))",
            f"    pts.append((nose - {chamfer}, top))",
        ])
    else:
        helper_lines.append("    pts.append((nose, top))")

    helper_lines.extend([
        "    pts.append((bore, top))",
        "    return pts",
    ])

    dag.add_helper(HelperDef(name=profile_fn, source="\n".join(helper_lines)))

    dag.stages.append(
        StageBlock(
            stage_id="revolve_stepped_hub",
            op_tags=["polyline", "revolve"],
            stmts=[
                f"{shoulder_radii} = [{', '.join(radii)}]",
                f"{shoulder_heights} = [{', '.join(heights)}]",
                f"{profile} = {profile_fn}({bore_r}, {flange_r}, {flange_t}, "
                f"{shoulder_radii}, {shoulder_heights}, {steps}, {top_z})",
                f'body = cq.Workplane("XZ").polyline({profile}).close()'
                f".revolve({revolution}, (0, 0, 0), (0, 1, 0))",
            ],
            out_var="body",
        )
    )

    return dag
