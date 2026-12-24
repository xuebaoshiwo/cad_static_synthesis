from __future__ import annotations

import math
import random

from compobrep.compiler import DesignDAG, DerivedSpec, HelperDef, NameRegistry, ParamSpec, StageBlock


MODULE_META = {
    "name": "b06_multiview_sculpted_body",
    "role": "base",
    "target_regimes": ["hard_tier"],
    "hard_tiers": ["06_multiview_sculpt"],
}


def build_base(rng: random.Random, reg: NameRegistry) -> DesignDAG:
    dag = DesignDAG(
        regime="hard_tier",
        family_tag=MODULE_META["name"],
        final_var="body",
    )

    def linear(preferred: str, value: float) -> str:
        return dag.add_param(
            reg.claim(preferred), round(value, 3), kind="linear", precision=3
        )

    def derived(preferred: str, expr: str) -> str:
        return dag.add_derived(reg.claim(preferred), expr)

    half_length_value = rng.uniform(42.0, 92.0)
    half_width_value = half_length_value * rng.uniform(0.48, 0.76)
    height_value = half_width_value * rng.uniform(0.72, 1.22)

    nose_fraction = rng.uniform(0.53, 0.69)
    rear_fraction = rng.uniform(0.73, 0.86)
    if rng.random() < 0.5:
        nose_fraction, rear_fraction = rear_fraction, nose_fraction

    half_length = linear("half_length", half_length_value)
    half_width = linear("half_width", half_width_value)
    height = linear("crown_height", height_value)
    nose_width = linear("nose_half_width", half_width_value * nose_fraction)
    rear_width = linear("rear_half_width", half_width_value * rear_fraction)

    plan_station = linear(
        "plan_crown_station", half_length_value * rng.uniform(-0.09, 0.09)
    )
    roof_station = linear(
        "roof_crown_station", half_length_value * rng.uniform(-0.12, 0.12)
    )
    roof_drop = linear("roof_drop", height_value * rng.uniform(0.33, 0.45))
    transverse_lift = linear(
        "transverse_lift", height_value * rng.uniform(0.075, 0.125)
    )
    transverse_drop = linear(
        "transverse_drop", height_value * rng.uniform(0.43, 0.53)
    )
    clearance = linear(
        "profile_clearance", min(half_width_value, height_value) * rng.uniform(0.12, 0.18)
    )

    plan_height = derived("plan_height", f"{height} + {transverse_lift} + {clearance}")
    longitudinal_span = derived(
        "longitudinal_span", f"{half_length} + {clearance}"
    )
    transverse_span = derived(
        "transverse_span", f"{half_width} + {clearance}"
    )
    roof_end = derived("roof_end_height", f"{height} - {roof_drop}")
    cross_peak = derived(
        "cross_peak_height", f"{height} + {transverse_lift}"
    )
    cross_end = derived(
        "cross_end_height", f"{cross_peak} - {transverse_drop}"
    )
    longitudinal_depth = derived(
        "longitudinal_depth", f"2 * {transverse_span}"
    )
    transverse_depth = derived(
        "transverse_depth", f"2 * {longitudinal_span}"
    )

    arch_prism = reg.claim("arch_prism")
    dag.add_helper(
        HelperDef(
            name=arch_prism,
            source=(
                f"def {arch_prism}(plane, origin, span, end_height, peak_u, peak_height, clearance, depth):\n"
                "    return (\n"
                "        cq.Workplane(plane, origin=origin)\n"
                "        .moveTo(-span, -clearance)\n"
                "        .lineTo(span, -clearance)\n"
                "        .lineTo(span, end_height)\n"
                "        .threePointArc((peak_u, peak_height), (-span, end_height))\n"
                "        .close()\n"
                "        .extrude(depth)\n"
                "    )"
            ),
        )
    )

    plan = reg.claim("plan_blank")
    longitudinal = reg.claim("longitudinal_blank")
    transverse = reg.claim("transverse_blank")
    crowned = reg.claim("crowned_blank")

    dag.stages.append(
        StageBlock(
            stage_id=reg.claim("sculpt_plan_profile"),
            op_tags=["profile", "threePointArc", "extrude"],
            stmts=[
                (
                    f"{plan} = (\n"
                    "    cq.Workplane('XY')\n"
                    f"    .moveTo(-{half_length}, -{nose_width})\n"
                    f"    .threePointArc(({plan_station}, -{half_width}), "
                    f"({half_length}, -{rear_width}))\n"
                    f"    .lineTo({half_length}, {rear_width})\n"
                    f"    .threePointArc(({plan_station}, {half_width}), "
                    f"(-{half_length}, {nose_width}))\n"
                    "    .close()\n"
                    f"    .extrude({plan_height})\n"
                    ")"
                )
            ],
            out_var=plan,
        )
    )

    dag.stages.append(
        StageBlock(
            stage_id=reg.claim("sculpt_longitudinal_profile"),
            op_tags=["profile", "threePointArc", "extrude", "intersect"],
            stmts=[
                (
                    f"{longitudinal} = {arch_prism}(\n"
                    f"    'XZ', (0, {transverse_span}, 0),\n"
                    f"    {longitudinal_span}, {roof_end},\n"
                    f"    {roof_station}, {height},\n"
                    f"    {clearance}, {longitudinal_depth}\n"
                    ")"
                ),
                f"{crowned} = {plan}.intersect({longitudinal})",
            ],
            out_var=crowned,
        )
    )

    dag.stages.append(
        StageBlock(
            stage_id=reg.claim("sculpt_transverse_profile"),
            op_tags=["profile", "threePointArc", "extrude", "intersect"],
            stmts=[
                (
                    f"{transverse} = {arch_prism}(\n"
                    f"    'YZ', (-{longitudinal_span}, 0, 0),\n"
                    f"    {transverse_span}, {cross_end},\n"
                    f"    0, {cross_peak},\n"
                    f"    {clearance}, {transverse_depth}\n"
                    ")"
                ),
                f"body = {crowned}.intersect({transverse})",
            ],
            out_var="body",
        )
    )

    return dag
