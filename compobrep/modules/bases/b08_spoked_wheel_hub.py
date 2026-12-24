from __future__ import annotations

import math
import random

from compobrep.compiler import DesignDAG, DerivedSpec, HelperDef, NameRegistry, ParamSpec, StageBlock


MODULE_META = {
    "name": "b08_spoked_wheel_hub",
    "role": "base",
    "target_regimes": ["hard_tier"],
    "hard_tiers": ["04_revolve_spoked_hub"],
}


def build_base(rng: random.Random, reg: NameRegistry) -> DesignDAG:
    dag = DesignDAG(
        regime="hard_tier",
        family_tag="04_revolve_spoked_hub",
        final_var="body",
    )

    def linear(preferred: str, value: float) -> str:
        return dag.add_param(
            reg.claim(preferred), round(value, 3), kind="linear", precision=3
        )

    outer_radius = rng.uniform(38.0, 84.0)
    rim_thickness = outer_radius * rng.uniform(0.105, 0.165)
    rim_height = outer_radius * rng.uniform(0.22, 0.32)
    hub_radius = outer_radius * rng.uniform(0.245, 0.315)
    hub_height = rim_height * rng.uniform(1.18, 1.48)
    bore_radius = hub_radius * rng.uniform(0.32, 0.54)
    spoke_count = rng.choice((4, 5, 6, 8))
    spoke_width = hub_radius * rng.uniform(0.32, 0.48)
    spoke_height = rim_height * rng.uniform(0.52, 0.76)
    hub_overlap = hub_radius * rng.uniform(0.10, 0.16)
    rim_overlap = rim_thickness * rng.uniform(0.22, 0.38)

    outer_r = linear("rim_outer_r", outer_radius)
    rim_wall = linear("rim_wall", rim_thickness)
    rim_h = linear("rim_height", rim_height)
    hub_r = linear("hub_outer_r", hub_radius)
    hub_h = linear("hub_height", hub_height)
    bore_r = linear("hub_bore_r", bore_radius)
    spoke_w = linear("spoke_width", spoke_width)
    spoke_h = linear("spoke_height", spoke_height)
    hub_tuck = linear("spoke_hub_overlap", hub_overlap)
    rim_tuck = linear("spoke_rim_overlap", rim_overlap)
    count = dag.add_param(
        reg.claim("spoke_count"), spoke_count, kind="count", precision=0
    )
    full_turn = dag.add_param(
        reg.claim("full_turn_deg"), 360.0, kind="angle", precision=2
    )

    inner_r = dag.add_derived(
        reg.claim("rim_inner_r"), f"{outer_r} - {rim_wall}"
    )
    rim_z = dag.add_derived(
        reg.claim("rim_bottom_z"), f"({hub_h} - {rim_h}) / 2"
    )
    spoke_z = dag.add_derived(
        reg.claim("spoke_bottom_z"), f"({hub_h} - {spoke_h}) / 2"
    )
    root_r = dag.add_derived(
        reg.claim("spoke_root_r"), f"{hub_r} - {hub_tuck}"
    )
    tip_r = dag.add_derived(
        reg.claim("spoke_tip_r"), f"{inner_r} + {rim_tuck}"
    )
    spoke_len = dag.add_derived(
        reg.claim("spoke_length"), f"{tip_r} - {root_r}"
    )
    spoke_center = dag.add_derived(
        reg.claim("spoke_center_r"), f"({root_r} + {tip_r}) / 2"
    )
    pitch = dag.add_derived(
        reg.claim("spoke_pitch_deg"), f"{full_turn} / {count}"
    )

    rim = reg.claim("wheel_rim")
    hub = reg.claim("wheel_hub")
    spoke_blank = reg.claim("spoke_blank")
    index = reg.claim("spoke_index")
    angle = reg.claim("spoke_angle")
    spoke = reg.claim("radial_spoke")
    spider = reg.claim("wheel_spider")

    dag.stages.append(
        StageBlock(
            stage_id="outer_rim",
            op_tags=["circle", "extrude"],
            stmts=[
                f"{rim} = (cq.Workplane('XY', origin=(0, 0, {rim_z}))"
                f".circle({outer_r}).circle({inner_r}).extrude({rim_h}))"
            ],
            out_var=rim,
        )
    )

    dag.stages.append(
        StageBlock(
            stage_id="bored_hub",
            op_tags=["circle", "extrude"],
            stmts=[
                f"{hub} = (cq.Workplane('XY').circle({hub_r})"
                f".circle({bore_r}).extrude({hub_h}))"
            ],
            out_var=hub,
        )
    )

    dag.stages.append(
        StageBlock(
            stage_id="radial_spokes",
            op_tags=["rect", "extrude", "rotate", "union"],
            stmts=[
                f"{spoke_blank} = (cq.Workplane('XY', origin=(0, 0, {spoke_z}))"
                f".center({spoke_center}, 0).rect({spoke_len}, {spoke_w})"
                f".extrude({spoke_h}))",
                f"{spider} = {hub}",
                f"for {index} in range({count}):\n"
                f"    {angle} = ({index} + 0.5) * {pitch}\n"
                f"    {spoke} = {spoke_blank}.rotate((0, 0, 0), (0, 0, 1), {angle})\n"
                f"    {spider} = {spider}.union({spoke})",
            ],
            out_var=spider,
        )
    )

    dag.stages.append(
        StageBlock(
            stage_id="join_rim",
            op_tags=["union"],
            stmts=[f"body = {spider}.union({rim})"],
            out_var="body",
        )
    )

    return dag
