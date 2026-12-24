from __future__ import annotations

import math
import random

from compobrep.compiler import (
    DesignDAG,
    DerivedSpec,
    HelperDef,
    NameRegistry,
    ParamSpec,
    StageBlock,
)


MODULE_META = {
    "name": "b10_hybrid_twist_branched_body",
    "role": "base",
    "target_regimes": ["hard_tier"],
    "hard_tiers": ["08_hybrid_rare_ops"],
}


def build_base(rng: random.Random, reg: NameRegistry) -> DesignDAG:
    dag = DesignDAG(
        regime="hard_tier",
        family_tag=MODULE_META["name"],
        final_var="body",
    )
    dag.imports.add("import math")

    def linear(name: str, value: float) -> str:
        return dag.add_param(reg.claim(name), round(value, 3), kind="linear", precision=3)

    def angle(name: str, value: float) -> str:
        return dag.add_param(reg.claim(name), round(value, 2), kind="angle", precision=2)

    def count(name: str, value: int) -> str:
        return dag.add_param(reg.claim(name), value, kind="count", precision=0)

    def derived(name: str, expr: str) -> str:
        return dag.add_derived(reg.claim(name), expr)

    radius = rng.uniform(22.0, 36.0)
    flange_radius = radius * rng.uniform(1.17, 1.26)
    flange_height = radius * rng.uniform(0.26, 0.35)
    barrel_height = radius * rng.uniform(0.58, 0.82)
    shoulder_height = radius * rng.uniform(0.25, 0.37)
    neck_radius = radius * rng.uniform(0.80, 0.87)
    neck_height = radius * rng.uniform(0.14, 0.21)
    root_radius = neck_radius * rng.uniform(0.69, 0.75)
    crest_radius = neck_radius * rng.uniform(0.88, 0.93)
    twist_height = radius * rng.uniform(1.02, 1.42)
    embed = radius * rng.uniform(0.055, 0.080)
    cap_radius = crest_radius * rng.uniform(1.06, 1.12)
    cap_height = radius * rng.uniform(0.18, 0.26)
    lip_radius = cap_radius * rng.uniform(0.81, 0.89)
    lip_height = radius * rng.uniform(0.10, 0.16)
    ear_radius = radius * rng.uniform(0.25, 0.33)
    ear_reach = flange_radius + ear_radius * rng.uniform(1.35, 1.65)
    ear_height = flange_height * rng.uniform(0.71, 0.88)
    ear_root = flange_radius * rng.uniform(0.72, 0.81)
    bolt_radius = ear_radius * rng.uniform(0.32, 0.43)
    flute_number = rng.choice((6, 7, 8, 9))
    ear_number = rng.choice((3, 4, 5, 6))

    flange_r = linear("flange_r", flange_radius)
    flange_h = linear("flange_h", flange_height)
    barrel_r = linear("barrel_r", radius)
    barrel_h = linear("barrel_h", barrel_height)
    shoulder_h = linear("shoulder_h", shoulder_height)
    neck_r = linear("neck_r", neck_radius)
    neck_h = linear("neck_h", neck_height)
    flute_root_r = linear("flute_root_r", root_radius)
    flute_crest_r = linear("flute_crest_r", crest_radius)
    flute_h = linear("flute_h", twist_height)
    joint_embed = linear("joint_embed", embed)
    crown_r = linear("crown_r", cap_radius)
    crown_h = linear("crown_h", cap_height)
    lip_r = linear("lip_r", lip_radius)
    lip_h = linear("lip_h", lip_height)
    pad_r = linear("pad_r", ear_radius)
    pad_reach = linear("pad_reach", ear_reach)
    pad_root = linear("pad_root", ear_root)
    pad_h = linear("pad_h", ear_height)
    bolt_r = linear("bolt_r", bolt_radius)
    cut_margin = linear("cut_margin", radius * rng.uniform(0.035, 0.055))
    flute_count = count("flute_count", flute_number)
    pad_count = count("pad_count", ear_number)
    twist_angle = angle("twist_angle", rng.uniform(21.0, 41.0))
    flute_phase = angle("flute_phase", rng.uniform(2.0, 18.0))
    pad_phase = angle("pad_phase", rng.uniform(5.0, 25.0))
    full_turn = angle("full_turn", 360.0)
    crest_fraction = dag.add_param(
        reg.claim("crest_fraction"),
        round(rng.uniform(0.34, 0.46), 4),
        kind="ratio",
        precision=4,
    )

    barrel_z = derived("barrel_z", f"{flange_h} + {barrel_h}")
    shoulder_z = derived("shoulder_z", f"{barrel_z} + {shoulder_h}")
    neck_z = derived("neck_z", f"{shoulder_z} + {neck_h}")
    flute_z = derived("flute_z", f"{neck_z} - {joint_embed}")
    flute_span = derived("flute_span", f"{flute_h} + 2 * {joint_embed}")
    crown_z = derived("crown_z", f"{neck_z} + {flute_h}")
    crown_top = derived("crown_top", f"{crown_z} + {crown_h}")
    lip_top = derived("lip_top", f"{crown_top} + {lip_h}")
    bolt_depth = derived("bolt_depth", f"{pad_h} + 2 * {cut_margin}")

    profile_fn = reg.claim("fluted_profile")
    dag.add_helper(
        HelperDef(
            name=profile_fn,
            source=(
                f"def {profile_fn}(root_r, crest_r, n, phase, crest_share):\n"
                "    pitch = math.tau / n\n"
                "    start = math.radians(phase)\n"
                "    half_crest = 0.5 * pitch * crest_share\n"
                "    half_root = 0.5 * pitch * (1 - crest_share)\n"
                "    points = []\n"
                "    for i in range(n):\n"
                "        center = start + i * pitch\n"
                "        for offset, radius in ((-half_crest, crest_r), "
                "(half_crest, crest_r), "
                "(0.5 * pitch - 0.5 * half_root, root_r), "
                "(0.5 * pitch + 0.5 * half_root, root_r)):\n"
                "            theta = center + offset\n"
                "            points.append((radius * math.cos(theta), radius * math.sin(theta)))\n"
                "    return points"
            ),
        )
    )

    core = reg.claim("casting_core")
    core_profile = reg.claim("core_profile")
    pad = reg.claim("mounting_pad")
    drill = reg.claim("pad_drill")
    pad_index = reg.claim("pad_index")
    pad_theta = reg.claim("pad_theta")
    mounted_core = reg.claim("mounted_core")
    flute_points = reg.claim("flute_points")
    twisted = reg.claim("twisted_section")
    casting = reg.claim("twisted_casting")
    crown = reg.claim("terminal_crown")
    crown_profile = reg.claim("crown_profile")

    dag.stages.append(
        StageBlock(
            stage_id=reg.claim("revolved_casting_core"),
            op_tags=["polyline", "revolve"],
            stmts=[
                f"{core_profile} = [(0, 0), ({flange_r}, 0), "
                f"({flange_r}, {flange_h}), ({barrel_r}, {flange_h}), "
                f"({barrel_r}, {barrel_z}), ({neck_r}, {shoulder_z}), "
                f"({neck_r}, {neck_z}), (0, {neck_z})]",
                f"{core} = cq.Workplane('XZ').polyline({core_profile}).close()"
                f".revolve({full_turn}, (0, 0), (0, 1))",
            ],
            out_var=core,
        )
    )

    dag.stages.append(
        StageBlock(
            stage_id=reg.claim("radial_mounting_pads"),
            op_tags=["lineTo", "threePointArc", "extrude", "cut", "rotate", "union"],
            stmts=[
                f"{pad} = (cq.Workplane('XY').moveTo({pad_root}, -{pad_r})"
                f".lineTo({pad_reach}, -{pad_r})"
                f".threePointArc(({pad_reach} + {pad_r}, 0), ({pad_reach}, {pad_r}))"
                f".lineTo({pad_root}, {pad_r}).close().extrude({pad_h}))",
                f"{drill} = cq.Workplane('XY', origin=(0, 0, -{cut_margin}))"
                f".center({pad_reach}, 0).circle({bolt_r}).extrude({bolt_depth})",
                f"{pad} = {pad}.cut({drill})",
                f"{mounted_core} = {core}",
                f"for {pad_index} in range({pad_count}):\n"
                f"    {pad_theta} = {pad_phase} + {full_turn} * {pad_index} / {pad_count}\n"
                f"    {mounted_core} = {mounted_core}.union("
                f"{pad}.rotate((0, 0, 0), (0, 0, 1), {pad_theta}))",
            ],
            out_var=mounted_core,
        )
    )

    dag.stages.append(
        StageBlock(
            stage_id=reg.claim("helical_fluted_section"),
            op_tags=["polyline", "twistExtrude", "union"],
            stmts=[
                f"{flute_points} = {profile_fn}({flute_root_r}, {flute_crest_r}, "
                f"{flute_count}, {flute_phase}, {crest_fraction})",
                f"{twisted} = cq.Workplane('XY', origin=(0, 0, {flute_z}))"
                f".polyline({flute_points}).close().twistExtrude({flute_span}, {twist_angle})",
                f"{casting} = {mounted_core}.union({twisted})",
            ],
            out_var=casting,
        )
    )

    dag.stages.append(
        StageBlock(
            stage_id=reg.claim("stepped_terminal_crown"),
            op_tags=["polyline", "revolve", "union"],
            stmts=[
                f"{crown_profile} = [(0, {crown_z}), ({crown_r}, {crown_z}), "
                f"({crown_r}, {crown_top}), ({lip_r}, {crown_top}), "
                f"({lip_r}, {lip_top}), (0, {lip_top})]",
                f"{crown} = cq.Workplane('XZ').polyline({crown_profile}).close()"
                f".revolve({full_turn}, (0, 0), (0, 1))",
                f"body = {casting}.union({crown})",
            ],
            out_var="body",
        )
    )

    return dag
