from __future__ import annotations

import math
import random

from compobrep.compiler import DesignDAG, DerivedSpec, HelperDef, NameRegistry, ParamSpec, StageBlock


MODULE_META = {
    "name": "b05_oblique_yoke_bracket",
    "role": "base",
    "target_regimes": ["natural", "hard_tier"],
    "hard_tiers": ["01_oblique_multi_axis"],
}


def build_base(rng: random.Random, reg: NameRegistry) -> DesignDAG:
    dag = DesignDAG(
        regime="hard_tier",
        family_tag=MODULE_META["name"],
        final_var="body",
    )
    dag.imports.add("import math")

    def linear(preferred: str, value: float) -> str:
        return dag.add_param(reg.claim(preferred), round(value, 2), kind="linear")

    def derived(preferred: str, expr: str) -> str:
        return dag.add_derived(reg.claim(preferred), expr)

    scale = rng.uniform(0.8, 1.3)
    plate_w = linear("plate_w", scale * rng.uniform(94.0, 108.0))
    plate_l = linear("plate_l", scale * rng.uniform(100.0, 116.0))
    plate_t = linear("plate_t", scale * rng.uniform(16.0, 19.0))
    corner_r = linear("corner_r", scale * rng.uniform(6.0, 9.0))
    mount_inset_x = linear("mount_inset_x", scale * rng.uniform(10.0, 13.0))
    mount_inset_y = linear("mount_inset_y", scale * rng.uniform(10.0, 13.0))
    mount_r = linear("mount_r", scale * rng.uniform(3.2, 4.3))
    fork_gap = linear("fork_gap", scale * rng.uniform(22.0, 29.0))
    arm_t = linear("arm_t", scale * rng.uniform(10.0, 13.0))
    arm_half_depth = linear("arm_half_depth", scale * rng.uniform(9.0, 11.0))
    arm_length = linear("arm_length", scale * rng.uniform(48.0, 65.0))
    root_setback = linear("root_setback", scale * rng.uniform(10.0, 16.0))
    eye_r = linear("eye_r", scale * rng.uniform(13.0, 16.0))
    eye_overhang = linear("eye_overhang", scale * rng.uniform(2.0, 4.0))
    pin_r = linear("pin_r", scale * rng.uniform(5.0, 7.0))
    clearance = linear("cut_clearance", scale * rng.uniform(1.5, 2.5))
    tilt = dag.add_param(
        reg.claim("arm_tilt"),
        round(rng.uniform(16.0, 31.0), 2),
        kind="angle",
    )

    angle = derived("arm_angle", f"math.radians({tilt})")
    sin_a = derived("arm_sin", f"math.sin({angle})")
    cos_a = derived("arm_cos", f"math.cos({angle})")
    root_z = derived("root_z", f"{plate_t} / 2")
    arm_x = derived("arm_x", f"({fork_gap} + {arm_t}) / 2")
    eye_y = derived("eye_y", f"-{root_setback} + {arm_length} * {sin_a}")
    eye_z = derived("eye_z", f"{root_z} + {arm_length} * {cos_a}")
    eye_depth = derived("eye_depth", f"{arm_t} + {eye_overhang}")
    mount_x = derived("mount_x", f"{plate_w} / 2 - {mount_inset_x}")
    mount_y = derived("mount_y", f"{plate_l} / 2 - {mount_inset_y}")
    pin_start = derived(
        "pin_start",
        f"{fork_gap} / 2 + {eye_depth} + {clearance}",
    )

    arm_helper = reg.claim("yoke_arm")
    dag.add_helper(
        HelperDef(
            name=arm_helper,
            source=(
                f"def {arm_helper}(side):\n"
                f"    foot = (side * {arm_x}, -{root_setback}, {root_z})\n"
                f"    axis = (0, {sin_a}, {cos_a})\n"
                f"    arm_plane = cq.Plane(origin=foot, xDir=(1, 0, 0), normal=axis)\n"
                f"    stem = cq.Workplane(arm_plane).rect({arm_t}, 2 * {arm_half_depth}).extrude({arm_length})\n"
                f"    hub_origin = (side * {fork_gap} / 2, {eye_y}, {eye_z})\n"
                f"    hub_plane = cq.Plane(origin=hub_origin, xDir=(0, 1, 0), normal=(side, 0, 0))\n"
                f"    hub = cq.Workplane(hub_plane).circle({eye_r}).extrude({eye_depth})\n"
                f"    return stem.union(hub)"
            ),
        )
    )

    plate = reg.claim("mounting_plate")
    dag.stages.append(
        StageBlock(
            stage_id="yoke_plate",
            op_tags=["box", "fillet"],
            stmts=[
                f'{plate} = cq.Workplane("XY").box({plate_w}, {plate_l}, {plate_t}, centered=(True, True, False))',
                f'{plate} = {plate}.edges("|Z").fillet({corner_r})',
            ],
            out_var=plate,
        )
    )

    mount_points = reg.claim("mount_points")
    mount_tools = reg.claim("mount_tools")
    drilled_plate = reg.claim("drilled_plate")
    dag.stages.append(
        StageBlock(
            stage_id="yoke_mounting_holes",
            op_tags=["circle", "extrude", "cut"],
            stmts=[
                f"{mount_points} = [(sx * {mount_x}, sy * {mount_y}) for sx in (-1, 1) for sy in (-1, 1)]",
                f'{mount_tools} = cq.Workplane("XY", origin=(0, 0, -{clearance})).pushPoints({mount_points}).circle({mount_r}).extrude({plate_t} + 2 * {clearance})',
                f"{drilled_plate} = {plate}.cut({mount_tools})",
            ],
            out_var=drilled_plate,
        )
    )

    left_arm = reg.claim("left_arm")
    right_arm = reg.claim("right_arm")
    fork = reg.claim("inclined_fork")
    dag.stages.append(
        StageBlock(
            stage_id="yoke_oblique_arms",
            op_tags=["plane", "rect", "circle", "extrude", "union"],
            stmts=[
                f"{left_arm} = {arm_helper}(-1)",
                f"{right_arm} = {arm_helper}(1)",
                f"{fork} = {drilled_plate}.union({left_arm}).union({right_arm})",
            ],
            out_var=fork,
        )
    )

    pin_plane = reg.claim("pin_plane")
    pin_tool = reg.claim("pin_tool")
    dag.stages.append(
        StageBlock(
            stage_id="yoke_cross_pin",
            op_tags=["plane", "circle", "extrude", "cut"],
            stmts=[
                f"{pin_plane} = cq.Plane(origin=(-{pin_start}, {eye_y}, {eye_z}), xDir=(0, 1, 0), normal=(1, 0, 0))",
                f"{pin_tool} = cq.Workplane({pin_plane}).circle({pin_r}).extrude(2 * {pin_start})",
                f"body = {fork}.cut({pin_tool}).clean()",
            ],
            out_var="body",
        )
    )

    return dag
