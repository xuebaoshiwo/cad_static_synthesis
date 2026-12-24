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
    "name": "b04_sweep_elbow_manifold",
    "role": "base",
    "target_regimes": ["hard_tier"],
    "hard_tiers": ["03_sweep_torus_manifold"],
}


def build_base(rng: random.Random, reg: NameRegistry) -> DesignDAG:
    dag = DesignDAG(
        regime="hard_tier",
        family_tag=MODULE_META["name"],
        final_var="body",
    )
    dag.imports.add("import math")

    def linear(preferred: str, value: float) -> str:
        return dag.add_param(
            reg.claim(preferred), round(value, 3), kind="linear", precision=3
        )

    def derived(preferred: str, expr: str) -> str:
        return dag.add_derived(reg.claim(preferred), expr)

    plane = rng.choice(("XZ", "YZ"))
    double_bend = rng.random() < 0.65
    outlet_flange = rng.random() < 0.78
    drilled_flanges = rng.random() < 0.84
    hollow = rng.random() < 0.86

    radius_value = round(rng.uniform(6.5, 15.5), 3)
    outer_r = linear("tube_outer_r", radius_value)
    bend_r = linear("inlet_bend_r", radius_value * rng.uniform(2.65, 4.25))
    inlet_run = linear("inlet_run", radius_value * rng.uniform(3.2, 5.4))
    outlet_run = linear("outlet_run", radius_value * rng.uniform(3.1, 5.2))
    flange_r = linear("flange_r", radius_value * rng.uniform(1.85, 2.15))
    flange_t = linear("flange_thickness", radius_value * rng.uniform(0.58, 0.88))
    overlap = linear("flange_overlap", radius_value * rng.uniform(0.20, 0.32))

    if double_bend:
        return_r = linear("return_bend_r", radius_value * rng.uniform(2.65, 4.25))
        bridge = linear("bridge_run", radius_value * rng.uniform(2.2, 5.0))

    if hollow:
        bore_r = linear("bore_r", radius_value * rng.uniform(0.48, 0.62))

    if hollow or drilled_flanges:
        clearance = linear("cut_overrun", radius_value * rng.uniform(0.14, 0.24))

    if drilled_flanges:
        bolt_r = linear("mount_hole_r", radius_value * rng.uniform(0.13, 0.18))
        bolt_pitch_r = linear("mount_pitch_r", radius_value * rng.uniform(1.39, 1.52))
        bolt_count = dag.add_param(
            reg.claim("mount_hole_count"),
            rng.choice((4, 6, 8)),
            kind="count",
            precision=0,
        )
        bolt_phase = dag.add_param(
            reg.claim("mount_phase"),
            round(rng.uniform(5.0, 35.0), 2),
            kind="angle",
            precision=2,
        )

    arc_factor = derived("arc_factor", "math.sqrt(0.5)")
    first_top = derived("first_bend_top", f"{inlet_run} + {bend_r}")
    sweep_start = derived("sweep_start", f"{flange_t} - {overlap}")

    if double_bend:
        bridge_end = derived("bridge_end", f"{bend_r} + {bridge}")
        end_u = derived("outlet_axis_u", f"{bridge_end} + {return_r}")
        second_top = derived("return_bend_top", f"{first_top} + {return_r}")
        end_z = derived("outlet_axis_z", f"{second_top} + {outlet_run}")
    else:
        end_u = derived("outlet_axis_u", f"{bend_r} + {outlet_run}")
        end_z = first_top

    if outlet_flange:
        outer_extension = derived("outlet_sweep_overlap", f"{overlap} - {flange_t}")
    else:
        outer_extension = "0"

    if plane == "XZ":
        outlet_origin = f"({end_u}, 0, {end_z})"
        outlet_normal = "(0, 0, 1)" if double_bend else "(1, 0, 0)"
        outlet_xdir = "(1, 0, 0)" if double_bend else "(0, 1, 0)"
    else:
        outlet_origin = f"(0, {end_u}, {end_z})"
        outlet_normal = "(0, 0, 1)" if double_bend else "(0, 1, 0)"
        outlet_xdir = "(1, 0, 0)"

    path_name = reg.claim("pipe_path")
    path_lines = [
        f"def {path_name}(start_z, end_extension):",
        f"    path = cq.Workplane('{plane}').moveTo(0, start_z).lineTo(0, {inlet_run})",
        f"    path = path.threePointArc(({bend_r} * (1 - {arc_factor}), {inlet_run} + {bend_r} * {arc_factor}), ({bend_r}, {first_top}))",
    ]

    if double_bend:
        path_lines.extend([
            f"    path = path.lineTo({bridge_end}, {first_top})",
            f"    path = path.threePointArc(({bridge_end} + {return_r} * {arc_factor}, {first_top} + {return_r} * (1 - {arc_factor})), ({end_u}, {second_top}))",
            f"    return path.lineTo({end_u}, {end_z} + end_extension)",
        ])
    else:
        path_lines.append(
            f"    return path.lineTo({end_u} + end_extension, {end_z})"
        )

    dag.add_helper(HelperDef(path_name, "\n".join(path_lines)))

    sweep_name = reg.claim("swept_round")
    dag.add_helper(HelperDef(
        sweep_name,
        "\n".join([
            f"def {sweep_name}(radius, start_z, end_extension):",
            f"    spine = {path_name}(start_z, end_extension)",
            "    section = cq.Workplane('XY', origin=(0, 0, start_z)).circle(radius)",
            "    return section.sweep(spine, isFrenet=False, transition='transformed')",
        ]),
    ))

    dag.stages.append(StageBlock(
        stage_id=reg.claim("elbow_sweep"),
        op_tags=["sweep"],
        stmts=[
            f"body = {sweep_name}({outer_r}, {sweep_start}, {outer_extension})",
        ],
        out_var="body",
    ))

    inlet_plate = reg.claim("inlet_plate")
    flange_stmts = [
        f"{inlet_plate} = cq.Workplane('XY').circle({flange_r}).extrude({flange_t})",
        f"body = body.union({inlet_plate})",
    ]

    if outlet_flange:
        outlet_plane = reg.claim("outlet_plane")
        outlet_plate = reg.claim("outlet_plate")
        flange_stmts.extend([
            f"{outlet_plane} = cq.Plane(origin={outlet_origin}, xDir={outlet_xdir}, normal={outlet_normal})",
            f"{outlet_plate} = cq.Workplane({outlet_plane}).circle({flange_r}).extrude(-{flange_t})",
            f"body = body.union({outlet_plate})",
        ])

    dag.stages.append(StageBlock(
        stage_id=reg.claim("mounting_flanges"),
        op_tags=["extrude", "union"],
        stmts=flange_stmts,
        out_var="body",
    ))

    if hollow:
        bore_tool = reg.claim("swept_bore")
        dag.stages.append(StageBlock(
            stage_id=reg.claim("continuous_flow_bore"),
            op_tags=["sweep", "cut"],
            stmts=[
                f"{bore_tool} = {sweep_name}({bore_r}, -{clearance}, {clearance})",
                f"body = body.cut({bore_tool})",
            ],
            out_var="body",
        ))

    if drilled_flanges:
        points_name = reg.claim("mount_points")
        hole_depth = derived("mount_cut_depth", f"{flange_t} + 2 * {clearance}")
        dag.add_helper(HelperDef(
            points_name,
            "\n".join([
                f"def {points_name}():",
                "    points = []",
                f"    for i in range({bolt_count}):",
                f"        theta = math.radians({bolt_phase}) + 2 * math.pi * i / {bolt_count}",
                f"        points.append(({bolt_pitch_r} * math.cos(theta), {bolt_pitch_r} * math.sin(theta)))",
                "    return points",
            ]),
        ))

        inlet_holes = reg.claim("inlet_mount_tools")
        hole_stmts = [
            f"{inlet_holes} = cq.Workplane('XY', origin=(0, 0, -{clearance})).pushPoints({points_name}()).circle({bolt_r}).extrude({hole_depth}, combine=False)",
            f"body = body.cut({inlet_holes})",
        ]

        if outlet_flange:
            outlet_holes = reg.claim("outlet_mount_tools")
            hole_stmts.extend([
                f"{outlet_holes} = cq.Workplane({outlet_plane}).workplane(offset={clearance}).pushPoints({points_name}()).circle({bolt_r}).extrude(-{hole_depth}, combine=False)",
                f"body = body.cut({outlet_holes})",
            ])

        dag.stages.append(StageBlock(
            stage_id=reg.claim("flange_bolt_patterns"),
            op_tags=["extrude", "cut"],
            stmts=hole_stmts,
            out_var="body",
        ))

    if hollow:
        datum_shift = derived("datum_shift", f"({outer_r} + {bore_r}) / 2")
        shift_vector = (
            f"(0, -{datum_shift}, 0)"
            if plane == "XZ"
            else f"(-{datum_shift}, 0, 0)"
        )
        dag.stages.append(StageBlock(
            stage_id=reg.claim("inlet_face_datum"),
            op_tags=["translate"],
            stmts=[f"body = body.translate({shift_vector})"],
            out_var="body",
        ))

    return dag
