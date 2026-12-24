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
    "name": "b02_shell_rounded_housing",
    "role": "base",
    "target_regimes": ["natural", "hard_tier"],
    "hard_tiers": ["05_shell_cavity_housing"],
}


def build_base(rng: random.Random, reg: NameRegistry) -> DesignDAG:
    dag = DesignDAG(
        regime="natural",
        family_tag=MODULE_META["name"],
        final_var="body",
    )
    dag.imports.add("import cadquery as cq")

    def linear(preferred: str, value: float) -> str:
        return dag.add_param(
            reg.claim(preferred), round(value, 2), kind="linear", precision=2
        )

    def derived(preferred: str, expr: str) -> str:
        return dag.add_derived(reg.claim(preferred), expr)

    width_value = round(rng.uniform(48.0, 104.0), 2)
    length_value = round(width_value * rng.uniform(1.12, 1.95), 2)
    height_value = round(width_value * rng.uniform(0.38, 0.92), 2)
    wall_value = round(width_value * rng.uniform(0.035, 0.058), 2)
    radius_value = round(
        rng.uniform(max(2.6 * wall_value, 0.14 * width_value), 0.28 * width_value),
        2,
    )

    length = linear("housing_length", length_value)
    width = linear("housing_width", width_value)
    height = linear("housing_height", height_value)
    radius = linear("housing_corner_radius", radius_value)
    wall = linear("housing_wall_t", wall_value)

    outer = reg.claim("housing_outer")
    dag.stages.append(
        StageBlock(
            stage_id=reg.claim("housing_envelope"),
            op_tags=["rect", "extrude", "fillet"],
            stmts=[
                f'{outer} = cq.Workplane("XY").rect({length}, {width}).extrude({height})',
                f'{outer} = {outer}.edges("|Z").fillet({radius})',
            ],
            out_var=outer,
        )
    )

    dag.stages.append(
        StageBlock(
            stage_id=reg.claim("housing_cavity"),
            op_tags=["shell"],
            stmts=[
                f'body = {outer}.faces(">Z").shell(-{wall})',
            ],
            out_var="body",
        )
    )

    has_collar = rng.random() < 0.58
    has_web = rng.random() < 0.42

    if has_collar:
        projection = linear(
            "collar_projection", wall_value * rng.uniform(1.25, 2.65)
        )
        collar_height = linear(
            "collar_height", wall_value * rng.uniform(1.15, 1.85)
        )
        collar_length = derived(
            "collar_length", f"{length} + 2 * {projection}"
        )
        collar_width = derived(
            "collar_width", f"{width} + 2 * {projection}"
        )
        collar_radius = derived(
            "collar_corner_radius", f"{radius} + {projection}"
        )
        collar_bottom = derived(
            "collar_bottom", f"{height} - {collar_height}"
        )
        opening_length = derived(
            "collar_opening_length", f"{length} - {wall}"
        )
        opening_width = derived(
            "collar_opening_width", f"{width} - {wall}"
        )
        opening_radius = derived(
            "collar_opening_radius", f"{radius} - {wall} / 2"
        )
        cutter_bottom = derived(
            "collar_cutter_bottom", f"{collar_bottom} - {wall}"
        )
        cutter_height = derived(
            "collar_cutter_height", f"{collar_height} + 2 * {wall}"
        )

        collar = reg.claim("housing_collar")
        cutter = reg.claim("collar_opening_tool")
        dag.stages.append(
            StageBlock(
                stage_id=reg.claim("housing_rim_collar"),
                op_tags=["rect", "extrude", "fillet", "cut", "union"],
                stmts=[
                    f'{collar} = cq.Workplane("XY", origin=(0, 0, {collar_bottom})).rect({collar_length}, {collar_width}).extrude({collar_height})',
                    f'{collar} = {collar}.edges("|Z").fillet({collar_radius})',
                    f'{cutter} = cq.Workplane("XY", origin=(0, 0, {cutter_bottom})).rect({opening_length}, {opening_width}).extrude({cutter_height})',
                    f'{cutter} = {cutter}.edges("|Z").fillet({opening_radius})',
                    f"{collar} = {collar}.cut({cutter})",
                    f"body = body.union({collar})",
                ],
                out_var="body",
            )
        )

    if has_web:
        web_thickness = linear(
            "web_thickness", wall_value * rng.uniform(0.8, 1.25)
        )
        web_height = linear(
            "web_height", (height_value - wall_value) * rng.uniform(0.28, 0.62)
        )
        web_offset = linear(
            "web_offset", length_value * rng.uniform(0.06, 0.18)
        )
        web_bottom = derived("web_bottom", f"{wall} / 2")
        web_depth = derived("web_depth", f"{web_height} + {wall} / 2")
        web_span = derived("web_span", f"{width} - {wall}")
        web = reg.claim("housing_cross_web")
        web_x = web_offset if rng.random() < 0.5 else f"-{web_offset}"

        dag.stages.append(
            StageBlock(
                stage_id=reg.claim("housing_internal_web"),
                op_tags=["rect", "extrude", "union"],
                stmts=[
                    f'{web} = cq.Workplane("XY", origin=({web_x}, 0, {web_bottom})).rect({web_thickness}, {web_span}).extrude({web_depth})',
                    f"body = body.union({web})",
                ],
                out_var="body",
            )
        )

    return dag
