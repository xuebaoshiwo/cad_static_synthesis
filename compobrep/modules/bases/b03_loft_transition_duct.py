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
    "name": "b03_loft_transition_duct",
    "role": "base",
    "target_regimes": ["hard_tier"],
    "hard_tiers": ["02_freeform_loft_spline"],
}


def build_base(rng: random.Random, reg: NameRegistry) -> DesignDAG:
    dag = DesignDAG(
        regime="hard_tier",
        family_tag=MODULE_META["name"],
        final_var="body",
    )

    def linear(preferred: str, value: float) -> str:
        return dag.add_param(
            reg.claim(preferred),
            round(value, 4),
            kind="linear",
            precision=4,
        )

    def ratio(preferred: str, value: float) -> str:
        return dag.add_param(
            reg.claim(preferred),
            round(value, 6),
            kind="ratio",
            precision=6,
        )

    def derived(preferred: str, expr: str) -> str:
        return dag.add_derived(reg.claim(preferred), expr)

    scale = rng.uniform(22.0, 48.0)
    height_value = scale * rng.uniform(1.65, 2.65)

    has_flange = rng.random() < 0.72
    has_middle = rng.random() < 0.85
    passage_type = rng.choices(
        ("through", "cavity", "solid"),
        weights=(65, 25, 10),
        k=1,
    )[0]

    circle_control = 4.0 * (math.sqrt(2.0) - 1.0) / 3.0

    inlet_style, outlet_style = rng.choice(
        (
            ("rounded_rect", "round"),
            ("rounded_rect", "oval"),
            ("oval", "round"),
            ("round", "rounded_rect"),
            ("oval", "rounded_rect"),
            ("round", "oval"),
        )
    )

    def section_dimensions(
        style: str,
        nominal_radius: float,
    ) -> tuple[float, float, float]:
        if style == "round":
            return nominal_radius, nominal_radius, circle_control

        if style == "oval":
            aspect = rng.uniform(1.14, 1.40)
            return (
                nominal_radius * math.sqrt(aspect),
                nominal_radius / math.sqrt(aspect),
                circle_control,
            )

        aspect = rng.uniform(1.12, 1.42)
        return (
            nominal_radius * math.sqrt(aspect),
            nominal_radius / math.sqrt(aspect),
            rng.uniform(0.76, 0.89),
        )

    inlet_radius = scale * rng.uniform(0.98, 1.12)
    outlet_radius = scale * rng.uniform(0.69, 0.91)

    if rng.random() < 0.25:
        inlet_radius, outlet_radius = outlet_radius, inlet_radius

    inlet_x_value, inlet_y_value, inlet_k_value = section_dimensions(
        inlet_style,
        inlet_radius,
    )
    outlet_x_value, outlet_y_value, outlet_k_value = section_dimensions(
        outlet_style,
        outlet_radius,
    )

    if rng.random() < 0.5:
        inlet_x_value, inlet_y_value = inlet_y_value, inlet_x_value
        outlet_x_value, outlet_y_value = outlet_y_value, outlet_x_value

    height = linear("duct_height", height_value)

    def register_section(
        prefix: str,
        style: str,
        x_value: float,
        y_value: float,
        control_value: float,
    ) -> tuple[str, str, str]:
        if style == "round":
            radius = linear(f"{prefix}_radius", x_value)
            x_radius = radius
            y_radius = radius
        else:
            x_radius = linear(f"{prefix}_half_x", x_value)
            y_radius = linear(f"{prefix}_half_y", y_value)

        control = ratio(f"{prefix}_control", control_value)
        return x_radius, y_radius, control

    inlet_x, inlet_y, inlet_k = register_section(
        "inlet",
        inlet_style,
        inlet_x_value,
        inlet_y_value,
        inlet_k_value,
    )
    outlet_x, outlet_y, outlet_k = register_section(
        "outlet",
        outlet_style,
        outlet_x_value,
        outlet_y_value,
        outlet_k_value,
    )

    minimum_radius = min(
        inlet_x_value,
        inlet_y_value,
        outlet_x_value,
        outlet_y_value,
    )

    profile_fn = reg.claim("duct_profile")
    dag.add_helper(
        HelperDef(
            name=profile_fn,
            source=(
                f"def {profile_fn}(plane, rx, ry, control):\n"
                "    cx = rx * control\n"
                "    cy = ry * control\n"
                "    return (\n"
                "        plane.moveTo(rx, 0)\n"
                "        .bezier([(rx, cy), (cx, ry), (0, ry)], "
                "includeCurrent=True)\n"
                "        .bezier([(-cx, ry), (-rx, cy), (-rx, 0)], "
                "includeCurrent=True)\n"
                "        .bezier([(-rx, -cy), (-cx, -ry), (0, -ry)], "
                "includeCurrent=True)\n"
                "        .bezier([(cx, -ry), (rx, -cy), (rx, 0)], "
                "includeCurrent=True)\n"
                "        .close()\n"
                "    )"
            ),
        )
    )

    if has_flange:
        flange_t_value = scale * rng.uniform(0.13, 0.21)
        flange_t = linear("flange_thickness", flange_t_value)

        flange_overlap = linear(
            "flange_overlap",
            flange_t_value * rng.uniform(0.40, 0.58),
        )
        loft_start = derived(
            "loft_start_z",
            f"{flange_t} - {flange_overlap}",
        )
        loft_span = derived(
            "loft_span",
            f"{height} - {loft_start}",
        )

        flange_margin = linear(
            "flange_margin",
            scale * rng.uniform(0.24, 0.36),
        )
        flange_x = derived(
            "flange_half_x",
            f"{inlet_x} + {flange_margin}",
        )
        flange_y = derived(
            "flange_half_y",
            f"{inlet_y} + {flange_margin}",
        )
        flange_control = ratio(
            "flange_control",
            max(inlet_k_value, rng.uniform(0.72, 0.84)),
        )
    else:
        loft_start = None
        loft_span = height

    if has_middle:
        station_fraction_value = rng.uniform(0.43, 0.57)
        station_fraction = ratio(
            "middle_fraction",
            station_fraction_value,
        )

        middle_rise = derived(
            "middle_rise",
            f"{loft_span} * {station_fraction}",
        )
        outlet_rise = derived(
            "outlet_rise",
            f"{loft_span} - {middle_rise}",
        )

        middle_blend_value = rng.uniform(0.40, 0.60)
        middle_blend = ratio(
            "middle_blend",
            middle_blend_value,
        )

        middle_x_factor_value = rng.uniform(0.96, 1.09)
        middle_y_factor_value = rng.uniform(0.96, 1.09)

        middle_x_factor = ratio(
            "middle_x_factor",
            middle_x_factor_value,
        )
        middle_y_factor = ratio(
            "middle_y_factor",
            middle_y_factor_value,
        )

        middle_x = derived(
            "middle_half_x",
            f"({inlet_x} * (1 - {middle_blend}) + "
            f"{outlet_x} * {middle_blend}) * {middle_x_factor}",
        )
        middle_y = derived(
            "middle_half_y",
            f"({inlet_y} * (1 - {middle_blend}) + "
            f"{outlet_y} * {middle_blend}) * {middle_y_factor}",
        )

        middle_k_value = (
            inlet_k_value * (1.0 - middle_blend_value)
            + outlet_k_value * middle_blend_value
            + rng.uniform(-0.035, 0.035)
        )
        middle_k = ratio(
            "middle_control",
            min(0.89, max(0.53, middle_k_value)),
        )

        middle_x_value = (
            inlet_x_value * (1.0 - middle_blend_value)
            + outlet_x_value * middle_blend_value
        ) * middle_x_factor_value
        middle_y_value = (
            inlet_y_value * (1.0 - middle_blend_value)
            + outlet_y_value * middle_blend_value
        ) * middle_y_factor_value

        minimum_radius = min(
            minimum_radius,
            middle_x_value,
            middle_y_value,
        )
    else:
        outlet_rise = loft_span

    sections = reg.claim("duct_sections")
    inlet_plane = 'cq.Workplane("XY")'

    if loft_start is not None:
        inlet_plane = f"{inlet_plane}.workplane(offset={loft_start})"

    loft_stmts = [
        f"{sections} = {profile_fn}("
        f"{inlet_plane}, {inlet_x}, {inlet_y}, {inlet_k})",
    ]

    if has_middle:
        loft_stmts.append(
            f"{sections} = {profile_fn}("
            f"{sections}.workplane(offset={middle_rise}), "
            f"{middle_x}, {middle_y}, {middle_k})"
        )

    loft_stmts.extend(
        [
            f"{sections} = {profile_fn}("
            f"{sections}.workplane(offset={outlet_rise}), "
            f"{outlet_x}, {outlet_y}, {outlet_k})",
            f"body = {sections}.loft(ruled=False, combine=False)",
        ]
    )

    dag.stages.append(
        StageBlock(
            stage_id=reg.claim("transition_loft"),
            op_tags=["bezier", "workplane", "loft"],
            stmts=loft_stmts,
            out_var="body",
        )
    )

    if has_flange:
        flange = reg.claim("base_flange")

        dag.stages.append(
            StageBlock(
                stage_id=reg.claim("flange_collar"),
                op_tags=["bezier", "extrude", "union"],
                stmts=[
                    f'{flange} = {profile_fn}(cq.Workplane("XY"), '
                    f"{flange_x}, {flange_y}, {flange_control})"
                    f".extrude({flange_t})",
                    f"body = body.union({flange})",
                ],
                out_var="body",
            )
        )

    if passage_type != "solid":
        bore_radius = linear(
            "passage_radius",
            minimum_radius * rng.uniform(0.40, 0.57),
        )
        cut_clearance = linear(
            "passage_clearance",
            scale * rng.uniform(0.045, 0.085),
        )
        cutter = reg.claim("passage_tool")

        if passage_type == "through":
            cut_start = derived(
                "passage_start_z",
                f"-{cut_clearance}",
            )
            cut_depth = derived(
                "passage_depth",
                f"{height} + 2 * {cut_clearance}",
            )
            stage_name = "coaxial_through_bore"
        else:
            floor_thickness = linear(
                "cavity_floor_thickness",
                scale * rng.uniform(0.23, 0.34),
            )
            cut_start = floor_thickness
            cut_depth = derived(
                "passage_depth",
                f"{height} - {floor_thickness} + {cut_clearance}",
            )
            stage_name = "coaxial_cavity"

        dag.stages.append(
            StageBlock(
                stage_id=reg.claim(stage_name),
                op_tags=["workplane", "circle", "extrude", "cut"],
                stmts=[
                    f'{cutter} = cq.Workplane("XY")'
                    f".workplane(offset={cut_start})"
                    f".circle({bore_radius}).extrude({cut_depth})",
                    f"body = body.cut({cutter})",
                ],
                out_var="body",
            )
        )

    return dag
