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
    "name": "b09_spline_organic_plate",
    "role": "base",
    "target_regimes": ["hard_tier"],
    "hard_tiers": ["02_freeform_loft_spline", "08_hybrid_rare_ops"],
}


def build_base(rng: random.Random, reg: NameRegistry) -> DesignDAG:
    dag = DesignDAG(
        regime="hard_tier",
        family_tag=MODULE_META["name"],
        final_var="body",
    )
    dag.imports.add("import math")

    def linear(name: str, value: float) -> str:
        return dag.add_param(
            reg.claim(name), round(value, 3), kind="linear", precision=3
        )

    def ratio(name: str, value: float) -> str:
        return dag.add_param(
            reg.claim(name), round(value, 5), kind="ratio", precision=5
        )

    def angle(name: str, value: float) -> str:
        return dag.add_param(
            reg.claim(name), round(value, 3), kind="angle", precision=3
        )

    def count(name: str, value: int) -> str:
        return dag.add_param(
            reg.claim(name), value, kind="count", precision=0
        )

    def derived(name: str, expr: str) -> str:
        return dag.add_derived(reg.claim(name), expr)

    radius_value = rng.uniform(29.0, 56.0)
    aspect_value = rng.uniform(1.12, 1.58)
    thickness_value = radius_value * rng.uniform(0.17, 0.27)
    deck_height_value = radius_value * rng.uniform(0.085, 0.145)
    hub_height_value = radius_value * rng.uniform(0.065, 0.115)
    hub_radius_value = radius_value * rng.uniform(0.265, 0.345)
    bore_radius_value = hub_radius_value * rng.uniform(0.42, 0.61)
    overlap_value = thickness_value * rng.uniform(0.10, 0.16)

    outer_radius = linear("plate_reference_r", radius_value)
    aspect = ratio("plate_aspect", aspect_value)
    thickness = linear("plate_thickness", thickness_value)
    stations = count("profile_station_count", rng.choice((24, 28, 32, 36)))
    lobes = count("profile_lobe_count", rng.choice((2, 3, 4)))
    eccentricity = ratio("profile_eccentricity", rng.uniform(0.035, 0.085))
    lobe_ratio = ratio("profile_lobe_ratio", rng.uniform(0.035, 0.075))
    shoulder_ratio = ratio("profile_shoulder_ratio", rng.uniform(0.012, 0.032))
    nose_angle = angle("profile_nose_angle", rng.uniform(-38.0, 38.0))
    lobe_angle = angle("profile_lobe_angle", rng.uniform(-75.0, 75.0))
    shoulder_angle = angle("profile_shoulder_angle", rng.uniform(-90.0, 90.0))

    deck_rx = linear(
        "deck_radius_x", radius_value * aspect_value * rng.uniform(0.55, 0.65)
    )
    deck_ry = linear("deck_radius_y", radius_value * rng.uniform(0.54, 0.64))
    deck_height = linear("deck_height", deck_height_value)
    deck_shift = linear("deck_shift_x", radius_value * rng.uniform(0.025, 0.065))
    hub_radius = linear("hub_radius", hub_radius_value)
    hub_height = linear("hub_height", hub_height_value)
    bore_radius = linear("bore_radius", bore_radius_value)
    overlap = linear("joint_overlap", overlap_value)
    cutter_margin = linear("bore_margin", thickness_value * rng.uniform(0.12, 0.20))

    deck_start = derived("deck_start_z", f"{thickness} - {overlap}")
    deck_top = derived("deck_top_z", f"{thickness} + {deck_height}")
    deck_extrusion = derived("deck_extrusion", f"{deck_height} + {overlap}")
    hub_start = derived("hub_start_z", f"{deck_top} - {overlap}")
    hub_extrusion = derived("hub_extrusion", f"{hub_height} + {overlap}")
    overall_height = derived("plate_overall_height", f"{deck_top} + {hub_height}")
    cutter_height = derived(
        "bore_cutter_height", f"{overall_height} + 2 * {cutter_margin}"
    )

    profile_helper = reg.claim("organic_profile_pts")
    dag.add_helper(
        HelperDef(
            name=profile_helper,
            source=(
                f"def {profile_helper}(radius, aspect, stations, lobes, eccentricity, "
                "lobe_ratio, shoulder_ratio, nose_angle, lobe_angle, shoulder_angle):\n"
                "    nose_phase = math.radians(nose_angle)\n"
                "    lobe_phase = math.radians(lobe_angle)\n"
                "    shoulder_phase = math.radians(shoulder_angle)\n"
                "    points = []\n"
                "    for i in range(stations):\n"
                "        theta = math.tau * i / stations\n"
                "        radial_factor = (\n"
                "            1 + eccentricity * math.cos(theta - nose_phase)\n"
                "            + lobe_ratio * math.cos(lobes * theta - lobe_phase)\n"
                "            + shoulder_ratio * math.sin((lobes + 1) * theta - shoulder_phase)\n"
                "        )\n"
                "        local_radius = radius * radial_factor\n"
                "        x = aspect * local_radius * math.cos(theta)\n"
                "        y = local_radius * math.sin(theta)\n"
                "        points.append((x, y))\n"
                "    return points"
            ),
        )
    )

    profile_points = reg.claim("plate_profile_points")
    plate = reg.claim("organic_plate")
    deck = reg.claim("raised_deck")
    stepped_plate = reg.claim("stepped_plate")
    hub = reg.claim("central_hub")
    housing = reg.claim("plate_housing")
    bore_tool = reg.claim("central_bore_tool")

    dag.stages.append(
        StageBlock(
            stage_id=reg.claim("organic_plate_profile"),
            op_tags=["spline", "extrude"],
            stmts=[
                (
                    f"{profile_points} = {profile_helper}("
                    f"{outer_radius}, {aspect}, {stations}, {lobes}, "
                    f"{eccentricity}, {lobe_ratio}, {shoulder_ratio}, "
                    f"{nose_angle}, {lobe_angle}, {shoulder_angle})"
                ),
                (
                    f'{plate} = (cq.Workplane("XY")'
                    f".spline({profile_points}, periodic=True, makeWire=True)"
                    f".extrude({thickness}))"
                ),
            ],
            out_var=plate,
        )
    )

    dag.stages.append(
        StageBlock(
            stage_id=reg.claim("organic_plate_deck"),
            op_tags=["ellipse", "extrude", "union"],
            stmts=[
                (
                    f'{deck} = (cq.Workplane("XY", origin=(0, 0, {deck_start}))'
                    f".center({deck_shift}, 0)"
                    f".ellipse({deck_rx}, {deck_ry})"
                    f".extrude({deck_extrusion}))"
                ),
                f"{stepped_plate} = {plate}.union({deck})",
            ],
            out_var=stepped_plate,
        )
    )

    dag.stages.append(
        StageBlock(
            stage_id=reg.claim("organic_plate_hub"),
            op_tags=["circle", "extrude", "union"],
            stmts=[
                (
                    f'{hub} = (cq.Workplane("XY", origin=(0, 0, {hub_start}))'
                    f".circle({hub_radius})"
                    f".extrude({hub_extrusion}))"
                ),
                f"{housing} = {stepped_plate}.union({hub})",
            ],
            out_var=housing,
        )
    )

    dag.stages.append(
        StageBlock(
            stage_id=reg.claim("organic_plate_bore"),
            op_tags=["circle", "extrude", "cut"],
            stmts=[
                (
                    f'{bore_tool} = (cq.Workplane("XY", origin=(0, 0, -{cutter_margin}))'
                    f".circle({bore_radius})"
                    f".extrude({cutter_height}))"
                ),
                f"body = {housing}.cut({bore_tool})",
            ],
            out_var="body",
        )
    )

    return dag
