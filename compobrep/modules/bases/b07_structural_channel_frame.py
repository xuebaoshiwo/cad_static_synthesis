from __future__ import annotations

import math
import random

from compobrep.compiler import DesignDAG, DerivedSpec, HelperDef, NameRegistry, ParamSpec, StageBlock


MODULE_META = {
    "name": "b07_structural_channel_frame",
    "role": "base",
    "target_regimes": ["natural", "hard_tier"],
    "hard_tiers": ["07_prismatic_3axis_mech"],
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

    def ratio(preferred: str, value: float) -> str:
        return dag.add_param(
            reg.claim(preferred), round(value, 4), kind="ratio", precision=4
        )

    def count(preferred: str, value: int) -> str:
        return dag.add_param(
            reg.claim(preferred), value, kind="count", precision=0
        )

    def derived(preferred: str, expr: str) -> str:
        return dag.add_derived(reg.claim(preferred), expr)

    def stage(
        preferred: str, tags: list[str], stmts: list[str], out_var: str
    ) -> None:
        dag.stages.append(
            StageBlock(
                stage_id=reg.claim(preferred),
                op_tags=tags,
                stmts=stmts,
                out_var=out_var,
            )
        )

    width_value = round(rng.uniform(58.0, 104.0), 2)
    length_value = round(width_value * rng.uniform(3.4, 4.8), 2)
    height_value = round(width_value * rng.uniform(0.62, 0.82), 2)
    wall_value = round(width_value * rng.uniform(0.085, 0.115), 2)
    floor_value = round(height_value * rng.uniform(0.115, 0.155), 2)
    end_value = round(width_value * rng.uniform(0.115, 0.155), 2)
    shelf_value = round(width_value * rng.uniform(0.125, 0.165), 2)
    rise_value = round(height_value * rng.uniform(0.145, 0.195), 2)
    window_count_value = rng.randint(3, 5)
    mount_count_value = rng.randint(3, 5)
    window_height_value = round(
        (height_value - floor_value - rise_value) * rng.uniform(0.50, 0.64), 2
    )
    hole_radius_value = round(shelf_value * rng.uniform(0.145, 0.185), 2)
    seat_radius_value = round(shelf_value * rng.uniform(0.275, 0.325), 2)
    seat_depth_value = round(rise_value * rng.uniform(0.27, 0.42), 2)
    corner_value = round(wall_value * rng.uniform(0.25, 0.43), 2)
    clearance_value = round(min(wall_value, floor_value) * 0.35, 2)

    length = linear("frame_length", length_value)
    width = linear("frame_width", width_value)
    height = linear("frame_height", height_value)
    wall = linear("side_wall_thickness", wall_value)
    floor = linear("bottom_web_thickness", floor_value)
    end = linear("end_web_thickness", end_value)
    shelf = linear("mounting_shelf_width", shelf_value)
    rise = linear("mounting_shelf_rise", rise_value)
    corner = linear("outer_corner_radius", corner_value)
    clearance = linear("cutter_overrun", clearance_value)
    window_count = count("side_window_count", window_count_value)
    window_height = linear("side_window_height", window_height_value)
    window_fill = ratio("side_window_fill", rng.uniform(0.68, 0.79))
    mount_count = count("mount_station_count", mount_count_value)
    mount_inset = linear(
        "mount_station_inset", width_value * rng.uniform(0.19, 0.28)
    )
    hole_radius = linear("mount_hole_radius", hole_radius_value)
    seat_radius = linear("mount_seat_radius", seat_radius_value)
    seat_depth = linear("mount_seat_depth", seat_depth_value)

    cavity_length = derived("cavity_length", f"{length} - 2 * {end}")
    cavity_width = derived("cavity_width", f"{width} - 2 * {wall}")
    trough_width = derived("trough_width", f"{cavity_width} - 2 * {shelf}")
    shelf_top = derived("shelf_top_z", f"{floor} + {rise}")
    upper_depth = derived(
        "upper_pocket_depth", f"{height} - {shelf_top} + {clearance}"
    )
    lower_depth = derived(
        "lower_pocket_depth", f"{height} - {floor} + {clearance}"
    )
    window_pitch = derived("side_window_pitch", f"{cavity_length} / {window_count}")
    window_length = derived(
        "side_window_length", f"{window_pitch} * {window_fill}"
    )
    window_z = derived("side_window_z", f"({height} + {shelf_top}) / 2")
    transverse_depth = derived(
        "transverse_cut_depth", f"{width} + 2 * {clearance}"
    )
    mount_y = derived("mount_row_y", f"({cavity_width} - {shelf}) / 2")
    mount_span = derived(
        "mount_station_span", f"{cavity_length} - 2 * {mount_inset}"
    )
    mount_pitch = derived(
        "mount_station_pitch", f"{mount_span} / ({mount_count} - 1)"
    )
    drill_depth = derived("mount_drill_depth", f"{shelf_top} + 2 * {clearance}")
    seat_bottom = derived("mount_seat_bottom", f"{shelf_top} - {seat_depth}")

    blank = reg.claim("frame_blank")
    upper_tool = reg.claim("upper_pocket_tool")
    open_frame = reg.claim("open_frame")
    lower_tool = reg.claim("trough_tool")
    stepped_frame = reg.claim("stepped_frame")
    window_points = reg.claim("window_centers")
    window_tool = reg.claim("side_window_tool")
    pierced_frame = reg.claim("pierced_frame")
    mount_points = reg.claim("mount_centers")
    drill_tool = reg.claim("mount_drill_tool")
    drilled_frame = reg.claim("drilled_frame")
    seat_tool = reg.claim("mount_seat_tool")
    index = reg.claim("station_index")
    side = reg.claim("row_sign")

    stage(
        "frame_stock",
        ["box", "fillet"],
        [
            f'{blank} = (cq.Workplane("XY")'
            f'.box({length}, {width}, {height}, centered=(True, True, False))'
            f'.edges("|Z").fillet({corner}))',
        ],
        blank,
    )

    stage(
        "open_channel",
        ["rect", "extrude", "cut"],
        [
            f'{upper_tool} = (cq.Workplane("XY", origin=(0, 0, {shelf_top}))'
            f'.rect({cavity_length}, {cavity_width}).extrude({upper_depth}))',
            f"{open_frame} = {blank}.cut({upper_tool})",
        ],
        open_frame,
    )

    stage(
        "stepped_mounting_shelves",
        ["rect", "extrude", "cut"],
        [
            f'{lower_tool} = (cq.Workplane("XY", origin=(0, 0, {floor}))'
            f'.rect({cavity_length}, {trough_width}).extrude({lower_depth}))',
            f"{stepped_frame} = {open_frame}.cut({lower_tool})",
        ],
        stepped_frame,
    )

    stage(
        "side_lightening_windows",
        ["pattern", "slot", "extrude", "cut"],
        [
            f"{window_points} = ["
            f"(({index} - ({window_count} - 1) / 2) * {window_pitch}, {window_z}) "
            f"for {index} in range({window_count})]",
            f'{window_tool} = (cq.Workplane("XZ", origin=(0, {width} / 2 + {clearance}, 0))'
            f'.pushPoints({window_points}).slot2D({window_length}, {window_height})'
            f'.extrude({transverse_depth}))',
            f"{pierced_frame} = {stepped_frame}.cut({window_tool})",
        ],
        pierced_frame,
    )

    stage(
        "shelf_mounting_bores",
        ["pattern", "circle", "extrude", "cut"],
        [
            f"{mount_points} = ["
            f"(-{mount_span} / 2 + {index} * {mount_pitch}, {side} * {mount_y}) "
            f"for {index} in range({mount_count}) for {side} in (-1, 1)]",
            f'{drill_tool} = (cq.Workplane("XY", origin=(0, 0, -{clearance}))'
            f'.pushPoints({mount_points}).circle({hole_radius}).extrude({drill_depth}))',
            f"{drilled_frame} = {pierced_frame}.cut({drill_tool})",
        ],
        drilled_frame,
    )

    stage(
        "shelf_counterbores",
        ["pattern", "circle", "extrude", "cut", "counterbore"],
        [
            f'{seat_tool} = (cq.Workplane("XY", origin=(0, 0, {seat_bottom}))'
            f'.pushPoints({mount_points}).circle({seat_radius})'
            f'.extrude({seat_depth} + {clearance}))',
            f"body = {drilled_frame}.cut({seat_tool}).clean()",
        ],
        "body",
    )

    return dag
