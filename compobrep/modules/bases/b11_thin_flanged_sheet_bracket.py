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
    "name": "b11_thin_flanged_sheet_bracket",
    "role": "base",
    "target_regimes": ["natural", "regime_a"],
    "hard_tiers": ["07_prismatic_3axis_mech"],
}


def build_base(rng: random.Random, reg: NameRegistry) -> DesignDAG:
    profile = rng.choice(("rail", "rail", "u_bracket"))
    is_u = profile == "u_bracket"
    body = reg.claim("body")
    dag = DesignDAG(
        regime=rng.choice(MODULE_META["target_regimes"]),
        family_tag=MODULE_META["name"],
        final_var=body,
    )

    def linear(label: str, value: float) -> str:
        return dag.add_param(reg.claim(label), round(value, 2), kind="linear", precision=2)

    def ratio(label: str, value: float) -> str:
        return dag.add_param(reg.claim(label), round(value, 4), kind="ratio", precision=4)

    def derived(label: str, expr: str) -> str:
        return dag.add_derived(reg.claim(label), expr)

    def stage(label: str, tags: list[str], statements: list[str], output: str) -> None:
        dag.stages.append(StageBlock(reg.claim(label), tags, statements, output))

    span_value = rng.uniform(132.0, 188.0)
    width_value = rng.uniform(64.0, 108.0) if is_u else rng.uniform(58.0, 112.0)
    length = linear("rail_length", span_value)
    width = linear("rail_width", width_value)
    thickness_ratio = ratio(
        "sheet_fraction",
        rng.uniform(0.054, 0.108) if is_u else rng.uniform(0.049, 0.099),
    )
    flange_ratio = ratio("flange_fraction", rng.uniform(0.155, 0.195))
    web_ratio = ratio(
        "web_fraction",
        rng.uniform(0.36, 0.44) if is_u else rng.uniform(0.61, 0.77),
    )
    slot_ratio = ratio("slot_fraction", rng.uniform(0.175, 0.225))
    slot_width_ratio = ratio("slot_width_fraction", rng.uniform(0.095, 0.125))
    fastener_ratio = ratio("fastener_fraction", rng.uniform(0.265, 0.305))
    head_ratio = ratio("head_diameter_ratio", rng.uniform(1.55, 1.72))
    seat_ratio = ratio("seat_depth_fraction", rng.uniform(0.28, 0.42))
    pitch_ratio = ratio("mount_pitch_fraction", rng.uniform(0.55, 0.63))
    corner_ratio = ratio("corner_fraction", rng.uniform(0.17, 0.23))

    sheet_t = derived("sheet_t", f"{length} * {thickness_ratio}")
    flange_w = derived("flange_w", f"{length} * {flange_ratio}")
    flange_x = derived("flange_x", f"0.5 * ({length} - {flange_w})")
    web_w = derived("web_w", f"{width} * {web_ratio}")
    web_l = derived("web_l", f"{length} - {flange_w}")
    web_y = derived("web_y", f"0.5 * ({web_w} - {width})" if is_u else "0")
    corner_r = derived(
        "corner_r",
        f"min({corner_ratio} * {flange_w}, 0.065 * {width}, 0.40 * {sheet_t})",
    )
    mount_x_pitch = derived("mount_x_pitch", f"2 * {flange_x}")
    mount_y_pitch = derived("mount_y_pitch", f"{width} * {pitch_ratio}")
    shank_d = derived(
        "shank_d",
        f"min({fastener_ratio} * {flange_w}, 0.115 * {width})",
    )
    head_d = derived("head_d", f"{head_ratio} * {shank_d}")
    seat_z = derived("seat_z", f"{seat_ratio} * {sheet_t}")
    slot_l = derived("slot_l", f"{slot_ratio} * {length}")
    slot_w = derived(
        "slot_w",
        f"min({slot_width_ratio} * {width}, 0.38 * {slot_l})",
    )
    slot_x = derived("slot_x", f"0.245 * ({length} - 2 * {flange_w})")
    slot_y = derived("slot_y", f"{web_y}")
    cut_pad = derived("cut_pad", f"0.18 * {sheet_t}")
    cut_depth = derived("slot_cut_depth", f"{sheet_t} + 2 * {cut_pad}")

    web = reg.claim("web_blank")
    flange = reg.claim("end_flange")
    flanges = reg.claim("end_flanges")
    blank = reg.claim("bracket_blank")
    rounded = reg.claim("rounded_blank")
    drilled = reg.claim("drilled_blank")
    slot_tool = reg.claim("slot_tool")
    slot_pair = reg.claim("slot_pair")

    stage(
        "form_web",
        ["rect", "extrude"],
        [
            f"{web} = cq.Workplane('XY').center(0, {web_y}).rect({web_l}, {web_w}).extrude({sheet_t})",
        ],
        web,
    )

    stage(
        "form_end_flanges",
        ["rect", "extrude", "mirror", "union"],
        [
            f"{flange} = cq.Workplane('XY').center({flange_x}, 0).rect({flange_w}, {width}).extrude({sheet_t})",
            f"{flanges} = {flange}.mirror(mirrorPlane='YZ', basePointVector=(0, 0, 0), union=True)",
            f"{blank} = {web}.union({flanges}).clean()",
        ],
        blank,
    )

    stage(
        "round_profile",
        ["fillet"],
        [
            f"{rounded} = {blank}.edges('|Z').fillet({corner_r})",
        ],
        rounded,
    )

    stage(
        "counterbore_mounts",
        ["workplane", "rarray", "cboreHole"],
        [
            f"{drilled} = {rounded}.faces('>Z').workplane(centerOption='ProjectedOrigin', origin=(0, 0, {sheet_t})).rarray({mount_x_pitch}, {mount_y_pitch}, 2, 2).cboreHole({shank_d}, {head_d}, {seat_z})",
        ],
        drilled,
    )

    stage(
        "cut_adjustment_slots",
        ["slot2D", "extrude", "mirror", "cut"],
        [
            f"{slot_tool} = cq.Workplane('XY', origin=(0, 0, -{cut_pad})).center({slot_x}, {slot_y}).slot2D({slot_l}, {slot_w}).extrude({cut_depth})",
            f"{slot_pair} = {slot_tool}.mirror(mirrorPlane='YZ', basePointVector=(0, 0, 0), union=True)",
            f"{body} = {drilled}.cut({slot_pair}).clean()",
        ],
        body,
    )

    return dag
