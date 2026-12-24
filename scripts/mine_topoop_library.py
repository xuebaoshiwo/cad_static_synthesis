#!/usr/bin/env python3
"""Mine the full 4-Layer TopoOp-CAD Operator Library:
Wave 1 (44 GrabCAD-grounded ops in dependency order: L0 -> L1 -> L2 -> L3)
-> Wave-1 300-sample multi-regime preview & closed-loop deficit analysis
-> Wave 2 (+4 deficit-targeted ops)
-> Structured reports, Turn-1 vs Final ablation, and 4 curated audited sample scripts.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import shutil
import statistics
import sys
import threading
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compobrep.llm_client import RelayLLMClient
from compobrep.witness import audit_cadquery_noop, test_parametric_editability
from topoop.compiler import check_hygiene, compose_one
from topoop.deficit import analyze_wave1_deficits
from topoop.operator_miner import (
    DEFAULT_SEEDS_PATH,
    load_leakfree_seeds,
    mine_operator_agent,
    select_seeds_for_op,
)
from topoop.operator_oracle import shutdown_oracle_pool, verify_operator
from topoop.protocol import OperatorLibrary

DEFAULT_LIB_DIR = ROOT / "topoop" / "library"
DEFAULT_RUN_DIR = Path("/shared/ericd/compobrep_synth_20261224/runs/topoop_v1")
DEFAULT_BENCH_PROFILES = Path("/shared/ericd/compobrep_synth_20261224/data/benchmark_profiles.json")
DEFAULT_BENCH_VOXELS = Path("/shared/ericd/compobrep_synth_20261224/data/benchmark_voxels.npz")

LAYER_SUBDIR = {"L0": "l0", "L1": "l1", "L2": "l2", "L3": "l3"}


# --------------------------------------------------------------------------- Wave 1: 44 GrabCAD-Grounded Operator Specs

def build_wave1_specs() -> dict[str, list[dict[str, Any]]]:
    l0_specs: list[dict[str, Any]] = [
        {
            "op_id": "l0_p01_stadium_slot_profile",
            "layer": "L0",
            "kind": "profile_2d",
            "prefix": "stad",
            "keywords": ["slot2D", "extrude", "fillet"],
            "target_tiers": ["natural"],
            "required_tokens": [".slot2D("],
            "design_goal": (
                "Elongated rounded stadium / oblong mounting contour centered at (0, 0) using `.slot2D(stad_l, stad_w)` "
                "with aspect ratio `stad_l / stad_w` in `[2.1, 3.0]` so its elongated silhouette is clearly distinct "
                "from an oval/ellipse."
            ),
        },
        {
            "op_id": "l0_p02_dogbone_link_profile",
            "layer": "L0",
            "kind": "profile_2d",
            "prefix": "link",
            "keywords": ["threePointArc", "tangentArcPoint", "lineTo"],
            "target_tiers": ["natural"],
            "required_tokens": [[".threePointArc(", ".tangentArcPoint(", ".radiusArc("]],
            "design_goal": (
                "Twin-end mechanical dogbone link contour centered at (0, 0): two circular outer end bosses "
                "separated along X joined by a noticeably narrower straight or tapered waist (waist half-width "
                "in `[0.42, 0.68] * end_r`) using `.moveTo(...)`, `.lineTo(...)`, `.threePointArc(...)`, `.close()`."
            ),
        },
        {
            "op_id": "l0_p03_l_bracket_profile",
            "layer": "L0",
            "kind": "profile_2d",
            "prefix": "lbrk",
            "keywords": ["polyline", "lineTo", "extrude"],
            "target_tiers": ["natural"],
            "design_goal": (
                "Stepped/rounded concave L-bracket 2D contour centered so `(0, 0)` lies inside the solid corner/bbox "
                "(horizontal leg along +X, vertical leg along +Y, inner chamfer or fillet arc at the inside elbow) "
                "with clean proportional leg lengths and wall thicknesses."
            ),
        },
        {
            "op_id": "l0_p04_t_rail_profile",
            "layer": "L0",
            "kind": "profile_2d",
            "prefix": "trail",
            "keywords": ["polyline", "lineTo", "rect"],
            "target_tiers": ["natural"],
            "design_goal": (
                "Symmetric T-section / stepped guide-rail 2D contour centered around `(0, 0)`: wide upper flange "
                "head with beveled/stepped shoulders transitioning into a narrower central vertical stem."
            ),
        },
        {
            "op_id": "l0_p05_u_channel_profile",
            "layer": "L0",
            "kind": "profile_2d",
            "prefix": "uchan",
            "keywords": ["polyline", "lineTo", "threePointArc"],
            "target_tiers": ["natural"],
            "design_goal": (
                "Symmetric U-channel / arched saddle 2D contour centered around `(0, 0)`: solid bottom web "
                "with twin upright side walls enclosing an open top channel (optionally with an arched bottom cutout "
                "via `.threePointArc(...)`), keeping `(0, 0)` inside the contour bbox."
            ),
        },
        {
            "op_id": "l0_p06_cam_keyhole_profile",
            "layer": "L0",
            "kind": "profile_2d",
            "prefix": "cam",
            "keywords": ["threePointArc", "tangentArcPoint", "circle"],
            "target_tiers": ["natural"],
            "required_tokens": [[".threePointArc(", ".tangentArcPoint(", ".radiusArc("]],
            "design_goal": (
                "Eccentric mechanical pear cam / keyhole arc contour centered near `(0, 0)`: large base circular "
                "arc transitioning smoothly via tangent line segments to a smaller offset nose arc along +X "
                "(nose radius `0.38..0.60 * base_r`, center distance `0.85..1.35 * base_r`, exact tangent geometry via math)."
            ),
        },
        {
            "op_id": "l0_p07_trilobe_flange_profile",
            "layer": "L0",
            "kind": "profile_2d",
            "prefix": "tlob",
            "keywords": ["polarArray", "spline", "threePointArc"],
            "target_tiers": ["02_freeform_loft_spline", "natural"],
            "design_goal": (
                "3-lobe or 4-lobe radial bolt-flange contour centered at `(0, 0)` with pronounced rounded radial "
                "ears and concave valleys (`n_lobes` in `[3, 4]`, lobe amplitude `0.20..0.30 * base_r`) generated "
                "cleanly via polar trig coordinates and `.spline(pts, periodic=True).close()` (24-30 points)."
            ),
        },
        {
            "op_id": "l0_p08_chamfered_poly_profile",
            "layer": "L0",
            "kind": "profile_2d",
            "prefix": "cpoly",
            "keywords": ["polygon", "chamfer", "polyline"],
            "target_tiers": ["01_oblique_multi_axis", "natural"],
            "design_goal": (
                "Notched beveled octagonal / trapezoidal mounting plate 2D contour centered at `(0, 0)` combining "
                "asymmetric corner bevels AND twin opposing side relief notches along `+-X` or `+-Y` so its "
                "machined polygonal silhouette is genuinely distinct from a plain rectangle or ellipse."
            ),
        },
        {
            "op_id": "l0_p09_closed_spline_profile",
            "layer": "L0",
            "kind": "profile_2d",
            "prefix": "ospl",
            "keywords": ["spline", "loft"],
            "target_tiers": ["02_freeform_loft_spline"],
            "required_tokens": [".spline("],
            "design_goal": (
                "Asymmetric organic / aerodynamic cam-foil closed `.spline(pts, periodic=True).close()` contour "
                "centered near `(0, 0)` using an asymmetric 2-harmonic polar shape (blunt leading bulb + tapered "
                "curved tail, 18-24 points, guaranteed strictly positive radius so never self-intersecting)."
            ),
        },
        {
            "op_id": "l0_p10_ellipse_flange_profile",
            "layer": "L0",
            "kind": "profile_2d",
            "prefix": "elip",
            "keywords": ["ellipse", "offset2D"],
            "target_tiers": ["08_hybrid_rare_ops", "natural"],
            "required_tokens": [".ellipse("],
            "design_goal": (
                "Clean oval mounting flange contour centered at `(0, 0)` using `.ellipse(elip_rx, elip_ry)` "
                "with moderate industrial oval aspect ratio `elip_rx / elip_ry` in `[1.25, 1.62]` so it stays "
                "geometrically distinct from the much longer stadium slot (`2.1..3.0`)."
            ),
        },
        {
            "op_id": "l0_t01_arc_elbow_path",
            "layer": "L0",
            "kind": "path_3d",
            "prefix": "elbw",
            "keywords": ["sweep", "tangentArcPoint", "threePointArc"],
            "target_tiers": ["03_sweep_torus_manifold"],
            "design_goal": (
                "Smooth 65-105 degree tangent-arc elbow sweep path on `cq.Workplane('XZ')` starting at `(0, 0)` "
                "along `+Z` (straight entry leg -> circular arc bend via `.threePointArc(...)` or `.tangentArcPoint(...)` "
                "-> straight exit leg), with `start_plane='XY'` and conservative `max_section_r <= 0.38 * bend_r`."
            ),
        },
        {
            "op_id": "l0_t02_ubend_return_path",
            "layer": "L0",
            "kind": "path_3d",
            "prefix": "ubnd",
            "keywords": ["sweep", "threePointArc", "tangentArcPoint"],
            "target_tiers": ["03_sweep_torus_manifold"],
            "design_goal": (
                "180-degree U-bend return pipe sweep path on `cq.Workplane('XZ')` starting at `(0, 0)` along `+Z`, "
                "curving smoothly 180 degrees via `.threePointArc(...)` (midpoint at `(bend_r, leg_z + bend_r)`, "
                "endpoint at `(2 * bend_r, leg_z)`) and returning straight along `-Z`, `start_plane='XY'`, "
                "conservative `max_section_r <= 0.35 * bend_r`."
            ),
        },
        {
            "op_id": "l0_t03_sbend_spline_path",
            "layer": "L0",
            "kind": "path_3d",
            "prefix": "sbnd",
            "keywords": ["sweep", "spline"],
            "target_tiers": ["03_sweep_torus_manifold", "02_freeform_loft_spline"],
            "required_tokens": [".spline("],
            "design_goal": (
                "Smooth S-curve offset manifold sweep path on `cq.Workplane('XZ')` using `.spline(pts)` starting "
                "at `(0, 0)` tangent to `+Z` (points `(0, 0), (0, 0.22*h), (0.5*dx, 0.5*h), (dx, 0.78*h), (dx, h)`), "
                "`start_plane='XY'`, conservative `max_section_r <= 0.20 * span_z`."
            ),
        },
        {
            "op_id": "l0_t04_3d_compound_bend_path",
            "layer": "L0",
            "kind": "path_3d",
            "prefix": "cbnd",
            "keywords": ["sweep", "spline"],
            "target_tiers": ["03_sweep_torus_manifold", "01_oblique_multi_axis"],
            "required_tokens": [".spline("],
            "design_goal": (
                "True 3D multi-plane compound-bend manifold sweep path using 3D `(x, y, z)` points passed to "
                "`cq.Workplane('XY').spline(pts)` starting vertically along `+Z` (`(0, 0, 0)` -> `(0, 0, leg_z)` -> "
                "`(0.55*dx, 0.35*dy, 0.55*h)` -> `(dx, 0.85*dy, 0.82*h)` -> `(dx, dy, h)`), with `start_plane='XY'` "
                "and conservative `max_section_r <= 0.18 * h`."
            ),
        },
    ]

    l1_specs: list[dict[str, Any]] = [
        {
            "op_id": "l1_b01_thin_plate_extrude",
            "layer": "L1",
            "consumes_l0": "profile_1",
            "prefix": "tplt",
            "require_thin": True,
            "keywords": ["extrude", "slot2D", "fillet"],
            "target_tiers": ["natural"],
            "design_goal": (
                "Thin aspect-ratio sheet-metal / mounting plate extruded along Z directly from L0 `profile_1`: "
                "`result = cq.Workplane('XY'){prof.wire_expr}.extrude(tplt_t)` where `tplt_t` is strictly in "
                "`[0.055, 0.115] * max(prof.bbox_2d)` so `min_ext / max_ext < 0.14` on EVERY seed! Set `sym_hints={'depth': 'tplt_t'}`."
            ),
        },
        {
            "op_id": "l1_b02_prismatic_extrude",
            "layer": "L1",
            "consumes_l0": "profile_1",
            "prefix": "pris",
            "keywords": ["extrude", "box", "cut"],
            "target_tiers": ["natural"],
            "design_goal": (
                "Medium-to-blocky structural prismatic body extruded directly from L0 `profile_1` with substantial "
                "height `pris_h` in `[0.60, 1.15] * max(prof.bbox_2d)` (distinct blocky aspect vs thin plate!) "
                "and clean flat top/bottom `PlanarPort`s. Set `sym_hints={'depth': 'pris_h', 'height': 'pris_h'}`."
            ),
        },
        {
            "op_id": "l1_b03_stepped_dual_extrude",
            "layer": "L1",
            "consumes_l0": "profile_1",
            "prefix": "stpd",
            "keywords": ["extrude", "circle", "rect"],
            "target_tiers": ["natural", "07_prismatic_3axis_mech"],
            "design_goal": (
                "Two-tier stepped flange/collar base body: extrude L0 `profile_1` to base flange height "
                "`base_h` (`0.22..0.36 * span`), then directly on `result.faces('>Z').workplane()` extrude a "
                "centered concentric upper cylindrical or rectangular collar/tower (`collar_h` `0.38..0.68 * span`, "
                "radius/width safely inside `0.26..0.38 * min(prof.bbox_2d)` so it always lands solidly on the base!)."
            ),
        },
        {
            "op_id": "l1_b04_freeform_loft_duct",
            "layer": "L1",
            "consumes_l0": "profile_2_loft",
            "prefix": "loft",
            "keywords": ["loft", "spline", "ellipse"],
            "target_tiers": ["02_freeform_loft_spline"],
            "required_tokens": [[".loft(", "makeLoft("]],
            "design_goal": (
                "Smooth freeform tapered lofted duct/shroud transitioning from L0 `p0` at `Z=0` to offset/shifted "
                "L0 `p1` at `Z=loft_h` (`0.75..1.35 * max(p0.bbox_2d)`). Prefer idiomatic fluent "
                "`cq.Workplane('XY'){p0.wire_expr}.workplane(offset=loft_h).center(shift_x, shift_y){p1.wire_expr}.loft(ruled=False)` "
                "(keep shift gentle `<= 0.16 * max(p0.bbox_2d)` so loft never twists or self-intersects across diverse L0 profiles!)."
            ),
        },
        {
            "op_id": "l1_b05_swept_manifold_body",
            "layer": "L1",
            "consumes_l0": "profile_and_path",
            "prefix": "swpb",
            "keywords": ["sweep", "tangentArcPoint", "spline"],
            "target_tiers": ["03_sweep_torus_manifold"],
            "required_tokens": [".sweep("],
            "design_goal": (
                "Curved swept pipe/manifold base body using idiomatic fluent "
                "`result = cq.Workplane('{path.start_plane}'){prof.wire_expr}.sweep({path.path_var})` "
                "with a clean integrally-extruded base mounting collar/flange on `XY` at `(0,0,0)` (height `flange_t` "
                "with radius derived from `prof.bbox_2d`) so the manifold has rock-solid flat mounting ports AND `(0,0,0)` inside bbox!"
            ),
        },
        {
            "op_id": "l1_b06_multiview_intersect_sculpt",
            "layer": "L1",
            "consumes_l0": "profile_2_intersect",
            "prefix": "iscl",
            "keywords": ["intersect", "spline", "extrude"],
            "target_tiers": ["06_multiview_sculpt"],
            "required_tokens": [".intersect("],
            "design_goal": (
                "True multi-view sculpted base body formed by orthogonal `.intersect()` of L0 `p0` extruded along Z "
                "(`both=True` around Z=0, half-height sized from `p1.bbox_2d`) and L0 `p1` drawn on `'XZ'` extruded "
                "along Y (`both=True`, half-depth sized from `p0.bbox_2d`), guaranteeing substantial overlap around "
                "`(0,0,0)`, single valid solid, and rich multi-axis faces!"
            ),
        },
        {
            "op_id": "l1_b07_revolved_stepped_hub",
            "layer": "L1",
            "consumes_l0": None,
            "prefix": "rhub",
            "keywords": ["revolve", "chamfer", "circle"],
            "target_tiers": ["04_revolve_spoked_hub", "natural"],
            "required_tokens": [".revolve("],
            "design_goal": (
                "Stepped industrial bearing hub / pulley / shaft flange built on `cq.Workplane('XZ')` using "
                "`.revolve(360, (0, 0, 0), (0, 1, 0))` around global Z axis (from `z=0` upward so `(0,0,0)` sits on "
                "bottom center): wide lower mounting flange, recessed stepped waist groove with angled shoulder, and "
                "flat upper boss crown providing generous flat `<Z` and `>Z` `PlanarPort`s."
            ),
        },
        {
            "op_id": "l1_b08_twist_helical_body",
            "layer": "L1",
            "consumes_l0": "profile_1",
            "prefix": "twst",
            "keywords": ["twistExtrude", "extrude", "spline"],
            "target_tiers": ["08_hybrid_rare_ops", "02_freeform_loft_spline"],
            "required_tokens": [".twistExtrude("],
            "design_goal": (
                "Helical twisted column / fluted rotor body built directly from L0 `profile_1` via "
                "`result = cq.Workplane('XY'){prof.wire_expr}.twistExtrude(twst_h, twist_deg)` with `twst_h` in "
                "`[0.85, 1.55] * max(prof.bbox_2d)` and safe moderate `twist_deg` in `[25.0, 58.0]` (in `aux_params`) "
                "so OCC succeeds cleanly across concave and curved L0 profiles while keeping flat `>Z`/`<Z` ports!"
            ),
        },
        {
            "op_id": "l1_b09_oblique_beveled_housing",
            "layer": "L1",
            "consumes_l0": None,
            "prefix": "obhs",
            "keywords": ["polygon", "chamfer", "transformed", "loft"],
            "target_tiers": ["01_oblique_multi_axis", "07_prismatic_3axis_mech"],
            "design_goal": (
                "Beveled multi-axis industrial housing core with high directional normal entropy: build an "
                "asymmetric octagonal/polygonal stepped housing base on `XY`, add angled sloped upper deck/shoulders "
                "via ruled loft or angled `XZ`/`YZ` bevel `.intersect()` cuts, and keep clean flat top/bottom/side "
                "`PlanarPort`s and `(0,0,0)` inside bbox."
            ),
        },
        {
            "op_id": "l1_b10_hollow_channel_frame",
            "layer": "L1",
            "consumes_l0": None,
            "prefix": "cfrm",
            "keywords": ["box", "cut", "rect", "extrude"],
            "target_tiers": ["07_prismatic_3axis_mech", "05_shell_cavity_housing"],
            "design_goal": (
                "Multi-plane C/H/box structural machine housing frame core built cleanly across XY, XZ, and YZ "
                "workplanes: thick stepped base block with raised side cheek walls, recessed interior bay pocket on "
                "`XY`, and orthogonal side relief/pass-through window cutouts on `XZ` and `YZ`, preserving flat "
                "outer faces on all 3 axes for downstream L2 mounting!"
            ),
        },
    ]

    l2_specs: list[dict[str, Any]] = [
        {
            "op_id": "l2_f01_cbore_bolt_ring",
            "layer": "L2",
            "requires_port": "planar",
            "prefix": "cbrg",
            "keywords": ["cboreHole", "polarArray", "circle"],
            "target_tiers": ["natural", "07_prismatic_3axis_mech"],
            "required_tokens": [".cboreHole(", ".polarArray("],
            "design_goal": (
                "On `port.wp_expr`, drill a polar ring of 4-6 counterbored fastener holes using "
                "`.polarArray(bolt_r, 0, 360, bolt_cnt).cboreHole(hole_d, cbore_d, cbore_depth, depth=hole_depth)` "
                "plus a coaxial central bore (`.circle(center_r).cutBlind(-center_d)`), clamping outer cbore radius "
                "strictly inside `0.76 * port.inscribed_r`, `hole_depth` in `[0.35, 0.70] * port.depth_avail`, and "
                "`cbore_depth` in `[0.25, 0.42] * hole_depth`!"
            ),
        },
        {
            "op_id": "l2_f02_csk_rect_hole_array",
            "layer": "L2",
            "requires_port": "planar",
            "prefix": "cskr",
            "keywords": ["cskHole", "rarray", "pushPoints"],
            "target_tiers": ["natural", "07_prismatic_3axis_mech"],
            "required_tokens": [".cskHole(", [".rarray(", ".pushPoints("]],
            "design_goal": (
                "On `port.wp_expr`, drill a clean 2x2 or 3x2 rectangular pattern of countersunk fastener holes using "
                "`.rarray(pitch_x, pitch_y, nx, ny).cskHole(hole_d, csk_d, 82, depth=hole_depth)` strictly inside "
                "`0.68 * port.span_u` x `0.68 * port.span_v` and `0.68 * port.inscribed_r` (with `csk_d = 1.65 * hole_d` "
                "derived, and `hole_depth` safely >= `0.5 * csk_d` and <= `0.72 * port.depth_avail`)."
            ),
        },
        {
            "op_id": "l2_f03_offset2d_stepped_pocket",
            "layer": "L2",
            "requires_port": "planar",
            "prefix": "ofpk",
            "keywords": ["offset2D", "rect", "cutBlind"],
            "target_tiers": ["08_hybrid_rare_ops", "natural"],
            "required_tokens": [".offset2D("],
            "design_goal": (
                "On `port.wp_expr`, machine a two-step gasket seat / recessed pocket using `.offset2D()`: cut an "
                "outer shallow perimeter recess (`rect` or `polygon` inside `0.74 * port.inscribed_r`, `.cutBlind(-step_d)`), "
                "then cut an inner deeper pocket generated by `.offset2D(-ledge_w).cutBlind(-deep_d)` (clamping `deep_d` "
                "<= `0.68 * port.depth_avail` and `ledge_w` safely smaller than `0.30 * outer_half_size`)."
            ),
        },
        {
            "op_id": "l2_f04_slotted_mount_cutouts",
            "layer": "L2",
            "requires_port": "planar",
            "prefix": "mslt",
            "keywords": ["slot2D", "rarray", "pushPoints"],
            "target_tiers": ["natural", "07_prismatic_3axis_mech"],
            "required_tokens": [".slot2D("],
            "design_goal": (
                "On `port.wp_expr`, machine 2 or 3 parallel oblong mounting slots using `.pushPoints(...)` or "
                "`.rarray(...)` + `.slot2D(slot_l, slot_w).cutBlind(-slot_d)` cleanly bounded inside "
                "`0.72 * port.span_u` x `0.72 * port.span_v` and `0.72 * port.inscribed_r`, with `slot_d` in "
                "`[0.35, 0.72] * port.depth_avail`."
            ),
        },
        {
            "op_id": "l2_f05_spline_relief_pocket",
            "layer": "L2",
            "requires_port": "planar",
            "prefix": "sppk",
            "keywords": ["spline", "cutBlind"],
            "target_tiers": ["02_freeform_loft_spline"],
            "required_tokens": [".spline("],
            "design_goal": (
                "On `port.wp_expr`, machine a smooth closed organic lobed lightening pocket using periodic "
                "`.spline(pts, periodic=True).close().cutBlind(-pock_d)` (16-20 polar points with gentle 3- or 4-lobe "
                "modulation strictly bounded within `0.72 * port.inscribed_r` and depth `[0.30, 0.65] * port.depth_avail`)."
            ),
        },
        {
            "op_id": "l2_f06_stepped_boss_bore",
            "layer": "L2",
            "requires_port": "planar",
            "prefix": "sbss",
            "keywords": ["circle", "extrude", "hole", "cutBlind"],
            "target_tiers": ["natural"],
            "design_goal": (
                "On `port.wp_expr`, build a concentric two-tier stepped pilot boss extruded DIRECTLY from `port.wp_expr` "
                "(ZERO negative-Z `.transformed` overlap hacks!): first extrude outer boss collar `.circle(base_r).extrude(base_h)`, "
                "then on `port.wp_expr` extrude smaller upper pilot shoulder `.circle(pilot_r).extrude(pilot_h)` (or hollow ring "
                "after cutting blind bore), and finish with a clean coaxial blind bore cut directly into the boss!"
            ),
        },
        {
            "op_id": "l2_f07_twin_mount_ears",
            "layer": "L2",
            "requires_port": "planar",
            "prefix": "mear",
            "keywords": ["pushPoints", "circle", "extrude", "hole"],
            "target_tiers": ["natural", "07_prismatic_3axis_mech"],
            "design_goal": (
                "On `port.wp_expr`, build symmetric twin or quad raised circular/stadium mounting pads/ears extruded "
                "DIRECTLY from `port.wp_expr` (strictly inside `0.74 * port.inscribed_r`, ZERO negative-Z overlap hacks!) "
                "with concentric through/blind fastener holes cut cleanly into each raised ear (e.g. extrude hollow "
                "annular pads or cut holes into the host and extrude concentric hollow ear collars)."
            ),
        },
        {
            "op_id": "l2_f08_stiffening_gusset_ribs",
            "layer": "L2",
            "requires_port": "planar",
            "prefix": "grib",
            "keywords": ["rect", "extrude", "rarray"],
            "target_tiers": ["natural", "07_prismatic_3axis_mech"],
            "design_goal": (
                "On `port.wp_expr`, build an array of 2-4 crisp parallel or cruciform stiffening structural web ribs "
                "extruded DIRECTLY from `port.wp_expr` (ZERO negative-Z overlap hacks!), sized strictly inside "
                "`0.74 * port.inscribed_r` so every rib sits solidly on the planar face across all 5 canonical hosts."
            ),
        },
        {
            "op_id": "l2_f09_ellipse_port_collar",
            "layer": "L2",
            "requires_port": "planar",
            "prefix": "elcl",
            "keywords": ["ellipse", "extrude", "cutBlind"],
            "target_tiers": ["08_hybrid_rare_ops", "natural"],
            "required_tokens": [".ellipse("],
            "design_goal": (
                "On `port.wp_expr`, build an oval intake/exhaust port flange collar extruded DIRECTLY from "
                "`port.wp_expr` using `.ellipse(out_rx, out_ry)` (ZERO negative-Z overlap hacks!, `out_rx <= 0.72 * port.inscribed_r`) "
                "with a concentric recessed oval/circular bore cut cleanly through the collar into the host body!"
            ),
        },
        {
            "op_id": "l2_f10_vent_cooling_array",
            "layer": "L2",
            "requires_port": "planar",
            "prefix": "vent",
            "keywords": ["rarray", "rect", "cutBlind"],
            "target_tiers": ["natural", "07_prismatic_3axis_mech"],
            "required_tokens": [[".rarray(", "for "]],
            "design_goal": (
                "On `port.wp_expr`, machine a tidy cooling louver / vent grid of 3-5 rectangular slots using "
                "`.rarray(...)` or a `for` loop + `.rect(vent_l, vent_w).cutBlind(-vent_d)` strictly bounded inside "
                "`0.72 * port.inscribed_r` and depth `[0.30, 0.68] * port.depth_avail`."
            ),
        },
        {
            "op_id": "l2_f11_shell_cavity_wall",
            "layer": "L2",
            "requires_port": "body_shell",
            "prefix": "shlw",
            "keywords": ["shell", "faces"],
            "target_tiers": ["05_shell_cavity_housing"],
            "required_tokens": [".shell("],
            "design_goal": (
                "Hollow the host solid cleanly into a thin-walled open cavity housing via "
                "`result = result.faces('{face_sel}').shell(-wall_t)` where `face_sel = rng.choice(port.shell_faces)` "
                "and `wall_t` is conservatively clamped in `[0.045 * port.min_dim, 0.115 * port.min_dim]` (and `>= 0.8`)."
            ),
        },
        {
            "op_id": "l2_f12_cross_axis_bore_keyway",
            "layer": "L2",
            "requires_port": "body_cross_axis",
            "prefix": "xbkw",
            "keywords": ["cut", "circle", "rect", "extrude"],
            "target_tiers": ["07_prismatic_3axis_mech", "04_revolve_spoked_hub"],
            "design_goal": (
                "Machine an orthogonal side cross-bore + rectangular keyway notch through the host body on `'XZ'` or `'YZ'` "
                "centered at `(port.cx, port.cy, port.cz)` (using `both=True` extrusion spanning `1.25 * host_span` derived!), "
                "sizing bore radius strictly to `[0.16, 0.28] * min(cross_span_u, cross_span_v)` so it cuts cleanly through "
                "ALL 5 hosts (including the 9mm thin plate!) without ever splitting the solid."
            ),
        },
        {
            "op_id": "l2_f13_oblique_angled_boss_cluster",
            "layer": "L2",
            "requires_port": "body_oblique",
            "prefix": "obbs",
            "keywords": ["Plane", "transformed", "union", "cut"],
            "target_tiers": ["01_oblique_multi_axis"],
            "required_tokens": ["cq.Plane("],
            "design_goal": (
                "Add 2-3 tilted cylindrical/hexagonal port bosses on genuinely non-cardinal `cq.Plane` normals "
                "(tilt angles 25-50 deg in `aux_params`, trig normal components in `derived_exprs`, anchored at the "
                "host center `(port.cx, port.cy, port.cz)` and protruding outward by `0.58..0.78 * port.max_dim` with "
                "coaxial blind end bores) so they merge cleanly on ALL 5 hosts and sharply boost `oblique_area` and `h_dir`!"
            ),
        },
        {
            "op_id": "l2_f14_radial_spokes_or_fins",
            "layer": "L2",
            "requires_port": "body_radial",
            "prefix": "rfin",
            "keywords": ["union", "revolve", "polarArray"],
            "target_tiers": ["04_revolve_spoked_hub", "01_oblique_multi_axis"],
            "required_tokens": ["for "],
            "design_goal": (
                "Add a `for`-loop radial array of 4-8 vertical cooling fins / angled radial lugs around the host's Z axis "
                "passing cleanly through `(port.cx, port.cy, port.cz)` and protruding beyond `port.outer_radius` (fin height "
                "clamped to `0.55..0.85 * port.dz` so they fit cleanly on both thin plates and tall hubs, fin radial span "
                "extending `1.12..1.30 * max(port.dx, port.dy) / 2`), unioned cleanly into `result`."
            ),
        },
        {
            "op_id": "l2_f15_swept_bypass_tube",
            "layer": "L2",
            "requires_port": "body_cross_axis",
            "prefix": "swtb",
            "keywords": ["sweep", "threePointArc", "tangentArcPoint"],
            "target_tiers": ["03_sweep_torus_manifold"],
            "required_tokens": [".sweep("],
            "design_goal": (
                "Add a curved arched `.sweep()` handle / fluid bypass conduit fused cleanly into the host body: "
                "build a smooth semicircular/U-arch sweep path on `'XZ'` (or `'YZ'`) starting inside the host at "
                "`(cx - span, cy, cz)`, arching upward above `port.zmax` by `arch_h` via `.threePointArc(...)`, and "
                "re-entering the host at `(cx + span, cy, cz)` with `tube_r <= min(0.32 * port.min_dim, 0.11 * port.max_dim)` "
                "and bend radius >= `2.2 * tube_r` so it NEVER self-intersects and fuses cleanly on all 5 hosts!"
            ),
        },
        {
            "op_id": "l2_f16_multiview_chamfer_sculpt",
            "layer": "L2",
            "requires_port": "body_sculpt",
            "prefix": "mvsc",
            "keywords": ["intersect", "threePointArc", "spline"],
            "target_tiers": ["06_multiview_sculpt", "07_prismatic_3axis_mech"],
            "required_tokens": [".intersect("],
            "design_goal": (
                "Perform an orthogonal `XZ` (or `YZ`) multi-view silhouette `.intersect()` sculpt trimming 14-30% of "
                "upper-corner/side volume while leaving the flat bottom at `port.zmin` intact: build an enclosing cutter "
                "sized strictly from `port.dx, port.dy, port.dz` around `(port.cx, port.cy, port.cz)` whose top/side crown "
                "uses angled chamfers AND a smooth `.threePointArc(...)` or `.spline(...)` arch, extruded `both=True` "
                "across the orthogonal span so it works reliably on BOTH thin plates (`dz=9`) and tall housings (`dz=92`)!"
            ),
        },
    ]

    l3_specs: list[dict[str, Any]] = [
        {
            "op_id": "l3_s01_mirror_symmetry",
            "layer": "L3",
            "requires_port": "body_mirror",
            "prefix": "mirr",
            "keywords": ["mirror"],
            "target_tiers": ["natural", "05_shell_cavity_housing"],
            "required_tokens": [".mirror("],
            "design_goal": (
                "Mirror the solid cleanly across a verified planar boundary/asymmetry plane: pick "
                "`pl = rng.choice(port.mirror_planes)` and emit `result = result.mirror(\"{pl}\", union=True)` "
                "(0 linear_params, 0 aux_params)."
            ),
        },
        {
            "op_id": "l3_s02_vertical_edge_fillet",
            "layer": "L3",
            "requires_port": "edge",
            "prefix": "vfil",
            "keywords": ["fillet"],
            "target_tiers": ["natural"],
            "required_tokens": [".fillet("],
            "design_goal": (
                "Apply a clean edge `.fillet(vfil_r)` on `port.selector`, declaring "
                "`\"preferred_edge_selectors\": [\"|Z\", \"|X\", \"|Y\", \"#Z\"]` inside `OP_META`, sampling "
                "`vfil_r` safely in `[0.35 * port.max_safe_r, 0.68 * port.max_safe_r]`."
            ),
        },
        {
            "op_id": "l3_s03_top_bottom_chamfer",
            "layer": "L3",
            "requires_port": "edge",
            "prefix": "tbch",
            "keywords": ["chamfer"],
            "target_tiers": ["natural"],
            "required_tokens": [".chamfer("],
            "design_goal": (
                "Apply a crisp machined edge `.chamfer(tbch_c)` on `port.selector`, declaring "
                "`\"preferred_edge_selectors\": [\">Z\", \"<Z\", \">X\", \"<X\", \">Y\", \"<Y\"]` inside `OP_META`, "
                "sampling `tbch_c` safely in `[0.35 * port.max_safe_r, 0.68 * port.max_safe_r]`."
            ),
        },
        {
            "op_id": "l3_s04_mixed_edge_finish",
            "layer": "L3",
            "requires_port": "edge",
            "prefix": "mxef",
            "keywords": ["fillet", "chamfer"],
            "target_tiers": ["natural", "07_prismatic_3axis_mech"],
            "required_tokens": [".fillet(", ".chamfer("],
            "design_goal": (
                "Apply a combined dual-edge finish using BOTH `port.selector` AND its live OCC-verified disjoint "
                "companion `port.alt_selector` (`OP_META` MUST include `\"requires_alt_edge\": True`!): "
                "emit `result = result.{port.selector}.fillet(mxef_r)` with `mxef_r` in `[0.32, 0.58] * port.max_safe_r` "
                "AND `result = result.{port.alt_selector}.chamfer(mxef_c)` with `mxef_c` in `[0.32, 0.58] * port.alt_max_safe_r` "
                "(randomize which selector gets fillet vs chamfer!)."
            ),
        },
    ]

    return {
        "L0": l0_specs,
        "L1": l1_specs,
        "L2": l2_specs,
        "L3": l3_specs,
    }


# --------------------------------------------------------------------------- Helpers

def _parse_ratio(val: Any) -> float | None:
    if isinstance(val, str) and "/" in val:
        a, b = val.split("/", 1)
        try:
            num, den = float(a), float(b)
            return (num / den) if den > 0 else None
        except ValueError:
            return None
    return None


def _safe_mean(vals: list[float]) -> float | None:
    return round(float(sum(vals) / len(vals)), 4) if vals else None


def _safe_median(vals: list[float]) -> float | None:
    return round(float(statistics.median(vals)), 4) if vals else None


def _install_accepted_module(
    src_path: Path,
    layer: str,
    op_id: str,
    lib_dir: Path,
    run_lib_dir: Path,
) -> Path:
    sub = LAYER_SUBDIR[layer]
    dst_repo = lib_dir / sub / f"{op_id}.py"
    dst_run = run_lib_dir / sub / f"{op_id}.py"
    dst_repo.parent.mkdir(parents=True, exist_ok=True)
    dst_run.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_path, dst_repo)
    shutil.copy2(src_path, dst_run)
    return dst_repo


def _pick_primary_and_fallback_seeds(
    op_spec: dict[str, Any],
    all_seeds: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    seed_by_uuid = {s["uuid"]: s for s in all_seeds if "uuid" in s}
    if op_spec.get("seed_uuids"):
        prim = [seed_by_uuid[u] for u in op_spec["seed_uuids"] if u in seed_by_uuid]
        fb = [seed_by_uuid[u] for u in (op_spec.get("fallback_seed_uuids") or []) if u in seed_by_uuid]
        if prim:
            return prim, (fb or prim)
    ranked = select_seeds_for_op(
        all_seeds,
        keywords=op_spec.get("keywords"),
        target_tiers=op_spec.get("target_tiers"),
        max_seeds=4,
    )
    prim = ranked[:2]
    fb = ranked[2:4] if len(ranked) >= 3 else ranked[:2]
    return prim, fb


def _mine_layer_group(
    *,
    group_name: str,
    specs: list[dict[str, Any]],
    all_seeds: list[dict[str, Any]],
    archive: list[dict[str, Any]],
    archive_lock: threading.Lock,
    l0_module_paths: list[str] | None,
    tasks_dir: Path,
    lib_dir: Path,
    run_lib_dir: Path,
    client: RelayLLMClient,
    max_concurrency: int,
    max_turns: int,
    max_retries: int,
    timeout_s: float,
    skip_existing: bool,
) -> list[dict[str, Any]]:
    print(
        f"\n=== MINING {group_name} ({len(specs)} ops, conc={max_concurrency}, "
        f"l0_pool={len(l0_module_paths or [])}) ===",
        flush=True,
    )
    results_by_id: dict[str, dict[str, Any]] = {}
    todo: list[dict[str, Any]] = []

    for sp in specs:
        oid = sp["op_id"]
        layer = sp["layer"]
        sum_p = tasks_dir / oid / "summary.json"
        lib_p = lib_dir / LAYER_SUBDIR[layer] / f"{oid}.py"
        if skip_existing and sum_p.is_file() and lib_p.is_file():
            try:
                old = json.loads(sum_p.read_text(encoding="utf-8"))
                if old.get("passed"):
                    # Rebuild lightweight novelty archive entry cleanly if resuming
                    rep = verify_operator(
                        lib_p,
                        op_spec=sp,
                        existing_op_archive=None,
                        l0_module_paths=l0_module_paths if layer == "L1" else None,
                        run_noop=False,
                        run_edit=False,
                        timeout_s=timeout_s,
                    )
                    if rep.get("archive_entry"):
                        with archive_lock:
                            archive.append(rep["archive_entry"])
                    _install_accepted_module(lib_p, layer, oid, lib_dir, run_lib_dir)
                    results_by_id[oid] = old
                    print(f"  [SKIP] {oid} already accepted (turns={old.get('turns_used')})", flush=True)
                    continue
            except Exception:
                pass
        todo.append(sp)

    def _run_one(sp: dict[str, Any]) -> dict[str, Any]:
        oid = sp["op_id"]
        layer = sp["layer"]
        prim_seeds, fb_seeds = _pick_primary_and_fallback_seeds(sp, all_seeds)
        with archive_lock:
            arch_snap = list(archive)
        res = mine_operator_agent(
            sp,
            seed_entries=prim_seeds,
            fallback_seed_entries=fb_seeds,
            existing_op_archive=arch_snap,
            l0_module_paths=l0_module_paths if layer == "L1" else None,
            output_dir=tasks_dir,
            client=client,
            max_turns=max_turns,
            max_retries=max_retries,
            timeout_s=timeout_s,
        )
        if res.get("passed") and res.get("module_path"):
            _install_accepted_module(Path(res["module_path"]), layer, oid, lib_dir, run_lib_dir)
            if res.get("archive_entry"):
                with archive_lock:
                    archive.append(res["archive_entry"])
        return {k: v for k, v in res.items() if k not in ("archive_entry", "report")}

    if todo:
        with ThreadPoolExecutor(max_workers=min(max_concurrency, 3)) as ex:
            futs = {ex.submit(_run_one, sp): sp for sp in todo}
            for fut in as_completed(futs):
                sp = futs[fut]
                oid = sp["op_id"]
                try:
                    res = fut.result()
                except Exception as exc:
                    res = {
                        "passed": False,
                        "op_id": oid,
                        "layer": sp["layer"],
                        "module_path": None,
                        "accepted_attempt": None,
                        "accepted_turn": None,
                        "turns_used": 0,
                        "retried": False,
                        "failed_gates": [f"runner_exc:{type(exc).__name__}"],
                        "metrics": {},
                        "turn_1_report": {"passed": False, "failed_gates": ["runner_exc"], "metrics": {}},
                        "final_report": {"passed": False, "failed_gates": ["runner_exc"], "metrics": {}},
                        "usage": {"n_calls": 0, "n_errors": 1, "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0, "latency_s": 0.0},
                        "elapsed_s": 0.0,
                        "error": str(exc),
                    }
                results_by_id[oid] = res
                m = res.get("metrics") or {}
                u = res.get("usage") or {}
                print(
                    f"  [DONE] {oid:<36} pass={str(res.get('passed')):<5} "
                    f"att={res.get('accepted_attempt')} t={res.get('accepted_turn')}/{res.get('turns_used')} "
                    f"valid={m.get('valid')} hosts={m.get('distinct_hosts')} "
                    f"noop={m.get('noop_pass')} dead={m.get('dead_param_rate')} "
                    f"iou={m.get('novelty_iou')} fail={res.get('failed_gates')} "
                    f"tok={u.get('input_tokens')}/{u.get('output_tokens')} ({res.get('elapsed_s')}s)",
                    flush=True,
                )

    ordered = [results_by_id[sp["op_id"]] for sp in specs]
    n_pass = sum(1 for r in ordered if r.get("passed"))
    print(f"=== FINISHED {group_name}: accepted={n_pass}/{len(ordered)} ===", flush=True)
    return ordered


def _build_turn1_vs_final_ablation(all_results: list[dict[str, Any]]) -> dict[str, Any]:
    def _agg(snaps: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(snaps)
        n_pass = sum(1 for s in snaps if s.get("passed"))
        valid_rates: list[float] = []
        noop_rates: list[float] = []
        active_edits: list[float] = []
        dead_rates: list[float] = []
        noop_ineffs: list[float] = []
        gate_fails: dict[str, int] = {}

        for s in snaps:
            m = s.get("metrics") or {}
            vr = _parse_ratio(m.get("valid"))
            if vr is not None:
                valid_rates.append(vr)
            nr = _parse_ratio(m.get("noop_pass"))
            if nr is not None:
                noop_rates.append(nr)
            if m.get("active_edit_rate") is not None:
                active_edits.append(float(m["active_edit_rate"]))
            if m.get("dead_param_rate") is not None:
                dead_rates.append(float(m["dead_param_rate"]))
            if m.get("noop_mean_ineff") is not None:
                noop_ineffs.append(float(m["noop_mean_ineff"]))
            for fg in s.get("failed_gates") or []:
                gate_fails[fg] = gate_fails.get(fg, 0) + 1

        return {
            "n_ops": n,
            "pass_count": n_pass,
            "pass_rate": round(n_pass / max(n, 1), 4),
            "valid_rate_mean": _safe_mean(valid_rates),
            "noop_pass_rate_mean": _safe_mean(noop_rates),
            "noop_ineff_mean": _safe_mean(noop_ineffs),
            "active_edit_rate_mean": _safe_mean(active_edits),
            "dead_param_rate_mean": _safe_mean(dead_rates),
            "gate_fail_counts": dict(sorted(gate_fails.items(), key=lambda kv: -kv[1])),
        }

    t1_snaps: list[dict[str, Any]] = []
    fin_snaps: list[dict[str, Any]] = []
    by_layer_t1: dict[str, list[dict[str, Any]]] = {"L0": [], "L1": [], "L2": [], "L3": []}
    by_layer_fin: dict[str, list[dict[str, Any]]] = {"L0": [], "L1": [], "L2": [], "L3": []}
    per_op: list[dict[str, Any]] = []

    for r in all_results:
        t1 = r.get("turn_1_report") or {"passed": False, "failed_gates": ["missing_turn1"], "metrics": {}}
        fin = r.get("final_report") or {
            "passed": bool(r.get("passed")),
            "failed_gates": list(r.get("failed_gates") or []),
            "metrics": dict(r.get("metrics") or {}),
        }
        t1_snaps.append(t1)
        fin_snaps.append(fin)
        lyr = str(r.get("layer") or "L2")
        if lyr in by_layer_t1:
            by_layer_t1[lyr].append(t1)
            by_layer_fin[lyr].append(fin)
        per_op.append({
            "op_id": r["op_id"],
            "layer": lyr,
            "passed": bool(r.get("passed")),
            "accepted_attempt": r.get("accepted_attempt"),
            "accepted_turn": r.get("accepted_turn"),
            "turns_used": r.get("turns_used"),
            "retried": bool(r.get("retried")),
            "turn_1_passed": bool(t1.get("passed")),
            "turn_1_failed_gates": list(t1.get("failed_gates") or []),
            "turn_1_metrics": dict(t1.get("metrics") or {}),
            "final_passed": bool(fin.get("passed")),
            "final_failed_gates": list(fin.get("failed_gates") or []),
            "final_metrics": dict(fin.get("metrics") or {}),
        })

    t1_agg = _agg(t1_snaps)
    fin_agg = _agg(fin_snaps)

    def _delta(k: str) -> float | None:
        a, b = t1_agg.get(k), fin_agg.get(k)
        if a is None or b is None:
            return None
        return round(float(b) - float(a), 4)

    return {
        "turn_1_aggregate": t1_agg,
        "final_aggregate": fin_agg,
        "delta_final_minus_turn1": {
            k: _delta(k)
            for k in ("pass_rate", "valid_rate_mean", "noop_pass_rate_mean", "noop_ineff_mean", "active_edit_rate_mean", "dead_param_rate_mean")
        },
        "by_layer": {
            lyr: {
                "turn_1": _agg(by_layer_t1[lyr]),
                "final": _agg(by_layer_fin[lyr]),
            }
            for lyr in ("L0", "L1", "L2", "L3")
        },
        "per_operator": per_op,
    }


def _sample_4_curated_audit_scripts(lib_dir: Path, out_path: Path) -> list[dict[str, Any]]:
    """Compose and audit 4 representative scripts (concise, thin/natural, hard-80, creative OOD) from final library."""
    from compobrep.descriptors import classify_hard80_tiers_detailed, extract_brep_descriptors, extract_code_descriptors

    lib = OperatorLibrary.load_from_dir(lib_dir)
    l1_ids = {op.op_id for op in lib.l1_bodies}
    l2_ids = {op.op_id for op in lib.l2_features}
    planar_l2 = [op.op_id for op in lib.l2_features if op.requires_port == "planar"]

    def _present(ids: list[str], pool: set[str]) -> list[str]:
        return [x for x in ids if x in pool]

    slots: list[tuple[str, dict[str, Any], int]] = [
        (
            "1_concise_public",
            {
                "min_l2": 1,
                "max_l2": 1,
                "try_l3": True,
                "l3_prob": 0.90,
                "max_faces": 40,
                "preferred_l1_ids": _present(["l1_b02_prismatic_extrude", "l1_b03_stepped_dual_extrude", "l1_b07_revolved_stepped_hub"], l1_ids),
                "preferred_l2_ids": planar_l2,
            },
            70100,
        ),
        (
            "2_thin_natural_industrial",
            {
                "min_l2": 2,
                "max_l2": 2,
                "try_l3": True,
                "l3_prob": 0.85,
                "max_faces": 120,
                "preferred_l1_ids": _present(["l1_b01_thin_plate_extrude", "l1_w2_thin_slotted_sheet_plate"], l1_ids),
                "preferred_l2_ids": _present(
                    ["l2_f01_cbore_bolt_ring", "l2_f02_csk_rect_hole_array", "l2_f04_slotted_mount_cutouts", "l2_f06_stepped_boss_bore", "l2_f07_twin_mount_ears", "l2_f10_vent_cooling_array"],
                    l2_ids,
                ) or planar_l2,
            },
            70200,
        ),
        (
            "3_hard80_high_order",
            {
                "min_l2": 3,
                "max_l2": 4,
                "try_l3": True,
                "l3_prob": 0.95,
                "max_faces": 195,
                "preferred_l1_ids": _present(
                    ["l1_b04_freeform_loft_duct", "l1_b05_swept_manifold_body", "l1_b07_revolved_stepped_hub", "l1_b09_oblique_beveled_housing", "l1_b06_multiview_intersect_sculpt"],
                    l1_ids,
                ),
                "require_l2_port_kinds": ["body_oblique", "planar"],
            },
            70300,
        ),
        (
            "4_creative_cross_class_ood",
            {
                "min_l2": 3,
                "max_l2": 3,
                "try_l3": True,
                "l3_prob": 0.95,
                "max_faces": 195,
                "preferred_l1_ids": _present(["l1_b08_twist_helical_body", "l1_b05_swept_manifold_body", "l1_b04_freeform_loft_duct"], l1_ids),
                "require_l2_port_kinds": ["body_radial", "planar"],
            },
            70400,
        ),
    ]

    curated: list[dict[str, Any]] = []
    for label, cfg, seed0 in slots:
        best_entry = None
        for attempt in range(25):
            rng = random.Random(seed0 + attempt)
            prog = compose_one(rng, lib, cfg, timeout_s=15.0)
            if prog is None or prog.exec_result is None or prog.exec_result.shape is None:
                continue
            hyg_ok, hyg_issues = check_hygiene(prog.code, prog.linear_params)
            if not hyg_ok:
                continue
            geo = extract_brep_descriptors(prog.exec_result.shape)
            cd = extract_code_descriptors(prog.code)
            if geo is None:
                continue
            tiers = classify_hard80_tiers_detailed(geo, cd)
            # For thin slot prefer thin aspect; for hard80 prefer at least 1 geo or strict tier hit
            if label == "2_thin_natural_industrial" and geo.get("aspect_bucket") != "thin" and attempt < 15:
                continue
            if label == "3_hard80_high_order" and not (tiers["strict_tiers"] or tiers["geo_tiers"]) and attempt < 18:
                continue
            nr = audit_cadquery_noop(prog.code, timeout=45.0, sandbox=True)
            if not nr.get("pass_official") or float(nr.get("weighted_ineffective") or 99.0) > 0.25:
                continue
            er = test_parametric_editability(prog.code, prog.linear_params, n_probes=min(6, len(prog.linear_params)))
            if er.get("dead_param_rate", 1.0) > 0.0:
                continue
            best_entry = {
                "slot": label,
                "seed": seed0 + attempt,
                "ops_used": prog.ops_used,
                "faces": geo["faces"],
                "aspect_bucket": geo["aspect_bucket"],
                "min_ext": round(float(geo["min_ext"]), 4),
                "h_dir": geo["h_dir"],
                "r100_rel_err": prog.r100_report.get("r100_rel_err"),
                "datum_origin_gap": prog.r100_report.get("datum_origin_gap"),
                "hard80_strict": tiers["strict_tiers"],
                "hard80_geo": tiers["geo_tiers"],
                "noop_pass": nr["pass_official"],
                "noop_ineff": nr["weighted_ineffective"],
                "edit_dead_rate": er["dead_param_rate"],
                "edit_active_rate": er["active_edit_rate"],
                "code": prog.code,
            }
            break
        if best_entry is not None:
            curated.append(best_entry)

    out_path.write_text(json.dumps(curated, indent=2), encoding="utf-8")
    return curated


# --------------------------------------------------------------------------- Main CLI

def main() -> int:
    ap = argparse.ArgumentParser(description="Mine full 4-Layer TopoOp-CAD library (Wave 1 + Deficit + Wave 2).")
    ap.add_argument("--lib-dir", type=str, default=str(DEFAULT_LIB_DIR))
    ap.add_argument("--run-dir", type=str, default=str(DEFAULT_RUN_DIR))
    ap.add_argument("--seeds", type=str, default=DEFAULT_SEEDS_PATH)
    ap.add_argument("--bench-profiles", type=str, default=str(DEFAULT_BENCH_PROFILES))
    ap.add_argument("--bench-voxels", type=str, default=str(DEFAULT_BENCH_VOXELS))
    ap.add_argument("--model", type=str, default="gpt-6.3-astra")
    ap.add_argument("--reasoning-effort", type=str, default="medium")
    ap.add_argument("--max-concurrency", type=int, default=3)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-retries", type=int, default=1)
    ap.add_argument("--llm-timeout", type=float, default=240.0)
    ap.add_argument("--occ-timeout", type=float, default=15.0)
    ap.add_argument("--preview-samples", type=int, default=300)
    ap.add_argument("--preview-workers", type=int, default=20)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    if args.max_concurrency > 3:
        raise ValueError(f"max_concurrency MUST stay <= 3, got {args.max_concurrency}")

    t0 = time.monotonic()
    lib_dir = Path(args.lib_dir).resolve()
    run_dir = Path(args.run_dir).resolve()
    tasks_dir = run_dir / "tasks"
    run_lib_dir = run_dir / "library"
    llm_log_path = run_dir / "llm_log.jsonl"
    for d in (lib_dir, run_dir, tasks_dir, run_lib_dir):
        d.mkdir(parents=True, exist_ok=True)
    for sub in LAYER_SUBDIR.values():
        (lib_dir / sub).mkdir(parents=True, exist_ok=True)
        (run_lib_dir / sub).mkdir(parents=True, exist_ok=True)

    all_seeds = load_leakfree_seeds(args.seeds)
    client = RelayLLMClient(
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        max_concurrency=args.max_concurrency,
        timeout_s=args.llm_timeout,
        log_jsonl=llm_log_path,
    )

    wave1_specs = build_wave1_specs()
    archive: list[dict[str, Any]] = []
    archive_lock = threading.Lock()

    try:
        # ---------- Wave 1 in Strict Dependency Order: L0 -> L1 (using mined L0s!) -> L2 -> L3 ----------
        l0_res = _mine_layer_group(
            group_name="WAVE 1 / L0 (14 Profiles & Sweep Paths)",
            specs=wave1_specs["L0"],
            all_seeds=all_seeds,
            archive=archive,
            archive_lock=archive_lock,
            l0_module_paths=None,
            tasks_dir=tasks_dir,
            lib_dir=lib_dir,
            run_lib_dir=run_lib_dir,
            client=client,
            max_concurrency=args.max_concurrency,
            max_turns=args.max_turns,
            max_retries=args.max_retries,
            timeout_s=args.occ_timeout,
            skip_existing=args.skip_existing,
        )
        accepted_l0_paths = sorted(str(p.resolve()) for p in (lib_dir / "l0").glob("*.py") if not p.name.startswith("_"))
        print(f"  -> Accepted L0 modules available for L1 verification: {len(accepted_l0_paths)}", flush=True)

        l1_res = _mine_layer_group(
            group_name="WAVE 1 / L1 (10 Macro-Body Ops using Mined L0s)",
            specs=wave1_specs["L1"],
            all_seeds=all_seeds,
            archive=archive,
            archive_lock=archive_lock,
            l0_module_paths=accepted_l0_paths,
            tasks_dir=tasks_dir,
            lib_dir=lib_dir,
            run_lib_dir=run_lib_dir,
            client=client,
            max_concurrency=args.max_concurrency,
            max_turns=args.max_turns,
            max_retries=args.max_retries,
            timeout_s=args.occ_timeout,
            skip_existing=args.skip_existing,
        )

        l2_res = _mine_layer_group(
            group_name="WAVE 1 / L2 (16 Compositional Feature Ops)",
            specs=wave1_specs["L2"],
            all_seeds=all_seeds,
            archive=archive,
            archive_lock=archive_lock,
            l0_module_paths=None,
            tasks_dir=tasks_dir,
            lib_dir=lib_dir,
            run_lib_dir=run_lib_dir,
            client=client,
            max_concurrency=args.max_concurrency,
            max_turns=args.max_turns,
            max_retries=args.max_retries,
            timeout_s=args.occ_timeout,
            skip_existing=args.skip_existing,
        )

        l3_res = _mine_layer_group(
            group_name="WAVE 1 / L3 (4 Symmetry & Finish Ops)",
            specs=wave1_specs["L3"],
            all_seeds=all_seeds,
            archive=archive,
            archive_lock=archive_lock,
            l0_module_paths=None,
            tasks_dir=tasks_dir,
            lib_dir=lib_dir,
            run_lib_dir=run_lib_dir,
            client=client,
            max_concurrency=args.max_concurrency,
            max_turns=args.max_turns,
            max_retries=args.max_retries,
            timeout_s=args.occ_timeout,
            skip_existing=args.skip_existing,
        )

        wave1_all = l0_res + l1_res + l2_res + l3_res
        w1_pass = sum(1 for r in wave1_all if r.get("passed"))
        print(f"\n=== WAVE 1 COMPLETE: {w1_pass}/{len(wave1_all)} ACCEPTED ===", flush=True)

        # ---------- Wave-1 Preview Composition (300 samples) & Deficit Analysis ----------
        print(
            f"\n=== RUNNING WAVE-1 DEFICIT PREVIEW ({args.preview_samples} composed samples, {args.preview_workers} workers) ===",
            flush=True,
        )
        deficit_path = run_dir / "wave1_deficit_report.json"
        deficit_rep = analyze_wave1_deficits(
            library_dir=lib_dir,
            bench_profiles_path=args.bench_profiles,
            bench_voxels_path=args.bench_voxels,
            all_seeds=all_seeds,
            out_path=deficit_path,
            n_samples=args.preview_samples,
            max_workers=args.preview_workers,
            timeout_s=args.occ_timeout,
        )
        pm = deficit_rep["preview_meta"]
        print(
            f"  Wave-1 Preview Yield: {pm['valid']}/{pm['attempted']} ({pm['yield_rate']:.3f}) in {pm['elapsed_s']}s | "
            f"Aspects={deficit_rep['aspect_distribution']['fracs']} | "
            f"Hard80 strict={deficit_rep['hard80_tier_coverage']['strict_tiers_hit']}/8 "
            f"geo={deficit_rep['hard80_tier_coverage']['geo_tiers_hit']}/8",
            flush=True,
        )
        print(f"  Bench k-NN p50: { {k: v.get('nn_iou_p50') for k, v in deficit_rep['benchmark_knn_coverage'].items()} }", flush=True)
        w2_specs = list(deficit_rep["wave2_deficit_specs"])
        print("  Selected 4 Wave-2 Deficit-Targeted Specs:", flush=True)
        for sp in w2_specs:
            print(f"    - {sp['op_id']} ({sp['layer']}, {sp.get('requires_port') or sp.get('consumes_l0')}) -> {sp.get('deficit_tag')}", flush=True)

        # ---------- Wave 2 (+4 Deficit-Targeted Ops in dependency order) ----------
        w2_l0 = [s for s in w2_specs if s["layer"] == "L0"]
        w2_l1 = [s for s in w2_specs if s["layer"] == "L1"]
        w2_l23 = [s for s in w2_specs if s["layer"] in ("L2", "L3")]

        w2_res: list[dict[str, Any]] = []
        if w2_l0:
            w2_res.extend(_mine_layer_group(
                group_name="WAVE 2 / L0 Deficit Ops",
                specs=w2_l0,
                all_seeds=all_seeds,
                archive=archive,
                archive_lock=archive_lock,
                l0_module_paths=None,
                tasks_dir=tasks_dir,
                lib_dir=lib_dir,
                run_lib_dir=run_lib_dir,
                client=client,
                max_concurrency=args.max_concurrency,
                max_turns=args.max_turns,
                max_retries=args.max_retries,
                timeout_s=args.occ_timeout,
                skip_existing=args.skip_existing,
            ))
            accepted_l0_paths = sorted(str(p.resolve()) for p in (lib_dir / "l0").glob("*.py") if not p.name.startswith("_"))
        if w2_l1:
            w2_res.extend(_mine_layer_group(
                group_name="WAVE 2 / L1 Deficit Ops",
                specs=w2_l1,
                all_seeds=all_seeds,
                archive=archive,
                archive_lock=archive_lock,
                l0_module_paths=accepted_l0_paths,
                tasks_dir=tasks_dir,
                lib_dir=lib_dir,
                run_lib_dir=run_lib_dir,
                client=client,
                max_concurrency=args.max_concurrency,
                max_turns=args.max_turns,
                max_retries=args.max_retries,
                timeout_s=args.occ_timeout,
                skip_existing=args.skip_existing,
            ))
        if w2_l23:
            w2_res.extend(_mine_layer_group(
                group_name="WAVE 2 / L2+L3 Deficit Ops",
                specs=w2_l23,
                all_seeds=all_seeds,
                archive=archive,
                archive_lock=archive_lock,
                l0_module_paths=None,
                tasks_dir=tasks_dir,
                lib_dir=lib_dir,
                run_lib_dir=run_lib_dir,
                client=client,
                max_concurrency=args.max_concurrency,
                max_turns=args.max_turns,
                max_retries=args.max_retries,
                timeout_s=args.occ_timeout,
                skip_existing=args.skip_existing,
            ))

        all_results = wave1_all + w2_res
        total_usage_sum = {
            "n_calls": sum(int((r.get("usage") or {}).get("n_calls", 0)) for r in all_results),
            "n_errors": sum(int((r.get("usage") or {}).get("n_errors", 0)) for r in all_results),
            "input_tokens": sum(int((r.get("usage") or {}).get("input_tokens", 0)) for r in all_results),
            "output_tokens": sum(int((r.get("usage") or {}).get("output_tokens", 0)) for r in all_results),
            "reasoning_tokens": sum(int((r.get("usage") or {}).get("reasoning_tokens", 0)) for r in all_results),
            "latency_s": round(sum(float((r.get("usage") or {}).get("latency_s", 0.0)) for r in all_results), 3),
        }

        ablation = _build_turn1_vs_final_ablation(all_results)
        ablation_path = run_dir / "turn1_vs_final_ablation.json"
        ablation_path.write_text(json.dumps(ablation, indent=2), encoding="utf-8")

        # Curate & verify 4 full verbatim sample scripts from the final mined library
        print("\n=== SAMPLING & AUDITING 4 CURATED VERBATIM COMPOSED SCRIPTS ===", flush=True)
        audit_samples_path = run_dir / "audit_samples_4.json"
        curated_4 = _sample_4_curated_audit_scripts(lib_dir, audit_samples_path)
        print(f"  Curated & audited {len(curated_4)}/4 sample scripts -> {audit_samples_path}", flush=True)

        layer_counts = {
            lyr: {
                "wave1_accepted": sum(1 for r in wave1_all if r.get("layer") == lyr and r.get("passed")),
                "wave1_total": sum(1 for r in wave1_all if r.get("layer") == lyr),
                "wave2_accepted": sum(1 for r in w2_res if r.get("layer") == lyr and r.get("passed")),
                "wave2_total": sum(1 for r in w2_res if r.get("layer") == lyr),
                "total_accepted": sum(1 for r in all_results if r.get("layer") == lyr and r.get("passed")),
            }
            for lyr in ("L0", "L1", "L2", "L3")
        }

        n_acc = sum(1 for r in all_results if r.get("passed"))
        mining_report = {
            "config": {
                "model": args.model,
                "reasoning_effort": args.reasoning_effort,
                "max_concurrency": args.max_concurrency,
                "max_turns": args.max_turns,
                "max_retries": args.max_retries,
                "llm_timeout_s": args.llm_timeout,
                "occ_timeout_s": args.occ_timeout,
                "preview_samples": args.preview_samples,
                "preview_workers": args.preview_workers,
                "lib_dir": str(lib_dir),
                "run_dir": str(run_dir),
                "total_elapsed_s": round(time.monotonic() - t0, 2),
            },
            "summary": {
                "total_ops": len(all_results),
                "accepted_count": n_acc,
                "failed_count": len(all_results) - n_acc,
                "accept_rate": round(n_acc / max(len(all_results), 1), 4),
                "wave1_accepted": w1_pass,
                "wave1_total": len(wave1_all),
                "wave2_accepted": sum(1 for r in w2_res if r.get("passed")),
                "wave2_total": len(w2_res),
                "by_layer": layer_counts,
                "retried_count": sum(1 for r in all_results if r.get("retried")),
                "total_usage_per_task_sum": total_usage_sum,
                "client_usage_snapshot": client.usage.snapshot(),
            },
            "wave1_deficit_summary": {
                "preview_meta": deficit_rep["preview_meta"],
                "aspect_distribution": deficit_rep["aspect_distribution"],
                "hard80_tier_coverage": deficit_rep["hard80_tier_coverage"],
                "benchmark_knn_coverage": deficit_rep["benchmark_knn_coverage"],
                "wave2_selected_ops": [
                    {
                        "op_id": s["op_id"],
                        "layer": s["layer"],
                        "deficit_tag": s.get("deficit_tag"),
                        "deficit_evidence": s.get("deficit_evidence"),
                    }
                    for s in w2_specs
                ],
            },
            "operators": all_results,
        }
        report_path = run_dir / "mining_report.json"
        report_path.write_text(json.dumps(mining_report, indent=2), encoding="utf-8")

        print("\n=== FINAL TOPOOP-CAD LIBRARY MINING SUMMARY ===", flush=True)
        print(f"Total Accepted: {n_acc}/{len(all_results)} (Wave 1: {w1_pass}/{len(wave1_all)}, Wave 2: {mining_report['summary']['wave2_accepted']}/{len(w2_res)})", flush=True)
        for lyr, lc in layer_counts.items():
            print(f"  {lyr}: W1={lc['wave1_accepted']}/{lc['wave1_total']}, W2={lc['wave2_accepted']}/{lc['wave2_total']}, Total={lc['total_accepted']}", flush=True)
        print(f"Retried: {mining_report['summary']['retried_count']} | Elapsed: {mining_report['config']['total_elapsed_s']}s", flush=True)
        print(f"Per-task summed LLM usage: {total_usage_sum}", flush=True)
        print(f"Client usage snapshot:     {mining_report['summary']['client_usage_snapshot']}", flush=True)
        print(f"Turn-1 pass_rate: {ablation['turn_1_aggregate']['pass_rate']} -> Final pass_rate: {ablation['final_aggregate']['pass_rate']}", flush=True)
        print(f"Reports saved to: {report_path} | {ablation_path} | {deficit_path} | {llm_log_path}", flush=True)
        return 0
    finally:
        shutdown_oracle_pool()


if __name__ == "__main__":
    raise SystemExit(main())
