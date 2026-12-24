"""End-to-end offline + live LLM mining smoke test for TopoOp-CAD."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cadquery as cq

from compobrep.witness import audit_cadquery_noop, test_parametric_editability
from structgram.oracle import (
    find_unused_linear_params,
    find_unused_top_level_params,
    has_cardinal_plane_boilerplate,
)
from topoop.compiler import (
    check_hygiene,
    compose_one,
    rename_identifiers_safe,
)
from topoop.operator_miner import (
    load_leakfree_seeds,
    mine_operator_agent,
    select_seeds_for_op,
)
from topoop.operator_oracle import get_canonical_hosts, verify_operator
from topoop.ports import extract_live_ports
from topoop.protocol import (
    L0Emission,
    LoadedOperator,
    OpEmission,
    OperatorLibrary,
    load_operator_module,
)

SMOKE_OUT_DIR = Path("/shared/ericd/compobrep_synth_20261224/runs/topoop_smoke")


# --------------------------------------------------------------------------- Offline Minimal Fixture Operators

OFFLINE_OP_SOURCES: dict[str, str] = {
    "fix_l0_chamfer_rect": '''
from topoop.protocol import L0Emission

OP_META = {
    "op_id": "fix_l0_chamfer_rect",
    "layer": "L0",
    "kind": "profile_2d",
    "prefix": "rect",
    "description": "Chamfered rectangular 2D mounting contour",
}

def emit(rng, scale_hint: float = 40.0) -> L0Emission:
    hx = round(scale_hint * rng.uniform(0.90, 1.20), 2)
    hy = round(scale_hint * rng.uniform(0.65, 0.92), 2)
    ch = round(min(hx, hy) * rng.uniform(0.18, 0.32), 2)
    return L0Emission(
        kind="profile_2d",
        op_id=OP_META["op_id"],
        prefix=OP_META["prefix"],
        linear_params={"half_l": hx, "half_w": hy, "corner_c": ch},
        wire_expr=(
            ".moveTo(-half_l + corner_c, -half_w)"
            ".lineTo(half_l - corner_c, -half_w)"
            ".lineTo(half_l, -half_w + corner_c)"
            ".lineTo(half_l, half_w - corner_c)"
            ".lineTo(half_l - corner_c, half_w)"
            ".lineTo(-half_l + corner_c, half_w)"
            ".lineTo(-half_l, half_w - corner_c)"
            ".lineTo(-half_l, -half_w + corner_c)"
            ".close()"
        ),
        bbox_2d=(2.0 * hx, 2.0 * hy),
    )
''',
    "fix_l0_lobed_cam": '''
from topoop.protocol import L0Emission

OP_META = {
    "op_id": "fix_l0_lobed_cam",
    "layer": "L0",
    "kind": "profile_2d",
    "prefix": "cam",
    "description": "Smooth periodic multi-lobe cam profile",
}

def emit(rng, scale_hint: float = 40.0) -> L0Emission:
    base_r = round(scale_hint * rng.uniform(0.78, 1.02), 2)
    amp = round(base_r * rng.uniform(0.11, 0.19), 2)
    lobes = rng.choice([3, 4, 5])
    return L0Emission(
        kind="profile_2d",
        op_id=OP_META["op_id"],
        prefix=OP_META["prefix"],
        linear_params={"cam_r": base_r, "cam_amp": amp},
        aux_params={"n_lobes": lobes},
        setup_stmts=[
            "cam_pts = []",
            "for i in range(24):",
            "    ang = 2 * math.pi * i / 24",
            "    rad = cam_r + cam_amp * math.cos(n_lobes * ang)",
            "    cam_pts.append((rad * math.cos(ang), rad * math.sin(ang)))",
        ],
        wire_expr=".spline(cam_pts, periodic=True).close()",
        bbox_2d=(2.0 * (base_r + amp), 2.0 * (base_r + amp)),
        uses_math=True,
    )
''',
    "fix_l1_extruded_plate": '''
from topoop.protocol import OpEmission

OP_META = {
    "op_id": "fix_l1_extruded_plate",
    "layer": "L1",
    "consumes_l0": "profile_1",
    "prefix": "plate",
    "description": "Extruded structural base plate from an L0 profile",
}

def emit(rng, l0_items=None) -> OpEmission:
    prof = l0_items[0]
    span = max(prof.bbox_2d[0], prof.bbox_2d[1], 30.0)
    thick = round(span * rng.uniform(0.22, 0.42), 2)
    return OpEmission(
        layer="L1",
        op_id=OP_META["op_id"],
        prefix=OP_META["prefix"],
        linear_params={"plate_t": thick},
        stmts=[
            f'result = cq.Workplane("XY"){prof.wire_expr}.extrude(plate_t)',
        ],
        sym_hints={"depth": "plate_t"},
    )
''',
    "fix_l1_lofted_column": '''
from topoop.protocol import OpEmission

OP_META = {
    "op_id": "fix_l1_lofted_column",
    "layer": "L1",
    "consumes_l0": "profile_2_loft",
    "prefix": "col",
    "description": "Tapered lofted column transitioning between two L0 profiles",
}

def emit(rng, l0_items=None) -> OpEmission:
    p_bot, p_top = l0_items[0], l0_items[1]
    span = max(p_bot.bbox_2d[0], p_bot.bbox_2d[1], 40.0)
    h = round(span * rng.uniform(0.65, 1.05), 2)
    return OpEmission(
        layer="L1",
        op_id=OP_META["op_id"],
        prefix=OP_META["prefix"],
        linear_params={"loft_h": h},
        stmts=[
            f'result = cq.Workplane("XY"){p_bot.wire_expr}.workplane(offset=loft_h){p_top.wire_expr}.loft(ruled=False)',
        ],
        sym_hints={"height": "loft_h"},
    )
''',
    "fix_l2_bored_boss": '''
from topoop.protocol import OpEmission

OP_META = {
    "op_id": "fix_l2_bored_boss",
    "layer": "L2",
    "requires_port": "planar",
    "prefix": "boss",
    "description": "Cylindrical mounting boss with concentric bore mounted on a planar face",
}

def emit(rng, port) -> OpEmission:
    outer_r = round(port.inscribed_r * rng.uniform(0.45, 0.70), 2)
    inner_r = round(outer_r * rng.uniform(0.38, 0.55), 2)
    boss_h = round(max(outer_r * rng.uniform(0.55, 1.05), 0.35 * port.depth_avail), 2)
    bore_d = round(0.45 * port.depth_avail, 2)
    return OpEmission(
        layer="L2",
        op_id=OP_META["op_id"],
        prefix=OP_META["prefix"],
        linear_params={
            "boss_r": outer_r,
            "boss_h": boss_h,
            "bore_r": inner_r,
            "bore_depth": bore_d,
        },
        stmts=[
            f"result = result.{port.wp_expr}.circle(bore_r).cutBlind(-bore_depth)",
            f"result = result.{port.wp_expr}.circle(boss_r).circle(bore_r).extrude(boss_h)",
        ],
    )
''',
    "fix_l2_blind_pocket": '''
from topoop.protocol import OpEmission

OP_META = {
    "op_id": "fix_l2_blind_pocket",
    "layer": "L2",
    "requires_port": "planar",
    "prefix": "pock",
    "description": "Centered rectangular lightening pocket cut into a planar face",
}

def emit(rng, port) -> OpEmission:
    pw = round(min(port.span_u, 1.4 * port.inscribed_r) * rng.uniform(0.42, 0.66), 2)
    ph = round(min(port.span_v, 1.4 * port.inscribed_r) * rng.uniform(0.42, 0.66), 2)
    pd = round(port.depth_avail * rng.uniform(0.30, 0.62), 2)
    return OpEmission(
        layer="L2",
        op_id=OP_META["op_id"],
        prefix=OP_META["prefix"],
        linear_params={"pock_w": pw, "pock_h": ph, "pock_d": pd},
        stmts=[
            f"result = result.{port.wp_expr}.rect(pock_w, pock_h).cutBlind(-pock_d)",
        ],
    )
''',
    "fix_l3_edge_chamfer": '''
from topoop.protocol import OpEmission

OP_META = {
    "op_id": "fix_l3_edge_chamfer",
    "layer": "L3",
    "requires_port": "edge",
    "prefix": "chamf",
    "description": "Edge chamfer finish on verified edge selection",
}

def emit(rng, port) -> OpEmission:
    ch = round(port.max_safe_r * rng.uniform(0.40, 0.68), 2)
    return OpEmission(
        layer="L3",
        op_id=OP_META["op_id"],
        prefix=OP_META["prefix"],
        linear_params={"edge_ch": ch},
        stmts=[
            f"result = result.{port.selector}.chamfer(edge_ch)",
        ],
    )
''',
}


def run_unit_checks() -> dict[str, Any]:
    """Verify tokenize-safe identifier renamer and live OCC port extractor edge cases."""
    # 1. Tokenize-safe renamer test
    sample = (
        "width = 20\n"
        "res = cq.Workplane('XY').box(width, depth, width=width)\n"
        "x = obj.width + width\n"
        "lbl = 'width'\n"
    )
    renamed = rename_identifiers_safe(sample, {"width": "boss_width"})
    assert "boss_width = 20" in renamed, renamed
    assert "box(boss_width, depth, width=boss_width)" in renamed, renamed
    assert "obj.width + boss_width" in renamed, renamed
    assert "lbl = 'width'" in renamed, renamed

    # 2. Live OCC port extraction across all 5 canonical hosts
    hosts = get_canonical_hosts()
    host_summary: list[dict[str, Any]] = []
    for h in hosts:
        pb = h["ports"]
        assert pb.body is not None
        assert len(pb.planar) >= 2, f"{h['host_id']} planar={len(pb.planar)}"
        assert len(pb.edges) >= 1, f"{h['host_id']} edges={len(pb.edges)}"
        host_summary.append({
            "host_id": h["host_id"],
            "n_planar": len(pb.planar),
            "n_edges": len(pb.edges),
            "top_wp_exprs": [p.wp_expr for p in pb.planar[:3]],
            "top_inscribed_r": [round(p.inscribed_r, 2) for p in pb.planar[:3]],
            "top_depth_avail": [round(p.depth_avail, 2) for p in pb.planar[:3]],
            "sym_hints_matched": [p.sym_hints for p in pb.planar if p.sym_hints],
            "shell_faces": pb.body.shell_faces,
            "mirror_planes": pb.body.mirror_planes,
            "is_cyl": pb.body.is_cylindrical_like,
        })

    # Verify hollow shell wall depth_avail detection (should detect ~4mm wall, NOT 60mm full width!)
    shelled = cq.Workplane("XY").box(60, 50, 40).faces(">Z").shell(-4.0)
    sp = extract_live_ports(shelled)
    side_ports = [p for p in sp.planar if p.cardinal_label in ("+X", "-X", "+Y", "-Y", "-Z")]
    assert side_ports, "Expected planar ports on shelled box"
    max_side_depth = max(p.depth_avail for p in side_ports)
    assert max_side_depth <= 4.2, f"Expected shell wall depth <= 4.2, got {max_side_depth}"

    # Verify face with central hole does NOT expose a false origin-centered PlanarPort inside the hole!
    ring_plate = cq.Workplane("XY").box(80, 60, 10).faces(">Z").workplane().hole(24)
    rp = extract_live_ports(ring_plate)
    top_ring = [p for p in rp.planar if p.cardinal_label == "+Z"]
    assert not top_ring, f"Hole center on +Z should not be exposed as solid center port, got {top_ring}"

    # Verify off-center stepped face uses CenterOfMass cleanly
    stepped_ports = [h["ports"] for h in hosts if h["host_id"] == "host_stepped_block"][0]
    com_ports = [p for p in stepped_ports.planar if "CenterOfMass" in p.wp_expr]
    assert len(com_ports) >= 1, "Expected CenterOfMass workplane on off-center stepped block face"

    return {
        "renamer_ok": True,
        "hosts": host_summary,
        "shell_depth_check_max_mm": round(max_side_depth, 3),
        "hole_rejection_ok": True,
        "stepped_com_ports": [p.wp_expr for p in com_ports],
    }


def run_offline_smoke(out_dir: Path) -> dict[str, Any]:
    """Verify all 7 offline fixture operators + compose 8 parts + full audits."""
    fix_dir = out_dir / "offline_fixtures"
    fix_dir.mkdir(parents=True, exist_ok=True)

    loaded_ops: list[LoadedOperator] = []
    oracle_results: dict[str, Any] = {}
    archive: list[dict[str, Any]] = []

    for op_id, src in OFFLINE_OP_SOURCES.items():
        p = fix_dir / f"{op_id}.py"
        p.write_text(src.strip() + "\n", encoding="utf-8")
        rep = verify_operator(p, existing_op_archive=archive, run_noop=True, run_edit=True)
        oracle_results[op_id] = {
            "passed": rep["passed"],
            "failed_gates": rep["failed_gates"],
            "valid": f"{rep['gate2_geometry_editability']['valid_count']}/{rep['gate2_geometry_editability']['total_trials']}",
            "hosts": rep["gate2_geometry_editability"]["distinct_valid_hosts"],
            "dead_param_rate": rep["gate2_geometry_editability"]["dead_param_rate"],
            "noop_mean_ineff": rep["gate3_noop"]["mean_weighted_ineffective"],
            "novelty_iou": rep["gate4_novelty"]["max_peer_iou"],
        }
        if not rep["passed"]:
            print(f"[OFFLINE ORACLE FAIL] {op_id}:\n{rep['feedback_for_agent']}")
        assert rep["passed"], f"Offline fixture {op_id} failed oracle: {rep['failed_gates']}"
        if rep.get("archive_entry"):
            archive.append(rep["archive_entry"])
        loaded, _ = load_operator_module(p)
        loaded_ops.append(loaded)

    lib = OperatorLibrary.from_operators(loaded_ops)
    composed_list = []
    for seed in range(8):
        rng = random.Random(500 + seed)
        prog = compose_one(
            rng,
            lib,
            regime_cfg={"min_l2": 2, "max_l2": 2, "try_l3": True, "l3_prob": 0.85},
            timeout_s=12.0,
        )
        if prog is not None:
            composed_list.append((seed, prog))

    assert len(composed_list) >= 7, f"Offline composition yield too low: {len(composed_list)}/8"

    max_r100_err = max(float(p.r100_report["r100_rel_err"]) for _, p in composed_list)
    max_datum_gap = max(float(p.r100_report["datum_origin_gap"]) for _, p in composed_list)
    hyg_failures = []
    for seed, p in composed_list:
        ok, iss = check_hygiene(p.code, p.linear_params)
        if not ok:
            hyg_failures.append((seed, iss))
        assert not find_unused_top_level_params(p.code)
        assert not find_unused_linear_params(p.code, p.linear_params)
        assert not has_cardinal_plane_boilerplate(p.code)

    # Audit 3 composed parts with official bwrap cadquery-noop and active parametric editability
    noop_scores = []
    edit_dead_rates = []
    edit_active_rates = []
    for seed, p in composed_list[:3]:
        nr = audit_cadquery_noop(p.code, timeout=45.0, sandbox=True)
        assert nr["pass_official"], f"Offline composed seed {seed} failed noop: {nr}"
        noop_scores.append(float(nr["weighted_ineffective"]))
        er = test_parametric_editability(p.code, p.linear_params, n_probes=min(5, len(p.linear_params)))
        edit_dead_rates.append(float(er["dead_param_rate"]))
        edit_active_rates.append(float(er["active_edit_rate"]))
        assert er["dead_param_rate"] == 0.0, f"Offline composed seed {seed} has dead param: {er}"

    return {
        "fixture_oracle": oracle_results,
        "compose_yield": f"{len(composed_list)}/8",
        "max_r100_rel_err": round(max_r100_err, 5),
        "max_datum_gap": round(max_datum_gap, 5),
        "hygiene_failures": hyg_failures,
        "noop_scores_3": noop_scores,
        "edit_dead_rates_3": edit_dead_rates,
        "edit_active_rates_3": [round(x, 3) for x in edit_active_rates],
        "sample_composed_code": composed_list[0][1].code,
    }


def run_live_llm_smoke(out_dir: Path) -> dict[str, Any]:
    """Mine 4 operators from real leakfree_seeds.json, verify all 4, and compose 8 parts."""
    seeds = load_leakfree_seeds()
    mine_dir = out_dir / "mined_ops"
    mine_dir.mkdir(parents=True, exist_ok=True)

    op_specs: list[dict[str, Any]] = [
        {
            "op_id": "l0_flanged_cam_profile",
            "layer": "L0",
            "kind": "profile_2d",
            "prefix": "flng",
            "design_goal": (
                "A symmetric industrial mounting flange / cam 2D closed profile centered at (0, 0) combining "
                "straight flats and smooth curved arc lobes (via .moveTo/.lineTo/.threePointArc/.close() or "
                "periodic smooth .spline(..., periodic=True).close()), with 2-3 clean linear_params controlling "
                "overall width, height/radius, and lobe/ear bulge so every seed produces a crisp, distinct industrial contour."
            ),
            "seed_kw": ["threePointArc", "slot2D", "extrude"],
            "seed_tiers": ["natural"],
        },
        {
            "op_id": "l1_flanged_loft_body",
            "layer": "L1",
            "consumes_l0": "profile_2_loft",
            "prefix": "duct",
            "design_goal": (
                "A clean industrial lofted transition housing / adapter body consuming two L0 profiles `p_bot, p_top = l0_items[0], l0_items[1]`: "
                "extrude a short base collar from `p_bot` (from Z=0 to `base_t`), then loft smoothly from `p_bot` at Z=`base_t` to `p_top` "
                "at Z=`base_t + loft_h` (or union clean base flange + lofted body), assigning the single valid solid to `result`. "
                "Expose usable flat top (`>Z`) and bottom (`<Z`) planar faces and keep `(0,0,0)` on the bottom face!"
            ),
            "seed_kw": ["loft", "extrude"],
            "seed_tiers": ["02_freeform_loft_spline"],
        },
        {
            "op_id": "l2_bolted_boss_feature",
            "layer": "L2",
            "requires_port": "planar",
            "prefix": "hub",
            "design_goal": (
                "A clean machined mounting boss with a concentric central bore (and optional surrounding polar bolt-hole ring "
                "when `port.inscribed_r` allows, strictly within `0.78 * port.inscribed_r`) mounted DIRECTLY via `result = result.{port.wp_expr}...`. "
                "Stay strictly inside `0.78 * port.inscribed_r` and clamp bore depth inside `boss_h + [0.25..0.60] * port.depth_avail` "
                "so it mounts reliably on thin plates, cylindrical hubs, stepped blocks, lofted ducts, and tall housings with zero dead params!"
            ),
            "seed_kw": ["hole", "cbore", "polarArray", "extrude"],
            "seed_tiers": ["natural"],
        },
        {
            "op_id": "l2_oblique_port_branch",
            "layer": "L2",
            "requires_port": "body_oblique",
            "prefix": "port",
            "design_goal": (
                "An angled / oblique cylindrical side port boss with a concentric blind bore mounted on a genuinely tilted non-cardinal "
                "`cq.Plane(origin=..., xDir=..., normal=...)` (tilt angle 26..48 deg in `aux_params` using `math.cos`/`math.sin` in `derived_exprs`). "
                "Anchor the plane near the center of the host body `(port.cx, port.cy, port.cz)` (using linear_params for any non-zero offset so r100 scales cleanly!) "
                "and extrude outward past the host boundary (`extrude(branch_len)` starting well inside the host so `result.union(branch)` ALWAYS forms 1 solid "
                "across thin plates, cylinders, stepped blocks, lofted ducts, and tall housings!), then cut a concentric blind bore from the outer tip inward!"
            ),
            "seed_kw": ["Plane", "union", "cut", "circle"],
            "seed_tiers": ["01_oblique_multi_axis"],
        },
    ]

    mined_summaries: list[dict[str, Any]] = []
    mined_ops: list[LoadedOperator] = []
    archive: list[dict[str, Any]] = []

    for spec in op_specs:
        chosen_seeds = select_seeds_for_op(
            seeds,
            keywords=spec.get("seed_kw"),
            target_tiers=spec.get("seed_tiers"),
            max_seeds=2,
        )
        print(f"\n=== Mining {spec['op_id']} ({spec['layer']}) ===")
        res = mine_operator_agent(
            spec,
            seed_entries=chosen_seeds,
            existing_op_archive=archive,
            output_dir=mine_dir,
            max_turns=4,
            max_output_tokens=8192,
            timeout_s=15.0,
        )
        print(
            f"  -> passed={res['passed']} turns={res['turns_used']} "
            f"metrics={res['metrics']} usage={res['usage']}"
        )
        if not res["passed"]:
            print("  -> FAIL FEEDBACK:\n" + str((res.get("report") or {}).get("feedback_for_agent", "")))
        mined_summaries.append({
            "op_id": res["op_id"],
            "layer": res["layer"],
            "passed": res["passed"],
            "turns_used": res["turns_used"],
            "module_path": res["module_path"],
            "metrics": res["metrics"],
            "usage": res["usage"],
        })
        assert res["passed"], f"Mined operator {spec['op_id']} failed oracle after {res['turns_used']} turns!"
        if res.get("archive_entry"):
            archive.append(res["archive_entry"])
        loaded, _ = load_operator_module(res["module_path"])
        mined_ops.append(loaded)

    # Compose 8 diverse parts purely from the 4 newly mined operators!
    lib = OperatorLibrary.from_operators(mined_ops)
    composed: list[tuple[int, Any]] = []
    for seed in range(8):
        rng = random.Random(900 + seed)
        prog = compose_one(
            rng,
            lib,
            regime_cfg={
                "min_l2": 2,
                "max_l2": 2,
                "try_l3": False,
                "require_l2_port_kinds": ["planar", "body_oblique"] if seed % 2 == 0 else ["body_oblique", "planar"],
            },
            timeout_s=15.0,
        )
        if prog is not None:
            composed.append((seed, prog))

    print(f"\n=== Mined 4-Op Composition Yield: {len(composed)}/8 ===")
    assert len(composed) >= 6, f"Mined composition yield too low: {len(composed)}/8"

    comp_audits: list[dict[str, Any]] = []
    for idx, (seed, prog) in enumerate(composed[:3]):
        nr = audit_cadquery_noop(prog.code, timeout=45.0, sandbox=True)
        er = test_parametric_editability(prog.code, prog.linear_params, n_probes=min(5, len(prog.linear_params)))
        hyg_ok, hyg_issues = check_hygiene(prog.code, prog.linear_params)
        comp_audits.append({
            "seed": seed,
            "faces": prog.metrics["faces"],
            "r100_rel_err": round(float(prog.r100_report["r100_rel_err"]), 5),
            "datum_origin_gap": round(float(prog.r100_report["datum_origin_gap"]), 5),
            "hygiene_ok": hyg_ok,
            "hygiene_issues": hyg_issues,
            "noop_pass": nr["pass_official"],
            "noop_ineff": nr["weighted_ineffective"],
            "edit_dead_rate": er["dead_param_rate"],
            "edit_active_rate": er["active_edit_rate"],
            "ops_used": prog.ops_used,
        })
        assert hyg_ok, f"Composed mined part seed {seed} failed hygiene: {hyg_issues}"
        assert nr["pass_official"], f"Composed mined part seed {seed} failed noop: {nr}"
        assert er["dead_param_rate"] == 0.0, f"Composed mined part seed {seed} has dead param: {er}"

    verbatim_scripts = [
        {"seed": seed, "ops_used": prog.ops_used, "code": prog.code}
        for seed, prog in composed[:2]
    ]

    return {
        "mined_operators": mined_summaries,
        "compose_yield": f"{len(composed)}/8",
        "composed_audits_3": comp_audits,
        "verbatim_scripts_2": verbatim_scripts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="TopoOp-CAD offline + live LLM smoke test")
    parser.add_argument("--offline-only", action="store_true", help="Skip live LLM mining stage")
    parser.add_argument("--out-dir", type=str, default=str(SMOKE_OUT_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    print("=== [1/3] Running unit & live OCC port checks ===")
    unit_res = run_unit_checks()
    print(json.dumps(unit_res, indent=2))

    print("\n=== [2/3] Running deterministic offline smoke test (7 fixtures + 8 compositions) ===")
    offline_res = run_offline_smoke(out_dir)
    print(json.dumps({k: v for k, v in offline_res.items() if k != "sample_composed_code"}, indent=2))

    full_report: dict[str, Any] = {
        "unit_checks": unit_res,
        "offline_smoke": offline_res,
    }

    if not args.offline_only:
        print("\n=== [3/3] Running live 4-operator LLM mining & composition smoke test ===")
        live_res = run_live_llm_smoke(out_dir)
        full_report["live_llm_smoke"] = live_res
        print("\n================ VERBATIM COMPOSED SCRIPT 1 ================")
        print(live_res["verbatim_scripts_2"][0]["code"])
        print("================ VERBATIM COMPOSED SCRIPT 2 ================")
        print(live_res["verbatim_scripts_2"][1]["code"])
        print("============================================================")

    full_report["total_elapsed_s"] = round(time.monotonic() - t0, 2)
    rep_path = out_dir / "smoke_report.json"
    rep_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(f"\nSaved full smoke report to {rep_path} (elapsed={full_report['total_elapsed_s']}s)")


if __name__ == "__main__":
    main()
