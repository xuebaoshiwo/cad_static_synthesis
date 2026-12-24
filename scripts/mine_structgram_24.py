"""Mine all 24 StructGram-CAD Structural Grammar Families (Wave 1: 16 -> Deficit Analysis -> Wave 2: 8)."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compobrep.llm_client import RelayLLMClient
from structgram.agent_miner import synthesize_grammar_agent
from structgram.deficit import analyze_wave1_deficits

OUT_ROOT = ROOT / "runs" / "structgram_v1"
TASKS_DIR = OUT_ROOT / "tasks"
GRAMMARS_DIR = OUT_ROOT / "grammars"
SEEDS_PATH = ROOT / "data" / "leakfree_seeds.json"
BENCH_PROFILES_PATH = ROOT / "data" / "benchmark_profiles.json"
BENCH_VOXELS_PATH = ROOT / "data" / "benchmark_voxels.npz"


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


def _seed_to_spec_fields(seed: dict[str, Any]) -> dict[str, Any]:
    return {
        "seed_uuid": seed["uuid"],
        "seed_family": seed["family"],
        "seed_geo_desc": seed["geo_desc"],
        "seed_code": seed["code"],
    }


def _find_seed(seeds: list[dict[str, Any]], index: int) -> dict[str, Any]:
    return seeds[index]


def _pick_by_group_aspect(
    seeds: list[dict[str, Any]],
    group: str,
    aspect: str,
    exclude_uuids: set[str],
    max_faces: int = 240,
) -> dict[str, Any] | None:
    for s in seeds:
        if s["seed_group"] == group and s["geo_desc"].get("aspect_bucket") == aspect:
            if s["uuid"] not in exclude_uuids and int(s["geo_desc"].get("faces", 0)) <= max_faces:
                return s
    return None


def _pick_by_tier(
    seeds: list[dict[str, Any]],
    tier: str,
    exclude_uuids: set[str],
) -> dict[str, Any] | None:
    for s in seeds:
        if s.get("target_tier") == tier and s["uuid"] not in exclude_uuids:
            return s
    return None


def _build_wave1_specs(seeds: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], set[str]]:
    """Build 16 Wave-1 specs and matching fallback specs using distinct leak-free seeds."""
    specs: list[dict[str, Any]] = []
    fallbacks: dict[str, dict[str, Any]] = {}
    used_primary: set[str] = set()

    # 4 Public Concise / Mid (median faces 6..28)
    concise_defs = [
        (
            "g01_concise_stepped_plate",
            "concise_stepped_plate",
            "thin",
            "Build thin/medium slotted, notched, stepped, and multi-hole mounting plates. "
            "Vary L1 plate outline across rectangular, rounded-stadium, L-stepped, T-tab, chamfered-octagonal, and triangular-gusset silhouettes. "
            "Use clean Python loops or pushPoints/rarray/polarArray for bolt holes and slots; keep faces strictly in [6, 26] and thin_rate >= 85%.",
        ),
        (
            "g02_concise_multiplane_bracket",
            "concise_multiplane_bracket",
            None,
            "Build crisp L/T/U/Z multi-plane extruded brackets, rails, and simple clevis blocks. "
            "Vary L1 profile across L-bracket, T-rail, U-channel, Z-offset bracket, and stepped mounting block drawn on XY/XZ/YZ. "
            "Add clean through-holes, slots, ribs, fillets, or chamfers; keep faces strictly in [6, 28].",
        ),
        (
            "g03_concise_arc_contour_link",
            "concise_arc_contour_link",
            None,
            "Build concise mixed line+arc contour parts: bell-cranks, cams, link arms, keyholes, saddles, and lobed bosses. "
            "Vary L1 contour across dogbone link, pear cam, slotted bell-crank, keyhole plate, arched saddle, and 3-lobe flange using tangentArcPoint/threePointArc/circle. "
            "Keep faces strictly in [6, 28] with genuine 3D silhouette diversity.",
        ),
        (
            "g04_concise_turned_collar_block",
            "concise_turned_collar_block",
            None,
            "Build concise turned/revolved bushings, stepped sleeves, hex nuts, split collars, and flanged washers. "
            "Vary L1 across revolved stepped sleeve, hex nut block, flanged bushing, clamped split collar (with slit cut), and tapered cap. "
            "Use revolve + polygon/circle + keyway/cross-hole/slot cuts; keep faces strictly in [6, 28].",
        ),
    ]
    for gid, fam, asp, notes in concise_defs:
        sp = {
            "grammar_id": gid,
            "regime": "public_concise",
            "target_tier": None,
            "target_aspect": asp,
            "seed_family": fam,
            "seed_geo_desc": {},
            "seed_code": "",
            "notes": notes,
            "wave": 1,
        }
        specs.append(sp)
        fallbacks[gid] = dict(sp)

    # 8 GrabCAD Natural Industrial (3 thin, 3 medium, 2 blocky)
    nat_plan = [
        ("g05_nat_thin_flanged_plate", "thin", 4, "Thin flanged mounting plates with stiffening ribs, slots, edge cutouts, and bolt patterns."),
        ("g06_nat_thin_sheet_bracket", "thin", 22, "Thin sheet-metal style brackets/plates with arcs, bend-like tabs, mirror symmetry, and hole arrays."),
        ("g07_nat_thin_slotted_rail_frame", "thin", 18, "Thin slotted rail frames, linkage plates, and instrument bezels with counterbored/countersunk fasteners and slots."),
        ("g08_nat_med_pillow_bearing_block", "medium", 7, "Medium-aspect pillow/bearing blocks and flanged fittings with central bore, mounting ears, slots, and fillets."),
        ("g09_nat_med_stepped_flange_coupling", "medium", 1, "Medium-aspect stepped flange couplings / motor mounts (NEMA-inspired) with pilot boss, bolt array, chamfers, and pockets."),
        ("g10_nat_med_port_manifold_block", "medium", 9, "Medium-aspect vented fan frames / port manifold blocks with intersect/cut cavities, corner bosses, ribs, and fasteners."),
        ("g11_nat_blocky_machined_housing", "blocky", 0, "Blocky machined structural housings with cross-bores, slots, intersected outer envelopes, mirror ribs, and cbore/csk holes."),
        ("g12_nat_blocky_clevis_fork_joint", "blocky", 3, "Blocky clevis fork joints / circular-prismatic connectors with revolved necks, cross-pin ears, chamfers, and fillets."),
    ]
    nat_entries: list[tuple[str, str, str]] = []
    for gid, asp, idx, notes in nat_plan:
        seed = _find_seed(seeds, idx)
        used_primary.add(seed["uuid"])
        specs.append({
            "grammar_id": gid,
            "regime": "natural",
            "target_tier": None,
            "target_aspect": asp,
            **_seed_to_spec_fields(seed),
            "notes": notes,
            "wave": 1,
        })
        nat_entries.append((gid, asp, notes))

    fb_used = set(used_primary)
    for gid, asp, notes in nat_entries:
        fb_seed = _pick_by_group_aspect(seeds, "natural", asp, fb_used, max_faces=180)
        if fb_seed is not None:
            fb_used.add(fb_seed["uuid"])
            fallbacks[gid] = {
                "grammar_id": gid,
                "regime": "natural",
                "target_tier": None,
                "target_aspect": asp,
                **_seed_to_spec_fields(fb_seed),
                "notes": notes,
                "wave": 1,
            }

    # 4 Initial Hard-80 Tier Families
    w1_hard_plan = [
        ("g13_hard_t01_oblique_hub_manifold", "01_oblique_multi_axis", 24, 25,
         "Oblique multi-axis hub manifolds with tilted bosses, beveled polygonal housings, angled gussets, and cross-bores on non-cardinal cq.Plane axes (keep faces in [60, 185])."),
        ("g14_hard_t02_freeform_loft_duct", "02_freeform_loft_spline", 27, 28,
         "Freeform lofted ducts, shrouds, and spline-profile nozzles with mounting flanges, ribs, bolt circles, and cutouts (keep faces in [55, 185])."),
        ("g15_hard_t03_sweep_torus_elbow", "03_sweep_torus_manifold", 30, 31,
         "Swept elbow tubes, curved manifold bends, and toroidal pipe fittings with flanged ends, mounting pads, gussets, and bolt holes (keep faces in [55, 185])."),
        ("g16_hard_t05_shell_cavity_housing", "05_shell_cavity_housing", 37, 36,
         "Thin-walled shelled/hollow cavity housings (switches, junction enclosures, instrument boxes) with multi-axis openings, ribs, bosses, and mounting ears (keep faces in [55, 185])."),
    ]
    for gid, tier, p_idx, fb_idx, notes in w1_hard_plan:
        seed = _find_seed(seeds, p_idx)
        used_primary.add(seed["uuid"])
        specs.append({
            "grammar_id": gid,
            "regime": "hard_tier",
            "target_tier": tier,
            "target_aspect": None,
            **_seed_to_spec_fields(seed),
            "notes": notes,
            "wave": 1,
        })
        fb_seed = _find_seed(seeds, fb_idx)
        fallbacks[gid] = {
            "grammar_id": gid,
            "regime": "hard_tier",
            "target_tier": tier,
            "target_aspect": None,
            **_seed_to_spec_fields(fb_seed),
            "notes": notes,
            "wave": 1,
        }

    return specs, fallbacks, used_primary


def _build_wave2_fixed_specs(seeds: list[dict[str, Any]], used_uuids: set[str]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], set[str]]:
    """Build the 4 fixed remaining Hard-80 tier specs (g17..g20)."""
    specs: list[dict[str, Any]] = []
    fallbacks: dict[str, dict[str, Any]] = {}
    used = set(used_uuids)

    w2_hard_plan = [
        ("g17_hard_t04_revolve_spoked_hub", "04_revolve_spoked_hub", 33, 34,
         "Revolved spoked hubs, flywheels, turbine/pump rotors, and flanged wheel carriers using Python for-loops for radial spokes/ribs/lugs, angled webs, bolt circles, and keyways (faces in [55, 185])."),
        ("g18_hard_t06_multiview_sculpt_body", "06_multiview_sculpt", 39, 40,
         "Multi-view sculpted bodies formed by intersecting orthogonal spline/arc 2D extrusions (XY/XZ/YZ), plus ribs, bosses, flanges, pockets, and fasteners (faces in [55, 185])."),
        ("g19_hard_t07_prismatic_3axis_mech", "07_prismatic_3axis_mech", 43, 42,
         "Rich 3-axis machined prismatic blocks, sensor racks, and connector covers with features on XY, XZ, YZ, >=8 booleans, angled chamfers/bevels, oblique gussets, and bolt arrays (faces in [60, 185])."),
        ("g20_hard_t08_hybrid_rare_ops", "08_hybrid_rare_ops", 45, 47,
         "Hybrid industrial components authentically combining rare ops (.ellipse(), .offset2D(), or .twistExtrude()) with multi-axis bosses, ribs, fillets, holes, and angled surfaces (n_stypes >= 4, h_dir >= 2.05, faces in [55, 185])."),
    ]
    for gid, tier, p_idx, fb_idx, notes in w2_hard_plan:
        seed = _find_seed(seeds, p_idx)
        used.add(seed["uuid"])
        specs.append({
            "grammar_id": gid,
            "regime": "hard_tier",
            "target_tier": tier,
            "target_aspect": None,
            **_seed_to_spec_fields(seed),
            "notes": notes,
            "wave": 2,
        })
        fb_seed = _find_seed(seeds, fb_idx)
        fallbacks[gid] = {
            "grammar_id": gid,
            "regime": "hard_tier",
            "target_tier": tier,
            "target_aspect": None,
            **_seed_to_spec_fields(fb_seed),
            "notes": notes,
            "wave": 2,
        }
    return specs, fallbacks, used


def _run_wave(
    *,
    wave_name: str,
    specs: list[dict[str, Any]],
    fallbacks: dict[str, dict[str, Any]],
    client: RelayLLMClient,
    max_concurrency: int,
    max_turns: int,
    m_verify: int,
    max_workers_per_task: int,
    skip_existing: bool,
) -> list[dict[str, Any]]:
    print(f"\n=== STARTING {wave_name} ({len(specs)} grammars, conc={max_concurrency}, workers/task={max_workers_per_task}) ===", flush=True)
    results_by_id: dict[str, dict[str, Any]] = {}
    todo: list[dict[str, Any]] = []

    for sp in specs:
        gid = sp["grammar_id"]
        sum_path = TASKS_DIR / gid / "summary.json"
        acc_path = GRAMMARS_DIR / f"{gid}.py"
        if skip_existing and sum_path.is_file() and acc_path.is_file():
            try:
                old = json.loads(sum_path.read_text(encoding="utf-8"))
                if old.get("accepted"):
                    print(f"  [SKIP] {gid} already accepted (turn={old.get('accepted_turn')}, attempt={old.get('accepted_attempt')})", flush=True)
                    results_by_id[gid] = old
                    continue
            except Exception:
                pass
        todo.append(sp)

    def _run_one(sp: dict[str, Any]) -> dict[str, Any]:
        gid = sp["grammar_id"]
        return synthesize_grammar_agent(
            sp,
            client=client,
            out_dir=TASKS_DIR,
            grammars_out_dir=GRAMMARS_DIR,
            fallback_task_spec=fallbacks.get(gid),
            max_turns=max_turns,
            m_verify=m_verify,
            max_workers=max_workers_per_task,
            max_retries=1,
        )

    if todo:
        with ThreadPoolExecutor(max_workers=max_concurrency) as ex:
            futs = {ex.submit(_run_one, sp): sp["grammar_id"] for sp in todo}
            for fut in as_completed(futs):
                gid = futs[fut]
                try:
                    res = fut.result()
                except Exception as exc:
                    res = {
                        "grammar_id": gid,
                        "accepted": False,
                        "accepted_path": None,
                        "accepted_attempt": None,
                        "accepted_turn": None,
                        "retried": False,
                        "best_failed_gates": [f"runner_exc:{type(exc).__name__}"],
                        "best_metrics": {},
                        "turn_1_report": None,
                        "final_report": None,
                        "n_turns_used": 0,
                        "usage": {"n_calls": 0, "n_errors": 1, "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0, "latency_s": 0.0},
                        "total_elapsed_s": 0.0,
                        "error": str(exc),
                    }
                results_by_id[gid] = res
                bm = res.get("best_metrics") or {}
                u = res.get("usage") or {}
                print(
                    f"  [DONE] {gid}: accepted={res['accepted']} att={res.get('accepted_attempt')} "
                    f"turn={res.get('accepted_turn')}/{res.get('n_turns_used')} failed={res.get('best_failed_gates')} "
                    f"valid={bm.get('valid')} noop={bm.get('noop_pass')} ast={bm.get('uniq_ast_ratio')} "
                    f"lcp={bm.get('mean_pairwise_lcp_frac')} iou={bm.get('intra_nn_iou32_med')} "
                    f"f={bm.get('median_faces')} tok_in={u.get('input_tokens')} tok_out={u.get('output_tokens')} "
                    f"t={res.get('total_elapsed_s')}s",
                    flush=True,
                )

    ordered = [results_by_id[sp["grammar_id"]] for sp in specs]
    n_acc = sum(1 for r in ordered if r.get("accepted"))
    print(f"=== FINISHED {wave_name}: accepted={n_acc}/{len(ordered)} ===", flush=True)
    return ordered


def _build_turn1_vs_final_ablation(all_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate honest Turn-1 (Attempt 1, Turn 1) vs Final Oracle metrics across all tasks."""
    def _extract_stats(snaps: list[dict[str, Any]]) -> dict[str, Any]:
        n_total = len(snaps)
        n_pass = sum(1 for s in snaps if s.get("passed"))
        valid_rates: list[float] = []
        noop_rates: list[float] = []
        active_edits: list[float] = []
        dead_rates: list[float] = []
        ast_ratios: list[float] = []
        lcp_vals: list[float] = []
        iou_vals: list[float] = []
        dup90_vals: list[float] = []
        gate_fail_counts: dict[str, int] = {}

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
            if m.get("uniq_ast_ratio") is not None:
                ast_ratios.append(float(m["uniq_ast_ratio"]))
            if m.get("mean_pairwise_lcp_frac") is not None:
                lcp_vals.append(float(m["mean_pairwise_lcp_frac"]))
            if m.get("intra_nn_iou32_med") is not None:
                iou_vals.append(float(m["intra_nn_iou32_med"]))
            if m.get("intra_near_dup_90_rate") is not None:
                dup90_vals.append(float(m["intra_near_dup_90_rate"]))
            for fg in s.get("failed_gates") or []:
                gate_fail_counts[fg] = gate_fail_counts.get(fg, 0) + 1

        return {
            "n_tasks": n_total,
            "pass_count": n_pass,
            "pass_rate": round(n_pass / max(n_total, 1), 4),
            "valid_rate_mean": _safe_mean(valid_rates),
            "noop_pass_rate_mean": _safe_mean(noop_rates),
            "active_edit_rate_mean": _safe_mean(active_edits),
            "dead_param_rate_mean": _safe_mean(dead_rates),
            "uniq_ast_ratio_mean": _safe_mean(ast_ratios),
            "mean_lcp_frac_mean": _safe_mean(lcp_vals),
            "intra_nn_iou32_med_mean": _safe_mean(iou_vals),
            "intra_nn_iou32_med_median": _safe_median(iou_vals),
            "dup90_rate_mean": _safe_mean(dup90_vals),
            "n_with_geometry_metrics": len(valid_rates),
            "gate_fail_counts": dict(sorted(gate_fail_counts.items(), key=lambda kv: -kv[1])),
        }

    t1_snaps: list[dict[str, Any]] = []
    fin_snaps: list[dict[str, Any]] = []
    per_grammar: list[dict[str, Any]] = []
    for r in all_results:
        t1 = r.get("turn_1_report") or {"passed": False, "failed_gates": ["missing_turn1"], "metrics": {}}
        fin = r.get("final_report") or {"passed": bool(r.get("accepted")), "failed_gates": r.get("best_failed_gates") or [], "metrics": r.get("best_metrics") or {}}
        t1_snaps.append(t1)
        fin_snaps.append(fin)
        per_grammar.append({
            "grammar_id": r["grammar_id"],
            "accepted": bool(r.get("accepted")),
            "accepted_attempt": r.get("accepted_attempt"),
            "accepted_turn": r.get("accepted_turn"),
            "retried": bool(r.get("retried")),
            "turn_1_passed": bool(t1.get("passed")),
            "turn_1_failed_gates": list(t1.get("failed_gates") or []),
            "turn_1_metrics": dict(t1.get("metrics") or {}),
            "final_passed": bool(fin.get("passed")),
            "final_failed_gates": list(fin.get("failed_gates") or []),
            "final_metrics": dict(fin.get("metrics") or {}),
        })

    t1_agg = _extract_stats(t1_snaps)
    fin_agg = _extract_stats(fin_snaps)

    def _delta(k: str) -> float | None:
        a, b = t1_agg.get(k), fin_agg.get(k)
        if a is None or b is None:
            return None
        return round(float(b) - float(a), 4)

    deltas = {
        k: _delta(k)
        for k in (
            "pass_rate", "valid_rate_mean", "noop_pass_rate_mean",
            "active_edit_rate_mean", "dead_param_rate_mean",
            "uniq_ast_ratio_mean", "mean_lcp_frac_mean",
            "intra_nn_iou32_med_mean", "dup90_rate_mean",
        )
    }

    return {
        "turn_1_aggregate": t1_agg,
        "final_aggregate": fin_agg,
        "delta_final_minus_turn1": deltas,
        "per_grammar": per_grammar,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Mine 24 StructGram-CAD families (Wave 1 -> Deficit -> Wave 2).")
    ap.add_argument("--max-concurrency", type=int, default=3)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--m-verify", type=int, default=16)
    ap.add_argument("--max-workers-per-task", type=int, default=6)
    ap.add_argument("--deficit-n-per-grammar", type=int, default=24)
    ap.add_argument("--deficit-workers", type=int, default=20)
    ap.add_argument("--reasoning-effort", type=str, default="medium")
    ap.add_argument("--model", type=str, default="gpt-6.3-astra")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    if args.max_concurrency < 1 or args.max_concurrency > 3:
        raise ValueError(f"Keep max_concurrency in [1, 3] for relay safety, got {args.max_concurrency}")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    TASKS_DIR.mkdir(parents=True, exist_ok=True)
    GRAMMARS_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    seeds_data = json.loads(SEEDS_PATH.read_text(encoding="utf-8"))
    seeds: list[dict[str, Any]] = seeds_data["seeds"]
    assert seeds_data["leakage_audit"]["leak_free_passed"], "Seeds failed leakage audit!"

    client = RelayLLMClient(
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        max_concurrency=args.max_concurrency,
        timeout_s=210.0,
        log_jsonl=OUT_ROOT / "llm_log.jsonl",
    )

    # ---------- Wave 1 (16 families) ----------
    w1_specs, w1_fallbacks, w1_used_uuids = _build_wave1_specs(seeds)
    w1_results = _run_wave(
        wave_name="WAVE 1 (16 families)",
        specs=w1_specs,
        fallbacks=w1_fallbacks,
        client=client,
        max_concurrency=args.max_concurrency,
        max_turns=args.max_turns,
        m_verify=args.m_verify,
        max_workers_per_task=args.max_workers_per_task,
        skip_existing=args.skip_existing,
    )

    # ---------- Wave 2 Fixed 4 (remaining Hard-80 tiers) ----------
    w2_fixed_specs, w2_fixed_fallbacks, reserved_uuids = _build_wave2_fixed_specs(seeds, w1_used_uuids)
    w2_fixed_tiers = {sp["target_tier"] for sp in w2_fixed_specs if sp.get("target_tier")}

    # ---------- Closed-Loop B-Rep Deficit Analysis ----------
    print("\n=== RUNNING CLOSED-LOOP B-REP DEFICIT ANALYSIS (Wave 1 Preview) ===", flush=True)
    deficit_report = analyze_wave1_deficits(
        grammars_dir=GRAMMARS_DIR,
        bench_profiles_path=BENCH_PROFILES_PATH,
        bench_voxels_path=BENCH_VOXELS_PATH,
        all_seeds=seeds,
        reserved_seed_uuids=reserved_uuids,
        wave2_fixed_tiers=w2_fixed_tiers,
        out_path=OUT_ROOT / "wave1_deficit_report.json",
        n_per_grammar=args.deficit_n_per_grammar,
        max_workers=args.deficit_workers,
        timeout_s=25.0,
    )
    dynamic_specs = deficit_report.pop("_dynamic_wave2_specs", [])
    print(f"  Preview sample: {deficit_report['sample_meta']['valid']}/{deficit_report['sample_meta']['attempted']} valid in {deficit_report['sample_meta']['elapsed_s']}s", flush=True)
    print(f"  Wave-1 aspects: {deficit_report['wave1_aspect_fracs']}", flush=True)
    print(f"  Wave-1 strict Hard-80 tiers: {deficit_report['wave1_strict_tier_counts']}", flush=True)
    print("  Wave-1 bench k-NN p50 IoU:", {k: v["nn_iou_p50"] for k, v in deficit_report["benchmark_knn_coverage"].items()}, flush=True)
    print("  Generated dynamic Wave-2 specs:", [(sp["grammar_id"], sp["deficit_tag"], sp["seed_family"]) for sp in dynamic_specs], flush=True)

    # Dynamic fallbacks: pick another unused seed if possible (same spec fallback otherwise)
    dyn_used = set(reserved_uuids) | {sp["seed_uuid"] for sp in dynamic_specs if sp.get("seed_uuid")}
    w2_dyn_fallbacks: dict[str, dict[str, Any]] = {}
    for sp in dynamic_specs:
        gid = sp["grammar_id"]
        fb_seed = None
        if sp.get("target_tier"):
            fb_seed = _pick_by_tier(seeds, str(sp["target_tier"]), dyn_used)
        elif sp.get("target_aspect"):
            fb_seed = _pick_by_group_aspect(seeds, "natural", str(sp["target_aspect"]), dyn_used, max_faces=180)
        if fb_seed is not None:
            dyn_used.add(fb_seed["uuid"])
            w2_dyn_fallbacks[gid] = {
                **{k: v for k, v in sp.items() if k not in ("seed_uuid", "seed_family", "seed_geo_desc", "seed_code")},
                **_seed_to_spec_fields(fb_seed),
            }
        else:
            w2_dyn_fallbacks[gid] = dict(sp)

    # ---------- Wave 2 (8 families: 4 remaining Hard-80 + 4 dynamic deficit) ----------
    w2_specs = w2_fixed_specs + dynamic_specs
    w2_fallbacks = {**w2_fixed_fallbacks, **w2_dyn_fallbacks}
    w2_results = _run_wave(
        wave_name="WAVE 2 (8 families: 4 Hard-80 + 4 deficit-targeted)",
        specs=w2_specs,
        fallbacks=w2_fallbacks,
        client=client,
        max_concurrency=args.max_concurrency,
        max_turns=args.max_turns,
        m_verify=args.m_verify,
        max_workers_per_task=args.max_workers_per_task,
        skip_existing=args.skip_existing,
    )

    all_results = w1_results + w2_results
    total_usage_sum = {
        "n_calls": sum(int((r.get("usage") or {}).get("n_calls", 0)) for r in all_results),
        "n_errors": sum(int((r.get("usage") or {}).get("n_errors", 0)) for r in all_results),
        "input_tokens": sum(int((r.get("usage") or {}).get("input_tokens", 0)) for r in all_results),
        "output_tokens": sum(int((r.get("usage") or {}).get("output_tokens", 0)) for r in all_results),
        "reasoning_tokens": sum(int((r.get("usage") or {}).get("reasoning_tokens", 0)) for r in all_results),
        "latency_s": round(sum(float((r.get("usage") or {}).get("latency_s", 0.0)) for r in all_results), 3),
    }

    ablation = _build_turn1_vs_final_ablation(all_results)
    ablation_path = OUT_ROOT / "turn1_vs_final_ablation.json"
    ablation_path.write_text(json.dumps(ablation, indent=2), encoding="utf-8")

    n_acc = sum(1 for r in all_results if r.get("accepted"))
    mining_report = {
        "config": {
            "model": args.model,
            "reasoning_effort": args.reasoning_effort,
            "max_concurrency": args.max_concurrency,
            "max_turns": args.max_turns,
            "m_verify": args.m_verify,
            "max_workers_per_task": args.max_workers_per_task,
            "deficit_n_per_grammar": args.deficit_n_per_grammar,
            "total_elapsed_s": round(time.monotonic() - t0, 2),
        },
        "summary": {
            "total_grammars": len(all_results),
            "accepted_count": n_acc,
            "failed_count": len(all_results) - n_acc,
            "accept_rate": round(n_acc / max(len(all_results), 1), 4),
            "wave1_accepted": sum(1 for r in w1_results if r.get("accepted")),
            "wave1_total": len(w1_results),
            "wave2_accepted": sum(1 for r in w2_results if r.get("accepted")),
            "wave2_total": len(w2_results),
            "retried_count": sum(1 for r in all_results if r.get("retried")),
            "total_usage_per_task_sum": total_usage_sum,
            "client_usage_snapshot": client.usage.snapshot(),
        },
        "grammars": all_results,
    }
    report_path = OUT_ROOT / "mining_report.json"
    report_path.write_text(json.dumps(mining_report, indent=2), encoding="utf-8")

    print("\n=== FINAL STRUCTGRAM-24 SUMMARY ===", flush=True)
    print(f"Accepted: {n_acc}/{len(all_results)} (W1: {mining_report['summary']['wave1_accepted']}/{len(w1_results)}, W2: {mining_report['summary']['wave2_accepted']}/{len(w2_results)})", flush=True)
    print(f"Retried: {mining_report['summary']['retried_count']} | Elapsed: {mining_report['config']['total_elapsed_s']}s", flush=True)
    print(f"Per-task summed LLM usage: {total_usage_sum}", flush=True)
    print(f"Turn-1 pass_rate: {ablation['turn_1_aggregate']['pass_rate']} -> Final pass_rate: {ablation['final_aggregate']['pass_rate']}", flush=True)
    print(f"Turn-1 vs Final deltas: {ablation['delta_final_minus_turn1']}", flush=True)
    print(f"Reports saved to: {report_path} | {ablation_path} | {OUT_ROOT / 'wave1_deficit_report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
