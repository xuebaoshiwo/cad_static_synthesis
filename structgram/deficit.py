"""Closed-loop B-Rep behavioral deficit analyzer for StructGram-CAD Wave 1 -> Wave 2."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FuturesTimeoutError
import json
import multiprocessing as mp
from pathlib import Path
import time
from typing import Any

import numpy as np

from compobrep.descriptors import compute_oh48_max_iou_matrix
from .sampler import _discover_grammars, _worker_sample_one

HARD80_TIERS = [
    "01_oblique_multi_axis",
    "02_freeform_loft_spline",
    "03_sweep_torus_manifold",
    "04_revolve_spoked_hub",
    "05_shell_cavity_housing",
    "06_multiview_sculpt",
    "07_prismatic_3axis_mech",
    "08_hybrid_rare_ops",
]

TRACKED_RARE_OPS = [
    "revolve",
    "shell",
    "loft",
    "sweep",
    "spline",
    "intersect",
    "mirror",
    "ellipse",
    "offset2D",
    "twistExtrude",
    "fillet",
    "chamfer",
    "cskHole",
    "cboreHole",
    "slot2D",
]


def _quantiles(vals: list[float]) -> dict[str, float] | None:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "min": round(float(arr.min()), 4),
        "p10": round(float(np.quantile(arr, 0.10)), 4),
        "p25": round(float(np.quantile(arr, 0.25)), 4),
        "p50": round(float(np.quantile(arr, 0.50)), 4),
        "p75": round(float(np.quantile(arr, 0.75)), 4),
        "p90": round(float(np.quantile(arr, 0.90)), 4),
        "max": round(float(arr.max()), 4),
        "mean": round(float(arr.mean()), 4),
    }


def _op_present(op_name: str, code: str, cd_ops: dict[str, Any]) -> bool:
    if op_name in cd_ops:
        return True
    # Distinguish cskHole / cboreHole explicitly since descriptors.py buckets them together
    token = f".{op_name}("
    if op_name in (
        "cskHole", "cboreHole", "ellipse", "offset2D", "twistExtrude", "shell",
        "loft", "sweep", "spline", "mirror", "slot2D", "revolve", "intersect",
        "fillet", "chamfer",
    ):
        return token in code
    return False


def _sample_wave1_preview(
    grammar_dir: Path,
    n_per_grammar: int = 24,
    max_workers: int = 20,
    timeout_s: float = 25.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grammars = _discover_grammars(grammar_dir)
    jobs: list[tuple[str, str, int, float]] = []
    for g_idx, g in enumerate(grammars):
        gid = g["grammar_id"]
        path = g["path"]
        base_seed = 10000 + g_idx * 1000
        for j in range(n_per_grammar):
            jobs.append((path, gid, base_seed + j, timeout_s))

    t0 = time.monotonic()
    valid_items: list[dict[str, Any]] = []
    fail_reasons: Counter[str] = Counter()
    per_grammar_valid: Counter[str] = Counter()
    per_grammar_attempt: Counter[str] = Counter()

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(max_workers, 24), mp_context=ctx) as ex:
        futs = [(job[1], ex.submit(_worker_sample_one, job)) for job in jobs]
        for gid, fut in futs:
            per_grammar_attempt[gid] += 1
            try:
                res = fut.result(timeout=timeout_s + 20.0)
            except FuturesTimeoutError:
                fail_reasons["future_timeout"] += 1
                continue
            except Exception as exc:
                fail_reasons[f"exc:{type(exc).__name__}"] += 1
                continue
            if res.get("ok"):
                valid_items.append(res)
                per_grammar_valid[gid] += 1
            else:
                fail_reasons[str(res.get("reason") or "unknown")] += 1

    meta = {
        "n_grammars": len(grammars),
        "n_per_grammar": n_per_grammar,
        "attempted": len(jobs),
        "valid": len(valid_items),
        "valid_rate": round(len(valid_items) / max(len(jobs), 1), 4),
        "fail_reasons": dict(fail_reasons),
        "per_grammar_valid": {
            g["grammar_id"]: f"{per_grammar_valid[g['grammar_id']]}/{per_grammar_attempt[g['grammar_id']]}"
            for g in grammars
        },
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    return valid_items, meta


def _compute_bench_knn_coverage(
    valid_items: list[dict[str, Any]],
    bench_vox_path: Path,
) -> dict[str, Any]:
    vz = np.load(str(bench_vox_path), allow_pickle=True)
    if not valid_items:
        return {}
    synth_packed = np.stack([it["packed_vox"] for it in valid_items], axis=0)
    out: dict[str, Any] = {}
    for bname in ("deepcad", "fusion360", "grabcad_natural", "grabcad_hard80"):
        key = f"{bname}_packed"
        if key not in vz:
            continue
        b_packed = np.asarray(vz[key], dtype=np.uint8)
        iou_mat = compute_oh48_max_iou_matrix(b_packed, synth_packed, chunk_a=32)
        nn_ious = iou_mat.max(axis=1)
        out[bname] = {
            "n_bench": int(len(b_packed)),
            "nn_iou_mean": round(float(nn_ious.mean()), 4),
            "nn_iou_p25": round(float(np.quantile(nn_ious, 0.25)), 4),
            "nn_iou_p50": round(float(np.quantile(nn_ious, 0.50)), 4),
            "nn_iou_p75": round(float(np.quantile(nn_ious, 0.75)), 4),
            "nn_iou_p90": round(float(np.quantile(nn_ious, 0.90)), 4),
            "cov_ge_060": round(float(np.mean(nn_ious >= 0.60)), 4),
            "cov_ge_065": round(float(np.mean(nn_ious >= 0.65)), 4),
            "cov_ge_070": round(float(np.mean(nn_ious >= 0.70)), 4),
            "cov_ge_075": round(float(np.mean(nn_ious >= 0.75)), 4),
            "cov_ge_080": round(float(np.mean(nn_ious >= 0.80)), 4),
        }
    return out


def _pick_unused_seed(
    seeds: list[dict[str, Any]],
    used_uuids: set[str],
    *,
    preferred_group: str | None = None,
    preferred_tier: str | None = None,
    preferred_aspect: str | None = None,
    preferred_ops: tuple[str, ...] = (),
) -> dict[str, Any] | None:
    cands = [s for s in seeds if s["uuid"] not in used_uuids]
    if not cands:
        return None

    def _score(s: dict[str, Any]) -> tuple[int, int, int, int, float]:
        g_ok = 1 if (preferred_group is None or s.get("seed_group") == preferred_group) else 0
        t_ok = 1 if (preferred_tier is None or s.get("target_tier") == preferred_tier) else 0
        a_ok = 1 if (preferred_aspect is None or s.get("geo_desc", {}).get("aspect_bucket") == preferred_aspect) else 0
        code = s.get("code", "")
        cd_ops = s.get("code_desc", {}).get("ops", {}) or {}
        op_hits = sum(1 for op in preferred_ops if _op_present(op, code, cd_ops))
        h_dir = float(s.get("geo_desc", {}).get("h_dir", 0.0))
        return (t_ok, g_ok, a_ok, op_hits, h_dir)

    best = max(cands, key=_score)
    used_uuids.add(best["uuid"])
    return best


def _build_dynamic_wave2_specs(
    *,
    aspect_fracs: dict[str, float],
    rare_op_doc_freq: dict[str, float],
    strict_tier_counts: dict[str, int],
    bench_cov: dict[str, Any],
    all_seeds: list[dict[str, Any]],
    reserved_uuids: set[str],
    wave2_fixed_tiers: set[str],
) -> list[dict[str, Any]]:
    """Build 4 closed-loop deficit-targeted Wave-2 task specs (g21..g24) using unused leak-free seeds."""
    used = set(reserved_uuids)
    specs: list[dict[str, Any]] = []

    def _make_spec(
        gid: str,
        regime: str,
        target_tier: str | None,
        target_aspect: str | None,
        seed: dict[str, Any],
        notes: str,
        deficit_tag: str,
        deficit_evidence: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "grammar_id": gid,
            "regime": regime,
            "target_tier": target_tier,
            "target_aspect": target_aspect,
            "seed_uuid": seed["uuid"],
            "seed_family": seed["family"],
            "seed_geo_desc": seed["geo_desc"],
            "seed_code": seed["code"],
            "notes": notes,
            "wave": 2,
            "deficit_tag": deficit_tag,
            "deficit_evidence": deficit_evidence,
        }

    # Slot g21: Most under-represented aspect bucket vs GrabCAD Natural (33.3% / 33.3% / 33.3%)
    aspect_deficits = {a: round((1.0 / 3.0) - aspect_fracs.get(a, 0.0), 4) for a in ("thin", "medium", "blocky")}
    worst_aspect = max(aspect_deficits, key=lambda k: aspect_deficits[k])
    s21 = _pick_unused_seed(
        all_seeds, used,
        preferred_group="natural",
        preferred_aspect=worst_aspect,
        preferred_ops=("mirror", "cskHole", "cboreHole", "slot2D"),
    )
    if s21 is not None:
        nat_under = sorted(
            [op for op in ("mirror", "revolve", "intersect", "chamfer", "cskHole", "cboreHole", "slot2D", "fillet")
             if rare_op_doc_freq.get(op, 0.0) < 0.18],
            key=lambda op: rare_op_doc_freq.get(op, 0.0),
        )[:3]
        specs.append(_make_spec(
            "g21_def_aspect_rebalance",
            "natural",
            None,
            worst_aspect,
            s21,
            (
                f"CLOSED-LOOP DEFICIT TARGET (Wave-1 aspect gap): `{worst_aspect}` was at "
                f"{aspect_fracs.get(worst_aspect, 0.0)*100:.1f}% vs 33.3% GrabCAD Natural target "
                f"(deficit {aspect_deficits[worst_aspect]*100:+.1f}%). "
                f"Also reinforce under-covered natural ops if mechanically authentic: {nat_under}. "
                f"Ensure strong structural diversity across L1-L4 (faces ~35-120)."
            ),
            f"aspect:{worst_aspect}",
            {"aspect_fracs_wave1": aspect_fracs, "aspect_deficits": aspect_deficits, "reinforced_ops": nat_under},
        ))

    # Slot g22: Lowest-coverage benchmark by median NN IoU32
    pub_cov_scores = {
        b: float((bench_cov.get(b) or {}).get("nn_iou_p50", 1.0))
        for b in ("deepcad", "fusion360", "grabcad_natural", "grabcad_hard80")
        if b in bench_cov
    }
    worst_bench = min(pub_cov_scores, key=lambda k: pub_cov_scores[k]) if pub_cov_scores else "fusion360"
    if worst_bench in ("deepcad", "fusion360"):
        s22 = _pick_unused_seed(
            all_seeds, used,
            preferred_group="natural",
            preferred_aspect="medium" if worst_aspect != "medium" else "blocky",
            preferred_ops=("revolve", "mirror", "chamfer"),
        )
        if s22 is not None:
            specs.append(_make_spec(
                "g22_def_bench_concise_bridge",
                "public_concise",
                None,
                None,
                s22,
                (
                    f"CLOSED-LOOP DEFICIT TARGET (lowest benchmark k-NN coverage): `{worst_bench}` "
                    f"median NN IoU32 was {pub_cov_scores.get(worst_bench, 0.0):.4f} "
                    f"(cov@0.75={(bench_cov.get(worst_bench) or {}).get('cov_ge_075', 0.0):.3f}). "
                    f"Build a clean, concise (faces 8-26) multi-topology mechanical family combining "
                    f"diverse L1 silhouettes (box/plate/T-block/cylinder-flange/stepped-arch/pocketed-housing) "
                    f"with crisp cuts, slots, chamfers, fillets, and revolved/extruded bosses to broaden "
                    f"{worst_bench} coverage."
                ),
                f"bench_cov:{worst_bench}",
                {"bench_nn_iou_p50": pub_cov_scores, "target_bench": worst_bench},
            ))
    else:
        tgt_regime = "hard_tier" if worst_bench == "grabcad_hard80" else "natural"
        cand_tier = None
        if tgt_regime == "hard_tier":
            cand_tier = min(HARD80_TIERS, key=lambda t: (strict_tier_counts.get(t, 0), 1 if t in wave2_fixed_tiers else 0))
        s22 = _pick_unused_seed(
            all_seeds, used,
            preferred_group="hard_tier" if tgt_regime == "hard_tier" else "natural",
            preferred_tier=cand_tier,
            preferred_ops=("intersect", "mirror", "revolve", "chamfer"),
        )
        if s22 is not None:
            specs.append(_make_spec(
                "g22_def_bench_industrial_bridge",
                tgt_regime,
                cand_tier,
                None,
                s22,
                (
                    f"CLOSED-LOOP DEFICIT TARGET (lowest benchmark k-NN coverage): `{worst_bench}` "
                    f"median NN IoU32 was {pub_cov_scores.get(worst_bench, 0.0):.4f} "
                    f"(cov@0.75={(bench_cov.get(worst_bench) or {}).get('cov_ge_075', 0.0):.3f}). "
                    f"Broaden 3D silhouette coverage with diverse aspect ratios, clean multi-axis cuts, "
                    f"ribs, bosses, and pockets."
                ),
                f"bench_cov:{worst_bench}",
                {"bench_nn_iou_p50": pub_cov_scores, "target_bench": worst_bench, "tier": cand_tier},
            ))

    # Slot g23: Rare-op deficit booster
    rare_priority = [
        "shell", "offset2D", "ellipse", "twistExtrude", "mirror",
        "cskHole", "cboreHole", "loft", "sweep", "spline", "intersect", "revolve",
    ]
    rarest_ops = sorted(rare_priority, key=lambda op: (rare_op_doc_freq.get(op, 0.0), rare_priority.index(op)))[:4]
    op_pick_group = "hard_tier" if any(op in ("shell", "offset2D", "ellipse", "twistExtrude", "loft", "sweep") for op in rarest_ops[:2]) else "natural"
    s23 = _pick_unused_seed(
        all_seeds, used,
        preferred_group=op_pick_group,
        preferred_ops=tuple(rarest_ops),
    )
    if s23 is not None:
        rare_set = set(rarest_ops[:3])
        if rare_set & {"ellipse", "offset2D", "twistExtrude"}:
            t23_regime = "hard_tier"
            t23_tier: str | None = "08_hybrid_rare_ops"
        elif "shell" in rare_set:
            t23_regime = "hard_tier"
            t23_tier = "05_shell_cavity_housing"
        else:
            t23_regime = "natural"
            t23_tier = None
        specs.append(_make_spec(
            "g23_def_rare_ops_booster",
            t23_regime,
            t23_tier,
            None,
            s23,
            (
                f"CLOSED-LOOP DEFICIT TARGET (rare-op deficit): Lowest Wave-1 op doc frequencies were "
                f"{ {op: rare_op_doc_freq.get(op, 0.0) for op in rarest_ops} }. "
                f"Authentically incorporate these underrepresented CadQuery operations where mechanically sound "
                f"(e.g., oval `.ellipse()` flanges/ports, `.offset2D()` stepped gasket walls, `.mirror()` symmetric ribs/lugs, "
                f"`.cskHole()`/`.cboreHole()` fasteners, `.shell(-t)` open cavities, or `.twistExtrude()` helical features). "
                f"Keep face counts moderate and OCC-clean."
            ),
            f"rare_ops:{'+'.join(rarest_ops[:3])}",
            {"rarest_ops_wave1_freq": {op: rare_op_doc_freq.get(op, 0.0) for op in rarest_ops}},
        ))

    # Slot g24: Hard-80 tier reinforcement (picking lowest strict hit tier among Wave-1 hard tiers)
    w1_tier_candidates = [
        t for t in ("01_oblique_multi_axis", "02_freeform_loft_spline", "03_sweep_torus_manifold", "05_shell_cavity_housing")
        if t in strict_tier_counts
    ]
    low_tier = min(w1_tier_candidates or HARD80_TIERS, key=lambda t: strict_tier_counts.get(t, 0))
    tier_ops_map = {
        "01_oblique_multi_axis": ("polygon", "chamfer", "transformed"),
        "02_freeform_loft_spline": ("loft", "spline"),
        "03_sweep_torus_manifold": ("sweep", "revolve"),
        "04_revolve_spoked_hub": ("revolve", "intersect", "spline"),
        "05_shell_cavity_housing": ("shell", "intersect", "mirror"),
        "06_multiview_sculpt": ("intersect", "spline", "loft"),
        "07_prismatic_3axis_mech": ("intersect", "chamfer", "slot2D"),
        "08_hybrid_rare_ops": ("offset2D", "ellipse", "spline"),
    }
    s24 = _pick_unused_seed(
        all_seeds, used,
        preferred_group="hard_tier",
        preferred_tier=low_tier,
        preferred_ops=tier_ops_map.get(low_tier, ()),
    )
    if s24 is not None:
        specs.append(_make_spec(
            "g24_def_hard_tier_reinforce",
            "hard_tier",
            low_tier,
            None,
            s24,
            (
                f"CLOSED-LOOP DEFICIT TARGET (Hard-80 tier gap): Wave-1 preview strict hits for "
                f"`{low_tier}` were {strict_tier_counts.get(low_tier, 0)} "
                f"(full Wave-1 counts: {strict_tier_counts}). "
                f"Build a rock-solid, distinct industrial family hitting `{low_tier}` strictly on >=70% of variants "
                f"with rich non-cardinal normals (h_dir >= 2.2) and faces in [60, 185]. "
                f"Avoid duplicating Wave-1 silhouettes!"
            ),
            f"hard_tier:{low_tier}",
            {"wave1_strict_tier_counts": strict_tier_counts, "selected_tier": low_tier},
        ))

    return specs


def analyze_wave1_deficits(
    *,
    grammars_dir: str | Path,
    bench_profiles_path: str | Path,
    bench_voxels_path: str | Path,
    all_seeds: list[dict[str, Any]],
    reserved_seed_uuids: set[str],
    wave2_fixed_tiers: set[str],
    out_path: str | Path,
    n_per_grammar: int = 24,
    max_workers: int = 20,
    timeout_s: float = 25.0,
) -> dict[str, Any]:
    """Run quick Wave-1 preview sampling, compute B-Rep & op deficits vs benchmarks, and generate g21..g24."""
    g_dir = Path(grammars_dir)
    bp = json.loads(Path(bench_profiles_path).read_text(encoding="utf-8"))
    benchmarks = bp["benchmarks"]
    nat_bp = benchmarks["grabcad_natural"]
    h80_bp = benchmarks["grabcad_hard80"]

    valid_items, sample_meta = _sample_wave1_preview(
        g_dir, n_per_grammar=n_per_grammar, max_workers=max_workers, timeout_s=timeout_s
    )
    n_val = len(valid_items)

    aspect_counts = Counter(str(it["geo"].get("aspect_bucket")) for it in valid_items)
    aspect_fracs = {a: round(aspect_counts.get(a, 0) / max(n_val, 1), 4) for a in ("thin", "medium", "blocky")}

    strict_tier_counts = {t: 0 for t in HARD80_TIERS}
    geo_tier_counts = {t: 0 for t in HARD80_TIERS}
    for it in valid_items:
        for t in it.get("hard80_strict", []):
            if t in strict_tier_counts:
                strict_tier_counts[t] += 1
        for t in it.get("hard80_geo", []):
            if t in geo_tier_counts:
                geo_tier_counts[t] += 1

    geo_q = {
        "faces": _quantiles([float(it["geo"]["faces"]) for it in valid_items]),
        "min_ext": _quantiles([float(it["geo"]["min_ext"]) for it in valid_items]),
        "h_dir": _quantiles([float(it["geo"]["h_dir"]) for it in valid_items]),
        "curved_ratio": _quantiles([float(it["geo"]["curved_ratio"]) for it in valid_items]),
        "oblique_area": _quantiles([float(it["geo"]["oblique_area"]) for it in valid_items]),
        "solid_fill": _quantiles([float(it["geo"]["solid_fill"]) for it in valid_items]),
    }

    op_hits = Counter()
    for it in valid_items:
        code = it.get("code", "")
        cd_ops = it.get("code_desc", {}).get("ops", {}) or {}
        for op in TRACKED_RARE_OPS:
            if _op_present(op, code, cd_ops):
                op_hits[op] += 1
    rare_op_doc_freq = {op: round(op_hits[op] / max(n_val, 1), 4) for op in TRACKED_RARE_OPS}

    nat_freq = nat_bp.get("api_doc_freq") or {}
    h80_freq = h80_bp.get("api_doc_freq") or {}
    op_comparison = {
        op: {
            "wave1_freq": rare_op_doc_freq[op],
            "wave1_count": int(op_hits[op]),
            "nat_ref": nat_freq.get(op),
            "h80_ref": h80_freq.get(op),
        }
        for op in TRACKED_RARE_OPS
    }

    bench_cov = _compute_bench_knn_coverage(valid_items, Path(bench_voxels_path))

    dynamic_specs = _build_dynamic_wave2_specs(
        aspect_fracs=aspect_fracs,
        rare_op_doc_freq=rare_op_doc_freq,
        strict_tier_counts=strict_tier_counts,
        bench_cov=bench_cov,
        all_seeds=all_seeds,
        reserved_uuids=reserved_seed_uuids,
        wave2_fixed_tiers=wave2_fixed_tiers,
    )

    report = {
        "sample_meta": sample_meta,
        "wave1_aspect_counts": {a: int(aspect_counts.get(a, 0)) for a in ("thin", "medium", "blocky")},
        "wave1_aspect_fracs": aspect_fracs,
        "target_natural_aspect_fracs": {"thin": 0.3333, "medium": 0.3333, "blocky": 0.3333},
        "wave1_geo_quantiles": geo_q,
        "ref_grabcad_natural_quantiles": {
            k: nat_bp["geo_quantiles"].get(k) for k in ("faces", "min_ext", "h_dir", "curved_ratio", "oblique_area")
        },
        "ref_grabcad_hard80_quantiles": {
            k: h80_bp["geo_quantiles"].get(k) for k in ("faces", "min_ext", "h_dir", "curved_ratio", "oblique_area")
        },
        "wave1_strict_tier_counts": strict_tier_counts,
        "wave1_geo_tier_counts": geo_tier_counts,
        "ref_hard80_strict_tier_counts": h80_bp.get("strict_hard80_tier_hits"),
        "rare_op_coverage": op_comparison,
        "benchmark_knn_coverage": bench_cov,
        "dynamic_wave2_specs_meta": [
            {k: v for k, v in sp.items() if k != "seed_code"} for sp in dynamic_specs
        ],
    }

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["_dynamic_wave2_specs"] = dynamic_specs
    return report
