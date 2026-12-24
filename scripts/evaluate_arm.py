#!/usr/bin/env python3
"""Unified 3-arm evaluator for CompoBRep synthesis benchmarks."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
from scipy.stats import wasserstein_distance

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compobrep.descriptors import HARD80_TIERS, compute_oh48_max_iou_matrix
from compobrep.witness import (
    audit_cadquery_noop,
    exec_cadquery_isolated,
    step_roundtrip_check,
    test_parametric_editability,
)

DEFAULT_BENCH_VOXELS = ROOT / "data" / "benchmark_voxels.npz"
DEFAULT_BENCH_PROFILES = ROOT / "data" / "benchmark_profiles.json"

RARE_OPS: tuple[str, ...] = (
    "loft", "sweep", "shell", "revolve", "spline", "Plane",
    "intersect", "cboreHole", "cskHole", "slot2D", "fillet", "chamfer",
    "ellipse", "offset2D", "twistExtrude", "mirror", "polarArray", "rarray",
)

WASSERSTEIN_KEYS: tuple[str, ...] = ("faces", "min_ext", "solid_fill", "h_dir", "curved_ratio")

BENCH_NAMES: tuple[str, ...] = ("deepcad", "fusion360", "grabcad_natural", "grabcad_hard80")

BENCH_TO_REGIME: dict[str, str] = {
    "deepcad": "regime_a_public",
    "fusion360": "regime_a_public",
    "grabcad_natural": "regime_b_natural",
    "grabcad_hard80": "regime_c_hard",
}


def _shannon_entropy(counts: Counter[Any]) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            h -= p * math.log2(p)
    return float(h)


def _quantiles(arr: np.ndarray | list[float], qs=(0.10, 0.25, 0.50, 0.75, 0.90, 0.95)) -> dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return {f"p{int(round(q * 100))}": 0.0 for q in qs}
    vals = np.quantile(a, qs)
    out = {f"p{int(round(q * 100))}": float(v) for q, v in zip(qs, vals)}
    out["mean"] = float(a.mean())
    out["min"] = float(a.min())
    out["max"] = float(a.max())
    return out


def _vendi_from_kernel(K: np.ndarray) -> float:
    n = K.shape[0]
    if n == 0:
        return 0.0
    if n == 1:
        return 1.0
    sym = 0.5 * (K.astype(np.float64) + K.astype(np.float64).T)
    eigvals = np.linalg.eigvalsh(sym)
    eigvals = np.clip(eigvals, 0.0, None)
    s = float(eigvals.sum())
    if s <= 1e-12:
        return 0.0
    p = eigvals / s
    nz = p[p > 1e-15]
    return float(np.exp(-np.sum(nz * np.log(nz))))


def _compute_vendi_desc(desc_mat: np.ndarray) -> float:
    n, d = desc_mat.shape
    if n <= 1:
        return float(n)
    x = desc_mat.astype(np.float64)
    mu = x.mean(axis=0, keepdims=True)
    sd = x.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    z = (x - mu) / sd
    sq = np.sum(z * z, axis=1, keepdims=True)
    d2 = np.clip(sq + sq.T - 2.0 * (z @ z.T), 0.0, None)
    K = np.exp(-d2 / (2.0 * float(d)))
    np.fill_diagonal(K, 1.0)
    return _vendi_from_kernel(K)


def _cosine_dict(a: dict[str, float], b: dict[str, float]) -> float:
    keys = sorted(set(a.keys()) | set(b.keys()))
    if not keys:
        return 0.0
    va = np.array([float(a.get(k, 0.0)) for k in keys], dtype=np.float64)
    vb = np.array([float(b.get(k, 0.0)) for k in keys], dtype=np.float64)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def _aspect_tvd(counts_a: Counter[str], counts_b: dict[str, int]) -> float:
    buckets = ("thin", "medium", "blocky")
    ta = max(sum(counts_a.get(k, 0) for k in buckets), 1)
    tb = max(sum(counts_b.get(k, 0) for k in buckets), 1)
    return float(0.5 * sum(abs(counts_a.get(k, 0) / ta - counts_b.get(k, 0) / tb) for k in buckets))


def _stratified_indices(records: list[dict[str, Any]], k: int, seed: int = 20261224) -> list[int]:
    n = len(records)
    if n <= k:
        return list(range(n))
    rng = random.Random(seed)
    by_reg: dict[str, list[int]] = {}
    for idx, r in enumerate(records):
        by_reg.setdefault(str(r.get("regime", "unknown")), []).append(idx)
    if len(by_reg) <= 1:
        idxs = list(range(n))
        rng.shuffle(idxs)
        return sorted(idxs[:k])

    # Equal allocation per regime when feasible (e.g. 36 -> 12 per regime for 3 regimes)
    reg_keys = sorted(by_reg.keys())
    for rk in reg_keys:
        rng.shuffle(by_reg[rk])
    base_q = k // len(reg_keys)
    picked: list[int] = []
    leftover: list[int] = []
    for rk in reg_keys:
        pool = by_reg[rk]
        take = min(base_q, len(pool))
        picked.extend(pool[:take])
        leftover.extend(pool[take:])
    if len(picked) < k and leftover:
        rng.shuffle(leftover)
        picked.extend(leftover[: (k - len(picked))])
    return sorted(picked[:k])


def _extract_exact_ast_calls(code: str) -> set[str]:
    found: set[str] = set()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return found
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                found.add(node.func.attr)
            elif isinstance(node.func, ast.Name):
                found.add(node.func.id)
    return found


def _worker_step_and_edit(task: dict[str, Any]) -> dict[str, Any]:
    code = task["code"]
    linear_params = task["linear_params"]
    timeout = float(task.get("timeout", 20.0))
    res = exec_cadquery_isolated(code, timeout=timeout, keep_shape=True)
    if not res.valid or res.shape is None:
        return {
            "sample_id": task["sample_id"],
            "step_ok": False,
            "step_err": f"exec_fail:{res.error}",
            "vol_err": 1.0,
            "area_err": 1.0,
            "faces_match": False,
            "edit_ok": False,
            "dead_param_rate": 1.0,
            "active_edit_rate": 0.0,
            "n_probed": 0,
            "n_passed": 0,
        }
    try:
        srt = step_roundtrip_check(res.shape)
    except Exception as exc:
        srt = {"ok": False, "error": f"{type(exc).__name__}:{exc}", "vol_err": 1.0, "area_err": 1.0, "faces_match": False}

    try:
        ed = test_parametric_editability(code, linear_params, n_probes=3, delta=0.08, timeout=15.0)
    except Exception as exc:
        ed = {"ok": False, "dead_param_rate": 1.0, "active_edit_rate": 0.0, "n_probed": 0, "n_passed": 0, "error": str(exc)}

    return {
        "sample_id": task["sample_id"],
        "step_ok": bool(srt.get("ok", False)),
        "step_err": srt.get("error"),
        "vol_err": float(srt.get("vol_err", 1.0)),
        "area_err": float(srt.get("area_err", 1.0)),
        "faces_match": bool(srt.get("faces_match", False)),
        "edit_ok": bool(ed.get("ok", False)),
        "dead_param_rate": float(ed.get("dead_param_rate", 1.0)),
        "active_edit_rate": float(ed.get("active_edit_rate", 0.0)),
        "n_probed": int(ed.get("n_probed", 0)),
        "n_passed": int(ed.get("n_passed", 0)),
    }


def _worker_noop(task: dict[str, Any]) -> dict[str, Any]:
    try:
        out = audit_cadquery_noop(task["code"], timeout=45.0, sandbox=True)
    except Exception as exc:
        out = {
            "status": f"exception:{type(exc).__name__}",
            "verdict": "error",
            "weighted_ineffective": None,
            "pass_official": False,
            "pass_strict": False,
            "n_operations": 0,
            "findings": [str(exc)[:200]],
        }
    out["sample_id"] = task["sample_id"]
    out["regime"] = task["regime"]
    return out


def _load_arm(arm_dir: Path) -> tuple[list[dict[str, Any]], np.ndarray, list[str], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with (arm_dir / "samples.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    vz = np.load(str(arm_dir / "voxels.npz"), allow_pickle=True)
    packed = np.asarray(vz["packed_grids"], dtype=np.uint8)
    sample_ids = [str(x) for x in vz["sample_ids"].tolist()]
    gen_stats_path = arm_dir / "gen_stats.json"
    gen_stats = json.loads(gen_stats_path.read_text(encoding="utf-8")) if gen_stats_path.is_file() else {}
    if len(records) != len(packed):
        raise ValueError(f"Mismatch samples.jsonl ({len(records)}) vs voxels.npz ({len(packed)})")
    return records, packed, sample_ids, gen_stats


def _build_desc_matrix(records: list[dict[str, Any]], desc_keys: list[str]) -> np.ndarray:
    mat = np.zeros((len(records), len(desc_keys)), dtype=np.float32)
    for i, r in enumerate(records):
        g = r.get("geo") or {}
        for j, k in enumerate(desc_keys):
            mat[i, j] = float(g.get(k, 0.0))
    return mat


def _build_deficit_report(
    arm_name: str,
    records: list[dict[str, Any]],
    eval_report: dict[str, Any],
    bench_profiles: dict[str, Any],
    bench_data: dict[str, np.ndarray],
    cross_ious: dict[str, np.ndarray],
) -> dict[str, Any]:
    # 1. Hard-80 8-tier deficits
    tier_geo = eval_report["hard80_coverage"]["geo_tier_counts"]
    tier_strict = eval_report["hard80_coverage"]["strict_tier_counts"]
    tier_deficits = []
    for t in HARD80_TIERS:
        sc = int(tier_strict.get(t, 0))
        gc = int(tier_geo.get(t, 0))
        target_strict = 10
        tier_deficits.append({
            "tier": t,
            "strict_hits": sc,
            "geo_hits": gc,
            "strict_gap_to_10": max(0, target_strict - sc),
            "geo_gap_to_10": max(0, target_strict - gc),
        })
    tier_deficits.sort(key=lambda d: (d["strict_hits"], d["geo_hits"], d["tier"]))

    # 2. Rare-op deficits vs grabcad_natural and grabcad_hard80
    gn_api = (bench_profiles["benchmarks"]["grabcad_natural"].get("api_doc_freq") or {})
    h80_api = (bench_profiles["benchmarks"]["grabcad_hard80"].get("api_doc_freq") or {})
    op_prev = eval_report["rare_ops_pct"]
    # Map exact method names to api_doc_freq group keys where grouped
    group_alias = {
        "cboreHole": "cbore/cskHole",
        "cskHole": "cbore/cskHole",
    }
    rare_deficits = []
    for op in RARE_OPS:
        synth_rate = float(op_prev.get(op, 0.0)) / 100.0
        gkey = group_alias.get(op, op)
        gn_rate = float(gn_api.get(gkey, 0.0))
        h80_rate = float(h80_api.get(gkey, 0.0))
        ref_rate = max(gn_rate, h80_rate)
        rare_deficits.append({
            "op": op,
            "synth_pct": round(100.0 * synth_rate, 2),
            "grabcad_natural_pct": round(100.0 * gn_rate, 2),
            "grabcad_hard80_pct": round(100.0 * h80_rate, 2),
            "gap_vs_max_real_pct": round(100.0 * (ref_rate - synth_rate), 2),
        })
    rare_deficits.sort(key=lambda d: (-d["gap_vs_max_real_pct"], d["synth_pct"]))

    # 3. Behavioral cell deficits vs grabcad_natural + grabcad_hard80
    synth_cells = Counter(tuple(str(x) for x in r["behavior_cell"]) for r in records)
    cell_deficits = []
    for bname in ("grabcad_natural", "grabcad_hard80"):
        bcells = bench_profiles["benchmarks"][bname].get("behavior_cell_counts") or {}
        for cell_str, bcount in bcells.items():
            # cell_str in benchmark_profiles may be "a|b|c|d|e" or list repr
            scount = 0
            for k, v in synth_cells.items():
                if "|".join(k) == cell_str or str(list(k)) == cell_str or str(k) == cell_str:
                    scount = v
                    break
            if int(bcount) >= 2 and scount < int(bcount):
                cell_deficits.append({
                    "benchmark": bname,
                    "cell": cell_str,
                    "real_count": int(bcount),
                    "synth_count": int(scount),
                    "gap": int(bcount) - int(scount),
                })
    cell_deficits.sort(key=lambda d: (-d["gap"], -d["real_count"], d["cell"]))

    # 4. Benchmark niche deficits (lowest bench_to_synth_nn_iou parts per benchmark)
    desc_keys = list(bench_data["desc_keys"])
    niche_deficits: dict[str, Any] = {}
    for bname in BENCH_NAMES:
        mat = cross_ious[bname]  # (N_bench, N_synth)
        nn = mat.max(axis=1)
        b_ids = [str(x) for x in bench_data[f"{bname}_ids"].tolist()]
        b_desc = bench_data[f"{bname}_desc"]
        order = np.argsort(nn)[:15]
        worst_parts = []
        for idx in order:
            d = {k: round(float(b_desc[idx, j]), 4) for j, k in enumerate(desc_keys)}
            worst_parts.append({
                "id": b_ids[idx],
                "nn_iou": round(float(nn[idx]), 4),
                "faces": int(d["faces"]),
                "min_ext": d["min_ext"],
                "solid_fill": d["solid_fill"],
                "h_dir": d["h_dir"],
                "n_stypes": int(d["n_stypes"]),
                "ff_faces": int(d["ff_faces"]),
                "torus_faces": int(d["torus_faces"]),
                "curved_ratio": d["curved_ratio"],
                "oblique_area": d["oblique_area"],
            })
        niche_deficits[bname] = {
            "mean_nn_iou": round(float(nn.mean()), 4),
            "recall_60": round(float((nn >= 0.60).mean()), 4),
            "recall_70": round(float((nn >= 0.70).mean()), 4),
            "recall_80": round(float((nn >= 0.80).mean()), 4),
            "worst_15_parts": worst_parts,
        }

    return {
        "arm": arm_name,
        "n_samples": len(records),
        "hard80_tier_deficits": tier_deficits,
        "rare_op_deficits": rare_deficits,
        "top_behavioral_cell_deficits": cell_deficits[:40],
        "benchmark_niche_deficits": niche_deficits,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified 3-arm evaluator.")
    parser.add_argument("--arm-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--deficit-out", default=None)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--n-step-edit", type=int, default=40)
    parser.add_argument("--n-noop", type=int, default=36)
    parser.add_argument("--skip-noop", action="store_true")
    parser.add_argument("--skip-step-edit", action="store_true")
    parser.add_argument("--seed", type=int, default=20261224)
    args = parser.parse_args()

    t0 = time.monotonic()
    arm_dir = Path(args.arm_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    deficit_path = Path(args.deficit_out) if args.deficit_out else (arm_dir / "deficit_report.json")

    records, packed, sample_ids, gen_stats = _load_arm(arm_dir)
    n = len(records)
    arm_name = str(gen_stats.get("arm") or arm_dir.name)
    print(f"Evaluating arm={arm_name} from {arm_dir} (N={n})", flush=True)

    bench_profiles = json.loads(DEFAULT_BENCH_PROFILES.read_text(encoding="utf-8"))
    bz = np.load(str(DEFAULT_BENCH_VOXELS), allow_pickle=True)
    desc_keys = [str(k) for k in bz["desc_keys"].tolist()]

    # ---------------- 1. Compliance ----------------
    r100_errs = np.array([float(r.get("r100_rel_err", 1.0)) for r in records], dtype=np.float64)
    datum_gaps = np.array([float(r.get("datum_gap", 1.0)) for r in records], dtype=np.float64)
    deco_clean = sum(1 for r in records if r.get("deco_label") == "no_evidence")

    compliance: dict[str, Any] = {
        "r100_rel_err": {
            "median": float(np.median(r100_errs)) if n else 0.0,
            "p95": float(np.quantile(r100_errs, 0.95)) if n else 0.0,
            "max": float(np.max(r100_errs)) if n else 0.0,
        },
        "datum_gap": {
            "median": float(np.median(datum_gaps)) if n else 0.0,
            "p95": float(np.quantile(datum_gaps, 0.95)) if n else 0.0,
            "max": float(np.max(datum_gaps)) if n else 0.0,
        },
        "deco_clean_count": deco_clean,
        "deco_clean_rate": float(deco_clean / max(n, 1)),
    }

    if not args.skip_step_edit:
        se_idxs = _stratified_indices(records, args.n_step_edit, seed=args.seed)
        se_tasks = [
            {
                "sample_id": records[i]["sample_id"],
                "code": records[i]["code"],
                "linear_params": records[i].get("linear_params", []),
                "timeout": 20.0,
            }
            for i in se_idxs
        ]
        se_results = []
        with ProcessPoolExecutor(max_workers=min(args.workers, 16)) as pool:
            futs = [pool.submit(_worker_step_and_edit, t) for t in se_tasks]
            for fut in as_completed(futs):
                se_results.append(fut.result())
        n_se = len(se_results)
        compliance["step_roundtrip"] = {
            "n_tested": n_se,
            "n_pass": sum(1 for x in se_results if x["step_ok"]),
            "pass_rate": float(sum(1 for x in se_results if x["step_ok"]) / max(n_se, 1)),
            "faces_match_rate": float(sum(1 for x in se_results if x["faces_match"]) / max(n_se, 1)),
            "vol_err_median": float(np.median([x["vol_err"] for x in se_results])) if n_se else 0.0,
            "vol_err_max": float(np.max([x["vol_err"] for x in se_results])) if n_se else 0.0,
            "area_err_median": float(np.median([x["area_err"] for x in se_results])) if n_se else 0.0,
            "area_err_max": float(np.max([x["area_err"] for x in se_results])) if n_se else 0.0,
        }
        compliance["editability"] = {
            "n_tested": n_se,
            "all_active_rate": float(sum(1 for x in se_results if x["edit_ok"]) / max(n_se, 1)),
            "dead_param_rate": float(np.mean([x["dead_param_rate"] for x in se_results])) if n_se else 1.0,
            "active_edit_rate": float(np.mean([x["active_edit_rate"] for x in se_results])) if n_se else 0.0,
            "total_probed": int(sum(x["n_probed"] for x in se_results)),
            "total_passed": int(sum(x["n_passed"] for x in se_results)),
        }
        print(
            f"  step_roundtrip pass={compliance['step_roundtrip']['pass_rate']:.3f}, "
            f"editability active={compliance['editability']['active_edit_rate']:.3f} "
            f"dead={compliance['editability']['dead_param_rate']:.3f}",
            flush=True,
        )

    if not args.skip_noop:
        noop_idxs = _stratified_indices(records, args.n_noop, seed=args.seed + 7)
        noop_tasks = [
            {
                "sample_id": records[i]["sample_id"],
                "regime": records[i].get("regime", "unknown"),
                "code": records[i]["code"],
            }
            for i in noop_idxs
        ]
        noop_results = []
        with ProcessPoolExecutor(max_workers=min(args.workers, 8)) as pool:
            futs = [pool.submit(_worker_noop, t) for t in noop_tasks]
            for fut in as_completed(futs):
                noop_results.append(fut.result())
        n_np = len(noop_results)
        w_scores = [x["weighted_ineffective"] for x in noop_results if x["weighted_ineffective"] is not None]
        compliance["cadquery_noop_sandbox"] = {
            "n_tested": n_np,
            "n_pass_official": sum(1 for x in noop_results if x["pass_official"]),
            "pass_official_rate": float(sum(1 for x in noop_results if x["pass_official"]) / max(n_np, 1)),
            "n_pass_strict": sum(1 for x in noop_results if x["pass_strict"]),
            "pass_strict_rate": float(sum(1 for x in noop_results if x["pass_strict"]) / max(n_np, 1)),
            "status_counts": dict(Counter(str(x["status"]) for x in noop_results)),
            "verdict_counts": dict(Counter(str(x["verdict"]) for x in noop_results)),
            "weighted_ineffective": _quantiles(w_scores) if w_scores else {},
            "samples": [
                {
                    "sample_id": x["sample_id"],
                    "regime": x["regime"],
                    "status": x["status"],
                    "verdict": x["verdict"],
                    "weighted_ineffective": x["weighted_ineffective"],
                }
                for x in sorted(noop_results, key=lambda r: r["sample_id"])
            ],
        }
        print(
            f"  cadquery_noop(bwrap) official={compliance['cadquery_noop_sandbox']['pass_official_rate']:.3f} "
            f"strict={compliance['cadquery_noop_sandbox']['pass_strict_rate']:.3f}",
            flush=True,
        )

    # ---------------- 2. Code Realism & Anti-Homogenization ----------------
    ast_hashes = [str((r.get("code_desc") or {}).get("canonical_ast_hash", "")) for r in records]
    uniq_ast = len({h for h in ast_hashes if h})
    op_sets = {frozenset((r.get("code_desc") or {}).get("ops", {}).keys()) for r in records}
    bigram_counts: Counter[str] = Counter()
    api_doc_hits: Counter[str] = Counter()
    api_call_totals: Counter[str] = Counter()
    reg_b_doc_hits: Counter[str] = Counter()
    reg_b_n = 0
    for r in records:
        cd = r.get("code_desc") or {}
        bigram_counts.update(cd.get("op_bigrams") or [])
        ops = cd.get("ops") or {}
        for g, c in ops.items():
            if c > 0:
                api_doc_hits[g] += 1
                api_call_totals[g] += int(c)
        if r.get("regime") == "regime_b_natural":
            reg_b_n += 1
            for g, c in ops.items():
                if c > 0:
                    reg_b_doc_hits[g] += 1

    synth_api_doc_freq = {g: float(c / max(n, 1)) for g, c in api_doc_hits.items()}
    reg_b_api_doc_freq = {g: float(c / max(reg_b_n, 1)) for g, c in reg_b_doc_hits.items()} if reg_b_n else {}
    gn_api_doc_freq = bench_profiles["benchmarks"]["grabcad_natural"].get("api_doc_freq") or {}
    gn_api_counts = bench_profiles["benchmarks"]["grabcad_natural"].get("api_call_counts") or {}
    stx_vals = [float((r.get("code_desc") or {}).get("syntax_tokens", 0)) for r in records]

    code_realism = {
        "uniq_ast_hashes": uniq_ast,
        "uniq_ast_ratio": float(uniq_ast / max(n, 1)),
        "uniq_op_sets": len(op_sets),
        "op_bigram_entropy": _shannon_entropy(bigram_counts),
        "has_def_rate": float(sum(1 for r in records if (r.get("code_desc") or {}).get("has_def")) / max(n, 1)),
        "has_for_rate": float(sum(1 for r in records if (r.get("code_desc") or {}).get("has_for")) / max(n, 1)),
        "has_comments_rate": float(sum(1 for r in records if (r.get("code_desc") or {}).get("has_comments")) / max(n, 1)),
        "has_sketch_rate": float(sum(1 for r in records if (r.get("code_desc") or {}).get("has_sketch")) / max(n, 1)),
        "has_build_part_rate": float(sum(1 for r in records if (r.get("code_desc") or {}).get("has_build_part")) / max(n, 1)),
        "has_rot_rate": float(sum(1 for r in records if (r.get("code_desc") or {}).get("has_rot")) / max(n, 1)),
        "syntax_tokens": _quantiles(stx_vals, qs=(0.10, 0.25, 0.50, 0.75, 0.90)),
        "api_cosine_vs_grabcad_natural": _cosine_dict(synth_api_doc_freq, gn_api_doc_freq),
        "api_cosine_vs_grabcad_natural_counts": _cosine_dict({k: float(v) for k, v in api_call_totals.items()}, {k: float(v) for k, v in gn_api_counts.items()}),
        "regime_b_api_cosine_vs_grabcad_natural": _cosine_dict(reg_b_api_doc_freq, gn_api_doc_freq) if reg_b_n else None,
        "api_doc_freq": {k: round(v, 5) for k, v in sorted(synth_api_doc_freq.items(), key=lambda kv: -kv[1])},
    }

    # ---------------- 3. 3D Geometric Anti-Homogenization ----------------
    print(f"  Computing all-pairs Oh48 IoU32 ({n}x{n})...", flush=True)
    t_iou = time.monotonic()
    iou_mat = compute_oh48_max_iou_matrix(packed, packed, chunk_a=32)
    iou_sym = 0.5 * (iou_mat + iou_mat.T)
    np.fill_diagonal(iou_sym, 1.0)
    nn_mat = iou_sym.copy()
    np.fill_diagonal(nn_mat, -1.0)
    nn_iou = nn_mat.max(axis=1) if n > 1 else np.zeros(n, dtype=np.float32)

    cell_counts = Counter(tuple(str(x) for x in r["behavior_cell"]) for r in records)
    desc_mat = _build_desc_matrix(records, desc_keys)
    vendi_desc = _compute_vendi_desc(desc_mat)
    vendi_iou = _vendi_from_kernel(iou_sym)
    print(f"  All-pairs Oh48 IoU32 done in {time.monotonic() - t_iou:.1f}s (nn_med={np.median(nn_iou):.3f}, vendi_desc={vendi_desc:.2f}, vendi_iou={vendi_iou:.2f})", flush=True)

    geo_diversity = {
        "nn_oh48_iou": {
            "median": float(np.median(nn_iou)) if n else 0.0,
            "mean": float(np.mean(nn_iou)) if n else 0.0,
            "p90": float(np.quantile(nn_iou, 0.90)) if n else 0.0,
            "p95": float(np.quantile(nn_iou, 0.95)) if n else 0.0,
            "max": float(np.max(nn_iou)) if n else 0.0,
        },
        "near_dup_rate_85": float((nn_iou >= 0.85).mean()) if n else 0.0,
        "near_dup_rate_90": float((nn_iou >= 0.90).mean()) if n else 0.0,
        "uniq_behavior_cells": len(cell_counts),
        "behavior_cell_entropy": _shannon_entropy(cell_counts),
        "vendi_desc": float(vendi_desc),
        "vendi_iou": float(vendi_iou),
    }

    # ---------------- 4. 3-Regime Coverage vs ALL 4 Real Benchmarks ----------------
    regime_indices: dict[str, np.ndarray] = {}
    for reg_name in sorted({str(r.get("regime", "")) for r in records}):
        regime_indices[reg_name] = np.array([i for i, r in enumerate(records) if r.get("regime") == reg_name], dtype=np.int64)

    synth_aspect_all = Counter(str((r.get("geo") or {}).get("aspect_bucket", "unknown")) for r in records)
    desc_col_idx = {k: i for i, k in enumerate(desc_keys)}

    benchmark_coverage: dict[str, Any] = {}
    cross_ious: dict[str, np.ndarray] = {}
    for bname in BENCH_NAMES:
        b_packed = np.asarray(bz[f"{bname}_packed"], dtype=np.uint8)
        b_desc = np.asarray(bz[f"{bname}_desc"], dtype=np.float32)
        print(f"  Computing cross Oh48 IoU32 {bname} ({len(b_packed)}x{n})...", flush=True)
        cross = compute_oh48_max_iou_matrix(b_packed, packed, chunk_a=32)
        cross_ious[bname] = cross
        b2s_nn = cross.max(axis=1)

        w1_all = {}
        w1_match = {}
        match_reg = BENCH_TO_REGIME[bname]
        match_idx = regime_indices.get(match_reg)
        for wk in WASSERSTEIN_KEYS:
            ci = desc_col_idx[wk]
            real_vals = b_desc[:, ci]
            synth_vals = desc_mat[:, ci]
            w1_all[wk] = float(wasserstein_distance(synth_vals, real_vals))
            if match_idx is not None and len(match_idx) > 0:
                w1_match[wk] = float(wasserstein_distance(desc_mat[match_idx, ci], real_vals))

        entry: dict[str, Any] = {
            "n_bench": int(len(b_packed)),
            "bench_to_synth_nn_iou": {
                "mean": float(b2s_nn.mean()),
                "median": float(np.median(b2s_nn)),
                "p10": float(np.quantile(b2s_nn, 0.10)),
                "p90": float(np.quantile(b2s_nn, 0.90)),
                "recall_60": float((b2s_nn >= 0.60).mean()),
                "recall_70": float((b2s_nn >= 0.70).mean()),
                "recall_80": float((b2s_nn >= 0.80).mean()),
            },
            "wasserstein_all": w1_all,
            "wasserstein_matching_regime": w1_match if w1_match else None,
            "matching_regime": match_reg,
            "matching_regime_n": int(len(match_idx)) if match_idx is not None else 0,
        }
        if bname == "grabcad_natural":
            s2b_max = cross.max(axis=0)
            entry["strict_leak_clones_95"] = int((s2b_max >= 0.95).sum())
            entry["synth_to_natural_max_iou_p95"] = float(np.quantile(s2b_max, 0.95))
            entry["synth_to_natural_max_iou_max"] = float(s2b_max.max())
            nat_asp = bench_profiles["benchmarks"]["grabcad_natural"]["aspect_counts"]
            entry["aspect_tvd"] = _aspect_tvd(synth_aspect_all, nat_asp)
            if match_idx is not None and len(match_idx) > 0:
                reg_b_asp = Counter(str((records[i].get("geo") or {}).get("aspect_bucket", "unknown")) for i in match_idx.tolist())
                entry["aspect_tvd_regime_b"] = _aspect_tvd(reg_b_asp, nat_asp)
        benchmark_coverage[bname] = entry

    # Hard-80 8-tier coverage
    strict_counts = {t: 0 for t in HARD80_TIERS}
    geo_counts = {t: 0 for t in HARD80_TIERS}
    any_strict = 0
    any_geo = 0
    for r in records:
        st = r.get("hard80_strict") or []
        gt = r.get("hard80_geo") or []
        if st:
            any_strict += 1
        if gt:
            any_geo += 1
        for t in st:
            if t in strict_counts:
                strict_counts[t] += 1
        for t in gt:
            if t in geo_counts:
                geo_counts[t] += 1

    hard80_coverage = {
        "strict_tier_counts": strict_counts,
        "geo_tier_counts": geo_counts,
        "strict_tiers_ge_5": sum(1 for v in strict_counts.values() if v >= 5),
        "strict_tiers_ge_10": sum(1 for v in strict_counts.values() if v >= 10),
        "geo_tiers_ge_5": sum(1 for v in geo_counts.values() if v >= 5),
        "geo_tiers_ge_10": sum(1 for v in geo_counts.values() if v >= 10),
        "any_strict_count": any_strict,
        "any_strict_rate": float(any_strict / max(n, 1)),
        "any_geo_count": any_geo,
        "any_geo_rate": float(any_geo / max(n, 1)),
    }

    # Rare/high-order op exact prevalence (%)
    rare_hits = Counter()
    for r in records:
        calls = _extract_exact_ast_calls(r["code"])
        for op in RARE_OPS:
            if op in calls:
                rare_hits[op] += 1
    rare_ops_pct = {op: round(100.0 * rare_hits[op] / max(n, 1), 3) for op in RARE_OPS}

    # Regime breakdown & base/feature usage
    regime_counts = dict(Counter(str(r.get("regime", "unknown")) for r in records))
    base_counts = dict(Counter(str(r.get("base_name", "unknown")) for r in records).most_common())
    feat_counts = Counter()
    for r in records:
        for fn in (r.get("feature_names") or []):
            feat_counts[fn] += 1

    report: dict[str, Any] = {
        "arm": arm_name,
        "arm_dir": str(arm_dir),
        "n_samples": n,
        "regime_counts": regime_counts,
        "aspect_counts": dict(synth_aspect_all),
        "gen_stats_summary": {
            "yield_rate": gen_stats.get("yield_rate"),
            "attempted_n": gen_stats.get("attempted_n"),
            "wall_time_s": gen_stats.get("wall_time_s"),
            "workers": gen_stats.get("workers"),
            "samples_per_sec_total": gen_stats.get("samples_per_sec_total"),
            "samples_per_sec_per_core": gen_stats.get("samples_per_sec_per_core"),
            "step_witness_stats": gen_stats.get("step_witness_stats"),
        },
        "compliance": compliance,
        "code_realism": code_realism,
        "geo_diversity": geo_diversity,
        "benchmark_coverage": benchmark_coverage,
        "hard80_coverage": hard80_coverage,
        "rare_ops_pct": rare_ops_pct,
        "base_counts": base_counts,
        "feature_counts": dict(feat_counts.most_common()),
        "eval_wall_time_s": float(time.monotonic() - t0),
    }

    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    deficit = _build_deficit_report(arm_name, records, report, bench_profiles, dict(bz), cross_ious)
    deficit_path.write_text(json.dumps(deficit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Saved evaluation to {out_path} and deficit report to {deficit_path} in {report['eval_wall_time_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
