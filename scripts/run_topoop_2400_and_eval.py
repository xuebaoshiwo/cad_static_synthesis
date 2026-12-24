#!/usr/bin/env python3
"""TopoOp-CAD full N=2,400 + N=600 five-arm benchmark runner and analyzer.

Steps:
  --step sample  : Sample N=2,400 deduplicated leak-free parts into runs/scale2400_topoop/
                   and write exact interleaved N=600 slice into runs/r2_topoop_600/.
  --step eval    : Run unmodified scripts/evaluate_arm.py on BOTH r2_topoop_600 and scale2400_topoop.
  --step analyze : Compute 100->2400 scaling curves, Prefix-Shortcut LCP (within-L1-body macro
                   mean + overall top-K NN LCP across all 5 arms), N=2400 4-benchmark Oh48
                   coverage + 18 rare ops + 8 Hard-80 tiers + 48-op utilization, exact 1M-sample
                   cost/throughput/storage projection vs StructGram-CAD, and save unified 5-arm
                   comparison to runs/scale2400_topoop/topoop_five_arm_comparison.json.

Never modifies /home/ubuntu/ericd/aicad_dataengine or existing baseline/structgram run directories.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

import numpy as np
from scipy.stats import wasserstein_distance

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from compobrep.descriptors import (  # noqa: E402
    HARD80_TIERS,
    _TemplateCanonicalizer,
)
from structgram.oracle import extract_canonical_modeling_stmts  # noqa: E402
from scale_baselines_2400 import (  # noqa: E402
    _compute_oh48_batched,
    _evaluate_arm_curves,
    _is_pure_const_assign,
)
from topoop.sampler import (  # noqa: E402
    DEFAULT_LIB_DIR,
    REGIME_ORDER,
    sample_topoop_corpus,
    write_arm_artifacts,
)

SHARED_ROOT = Path("/shared/ericd/compobrep_synth_20261224")
DATA_ROOT = SHARED_ROOT / "data"
RUNS_ROOT = SHARED_ROOT / "runs"
EVAL_SCRIPT = SHARED_ROOT / "scripts" / "evaluate_arm.py"
PYTHON_BIN = "/shared/envs/cadquery_sandbox/bin/python"

SCALE2400_DIR = RUNS_ROOT / "scale2400_topoop"
R2_600_DIR = RUNS_ROOT / "r2_topoop_600"
TOPOOP_MINING_REPORT = RUNS_ROOT / "topoop_v1" / "mining_report.json"

BENCH_VOXELS = DATA_ROOT / "benchmark_voxels.npz"
BENCH_PROFILES = DATA_ROOT / "benchmark_profiles.json"
CLONE_NPZ = DATA_ROOT / "bench1k_strict_clone_index.npz"
CLONE_JSON = DATA_ROOT / "bench1k_strict_clone_index.json"
BASELINES_CURVES = DATA_ROOT / "baselines_scale2400_curves.json"
STRUCTGRAM_CURVES = DATA_ROOT / "structgram_scale2400_curves.json"
PREV_FINAL_SUMMARY = DATA_ROOT / "final_comparison_summary.json"

BENCH_NAMES: tuple[str, ...] = ("deepcad", "fusion360", "grabcad_natural", "grabcad_hard80")
WASSERSTEIN_KEYS: tuple[str, ...] = ("faces", "min_ext", "solid_fill", "h_dir", "curved_ratio")
RARE_OPS: tuple[str, ...] = (
    "loft", "sweep", "shell", "revolve", "spline", "Plane",
    "intersect", "cboreHole", "cskHole", "slot2D", "fillet", "chamfer",
    "ellipse", "offset2D", "twistExtrude", "mirror", "polarArray", "rarray",
)


def _to_jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return str(obj)


def _load_arm(arm_dir: Path) -> tuple[list[dict[str, Any]], np.ndarray, list[str], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with (arm_dir / "samples.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    with np.load(str(arm_dir / "voxels.npz"), allow_pickle=True) as vz:
        packed = np.asarray(vz["packed_grids"], dtype=np.uint8)
        sample_ids = [str(x) for x in vz["sample_ids"].tolist()]
    gs_path = arm_dir / "gen_stats.json"
    gs = json.loads(gs_path.read_text(encoding="utf-8")) if gs_path.is_file() else {}
    if len(records) != len(packed) or len(records) != len(sample_ids):
        raise ValueError(
            f"{arm_dir}: mismatch jsonl={len(records)} packed={len(packed)} ids={len(sample_ids)}"
        )
    return records, packed, sample_ids, gs


def _check_arm_schema(out_dir: Path, expected_n: int) -> None:
    recs, packed, sids, _ = _load_arm(out_dir)
    assert len(recs) == expected_n, f"{out_dir}: expected {expected_n}, got {len(recs)}"
    assert packed.shape == (expected_n, 4096), f"{out_dir}: bad packed shape {packed.shape}"
    assert packed.dtype == np.uint8, f"{out_dir}: bad dtype {packed.dtype}"
    rec_ids = [str(r["sample_id"]) for r in recs]
    assert rec_ids == sids, f"{out_dir}: sample_id mismatch between jsonl and npz"
    assert len(set(rec_ids)) == expected_n, f"{out_dir}: duplicate sample_ids found"
    ast_hashes = [str((r.get("code_desc") or {}).get("canonical_ast_hash") or r.get("ast_hash") or "") for r in recs]
    assert len({h for h in ast_hashes if h}) == expected_n, f"{out_dir}: non-unique canonical ASTs!"


def _load_bench1k_index() -> tuple[np.ndarray, set[str]]:
    with np.load(str(CLONE_NPZ), allow_pickle=False) as cz:
        packed = np.asarray(cz["packed_grids"], dtype=np.uint8)
    meta = json.loads(CLONE_JSON.read_text(encoding="utf-8"))
    ast_hashes = {str(h) for h in (meta.get("canonical_ast_hashes") or []) if h}
    return packed, ast_hashes


# ---------------------------------------------------------------------------
# Step 1: Sample N=2,400 + Exact Interleaved N=600 Slice
# ---------------------------------------------------------------------------

def step_sample(args: argparse.Namespace) -> None:
    out_2400 = Path(args.out_2400)
    out_600 = Path(args.out_600)
    target_n = int(args.target_n)
    slice_n = min(int(args.slice_n), target_n)

    recs_2400, vox_2400, ids_2400, stats_2400 = sample_topoop_corpus(
        lib_dir=args.lib_dir,
        out_dir=out_2400,
        target_n=target_n,
        arm_name="scale2400_topoop",
        max_workers=int(args.max_workers),
        dedup_batch_size=int(args.dedup_batch_size),
        intra_iou_max=float(args.intra_iou_max),
        bench_iou_max=float(args.bench_iou_max),
        exact_pool_limit=int(args.exact_pool_limit),
        reweight_interval=int(args.reweight_interval),
        timeout_s=float(args.sample_timeout),
        max_total_attempts=int(args.max_total_attempts),
        seed=int(args.seed),
        bench_npz_path=CLONE_NPZ,
        bench_json_path=CLONE_JSON,
        run_lsh_benchmark=True,
        verbose=True,
    )
    _check_arm_schema(out_2400, len(recs_2400))

    # Build exact interleaved N=600 slice from prefix [:slice_n]
    recs_600: list[dict[str, Any]] = []
    vox_600: list[np.ndarray] = []
    ids_600: list[str] = []
    for idx in range(slice_n):
        rec = dict(recs_2400[idx])
        old_sid = str(rec["sample_id"])
        new_sid = old_sid.replace("scale2400_topoop_", "r2_topoop_600_", 1)
        rec["sample_id"] = new_sid
        rec["arm"] = "r2_topoop_600"
        recs_600.append(rec)
        vox_600.append(vox_2400[idx])
        ids_600.append(new_sid)

    frac = slice_n / max(len(recs_2400), 1)
    att_600 = int(round(stats_2400["attempted_n"] * frac))
    wall_600 = float(stats_2400["wall_time_s"] * frac)
    op_counts_600: Counter[str] = Counter()
    strict_600: Counter[str] = Counter()
    geo_600: Counter[str] = Counter()
    for r in recs_600:
        for oid in set(r.get("op_chain") or []):
            op_counts_600[oid] += 1
        for t in r.get("hard80_strict") or []:
            strict_600[t] += 1
        for t in r.get("hard80_geo") or []:
            geo_600[t] += 1

    all_lib_ops = list((stats_2400.get("operator_utilization") or {}).get("per_op_counts", {}).keys())
    used_600 = sorted(o for o in all_lib_ops if op_counts_600.get(o, 0) > 0)

    stats_600 = {
        "arm": "r2_topoop_600",
        "source_arm": "scale2400_topoop",
        "slice_rule": f"exact_first_{slice_n}_of_cyclically_interleaved_scale2400_topoop",
        "lib_dir": stats_2400["lib_dir"],
        "out_dir": str(out_600.resolve()),
        "target_n": slice_n,
        "accepted_n": len(recs_600),
        "attempted_n": att_600,
        "valid_rate": stats_2400["valid_rate"],
        "yield_rate": stats_2400["yield_rate"],
        "wall_time_s": round(wall_600, 2),
        "workers": stats_2400["workers"],
        "samples_per_sec_total": stats_2400["samples_per_sec_total"],
        "samples_per_sec_per_core": stats_2400["samples_per_sec_per_core"],
        "interleaving": stats_2400["interleaving"],
        "regime_counts": dict(Counter(str(r["regime"]) for r in recs_600)),
        "sub_regime_counts": dict(Counter(str(r["sub_regime"]) for r in recs_600)),
        "aspect_counts": dict(Counter(str((r.get("geo") or {}).get("aspect_bucket", "unknown")) for r in recs_600)),
        "hard80_strict_tier_counts": {t: int(strict_600.get(t, 0)) for t in HARD80_TIERS},
        "hard80_geo_tier_counts": {t: int(geo_600.get(t, 0)) for t in HARD80_TIERS},
        "uniq_ast_hashes": len({r["ast_hash"] for r in recs_600 if r.get("ast_hash")}),
        "operator_utilization": {
            "n_library_ops": len(all_lib_ops),
            "n_used_ops": len(used_600),
            "utilization_rate": round(float(len(used_600) / max(len(all_lib_ops), 1)), 4),
            "missing_ops": sorted(o for o in all_lib_ops if op_counts_600.get(o, 0) == 0),
            "per_op_counts": {o: int(op_counts_600.get(o, 0)) for o in all_lib_ops},
        },
    }
    write_arm_artifacts(out_600, recs_600, vox_600, ids_600, stats_600)
    _check_arm_schema(out_600, slice_n)

    # Verify exact regime proportions at every checkpoint
    print("[sample] Checkpoint regime proportion verification:", flush=True)
    for cp in (100, 300, 600, 1200, 2400):
        if cp <= len(recs_2400):
            rc = dict(Counter(str(r["regime"]) for r in recs_2400[:cp]))
            print(f"  N={cp:4d}: {rc}", flush=True)
    print(f"[sample] DONE scale2400={out_2400} (N={len(recs_2400)}) and r2_600={out_600} (N={len(recs_600)})", flush=True)


# ---------------------------------------------------------------------------
# Step 2: Run Unmodified scripts/evaluate_arm.py on Both Arms
# ---------------------------------------------------------------------------

def step_eval(args: argparse.Namespace) -> None:
    for arm_dir in (Path(args.out_600), Path(args.out_2400)):
        out_eval = arm_dir / "eval.json"
        out_def = arm_dir / "deficit_report.json"
        cmd = [
            PYTHON_BIN,
            str(EVAL_SCRIPT),
            "--arm-dir",
            str(arm_dir),
            "--out",
            str(out_eval),
            "--deficit-out",
            str(out_def),
            "--workers",
            str(min(int(args.max_workers), 16)),
            "--n-step-edit",
            "40",
            "--n-noop",
            "36",
            "--seed",
            "20261224",
        ]
        print(f"[eval] Running unmodified evaluate_arm.py on {arm_dir}...", flush=True)
        t0 = time.monotonic()
        subprocess.run(cmd, check=True)
        print(f"[eval] Finished {arm_dir} in {time.monotonic() - t0:.1f}s -> {out_eval}", flush=True)


# ---------------------------------------------------------------------------
# Step 3: Exact Scaling Curves, Prefix-Shortcut LCP (Within-L1 & Top-K NN),
#         4-Bench Coverage, 1M Projection & Unified 5-Arm Comparison JSON
# ---------------------------------------------------------------------------

def _extract_recursive_canon_stmts(code: str) -> list[str]:
    """Exact modeling statement sequence matching scale_baselines_2400 & run_structgram_2400_and_eval."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    canon_stmts: list[str] = []
    canonicalizer = _TemplateCanonicalizer()

    def _visit_body(body: list[ast.stmt]) -> None:
        for stmt in body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Pass)):
                continue
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue
            if _is_pure_const_assign(stmt):
                continue
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                _visit_body(stmt.body)
                continue
            if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.If, ast.With, ast.AsyncWith, ast.Try)):
                if isinstance(stmt, (ast.For, ast.AsyncFor)):
                    canon_stmts.append("FOR_LOOP")
                    _visit_body(stmt.body)
                    if stmt.orelse:
                        _visit_body(stmt.orelse)
                elif isinstance(stmt, ast.If):
                    canon_stmts.append("IF_BRANCH")
                    _visit_body(stmt.body)
                    if stmt.orelse:
                        _visit_body(stmt.orelse)
                elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                    canon_stmts.append("WITH_BLOCK")
                    _visit_body(stmt.body)
                elif isinstance(stmt, ast.While):
                    canon_stmts.append("WHILE_LOOP")
                    _visit_body(stmt.body)
                    if stmt.orelse:
                        _visit_body(stmt.orelse)
                elif isinstance(stmt, ast.Try):
                    _visit_body(stmt.body)
                    for h in stmt.handlers:
                        _visit_body(h.body)
                    _visit_body(stmt.orelse)
                    _visit_body(stmt.finalbody)
                continue
            cloned = copy.deepcopy(stmt)
            canon = canonicalizer.visit(cloned)
            if canon is None:
                continue
            ast.fix_missing_locations(canon)
            dumped = ast.dump(canon, include_attributes=False)
            canon_stmts.append(hashlib.blake2b(dumped.encode("utf-8"), digest_size=8).hexdigest())

    _visit_body(tree.body)
    return canon_stmts


def _intern_seqs(seqs: list[list[str]]) -> list[list[int]]:
    vocab: dict[str, int] = {}
    out: list[list[int]] = []
    for s in seqs:
        row: list[int] = []
        for tok in s:
            tid = vocab.get(tok)
            if tid is None:
                tid = len(vocab)
                vocab[tok] = tid
            row.append(tid)
        out.append(row)
    return out


def _pair_lcp_frac_stats(
    int_seqs: list[list[int]],
    indices: list[int] | None = None,
    max_pairs: int | None = None,
    seed: int = 20261224,
) -> dict[str, float]:
    idxs = list(range(len(int_seqs))) if indices is None else list(indices)
    n = len(idxs)
    if n < 2:
        return {"n_pairs": 0, "mean": 0.0, "median": 0.0, "p90": 0.0, "max": 0.0}
    total_possible = n * (n - 1) // 2
    vals: list[float] = []
    if max_pairs is None or total_possible <= max_pairs:
        for a_pos in range(n):
            sa = int_seqs[idxs[a_pos]]
            la = len(sa)
            for b_pos in range(a_pos + 1, n):
                sb = int_seqs[idxs[b_pos]]
                lim = la if la < len(sb) else len(sb)
                k = 0
                while k < lim and sa[k] == sb[k]:
                    k += 1
                vals.append(k / lim if lim > 0 else 0.0)
    else:
        rng = random.Random(seed)
        seen_pairs: set[tuple[int, int]] = set()
        while len(vals) < max_pairs:
            p = rng.randrange(n)
            q = rng.randrange(n)
            if p == q:
                continue
            if p > q:
                p, q = q, p
            if (p, q) in seen_pairs:
                continue
            seen_pairs.add((p, q))
            sa = int_seqs[idxs[p]]
            sb = int_seqs[idxs[q]]
            lim = min(len(sa), len(sb))
            k = 0
            while k < lim and sa[k] == sb[k]:
                k += 1
            vals.append(k / lim if lim > 0 else 0.0)
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n_pairs": int(len(vals)),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p90": float(np.quantile(arr, 0.90)),
        "max": float(arr.max()),
    }


def _exact_topk_nn_lcp(int_seqs: list[list[int]], ks: tuple[int, ...] = (1, 5, 10)) -> dict[str, float]:
    """Exact overall top-K nearest-neighbor LCP across the full corpus (grouped by first token)."""
    n = len(int_seqs)
    if n < 2:
        return {f"top{k}_mean": 0.0 for k in ks}
    by_first: dict[int, list[int]] = defaultdict(list)
    for idx, seq in enumerate(int_seqs):
        if seq:
            by_first[seq[0]].append(idx)

    max_k = max(ks)
    top_lists: list[list[float]] = [[] for _ in range(n)]
    for bucket in by_first.values():
        m = len(bucket)
        if m < 2:
            continue
        for a_pos in range(m):
            ia = bucket[a_pos]
            sa = int_seqs[ia]
            la = len(sa)
            for b_pos in range(a_pos + 1, m):
                ib = bucket[b_pos]
                sb = int_seqs[ib]
                lim = la if la < len(sb) else len(sb)
                k = 1
                while k < lim and sa[k] == sb[k]:
                    k += 1
                frac = k / lim
                top_lists[ia].append(frac)
                top_lists[ib].append(frac)

    out: dict[str, float] = {}
    per_k_vals: dict[int, list[float]] = {k: [] for k in ks}
    for i in range(n):
        row = top_lists[i]
        if row:
            row.sort(reverse=True)
        for k in ks:
            # Pad with 0.0 for non-matching-first-token neighbors
            if len(row) >= k:
                per_k_vals[k].append(float(sum(row[:k]) / k))
            else:
                per_k_vals[k].append(float(sum(row) / k))
    for k in ks:
        arr = np.asarray(per_k_vals[k], dtype=np.float64)
        out[f"top{k}_mean"] = float(arr.mean())
        out[f"top{k}_median"] = float(np.median(arr))
        out[f"top{k}_p90"] = float(np.quantile(arr, 0.90))
    return out


def _compute_arm_prefix_shortcut(arm_name: str, arm_dir: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    recs, _, _, _ = _load_arm(arm_dir)
    codes = [str(r["code"]) for r in recs]
    n = len(codes)

    rec_seqs = [_extract_recursive_canon_stmts(c) for c in codes]
    rec_int = _intern_seqs(rec_seqs)
    rec_3g_tot = 0
    rec_3g_uniq: set[tuple[int, int, int]] = set()
    for row in rec_int:
        if len(row) >= 3:
            rec_3g_tot += len(row) - 2
            for i in range(len(row) - 2):
                rec_3g_uniq.add((row[i], row[i + 1], row[i + 2]))

    by_family: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(recs):
        by_family[str(r.get("base_name", "unknown"))].append(i)

    fam_rec_means: list[float] = []
    fam_rec_weighted_sum = 0.0
    fam_rec_pairs = 0
    fam_details: dict[str, dict[str, Any]] = {}
    for fam, idxs in sorted(by_family.items()):
        if len(idxs) < 2:
            continue
        st = _pair_lcp_frac_stats(rec_int, idxs, max_pairs=5000, seed=20261224)
        fam_rec_means.append(st["mean"])
        fam_rec_weighted_sum += st["mean"] * st["n_pairs"]
        fam_rec_pairs += st["n_pairs"]
        fam_details[fam] = {"n": len(idxs), "lcp_mean": round(st["mean"], 4), "n_pairs": st["n_pairs"]}

    glob_rec = _pair_lcp_frac_stats(rec_int, None, max_pairs=100000 if n > 600 else None, seed=20261224)
    topk_rec = _exact_topk_nn_lcp(rec_int, ks=(1, 5, 10))

    ora_seqs = [extract_canonical_modeling_stmts(c) for c in codes]
    ora_int = _intern_seqs(ora_seqs)
    fam_ora_means: list[float] = []
    for fam, idxs in sorted(by_family.items()):
        if len(idxs) < 2:
            continue
        st = _pair_lcp_frac_stats(ora_int, idxs, max_pairs=5000, seed=20261224)
        fam_ora_means.append(st["mean"])
    glob_ora = _pair_lcp_frac_stats(ora_int, None, max_pairs=100000 if n > 600 else None, seed=20261224)
    topk_ora = _exact_topk_nn_lcp(ora_int, ks=(1, 5, 10))

    ast_hashes = [str((r.get("code_desc") or {}).get("canonical_ast_hash", "")) for r in recs]
    uniq_ast = len({h for h in ast_hashes if h})

    print(
        f"  [lcp:{arm_name}] N={n} fams={len(by_family)} "
        f"within_fam={np.mean(fam_rec_means) if fam_rec_means else 0.0:.4f} "
        f"glob={glob_rec['mean']:.4f} top1_nn={topk_rec['top1_mean']:.4f} "
        f"top5_nn={topk_rec['top5_mean']:.4f} 3g_uniq={len(rec_3g_uniq)/max(rec_3g_tot,1):.4f} "
        f"({time.monotonic()-t0:.1f}s)",
        flush=True,
    )
    return {
        "arm": arm_name,
        "n": n,
        "n_families": len(by_family),
        "n_families_ge_2": len(fam_rec_means),
        "uniq_ast_hashes": uniq_ast,
        "uniq_ast_ratio": float(uniq_ast / max(n, 1)),
        "stmt_3gram_uniq": int(len(rec_3g_uniq)),
        "stmt_3gram_total": int(rec_3g_tot),
        "stmt_3gram_uniq_ratio": float(len(rec_3g_uniq) / max(rec_3g_tot, 1)),
        "recursive_lcp_within_family_macro_mean": float(np.mean(fam_rec_means)) if fam_rec_means else 0.0,
        "recursive_lcp_within_family_pair_weighted_mean": float(fam_rec_weighted_sum / max(fam_rec_pairs, 1)),
        "recursive_lcp_global": glob_rec,
        "recursive_lcp_topk_nn": topk_rec,
        "oracle_toplevel_lcp_within_family_macro_mean": float(np.mean(fam_ora_means)) if fam_ora_means else 0.0,
        "oracle_toplevel_lcp_global": glob_ora,
        "oracle_toplevel_lcp_topk_nn": topk_ora,
        "mean_rec_stmts_per_sample": float(np.mean([len(s) for s in rec_seqs])) if rec_seqs else 0.0,
        "mean_ora_stmts_per_sample": float(np.mean([len(s) for s in ora_seqs])) if ora_seqs else 0.0,
        "per_family_recursive_lcp": dict(sorted(fam_details.items(), key=lambda kv: -kv[1]["lcp_mean"])),
    }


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


def _cosine_dict(a: dict[str, float], b: dict[str, float]) -> float:
    keys = sorted(set(a.keys()) | set(b.keys()))
    if not keys:
        return 0.0
    va = np.array([float(a.get(k, 0.0)) for k in keys], dtype=np.float64)
    vb = np.array([float(b.get(k, 0.0)) for k in keys], dtype=np.float64)
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    return float(np.dot(va, vb) / (na * nb)) if na > 1e-12 and nb > 1e-12 else 0.0


def _aspect_tvd(counts_a: Counter[str], counts_b: dict[str, int]) -> float:
    buckets = ("thin", "medium", "blocky")
    ta = max(sum(counts_a.get(k, 0) for k in buckets), 1)
    tb = max(sum(counts_b.get(k, 0) for k in buckets), 1)
    return float(0.5 * sum(abs(counts_a.get(k, 0) / ta - counts_b.get(k, 0) / tb) for k in buckets))


def _compute_4bench_coverage_readonly(
    arm_name: str,
    arm_dir: Path,
    bz_data: dict[str, np.ndarray],
    desc_keys: list[str],
    bench_profiles: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.monotonic()
    recs, packed, _, gs = _load_arm(arm_dir)
    n = len(recs)

    desc_mat = np.zeros((n, len(desc_keys)), dtype=np.float32)
    for i, r in enumerate(recs):
        g = r.get("geo") or {}
        for j, k in enumerate(desc_keys):
            desc_mat[i, j] = float(g.get(k, 0.0))
    desc_col_idx = {k: i for i, k in enumerate(desc_keys)}
    synth_aspect = Counter(str((r.get("geo") or {}).get("aspect_bucket", "unknown")) for r in recs)

    bench_cov: dict[str, Any] = {}
    for bname in BENCH_NAMES:
        b_packed = bz_data[f"{bname}_packed"]
        b_desc = bz_data[f"{bname}_desc"]
        cross = _compute_oh48_batched(b_packed, packed, chunk_a=64, label=f"{arm_name}:{bname}")
        b2s_nn = cross.max(axis=1)
        w1_all = {
            wk: float(wasserstein_distance(desc_mat[:, desc_col_idx[wk]], b_desc[:, desc_col_idx[wk]]))
            for wk in WASSERSTEIN_KEYS
        }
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
        }
        if bname == "grabcad_natural":
            s2b_max = cross.max(axis=0)
            entry["strict_leak_clones_95"] = int((s2b_max >= 0.95).sum())
            entry["synth_to_natural_max_iou_p95"] = float(np.quantile(s2b_max, 0.95))
            entry["synth_to_natural_max_iou_max"] = float(s2b_max.max())
            nat_asp = bench_profiles["benchmarks"]["grabcad_natural"]["aspect_counts"]
            entry["aspect_tvd"] = _aspect_tvd(synth_aspect, nat_asp)
        bench_cov[bname] = entry

    strict_counts = {t: 0 for t in HARD80_TIERS}
    geo_counts = {t: 0 for t in HARD80_TIERS}
    any_strict = 0
    any_geo = 0
    api_doc_hits: Counter[str] = Counter()
    rare_hits: Counter[str] = Counter()
    for r in recs:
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
        ops = (r.get("code_desc") or {}).get("ops") or {}
        for g, c in ops.items():
            if c > 0:
                api_doc_hits[g] += 1
        calls = _extract_exact_ast_calls(r["code"])
        for op in RARE_OPS:
            if op in calls:
                rare_hits[op] += 1

    synth_api = {g: float(c / max(n, 1)) for g, c in api_doc_hits.items()}
    gn_api = bench_profiles["benchmarks"]["grabcad_natural"].get("api_doc_freq") or {}

    print(
        f"  [bench2400:{arm_name}] deepcad_r60={bench_cov['deepcad']['bench_to_synth_nn_iou']['recall_60']:.3f} "
        f"f360_r60={bench_cov['fusion360']['bench_to_synth_nn_iou']['recall_60']:.3f} "
        f"nat_r60={bench_cov['grabcad_natural']['bench_to_synth_nn_iou']['recall_60']:.3f} "
        f"h80_r60={bench_cov['grabcad_hard80']['bench_to_synth_nn_iou']['recall_60']:.3f} "
        f"strict_ge10={sum(1 for v in strict_counts.values() if v >= 10)}/8 "
        f"geo_ge10={sum(1 for v in geo_counts.values() if v >= 10)}/8 ({time.monotonic()-t0:.1f}s)",
        flush=True,
    )
    return {
        "arm": arm_name,
        "n_samples": n,
        "aspect_counts": dict(synth_aspect),
        "api_cosine_vs_grabcad_natural": _cosine_dict(synth_api, gn_api),
        "benchmark_coverage": bench_cov,
        "hard80_coverage": {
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
        },
        "rare_ops_pct": {op: round(100.0 * rare_hits[op] / max(n, 1), 3) for op in RARE_OPS},
        "rare_ops_counts": {op: int(rare_hits[op]) for op in RARE_OPS},
        "operator_utilization": gs.get("operator_utilization"),
    }


def _extract_table_a_col(ev: dict[str, Any], lcp: dict[str, Any]) -> dict[str, Any]:
    gs = ev.get("gen_stats_summary") or {}
    co = ev.get("compliance") or {}
    np_s = co.get("cadquery_noop_sandbox") or {}
    ed = co.get("editability") or {}
    sr = co.get("step_roundtrip") or {}
    cr = ev.get("code_realism") or {}
    gd = ev.get("geo_diversity") or {}
    bc = ev.get("benchmark_coverage") or {}
    hc = ev.get("hard80_coverage") or {}

    def _bc(bn: str, key: str) -> Any:
        return ((bc.get(bn) or {}).get("bench_to_synth_nn_iou") or {}).get(key)

    return {
        "n_samples": ev.get("n_samples"),
        "attempted_n": gs.get("attempted_n"),
        "yield_rate": gs.get("yield_rate"),
        "wall_time_s": gs.get("wall_time_s"),
        "workers": gs.get("workers"),
        "samples_per_sec_total": gs.get("samples_per_sec_total"),
        "samples_per_sec_per_core": gs.get("samples_per_sec_per_core"),
        "r100_rel_err_med": (co.get("r100_rel_err") or {}).get("median"),
        "r100_rel_err_max": (co.get("r100_rel_err") or {}).get("max"),
        "datum_gap_max": (co.get("datum_gap") or {}).get("max"),
        "deco_clean_rate": co.get("deco_clean_rate"),
        "step_roundtrip_pass_rate": sr.get("pass_rate"),
        "noop_official_pass_rate": np_s.get("pass_official_rate"),
        "noop_strict_pass_rate": np_s.get("pass_strict_rate"),
        "noop_mean_ineff": (np_s.get("weighted_ineffective") or {}).get("mean"),
        "noop_max_ineff": (np_s.get("weighted_ineffective") or {}).get("max"),
        "noop_timeouts": (np_s.get("status_counts") or {}).get("timeout", 0),
        "active_edit_rate": ed.get("active_edit_rate"),
        "all_active_rate": ed.get("all_active_rate"),
        "dead_param_rate": ed.get("dead_param_rate"),
        "uniq_ast_hashes": cr.get("uniq_ast_hashes"),
        "uniq_ast_ratio": cr.get("uniq_ast_ratio"),
        "stmt_3gram_uniq_ratio": lcp.get("stmt_3gram_uniq_ratio"),
        "recursive_lcp_within_family_macro_mean": lcp.get("recursive_lcp_within_family_macro_mean"),
        "recursive_lcp_global_mean": (lcp.get("recursive_lcp_global") or {}).get("mean"),
        "recursive_lcp_top1_nn_mean": (lcp.get("recursive_lcp_topk_nn") or {}).get("top1_mean"),
        "recursive_lcp_top5_nn_mean": (lcp.get("recursive_lcp_topk_nn") or {}).get("top5_mean"),
        "recursive_lcp_top10_nn_mean": (lcp.get("recursive_lcp_topk_nn") or {}).get("top10_mean"),
        "oracle_toplevel_lcp_within_family_macro_mean": lcp.get("oracle_toplevel_lcp_within_family_macro_mean"),
        "uniq_op_sets": cr.get("uniq_op_sets"),
        "op_bigram_entropy": cr.get("op_bigram_entropy"),
        "uniq_behavior_cells": gd.get("uniq_behavior_cells"),
        "behavior_cell_entropy": gd.get("behavior_cell_entropy"),
        "vendi_desc": gd.get("vendi_desc"),
        "vendi_iou": gd.get("vendi_iou"),
        "nn_iou32_med": (gd.get("nn_oh48_iou") or {}).get("median"),
        "nn_iou32_p90": (gd.get("nn_oh48_iou") or {}).get("p90"),
        "near_dup_rate_85": gd.get("near_dup_rate_85"),
        "near_dup_rate_90": gd.get("near_dup_rate_90"),
        "api_cosine_vs_grabcad_natural": cr.get("api_cosine_vs_grabcad_natural"),
        "has_def_rate": cr.get("has_def_rate"),
        "has_for_rate": cr.get("has_for_rate"),
        "syntax_tokens_p50": (cr.get("syntax_tokens") or {}).get("p50"),
        "aspect_counts": ev.get("aspect_counts"),
        "deepcad_b2s_nn_mean": _bc("deepcad", "mean"),
        "deepcad_b2s_nn_med": _bc("deepcad", "median"),
        "deepcad_recall_60": _bc("deepcad", "recall_60"),
        "deepcad_recall_70": _bc("deepcad", "recall_70"),
        "deepcad_recall_80": _bc("deepcad", "recall_80"),
        "fusion360_b2s_nn_mean": _bc("fusion360", "mean"),
        "fusion360_b2s_nn_med": _bc("fusion360", "median"),
        "fusion360_recall_60": _bc("fusion360", "recall_60"),
        "fusion360_recall_70": _bc("fusion360", "recall_70"),
        "fusion360_recall_80": _bc("fusion360", "recall_80"),
        "grabcad_natural_b2s_nn_mean": _bc("grabcad_natural", "mean"),
        "grabcad_natural_b2s_nn_med": _bc("grabcad_natural", "median"),
        "grabcad_natural_recall_60": _bc("grabcad_natural", "recall_60"),
        "grabcad_natural_recall_70": _bc("grabcad_natural", "recall_70"),
        "grabcad_natural_recall_80": _bc("grabcad_natural", "recall_80"),
        "grabcad_natural_aspect_tvd": (bc.get("grabcad_natural") or {}).get("aspect_tvd"),
        "grabcad_natural_strict_leak_clones_95": (bc.get("grabcad_natural") or {}).get("strict_leak_clones_95"),
        "grabcad_natural_synth_to_nat_max_iou_p95": (bc.get("grabcad_natural") or {}).get("synth_to_natural_max_iou_p95"),
        "grabcad_natural_synth_to_nat_max_iou_max": (bc.get("grabcad_natural") or {}).get("synth_to_natural_max_iou_max"),
        "grabcad_hard80_b2s_nn_mean": _bc("grabcad_hard80", "mean"),
        "grabcad_hard80_b2s_nn_med": _bc("grabcad_hard80", "median"),
        "grabcad_hard80_recall_60": _bc("grabcad_hard80", "recall_60"),
        "grabcad_hard80_recall_70": _bc("grabcad_hard80", "recall_70"),
        "grabcad_hard80_recall_80": _bc("grabcad_hard80", "recall_80"),
        "hard80_strict_tiers_ge_5": hc.get("strict_tiers_ge_5"),
        "hard80_strict_tiers_ge_10": hc.get("strict_tiers_ge_10"),
        "hard80_geo_tiers_ge_5": hc.get("geo_tiers_ge_5"),
        "hard80_geo_tiers_ge_10": hc.get("geo_tiers_ge_10"),
        "hard80_any_strict_count": hc.get("any_strict_count"),
        "hard80_any_strict_rate": hc.get("any_strict_rate"),
        "hard80_any_geo_count": hc.get("any_geo_count"),
        "hard80_any_geo_rate": hc.get("any_geo_rate"),
        "hard80_strict_tier_counts": hc.get("strict_tier_counts"),
        "hard80_geo_tier_counts": hc.get("geo_tier_counts"),
        "rare_ops_pct": ev.get("rare_ops_pct"),
    }


def step_analyze(args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    out_2400 = Path(args.out_2400)
    out_600 = Path(args.out_600)
    checkpoints = [100, 300, 600, 1200, 2400]

    bench_profiles = json.loads(BENCH_PROFILES.read_text(encoding="utf-8"))
    with np.load(str(BENCH_VOXELS), allow_pickle=True) as bz:
        desc_keys = [str(k) for k in bz["desc_keys"].tolist()]
        bz_data = {k: np.asarray(bz[k]) for k in bz.files}
    bench1k_packed, bench1k_ast = _load_bench1k_index()

    # 1. Exact 100->2400 scaling curve for TopoOp-CAD
    print("[analyze] 1/5 Computing TopoOp-CAD 100->2400 scaling curves...", flush=True)
    topoop_curve = _evaluate_arm_curves(
        "scale2400_topoop", out_2400, checkpoints, desc_keys, bench1k_packed, bench1k_ast
    )
    curves_out_path = out_2400 / "topoop_scale2400_curves.json"
    curves_out_path.write_text(
        json.dumps(
            _to_jsonable({
                "checkpoints": checkpoints,
                "bench1k_clone_index": {
                    "npz": str(CLONE_NPZ),
                    "json": str(CLONE_JSON),
                    "n_bench_grids": int(len(bench1k_packed)),
                    "n_bench_ast_hashes": int(len(bench1k_ast)),
                },
                "arms": {"scale2400_topoop": topoop_curve},
            }),
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    # 2. Prefix-Shortcut LCP (within-family macro mean + exact top-K NN LCP across ALL arms!)
    print("[analyze] 2/5 Computing Prefix-Shortcut LCP (within-L1 & top-K NN) across all 5 arms...", flush=True)
    lcp_600_arms: dict[str, Any] = {}
    for arm_name, adir in [
        ("r1_idiom_v2", RUNS_ROOT / "r1_idiom_v2"),
        ("r1_monolithic", RUNS_ROOT / "r1_monolithic"),
        ("r1_compobrep", RUNS_ROOT / "r1_compobrep"),
        ("r2_structgram_600", RUNS_ROOT / "r2_structgram_600"),
        ("r2_topoop_600", out_600),
    ]:
        lcp_600_arms[arm_name] = _compute_arm_prefix_shortcut(arm_name, adir)

    lcp_2400_arms: dict[str, Any] = {}
    for arm_name, adir in [
        ("scale2400_idiom_v2", RUNS_ROOT / "scale2400_idiom_v2"),
        ("scale2400_monolithic", RUNS_ROOT / "scale2400_monolithic"),
        ("scale2400_structgram", RUNS_ROOT / "scale2400_structgram"),
        ("scale2400_topoop", out_2400),
    ]:
        lcp_2400_arms[arm_name] = _compute_arm_prefix_shortcut(arm_name, adir)

    # 3. N=2400 4-benchmark Oh48 coverage + 18 rare ops + 8 Hard-80 tiers + op utilization
    print("[analyze] 3/5 Computing N=2400 4-benchmark coverage for TopoOp-CAD...", flush=True)
    prev_summary = json.loads(PREV_FINAL_SUMMARY.read_text(encoding="utf-8"))
    baselines_curves = json.loads(BASELINES_CURVES.read_text(encoding="utf-8"))
    structgram_curves = json.loads(STRUCTGRAM_CURVES.read_text(encoding="utf-8"))

    bench_2400 = dict(prev_summary["table_b_scale2400"]["benchmark_coverage_n2400"])
    bench_2400["scale2400_topoop"] = _compute_4bench_coverage_readonly(
        "scale2400_topoop", out_2400, bz_data, desc_keys, bench_profiles
    )

    # 4. Build 5-arm Table A (N=600) and 4-arm Table B (N=2400)
    print("[analyze] 4/5 Assembling 5-arm N=600 and 4-arm N=2400 tables...", flush=True)
    table_a_arms: dict[str, Any] = {}
    for arm_name, adir in [
        ("r1_idiom_v2", RUNS_ROOT / "r1_idiom_v2"),
        ("r1_monolithic", RUNS_ROOT / "r1_monolithic"),
        ("r1_compobrep", RUNS_ROOT / "r1_compobrep"),
        ("r2_structgram_600", RUNS_ROOT / "r2_structgram_600"),
        ("r2_topoop_600", out_600),
    ]:
        ev = json.loads((adir / "eval.json").read_text(encoding="utf-8"))
        table_a_arms[arm_name] = _extract_table_a_col(ev, lcp_600_arms[arm_name])

    topoop_2400_eval = json.loads((out_2400 / "eval.json").read_text(encoding="utf-8"))
    topoop_2400_col = _extract_table_a_col(topoop_2400_eval, lcp_2400_arms["scale2400_topoop"])

    # 5. Exact 1,000,000-sample projection (TopoOp-CAD vs StructGram-CAD vs Baselines)
    print("[analyze] 5/5 Computing exact 1,000,000-sample extrapolation (TopoOp-CAD vs StructGram-CAD)...", flush=True)
    topoop_mining = json.loads(TOPOOP_MINING_REPORT.read_text(encoding="utf-8"))
    topoop_gs = json.loads((out_2400 / "gen_stats.json").read_text(encoding="utf-8"))
    sg_table_d = prev_summary["table_d_10k_to_1m_extrapolation"]

    lib_dir = Path(args.lib_dir)
    lib_bytes = sum(p.stat().st_size for p in lib_dir.rglob("*.py") if not p.name.startswith("_"))
    topoop_samples_bytes = (out_2400 / "samples.jsonl").stat().st_size
    topoop_vox_bytes = (out_2400 / "voxels.npz").stat().st_size

    n_ops = int(topoop_mining["library_counts"]["total"])
    llm_u = topoop_mining["llm_usage"]
    n_llm_calls = int(llm_u["n_calls"])
    in_tok = int(llm_u["input_tokens"])
    out_tok = int(llm_u["output_tokens"])
    reas_tok = int(llm_u["reasoning_tokens"])
    calls_per_op = n_llm_calls / max(n_ops, 1)

    topoop_sps_total = float(topoop_gs["samples_per_sec_total"])
    topoop_sps_core = float(topoop_gs["samples_per_sec_per_core"])
    n_samp_target = 1_000_000
    topoop_cpu_core_hrs_1m = n_samp_target / max(topoop_sps_core, 1e-9) / 3600.0

    sg_llm_1m = sg_table_d["extrapolated_10k_grammars_to_1m_samples"]["llm_mining_cost_10k_grammars"]
    sg_cpu_1m = sg_table_d["extrapolated_10k_grammars_to_1m_samples"]["cpu_sampling_1m_samples"]
    sg_stor_1m = sg_table_d["extrapolated_10k_grammars_to_1m_samples"]["storage_1m_samples"]

    # Combinatorial capacity of the 48-operator library (conservative lower bound):
    # 10 L0 profiles x 12 L1 bodies (some consume 2 L0s -> >100 L0xL1 pairs)
    # x sum_{k=1..4} P(18, k) ordered L2 chains x 5 L3 choices >> 10^8 unique AST topologies!
    comb_l2_chains_1_to_4 = sum(math.perm(18, k) for k in (1, 2, 3, 4))  # 78,642
    comb_l0_l1_bases = (5 * 10) + (2 * 10 * 9) + (1 * 10 * 4) + 4  # 274 distinct (L0*, L1) base topologies
    comb_ast_upper_order = comb_l0_l1_bases * comb_l2_chains_1_to_4 * 5  # ~1.08e8 before port multiplicity!

    # Expanded 200-operator library scenario (4.17x broader industrial vocabulary)
    exp_ops = 200
    exp_scale = exp_ops / max(n_ops, 1)

    table_d_1m = {
        "measured_topoop_mining_48_ops": {
            "n_ops_verified": n_ops,
            "counts_by_layer": topoop_mining["library_counts"],
            "n_llm_calls": n_llm_calls,
            "n_llm_errors": int(llm_u.get("n_errors", 0)),
            "calls_per_verified_op": round(calls_per_op, 3),
            "input_tokens_total": in_tok,
            "output_tokens_total": out_tok,
            "reasoning_tokens_total": reas_tok,
            "total_llm_latency_s": round(float(llm_u.get("total_latency_s", 0.0)), 2),
            "library_files_bytes_total": int(lib_bytes),
            "library_files_kb_total": round(lib_bytes / 1024.0, 2),
            "combinatorial_ast_capacity_lower_bound": int(comb_ast_upper_order),
        },
        "measured_topoop_sampling_2400": {
            "accepted_n": topoop_gs["accepted_n"],
            "attempted_n": topoop_gs["attempted_n"],
            "valid_n": topoop_gs["valid_n"],
            "valid_rate": topoop_gs["valid_rate"],
            "yield_rate": topoop_gs["yield_rate"],
            "wall_time_s": topoop_gs["wall_time_s"],
            "workers": topoop_gs["workers"],
            "sps_total": topoop_sps_total,
            "sps_per_core": topoop_sps_core,
            "samples_jsonl_mb": round(topoop_samples_bytes / (1024 ** 2), 2),
            "voxels_npz_mb": round(topoop_vox_bytes / (1024 ** 2), 2),
            "bytes_per_sample_jsonl": round(topoop_samples_bytes / max(topoop_gs["accepted_n"], 1), 1),
            "bytes_per_sample_vox_npz": round(topoop_vox_bytes / max(topoop_gs["accepted_n"], 1), 1),
            "lsh_dedup_benchmark": topoop_gs.get("lsh_benchmark"),
        },
        "projection_1m_samples_comparison": {
            "target_samples": n_samp_target,
            "topoop_48ops_fixed_library": {
                "n_ops": n_ops,
                "total_llm_calls": n_llm_calls,
                "llm_calls_per_sample": round(n_llm_calls / n_samp_target, 7),
                "llm_call_reduction_vs_structgram_10k": round(sg_llm_1m["total_llm_calls"] / max(n_llm_calls, 1), 1),
                "llm_call_reduction_vs_naive_1m": round(n_samp_target / max(n_llm_calls, 1), 1),
                "input_tokens_millions": round(in_tok / 1e6, 4),
                "output_tokens_millions": round(out_tok / 1e6, 4),
                "reasoning_tokens_millions": round(reas_tok / 1e6, 4),
                "output_token_reduction_vs_structgram_10k": round(
                    (sg_llm_1m["output_tokens_millions"] * 1e6) / max(out_tok, 1), 1
                ),
                "cpu_core_hours": round(topoop_cpu_core_hrs_1m, 1),
                "wall_hours_192cores": round(topoop_cpu_core_hrs_1m / 192.0, 2),
                "wall_hours_768cores": round(topoop_cpu_core_hrs_1m / 768.0, 2),
                "library_storage_mb": round(lib_bytes / (1024 ** 2), 3),
                "samples_jsonl_gb": round((topoop_samples_bytes / max(topoop_gs["accepted_n"], 1)) * n_samp_target / (1024 ** 3), 2),
                "voxels_npz_mb": round((topoop_vox_bytes / max(topoop_gs["accepted_n"], 1)) * n_samp_target / (1024 ** 2), 1),
            },
            "topoop_200ops_expanded_library": {
                "n_ops": exp_ops,
                "total_llm_calls": int(round(n_llm_calls * exp_scale)),
                "llm_calls_per_sample": round((n_llm_calls * exp_scale) / n_samp_target, 6),
                "llm_call_reduction_vs_structgram_10k": round(
                    sg_llm_1m["total_llm_calls"] / max(n_llm_calls * exp_scale, 1.0), 1
                ),
                "input_tokens_millions": round((in_tok * exp_scale) / 1e6, 3),
                "output_tokens_millions": round((out_tok * exp_scale) / 1e6, 3),
                "reasoning_tokens_millions": round((reas_tok * exp_scale) / 1e6, 3),
                "output_token_reduction_vs_structgram_10k": round(
                    (sg_llm_1m["output_tokens_millions"] * 1e6) / max(out_tok * exp_scale, 1.0), 1
                ),
                "cpu_core_hours": round(topoop_cpu_core_hrs_1m, 1),
                "wall_hours_192cores": round(topoop_cpu_core_hrs_1m / 192.0, 2),
                "wall_hours_768cores": round(topoop_cpu_core_hrs_1m / 768.0, 2),
                "library_storage_mb": round((lib_bytes * exp_scale) / (1024 ** 2), 2),
                "samples_jsonl_gb": round((topoop_samples_bytes / max(topoop_gs["accepted_n"], 1)) * n_samp_target / (1024 ** 3), 2),
                "voxels_npz_mb": round((topoop_vox_bytes / max(topoop_gs["accepted_n"], 1)) * n_samp_target / (1024 ** 2), 1),
            },
            "structgram_10k_grammars_ref": {
                "llm_mining_cost_10k_grammars": sg_llm_1m,
                "cpu_sampling_1m_samples": sg_cpu_1m,
                "storage_1m_samples": sg_stor_1m,
            },
        },
    }

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "table_a_5arm_n600": {
            "arms_order": [
                "r1_idiom_v2",
                "r1_monolithic",
                "r1_compobrep",
                "r2_structgram_600",
                "r2_topoop_600",
            ],
            "arms": table_a_arms,
        },
        "table_b_4arm_scale2400": {
            "arms_order": [
                "scale2400_idiom_v2",
                "scale2400_monolithic",
                "scale2400_structgram",
                "scale2400_topoop",
            ],
            "checkpoints": checkpoints,
            "curves": {
                "scale2400_idiom_v2": baselines_curves["arms"]["scale2400_idiom_v2"],
                "scale2400_monolithic": baselines_curves["arms"]["scale2400_monolithic"],
                "scale2400_structgram": structgram_curves["arms"]["scale2400_structgram"],
                "scale2400_topoop": topoop_curve,
            },
            "prefix_shortcut_lcp_n2400": lcp_2400_arms,
            "benchmark_coverage_n2400": bench_2400,
            "structgram_2400_full_eval": prev_summary["table_b_scale2400"]["structgram_2400_full_eval"],
            "topoop_2400_full_eval": topoop_2400_col,
        },
        "prefix_shortcut_lcp_n600": lcp_600_arms,
        "topoop_gen_stats_2400": topoop_gs,
        "topoop_operator_utilization_2400": topoop_gs.get("operator_utilization"),
        "table_d_1m_projection": table_d_1m,
    }

    out_summary = out_2400 / "topoop_five_arm_comparison.json"
    out_summary.write_text(
        json.dumps(_to_jsonable(summary), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[analyze] SAVED {out_summary} in {time.monotonic() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="TopoOp-CAD N=2400 + N=600 five-arm benchmark runner")
    ap.add_argument("--step", choices=["sample", "eval", "analyze", "all"], required=True)
    ap.add_argument("--lib-dir", default=str(DEFAULT_LIB_DIR))
    ap.add_argument("--out-2400", default=str(SCALE2400_DIR))
    ap.add_argument("--out-600", default=str(R2_600_DIR))
    ap.add_argument("--target-n", type=int, default=2400)
    ap.add_argument("--slice-n", type=int, default=600)
    ap.add_argument("--max-workers", type=int, default=20)
    ap.add_argument("--dedup-batch-size", type=int, default=32)
    ap.add_argument("--intra-iou-max", type=float, default=0.85)
    ap.add_argument("--bench-iou-max", type=float, default=0.95)
    ap.add_argument("--exact-pool-limit", type=int, default=10_000)
    ap.add_argument("--reweight-interval", type=int, default=400)
    ap.add_argument("--sample-timeout", type=float, default=15.0)
    ap.add_argument("--max-total-attempts", type=int, default=16000)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    if args.step in ("sample", "all"):
        step_sample(args)
    if args.step in ("eval", "all"):
        step_eval(args)
    if args.step in ("analyze", "all"):
        step_analyze(args)


if __name__ == "__main__":
    main()
