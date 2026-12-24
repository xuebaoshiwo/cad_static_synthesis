#!/usr/bin/env python3
"""Production 100x sampling (24 grammars -> N=2,400), N=600 slice, unified eval,
100x scaling curves, prefix-shortcut LCP comparison, and final summary tables
for StructGram-CAD on gm402-4.

Owned outputs:
  - runs/scale2400_structgram/{samples.jsonl, voxels.npz, gen_stats.json, eval.json, eval_deficit_report.json}
  - runs/r2_structgram_600/{samples.jsonl, voxels.npz, gen_stats.json, eval.json, eval_deficit_report.json}
  - data/structgram_scale2400_curves.json
  - data/final_comparison_summary.json

Never modifies structgram/grammars*, baselines/, compobrep/, or runs/scale2400_{monolithic,idiom_v2}.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FuturesTimeoutError
import copy
import hashlib
import json
import math
import multiprocessing as mp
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

from compobrep.descriptors import (
    HARD80_TIERS,
    _TemplateCanonicalizer,
    compute_oh48_max_iou_matrix,
)
from structgram.oracle import (
    compute_prefix_shortcut_metrics,
    extract_canonical_modeling_stmts,
)
from structgram.sampler import (
    _discover_grammars,
    _worker_sample_one,
)

# Import exact curve/3-gram helpers from scripts/scale_baselines_2400.py (read-only)
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from scale_baselines_2400 import (  # noqa: E402
    _compute_oh48_batched,
    _evaluate_arm_curves,
    _extract_canonical_modeling_stmt_3grams,
    _is_pure_const_assign,
)

GRAMMAR_DIR = PROJECT_ROOT / "runs" / "structgram_v1" / "grammars"
MINING_REPORT = PROJECT_ROOT / "runs" / "structgram_v1" / "mining_report.json"
ABLATION_REPORT = PROJECT_ROOT / "runs" / "structgram_v1" / "turn1_vs_final_ablation.json"
SCALE2400_DIR = PROJECT_ROOT / "runs" / "scale2400_structgram"
R2_600_DIR = PROJECT_ROOT / "runs" / "r2_structgram_600"
BENCH_VOXELS = PROJECT_ROOT / "data" / "benchmark_voxels.npz"
BENCH_PROFILES = PROJECT_ROOT / "data" / "benchmark_profiles.json"
CLONE_NPZ = PROJECT_ROOT / "data" / "bench1k_strict_clone_index.npz"
CLONE_JSON = PROJECT_ROOT / "data" / "bench1k_strict_clone_index.json"
BASELINES_CURVES = PROJECT_ROOT / "data" / "baselines_scale2400_curves.json"
STRUCTGRAM_CURVES = PROJECT_ROOT / "data" / "structgram_scale2400_curves.json"
FINAL_SUMMARY = PROJECT_ROOT / "data" / "final_comparison_summary.json"
PYTHON_BIN = "/shared/envs/cadquery_sandbox/bin/python"

BENCH_NAMES: tuple[str, ...] = ("deepcad", "fusion360", "grabcad_natural", "grabcad_hard80")
BENCH_TO_REGIME: dict[str, str] = {
    "deepcad": "regime_a_public",
    "fusion360": "regime_a_public",
    "grabcad_natural": "regime_b_natural",
    "grabcad_hard80": "regime_c_hard",
}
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


def _load_bench1k_index() -> tuple[np.ndarray, set[str]]:
    with np.load(str(CLONE_NPZ), allow_pickle=False) as cz:
        packed = np.asarray(cz["packed_grids"], dtype=np.uint8)
    meta = json.loads(CLONE_JSON.read_text(encoding="utf-8"))
    ast_hashes = {str(h) for h in (meta.get("canonical_ast_hashes") or []) if h}
    return packed, ast_hashes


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


def _interleave_round_robin(
    items: list[tuple[dict[str, Any], np.ndarray]],
    ordered_gids: list[str],
    arm_name: str,
) -> tuple[list[dict[str, Any]], list[np.ndarray], list[str]]:
    """Strictly interleave accepted samples round-robin across ordered grammars."""
    buckets: dict[str, list[tuple[dict[str, Any], np.ndarray]]] = defaultdict(list)
    for rec, vox in items:
        buckets[str(rec["grammar_id"])].append((rec, vox))

    out_recs: list[dict[str, Any]] = []
    out_vox: list[np.ndarray] = []
    out_ids: list[str] = []
    max_len = max((len(v) for v in buckets.values()), default=0)
    idx = 0
    for k in range(max_len):
        for gid in ordered_gids:
            b = buckets.get(gid)
            if b is None or k >= len(b):
                continue
            orig_rec, vox = b[k]
            rec = dict(orig_rec)
            old_sid = str(rec["sample_id"])
            seed_part = old_sid.split("_s")[-1] if "_s" in old_sid else str(k)
            new_sid = f"{arm_name}_{idx:05d}_{gid}_s{seed_part}"
            rec["sample_id"] = new_sid
            rec["arm"] = arm_name
            out_recs.append(rec)
            out_vox.append(vox)
            out_ids.append(new_sid)
            idx += 1
    return out_recs, out_vox, out_ids


def _write_arm(
    out_dir: Path,
    records: list[dict[str, Any]],
    vox_list: list[np.ndarray],
    sample_ids: list[str],
    gen_stats: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "samples.jsonl").open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(_to_jsonable(rec), ensure_ascii=False) + "\n")
    packed_mat = np.stack(vox_list, axis=0).astype(np.uint8) if vox_list else np.zeros((0, 4096), dtype=np.uint8)
    np.savez_compressed(
        str(out_dir / "voxels.npz"),
        packed_grids=packed_mat,
        sample_ids=np.asarray(sample_ids, dtype=object),
    )
    (out_dir / "gen_stats.json").write_text(
        json.dumps(_to_jsonable(gen_stats), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _check_arm_schema(out_dir: Path, expected_n: int) -> None:
    recs, packed, sids, _ = _load_arm(out_dir)
    assert len(recs) == expected_n, f"{out_dir}: expected {expected_n}, got {len(recs)}"
    assert packed.shape == (expected_n, 4096), f"{out_dir}: bad packed shape {packed.shape}"
    assert packed.dtype == np.uint8, f"{out_dir}: bad dtype {packed.dtype}"
    rec_ids = [str(r["sample_id"]) for r in recs]
    assert rec_ids == sids, f"{out_dir}: sample_id mismatch between jsonl and npz"
    assert len(set(rec_ids)) == expected_n, f"{out_dir}: duplicate sample_ids found"


def step_sample(args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    grammar_dir = Path(args.grammar_dir)
    out_2400 = Path(args.out_2400)
    out_600 = Path(args.out_600)
    target_n = int(args.target_n)
    per_gram_quota = int(args.per_grammar_quota)
    spillover_cap = int(args.spillover_cap)
    max_workers = max(1, min(int(args.max_workers), 24))
    intra_iou_max = float(args.intra_iou_max)
    bench_iou_max = float(args.bench_iou_max)
    sample_timeout = float(args.sample_timeout)

    grammars = _discover_grammars(grammar_dir)
    grammars.sort(key=lambda g: g["grammar_id"])
    ordered_gids = [g["grammar_id"] for g in grammars]
    print(f"[sample] discovered {len(grammars)} grammars from {grammar_dir}", flush=True)
    if len(grammars) != 24:
        raise RuntimeError(f"Expected 24 accepted grammars, found {len(grammars)}: {ordered_gids}")

    bench_packed, bench_ast_hashes = _load_bench1k_index()
    print(
        f"[sample] loaded bench1k clone index: packed={bench_packed.shape}, ast_hashes={len(bench_ast_hashes)}",
        flush=True,
    )

    rng = random.Random(int(args.seed))
    next_seed = {gid: 10000 * (idx + 1) + rng.randint(0, 97) for idx, gid in enumerate(ordered_gids)}
    per_gram_accepted: Counter[str] = Counter()
    per_gram_attempts: Counter[str] = Counter()
    per_gram_recent_accepts: dict[str, list[int]] = {gid: [] for gid in ordered_gids}
    per_gram_rejects: dict[str, Counter[str]] = {gid: Counter() for gid in ordered_gids}
    saturated: dict[str, dict[str, Any]] = {}
    rejects: Counter[str] = Counter()

    accepted_items: list[tuple[dict[str, Any], np.ndarray]] = []
    accepted_packed: list[np.ndarray] = []
    seen_ast_hashes: set[str] = set()
    total_attempts = 0
    total_valid = 0
    max_total_attempts = int(args.max_total_attempts)
    sat_window = int(args.sat_window)
    sat_min_accepted = int(args.sat_min_accepted)
    sat_max_attempts_p1 = int(args.sat_max_attempts_p1)
    phase = 1
    batch_num = 0

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as ex:
        while len(accepted_items) < target_n and total_attempts < max_total_attempts:
            if phase == 1:
                active_grams = [
                    g for g in grammars
                    if g["grammar_id"] not in saturated and per_gram_accepted[g["grammar_id"]] < per_gram_quota
                ]
                if not active_grams:
                    phase = 2
                    print(
                        f"[sample] Phase 1 complete at accepted={len(accepted_items)}/{target_n}, "
                        f"saturated={list(saturated.keys())}. Entering Phase 2 spillover (cap={spillover_cap}).",
                        flush=True,
                    )
                    continue
            else:
                active_grams = [
                    g for g in grammars
                    if g["grammar_id"] not in saturated and per_gram_accepted[g["grammar_id"]] < spillover_cap
                ]
                if not active_grams:
                    # Lift spillover cap cleanly if still short
                    spillover_cap += 50
                    active_grams = [g for g in grammars if g["grammar_id"] not in saturated]
                    if not active_grams:
                        print("[sample] ERROR: all grammars saturated before target_n!", flush=True)
                        break

            # Choose batch evenly round-robin across active grammars
            remaining = target_n - len(accepted_items)
            cur_batch = min(
                int(args.batch_size),
                max(len(active_grams), min(remaining * 2, int(args.batch_size))),
                max_total_attempts - total_attempts,
            )
            # In phase 1, cap per-grammar draws in this batch to avoid wasting work on nearly full grammars
            tasks: list[tuple[str, str, int, float]] = []
            batch_draws: Counter[str] = Counter()
            cap_now = per_gram_quota if phase == 1 else spillover_cap
            # Rotate start index so small batches stay balanced
            rot = batch_num % len(active_grams)
            rotated = active_grams[rot:] + active_grams[:rot]
            for i in range(cur_batch * 2):
                if len(tasks) >= cur_batch:
                    break
                g = rotated[i % len(rotated)]
                gid = g["grammar_id"]
                need = cap_now - per_gram_accepted[gid]
                if batch_draws[gid] >= max(1, need):
                    continue
                s = next_seed[gid]
                next_seed[gid] += 1
                batch_draws[gid] += 1
                per_gram_attempts[gid] += 1
                tasks.append((g["path"], gid, s, sample_timeout))
            if not tasks:
                continue

            total_attempts += len(tasks)
            batch_num += 1
            futs = [ex.submit(_worker_sample_one, t) for t in tasks]
            raw_results: list[dict[str, Any]] = []
            for t, fut in zip(tasks, futs):
                try:
                    raw_results.append(fut.result(timeout=sample_timeout * 3.5 + 25.0))
                except FuturesTimeoutError:
                    raw_results.append({"ok": False, "reason": "timeout", "grammar_id": t[1], "seed": t[2]})
                except Exception as exc:
                    raw_results.append({
                        "ok": False, "reason": "worker_exc", "error": str(exc)[:200],
                        "grammar_id": t[1], "seed": t[2],
                    })

            candidates: list[dict[str, Any]] = []
            batch_accept_flag: dict[str, list[int]] = defaultdict(list)

            for r in raw_results:
                gid = str(r.get("grammar_id"))
                if not r.get("ok"):
                    rsn = str(r.get("reason", "unknown"))
                    rejects[rsn] += 1
                    per_gram_rejects[gid][rsn] += 1
                    batch_accept_flag[gid].append(0)
                    continue
                total_valid += 1
                if per_gram_accepted[gid] >= cap_now:
                    rejects["quota_full"] += 1
                    per_gram_rejects[gid]["quota_full"] += 1
                    continue
                h = str((r.get("code_desc") or {}).get("canonical_ast_hash") or "")
                if h and h in bench_ast_hashes:
                    rejects["bench_ast_leak"] += 1
                    per_gram_rejects[gid]["bench_ast_leak"] += 1
                    batch_accept_flag[gid].append(0)
                    continue
                if h and h in seen_ast_hashes:
                    rejects["dup_ast"] += 1
                    per_gram_rejects[gid]["dup_ast"] += 1
                    batch_accept_flag[gid].append(0)
                    continue
                candidates.append(r)

            if candidates:
                cand_packed = np.stack([c["packed_vox"] for c in candidates], axis=0)
                b_iou = compute_oh48_max_iou_matrix(cand_packed, bench_packed, chunk_a=32)
                b_ok = b_iou.max(axis=1) < bench_iou_max

                if accepted_packed:
                    exist_mat = np.stack(accepted_packed, axis=0)
                    a_iou = compute_oh48_max_iou_matrix(cand_packed, exist_mat, chunk_a=32)
                    a_ok = a_iou.max(axis=1) < intra_iou_max
                else:
                    a_ok = np.ones(len(candidates), dtype=bool)

                batch_vox: list[np.ndarray] = []
                for idx, c in enumerate(candidates):
                    gid = str(c["grammar_id"])
                    if len(accepted_items) >= target_n:
                        break
                    if not b_ok[idx]:
                        rejects["bench_iou_leak"] += 1
                        per_gram_rejects[gid]["bench_iou_leak"] += 1
                        batch_accept_flag[gid].append(0)
                        continue
                    if not a_ok[idx]:
                        rejects["intra_iou_dup"] += 1
                        per_gram_rejects[gid]["intra_iou_dup"] += 1
                        batch_accept_flag[gid].append(0)
                        continue
                    if per_gram_accepted[gid] >= cap_now:
                        rejects["quota_full"] += 1
                        per_gram_rejects[gid]["quota_full"] += 1
                        continue
                    h = str((c.get("code_desc") or {}).get("canonical_ast_hash") or "")
                    if h and h in seen_ast_hashes:
                        rejects["dup_ast"] += 1
                        per_gram_rejects[gid]["dup_ast"] += 1
                        batch_accept_flag[gid].append(0)
                        continue
                    if batch_vox:
                        b_mat = np.stack(batch_vox, axis=0)
                        ib_max = float(compute_oh48_max_iou_matrix(c["packed_vox"][None, :], b_mat, chunk_a=1).max())
                        if ib_max >= intra_iou_max:
                            rejects["intra_iou_dup"] += 1
                            per_gram_rejects[gid]["intra_iou_dup"] += 1
                            batch_accept_flag[gid].append(0)
                            continue

                    sid = f"scale2400_structgram_{len(accepted_items):05d}_{gid}_s{c['seed']}"
                    rec = {
                        "sample_id": sid,
                        "arm": "scale2400_structgram",
                        "regime": c["regime"],
                        "family_tag": c["family_tag"],
                        "grammar_id": gid,
                        "branch_config": c["branch_config"],
                        "base_name": c["base_name"],
                        "feature_names": c["feature_names"],
                        "code": c["code"],
                        "linear_params": c["linear_params"],
                        "r100_rel_err": c["r100_rel_err"],
                        "datum_gap": c["datum_gap"],
                        "deco_label": c["deco_label"],
                        "geo": c["geo"],
                        "code_desc": c["code_desc"],
                        "hard80_strict": c["hard80_strict"],
                        "hard80_geo": c["hard80_geo"],
                        "behavior_cell": c["behavior_cell"],
                    }
                    accepted_items.append((rec, c["packed_vox"]))
                    accepted_packed.append(c["packed_vox"])
                    batch_vox.append(c["packed_vox"])
                    if h:
                        seen_ast_hashes.add(h)
                    per_gram_accepted[gid] += 1
                    batch_accept_flag[gid].append(1)

            # Update saturation tracking
            for gid, flags in batch_accept_flag.items():
                if gid in saturated:
                    continue
                hist = per_gram_recent_accepts[gid]
                hist.extend(flags)
                if len(hist) > sat_window:
                    del hist[: len(hist) - sat_window]
                # Mark saturated if: (a) we have >= sat_min_accepted AND last sat_window attempts yielded 0 accepts,
                # OR (b) attempts hit sat_max_attempts_p1 while accept rate in last sat_window < 2%
                if (
                    per_gram_accepted[gid] < cap_now
                    and len(hist) >= sat_window
                    and (
                        (per_gram_accepted[gid] >= sat_min_accepted and sum(hist) == 0)
                        or (per_gram_attempts[gid] >= sat_max_attempts_p1 and sum(hist) <= 0)
                        or (per_gram_attempts[gid] >= sat_max_attempts_p1 * 2)
                    )
                ):
                    saturated[gid] = {
                        "accepted": int(per_gram_accepted[gid]),
                        "attempts": int(per_gram_attempts[gid]),
                        "recent_accepts": int(sum(hist)),
                        "recent_window": len(hist),
                        "rejects": dict(per_gram_rejects[gid]),
                    }
                    print(
                        f"  [SATURATED] {gid}: accepted={per_gram_accepted[gid]} "
                        f"attempts={per_gram_attempts[gid]} rejects={dict(per_gram_rejects[gid])}",
                        flush=True,
                    )

            if batch_num % 5 == 0 or len(accepted_items) >= target_n:
                el = time.monotonic() - t0
                min_g = min(per_gram_accepted[g] for g in ordered_gids)
                max_g = max(per_gram_accepted[g] for g in ordered_gids)
                print(
                    f"  [batch {batch_num:3d} p{phase}] accepted={len(accepted_items)}/{target_n} "
                    f"attempts={total_attempts} valid={total_valid} "
                    f"yield={len(accepted_items)/max(total_attempts,1):.3f} "
                    f"per_g=[{min_g},{max_g}] sat={len(saturated)} "
                    f"dup_iou={rejects['intra_iou_dup']} dup_ast={rejects['dup_ast']} "
                    f"leak={rejects['bench_iou_leak']+rejects['bench_ast_leak']} "
                    f"exec_fail={rejects['exec_fail']+rejects['timeout']} ({el:.1f}s)",
                    flush=True,
                )

    wall_s = time.monotonic() - t0
    if len(accepted_items) < target_n:
        print(f"[sample] WARNING: stopped with {len(accepted_items)}/{target_n} accepted!", flush=True)

    # Strictly interleave round-robin across all 24 grammars!
    recs_2400, vox_2400, ids_2400 = _interleave_round_robin(
        accepted_items, ordered_gids, arm_name="scale2400_structgram"
    )

    stats_2400 = {
        "arm": "scale2400_structgram",
        "grammar_dir": str(grammar_dir),
        "n_grammars": len(ordered_gids),
        "target_n": target_n,
        "accepted_n": len(recs_2400),
        "attempted_n": int(total_attempts),
        "total_valid": int(total_valid),
        "valid_rate": float(total_valid / max(total_attempts, 1)),
        "yield_rate": float(len(recs_2400) / max(total_attempts, 1)),
        "wall_time_s": float(wall_s),
        "workers": max_workers,
        "samples_per_sec_total": float(len(recs_2400) / max(wall_s, 1e-6)),
        "samples_per_sec_per_core": float(len(recs_2400) / max(wall_s * max_workers, 1e-6)),
        "interleaving": "strict_round_robin_24_grammars",
        "per_grammar_quota": per_gram_quota,
        "uniq_ast_hashes": len(seen_ast_hashes),
        "intra_iou_max": intra_iou_max,
        "bench_iou_max": bench_iou_max,
        "bench_index_source": str(CLONE_NPZ),
        "reject_reasons": dict(rejects),
        "per_grammar_accepted": {gid: int(per_gram_accepted[gid]) for gid in ordered_gids},
        "per_grammar_attempts": {gid: int(per_gram_attempts[gid]) for gid in ordered_gids},
        "per_grammar_rejects": {gid: dict(per_gram_rejects[gid]) for gid in ordered_gids},
        "saturated_grammars": saturated,
        "regime_counts": dict(Counter(str(r["regime"]) for r in recs_2400)),
    }
    _write_arm(out_2400, recs_2400, vox_2400, ids_2400, stats_2400)
    _check_arm_schema(out_2400, len(recs_2400))

    # Slice evenly interleaved first 600 samples into runs/r2_structgram_600
    n600 = min(600, len(recs_2400))
    recs_600: list[dict[str, Any]] = []
    vox_600: list[np.ndarray] = vox_2400[:n600]
    ids_600: list[str] = []
    for i, r in enumerate(recs_2400[:n600]):
        rc = dict(r)
        seed_part = str(rc["sample_id"]).split("_s")[-1]
        new_sid = f"r2_structgram_600_{i:05d}_{rc['grammar_id']}_s{seed_part}"
        rc["sample_id"] = new_sid
        rc["arm"] = "r2_structgram_600"
        recs_600.append(rc)
        ids_600.append(new_sid)

    frac600 = n600 / max(len(recs_2400), 1)
    est_attempts_600 = max(n600, int(round(total_attempts * frac600)))
    est_wall_600 = float(wall_s * frac600)
    stats_600 = {
        "arm": "r2_structgram_600",
        "sliced_from": str(out_2400),
        "slice_range": [0, n600],
        "grammar_dir": str(grammar_dir),
        "n_grammars": len(ordered_gids),
        "target_n": 600,
        "accepted_n": n600,
        "attempted_n": est_attempts_600,
        "yield_rate": float(n600 / max(est_attempts_600, 1)),
        "wall_time_s": est_wall_600,
        "workers": max_workers,
        "samples_per_sec_total": float(n600 / max(est_wall_600, 1e-6)),
        "samples_per_sec_per_core": float(n600 / max(est_wall_600 * max_workers, 1e-6)),
        "interleaving": "strict_round_robin_24_grammars_prefix_600",
        "per_grammar_accepted": dict(Counter(str(r["grammar_id"]) for r in recs_600)),
        "regime_counts": dict(Counter(str(r["regime"]) for r in recs_600)),
        "intra_iou_max": intra_iou_max,
        "bench_iou_max": bench_iou_max,
        "note": "Exact first 600 strictly round-robin interleaved samples of scale2400_structgram; wall_time_s and attempted_n scaled proportionally from full 2400 run.",
    }
    _write_arm(out_600, recs_600, vox_600, ids_600, stats_600)
    _check_arm_schema(out_600, n600)

    print(
        f"[sample] DONE! 2400={len(recs_2400)} (attempted={total_attempts}, yield={stats_2400['yield_rate']:.4f}, "
        f"wall={wall_s:.1f}s, sps={stats_2400['samples_per_sec_total']:.2f}, sat={len(saturated)}) | "
        f"600 slice per_g min/max={min(stats_600['per_grammar_accepted'].values())}/{max(stats_600['per_grammar_accepted'].values())}",
        flush=True,
    )


def _run_evaluate_arm(arm_dir: Path, out_json: Path, workers: int) -> None:
    cmd = [
        PYTHON_BIN,
        str(SCRIPTS_DIR / "evaluate_arm.py"),
        "--arm-dir", str(arm_dir),
        "--out", str(out_json),
        "--workers", str(workers),
    ]
    print(f"[eval] running: {' '.join(cmd)}", flush=True)
    t0 = time.monotonic()
    subprocess.run(cmd, check=True)
    print(f"[eval] finished {out_json} in {time.monotonic() - t0:.1f}s", flush=True)


def step_eval(args: argparse.Namespace) -> None:
    _run_evaluate_arm(R2_600_DIR, R2_600_DIR / "eval.json", workers=min(args.max_workers, 20))
    _run_evaluate_arm(SCALE2400_DIR, SCALE2400_DIR / "eval.json", workers=min(args.max_workers, 20))


def _extract_recursive_canon_stmts(code: str) -> list[str]:
    """Exact modeling statement sequence matching scale_baselines_2400._extract_canonical_modeling_stmt_3grams."""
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


def _compute_arm_prefix_shortcut(arm_name: str, arm_dir: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    recs, _, _, _ = _load_arm(arm_dir)
    codes = [str(r["code"]) for r in recs]
    n = len(codes)

    # 1. Recursive modeling-statement LCP (matches scale_baselines_2400 canonicalizer)
    rec_seqs = [_extract_recursive_canon_stmts(c) for c in codes]
    rec_int = _intern_seqs(rec_seqs)
    rec_3g_tot = 0
    rec_3g_uniq: set[tuple[int, int, int]] = set()
    for row in rec_int:
        if len(row) >= 3:
            rec_3g_tot += len(row) - 2
            for i in range(len(row) - 2):
                rec_3g_uniq.add((row[i], row[i + 1], row[i + 2]))

    # Group by base_name (exact unified family key across all 4 arms)
    by_family: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(recs):
        by_family[str(r.get("base_name", "unknown"))].append(i)

    fam_rec_means: list[float] = []
    fam_rec_weighted_sum = 0.0
    fam_rec_pairs = 0
    fam_details: dict[str, dict[str, float]] = {}
    for fam, idxs in sorted(by_family.items()):
        if len(idxs) < 2:
            continue
        st = _pair_lcp_frac_stats(rec_int, idxs, max_pairs=5000, seed=20261224)
        fam_rec_means.append(st["mean"])
        fam_rec_weighted_sum += st["mean"] * st["n_pairs"]
        fam_rec_pairs += st["n_pairs"]
        fam_details[fam] = {"n": len(idxs), "lcp_mean": round(st["mean"], 4), "n_pairs": st["n_pairs"]}

    glob_rec = _pair_lcp_frac_stats(rec_int, None, max_pairs=100000 if n > 600 else None, seed=20261224)

    # 2. Oracle top-level modeling-statement LCP (matches structgram/oracle.py)
    ora_seqs = [extract_canonical_modeling_stmts(c) for c in codes]
    ora_int = _intern_seqs(ora_seqs)
    fam_ora_means: list[float] = []
    for fam, idxs in sorted(by_family.items()):
        if len(idxs) < 2:
            continue
        st = _pair_lcp_frac_stats(ora_int, idxs, max_pairs=5000, seed=20261224)
        fam_ora_means.append(st["mean"])
    glob_ora = _pair_lcp_frac_stats(ora_int, None, max_pairs=100000 if n > 600 else None, seed=20261224)

    ast_hashes = [str((r.get("code_desc") or {}).get("canonical_ast_hash", "")) for r in recs]
    uniq_ast = len({h for h in ast_hashes if h})

    print(
        f"  [lcp:{arm_name}] N={n} fams={len(by_family)} "
        f"rec_lcp_fam_mean={np.mean(fam_rec_means) if fam_rec_means else 0.0:.4f} "
        f"rec_lcp_glob={glob_rec['mean']:.4f} "
        f"ora_lcp_fam_mean={np.mean(fam_ora_means) if fam_ora_means else 0.0:.4f} "
        f"3g_uniq={len(rec_3g_uniq)/max(rec_3g_tot,1):.4f} ({time.monotonic()-t0:.1f}s)",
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
        "oracle_toplevel_lcp_within_family_macro_mean": float(np.mean(fam_ora_means)) if fam_ora_means else 0.0,
        "oracle_toplevel_lcp_global": glob_ora,
        "mean_rec_stmts_per_sample": float(np.mean([len(s) for s in rec_seqs])) if rec_seqs else 0.0,
        "mean_ora_stmts_per_sample": float(np.mean([len(s) for s in ora_seqs])) if ora_seqs else 0.0,
        "per_family_recursive_lcp_top5": dict(
            sorted(fam_details.items(), key=lambda kv: -kv[1]["lcp_mean"])[:5]
        ),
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
    """Read-only 4-benchmark coverage + Hard-80 8/8 tiers + API cosine + rare ops at N=2400."""
    t0 = time.monotonic()
    recs, packed, _, _ = _load_arm(arm_dir)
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
        f"nat_r60={bench_cov['grabcad_natural']['bench_to_synth_nn_iou']['recall_60']:.3f} "
        f"h80_r60={bench_cov['grabcad_hard80']['bench_to_synth_nn_iou']['recall_60']:.3f} "
        f"strict_ge5={sum(1 for v in strict_counts.values() if v >= 5)}/8 "
        f"strict_ge10={sum(1 for v in strict_counts.values() if v >= 10)}/8 "
        f"({time.monotonic()-t0:.1f}s)",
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
        "hard80_strict_tier_counts": hc.get("strict_tier_counts"),
        "hard80_geo_tier_counts": hc.get("geo_tier_counts"),
        "rare_ops_pct": ev.get("rare_ops_pct"),
    }


def step_analyze(args: argparse.Namespace) -> None:
    checkpoints = [100, 300, 600, 1200, 2400]

    with np.load(str(BENCH_VOXELS), allow_pickle=True) as bz:
        desc_keys = [str(k) for k in bz["desc_keys"].tolist()]
        bz_data = {
            f"{bn}_{sfx}": np.asarray(bz[f"{bn}_{sfx}"], dtype=np.uint8 if sfx == "packed" else np.float32)
            for bn in BENCH_NAMES
            for sfx in ("packed", "desc")
        }
    bench_profiles = json.loads(BENCH_PROFILES.read_text(encoding="utf-8"))
    bench_packed, bench_ast_hashes = _load_bench1k_index()

    # 1. StructGram 100x Scaling Curves (EXACT same definitions as baselines_scale2400_curves.json)
    print("[analyze] computing StructGram 100x scaling curves...", flush=True)
    sg_curve = _evaluate_arm_curves(
        "scale2400_structgram", SCALE2400_DIR, checkpoints, desc_keys, bench_packed, bench_ast_hashes
    )
    baselines_curves = json.loads(BASELINES_CURVES.read_text(encoding="utf-8"))
    sg_curves_doc = {
        "checkpoints": checkpoints,
        "bench1k_clone_index": baselines_curves["bench1k_clone_index"],
        "stmt_3gram_definition": baselines_curves["stmt_3gram_definition"],
        "strict_leak_clones_95_definition": baselines_curves["strict_leak_clones_95_definition"],
        "arms": {"scale2400_structgram": sg_curve},
    }
    STRUCTGRAM_CURVES.write_text(
        json.dumps(_to_jsonable(sg_curves_doc), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[analyze] SAVED {STRUCTGRAM_CURVES}", flush=True)

    # 2. Prefix-Shortcut LCP across ALL 4 arms at N=600 AND ALL 3 scaled arms at N=2400
    print("[analyze] computing Prefix-Shortcut LCP metrics...", flush=True)
    lcp_600_arms = {
        "r1_idiom_v2": _compute_arm_prefix_shortcut("r1_idiom_v2", PROJECT_ROOT / "runs" / "r1_idiom_v2"),
        "r1_monolithic": _compute_arm_prefix_shortcut("r1_monolithic", PROJECT_ROOT / "runs" / "r1_monolithic"),
        "r1_compobrep": _compute_arm_prefix_shortcut("r1_compobrep", PROJECT_ROOT / "runs" / "r1_compobrep"),
        "r2_structgram_600": _compute_arm_prefix_shortcut("r2_structgram_600", R2_600_DIR),
    }
    lcp_2400_arms = {
        "scale2400_idiom_v2": _compute_arm_prefix_shortcut("scale2400_idiom_v2", PROJECT_ROOT / "runs" / "scale2400_idiom_v2"),
        "scale2400_monolithic": _compute_arm_prefix_shortcut("scale2400_monolithic", PROJECT_ROOT / "runs" / "scale2400_monolithic"),
        "scale2400_structgram": _compute_arm_prefix_shortcut("scale2400_structgram", SCALE2400_DIR),
    }

    # 3. 4-Benchmark Coverage & Hard-80 8/8 Tiers at N=2400 for ALL 3 scaled arms (read-only!)
    print("[analyze] computing N=2,400 4-benchmark coverage for all 3 scaled arms...", flush=True)
    bench_2400 = {
        "scale2400_idiom_v2": _compute_4bench_coverage_readonly(
            "scale2400_idiom_v2", PROJECT_ROOT / "runs" / "scale2400_idiom_v2", bz_data, desc_keys, bench_profiles
        ),
        "scale2400_monolithic": _compute_4bench_coverage_readonly(
            "scale2400_monolithic", PROJECT_ROOT / "runs" / "scale2400_monolithic", bz_data, desc_keys, bench_profiles
        ),
        "scale2400_structgram": _compute_4bench_coverage_readonly(
            "scale2400_structgram", SCALE2400_DIR, bz_data, desc_keys, bench_profiles
        ),
    }

    # 4. Assemble Table A (4-Arm Head-to-Head at N=600)
    eval_600_paths = {
        "r1_idiom_v2": PROJECT_ROOT / "runs" / "r1_idiom_v2" / "eval.json",
        "r1_monolithic": PROJECT_ROOT / "runs" / "r1_monolithic" / "eval.json",
        "r1_compobrep": PROJECT_ROOT / "runs" / "r1_compobrep" / "eval.json",
        "r2_structgram_600": R2_600_DIR / "eval.json",
    }
    table_a_arms: dict[str, Any] = {}
    for name, p in eval_600_paths.items():
        ev = json.loads(p.read_text(encoding="utf-8"))
        table_a_arms[name] = _extract_table_a_col(ev, lcp_600_arms[name])

    # Also include scale2400_structgram full eval summary if available
    sg2400_eval_path = SCALE2400_DIR / "eval.json"
    sg2400_eval_col = None
    if sg2400_eval_path.is_file():
        sg2400_eval = json.loads(sg2400_eval_path.read_text(encoding="utf-8"))
        sg2400_eval_col = _extract_table_a_col(sg2400_eval, lcp_2400_arms["scale2400_structgram"])

    # 5. Table C: Multi-Turn Anti-Collapse Oracle Ablation
    ablation = json.loads(ABLATION_REPORT.read_text(encoding="utf-8"))
    table_c = {
        "source": str(ABLATION_REPORT),
        "turn_1_aggregate": ablation.get("turn_1_aggregate"),
        "final_aggregate": ablation.get("final_aggregate"),
        "delta_final_minus_turn1": ablation.get("delta_final_minus_turn1"),
    }

    # 6. Table D: Measured 10k-Grammar -> 1M Production Cost / Throughput / Storage Extrapolation
    mining = json.loads(MINING_REPORT.read_text(encoding="utf-8"))
    sg_gen_stats = json.loads((SCALE2400_DIR / "gen_stats.json").read_text(encoding="utf-8"))
    mono_gen_stats = json.loads((PROJECT_ROOT / "runs" / "scale2400_monolithic" / "gen_stats.json").read_text(encoding="utf-8"))
    idiom_gen_stats = json.loads((PROJECT_ROOT / "runs" / "scale2400_idiom_v2" / "gen_stats.json").read_text(encoding="utf-8"))
    usage = mining["summary"]["total_usage_per_task_sum"]
    n_gram = int(mining["summary"]["accepted_count"])  # 24

    # Disk footprint measured directly
    def _dir_bytes(d: Path, files: tuple[str, ...]) -> int:
        return sum((d / f).stat().st_size for f in files if (d / f).is_file())

    sg_samples_bytes = (SCALE2400_DIR / "samples.jsonl").stat().st_size
    sg_vox_bytes = (SCALE2400_DIR / "voxels.npz").stat().st_size
    sg_grammar_bytes = sum(p.stat().st_size for p in GRAMMAR_DIR.glob("g*.py"))
    mono_samples_bytes = (PROJECT_ROOT / "runs" / "scale2400_monolithic" / "samples.jsonl").stat().st_size
    idiom_samples_bytes = (PROJECT_ROOT / "runs" / "scale2400_idiom_v2" / "samples.jsonl").stat().st_size

    in_tok_per_gram = usage["input_tokens"] / n_gram
    out_tok_per_gram = usage["output_tokens"] / n_gram
    reas_tok_per_gram = usage["reasoning_tokens"] / n_gram
    calls_per_gram = usage["n_calls"] / n_gram
    mine_wall_s = float(mining["config"]["total_elapsed_s"])
    mine_wall_s_per_gram = mine_wall_s / n_gram  # at conc=3

    sg_sps_total = float(sg_gen_stats["samples_per_sec_total"])
    sg_sps_core = float(sg_gen_stats["samples_per_sec_per_core"])
    mono_sps_core = float(mono_gen_stats["samples_per_sec_per_core"])
    idiom_sps_core = float(idiom_gen_stats["samples_per_sec_per_core"])

    # Extrapolation to 10,000 grammars -> 1,000,000 samples (100 samples/grammar)
    n_gram_target = 10_000
    n_samp_target = 1_000_000
    # Compute: CPU-core-hours = n_samp_target / sps_per_core / 3600
    # Also compute wall-hours on 192 cores (single node) and 4 x 192 = 768 cores (cluster)
    sg_cpu_core_hrs_1m = n_samp_target / max(sg_sps_core, 1e-9) / 3600.0
    mono_cpu_core_hrs_1m = n_samp_target / max(mono_sps_core, 1e-9) / 3600.0
    idiom_cpu_core_hrs_1m = n_samp_target / max(idiom_sps_core, 1e-9) / 3600.0

    # Note: Naive 1M monolithic LLM calls (1 call per sample) vs 10k-grammar amortized (calls_per_gram * 10k)
    # Using StructGram's measured per-grammar LLM usage for 10k grammars
    table_d = {
        "measured_mining_24_grammars": {
            "n_grammars_accepted": n_gram,
            "n_llm_calls": int(usage["n_calls"]),
            "n_llm_errors": int(usage["n_errors"]),
            "calls_per_accepted_grammar": round(calls_per_gram, 3),
            "input_tokens_total": int(usage["input_tokens"]),
            "output_tokens_total": int(usage["output_tokens"]),
            "reasoning_tokens_total": int(usage["reasoning_tokens"]),
            "input_tokens_per_grammar": round(in_tok_per_gram, 1),
            "output_tokens_per_grammar": round(out_tok_per_gram, 1),
            "reasoning_tokens_per_grammar": round(reas_tok_per_gram, 1),
            "mining_wall_s_conc3": round(mine_wall_s, 1),
            "mining_wall_s_per_grammar_conc3": round(mine_wall_s_per_gram, 2),
            "grammar_files_bytes_total": int(sg_grammar_bytes),
            "grammar_files_kb_avg": round(sg_grammar_bytes / n_gram / 1024.0, 2),
        },
        "measured_sampling_2400": {
            "structgram": {
                "accepted_n": sg_gen_stats["accepted_n"],
                "attempted_n": sg_gen_stats["attempted_n"],
                "yield_rate": sg_gen_stats["yield_rate"],
                "wall_time_s": round(float(sg_gen_stats["wall_time_s"]), 2),
                "workers": sg_gen_stats["workers"],
                "sps_total": round(sg_sps_total, 4),
                "sps_per_core": round(sg_sps_core, 5),
                "samples_jsonl_mb": round(sg_samples_bytes / (1024 ** 2), 2),
                "voxels_npz_mb": round(sg_vox_bytes / (1024 ** 2), 2),
                "bytes_per_sample_jsonl": round(sg_samples_bytes / 2400, 1),
                "bytes_per_sample_vox_npz": round(sg_vox_bytes / 2400, 1),
            },
            "monolithic": {
                "yield_rate": mono_gen_stats["yield_rate"],
                "wall_time_s": round(float(mono_gen_stats["wall_time_s"]), 2),
                "workers": mono_gen_stats["workers"],
                "sps_per_core": round(mono_sps_core, 5),
                "bytes_per_sample_jsonl": round(mono_samples_bytes / 2400, 1),
            },
            "idiom_v2": {
                "yield_rate": idiom_gen_stats["yield_rate"],
                "wall_time_s": round(float(idiom_gen_stats["wall_time_s"]), 2),
                "workers": idiom_gen_stats["workers"],
                "sps_per_core": round(idiom_sps_core, 5),
                "bytes_per_sample_jsonl": round(idiom_samples_bytes / 2400, 1),
            },
        },
        "extrapolated_10k_grammars_to_1m_samples": {
            "assumptions": {
                "n_grammars": n_gram_target,
                "samples_per_grammar": 100,
                "total_samples": n_samp_target,
                "note": "Linear extrapolation strictly from measured gm402-4 numbers; LLM calls exclude API pricing assumptions.",
            },
            "llm_mining_cost_10k_grammars": {
                "total_llm_calls": int(round(calls_per_gram * n_gram_target)),
                "llm_calls_per_sample_amortized": round(calls_per_gram / 100.0, 5),
                "amortization_factor_vs_1call_per_sample": round(100.0 / calls_per_gram, 1),
                "input_tokens_millions": round(in_tok_per_gram * n_gram_target / 1e6, 2),
                "output_tokens_millions": round(out_tok_per_gram * n_gram_target / 1e6, 2),
                "reasoning_tokens_millions": round(reas_tok_per_gram * n_gram_target / 1e6, 2),
                "mining_wall_hours_at_conc3": round(mine_wall_s_per_gram * n_gram_target / 3600.0, 1),
                "mining_wall_hours_at_conc32": round(mine_wall_s_per_gram * n_gram_target * (3.0 / 32.0) / 3600.0, 1),
                "mining_wall_hours_at_conc64": round(mine_wall_s_per_gram * n_gram_target * (3.0 / 64.0) / 3600.0, 1),
            },
            "cpu_sampling_1m_samples": {
                "structgram_cpu_core_hours": round(sg_cpu_core_hrs_1m, 1),
                "structgram_wall_hours_192cores": round(sg_cpu_core_hrs_1m / 192.0, 2),
                "structgram_wall_hours_768cores": round(sg_cpu_core_hrs_1m / 768.0, 2),
                "monolithic_cpu_core_hours": round(mono_cpu_core_hrs_1m, 1),
                "idiom_v2_cpu_core_hours": round(idiom_cpu_core_hrs_1m, 1),
            },
            "storage_1m_samples": {
                "grammars_10k_mb": round((sg_grammar_bytes / n_gram) * n_gram_target / (1024 ** 2), 1),
                "samples_jsonl_gb": round((sg_samples_bytes / 2400) * n_samp_target / (1024 ** 3), 2),
                "voxels_npz_mb": round((sg_vox_bytes / 2400) * n_samp_target / (1024 ** 2), 1),
            },
        },
    }

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "table_a_4arm_n600": {
            "arms_order": ["r1_idiom_v2", "r1_monolithic", "r1_compobrep", "r2_structgram_600"],
            "arms": table_a_arms,
        },
        "table_b_scale2400": {
            "arms_order": ["scale2400_idiom_v2", "scale2400_monolithic", "scale2400_structgram"],
            "checkpoints": checkpoints,
            "curves": {
                "scale2400_idiom_v2": baselines_curves["arms"]["scale2400_idiom_v2"],
                "scale2400_monolithic": baselines_curves["arms"]["scale2400_monolithic"],
                "scale2400_structgram": sg_curve,
            },
            "prefix_shortcut_lcp_n2400": lcp_2400_arms,
            "benchmark_coverage_n2400": bench_2400,
            "structgram_2400_full_eval": sg2400_eval_col,
        },
        "prefix_shortcut_lcp_n600": lcp_600_arms,
        "table_c_multiturn_ablation": table_c,
        "table_d_10k_to_1m_extrapolation": table_d,
    }
    FINAL_SUMMARY.write_text(
        json.dumps(_to_jsonable(summary), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[analyze] SAVED {FINAL_SUMMARY}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["sample", "eval", "analyze", "all"], required=True)
    ap.add_argument("--grammar-dir", default=str(GRAMMAR_DIR))
    ap.add_argument("--out-2400", default=str(SCALE2400_DIR))
    ap.add_argument("--out-600", default=str(R2_600_DIR))
    ap.add_argument("--target-n", type=int, default=2400)
    ap.add_argument("--per-grammar-quota", type=int, default=100)
    ap.add_argument("--spillover-cap", type=int, default=150)
    ap.add_argument("--max-workers", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--intra-iou-max", type=float, default=0.85)
    ap.add_argument("--bench-iou-max", type=float, default=0.95)
    ap.add_argument("--sample-timeout", type=float, default=20.0)
    ap.add_argument("--max-total-attempts", type=int, default=12000)
    ap.add_argument("--sat-window", type=int, default=40)
    ap.add_argument("--sat-min-accepted", type=int, default=50)
    ap.add_argument("--sat-max-attempts-p1", type=int, default=350)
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
