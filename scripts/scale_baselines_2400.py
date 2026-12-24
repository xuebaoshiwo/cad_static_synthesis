#!/usr/bin/env python3
"""Scale Round-1 baselines (r1_monolithic and r1_idiom_v2) to N=2,400 with
round-robin stratified interleaving and compute exact 100->2400 scaling curves.

Steps:
  1. monolithic (gm402-4, w=20):
     Reuses the first 25/gen from runs/r1_monolithic (read-only) and generates
     the remaining 75/gen from baselines/monolithic/ to reach 24 * 100 = 2,400.
     Interleaves round-robin across all 24 generators.

  2. idiom_v2_gen (gm402-1, w=16, READ-ONLY /tmp/synth_poc_20261215):
     Generates 1,200 + buffer sketch_extrude and 1,200 + buffer industrial raw
     candidates to runs/scale2400_idiom_v2/_raw_gm402_1.jsonl.

  3. idiom_v2_eval (gm402-4, w=20):
     Runs official compobrep.witness + compobrep.descriptors on raw candidates,
     keeps 1,200 per regime in seed order, interleaves 50/50 round-robin.

  4. curves (gm402-4):
     Computes exact scaling curves at N in [100, 300, 600, 1200, 2400] for both
     arms and saves data/baselines_scale2400_curves.json.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import copy
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
import re
import signal
import sys
import time
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

IDIOM_V2_DIR = Path("/tmp/synth_poc_20261215")
R1_MONO_DIR = PROJECT_ROOT / "runs" / "r1_monolithic"
DEFAULT_BENCH_VOXELS = PROJECT_ROOT / "data" / "benchmark_voxels.npz"
DEFAULT_CLONE_NPZ = PROJECT_ROOT / "data" / "bench1k_strict_clone_index.npz"
DEFAULT_CLONE_JSON = PROJECT_ROOT / "data" / "bench1k_strict_clone_index.json"

EXCLUDE_PARAM_RE = re.compile(
    r"(^n_|_n$|count|num_|angle|deg|rad|teeth|tooth|spokes|bolt_n|hole_n|slots_n|ratio|factor|scale|index|idx|flag|mode)",
    re.IGNORECASE,
)


class _TaskTimeout(TimeoutError):
    pass


def _run_with_alarm(timeout_s: float, fn, *args, **kwargs):
    def _handler(signum, frame):
        raise _TaskTimeout(f"timeout>{timeout_s}s")

    prev_handler = signal.getsignal(signal.SIGALRM)
    prev_timer = signal.setitimer(signal.ITIMER_REAL, float(timeout_s))
    signal.signal(signal.SIGALRM, _handler)
    try:
        return fn(*args, **kwargs)
    finally:
        signal.setitimer(signal.ITIMER_REAL, prev_timer[0], prev_timer[1])
        signal.signal(signal.SIGALRM, prev_handler)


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


def _extract_numeric_literal(node: ast.AST) -> tuple[bool, bool, float]:
    if isinstance(node, ast.Constant) and not isinstance(node.value, bool):
        if isinstance(node.value, float):
            return True, True, float(node.value)
        if isinstance(node.value, int):
            return True, False, float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        ok, is_fl, val = _extract_numeric_literal(node.operand)
        if ok:
            return True, is_fl, -val if isinstance(node.op, ast.USub) else val
    return False, False, 0.0


def extract_linear_params_from_code(code: str) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for stmt in tree.body:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        tgt = stmt.targets[0]
        if not isinstance(tgt, ast.Name):
            continue
        name = tgt.id
        if name in seen or name.startswith("_"):
            continue
        is_num, is_float, _val = _extract_numeric_literal(stmt.value)
        if not is_num or not is_float:
            continue
        if EXCLUDE_PARAM_RE.search(name):
            continue
        seen.add(name)
        out.append(name)
    return out


def _save_arm_outputs(
    out_dir: Path,
    arm: str,
    target_n: int,
    records: list[dict[str, Any]],
    grids: list[np.ndarray],
    attempted_n: int,
    wall_time_s: float,
    workers: int,
    rejects: Counter[str],
    extra_stats: dict[str, Any] | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "samples.jsonl").open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    packed_grids = (
        np.stack(grids, axis=0).astype(np.uint8)
        if grids
        else np.zeros((0, 4096), dtype=np.uint8)
    )
    sample_ids = np.array([r["sample_id"] for r in records], dtype=str)
    np.savez_compressed(
        out_dir / "voxels.npz",
        packed_grids=packed_grids,
        sample_ids=sample_ids,
    )

    accepted_n = len(records)
    stats: dict[str, Any] = {
        "arm": arm,
        "target_n": int(target_n),
        "accepted_n": int(accepted_n),
        "attempted_n": int(attempted_n),
        "yield_rate": float(accepted_n / attempted_n) if attempted_n > 0 else 0.0,
        "wall_time_s": float(wall_time_s),
        "workers": int(workers),
        "samples_per_sec_total": float(accepted_n / wall_time_s) if wall_time_s > 0 else 0.0,
        "samples_per_sec_per_core": float(accepted_n / wall_time_s / workers) if (wall_time_s > 0 and workers > 0) else 0.0,
        "reject_reasons": dict(rejects.most_common()),
    }
    if extra_stats:
        stats.update(_to_jsonable(extra_stats))
    (out_dir / "gen_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Step 1: scale2400_monolithic
# ---------------------------------------------------------------------------

def _mono_worker(args: tuple[int, int, int, int, float, float]) -> dict[str, Any]:
    gen_idx, need_n, start_seed, max_attempts, norm_timeout, desc_timeout = args
    from baselines.monolithic.registry import (
        load_accepted_generators,
        normalize_monolithic_to_r100_and_round,
    )
    from compobrep.descriptors import (
        behavior_cell,
        classify_hard80_tiers_detailed,
        extract_brep_descriptors,
        extract_code_descriptors,
        voxelize_32,
    )

    gens = load_accepted_generators()
    gen_entry = gens[gen_idx]
    stem = str(gen_entry["stem"])
    meta = dict(gen_entry["meta"])
    regime = str(meta.get("seed_group", "unknown"))
    family_tag = str(meta.get("target_tier", "unknown"))
    base_name = str(meta.get("name", stem))

    records: list[dict[str, Any]] = []
    grids: list[np.ndarray] = []
    rejects: Counter[str] = Counter()
    attempted = 0
    t0 = time.perf_counter()

    seed = start_seed
    while len(records) < need_n and attempted < max_attempts:
        cur_seed = seed
        seed += 1
        attempted += 1

        try:
            raw_code, linear_params = _run_with_alarm(
                10.0, gen_entry["sample_part"], random.Random(cur_seed)
            )
            linear_params = [str(p) for p in (linear_params or [])]
        except _TaskTimeout:
            rejects["sample_part_timeout"] += 1
            continue
        except Exception as exc:
            rejects[f"sample_part_err:{type(exc).__name__}"] += 1
            continue

        try:
            code, res, rep = normalize_monolithic_to_r100_and_round(
                raw_code,
                linear_params,
                target_radius=100.0,
                timeout=norm_timeout,
            )
        except Exception as exc:
            rejects[f"normalize_exc:{type(exc).__name__}"] += 1
            continue

        if not rep.get("ok") or not res.valid or res.shape is None:
            stage = str(rep.get("stage", "unknown"))
            if stage in ("raw_exec", "scaled_exec"):
                err = str(rep.get("error") or res.error or "exec_fail")
                key = f"{stage}:{err.split(':')[0][:40]}"
            elif stage == "style":
                key = "style_fail"
            elif stage == "decoration_pre":
                key = f"deco_pre:{rep.get('decoration_label', 'unknown')}"
            elif stage == "done":
                reasons = []
                if not rep.get("pass_deco", False):
                    reasons.append(f"deco:{rep.get('decoration_label')}")
                if not rep.get("pass_r100", False):
                    reasons.append("r100_err")
                if not rep.get("pass_datum", False):
                    reasons.append("datum_gap")
                if not rep.get("style_ok", True):
                    reasons.append("style")
                key = "done_reject:" + ("+".join(reasons) if reasons else "other")
            else:
                key = f"stage:{stage}"
            rejects[key] += 1
            continue

        def _extract_all(shape_obj, code_str):
            geo_d = extract_brep_descriptors(shape_obj)
            if geo_d is None:
                return None, None, None, None, None, "geo_none"
            g32 = voxelize_32(shape_obj)
            if g32 is None or g32.shape != (32, 32, 32):
                return None, None, None, None, None, "vox_none"
            code_d = extract_code_descriptors(code_str)
            tiers_d = classify_hard80_tiers_detailed(geo_d, code_d)
            cell_t = behavior_cell(geo_d, code_d)
            return geo_d, g32, code_d, tiers_d, cell_t, None

        try:
            geo, grid32, code_desc, tiers, cell, err_tag = _run_with_alarm(
                desc_timeout, _extract_all, res.shape, code
            )
        except _TaskTimeout:
            rejects["desc_vox_timeout"] += 1
            continue
        except Exception as exc:
            rejects[f"desc_vox_exc:{type(exc).__name__}"] += 1
            continue

        if err_tag is not None:
            rejects[err_tag] += 1
            continue

        packed = np.packbits(grid32.reshape(-1)).astype(np.uint8)
        if packed.shape != (4096,):
            rejects["vox_bad_shape"] += 1
            continue

        records.append({
            "sample_id": f"mono_{stem}_s{cur_seed}",
            "arm": "scale2400_monolithic",
            "regime": regime,
            "family_tag": family_tag,
            "base_name": base_name,
            "feature_names": [],
            "code": code,
            "linear_params": linear_params,
            "r100_rel_err": float(rep["r100_rel_err"]),
            "datum_gap": float(rep["datum_origin_gap"]),
            "deco_label": str(rep["decoration_label"]),
            "geo": _to_jsonable(geo),
            "code_desc": _to_jsonable(code_desc),
            "hard80_strict": list(tiers["strict_tiers"]),
            "hard80_geo": list(tiers["geo_tiers"]),
            "behavior_cell": list(cell),
        })
        grids.append(packed)

    return {
        "gen_idx": gen_idx,
        "stem": stem,
        "regime": regime,
        "family_tag": family_tag,
        "records": records,
        "grids": grids,
        "attempted": attempted,
        "rejects": dict(rejects),
        "elapsed_s": time.perf_counter() - t0,
    }


def _load_r1_monolithic_reusable(gens: list[dict[str, Any]], r1_dir: Path) -> tuple[dict[str, list[tuple[dict[str, Any], np.ndarray, int]]], dict[str, Any]]:
    """Read runs/r1_monolithic read-only and group by generator stem."""
    samples_path = r1_dir / "samples.jsonl"
    voxels_path = r1_dir / "voxels.npz"
    stats_path = r1_dir / "gen_stats.json"
    if not (samples_path.is_file() and voxels_path.is_file() and stats_path.is_file()):
        return {}, {}

    r1_stats = json.loads(stats_path.read_text(encoding="utf-8"))
    with np.load(voxels_path, allow_pickle=False) as vz:
        packed_all = np.asarray(vz["packed_grids"], dtype=np.uint8)
        sids = [str(x) for x in vz["sample_ids"].tolist()]

    known_stems = sorted((str(g["stem"]) for g in gens), key=len, reverse=True)
    by_stem: dict[str, list[tuple[dict[str, Any], np.ndarray, int]]] = defaultdict(list)

    lines = [l for l in samples_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(lines) != len(packed_all):
        raise ValueError(f"r1_monolithic mismatch: {len(lines)} vs {len(packed_all)}")

    for idx, line in enumerate(lines):
        rec = json.loads(line)
        sid = str(rec["sample_id"])
        assert sid == sids[idx], f"sample_id mismatch at {idx}: {sid} vs {sids[idx]}"
        # sample_id format: mono_{stem}_s{seed}
        if not sid.startswith("mono_") or "_s" not in sid:
            raise ValueError(f"Unexpected sample_id: {sid}")
        body, seed_s = sid[5:].rsplit("_s", 1)
        if body not in known_stems:
            raise ValueError(f"Unknown generator stem {body} from {sid}")
        seed_int = int(seed_s)
        rec_copy = dict(rec)
        rec_copy["arm"] = "scale2400_monolithic"
        by_stem[body].append((rec_copy, packed_all[idx].copy(), seed_int))

    for stem in by_stem:
        by_stem[stem].sort(key=lambda x: x[2])
    return by_stem, r1_stats


def run_monolithic(args: argparse.Namespace) -> None:
    from baselines.monolithic.registry import load_accepted_generators

    gens = load_accepted_generators()
    n_gens = len(gens)
    per_gen = args.per_gen
    target_n = n_gens * per_gen
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reused_by_stem: dict[str, list[tuple[dict[str, Any], np.ndarray, int]]] = {}
    r1_stats: dict[str, Any] = {}
    if args.reuse_r1 and R1_MONO_DIR.is_dir():
        reused_by_stem, r1_stats = _load_r1_monolithic_reusable(gens, R1_MONO_DIR)

    r1_per_gen_map = {str(p["stem"]): p for p in (r1_stats.get("per_generator") or [])}
    tasks: list[tuple[int, int, int, int, float, float]] = []
    reused_records_by_idx: dict[int, list[dict[str, Any]]] = {}
    reused_grids_by_idx: dict[int, list[np.ndarray]] = {}
    reused_n_total = 0

    for i, g in enumerate(gens):
        stem = str(g["stem"])
        reused = reused_by_stem.get(stem, [])[:per_gen]
        reused_records_by_idx[i] = [x[0] for x in reused]
        reused_grids_by_idx[i] = [x[1] for x in reused]
        reused_n_total += len(reused)
        need_n = per_gen - len(reused)
        next_seed = (max(x[2] for x in reused) + 1) if reused else args.start_seed
        if need_n > 0:
            tasks.append((i, need_n, next_seed, args.max_attempts_per_gen, args.norm_timeout, args.desc_timeout))

    print(
        f"[scale2400_monolithic] n_gens={n_gens} per_gen={per_gen} target={target_n} "
        f"reused_r1={reused_n_total} new_tasks={len(tasks)} workers={args.workers}",
        flush=True,
    )

    new_results_by_idx: dict[int, dict[str, Any]] = {}
    t0 = time.perf_counter()
    if tasks:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=min(args.workers, len(tasks))) as pool:
            for res in pool.imap_unordered(_mono_worker, tasks):
                idx = res["gen_idx"]
                new_results_by_idx[idx] = res
                have = len(reused_records_by_idx[idx]) + len(res["records"])
                print(
                    f"  [gen {idx:02d}/{n_gens-1}] {res['stem']}: "
                    f"new={len(res['records'])} total={have}/{per_gen} "
                    f"new_att={res['attempted']} elapsed={res['elapsed_s']:.1f}s "
                    f"rejects={res['rejects']}",
                    flush=True,
                )
    new_wall_s = time.perf_counter() - t0

    # Assemble per-generator lists, then round-robin interleave across all 24 generators!
    gen_records: list[list[dict[str, Any]]] = []
    gen_grids: list[list[np.ndarray]] = []
    total_attempted = 0
    total_rejects: Counter[str] = Counter()
    per_gen_stats: list[dict[str, Any]] = []

    for i, g in enumerate(gens):
        stem = str(g["stem"])
        recs = list(reused_records_by_idx[i])
        grds = list(reused_grids_by_idx[i])
        r1_p = r1_per_gen_map.get(stem, {})
        r1_att = int(r1_p.get("attempted", len(recs)))
        r1_rej = dict(r1_p.get("rejects") or {})
        r1_el = float(r1_p.get("elapsed_s", 0.0))

        new_res = new_results_by_idx.get(i)
        new_att = int(new_res["attempted"]) if new_res else 0
        new_rej = dict(new_res["rejects"]) if new_res else {}
        new_el = float(new_res["elapsed_s"]) if new_res else 0.0
        if new_res:
            recs.extend(new_res["records"])
            grds.extend(new_res["grids"])

        comb_rej = Counter(r1_rej)
        comb_rej.update(new_rej)
        total_attempted += r1_att + new_att
        total_rejects.update(comb_rej)

        gen_records.append(recs)
        gen_grids.append(grds)
        per_gen_stats.append({
            "gen_idx": i,
            "stem": stem,
            "regime": str(g["meta"].get("seed_group", "unknown")),
            "family_tag": str(g["meta"].get("target_tier", "unknown")),
            "reused_r1": len(reused_records_by_idx[i]),
            "new_accepted": len(new_res["records"]) if new_res else 0,
            "accepted": len(recs),
            "r1_attempted": r1_att,
            "new_attempted": new_att,
            "attempted": r1_att + new_att,
            "r1_elapsed_s": round(r1_el, 3),
            "new_elapsed_s": round(new_el, 3),
            "rejects": dict(comb_rej),
        })

    # Round-robin interleave: k=0 across all 24, then k=1 across all 24, ...
    max_len = max((len(x) for x in gen_records), default=0)
    inter_records: list[dict[str, Any]] = []
    inter_grids: list[np.ndarray] = []
    for k in range(max_len):
        for i in range(n_gens):
            if k < len(gen_records[i]):
                inter_records.append(gen_records[i][k])
                inter_grids.append(gen_grids[i][k])

    r1_wall_s = float(r1_stats.get("wall_time_s", 0.0)) if reused_n_total > 0 else 0.0
    total_wall_s = r1_wall_s + new_wall_s

    _save_arm_outputs(
        out_dir=out_dir,
        arm="scale2400_monolithic",
        target_n=target_n,
        records=inter_records,
        grids=inter_grids,
        attempted_n=total_attempted,
        wall_time_s=total_wall_s,
        workers=args.workers,
        rejects=total_rejects,
        extra_stats={
            "interleaving": "round_robin_24_generators",
            "per_gen_target": per_gen,
            "n_generators": n_gens,
            "r1_reused_n": reused_n_total,
            "r1_reused_wall_time_s": r1_wall_s,
            "new_gen_wall_time_s": new_wall_s,
            "per_generator": per_gen_stats,
        },
    )
    print(
        f"[scale2400_monolithic] DONE accepted={len(inter_records)}/{target_n} "
        f"attempted={total_attempted} yield={len(inter_records)/max(total_attempted,1):.4f} "
        f"new_wall={new_wall_s:.2f}s total_wall={total_wall_s:.2f}s",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Step 2: scale2400_idiom_v2 raw generation on gm402-1
# ---------------------------------------------------------------------------

def _idiom_gen_worker(args: tuple[str, int, float]) -> dict[str, Any]:
    regime, seed, timeout_s = args
    if str(IDIOM_V2_DIR) not in sys.path:
        sys.path.insert(0, str(IDIOM_V2_DIR))
    import idiom_synth_v2 as v2

    t0 = time.perf_counter()
    try:
        res = _run_with_alarm(timeout_s, v2.synthesize_one, seed, regime)
    except _TaskTimeout:
        return {"ok": False, "regime": regime, "seed": seed, "reason": "timeout", "elapsed_s": time.perf_counter() - t0}
    except Exception as exc:
        return {
            "ok": False,
            "regime": regime,
            "seed": seed,
            "reason": f"exc:{type(exc).__name__}",
            "elapsed_s": time.perf_counter() - t0,
        }
    if res is None:
        return {"ok": False, "regime": regime, "seed": seed, "reason": "synthesize_none", "elapsed_s": time.perf_counter() - t0}

    return {
        "ok": True,
        "regime": regime,
        "seed": seed,
        "part_kind": str(res.get("part_kind", "unknown")),
        "stage_names": [str(s) for s in (res.get("stage_names") or [])],
        "code_nocomment": str(res["code_nocomment"]),
        "face_count": int(res.get("face_count", 0)),
        "curved_faces": int(res.get("curved_faces", 0)),
        "datum_origin_gap_v2": float(res.get("datum_origin_gap", 0.0)),
        "elapsed_s": time.perf_counter() - t0,
    }


def run_idiom_v2_gen(args: argparse.Namespace) -> None:
    if not IDIOM_V2_DIR.is_dir():
        raise FileNotFoundError(f"Missing read-only source dir: {IDIOM_V2_DIR}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "_raw_gm402_1.jsonl"
    raw_stats_path = out_dir / "_raw_gm402_1_stats.json"

    target_each = args.target_per_regime + args.buffer_per_regime
    regimes = [("sketch_extrude", 10000), ("industrial", 50000)]

    all_ok: list[dict[str, Any]] = []
    rejects: Counter[str] = Counter()
    per_regime_stats: dict[str, Any] = {}
    t_all = time.perf_counter()
    ctx = mp.get_context("spawn")

    with ctx.Pool(processes=args.workers) as pool:
        for regime, seed_base in regimes:
            t_reg = time.perf_counter()
            ok_items: list[dict[str, Any]] = []
            fail_seeds: list[dict[str, Any]] = []
            reg_rejects: Counter[str] = Counter()
            next_seed = seed_base
            attempted = 0
            max_attempts = target_each * 4

            print(
                f"[scale2400_idiom_v2:gen] regime={regime} target_raw={target_each} "
                f"seed_base={seed_base} workers={args.workers}",
                flush=True,
            )
            while len(ok_items) < target_each and attempted < max_attempts:
                need = target_each - len(ok_items)
                batch_sz = min(max(need + 8, args.workers), max_attempts - attempted, 128)
                batch = [(regime, next_seed + i, args.gen_timeout) for i in range(batch_sz)]
                next_seed += batch_sz
                attempted += batch_sz

                batch_results = pool.map(_idiom_gen_worker, batch)
                for item in batch_results:
                    if item["ok"]:
                        ok_items.append(item)
                    else:
                        reason = str(item["reason"])
                        reg_rejects[reason] += 1
                        rejects[f"{regime}:{reason}"] += 1
                        fail_seeds.append({"seed": int(item["seed"]), "reason": reason})
                if len(ok_items) % 256 < batch_sz or len(ok_items) >= target_each:
                    print(f"  [{regime}] ok={len(ok_items)}/{target_each} attempted={attempted}", flush=True)

            ok_items.sort(key=lambda d: int(d["seed"]))
            ok_items = ok_items[:target_each]
            last_seed_kept = int(ok_items[-1]["seed"]) if ok_items else None
            exact_attempted_to_last = (
                (last_seed_kept - seed_base + 1) if last_seed_kept is not None else attempted
            )
            fail_seeds_to_last = [f for f in fail_seeds if last_seed_kept is not None and f["seed"] <= last_seed_kept]
            all_ok.extend(ok_items)
            per_regime_stats[regime] = {
                "target_raw": target_each,
                "ok_raw": len(ok_items),
                "attempted_total_waves": attempted,
                "exact_attempted_to_last_kept": exact_attempted_to_last,
                "seed_base": seed_base,
                "last_seed_kept": last_seed_kept,
                "elapsed_s": time.perf_counter() - t_reg,
                "rejects": dict(reg_rejects),
                "fail_seeds_to_last": fail_seeds_to_last,
            }

    wall_s = time.perf_counter() - t_all
    with raw_path.open("w", encoding="utf-8") as fh:
        for item in all_ok:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    raw_stats = {
        "wall_time_s": wall_s,
        "workers": args.workers,
        "per_regime": per_regime_stats,
        "rejects": dict(rejects.most_common()),
        "total_ok_raw": len(all_ok),
    }
    raw_stats_path.write_text(json.dumps(raw_stats, indent=2) + "\n", encoding="utf-8")
    print(f"[scale2400_idiom_v2:gen] DONE raw_ok={len(all_ok)} wall={wall_s:.2f}s saved={raw_path}", flush=True)


# ---------------------------------------------------------------------------
# Step 3: scale2400_idiom_v2 official witness + descriptors on gm402-4
# ---------------------------------------------------------------------------

def _idiom_eval_worker(args: tuple[dict[str, Any], float, float]) -> dict[str, Any]:
    item, exec_timeout, desc_timeout = args
    from compobrep.descriptors import (
        behavior_cell,
        classify_hard80_tiers_detailed,
        extract_brep_descriptors,
        extract_code_descriptors,
        voxelize_32,
    )
    from compobrep.witness import (
        audit_decorations,
        exec_cadquery_isolated,
        measure_r100_metrics,
    )

    code = str(item["code_nocomment"])
    regime = str(item["regime"])
    seed = int(item["seed"])

    res = exec_cadquery_isolated(code, timeout=exec_timeout, keep_shape=True)
    if not res.valid or res.shape is None:
        err = str(res.error or "exec_fail")
        return {"ok": False, "regime": regime, "seed": seed, "reason": f"exec:{err.split(':')[0][:40]}"}

    def _measure_and_extract():
        m = measure_r100_metrics(res.shape, res.bbox)
        r100_rel_err = abs(float(m["r100_amax"]) - 100.0) / 100.0
        datum_gap = float(m["datum_origin_gap"])
        deco_label = audit_decorations(code)
        geo_d = extract_brep_descriptors(res.shape)
        if geo_d is None:
            return None, "geo_none"
        g32 = voxelize_32(res.shape)
        if g32 is None or g32.shape != (32, 32, 32):
            return None, "vox_none"
        packed = np.packbits(g32.reshape(-1)).astype(np.uint8)
        if packed.shape != (4096,):
            return None, "vox_bad_shape"
        code_d = extract_code_descriptors(code)
        tiers_d = classify_hard80_tiers_detailed(geo_d, code_d)
        cell_t = behavior_cell(geo_d, code_d)
        return (r100_rel_err, datum_gap, deco_label, geo_d, packed, code_d, tiers_d, cell_t), None

    try:
        payload, err_tag = _run_with_alarm(desc_timeout, _measure_and_extract)
    except _TaskTimeout:
        return {"ok": False, "regime": regime, "seed": seed, "reason": "desc_vox_timeout"}
    except Exception as exc:
        return {"ok": False, "regime": regime, "seed": seed, "reason": f"desc_vox_exc:{type(exc).__name__}"}

    if err_tag is not None or payload is None:
        return {"ok": False, "regime": regime, "seed": seed, "reason": str(err_tag or "unknown")}

    r100_rel_err, datum_gap, deco_label, geo, packed, code_desc, tiers, cell = payload
    stage_names = [str(s) for s in (item.get("stage_names") or [])]
    base_name = stage_names[0] if stage_names else str(item.get("part_kind", "unknown"))
    feature_names = stage_names[1:] if len(stage_names) > 1 else []
    linear_params = extract_linear_params_from_code(code)

    rec = {
        "sample_id": f"idiomv2_{regime}_s{seed}",
        "arm": "scale2400_idiom_v2",
        "regime": regime,
        "family_tag": str(item.get("part_kind", "unknown")),
        "base_name": base_name,
        "feature_names": feature_names,
        "code": code,
        "linear_params": linear_params,
        "r100_rel_err": float(r100_rel_err),
        "datum_gap": float(datum_gap),
        "deco_label": str(deco_label),
        "geo": _to_jsonable(geo),
        "code_desc": _to_jsonable(code_desc),
        "hard80_strict": list(tiers["strict_tiers"]),
        "hard80_geo": list(tiers["geo_tiers"]),
        "behavior_cell": list(cell),
    }
    return {"ok": True, "regime": regime, "seed": seed, "record": rec, "packed": packed}


def run_idiom_v2_eval(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    raw_path = out_dir / "_raw_gm402_1.jsonl"
    raw_stats_path = out_dir / "_raw_gm402_1_stats.json"
    if not raw_path.is_file():
        raise FileNotFoundError(f"Missing raw file from gm402-1: {raw_path}")

    raw_items = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    raw_stats = json.loads(raw_stats_path.read_text(encoding="utf-8")) if raw_stats_path.is_file() else {}
    print(f"[scale2400_idiom_v2:eval] loaded {len(raw_items)} raw candidates, workers={args.workers}", flush=True)

    t0 = time.perf_counter()
    tasks = [(item, args.exec_timeout, args.desc_timeout) for item in raw_items]
    eval_results: list[dict[str, Any]] = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_idiom_eval_worker, tasks), 1):
            eval_results.append(res)
            if i % 250 == 0 or i == len(tasks):
                print(f"  [eval] {i}/{len(tasks)} done ({time.perf_counter() - t0:.1f}s)", flush=True)
    eval_wall_s = time.perf_counter() - t0

    eval_results.sort(key=lambda d: (0 if d["regime"] == "sketch_extrude" else 1, int(d["seed"])))
    by_regime: dict[str, list[tuple[dict[str, Any], np.ndarray]]] = {"sketch_extrude": [], "industrial": []}
    eval_rejects: Counter[str] = Counter()
    last_eval_seed: dict[str, int] = {}
    eval_attempted_per_regime: Counter[str] = Counter()

    for res in eval_results:
        reg = res["regime"]
        if len(by_regime[reg]) >= args.target_per_regime:
            continue
        eval_attempted_per_regime[reg] += 1
        last_eval_seed[reg] = int(res["seed"])
        if not res["ok"]:
            eval_rejects[f"eval:{res['reason']}"] += 1
            continue
        by_regime[reg].append((res["record"], res["packed"]))

    # Interleave 50/50 round-robin across sketch_extrude and industrial!
    se_list = by_regime["sketch_extrude"]
    ind_list = by_regime["industrial"]
    records: list[dict[str, Any]] = []
    grids: list[np.ndarray] = []
    for k in range(max(len(se_list), len(ind_list))):
        if k < len(se_list):
            records.append(se_list[k][0])
            grids.append(se_list[k][1])
        if k < len(ind_list):
            records.append(ind_list[k][0])
            grids.append(ind_list[k][1])

    # Exact total attempted count through last_eval_seed per regime
    gen_wall_s = float(raw_stats.get("wall_time_s", 0.0))
    gen_workers = int(raw_stats.get("workers", 16))
    per_reg = raw_stats.get("per_regime", {})
    total_attempted = 0
    combined_rejects: Counter[str] = Counter(eval_rejects)
    for reg in ("sketch_extrude", "industrial"):
        rinfo = per_reg.get(reg) or {}
        seed_base = int(rinfo.get("seed_base", 0))
        lseed = last_eval_seed.get(reg)
        if lseed is not None and seed_base > 0:
            exact_att = lseed - seed_base + 1
            total_attempted += exact_att
            for fs in (rinfo.get("fail_seeds_to_last") or []):
                if int(fs["seed"]) <= lseed:
                    combined_rejects[f"gen:{reg}:{fs['reason']}"] += 1
        else:
            total_attempted += int(eval_attempted_per_regime[reg])

    gen_ok_total = int(raw_stats.get("total_ok_raw", len(raw_items)))
    scaled_gen_wall_s = (
        gen_wall_s * (sum(eval_attempted_per_regime.values()) / max(gen_ok_total, 1))
        if gen_wall_s > 0
        else 0.0
    )

    _save_arm_outputs(
        out_dir=out_dir,
        arm="scale2400_idiom_v2",
        target_n=args.target_per_regime * 2,
        records=records,
        grids=grids,
        attempted_n=total_attempted,
        wall_time_s=scaled_gen_wall_s + eval_wall_s,
        workers=gen_workers,
        rejects=combined_rejects,
        extra_stats={
            "interleaving": "round_robin_50_50_regimes",
            "gen_wall_time_s_full_buffer": gen_wall_s,
            "gen_wall_time_s_scaled_target": scaled_gen_wall_s,
            "eval_wall_time_s": eval_wall_s,
            "total_wall_time_s_raw": gen_wall_s + eval_wall_s,
            "gen_workers": gen_workers,
            "eval_workers": args.workers,
            "kept_per_regime": {k: len(v) for k, v in by_regime.items()},
            "eval_attempted_per_regime": dict(eval_attempted_per_regime),
            "last_eval_seed_per_regime": last_eval_seed,
            "gen_raw_stats_per_regime": {
                k: {kk: vv for kk, vv in v.items() if kk != "fail_seeds_to_last"}
                for k, v in per_reg.items()
            },
        },
    )
    print(
        f"[scale2400_idiom_v2:eval] DONE accepted={len(records)}/{args.target_per_regime*2} "
        f"kept={ {k: len(v) for k, v in by_regime.items()} } attempted={total_attempted} "
        f"yield={len(records)/max(total_attempted,1):.4f} "
        f"gen_wall_scaled={scaled_gen_wall_s:.2f}s eval_wall={eval_wall_s:.2f}s",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Step 4: Exact Scaling Curves (N in [100, 300, 600, 1200, 2400])
# ---------------------------------------------------------------------------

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
    sym = 0.5 * (K + K.T)
    eigvals = np.clip(np.linalg.eigvalsh(sym), 0.0, None)
    s = float(eigvals.sum())
    if s <= 1e-12:
        return 0.0
    p = eigvals / s
    nz = p[p > 1e-15]
    return float(np.exp(-np.sum(nz * np.log(nz))))


def _vendi_from_kernel(K: np.ndarray) -> float:
    n = K.shape[0]
    if n <= 1:
        return float(n)
    sym = 0.5 * (K.astype(np.float64) + K.astype(np.float64).T)
    eigvals = np.clip(np.linalg.eigvalsh(sym), 0.0, None)
    s = float(eigvals.sum())
    if s <= 1e-12:
        return 0.0
    p = eigvals / s
    nz = p[p > 1e-15]
    return float(np.exp(-np.sum(nz * np.log(nz))))


def _is_pure_const_assign(stmt: ast.stmt) -> bool:
    """True for simple numeric/bool/str literal parameter declarations (e.g. L = 10.0)."""
    if isinstance(stmt, ast.Assign):
        val = stmt.value
    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        val = stmt.value
    else:
        return False
    if isinstance(val, ast.Constant):
        return True
    if isinstance(val, ast.UnaryOp) and isinstance(val.op, (ast.USub, ast.UAdd)) and isinstance(val.operand, ast.Constant):
        return True
    return False


def _extract_canonical_modeling_stmt_3grams(code: str) -> list[str]:
    """Extract consecutive 3-grams of canonicalized modeling statements.

    Uses compobrep.descriptors._TemplateCanonicalizer (same identifier/literal
    canonicalization used by canonical_ast_hash). Skips imports, docstrings,
    pass, and pure literal parameter assignments; recurses into function/class
    bodies so helper methods and build_part() internals are included in order.
    """
    from compobrep.descriptors import _TemplateCanonicalizer
    import hashlib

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
                # Include control-flow header skeleton if it has a body, then recurse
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
    if len(canon_stmts) < 3:
        return []
    return [f"{canon_stmts[i]}|{canon_stmts[i+1]}|{canon_stmts[i+2]}" for i in range(len(canon_stmts) - 2)]


def _compute_oh48_batched(grids_a: np.ndarray, grids_b: np.ndarray, chunk_a: int = 64, label: str = "") -> np.ndarray:
    from compobrep.descriptors import _oh_perms

    a = np.unpackbits(grids_a.reshape(len(grids_a), -1), axis=1).astype(np.float32)
    b = np.unpackbits(grids_b.reshape(len(grids_b), -1), axis=1).astype(np.float32)
    n_a, n_b = len(a), len(b)
    perms = _oh_perms(32)
    ca = a.sum(axis=1)
    cb = b.sum(axis=1)
    b_t = np.ascontiguousarray(b.T)
    out = np.zeros((n_a, n_b), dtype=np.float32)

    t0 = time.perf_counter()
    n_chunks = (n_a + chunk_a - 1) // chunk_a
    for ci, s in enumerate(range(0, n_a, chunk_a), 1):
        e = min(n_a, s + chunk_a)
        a_sub = a[s:e]
        ca_sub = ca[s:e]
        best = np.zeros((e - s, n_b), dtype=np.float32)
        for perm in perms:
            inter = a_sub[:, perm] @ b_t
            union = ca_sub[:, None] + cb[None, :] - inter
            np.maximum(best, inter / np.maximum(union, 1.0), out=best)
        out[s:e] = best
        if ci % 8 == 0 or ci == n_chunks:
            el = time.perf_counter() - t0
            print(f"    [{label}] chunk {ci}/{n_chunks} ({el:.1f}s)", flush=True)
    return out


def _evaluate_arm_curves(
    arm_name: str,
    arm_dir: Path,
    checkpoints: list[int],
    desc_keys: list[str],
    bench_packed: np.ndarray,
    bench_ast_hashes: set[str],
) -> dict[str, Any]:
    samples_path = arm_dir / "samples.jsonl"
    voxels_path = arm_dir / "voxels.npz"
    stats_path = arm_dir / "gen_stats.json"

    records = [json.loads(l) for l in samples_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    with np.load(voxels_path, allow_pickle=False) as vz:
        packed = np.asarray(vz["packed_grids"], dtype=np.uint8)
    gen_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
    n_max = len(records)
    assert n_max == len(packed), f"{arm_name}: {n_max} vs {len(packed)}"

    print(f"[curves:{arm_name}] N={n_max}, computing AST hashes / 3-grams / descriptors...", flush=True)
    t_prep = time.perf_counter()
    ast_hashes = [str((r.get("code_desc") or {}).get("canonical_ast_hash", "")) for r in records]
    cells = [tuple(str(x) for x in r["behavior_cell"]) for r in records]
    stmt_3grams = [_extract_canonical_modeling_stmt_3grams(r["code"]) for r in records]
    ast_leak_flags = np.array([bool(h and h in bench_ast_hashes) for h in ast_hashes], dtype=bool)

    desc_mat = np.zeros((n_max, len(desc_keys)), dtype=np.float32)
    for i, r in enumerate(records):
        g = r.get("geo") or {}
        for j, k in enumerate(desc_keys):
            desc_mat[i, j] = float(g.get(k, 0.0))
    print(f"  [{arm_name}] prep done in {time.perf_counter() - t_prep:.1f}s", flush=True)

    print(f"[curves:{arm_name}] computing exact all-pairs Oh48 IoU32 ({n_max}x{n_max})...", flush=True)
    t_self = time.perf_counter()
    iou_mat = _compute_oh48_batched(packed, packed, chunk_a=64, label=f"{arm_name}:self")
    iou_sym = 0.5 * (iou_mat + iou_mat.T)
    np.fill_diagonal(iou_sym, 1.0)
    self_s = time.perf_counter() - t_self

    print(f"[curves:{arm_name}] computing exact cross Oh48 IoU32 ({len(bench_packed)}x{n_max}) vs bench1k...", flush=True)
    t_cross = time.perf_counter()
    cross_mat = _compute_oh48_batched(bench_packed, packed, chunk_a=64, label=f"{arm_name}:bench1k")
    s2b_max = cross_mat.max(axis=0)  # (n_max,)
    cross_s = time.perf_counter() - t_cross

    curve_points: list[dict[str, Any]] = []
    for cp in checkpoints:
        if cp > n_max:
            continue
        sub_ast = ast_hashes[:cp]
        uniq_ast = len({h for h in sub_ast if h})

        tot_3g = 0
        uniq_3g_set: set[str] = set()
        for g_list in stmt_3grams[:cp]:
            tot_3g += len(g_list)
            uniq_3g_set.update(g_list)

        cell_counts = Counter(cells[:cp])
        sub_iou = iou_sym[:cp, :cp].copy()
        np.fill_diagonal(sub_iou, -1.0)
        nn_iou = sub_iou.max(axis=1) if cp > 1 else np.zeros(cp, dtype=np.float32)

        vendi_desc = _compute_vendi_desc(desc_mat[:cp])
        vendi_iou = _vendi_from_kernel(iou_sym[:cp, :cp])

        sub_s2b = s2b_max[:cp]
        sub_ast_leak = ast_leak_flags[:cp]
        geo_leak_mask = sub_s2b >= 0.95
        union_leak_mask = geo_leak_mask | sub_ast_leak

        reg_counts = dict(Counter(str(r.get("regime", "unknown")) for r in records[:cp]))
        n_distinct_bases = len({str(r.get("base_name", "")) for r in records[:cp]})

        pt = {
            "n": int(cp),
            "uniq_ast_hashes": int(uniq_ast),
            "uniq_ast_ratio": float(uniq_ast / cp),
            "stmt_3gram_uniq": int(len(uniq_3g_set)),
            "stmt_3gram_total": int(tot_3g),
            "stmt_3gram_uniq_ratio": float(len(uniq_3g_set) / tot_3g) if tot_3g > 0 else 0.0,
            "uniq_behavior_cells": int(len(cell_counts)),
            "behavior_cell_entropy": float(_shannon_entropy(cell_counts)),
            "nn_iou32_med": float(np.median(nn_iou)),
            "nn_iou32_mean": float(np.mean(nn_iou)),
            "nn_iou32_p90": float(np.quantile(nn_iou, 0.90)),
            "nn_iou32_max": float(np.max(nn_iou)),
            "near_dup_rate_85": float((nn_iou >= 0.85).mean()),
            "near_dup_rate_90": float((nn_iou >= 0.90).mean()),
            "vendi_desc": float(vendi_desc),
            "vendi_iou": float(vendi_iou),
            "strict_leak_clones_95": int(union_leak_mask.sum()),
            "strict_leak_clones_95_geo": int(geo_leak_mask.sum()),
            "strict_leak_clones_95_ast": int(sub_ast_leak.sum()),
            "synth_to_bench1k_max_iou_p95": float(np.quantile(sub_s2b, 0.95)),
            "synth_to_bench1k_max_iou_max": float(np.max(sub_s2b)),
            "regime_counts": reg_counts,
            "n_distinct_base_names": int(n_distinct_bases),
        }
        curve_points.append(pt)
        print(
            f"  [{arm_name} N={cp:4d}] uniq_ast={uniq_ast} ({pt['uniq_ast_ratio']:.4f}) "
            f"3g_uniq={pt['stmt_3gram_uniq_ratio']:.4f} cells={pt['uniq_behavior_cells']} "
            f"H={pt['behavior_cell_entropy']:.3f} nn_med={pt['nn_iou32_med']:.3f} "
            f"nn_p90={pt['nn_iou32_p90']:.3f} dup85={pt['near_dup_rate_85']:.3f} "
            f"dup90={pt['near_dup_rate_90']:.3f} vendi={pt['vendi_desc']:.2f} "
            f"leak95={pt['strict_leak_clones_95']} (geo={pt['strict_leak_clones_95_geo']}, ast={pt['strict_leak_clones_95_ast']})",
            flush=True,
        )

    return {
        "arm": arm_name,
        "arm_dir": str(arm_dir),
        "n_total": int(n_max),
        "gen_stats_summary": {
            "accepted_n": gen_stats.get("accepted_n"),
            "attempted_n": gen_stats.get("attempted_n"),
            "yield_rate": gen_stats.get("yield_rate"),
            "wall_time_s": gen_stats.get("wall_time_s"),
            "workers": gen_stats.get("workers"),
            "samples_per_sec_total": gen_stats.get("samples_per_sec_total"),
            "interleaving": gen_stats.get("interleaving"),
        },
        "eval_timing_s": {"self_oh48": round(self_s, 2), "bench1k_cross_oh48": round(cross_s, 2)},
        "checkpoints": curve_points,
    }


def run_curves(args: argparse.Namespace) -> None:
    checkpoints = [int(x) for x in args.checkpoints.split(",") if x.strip()]
    out_path = Path(args.out_curves)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with np.load(DEFAULT_BENCH_VOXELS, allow_pickle=True) as bz:
        desc_keys = [str(k) for k in bz["desc_keys"].tolist()]

    with np.load(DEFAULT_CLONE_NPZ, allow_pickle=False) as cz:
        bench_packed = np.asarray(cz["packed_grids"], dtype=np.uint8)
    clone_meta = json.loads(DEFAULT_CLONE_JSON.read_text(encoding="utf-8"))
    bench_ast_hashes = set(clone_meta.get("canonical_ast_hashes") or [])
    print(
        f"[curves] loaded bench1k clone index: M={len(bench_packed)} "
        f"uniq_ast_hashes={len(bench_ast_hashes)} desc_keys={len(desc_keys)}",
        flush=True,
    )

    arm_specs = [
        ("scale2400_monolithic", Path(args.mono_dir)),
        ("scale2400_idiom_v2", Path(args.idiom_dir)),
    ]
    arms_out: dict[str, Any] = {}
    for name, adir in arm_specs:
        arms_out[name] = _evaluate_arm_curves(
            name, adir, checkpoints, desc_keys, bench_packed, bench_ast_hashes
        )

    summary = {
        "checkpoints": checkpoints,
        "bench1k_clone_index": {
            "npz": str(DEFAULT_CLONE_NPZ),
            "json": str(DEFAULT_CLONE_JSON),
            "n_bench_grids": int(len(bench_packed)),
            "n_bench_ast_hashes": int(len(bench_ast_hashes)),
        },
        "stmt_3gram_definition": (
            "Consecutive 3-grams of canonicalized modeling statements (ast.dump after "
            "compobrep.descriptors._TemplateCanonicalizer; skips imports, docstrings, pass, "
            "and pure literal parameter assignments; recurses into defs/classes/control flow)."
        ),
        "strict_leak_clones_95_definition": (
            "Count of samples in prefix [:N] with max Oh48 IoU32 vs bench1k >= 0.95 "
            "OR exact canonical_ast_hash match in bench1k_strict_clone_index.json."
        ),
        "arms": arms_out,
    }
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[curves] SAVED {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["monolithic", "idiom_v2_gen", "idiom_v2_eval", "curves"], required=True)
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--per-gen", type=int, default=100)
    parser.add_argument("--start-seed", type=int, default=100)
    parser.add_argument("--max-attempts-per-gen", type=int, default=400)
    parser.add_argument("--reuse-r1", action="store_true", default=True)
    parser.add_argument("--no-reuse-r1", dest="reuse_r1", action="store_false")
    parser.add_argument("--norm-timeout", type=float, default=20.0)
    parser.add_argument("--gen-timeout", type=float, default=25.0)
    parser.add_argument("--exec-timeout", type=float, default=20.0)
    parser.add_argument("--desc-timeout", type=float, default=45.0)
    parser.add_argument("--target-per-regime", type=int, default=1200)
    parser.add_argument("--buffer-per-regime", type=int, default=60)
    parser.add_argument("--mono-dir", default=str(PROJECT_ROOT / "runs" / "scale2400_monolithic"))
    parser.add_argument("--idiom-dir", default=str(PROJECT_ROOT / "runs" / "scale2400_idiom_v2"))
    parser.add_argument("--checkpoints", default="100,300,600,1200,2400")
    parser.add_argument("--out-curves", default=str(PROJECT_ROOT / "data" / "baselines_scale2400_curves.json"))
    args = parser.parse_args()

    if args.step == "monolithic":
        if not args.out_dir:
            args.out_dir = str(PROJECT_ROOT / "runs" / "scale2400_monolithic")
        run_monolithic(args)
    elif args.step == "idiom_v2_gen":
        if not args.out_dir:
            args.out_dir = str(PROJECT_ROOT / "runs" / "scale2400_idiom_v2")
        run_idiom_v2_gen(args)
    elif args.step == "idiom_v2_eval":
        if not args.out_dir:
            args.out_dir = str(PROJECT_ROOT / "runs" / "scale2400_idiom_v2")
        run_idiom_v2_eval(args)
    elif args.step == "curves":
        run_curves(args)


if __name__ == "__main__":
    main()
