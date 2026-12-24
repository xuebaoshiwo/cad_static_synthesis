"""Run Round-1 baseline arms (r1_monolithic and r1_idiom_v2) with exact shared schema.

Usage:
  1. Arm 2 (r1_monolithic) on gm402-4:
     /shared/envs/cadquery_sandbox/bin/python scripts/run_baseline_arms.py \
         --arm monolithic --workers 20 --per-gen 25 --out-dir runs/r1_monolithic

  2. Arm 1 (r1_idiom_v2) generation on gm402-1 (READ-ONLY /tmp/synth_poc_20261215):
     /shared/envs/cadquery_sandbox/bin/python scripts/run_baseline_arms.py \
         --arm idiom_v2_gen --workers 16 --target-per-regime 300 --buffer-per-regime 40 \
         --out-dir runs/r1_idiom_v2

  3. Arm 1 (r1_idiom_v2) official evaluation/descriptors on gm402-4:
     /shared/envs/cadquery_sandbox/bin/python scripts/run_baseline_arms.py \
         --arm idiom_v2_eval --workers 20 --target-per-regime 300 \
         --out-dir runs/r1_idiom_v2
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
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
    """Return (is_numeric, is_float_like, value)."""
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
    """Extract top-level float variable names, excluding count/angle/index-like names."""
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


# ---------------------------------------------------------------------------
# Arm 2: r1_monolithic
# ---------------------------------------------------------------------------

def _mono_worker(args: tuple[int, int, int, int, float, float]) -> dict[str, Any]:
    gen_idx, per_gen, start_seed, max_attempts, norm_timeout, desc_timeout = args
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
    while len(records) < per_gen and attempted < max_attempts:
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

        sample_id = f"mono_{stem}_s{cur_seed}"
        records.append({
            "sample_id": sample_id,
            "arm": "r1_monolithic",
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
    samples_path = out_dir / "samples.jsonl"
    with samples_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if grids:
        packed_grids = np.stack(grids, axis=0).astype(np.uint8)
    else:
        packed_grids = np.zeros((0, 4096), dtype=np.uint8)
    sample_ids = np.array([r["sample_id"] for r in records], dtype=str)
    np.savez_compressed(
        out_dir / "voxels.npz",
        packed_grids=packed_grids,
        sample_ids=sample_ids,
    )

    accepted_n = len(records)
    yield_rate = float(accepted_n / attempted_n) if attempted_n > 0 else 0.0
    sps_total = float(accepted_n / wall_time_s) if wall_time_s > 0 else 0.0
    sps_per_core = float(sps_total / workers) if workers > 0 else 0.0
    stats: dict[str, Any] = {
        "arm": arm,
        "target_n": int(target_n),
        "accepted_n": int(accepted_n),
        "attempted_n": int(attempted_n),
        "yield_rate": yield_rate,
        "wall_time_s": float(wall_time_s),
        "workers": int(workers),
        "samples_per_sec_total": sps_total,
        "samples_per_sec_per_core": sps_per_core,
        "reject_reasons": dict(rejects.most_common()),
    }
    if extra_stats:
        stats.update(_to_jsonable(extra_stats))
    (out_dir / "gen_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def run_monolithic(args: argparse.Namespace) -> None:
    from baselines.monolithic.registry import load_accepted_generators

    gens = load_accepted_generators()
    n_gens = len(gens)
    target_n = n_gens * args.per_gen
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[r1_monolithic] loaded {n_gens} generators, per_gen={args.per_gen}, target_n={target_n}, workers={args.workers}", flush=True)

    tasks = [
        (i, args.per_gen, args.start_seed, args.max_attempts_per_gen, args.norm_timeout, args.desc_timeout)
        for i in range(n_gens)
    ]

    t0 = time.perf_counter()
    results_by_idx: dict[int, dict[str, Any]] = {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers) as pool:
        for res in pool.imap_unordered(_mono_worker, tasks):
            idx = res["gen_idx"]
            results_by_idx[idx] = res
            print(
                f"  [gen {idx:02d}/{n_gens-1}] {res['stem']}: "
                f"accepted={len(res['records'])}/{args.per_gen} "
                f"attempted={res['attempted']} elapsed={res['elapsed_s']:.1f}s "
                f"rejects={res['rejects']}",
                flush=True,
            )
    wall_s = time.perf_counter() - t0

    all_records: list[dict[str, Any]] = []
    all_grids: list[np.ndarray] = []
    total_attempted = 0
    total_rejects: Counter[str] = Counter()
    per_gen_stats: list[dict[str, Any]] = []
    for i in range(n_gens):
        res = results_by_idx[i]
        all_records.extend(res["records"])
        all_grids.extend(res["grids"])
        total_attempted += res["attempted"]
        total_rejects.update(res["rejects"])
        per_gen_stats.append({
            "gen_idx": i,
            "stem": res["stem"],
            "regime": res["regime"],
            "family_tag": res["family_tag"],
            "accepted": len(res["records"]),
            "attempted": res["attempted"],
            "elapsed_s": round(res["elapsed_s"], 3),
            "rejects": res["rejects"],
        })

    _save_arm_outputs(
        out_dir=out_dir,
        arm="r1_monolithic",
        target_n=target_n,
        records=all_records,
        grids=all_grids,
        attempted_n=total_attempted,
        wall_time_s=wall_s,
        workers=args.workers,
        rejects=total_rejects,
        extra_stats={"per_generator": per_gen_stats},
    )
    print(
        f"[r1_monolithic] DONE accepted={len(all_records)}/{target_n} "
        f"attempted={total_attempted} yield={len(all_records)/max(total_attempted,1):.4f} "
        f"wall={wall_s:.2f}s sps={len(all_records)/max(wall_s,1e-6):.3f}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Arm 1: r1_idiom_v2 (Stage A on gm402-1, Stage B on gm402-4)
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

    stage_names = [str(s) for s in (res.get("stage_names") or [])]
    return {
        "ok": True,
        "regime": regime,
        "seed": seed,
        "part_kind": str(res.get("part_kind", "unknown")),
        "stage_names": stage_names,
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
            reg_rejects: Counter[str] = Counter()
            next_seed = seed_base
            attempted = 0
            max_attempts = target_each * 4

            print(f"[r1_idiom_v2:gen] regime={regime} target_raw={target_each} seed_base={seed_base} workers={args.workers}", flush=True)
            # Submit in waves to avoid excessive overshooting
            while len(ok_items) < target_each and attempted < max_attempts:
                need = target_each - len(ok_items)
                batch_sz = min(max(need + 8, args.workers), max_attempts - attempted, 64)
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
                print(f"  [{regime}] ok={len(ok_items)}/{target_each} attempted={attempted}", flush=True)

            ok_items.sort(key=lambda d: int(d["seed"]))
            ok_items = ok_items[:target_each]
            # Count exact attempts through the last kept seed for accurate yield reporting
            all_ok.extend(ok_items)
            per_regime_stats[regime] = {
                "target_raw": target_each,
                "ok_raw": len(ok_items),
                "attempted_total_waves": attempted,
                "seed_base": seed_base,
                "last_seed_kept": ok_items[-1]["seed"] if ok_items else None,
                "elapsed_s": time.perf_counter() - t_reg,
                "rejects": dict(reg_rejects),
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
    print(f"[r1_idiom_v2:gen] DONE raw_ok={len(all_ok)} wall={wall_s:.2f}s saved={raw_path}", flush=True)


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
        "arm": "r1_idiom_v2",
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
    print(f"[r1_idiom_v2:eval] loaded {len(raw_items)} raw candidates, workers={args.workers}", flush=True)

    t0 = time.perf_counter()
    tasks = [(item, args.exec_timeout, args.desc_timeout) for item in raw_items]
    eval_results: list[dict[str, Any]] = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_idiom_eval_worker, tasks), 1):
            eval_results.append(res)
            if i % 100 == 0 or i == len(tasks):
                print(f"  [eval] {i}/{len(tasks)} done", flush=True)
    eval_wall_s = time.perf_counter() - t0

    # Deterministic selection: first target_per_regime accepted per regime in seed order
    eval_results.sort(key=lambda d: (0 if d["regime"] == "sketch_extrude" else 1, int(d["seed"])))
    records: list[dict[str, Any]] = []
    grids: list[np.ndarray] = []
    eval_rejects: Counter[str] = Counter()
    kept_per_regime: Counter[str] = Counter()
    raw_eval_attempted_per_regime: Counter[str] = Counter()

    for res in eval_results:
        reg = res["regime"]
        if kept_per_regime[reg] >= args.target_per_regime:
            continue
        raw_eval_attempted_per_regime[reg] += 1
        if not res["ok"]:
            eval_rejects[f"eval:{res['reason']}"] += 1
            continue
        records.append(res["record"])
        grids.append(res["packed"])
        kept_per_regime[reg] += 1

    # Combine generation rejects (scaled proportionally from raw attempts) + eval rejects
    gen_wall_s = float(raw_stats.get("wall_time_s", 0.0))
    gen_workers = int(raw_stats.get("workers", 16))
    per_reg = raw_stats.get("per_regime", {})
    total_attempted = 0
    combined_rejects: Counter[str] = Counter(eval_rejects)
    for reg, reg_info in per_reg.items():
        # Exact count of evaluated candidates in [seed_base, last_eval_seed]
        eval_att = int(raw_eval_attempted_per_regime[reg])
        reg_rejects = reg_info.get("rejects") or {}
        if not reg_rejects:
            total_attempted += eval_att
        else:
            raw_ok = int(reg_info.get("ok_raw", 0))
            att_waves = int(reg_info.get("attempted_total_waves", 0))
            est_gen_att = int(round(att_waves * (eval_att / max(raw_ok, 1))))
            total_attempted += max(est_gen_att, eval_att)
        for k, v in reg_rejects.items():
            combined_rejects[f"gen:{reg}:{k}"] += int(v)

    total_wall_s = gen_wall_s + eval_wall_s if gen_wall_s > 0 else eval_wall_s
    # Note: generation wall time on gm402-1 is the primary throughput metric
    gen_ok_total = int(raw_stats.get("total_ok_raw", len(raw_items)))
    scaled_gen_wall_s = gen_wall_s * (sum(raw_eval_attempted_per_regime.values()) / max(gen_ok_total, 1)) if gen_wall_s > 0 else 0.0

    _save_arm_outputs(
        out_dir=out_dir,
        arm="r1_idiom_v2",
        target_n=args.target_per_regime * 2,
        records=records,
        grids=grids,
        attempted_n=total_attempted,
        wall_time_s=scaled_gen_wall_s + eval_wall_s,
        workers=gen_workers,
        rejects=combined_rejects,
        extra_stats={
            "gen_wall_time_s_full_buffer": gen_wall_s,
            "gen_wall_time_s_scaled_600": scaled_gen_wall_s,
            "eval_wall_time_s": eval_wall_s,
            "total_wall_time_s_raw": total_wall_s,
            "gen_workers": gen_workers,
            "eval_workers": args.workers,
            "kept_per_regime": dict(kept_per_regime),
            "raw_eval_attempted_per_regime": dict(raw_eval_attempted_per_regime),
            "gen_raw_stats_per_regime": per_reg,
        },
    )
    print(
        f"[r1_idiom_v2:eval] DONE accepted={len(records)}/{args.target_per_regime*2} "
        f"kept={dict(kept_per_regime)} attempted={total_attempted} "
        f"yield={len(records)/max(total_attempted,1):.4f} "
        f"gen_wall_600={scaled_gen_wall_s:.2f}s eval_wall={eval_wall_s:.2f}s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["monolithic", "idiom_v2_gen", "idiom_v2_eval"], required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--per-gen", type=int, default=25)
    parser.add_argument("--start-seed", type=int, default=100)
    parser.add_argument("--max-attempts-per-gen", type=int, default=250)
    parser.add_argument("--norm-timeout", type=float, default=20.0)
    parser.add_argument("--gen-timeout", type=float, default=25.0)
    parser.add_argument("--exec-timeout", type=float, default=20.0)
    parser.add_argument("--desc-timeout", type=float, default=45.0)
    parser.add_argument("--target-per-regime", type=int, default=300)
    parser.add_argument("--buffer-per-regime", type=int, default=40)
    args = parser.parse_args()

    if args.arm == "monolithic":
        run_monolithic(args)
    elif args.arm == "idiom_v2_gen":
        run_idiom_v2_gen(args)
    elif args.arm == "idiom_v2_eval":
        run_idiom_v2_eval(args)


if __name__ == "__main__":
    main()
