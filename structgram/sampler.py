"""Production 100x sampler with global AST, intra-archive Oh48 IoU, and bench1k anti-leakage."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FuturesTimeoutError
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.monolithic.registry import normalize_monolithic_to_r100_and_round
from compobrep.descriptors import (
    behavior_cell,
    classify_hard80_tiers_detailed,
    compute_oh48_max_iou_matrix,
    extract_brep_descriptors,
    extract_code_descriptors,
    voxelize_32,
)
from .oracle import (
    _canonical_branch_key,
    compute_prefix_shortcut_metrics,
    find_unused_linear_params,
    find_unused_top_level_params,
    has_cardinal_plane_boilerplate,
    load_grammar_module,
)


def _discover_grammars(grammar_dir: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for path in sorted(grammar_dir.glob("*.py")):
        if path.name.startswith("_") or path.name.startswith("turn_"):
            continue
        try:
            mod, _ = load_grammar_module(path)
        except Exception:
            continue
        meta = dict(mod.GRAMMAR_META)
        items.append({
            "path": str(path.resolve()),
            "grammar_id": str(meta.get("grammar_id") or path.stem),
            "meta": meta,
        })
    return items


def _load_bench_index(bench_path: Path | None) -> tuple[np.ndarray | None, set[str], str]:
    candidates: list[Path] = []
    if bench_path is not None:
        candidates.append(Path(bench_path))
    else:
        candidates.extend([
            ROOT / "data" / "bench1k_strict_clone_index.npz",
            ROOT / "data" / "benchmark_voxels.npz",
        ])

    for p in candidates:
        if not p.is_file():
            continue
        vz = np.load(str(p), allow_pickle=True)
        packed = None
        for key in ("packed_grids", "grids_packed", "all_packed"):
            if key in vz:
                packed = np.asarray(vz[key], dtype=np.uint8)
                break
        ast_hashes: set[str] = set()
        for key in ("canonical_ast_hashes", "ast_hashes"):
            if key in vz:
                ast_hashes = {str(x) for x in vz[key].tolist() if x}
                break
        if packed is not None:
            return packed, ast_hashes, str(p)
    return None, set(), "none"


def _worker_sample_one(args: tuple[str, str, int, float]) -> dict[str, Any]:
    mod_path, grammar_id, seed, timeout_s = args
    try:
        mod, _ = load_grammar_module(Path(mod_path))
        meta = dict(mod.GRAMMAR_META)
        rng = random.Random(seed)
        code, linear_params, branch_meta = mod.sample_variant(rng)
        linear_params = list(linear_params)
        branch_key = _canonical_branch_key(branch_meta)
    except Exception as exc:
        return {"ok": False, "reason": "sample_exc", "error": f"{type(exc).__name__}: {exc}", "grammar_id": grammar_id, "seed": seed}

    if has_cardinal_plane_boilerplate(code):
        return {"ok": False, "reason": "cardinal_bp", "grammar_id": grammar_id, "seed": seed}
    if find_unused_top_level_params(code) or find_unused_linear_params(code, linear_params):
        return {"ok": False, "reason": "unused_param", "grammar_id": grammar_id, "seed": seed}

    norm_code, norm_res, norm_rep = normalize_monolithic_to_r100_and_round(
        code, linear_params, target_radius=100.0, timeout=timeout_s
    )
    if not norm_res.valid or norm_res.shape is None:
        return {"ok": False, "reason": "exec_fail", "error": norm_rep.get("error") or norm_res.error, "grammar_id": grammar_id, "seed": seed}
    if not norm_rep.get("ok"):
        return {"ok": False, "reason": "norm_fail", "error": norm_rep.get("stage"), "grammar_id": grammar_id, "seed": seed}

    geo = extract_brep_descriptors(norm_res.shape)
    cd = extract_code_descriptors(norm_code)
    grid = voxelize_32(norm_res.shape, seed=0)
    if grid is None:
        return {"ok": False, "reason": "vox_fail", "grammar_id": grammar_id, "seed": seed}
    packed = np.packbits(grid.reshape(-1)).astype(np.uint8)
    tiers = classify_hard80_tiers_detailed(geo, cd)
    bcell = behavior_cell(geo, cd)

    regime = str(meta.get("regime") or "natural")
    if regime == "hard_tier":
        regime_tag = "regime_c_hard"
    elif regime == "public_concise":
        regime_tag = "regime_a_public"
    else:
        regime_tag = "regime_b_natural"

    return {
        "ok": True,
        "grammar_id": grammar_id,
        "seed": seed,
        "regime": regime_tag,
        "family_tag": str(meta.get("family") or grammar_id),
        "branch_config": branch_key,
        "base_name": grammar_id,
        "feature_names": list(branch_meta.get("features", [])) if isinstance(branch_meta, dict) else [],
        "code": norm_code,
        "linear_params": linear_params,
        "r100_rel_err": float(norm_rep.get("r100_rel_err", 0.0)),
        "datum_gap": float(norm_rep.get("datum_origin_gap", 0.0)),
        "deco_label": str(norm_rep.get("decoration_label", "unknown")),
        "geo": geo,
        "code_desc": cd,
        "hard80_strict": tiers["strict_tiers"],
        "hard80_geo": tiers["geo_tiers"],
        "behavior_cell": list(bcell),
        "packed_vox": packed,
    }


def sample_from_grammars(
    grammar_dir: str | Path,
    out_dir: str | Path,
    target_n: int,
    *,
    arm_name: str = "structgram",
    max_per_grammar: int | None = None,
    max_attempts_factor: float = 4.0,
    max_workers: int = 20,
    bench_voxels_path: str | Path | None = None,
    intra_iou_max: float = 0.85,
    bench_iou_max: float = 0.95,
    sample_timeout: float = 20.0,
    seed: int = 20261224,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Sample verified, globally deduplicated, leak-free parts across accepted StructGram grammars."""
    t0 = time.monotonic()
    g_dir = Path(grammar_dir)
    o_dir = Path(out_dir)
    o_dir.mkdir(parents=True, exist_ok=True)

    grammars = _discover_grammars(g_dir)
    if not grammars:
        raise FileNotFoundError(f"No valid StructGram grammar modules found in {g_dir}")

    bench_packed, bench_ast_hashes, bench_src = _load_bench_index(
        Path(bench_voxels_path) if bench_voxels_path else None
    )

    if max_per_grammar is None:
        max_per_grammar = math.ceil(target_n / len(grammars))

    max_attempts = max(target_n * 2, int(target_n * max_attempts_factor))
    n_workers = max(1, min(max_workers, 24))
    ctx = mp.get_context("fork")

    rng = random.Random(seed)
    next_seed = {g["grammar_id"]: 1000 * (idx + 1) + rng.randint(0, 97) for idx, g in enumerate(grammars)}
    per_gram_accepted: Counter[str] = Counter()
    per_gram_attempts: Counter[str] = Counter()
    rejects: Counter[str] = Counter()

    accepted_records: list[dict[str, Any]] = []
    accepted_packed: list[np.ndarray] = []
    accepted_ids: list[str] = []
    seen_ast_hashes: set[str] = set()
    total_attempts = 0
    total_valid = 0

    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        while len(accepted_records) < target_n and total_attempts < max_attempts:
            active_grams = [g for g in grammars if per_gram_accepted[g["grammar_id"]] < max_per_grammar]
            if not active_grams:
                break

            remaining = target_n - len(accepted_records)
            cur_batch = min(batch_size, max(len(active_grams), remaining * 2), max_attempts - total_attempts)
            tasks: list[tuple[str, str, int, float]] = []
            for i in range(cur_batch):
                g = active_grams[i % len(active_grams)]
                gid = g["grammar_id"]
                s = next_seed[gid]
                next_seed[gid] += 1
                per_gram_attempts[gid] += 1
                tasks.append((g["path"], gid, s, sample_timeout))
            total_attempts += len(tasks)

            raw_results: list[dict[str, Any]] = []
            futs = [ex.submit(_worker_sample_one, t) for t in tasks]
            for t, fut in zip(tasks, futs):
                try:
                    raw_results.append(fut.result(timeout=sample_timeout * 3.5 + 20.0))
                except FuturesTimeoutError:
                    raw_results.append({"ok": False, "reason": "timeout", "grammar_id": t[1], "seed": t[2]})
                except Exception as exc:
                    raw_results.append({"ok": False, "reason": "worker_exc", "error": str(exc), "grammar_id": t[1], "seed": t[2]})

            # First filter syntax/exec/AST-dup cheaply
            candidates: list[dict[str, Any]] = []
            for r in raw_results:
                if not r.get("ok"):
                    rejects[str(r.get("reason", "unknown"))] += 1
                    continue
                total_valid += 1
                gid = r["grammar_id"]
                if per_gram_accepted[gid] >= max_per_grammar:
                    rejects["quota_full"] += 1
                    continue
                h = str(r["code_desc"].get("canonical_ast_hash") or "")
                if h and h in bench_ast_hashes:
                    rejects["bench_ast_leak"] += 1
                    continue
                if h and h in seen_ast_hashes:
                    rejects["dup_ast"] += 1
                    continue
                candidates.append(r)

            if not candidates:
                continue

            cand_packed = np.stack([c["packed_vox"] for c in candidates], axis=0)

            # Vectorized bench1k anti-leakage (reject Oh48 IoU32 >= bench_iou_max)
            bench_ok = np.ones(len(candidates), dtype=bool)
            if bench_packed is not None and len(bench_packed) > 0:
                b_iou = compute_oh48_max_iou_matrix(cand_packed, bench_packed, chunk_a=32)
                b_max = b_iou.max(axis=1)
                bench_ok = b_max < bench_iou_max

            # Vectorized intra-archive check against already accepted grids
            arch_ok = np.ones(len(candidates), dtype=bool)
            if accepted_packed:
                exist_mat = np.stack(accepted_packed, axis=0)
                a_iou = compute_oh48_max_iou_matrix(cand_packed, exist_mat, chunk_a=32)
                a_max = a_iou.max(axis=1)
                arch_ok = a_max < intra_iou_max

            # Sequential accept within batch (checking intra-batch pairs only among newly accepted)
            batch_accepted_vox: list[np.ndarray] = []
            for idx, c in enumerate(candidates):
                if len(accepted_records) >= target_n:
                    break
                if not bench_ok[idx]:
                    rejects["bench_iou_leak"] += 1
                    continue
                if not arch_ok[idx]:
                    rejects["intra_iou_dup"] += 1
                    continue
                gid = c["grammar_id"]
                if per_gram_accepted[gid] >= max_per_grammar:
                    rejects["quota_full"] += 1
                    continue
                h = str(c["code_desc"].get("canonical_ast_hash") or "")
                if h and h in seen_ast_hashes:
                    rejects["dup_ast"] += 1
                    continue

                if batch_accepted_vox:
                    b_mat = np.stack(batch_accepted_vox, axis=0)
                    ib_max = float(compute_oh48_max_iou_matrix(c["packed_vox"][None, :], b_mat, chunk_a=1).max())
                    if ib_max >= intra_iou_max:
                        rejects["intra_iou_dup"] += 1
                        continue

                sid = f"{arm_name}_{len(accepted_records):05d}_{gid}_s{c['seed']}"
                rec = {
                    "sample_id": sid,
                    "arm": arm_name,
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
                accepted_records.append(rec)
                accepted_ids.append(sid)
                accepted_packed.append(c["packed_vox"])
                batch_accepted_vox.append(c["packed_vox"])
                if h:
                    seen_ast_hashes.add(h)
                per_gram_accepted[gid] += 1

    # Write shared-schema artifacts
    samples_path = o_dir / "samples.jsonl"
    with samples_path.open("w", encoding="utf-8") as fh:
        for rec in accepted_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    vox_path = o_dir / "voxels.npz"
    if accepted_packed:
        packed_mat = np.stack(accepted_packed, axis=0)
    else:
        packed_mat = np.zeros((0, 4096), dtype=np.uint8)
    np.savez_compressed(
        str(vox_path),
        packed_grids=packed_mat,
        sample_ids=np.asarray(accepted_ids, dtype=object),
    )

    # Prefix shortcut stats across accepted corpus (sample up to 200 pairs cheaply if huge)
    codes_for_stats = [r["code"] for r in accepted_records]
    if len(codes_for_stats) > 200:
        stat_rng = random.Random(seed)
        codes_for_stats = stat_rng.sample(codes_for_stats, 200)
    prefix_stats = compute_prefix_shortcut_metrics(codes_for_stats)

    gen_stats = {
        "arm": arm_name,
        "grammar_dir": str(g_dir),
        "out_dir": str(o_dir),
        "n_grammars": len(grammars),
        "target_n": int(target_n),
        "accepted_n": len(accepted_records),
        "total_attempts": int(total_attempts),
        "total_valid": int(total_valid),
        "valid_rate": round(float(total_valid / max(total_attempts, 1)), 4),
        "accept_rate": round(float(len(accepted_records) / max(total_attempts, 1)), 4),
        "uniq_ast_hashes": len(seen_ast_hashes),
        "intra_iou_max": float(intra_iou_max),
        "bench_iou_max": float(bench_iou_max),
        "bench_index_source": bench_src,
        "rejections": dict(rejects),
        "per_grammar_accepted": dict(per_gram_accepted),
        "per_grammar_attempts": dict(per_gram_attempts),
        "prefix_shortcut_stats_sample200": prefix_stats,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    stats_path = o_dir / "gen_stats.json"
    stats_path.write_text(json.dumps(gen_stats, indent=2), encoding="utf-8")
    return gen_stats


def _main() -> None:
    ap = argparse.ArgumentParser(description="StructGram-CAD 100x production sampler")
    ap.add_argument("--grammar-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target-n", type=int, required=True)
    ap.add_argument("--arm-name", default="structgram")
    ap.add_argument("--max-per-grammar", type=int, default=None)
    ap.add_argument("--max-workers", type=int, default=20)
    ap.add_argument("--bench-voxels", default=None)
    ap.add_argument("--intra-iou-max", type=float, default=0.85)
    ap.add_argument("--bench-iou-max", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    stats = sample_from_grammars(
        args.grammar_dir,
        args.out_dir,
        args.target_n,
        arm_name=args.arm_name,
        max_per_grammar=args.max_per_grammar,
        max_workers=args.max_workers,
        bench_voxels_path=args.bench_voxels,
        intra_iou_max=args.intra_iou_max,
        bench_iou_max=args.bench_iou_max,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    _main()
