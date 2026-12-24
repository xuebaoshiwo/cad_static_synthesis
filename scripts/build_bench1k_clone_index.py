#!/usr/bin/env python3
"""Build the latest-bench1k strict-clone index (frozen_bench1k + natural_bench1k).

Follows the relaxed anti-leakage policy: intercept only near-identical clones
against bench1k (Oh48 IoU32 >= 0.95 or exact canonical_ast_hash match).

Outputs:
  data/bench1k_strict_clone_index.npz  (packed_grids (M, 4096) uint8, uuids, sources)
  data/bench1k_strict_clone_index.json (canonical_ast_hashes, counts, spot-check IoUs)
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from compobrep.descriptors import (
    compute_oh48_max_iou_matrix,
    extract_code_descriptors,
    voxelize_32,
)

BENCH_SOURCES: list[tuple[str, Path]] = [
    ("grabcad_frozen_bench1k_w25_w37_20261217", Path("/shared/datasets/grabcad_frozen_bench1k_w25_w37_20261217")),
    ("grabcad_natural_bench1k_20261216", Path("/shared/datasets/grabcad_natural_bench1k_20261216")),
]


def _load_grids_for_indices(geo_dir: Path, target_indices: set[int]) -> dict[int, np.ndarray]:
    """Load exact packed (4096,) uint8 32^3 surface occupancy grids from geo_*.npz shards."""
    found: dict[int, np.ndarray] = {}
    shard_paths = sorted(p for p in geo_dir.glob("geo_*.npz") if not p.name.endswith(".tmp.npz"))
    if not shard_paths:
        raise FileNotFoundError(f"No geo_*.npz shards found in {geo_dir}")

    # Each shard usually covers a contiguous block of 250 pool indices.
    # Peek via shard index guess first, then fall back to scanning shards only if needed.
    # Since reading npz headers/arrays on local/NFS is fast (122 + 709 shards), read idx first.
    needed = set(target_indices)
    for sp in shard_paths:
        if not needed:
            break
        with np.load(sp, allow_pickle=False) as z:
            idxs = z["idx"]
            if idxs.size == 0:
                continue
            lo = int(idxs.min())
            hi = int(idxs.max())
            # Quick range check before scanning
            if not any(lo <= t <= hi for t in needed):
                continue
            grids = z["grids"]
            for pos, raw_idx in enumerate(idxs):
                ii = int(raw_idx)
                if ii in needed:
                    g = np.asarray(grids[pos], dtype=np.uint8)
                    if g.shape != (4096,):
                        raise ValueError(f"Unexpected grid shape {g.shape} in {sp} idx={ii}")
                    found[ii] = g.copy()
                    needed.remove(ii)
    return found


def _spot_check_voxel_convention(
    records: list[dict[str, Any]],
    packed_grids: np.ndarray,
    n_checks: int = 3,
) -> list[dict[str, Any]]:
    """Verify precomputed geo/ grids match compobrep.descriptors.voxelize_32 (exact IoU == 1.0)."""
    # Pick deterministic spread across both sources (e.g., 2 from frozen, 1 from natural)
    candidates: list[int] = []
    seen_sources: Counter[str] = Counter()
    # First pick one from each source, then fill remaining
    for i, r in enumerate(records):
        src = r["source"]
        step_p = r["step_path"]
        if step_p and Path(step_p).is_file() and seen_sources[src] == 0:
            candidates.append(i)
            seen_sources[src] += 1
    for i, r in enumerate(records):
        if len(candidates) >= n_checks:
            break
        if i in candidates:
            continue
        step_p = r["step_path"]
        if step_p and Path(step_p).is_file():
            candidates.append(i)

    checks: list[dict[str, Any]] = []
    for idx in candidates[:n_checks]:
        rec = records[idx]
        step_path = rec["step_path"]
        geo_packed = packed_grids[idx]
        g32 = voxelize_32(step_path)
        if g32 is None or g32.shape != (32, 32, 32):
            checks.append({
                "uuid": rec["uuid"],
                "source": rec["source"],
                "step_path": step_path,
                "ok": False,
                "error": "voxelize_32_failed",
            })
            continue
        recomp_packed = np.packbits(g32.reshape(-1)).astype(np.uint8)
        a_bits = np.unpackbits(geo_packed).astype(bool)
        b_bits = np.unpackbits(recomp_packed).astype(bool)
        inter = int(np.logical_and(a_bits, b_bits).sum())
        union = int(np.logical_or(a_bits, b_bits).sum())
        direct_iou = float(inter / max(union, 1))
        oh48_iou = float(compute_oh48_max_iou_matrix(geo_packed[None, :], recomp_packed[None, :])[0, 0])
        bit_exact = bool(np.array_equal(geo_packed, recomp_packed))
        checks.append({
            "uuid": rec["uuid"],
            "source": rec["source"],
            "pool_index": rec["pool_index"],
            "step_path": step_path,
            "ok": True,
            "geo_ones": int(a_bits.sum()),
            "recomp_ones": int(b_bits.sum()),
            "bit_exact": bit_exact,
            "direct_iou": direct_iou,
            "oh48_iou": oh48_iou,
        })
    return checks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-npz",
        default=str(PROJECT_ROOT / "data" / "bench1k_strict_clone_index.npz"),
    )
    parser.add_argument(
        "--out-json",
        default=str(PROJECT_ROOT / "data" / "bench1k_strict_clone_index.json"),
    )
    parser.add_argument("--spot-checks", type=int, default=3)
    args = parser.parse_args()

    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    packed_list: list[np.ndarray] = []
    seen_uuids: set[str] = set()
    ast_hashes_set: set[str] = set()
    ast_hashes_by_source: dict[str, set[str]] = {}
    source_counts: Counter[str] = Counter()
    missing_geo: list[dict[str, Any]] = []
    missing_code: list[dict[str, Any]] = []
    parse_fail_count = 0
    dedup_skipped = 0

    for src_name, src_dir in BENCH_SOURCES:
        bench_path = src_dir / "selection" / "bench.jsonl"
        geo_dir = src_dir / "geo"
        if not bench_path.is_file():
            raise FileNotFoundError(f"Missing {bench_path}")

        rows = [json.loads(line) for line in bench_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        target_pool_idxs = {int(r["pool_index"]) for r in rows}
        t_geo = time.perf_counter()
        grid_map = _load_grids_for_indices(geo_dir, target_pool_idxs)
        print(
            f"[{src_name}] loaded {len(rows)} bench rows, matched {len(grid_map)}/{len(target_pool_idxs)} "
            f"geo grids in {time.perf_counter() - t_geo:.2f}s",
            flush=True,
        )

        ast_hashes_by_source[src_name] = set()
        for r in rows:
            uid = str(r["uuid"])
            if uid in seen_uuids:
                dedup_skipped += 1
                continue
            seen_uuids.add(uid)

            pidx = int(r["pool_index"])
            if pidx not in grid_map:
                missing_geo.append({"source": src_name, "uuid": uid, "pool_index": pidx})
                continue

            code_path = r.get("frozen_code_path") or r.get("code_path")
            if not code_path or not Path(code_path).is_file():
                alt = r.get("code_path")
                if alt and Path(alt).is_file():
                    code_path = alt
                else:
                    code_path = None

            step_path = r.get("frozen_step_path") or r.get("gt_step")
            if not step_path or not Path(step_path).is_file():
                alt_s = r.get("gt_step")
                if alt_s and Path(alt_s).is_file():
                    step_path = alt_s
                else:
                    step_path = None

            ast_hash = ""
            if code_path is not None:
                code_str = Path(code_path).read_text(encoding="utf-8", errors="replace")
                cd = extract_code_descriptors(code_str)
                if cd.get("parse_ok") and cd.get("canonical_ast_hash"):
                    ast_hash = str(cd["canonical_ast_hash"])
                    ast_hashes_set.add(ast_hash)
                    ast_hashes_by_source[src_name].add(ast_hash)
                else:
                    parse_fail_count += 1
            else:
                missing_code.append({"source": src_name, "uuid": uid})

            records.append({
                "uuid": uid,
                "source": src_name,
                "pool_index": pidx,
                "step_path": step_path,
                "code_path": code_path,
                "canonical_ast_hash": ast_hash,
            })
            packed_list.append(grid_map[pidx])
            source_counts[src_name] += 1

    packed_grids = np.stack(packed_list, axis=0).astype(np.uint8) if packed_list else np.zeros((0, 4096), dtype=np.uint8)
    uuids_arr = np.array([r["uuid"] for r in records], dtype=str)
    sources_arr = np.array([r["source"] for r in records], dtype=str)

    # Spot-check voxel grid convention against compobrep.descriptors.voxelize_32
    print(f"Running {args.spot_checks} spot-checks against compobrep.descriptors.voxelize_32...", flush=True)
    spot_checks = _spot_check_voxel_convention(records, packed_grids, n_checks=args.spot_checks)
    for sc in spot_checks:
        print("  spot-check:", json.dumps(sc), flush=True)

    # Save npz and json
    out_npz = Path(args.out_npz)
    out_json = Path(args.out_json)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out_npz,
        packed_grids=packed_grids,
        uuids=uuids_arr,
        sources=sources_arr,
    )

    elapsed = time.perf_counter() - t0
    meta: dict[str, Any] = {
        "index_name": "bench1k_strict_clone_index",
        "policy": "intercept only near-identical clones against bench1k (Oh48 IoU32 >= 0.95 or exact canonical_ast_hash match)",
        "sources": [
            {"name": name, "dir": str(d), "bench_jsonl": str(d / "selection" / "bench.jsonl")}
            for name, d in BENCH_SOURCES
        ],
        "n_total": int(len(records)),
        "packed_grids_shape": list(packed_grids.shape),
        "packed_grids_dtype": str(packed_grids.dtype),
        "source_counts": dict(source_counts),
        "dedup_skipped": int(dedup_skipped),
        "missing_geo_count": int(len(missing_geo)),
        "missing_code_count": int(len(missing_code)),
        "code_parse_fail_count": int(parse_fail_count),
        "n_unique_canonical_ast_hashes": int(len(ast_hashes_set)),
        "unique_canonical_ast_hashes_by_source": {k: len(v) for k, v in ast_hashes_by_source.items()},
        "canonical_ast_hashes": sorted(ast_hashes_set),
        "spot_checks_vs_voxelize_32": spot_checks,
        "all_spot_checks_direct_iou_1": all(sc.get("ok") and abs(sc.get("direct_iou", 0.0) - 1.0) < 1e-9 for sc in spot_checks),
        "all_spot_checks_bit_exact": all(sc.get("ok") and sc.get("bit_exact", False) for sc in spot_checks),
        "elapsed_s": round(elapsed, 3),
    }
    out_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"DONE bench1k_strict_clone_index: M={len(records)} "
        f"uniq_ast={len(ast_hashes_set)} missing_geo={len(missing_geo)} "
        f"missing_code={len(missing_code)} parse_fail={parse_fail_count} "
        f"spot_exact={meta['all_spot_checks_bit_exact']} elapsed={elapsed:.2f}s",
        flush=True,
    )
    print(f"  npz={out_npz} ({out_npz.stat().st_size} bytes)", flush=True)
    print(f"  json={out_json} ({out_json.stat().st_size} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
