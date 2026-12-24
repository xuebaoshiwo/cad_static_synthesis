"""Million-scale-ready TopoOp-CAD production sampler with multi-regime scheduling,
adaptive deficit re-weighting, O_h-48-invariant LSH + exact dedup, and bench1k anti-leakage."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

# Prevent BLAS/OpenMP thread oversubscription across 20 worker processes
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compobrep.descriptors import (
    HARD80_TIERS,
    _oh_perms,
    behavior_cell,
    classify_hard80_tiers_detailed,
    extract_brep_descriptors,
    extract_code_descriptors,
    voxelize_32,
)
from compobrep.witness import audit_decorations

if __package__:
    from .compiler import compose_one
    from .protocol import OperatorLibrary
else:
    from topoop.compiler import compose_one
    from topoop.protocol import OperatorLibrary

DEFAULT_LIB_DIR = ROOT / "topoop" / "library"
DEFAULT_BENCH1K_NPZ = Path("/shared/ericd/compobrep_synth_20261224/data/bench1k_strict_clone_index.npz")
DEFAULT_BENCH1K_JSON = Path("/shared/ericd/compobrep_synth_20261224/data/bench1k_strict_clone_index.json")

REGIME_ORDER: tuple[str, ...] = ("concise", "natural", "hard", "creative")
REGIME_RATIOS: dict[str, float] = {
    "concise": 0.25,
    "natural": 0.35,
    "hard": 0.25,
    "creative": 0.15,
}

# Exact 20-sample cyclic interleaving: 5 concise (25%), 7 natural (35%), 5 hard (25%), 3 creative (15%).
# Guarantees N = 100, 300, 600, 1200, 2400 slices all preserve exact regime proportions.
REGIME_CYCLE_20: tuple[str, ...] = (
    "concise",
    "natural",
    "hard",
    "creative",
    "natural",
    "concise",
    "natural",
    "hard",
    "natural",
    "concise",
    "hard",
    "creative",
    "natural",
    "concise",
    "natural",
    "hard",
    "natural",
    "concise",
    "hard",
    "creative",
)

# Precomputed geometry constants for O_h-48-invariant 64-bit SimHash
_COORDS_32 = np.arange(32, dtype=np.float32) - 15.5
_GX, _GY, _GZ = np.meshgrid(_COORDS_32, _COORDS_32, _COORDS_32, indexing="ij")
_RADIAL_R = np.sqrt(_GX * _GX + _GY * _GY + _GZ * _GZ)
_RADIAL_BIN_32 = np.clip((_RADIAL_R / (math.sqrt(3.0) * 15.5 + 1e-6) * 16.0).astype(np.int32), 0, 15).reshape(-1)
_RADIAL_CAP = np.maximum(np.bincount(_RADIAL_BIN_32, minlength=16).astype(np.float32), 1.0)
_SIMHASH_RNG = np.random.RandomState(20261225)
_SIMHASH_DIM = 84
_SIMHASH_PROJ = _SIMHASH_RNG.normal(0.0, 1.0, size=(_SIMHASH_DIM, 64)).astype(np.float32)
_BIT_POWERS = (np.uint64(1) << np.arange(64, dtype=np.uint64))

_WORKER_LIB_CACHE: dict[str, OperatorLibrary] = {}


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


def _worker_init() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


def _get_worker_library(lib_dir: str) -> OperatorLibrary:
    lib = _WORKER_LIB_CACHE.get(lib_dir)
    if lib is None:
        lib = OperatorLibrary.load_from_dir(lib_dir)
        _WORKER_LIB_CACHE[lib_dir] = lib
    return lib


# ---------------------------------------------------------------------------
# O_h-48-Invariant 64-bit SimHash + Million-Scale Dedup & Anti-Leakage Index
# ---------------------------------------------------------------------------

def oh48_invariant_signature(packed_grid: np.ndarray) -> np.ndarray:
    """Compute an 84-dim mathematically O_h-48-invariant geometric signature from a packed 32^3 grid.

    Invariant to all 48 signed axis permutations (O_h symmetry group):
    - 48 dims: reflection-folded axial projections sorted across the 3 axes (3 x 16)
    - 16 dims: concentric spherical shell occupancy densities
    - 16 dims: sorted quantiles of octant-folded 4x4x4 coarse density blocks
    -  4 dims: total fill ratio + sorted normalized inertia eigenvalues (3)
    """
    flat = np.unpackbits(packed_grid.reshape(4096)).astype(np.float32)
    g = flat.reshape(32, 32, 32)
    total = float(flat.sum())
    fill = total / 32768.0

    # 1. Reflection-folded axial projections (3 x 16), sorted across axes at every radius
    px = g.sum(axis=(1, 2))
    py = g.sum(axis=(0, 2))
    pz = g.sum(axis=(0, 1))
    fx = (px[:16] + px[31:15:-1]) / 2048.0
    fy = (py[:16] + py[31:15:-1]) / 2048.0
    fz = (pz[:16] + pz[31:15:-1]) / 2048.0
    folded_axes = np.sort(np.stack([fx, fy, fz], axis=0), axis=0).reshape(-1)  # 48

    # 2. Concentric spherical shell occupancy densities (16)
    rad_counts = np.bincount(_RADIAL_BIN_32, weights=flat, minlength=16).astype(np.float32)
    rad_dens = rad_counts / _RADIAL_CAP

    # 3. Octant-folded 4x4x4 coarse block sorted quantiles (16)
    folded_oct = (
        g[:16, :16, :16]
        + g[31:15:-1, :16, :16]
        + g[:16, 31:15:-1, :16]
        + g[:16, :16, 31:15:-1]
        + g[31:15:-1, 31:15:-1, :16]
        + g[31:15:-1, :16, 31:15:-1]
        + g[:16, 31:15:-1, 31:15:-1]
        + g[31:15:-1, 31:15:-1, 31:15:-1]
    )
    coarse = folded_oct.reshape(4, 4, 4, 4, 4, 4).sum(axis=(1, 3, 5)).reshape(-1) / 512.0
    coarse_q = np.quantile(coarse, np.linspace(0.0, 1.0, 16)).astype(np.float32)

    # 4. Global fill + sorted normalized covariance eigenvalues (4)
    if total > 1.0:
        w = flat / total
        xs = _GX.reshape(-1)
        ys = _GY.reshape(-1)
        zs = _GZ.reshape(-1)
        mx = float(np.dot(w, xs))
        my = float(np.dot(w, ys))
        mz = float(np.dot(w, zs))
        dx, dy, dz = xs - mx, ys - my, zs - mz
        cxx = float(np.dot(w, dx * dx))
        cyy = float(np.dot(w, dy * dy))
        czz = float(np.dot(w, dz * dz))
        cxy = float(np.dot(w, dx * dy))
        cxz = float(np.dot(w, dx * dz))
        cyz = float(np.dot(w, dy * dz))
        cov = np.array([[cxx, cxy, cxz], [cxy, cyy, cyz], [cxz, cyz, czz]], dtype=np.float64)
        eigs = np.sort(np.clip(np.linalg.eigvalsh(cov), 0.0, None))
        eigs_norm = (eigs / max(float(eigs[-1]), 1e-6)).astype(np.float32)
    else:
        eigs_norm = np.zeros(3, dtype=np.float32)

    sig = np.concatenate(
        [
            folded_axes - float(folded_axes.mean()),
            rad_dens - float(rad_dens.mean()),
            coarse_q - float(coarse_q.mean()),
            np.array([fill - 0.35, eigs_norm[0] - 0.35, eigs_norm[1] - 0.65, eigs_norm[2] - 1.0], dtype=np.float32),
        ],
        axis=0,
    )
    return sig.astype(np.float32)


def compute_oh48_simhash64(packed_grid: np.ndarray) -> int:
    """Compute a 64-bit O_h-48-invariant SimHash integer for a packed 32^3 grid."""
    sig = oh48_invariant_signature(packed_grid)
    bits = (sig @ _SIMHASH_PROJ) >= 0.0
    return int(np.sum(_BIT_POWERS[bits], dtype=np.uint64))


def _fast_oh48_max_iou_vs_matrix(
    queries_flat: np.ndarray,
    queries_cnt: np.ndarray,
    target_flat_t: np.ndarray,
    target_cnt: np.ndarray,
    *,
    chunk_q: int = 32,
) -> np.ndarray:
    """Exact max O_h-48 IoU of each query against all targets, reusing pre-unpacked matrices."""
    n_q = len(queries_flat)
    n_t = target_flat_t.shape[1]
    if n_q == 0 or n_t == 0:
        return np.zeros(n_q, dtype=np.float32)
    perms = _oh_perms(32)
    out = np.zeros(n_q, dtype=np.float32)
    for s in range(0, n_q, chunk_q):
        e = min(n_q, s + chunk_q)
        q_sub = queries_flat[s:e]
        cq_sub = queries_cnt[s:e]
        best = np.zeros((e - s, n_t), dtype=np.float32)
        for perm in perms:
            inter = q_sub[:, perm] @ target_flat_t
            union = cq_sub[:, None] + target_cnt[None, :] - inter
            np.maximum(best, inter / np.maximum(union, 1.0), out=best)
        out[s:e] = best.max(axis=1)
    return out


class ScalableDedupIndex:
    """Million-scale O(1) LSH + behavior-cell deduplication and bench1k anti-leakage index.

    - Exact canonical AST hash set -> 100% unique canonical ASTs.
    - 64-bit O_h-48-invariant SimHash split into 8x8-bit LSH bands + behavior-cell buckets.
    - When `len(pool) <= exact_pool_limit` (default 10,000), verifies exact O_h-48 IoU32
      against the full accepted pool (guaranteeing 0.0% near-clones >= intra_iou_max).
    - Above `exact_pool_limit`, queries O(1) LSH + cell candidates (ranked by SimHash Hamming
      distance) and verifies exact O_h-48 IoU32 only on the top candidate shortlist.
    - Rejects strict clones against `bench1k` (IoU32 >= bench_iou_max OR exact AST match).
    """

    def __init__(
        self,
        *,
        intra_iou_max: float = 0.85,
        bench_iou_max: float = 0.95,
        exact_pool_limit: int = 10_000,
        lsh_bands: int = 8,
        lsh_max_candidates: int = 256,
        bench_npz_path: str | Path | None = DEFAULT_BENCH1K_NPZ,
        bench_json_path: str | Path | None = DEFAULT_BENCH1K_JSON,
    ) -> None:
        self.intra_iou_max = float(intra_iou_max)
        self.bench_iou_max = float(bench_iou_max)
        self.exact_pool_limit = int(exact_pool_limit)
        self.lsh_bands = int(lsh_bands)
        self.lsh_bits_per_band = 64 // self.lsh_bands
        self.lsh_band_mask = (1 << self.lsh_bits_per_band) - 1
        self.lsh_max_candidates = int(lsh_max_candidates)

        self.ast_hashes: set[str] = set()
        self.simhashes: list[int] = []
        self.packed_pool: list[np.ndarray] = []
        self.cell_list: list[tuple[str, ...]] = []
        self.lsh_tables: list[dict[int, list[int]]] = [defaultdict(list) for _ in range(self.lsh_bands)]
        self.cell_buckets: dict[tuple[str, ...], list[int]] = defaultdict(list)

        # Pre-unpacked exact pool cache (used when exact verification is active)
        self._pool_flat_chunks: list[np.ndarray] = []
        self._pool_cnt_chunks: list[np.ndarray] = []
        self._pool_mat_t: np.ndarray | None = None
        self._pool_cnt_vec: np.ndarray | None = None
        self._pool_dirty: bool = False

        # Bench1k strict-clone anti-leakage index
        self.bench_ast_hashes: set[str] = set()
        self.bench_n: int = 0
        self.bench_source: str = "none"
        self._bench_mat_t: np.ndarray | None = None
        self._bench_cnt_vec: np.ndarray | None = None
        self._load_bench_index(bench_npz_path, bench_json_path)

    def _load_bench_index(
        self,
        npz_path: str | Path | None,
        json_path: str | Path | None,
    ) -> None:
        if npz_path is not None and Path(npz_path).is_file():
            with np.load(str(npz_path), allow_pickle=True) as cz:
                for key in ("packed_grids", "packed", "grids_packed"):
                    if key in cz:
                        b_packed = np.asarray(cz[key], dtype=np.uint8)
                        b_flat = np.unpackbits(b_packed, axis=1).astype(np.float32)
                        self._bench_mat_t = np.ascontiguousarray(b_flat.T)
                        self._bench_cnt_vec = b_flat.sum(axis=1).astype(np.float32)
                        self.bench_n = int(len(b_packed))
                        self.bench_source = str(npz_path)
                        break
        if json_path is not None and Path(json_path).is_file():
            meta = json.loads(Path(json_path).read_text(encoding="utf-8"))
            self.bench_ast_hashes = {str(h) for h in (meta.get("canonical_ast_hashes") or []) if h}

    def __len__(self) -> int:
        return len(self.packed_pool)

    def _sync_pool_cache(self) -> None:
        if not self._pool_dirty:
            return
        if not self._pool_flat_chunks:
            self._pool_mat_t = None
            self._pool_cnt_vec = None
            self._pool_dirty = False
            return
        flat_all = np.concatenate(self._pool_flat_chunks, axis=0)
        cnt_all = np.concatenate(self._pool_cnt_chunks, axis=0)
        self._pool_flat_chunks = [flat_all]
        self._pool_cnt_chunks = [cnt_all]
        self._pool_mat_t = np.ascontiguousarray(flat_all.T)
        self._pool_cnt_vec = cnt_all
        self._pool_dirty = False

    def _lsh_candidates(self, simhash: int, cell: tuple[str, ...]) -> list[int]:
        """Return O(1) candidate pool indices from 8-band LSH + behavior-cell bucket."""
        cand_hits: Counter[int] = Counter()
        for b in range(self.lsh_bands):
            key = (simhash >> (b * self.lsh_bits_per_band)) & self.lsh_band_mask
            for idx in self.lsh_tables[b].get(key, ()):
                cand_hits[idx] += 1
        for idx in self.cell_buckets.get(cell, ()):
            cand_hits[idx] += 1
        if not cand_hits:
            return []
        if len(cand_hits) <= self.lsh_max_candidates:
            return list(cand_hits.keys())
        # Rank by SimHash Hamming distance (fast int.bit_count())
        ranked = sorted(
            cand_hits.keys(),
            key=lambda i: ((simhash ^ self.simhashes[i]).bit_count(), -cand_hits[i]),
        )
        return ranked[: self.lsh_max_candidates]

    def add(self, ast_hash: str, packed_grid: np.ndarray, cell: tuple[str, ...], simhash: int | None = None) -> int:
        idx = len(self.packed_pool)
        sh = compute_oh48_simhash64(packed_grid) if simhash is None else int(simhash)
        if ast_hash:
            self.ast_hashes.add(ast_hash)
        self.simhashes.append(sh)
        self.packed_pool.append(packed_grid)
        self.cell_list.append(cell)
        for b in range(self.lsh_bands):
            key = (sh >> (b * self.lsh_bits_per_band)) & self.lsh_band_mask
            self.lsh_tables[b][key].append(idx)
        self.cell_buckets[cell].append(idx)

        if idx < self.exact_pool_limit:
            flat = np.unpackbits(packed_grid[None, :], axis=1).astype(np.float32)
            self._pool_flat_chunks.append(flat)
            self._pool_cnt_chunks.append(flat.sum(axis=1).astype(np.float32))
            self._pool_dirty = True
        return idx

    def filter_and_accept_batch(
        self,
        candidates: list[dict[str, Any]],
        *,
        can_accept_fn: Any | None = None,
        on_accept_fn: Any | None = None,
    ) -> tuple[list[dict[str, Any]], Counter[str]]:
        """Batch-check candidates against bench1k anti-leakage, AST uniqueness, and Oh48 IoU dedup."""
        rejects: Counter[str] = Counter()
        if not candidates:
            return [], rejects

        # Stage 1: Cheap O(1) AST dedup & bench1k AST anti-leakage + caller quota check
        stage1: list[dict[str, Any]] = []
        batch_ast_seen: set[str] = set()
        for c in candidates:
            if can_accept_fn is not None and not can_accept_fn(c):
                rejects["quota_full"] += 1
                continue
            h = str(c.get("ast_hash") or "")
            if h and h in self.bench_ast_hashes:
                rejects["bench1k_ast_leak"] += 1
                continue
            if h and (h in self.ast_hashes or h in batch_ast_seen):
                rejects["ast_dup"] += 1
                continue
            if h:
                batch_ast_seen.add(h)
            stage1.append(c)

        if not stage1:
            return [], rejects

        # Unpack stage1 grids once
        packed_mat = np.stack([c["packed_vox"] for c in stage1], axis=0)
        q_flat = np.unpackbits(packed_mat, axis=1).astype(np.float32)
        q_cnt = q_flat.sum(axis=1).astype(np.float32)

        # Stage 2: Exact bench1k anti-leakage (IoU32 < 0.95)
        if self._bench_mat_t is not None and self._bench_cnt_vec is not None:
            b_max = _fast_oh48_max_iou_vs_matrix(q_flat, q_cnt, self._bench_mat_t, self._bench_cnt_vec)
            b_ok = b_max < self.bench_iou_max
        else:
            b_ok = np.ones(len(stage1), dtype=bool)

        # Stage 3: Intra-pool Oh48 IoU32 (< 0.85)
        use_exact_pool = len(self.packed_pool) <= self.exact_pool_limit
        if use_exact_pool and len(self.packed_pool) > 0:
            self._sync_pool_cache()
            assert self._pool_mat_t is not None and self._pool_cnt_vec is not None
            p_max = _fast_oh48_max_iou_vs_matrix(q_flat, q_cnt, self._pool_mat_t, self._pool_cnt_vec)
            p_ok = p_max < self.intra_iou_max
        else:
            p_ok = np.ones(len(stage1), dtype=bool)

        # Stage 4: Sequential accept with within-batch pairwise check (and LSH check if > exact_pool_limit)
        accepted: list[dict[str, Any]] = []
        acc_flat_list: list[np.ndarray] = []
        acc_cnt_list: list[float] = []

        for idx, c in enumerate(stage1):
            if can_accept_fn is not None and not can_accept_fn(c):
                rejects["quota_full"] += 1
                continue
            if not b_ok[idx]:
                rejects["bench1k_geo_leak"] += 1
                continue
            if not p_ok[idx]:
                rejects["iou85_dup"] += 1
                continue

            h = str(c.get("ast_hash") or "")
            if h and h in self.ast_hashes:
                rejects["ast_dup"] += 1
                continue

            cell = tuple(str(x) for x in c["behavior_cell"])
            sh = compute_oh48_simhash64(c["packed_vox"])

            # Million-scale LSH candidate check when pool exceeds exact_pool_limit
            if not use_exact_pool and len(self.packed_pool) > 0:
                cand_idxs = self._lsh_candidates(sh, cell)
                if cand_idxs:
                    sub_packed = np.stack([self.packed_pool[i] for i in cand_idxs], axis=0)
                    sub_flat = np.unpackbits(sub_packed, axis=1).astype(np.float32)
                    sub_cnt = sub_flat.sum(axis=1).astype(np.float32)
                    lsh_max = float(
                        _fast_oh48_max_iou_vs_matrix(
                            q_flat[idx : idx + 1], q_cnt[idx : idx + 1], sub_flat.T, sub_cnt, chunk_q=1
                        )[0]
                    )
                    if lsh_max >= self.intra_iou_max:
                        rejects["iou85_dup"] += 1
                        continue

            # Within-batch pairwise check against earlier accepted items in this batch
            if acc_flat_list:
                b_flat = np.stack(acc_flat_list, axis=0)
                b_cnt = np.asarray(acc_cnt_list, dtype=np.float32)
                ib_max = float(
                    _fast_oh48_max_iou_vs_matrix(
                        q_flat[idx : idx + 1], q_cnt[idx : idx + 1], b_flat.T, b_cnt, chunk_q=1
                    )[0]
                )
                if ib_max >= self.intra_iou_max:
                    rejects["iou85_dup"] += 1
                    continue

            self.add(h, c["packed_vox"], cell, simhash=sh)
            c["simhash64"] = f"{sh:016x}"
            if on_accept_fn is not None:
                on_accept_fn(c)
            accepted.append(c)
            acc_flat_list.append(q_flat[idx])
            acc_cnt_list.append(float(q_cnt[idx]))

        return accepted, rejects

    def benchmark_lsh_recall(
        self,
        *,
        n_queries: int = 200,
        k_caps: tuple[int, ...] = (64, 128, 256),
        seed: int = 20261225,
    ) -> dict[str, Any]:
        """Empirically benchmark LSH candidate recall and latency on the accepted pool."""
        n = len(self.packed_pool)
        if n < 20:
            return {"n_pool": n, "skipped": True}
        self._sync_pool_cache()
        assert self._pool_mat_t is not None and self._pool_cnt_vec is not None
        pool_flat = self._pool_mat_t.T  # (N, 32768)
        pool_cnt = self._pool_cnt_vec

        rng = random.Random(seed)
        q_idxs = rng.sample(range(n), min(n_queries, n))

        # 1. Exact full-pool nearest neighbor for query set
        t_exact0 = time.perf_counter()
        perms = _oh_perms(32)
        exact_nn_idx = np.empty(len(q_idxs), dtype=np.int64)
        exact_nn_iou = np.empty(len(q_idxs), dtype=np.float32)
        q_mat = pool_flat[q_idxs]
        q_c = pool_cnt[q_idxs]
        for s in range(0, len(q_idxs), 32):
            e = min(len(q_idxs), s + 32)
            best = np.zeros((e - s, n), dtype=np.float32)
            for perm in perms:
                inter = q_mat[s:e, perm] @ self._pool_mat_t
                union = q_c[s:e, None] + pool_cnt[None, :] - inter
                np.maximum(best, inter / np.maximum(union, 1.0), out=best)
            for loc_i in range(e - s):
                best[loc_i, q_idxs[s + loc_i]] = -1.0
            exact_nn_idx[s:e] = best.argmax(axis=1)
            exact_nn_iou[s:e] = best.max(axis=1)
        exact_ms_per_q = (time.perf_counter() - t_exact0) * 1000.0 / len(q_idxs)

        # 2. LSH + Hamming top-K candidate recall & timing across caps
        t_sig0 = time.perf_counter()
        for qi in q_idxs:
            _ = compute_oh48_simhash64(self.packed_pool[qi])
        simhash_ms_per_q = (time.perf_counter() - t_sig0) * 1000.0 / len(q_idxs)

        cap_stats: dict[str, Any] = {}
        high_mask = exact_nn_iou >= 0.75
        very_high_mask = exact_nn_iou >= 0.80
        for cap in k_caps:
            t_lsh0 = time.perf_counter()
            hit_nn = 0
            hit_high = 0
            hit_vhigh = 0
            iou_ratios: list[float] = []
            cand_sizes: list[int] = []
            for pos, qi in enumerate(q_idxs):
                sh = self.simhashes[qi]
                cell = self.cell_list[qi]
                cand_hits: Counter[int] = Counter()
                for b in range(self.lsh_bands):
                    key = (sh >> (b * self.lsh_bits_per_band)) & self.lsh_band_mask
                    for idx in self.lsh_tables[b].get(key, ()):
                        if idx != qi:
                            cand_hits[idx] += 1
                for idx in self.cell_buckets.get(cell, ()):
                    if idx != qi:
                        cand_hits[idx] += 1
                ranked = sorted(
                    cand_hits.keys(),
                    key=lambda i: ((sh ^ self.simhashes[i]).bit_count(), -cand_hits[i]),
                )[:cap]
                cand_sizes.append(len(ranked))
                if not ranked:
                    iou_ratios.append(0.0)
                    continue
                sub_mat = pool_flat[ranked]  # (K, 32768)
                sub_c = pool_cnt[ranked]
                q_row = pool_flat[qi]
                q_cnt_val = float(pool_cnt[qi])
                best_k = np.zeros(len(ranked), dtype=np.float32)
                for perm in perms:
                    inter = sub_mat @ q_row[perm]
                    union = q_cnt_val + sub_c - inter
                    np.maximum(best_k, inter / np.maximum(union, 1.0), out=best_k)
                lsh_best = float(best_k.max())
                true_best = float(exact_nn_iou[pos])
                iou_ratios.append(lsh_best / max(true_best, 1e-6))
                if int(exact_nn_idx[pos]) in ranked:
                    hit_nn += 1
                if high_mask[pos] and lsh_best >= 0.75:
                    hit_high += 1
                if very_high_mask[pos] and lsh_best >= 0.80:
                    hit_vhigh += 1
            lsh_ms_per_q = (time.perf_counter() - t_lsh0) * 1000.0 / len(q_idxs) + simhash_ms_per_q
            cap_stats[f"top_{cap}"] = {
                "mean_candidates": round(float(np.mean(cand_sizes)), 1),
                "candidate_frac_of_pool": round(float(np.mean(cand_sizes)) / n, 4),
                "exact_nn_recall": round(float(hit_nn / len(q_idxs)), 4),
                "ge_075_recall": round(float(hit_high / max(int(high_mask.sum()), 1)), 4),
                "ge_080_recall": round(float(hit_vhigh / max(int(very_high_mask.sum()), 1)), 4),
                "mean_iou_recovery_ratio": round(float(np.mean(iou_ratios)), 4),
                "lsh_ms_per_query": round(lsh_ms_per_q, 3),
                "speedup_vs_exact_n2400": round(exact_ms_per_q / max(lsh_ms_per_q, 1e-6), 2),
                "projected_1m_dedup_hours_single_core": round(lsh_ms_per_q * 1_000_000 / 3_600_000.0, 2),
            }

        # Synthetic near-clone recall test (exact 90-deg Oh48 rotation of 50 pool items -> must hit 100%!)
        rot_perm = perms[7]  # non-trivial O_h rotation
        rot_hits = 0
        rot_n = min(50, n)
        for qi in q_idxs[:rot_n]:
            rot_grid = np.packbits((pool_flat[qi][rot_perm] > 0.5).astype(np.uint8)).astype(np.uint8)
            rsh = compute_oh48_simhash64(rot_grid)
            cands = self._lsh_candidates(rsh, self.cell_list[qi])
            if qi in cands:
                rot_hits += 1

        return {
            "n_pool": n,
            "n_queries": len(q_idxs),
            "simhash64_ms_per_query": round(simhash_ms_per_q, 4),
            "exact_full_pool_ms_per_query": round(exact_ms_per_q, 3),
            "oh48_rotated_clone_recall": round(float(rot_hits / max(rot_n, 1)), 4),
            "n_queries_true_nn_ge_075": int(high_mask.sum()),
            "n_queries_true_nn_ge_080": int(very_high_mask.sum()),
            "by_candidate_cap": cap_stats,
            "projected_1m_ram_gb": round(
                (1_000_000 * (8 + 8 * 8 + 4096)) / (1024 ** 3), 2
            ),  # simhash + 8-band index + packed voxels
        }


# ---------------------------------------------------------------------------
# Multi-Regime + Adaptive Deficit-Weighted Composition Scheduler
# ---------------------------------------------------------------------------

def _only_present(ids: list[str], valid: set[str]) -> list[str]:
    return [x for x in ids if x in valid]


class AdaptiveRegimeScheduler:
    """Schedules multi-regime composition configs with adaptive deficit re-weighting."""

    def __init__(self, library: OperatorLibrary, seed: int = 20261224) -> None:
        self.l1_ids = {op.op_id for op in library.l1_bodies}
        self.l2_ids = {op.op_id for op in library.l2_features}
        self.l3_ids = {op.op_id for op in library.l3_finishes}
        self.rng = random.Random(seed)

        self.concise_l1 = _only_present(
            [
                "l1_b01_thin_plate_extrude",
                "l1_b02_prismatic_extrude",
                "l1_b03_stepped_dual_extrude",
                "l1_b07_revolved_stepped_hub",
                "l1_w2_thin_slotted_sheet_plate",
            ],
            self.l1_ids,
        )
        self.concise_ultra_l1 = _only_present(
            [
                "l1_b01_thin_plate_extrude",
                "l1_b02_prismatic_extrude",
                "l1_b03_stepped_dual_extrude",
                "l1_w2_thin_slotted_sheet_plate",
                "l1_b07_revolved_stepped_hub",
                "l1_b04_freeform_loft_duct",
                "l1_b05_swept_manifold_body",
                "l1_b08_twist_helical_body",
            ],
            self.l1_ids,
        )
        self.concise_l2 = _only_present(
            [
                "l2_f01_cbore_bolt_ring",
                "l2_f02_csk_rect_hole_array",
                "l2_f03_offset2d_stepped_pocket",
                "l2_f04_slotted_mount_cutouts",
                "l2_f05_spline_relief_pocket",
                "l2_f06_stepped_boss_bore",
                "l2_f07_twin_mount_ears",
                "l2_f08_stiffening_gusset_ribs",
                "l2_f09_ellipse_port_collar",
                "l2_f10_vent_cooling_array",
            ],
            self.l2_ids,
        )
        self.edge_l3 = _only_present(
            [
                "l3_s02_vertical_edge_fillet",
                "l3_s03_top_bottom_chamfer",
                "l3_s04_mixed_edge_finish",
                "l3_s01_mirror_symmetry",
            ],
            self.l3_ids,
        )
        self.thin_l1 = _only_present(
            [
                "l1_b01_thin_plate_extrude",
                "l1_w2_thin_slotted_sheet_plate",
                "l1_b05_swept_manifold_body",
            ],
            self.l1_ids,
        )
        self.thin_plate_only_l1 = _only_present(
            ["l1_b01_thin_plate_extrude", "l1_w2_thin_slotted_sheet_plate"],
            self.l1_ids,
        )
        self.thin_flush_l2 = _only_present(
            [
                "l2_f01_cbore_bolt_ring",
                "l2_f02_csk_rect_hole_array",
                "l2_f03_offset2d_stepped_pocket",
                "l2_f04_slotted_mount_cutouts",
                "l2_f05_spline_relief_pocket",
                "l2_f07_twin_mount_ears",
                "l2_f08_stiffening_gusset_ribs",
                "l2_f10_vent_cooling_array",
                "l2_f14_radial_spokes_or_fins",
                "l2_f16_multiview_chamfer_sculpt",
            ],
            self.l2_ids,
        )
        self.protruding_planar_l2 = _only_present(
            [
                "l2_f06_stepped_boss_bore",
                "l2_f07_twin_mount_ears",
                "l2_f08_stiffening_gusset_ribs",
                "l2_f09_ellipse_port_collar",
                "l2_w2_shelled_cup_hood",
            ],
            self.l2_ids,
        )
        self.med_prism_l1 = _only_present(
            [
                "l1_b02_prismatic_extrude",
                "l1_b03_stepped_dual_extrude",
                "l1_b05_swept_manifold_body",
                "l1_b06_multiview_intersect_sculpt",
            ],
            self.l1_ids,
        )
        self.blocky_l1 = _only_present(
            [
                "l1_b02_prismatic_extrude",
                "l1_b03_stepped_dual_extrude",
                "l1_b04_freeform_loft_duct",
                "l1_b06_multiview_intersect_sculpt",
                "l1_b07_revolved_stepped_hub",
                "l1_b08_twist_helical_body",
                "l1_b09_oblique_beveled_housing",
                "l1_b10_hollow_channel_frame",
            ],
            self.l1_ids,
        )
        self.prismatic_no_ff_l2 = _only_present(
            [
                "l2_w2_3axis_cnc_port_block",
                "l2_f13_oblique_angled_boss_cluster",
                "l2_f12_cross_axis_bore_keyway",
                "l2_f16_multiview_chamfer_sculpt",
                "l2_f14_radial_spokes_or_fins",
                "l2_f01_cbore_bolt_ring",
                "l2_f02_csk_rect_hole_array",
                "l2_f03_offset2d_stepped_pocket",
                "l2_f04_slotted_mount_cutouts",
                "l2_f06_stepped_boss_bore",
                "l2_f07_twin_mount_ears",
                "l2_f08_stiffening_gusset_ribs",
                "l2_f10_vent_cooling_array",
                "l2_w2_shelled_cup_hood",
            ],
            self.l2_ids,
        )

        # Dynamic weights updated every 400 accepted samples
        self.natural_weights: dict[str, float] = {
            "natural_thin": 0.34,
            "natural_medium_bossplate": 0.19,
            "natural_medium_rotor": 0.07,
            "natural_medium_prismatic": 0.07,
            "natural_blocky": 0.33,
        }
        self.hard_tier_weights: dict[str, float] = {t: 1.0 for t in HARD80_TIERS}
        self.concise_ultra_weight: float = 0.25
        self.concise_ultra_accepted: int = 0
        self.reweight_log: list[dict[str, Any]] = []

    def _pick_weighted(self, weight_map: dict[str, float]) -> str:
        keys = list(weight_map.keys())
        weights = [max(0.01, float(weight_map[k])) for k in keys]
        return self.rng.choices(keys, weights=weights, k=1)[0]

    def update_adaptive_weights(
        self,
        *,
        accepted_n: int,
        aspect_counts: Counter[str],
        strict_tier_counts: Counter[str],
        geo_tier_counts: Counter[str],
        sub_regime_counts: Counter[str],
    ) -> dict[str, Any]:
        """Re-balance natural aspect weights & hard-tier weights every 400 accepted samples."""
        tot_asp = max(sum(aspect_counts.values()), 1)
        thin_f = aspect_counts.get("thin", 0) / tot_asp
        med_f = aspect_counts.get("medium", 0) / tot_asp
        blk_f = aspect_counts.get("blocky", 0) / tot_asp

        # Gently steer natural sub-recipes toward balanced global thin / medium / blocky (~1/3 each)
        w_thin = float(np.clip(0.35 + 1.5 * (0.333 - thin_f), 0.14, 0.56))
        w_med = float(np.clip(0.35 + 1.5 * (0.333 - med_f), 0.14, 0.56))
        w_blk = float(np.clip(0.30 + 1.2 * (0.333 - blk_f), 0.08, 0.42))
        s = w_thin + w_med + w_blk
        w_thin, w_med, w_blk = w_thin / s, w_med / s, w_blk / s
        self.natural_weights = {
            "natural_thin": round(w_thin, 4),
            "natural_medium_bossplate": round(w_med * 0.55, 4),
            "natural_medium_rotor": round(w_med * 0.25, 4),
            "natural_medium_prismatic": round(w_med * 0.20, 4),
            "natural_blocky": round(w_blk, 4),
        }

        # Gently boost Hard-80 tiers whose strict or geo hit counts lag the median tier
        strict_vals = [strict_tier_counts.get(t, 0) for t in HARD80_TIERS]
        geo_vals = [geo_tier_counts.get(t, 0) for t in HARD80_TIERS]
        med_s = float(np.median(strict_vals)) if strict_vals else 0.0
        med_g = float(np.median(geo_vals)) if geo_vals else 0.0
        new_hw: dict[str, float] = {}
        for t in HARD80_TIERS:
            sc = strict_tier_counts.get(t, 0)
            gc = geo_tier_counts.get(t, 0)
            w = 1.0
            if sc < max(6.0, 0.65 * med_s):
                w += 0.55
            if gc < max(10.0, 0.70 * med_g):
                w += 0.45
            if sc > max(20.0, 1.8 * max(med_s, 1.0)) and gc > max(30.0, 1.8 * max(med_g, 1.0)):
                w *= 0.72
            new_hw[t] = round(float(np.clip(w, 0.55, 2.2)), 3)
        self.hard_tier_weights = new_hw

        # Taper concise_ultra smoothly once ~80-120 ultra-concise ASTs are collected to avoid iou85/ast_dup churn
        self.concise_ultra_accepted = int(sub_regime_counts.get("concise_ultra", 0))
        if self.concise_ultra_accepted >= 115:
            self.concise_ultra_weight = 0.02
        elif self.concise_ultra_accepted >= 80:
            self.concise_ultra_weight = 0.08
        elif self.concise_ultra_accepted >= 50:
            self.concise_ultra_weight = 0.15

        entry = {
            "accepted_n": accepted_n,
            "aspect_fracs": {"thin": round(thin_f, 4), "medium": round(med_f, 4), "blocky": round(blk_f, 4)},
            "natural_weights": dict(self.natural_weights),
            "hard_tier_weights": dict(self.hard_tier_weights),
            "strict_tier_counts": {t: int(strict_tier_counts.get(t, 0)) for t in HARD80_TIERS},
            "geo_tier_counts": {t: int(geo_tier_counts.get(t, 0)) for t in HARD80_TIERS},
            "concise_ultra_weight": self.concise_ultra_weight,
        }
        self.reweight_log.append(entry)
        return entry

    def sample_config(self, regime: str, seed: int) -> tuple[str, dict[str, Any]]:
        """Sample (sub_regime, compose_one_cfg) for the given regime."""
        local_rng = random.Random(seed ^ 0x5A3C9E1)

        if regime == "concise":
            u = local_rng.random()
            if u < self.concise_ultra_weight:
                return (
                    "concise_ultra",
                    {
                        "min_l2": 0,
                        "max_l2": 0,
                        "try_l3": True,
                        "l3_prob": 0.50,
                        "max_faces": 30,
                        "preferred_l1_ids": self.concise_ultra_l1,
                        "preferred_l3_ids": self.edge_l3,
                    },
                )
            if u < self.concise_ultra_weight + 0.45:
                return (
                    "concise_1feat",
                    {
                        "min_l2": 1,
                        "max_l2": 1,
                        "try_l3": True,
                        "l3_prob": 0.45,
                        "max_faces": 30,
                        "preferred_l1_ids": self.concise_l1,
                        "preferred_l2_ids": self.concise_l2,
                        "preferred_l3_ids": self.edge_l3,
                    },
                )
            return (
                "concise_2feat",
                {
                    "min_l2": 1,
                    "max_l2": 2,
                    "try_l3": True,
                    "l3_prob": 0.50,
                    "max_faces": 34,
                    "preferred_l1_ids": self.concise_ultra_l1,
                    "preferred_l2_ids": self.concise_l2 + _only_present(["l2_f12_cross_axis_bore_keyway", "l2_f14_radial_spokes_or_fins", "l2_f16_multiview_chamfer_sculpt"], self.l2_ids),
                    "preferred_l3_ids": self.edge_l3,
                },
            )

        if regime == "natural":
            sub = self._pick_weighted(self.natural_weights)
            if sub == "natural_thin":
                # Mix silhouette-diverse thin plates (with optional mirror to widen footprint & stay <0.15)
                # and thin swept manifold brackets so thin parts never saturate Oh48 IoU < 0.85
                prefer_mirror = local_rng.random() < 0.45
                l3_pref = _only_present(["l3_s01_mirror_symmetry"], self.l3_ids) if prefer_mirror else None
                return (
                    "natural_thin",
                    {
                        "min_l2": 1,
                        "max_l2": 3,
                        "try_l3": True,
                        "l3_prob": 0.80 if prefer_mirror else 0.65,
                        "max_faces": 150,
                        "preferred_l1_ids": self.thin_l1,
                        "preferred_l2_ids": self.thin_flush_l2,
                        "preferred_l3_ids": l3_pref,
                    },
                )
            if sub == "natural_medium_bossplate":
                boss_op = local_rng.choice(self.protruding_planar_l2) if self.protruding_planar_l2 else None
                return (
                    "natural_medium_bossplate",
                    {
                        "min_l2": 2,
                        "max_l2": 3,
                        "try_l3": True,
                        "l3_prob": 0.75,
                        "max_faces": 165,
                        "preferred_l1_ids": self.thin_plate_only_l1,
                        "preferred_l2_ids": self.concise_l2 + _only_present(["l2_w2_shelled_cup_hood"], self.l2_ids),
                        "require_l2_ids": [boss_op] if boss_op else [],
                    },
                )
            if sub == "natural_medium_rotor":
                return (
                    "natural_medium_rotor",
                    {
                        "min_l2": 1,
                        "max_l2": 2,
                        "try_l3": True,
                        "l3_prob": 0.70,
                        "max_faces": 175,
                        "preferred_l1_ids": _only_present(["l1_w2_revolved_spoked_rotor"], self.l1_ids),
                    },
                )
            if sub == "natural_medium_prismatic":
                return (
                    "natural_medium_prismatic",
                    {
                        "min_l2": 2,
                        "max_l2": 3,
                        "try_l3": True,
                        "l3_prob": 0.75,
                        "max_faces": 175,
                        "preferred_l1_ids": self.med_prism_l1,
                    },
                )
            return (
                "natural_blocky",
                {
                    "min_l2": 2,
                    "max_l2": 3,
                    "try_l3": True,
                    "l3_prob": 0.80,
                    "max_faces": 185,
                    "preferred_l1_ids": self.blocky_l1,
                },
            )

        if regime == "hard":
            tier = self._pick_weighted(self.hard_tier_weights)
            deep = local_rng.random() < 0.62
            return self._hard_tier_config(tier, deep=deep, local_rng=local_rng)

        # regime == "creative": unconstrained OOD cross-class composition across all 48 operators!
        return (
            "creative_unconstrained",
            {
                "min_l2": 2,
                "max_l2": 4,
                "try_l3": True,
                "l3_prob": 0.75,
                "max_faces": 195,
            },
        )

    def _hard_tier_config(
        self,
        tier: str,
        *,
        deep: bool,
        local_rng: random.Random,
    ) -> tuple[str, dict[str, Any]]:
        def _shuf(ids: list[str]) -> list[str]:
            xs = _only_present(ids, self.l2_ids)
            local_rng.shuffle(xs)
            return xs

        if tier == "01_oblique_multi_axis":
            req = ["l2_f13_oblique_angled_boss_cluster"]
            if deep:
                req.append(local_rng.choice(["l2_w2_3axis_cnc_port_block", "l2_f16_multiview_chamfer_sculpt", "l2_f15_swept_bypass_tube"]))
            return (
                "hard_01_oblique",
                {
                    "min_l2": 4 if deep else 2,
                    "max_l2": 5 if deep else 4,
                    "try_l3": True,
                    "l3_prob": 0.90,
                    "max_faces": 195,
                    "preferred_l1_ids": _only_present(
                        ["l1_b09_oblique_beveled_housing", "l1_b06_multiview_intersect_sculpt", "l1_b04_freeform_loft_duct", "l1_b03_stepped_dual_extrude"],
                        self.l1_ids,
                    ),
                    "require_l2_ids": _shuf(req),
                },
            )

        if tier == "02_freeform_loft_spline":
            req = ["l2_f05_spline_relief_pocket"]
            if deep:
                req.append(local_rng.choice(["l2_w2_3axis_cnc_port_block", "l2_f13_oblique_angled_boss_cluster"]))
            return (
                "hard_02_loft_spline",
                {
                    "min_l2": 4 if deep else 2,
                    "max_l2": 5 if deep else 4,
                    "try_l3": True,
                    "l3_prob": 0.85,
                    "max_faces": 195,
                    "preferred_l1_ids": _only_present(
                        ["l1_b04_freeform_loft_duct", "l1_b08_twist_helical_body", "l1_b06_multiview_intersect_sculpt"],
                        self.l1_ids,
                    ),
                    "require_l2_ids": _shuf(req),
                },
            )

        if tier == "03_sweep_torus_manifold":
            req = ["l2_f15_swept_bypass_tube"]
            if deep:
                req.append(local_rng.choice(["l2_w2_3axis_cnc_port_block", "l2_f13_oblique_angled_boss_cluster"]))
            return (
                "hard_03_sweep_manifold",
                {
                    "min_l2": 4 if deep else 2,
                    "max_l2": 5 if deep else 4,
                    "try_l3": True,
                    "l3_prob": 0.85,
                    "max_faces": 195,
                    "preferred_l1_ids": _only_present(
                        ["l1_b05_swept_manifold_body", "l1_b09_oblique_beveled_housing", "l1_b03_stepped_dual_extrude", "l1_b04_freeform_loft_duct"],
                        self.l1_ids,
                    ),
                    "require_l2_ids": _shuf(req),
                },
            )

        if tier == "04_revolve_spoked_hub":
            use_rotor = local_rng.random() < 0.50 and ("l1_w2_revolved_spoked_rotor" in self.l1_ids)
            if use_rotor:
                req = (
                    ["l2_f13_oblique_angled_boss_cluster", "l2_f15_swept_bypass_tube", "l2_w2_3axis_cnc_port_block"]
                    if deep
                    else ["l2_f13_oblique_angled_boss_cluster", "l2_f14_radial_spokes_or_fins"]
                )
                l1s = ["l1_w2_revolved_spoked_rotor"]
            else:
                req = (
                    ["l2_w2_3axis_cnc_port_block", "l2_f13_oblique_angled_boss_cluster", "l2_f14_radial_spokes_or_fins"]
                    if deep
                    else ["l2_f13_oblique_angled_boss_cluster", "l2_f14_radial_spokes_or_fins"]
                )
                l1s = ["l1_b07_revolved_stepped_hub"]
            return (
                "hard_04_revolve_spoked",
                {
                    "min_l2": 4 if deep else 3,
                    "max_l2": 5 if deep else 4,
                    "try_l3": True,
                    "l3_prob": 0.85,
                    "max_faces": 195,
                    "preferred_l1_ids": _only_present(l1s, self.l1_ids),
                    "require_l2_ids": _shuf(req),
                },
            )

        if tier == "05_shell_cavity_housing":
            use_body_shell = local_rng.random() < 0.45 and ("l2_f11_shell_cavity_wall" in self.l2_ids)
            if use_body_shell:
                # Shell first while host solid is clean, then add oblique / cross-axis features
                rest = _shuf(["l2_f13_oblique_angled_boss_cluster"] if deep else [])
                req = _only_present(["l2_f11_shell_cavity_wall"], self.l2_ids) + rest
                l1s = ["l1_b02_prismatic_extrude", "l1_b03_stepped_dual_extrude", "l1_b09_oblique_beveled_housing"]
            else:
                req = _shuf(
                    ["l2_w2_shelled_cup_hood", "l2_w2_3axis_cnc_port_block"]
                    if deep
                    else ["l2_w2_shelled_cup_hood", "l2_f13_oblique_angled_boss_cluster"]
                )
                l1s = ["l1_b09_oblique_beveled_housing", "l1_b10_hollow_channel_frame", "l1_b03_stepped_dual_extrude", "l1_b02_prismatic_extrude"]
            return (
                "hard_05_shell_cavity",
                {
                    "min_l2": 3,
                    "max_l2": 4,
                    "try_l3": True,
                    "l3_prob": 0.85,
                    "max_faces": 195,
                    "preferred_l1_ids": _only_present(l1s, self.l1_ids),
                    "require_l2_ids": req,
                },
            )

        if tier == "06_multiview_sculpt":
            req = (
                ["l2_f16_multiview_chamfer_sculpt", "l2_f05_spline_relief_pocket", "l2_w2_3axis_cnc_port_block", "l2_f13_oblique_angled_boss_cluster"]
                if deep
                else ["l2_f16_multiview_chamfer_sculpt", "l2_f05_spline_relief_pocket"]
            )
            return (
                "hard_06_multiview_sculpt",
                {
                    "min_l2": 5 if deep else 3,
                    "max_l2": 5 if deep else 4,
                    "try_l3": True,
                    "l3_prob": 0.85,
                    "max_faces": 195,
                    "preferred_l1_ids": _only_present(
                        ["l1_b06_multiview_intersect_sculpt", "l1_b04_freeform_loft_duct", "l1_b08_twist_helical_body"],
                        self.l1_ids,
                    ),
                    "require_l2_ids": _shuf(req),
                },
            )

        if tier == "07_prismatic_3axis_mech":
            req = (
                ["l2_w2_3axis_cnc_port_block", "l2_f13_oblique_angled_boss_cluster", "l2_f12_cross_axis_bore_keyway", "l2_f16_multiview_chamfer_sculpt"]
                if deep
                else ["l2_w2_3axis_cnc_port_block", "l2_f12_cross_axis_bore_keyway"]
            )
            return (
                "hard_07_3axis_mech",
                {
                    "min_l2": 4 if deep else 3,
                    "max_l2": 5 if deep else 4,
                    "try_l3": True,
                    "l3_prob": 0.90,
                    "max_faces": 195,
                    "preferred_l1_ids": _only_present(
                        ["l1_b09_oblique_beveled_housing", "l1_b10_hollow_channel_frame", "l1_b03_stepped_dual_extrude"],
                        self.l1_ids,
                    ),
                    "preferred_l2_ids": self.prismatic_no_ff_l2,
                    "require_l2_ids": _shuf(req),
                },
            )

        # 08_hybrid_rare_ops
        rare_pair = local_rng.sample(
            _only_present(
                [
                    "l2_f09_ellipse_port_collar",
                    "l2_f03_offset2d_stepped_pocket",
                    "l2_f15_swept_bypass_tube",
                    "l2_f05_spline_relief_pocket",
                ],
                self.l2_ids,
            ),
            k=2,
        )
        if deep:
            rare_pair.append(local_rng.choice(["l2_w2_3axis_cnc_port_block", "l2_f13_oblique_angled_boss_cluster"]))
        return (
            "hard_08_hybrid_rare",
            {
                "min_l2": 4 if deep else 3,
                "max_l2": 5 if deep else 4,
                "try_l3": True,
                "l3_prob": 0.90,
                "max_faces": 195,
                "preferred_l1_ids": _only_present(
                    ["l1_b08_twist_helical_body", "l1_w2_revolved_spoked_rotor", "l1_b04_freeform_loft_duct", "l1_b05_swept_manifold_body", "l1_b07_revolved_stepped_hub"],
                    self.l1_ids,
                ),
                "require_l2_ids": _shuf(rare_pair),
            },
        )


# ---------------------------------------------------------------------------
# Worker Execution
# ---------------------------------------------------------------------------

def _worker_compose_one(task: tuple[str, int, str, str, dict[str, Any], float]) -> dict[str, Any]:
    lib_dir, seed, regime, sub_regime, cfg, timeout_s = task
    try:
        lib = _get_worker_library(lib_dir)
        rng = random.Random(seed)
        prog = compose_one(rng, lib, cfg, timeout_s=timeout_s)
    except Exception as exc:
        return {
            "ok": False,
            "reason": "compose_exc",
            "error": f"{type(exc).__name__}: {exc}",
            "seed": seed,
            "regime": regime,
            "sub_regime": sub_regime,
        }

    if prog is None or not prog.exec_result.valid or prog.exec_result.shape is None:
        return {
            "ok": False,
            "reason": "compose_failed",
            "seed": seed,
            "regime": regime,
            "sub_regime": sub_regime,
        }

    r100_rep = dict(prog.r100_report or {})
    if not r100_rep.get("ok"):
        return {
            "ok": False,
            "reason": "r100_failed",
            "seed": seed,
            "regime": regime,
            "sub_regime": sub_regime,
        }

    try:
        geo = extract_brep_descriptors(prog.exec_result.shape)
        if geo is None:
            return {"ok": False, "reason": "brep_desc_failed", "seed": seed, "regime": regime, "sub_regime": sub_regime}
        cd = extract_code_descriptors(prog.code)
        grid = voxelize_32(prog.exec_result.shape, seed=0)
        if grid is None:
            return {"ok": False, "reason": "vox_failed", "seed": seed, "regime": regime, "sub_regime": sub_regime}
        packed = np.packbits(grid.reshape(-1)).astype(np.uint8)
        tiers = classify_hard80_tiers_detailed(geo, cd)
        bcell = behavior_cell(geo, cd)
        deco = audit_decorations(prog.code)
    except Exception as exc:
        return {
            "ok": False,
            "reason": "desc_exc",
            "error": f"{type(exc).__name__}: {exc}",
            "seed": seed,
            "regime": regime,
            "sub_regime": sub_regime,
        }

    ops_used = list(prog.ops_used)
    l0_ops = [str(o["op_id"]) for o in ops_used if o.get("layer") == "L0"]
    l1_list = [str(o["op_id"]) for o in ops_used if o.get("layer") == "L1"]
    l1_op = l1_list[0] if l1_list else "unknown_l1"
    l2_ops = [str(o["op_id"]) for o in ops_used if o.get("layer") == "L2"]
    l3_list = [str(o["op_id"]) for o in ops_used if o.get("layer") == "L3"]
    l3_op = l3_list[0] if l3_list else None
    op_chain = [str(o["op_id"]) for o in ops_used]

    deco_label = str(deco.get("label", "unknown")) if isinstance(deco, dict) else str(deco)

    return {
        "ok": True,
        "seed": seed,
        "regime": regime,
        "sub_regime": sub_regime,
        "family": f"topoop_{regime}_{l1_op}",
        "family_tag": sub_regime,
        "base_name": l1_op,
        "feature_names": l2_ops + ([l3_op] if l3_op else []),
        "op_chain": op_chain,
        "ops_used": ops_used,
        "l0_ops": l0_ops,
        "l1_op": l1_op,
        "l2_ops": l2_ops,
        "l3_op": l3_op,
        "code": prog.code,
        "linear_params": list(prog.linear_params),
        "aux_params": list(prog.aux_params),
        "r100_report": r100_rep,
        "r100_rel_err": float(r100_rep.get("r100_rel_err", 0.0)),
        "datum_gap": float(r100_rep.get("datum_origin_gap", 0.0)),
        "deco_label": deco_label,
        "geo": geo,
        "code_desc": cd,
        "ast_hash": str(cd.get("canonical_ast_hash") or ""),
        "behavior_cell": list(bcell),
        "hard80_strict": list(tiers["strict_tiers"]),
        "hard80_geo": list(tiers["geo_tiers"]),
        "strict_tiers": list(tiers["strict_tiers"]),
        "geo_tiers": list(tiers["geo_tiers"]),
        "packed_vox": packed,
    }


# ---------------------------------------------------------------------------
# Cyclic Interleaving & Shared-Schema Arm Writer
# ---------------------------------------------------------------------------

def interleave_cyclically_by_regime(
    items: list[tuple[dict[str, Any], np.ndarray]],
    *,
    arm_name: str,
) -> tuple[list[dict[str, Any]], list[np.ndarray], list[str]]:
    """Interleave accepted samples in the exact 20-sample 25/35/25/15 regime cycle.

    Inside each regime, further round-robin interleaves across sub-regimes so every
    checkpoint prefix (N = 100, 300, 600, 1200, 2400) preserves both regime and
    sub-regime (aspect / Hard-80 tier) balance.
    """
    by_reg_sub: dict[str, dict[str, list[tuple[dict[str, Any], np.ndarray]]]] = {
        r: defaultdict(list) for r in REGIME_ORDER
    }
    for rec, vox in items:
        reg = str(rec.get("regime", "creative"))
        sub = str(rec.get("sub_regime", reg))
        by_reg_sub.setdefault(reg, defaultdict(list))[sub].append((rec, vox))

    # Flatten each regime by round-robin across its sub-regimes
    reg_queues: dict[str, list[tuple[dict[str, Any], np.ndarray]]] = {}
    for reg in REGIME_ORDER:
        sub_map = by_reg_sub.get(reg, {})
        sub_keys = sorted(sub_map.keys())
        q: list[tuple[dict[str, Any], np.ndarray]] = []
        max_len = max((len(sub_map[k]) for k in sub_keys), default=0)
        for k in range(max_len):
            for sk in sub_keys:
                if k < len(sub_map[sk]):
                    q.append(sub_map[sk][k])
        reg_queues[reg] = q

    cursors: dict[str, int] = {r: 0 for r in REGIME_ORDER}
    out_recs: list[dict[str, Any]] = []
    out_vox: list[np.ndarray] = []
    out_ids: list[str] = []

    total_items = sum(len(q) for q in reg_queues.values())
    cycle_pos = 0
    while len(out_recs) < total_items:
        progressed = False
        for _ in range(len(REGIME_CYCLE_20)):
            reg = REGIME_CYCLE_20[cycle_pos % len(REGIME_CYCLE_20)]
            cycle_pos += 1
            q = reg_queues[reg]
            cur = cursors[reg]
            if cur < len(q):
                orig_rec, vox = q[cur]
                cursors[reg] = cur + 1
                idx = len(out_recs)
                seed_val = orig_rec.get("seed", idx)
                sid = f"{arm_name}_{idx:05d}_{reg}_s{seed_val}"
                rec = dict(orig_rec)
                rec["sample_id"] = sid
                rec["arm"] = arm_name
                out_recs.append(rec)
                out_vox.append(vox)
                out_ids.append(sid)
                progressed = True
                break
        if not progressed:
            break

    return out_recs, out_vox, out_ids


def write_arm_artifacts(
    out_dir: str | Path,
    records: list[dict[str, Any]],
    vox_list: list[np.ndarray],
    sample_ids: list[str],
    gen_stats: dict[str, Any],
    *,
    write_voxels_32_alias: bool = True,
) -> None:
    o_dir = Path(out_dir)
    o_dir.mkdir(parents=True, exist_ok=True)

    with (o_dir / "samples.jsonl").open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(_to_jsonable(rec), ensure_ascii=False) + "\n")

    packed_mat = (
        np.stack(vox_list, axis=0).astype(np.uint8)
        if vox_list
        else np.zeros((0, 4096), dtype=np.uint8)
    )
    sid_arr = np.asarray(sample_ids, dtype=str)

    # Canonical filename/keys matching scripts/evaluate_arm.py & all baseline arms
    np.savez_compressed(
        str(o_dir / "voxels.npz"),
        packed_grids=packed_mat,
        sample_ids=sid_arr,
    )
    # Also emit voxels_32.npz (packed, sample_ids) for TopoOp spec compatibility
    if write_voxels_32_alias:
        np.savez_compressed(
            str(o_dir / "voxels_32.npz"),
            packed=packed_mat,
            sample_ids=sid_arr,
        )

    (o_dir / "gen_stats.json").write_text(
        json.dumps(_to_jsonable(gen_stats), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Main Production Sampler Driver
# ---------------------------------------------------------------------------

def sample_topoop_corpus(
    *,
    lib_dir: str | Path = DEFAULT_LIB_DIR,
    out_dir: str | Path,
    target_n: int = 2400,
    arm_name: str = "scale2400_topoop",
    max_workers: int = 20,
    inflight_mult: int = 2,
    dedup_batch_size: int = 32,
    intra_iou_max: float = 0.85,
    bench_iou_max: float = 0.95,
    exact_pool_limit: int = 10_000,
    reweight_interval: int = 400,
    timeout_s: float = 15.0,
    max_total_attempts: int | None = None,
    seed: int = 20261224,
    bench_npz_path: str | Path | None = DEFAULT_BENCH1K_NPZ,
    bench_json_path: str | Path | None = DEFAULT_BENCH1K_JSON,
    run_lsh_benchmark: bool = True,
    verbose: bool = True,
) -> tuple[list[dict[str, Any]], list[np.ndarray], list[str], dict[str, Any]]:
    """Sample `target_n` verified, deduplicated, leak-free TopoOp-CAD programs."""
    t0 = time.monotonic()
    lib_path = Path(lib_dir).resolve()
    library = OperatorLibrary.load_from_dir(lib_path)
    all_op_ids = [
        op.op_id
        for op in (
            library.l0_profiles
            + library.l0_paths
            + library.l1_bodies
            + library.l2_features
            + library.l3_finishes
        )
    ]

    # Exact target quotas per regime (25% concise, 35% natural, 25% hard, 15% creative)
    n_concise = int(round(REGIME_RATIOS["concise"] * target_n))
    n_natural = int(round(REGIME_RATIOS["natural"] * target_n))
    n_hard = int(round(REGIME_RATIOS["hard"] * target_n))
    n_creative = max(0, target_n - n_concise - n_natural - n_hard)
    regime_targets = {
        "concise": n_concise,
        "natural": n_natural,
        "hard": n_hard,
        "creative": n_creative,
    }

    if max_total_attempts is None:
        max_total_attempts = max(int(target_n * 3.5), target_n + 1000)

    dedup = ScalableDedupIndex(
        intra_iou_max=intra_iou_max,
        bench_iou_max=bench_iou_max,
        exact_pool_limit=exact_pool_limit,
        bench_npz_path=bench_npz_path,
        bench_json_path=bench_json_path,
    )
    scheduler = AdaptiveRegimeScheduler(library, seed=seed)

    accepted_items: list[tuple[dict[str, Any], np.ndarray]] = []
    regime_accepted: Counter[str] = Counter()
    sub_regime_accepted: Counter[str] = Counter()
    aspect_accepted: Counter[str] = Counter()
    strict_tier_accepted: Counter[str] = Counter()
    geo_tier_accepted: Counter[str] = Counter()
    op_usage_counts: Counter[str] = Counter()
    rejects: Counter[str] = Counter()

    total_attempts = 0
    total_valid = 0
    next_seed = seed
    next_reweight_at = reweight_interval
    max_inflight = max(max_workers * inflight_mult, dedup_batch_size)

    if verbose:
        print(
            f"[topoop.sampler] start arm={arm_name} target_n={target_n} ops={len(all_op_ids)} "
            f"quotas={regime_targets} workers={max_workers} bench1k={dedup.bench_n} "
            f"intra_iou<{intra_iou_max} bench_iou<{bench_iou_max}",
            flush=True,
        )

    inflight_by_regime: Counter[str] = Counter()
    pending_by_regime: Counter[str] = Counter()

    def _pick_next_regime() -> str | None:
        # Strictly account for accepted + pending + inflight so we never waste quota_full
        rem = [
            (
                r,
                regime_targets[r] - regime_accepted[r] - pending_by_regime[r] - inflight_by_regime[r],
                regime_targets[r] - regime_accepted[r],
            )
            for r in REGIME_ORDER
            if regime_accepted[r] < regime_targets[r]
        ]
        if not rem:
            return None
        need_now = [(r, eff / max(regime_targets[r], 1)) for r, eff, _ in rem if eff > 0]
        if not need_now:
            return None
        need_now.sort(key=lambda kv: (-kv[1], kv[0]))
        top_frac = need_now[0][1]
        near_top = [r for r, f in need_now if f >= top_frac - 0.08]
        return scheduler.rng.choice(near_top)

    def _can_accept(cand: dict[str, Any]) -> bool:
        if len(accepted_items) + batch_reserved_total[0] >= target_n:
            return False
        reg = str(cand["regime"])
        return (regime_accepted[reg] + batch_reserved_reg[reg]) < regime_targets[reg]

    batch_reserved_total = [0]
    batch_reserved_reg: Counter[str] = Counter()

    def _on_accept_reserve(cand: dict[str, Any]) -> None:
        batch_reserved_total[0] += 1
        batch_reserved_reg[str(cand["regime"])] += 1

    pending_valid: list[dict[str, Any]] = []
    inflight: dict[Any, tuple[int, str, str]] = {}
    last_log_n = 0

    def _flush_pending() -> None:
        nonlocal next_reweight_at, last_log_n
        if not pending_valid:
            return
        batch = list(pending_valid)
        pending_valid.clear()
        pending_by_regime.clear()
        batch_reserved_total[0] = 0
        batch_reserved_reg.clear()
        acc_list, b_rej = dedup.filter_and_accept_batch(
            batch,
            can_accept_fn=_can_accept,
            on_accept_fn=_on_accept_reserve,
        )
        rejects.update(b_rej)
        for c in acc_list:
            vox = c.pop("packed_vox")
            accepted_items.append((c, vox))
            reg = str(c["regime"])
            sub = str(c["sub_regime"])
            regime_accepted[reg] += 1
            sub_regime_accepted[sub] += 1
            aspect_accepted[str((c.get("geo") or {}).get("aspect_bucket", "unknown"))] += 1
            for t in c.get("hard80_strict") or []:
                strict_tier_accepted[t] += 1
            for t in c.get("hard80_geo") or []:
                geo_tier_accepted[t] += 1
            for oid in set(c.get("op_chain") or []):
                op_usage_counts[oid] += 1

        while len(accepted_items) >= next_reweight_at and next_reweight_at < target_n:
            rw = scheduler.update_adaptive_weights(
                accepted_n=len(accepted_items),
                aspect_counts=aspect_accepted,
                strict_tier_counts=strict_tier_accepted,
                geo_tier_counts=geo_tier_accepted,
                sub_regime_counts=sub_regime_accepted,
            )
            if verbose:
                print(
                    f"  [reweight@{rw['accepted_n']}] aspect={rw['aspect_fracs']} "
                    f"strict_tiers={sum(1 for v in rw['strict_tier_counts'].values() if v > 0)}/8 "
                    f"geo_tiers={sum(1 for v in rw['geo_tier_counts'].values() if v > 0)}/8",
                    flush=True,
                )
            next_reweight_at += reweight_interval

        if verbose and (len(accepted_items) - last_log_n >= 100 or len(accepted_items) >= target_n):
            el = time.monotonic() - t0
            sps = len(accepted_items) / max(el, 1e-6)
            print(
                f"  [prog] acc={len(accepted_items)}/{target_n} att={total_attempts} valid={total_valid} "
                f"yield={len(accepted_items)/max(total_attempts,1):.3f} sps={sps:.2f} "
                f"reg={dict(regime_accepted)} asp={dict(aspect_accepted)} "
                f"ast_dup={rejects['ast_dup']} iou85={rejects['iou85_dup']} "
                f"leak={rejects['bench1k_geo_leak']+rejects['bench1k_ast_leak']} "
                f"ops={len(op_usage_counts)}/{len(all_op_ids)} ({el:.1f}s)",
                flush=True,
            )
            last_log_n = len(accepted_items)

    ctx = mp.get_context("spawn")
    submitted_attempts = 0
    pool_respawns = 0
    max_pool_respawns = 50

    while len(accepted_items) < target_n and submitted_attempts < max_total_attempts:
        try:
            with ProcessPoolExecutor(
                max_workers=max_workers,
                mp_context=ctx,
                initializer=_worker_init,
                max_tasks_per_child=120,
            ) as pool:
                while len(accepted_items) < target_n and (submitted_attempts < max_total_attempts or inflight):
                    # Submit tasks up to max_inflight while respecting exact remaining regime quotas
                    while (
                        len(inflight) < max_inflight
                        and len(accepted_items) < target_n
                        and submitted_attempts < max_total_attempts
                    ):
                        reg = _pick_next_regime()
                        if reg is None:
                            break
                        next_seed += 1
                        sub_reg, cfg = scheduler.sample_config(reg, next_seed)
                        fut = pool.submit(_worker_compose_one, (str(lib_path), next_seed, reg, sub_reg, cfg, timeout_s))
                        inflight[fut] = (next_seed, reg, sub_reg)
                        inflight_by_regime[reg] += 1
                        submitted_attempts += 1

                    if not inflight:
                        if pending_valid:
                            _flush_pending()
                            continue
                        break

                    done, _ = wait(inflight.keys(), timeout=5.0, return_when=FIRST_COMPLETED)
                    pool_broken = False
                    for fut in done:
                        s_val, reg, sub_reg = inflight.pop(fut)
                        inflight_by_regime[reg] = max(0, inflight_by_regime[reg] - 1)
                        total_attempts += 1
                        try:
                            res = fut.result(timeout=1.0)
                        except BrokenProcessPool:
                            rejects["worker_segfault"] += 1
                            pool_broken = True
                            break
                        except Exception as exc:
                            rejects["worker_exc"] += 1
                            if verbose and rejects["worker_exc"] <= 5:
                                print(f"  [worker_exc] seed={s_val} reg={reg} sub={sub_reg}: {type(exc).__name__}: {exc}", flush=True)
                            continue
                        if not res.get("ok"):
                            rejects[str(res.get("reason", "compose_failed"))] += 1
                            continue
                        total_valid += 1
                        pending_valid.append(res)
                        pending_by_regime[reg] += 1

                    if pool_broken:
                        raise BrokenProcessPool("child worker terminated abruptly (OCC C++ crash)")

                    if (
                        len(pending_valid) >= dedup_batch_size
                        or (len(accepted_items) + len(pending_valid) >= target_n)
                        or (not inflight and pending_valid)
                    ):
                        _flush_pending()

                    if len(accepted_items) >= target_n:
                        for fut in list(inflight.keys()):
                            fut.cancel()
                        inflight.clear()
                        inflight_by_regime.clear()
                        break

                _flush_pending()
        except BrokenProcessPool as exc:
            pool_respawns += 1
            rejects["pool_respawn"] += 1
            lost_n = len(inflight)
            inflight.clear()
            inflight_by_regime.clear()
            _flush_pending()
            if verbose:
                print(
                    f"  [pool_respawn #{pool_respawns}] {exc} (lost {lost_n} inflight; "
                    f"preserved acc={len(accepted_items)}/{target_n}, respawning {max_workers} workers)",
                    flush=True,
                )
            if pool_respawns >= max_pool_respawns:
                raise RuntimeError(f"Exceeded max_pool_respawns={max_pool_respawns}") from exc

    _flush_pending()

    # Exact cyclic interleaving so N = 100, 300, 600, 1200, 2400 slices share identical proportions
    inter_recs, inter_vox, inter_ids = interleave_cyclically_by_regime(accepted_items, arm_name=arm_name)
    sampling_wall_s = time.monotonic() - t0

    # Empirical million-scale LSH benchmark on the final deduplicated pool
    lsh_bench = (
        dedup.benchmark_lsh_recall(n_queries=min(200, len(inter_recs)), seed=seed + 99)
        if run_lsh_benchmark and len(inter_recs) >= 20
        else {}
    )

    # Operator utilization stats across all 48 library ops
    used_ops = sorted(oid for oid in all_op_ids if op_usage_counts.get(oid, 0) > 0)
    missing_ops = sorted(oid for oid in all_op_ids if op_usage_counts.get(oid, 0) == 0)

    gen_stats: dict[str, Any] = {
        "arm": arm_name,
        "lib_dir": str(lib_path),
        "out_dir": str(Path(out_dir).resolve()),
        "target_n": int(target_n),
        "accepted_n": len(inter_recs),
        "attempted_n": int(total_attempts),
        "valid_n": int(total_valid),
        "valid_rate": round(float(total_valid / max(total_attempts, 1)), 4),
        "yield_rate": round(float(len(inter_recs) / max(total_attempts, 1)), 4),
        "wall_time_s": round(sampling_wall_s, 2),
        "workers": int(max_workers),
        "samples_per_sec_total": round(float(len(inter_recs) / max(sampling_wall_s, 1e-6)), 4),
        "samples_per_sec_per_core": round(float(len(inter_recs) / max(sampling_wall_s * max_workers, 1e-6)), 5),
        "interleaving": "exact_20slot_cycle_25concise_35natural_25hard_15creative",
        "regime_targets": regime_targets,
        "regime_counts": dict(Counter(str(r["regime"]) for r in inter_recs)),
        "sub_regime_counts": dict(Counter(str(r["sub_regime"]) for r in inter_recs)),
        "aspect_counts": dict(Counter(str((r.get("geo") or {}).get("aspect_bucket", "unknown")) for r in inter_recs)),
        "hard80_strict_tier_counts": {t: int(strict_tier_accepted.get(t, 0)) for t in HARD80_TIERS},
        "hard80_geo_tier_counts": {t: int(geo_tier_accepted.get(t, 0)) for t in HARD80_TIERS},
        "uniq_ast_hashes": len({r["ast_hash"] for r in inter_recs if r.get("ast_hash")}),
        "intra_iou_max": float(intra_iou_max),
        "bench_iou_max": float(bench_iou_max),
        "bench_index_source": dedup.bench_source,
        "bench_index_n": dedup.bench_n,
        "rejections": dict(rejects),
        "operator_utilization": {
            "n_library_ops": len(all_op_ids),
            "n_used_ops": len(used_ops),
            "utilization_rate": round(float(len(used_ops) / max(len(all_op_ids), 1)), 4),
            "missing_ops": missing_ops,
            "per_op_counts": {oid: int(op_usage_counts.get(oid, 0)) for oid in all_op_ids},
        },
        "adaptive_reweight_log": scheduler.reweight_log,
        "lsh_benchmark": lsh_bench,
    }

    write_arm_artifacts(out_dir, inter_recs, inter_vox, inter_ids, gen_stats)
    if verbose:
        print(
            f"[topoop.sampler] DONE accepted={len(inter_recs)}/{target_n} "
            f"yield={gen_stats['yield_rate']:.4f} valid_rate={gen_stats['valid_rate']:.4f} "
            f"sps={gen_stats['samples_per_sec_total']:.2f} ({gen_stats['samples_per_sec_per_core']:.4f}/core) "
            f"ops={len(used_ops)}/{len(all_op_ids)} wall={sampling_wall_s:.1f}s",
            flush=True,
        )
    return inter_recs, inter_vox, inter_ids, gen_stats


def _main() -> None:
    ap = argparse.ArgumentParser(description="TopoOp-CAD million-scale-ready production sampler")
    ap.add_argument("--lib-dir", default=str(DEFAULT_LIB_DIR))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target-n", type=int, default=2400)
    ap.add_argument("--arm-name", default="scale2400_topoop")
    ap.add_argument("--max-workers", type=int, default=20)
    ap.add_argument("--dedup-batch-size", type=int, default=32)
    ap.add_argument("--intra-iou-max", type=float, default=0.85)
    ap.add_argument("--bench-iou-max", type=float, default=0.95)
    ap.add_argument("--exact-pool-limit", type=int, default=10_000)
    ap.add_argument("--reweight-interval", type=int, default=400)
    ap.add_argument("--timeout-s", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--no-lsh-bench", action="store_true")
    args = ap.parse_args()

    _, _, _, stats = sample_topoop_corpus(
        lib_dir=args.lib_dir,
        out_dir=args.out_dir,
        target_n=args.target_n,
        arm_name=args.arm_name,
        max_workers=args.max_workers,
        dedup_batch_size=args.dedup_batch_size,
        intra_iou_max=args.intra_iou_max,
        bench_iou_max=args.bench_iou_max,
        exact_pool_limit=args.exact_pool_limit,
        reweight_interval=args.reweight_interval,
        timeout_s=args.timeout_s,
        seed=args.seed,
        run_lsh_benchmark=not args.no_lsh_bench,
    )
    print(json.dumps(_to_jsonable(stats), indent=2))


if __name__ == "__main__":
    _main()
