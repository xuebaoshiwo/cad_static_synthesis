#!/usr/bin/env python3
"""Run a CompoBRep synthesis arm and write shared-schema outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compobrep.composer import CompoBRepComposer, REGIME_A, REGIME_B, REGIME_C


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CompoBRep compositional synthesis arm.")
    parser.add_argument("--arm", default="r1_compobrep")
    parser.add_argument("--out-dir", default=str(ROOT / "runs" / "r1_compobrep"))
    parser.add_argument("--module-set", choices=["r1", "r2"], default="r2")
    parser.add_argument("--round1-only", action="store_true", help="Alias for --module-set r1")
    parser.add_argument("--n", type=int, default=0, help="Optional total N (splits 25%% A / 45%% B / 30%% C)")
    parser.add_argument("--n-a", type=int, default=150)
    parser.add_argument("--n-b", type=int, default=270)
    parser.add_argument("--n-c", type=int, default=180)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--step-timeout", type=float, default=10.0)
    parser.add_argument("--cand-timeout", type=float, default=40.0)
    parser.add_argument("--cell-iou-thresh", type=float, default=0.90)
    parser.add_argument("--natural-leak-thresh", type=float, default=0.95)
    parser.add_argument("--max-attempt-factor", type=float, default=12.0)
    parser.add_argument("--disable-port-typing", action="store_true")
    parser.add_argument("--disable-differential-witness", action="store_true")
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    module_set = "r1" if args.round1_only else args.module_set
    n_a, n_b, n_c = args.n_a, args.n_b, args.n_c
    if args.n > 0:
        n_a = int(round(0.25 * args.n))
        n_b = int(round(0.45 * args.n))
        n_c = int(args.n - n_a - n_b)

    quotas: dict[str, int] = {}
    if n_a > 0:
        quotas[REGIME_A] = n_a
    if n_b > 0:
        quotas[REGIME_B] = n_b
    if n_c > 0:
        quotas[REGIME_C] = n_c

    print(
        f"Starting {args.arm}: module_set={module_set}, quotas={quotas}, workers={args.workers}, seed={args.seed}, "
        f"disable_port_typing={args.disable_port_typing}, "
        f"disable_differential_witness={args.disable_differential_witness}",
        flush=True,
    )

    composer = CompoBRepComposer(
        arm=args.arm,
        module_set=module_set,
        workers=args.workers,
        seed=args.seed,
        disable_port_typing=args.disable_port_typing,
        disable_differential_witness=args.disable_differential_witness,
        step_timeout=args.step_timeout,
        cand_timeout=args.cand_timeout,
        cell_iou_thresh=args.cell_iou_thresh,
        natural_leak_thresh=args.natural_leak_thresh,
    )
    records, packed_grids, sample_ids, stats = composer.run(
        quotas,
        max_attempt_factor=args.max_attempt_factor,
        log_every=args.log_every,
    )

    samples_path = out_dir / "samples.jsonl"
    with samples_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    voxels_path = out_dir / "voxels.npz"
    np.savez_compressed(
        str(voxels_path),
        packed_grids=packed_grids,
        sample_ids=np.asarray(sample_ids, dtype=str),
    )

    stats_path = out_dir / "gen_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"DONE {args.arm}: accepted={stats['accepted_n']}/{stats['target_n']} "
        f"attempted={stats['attempted_n']} yield={stats['yield_rate']:.3f} "
        f"wall={stats['wall_time_s']:.1f}s cells={stats['uniq_behavior_cells']}",
        flush=True,
    )
    print(f"Saved:\n  {samples_path}\n  {voxels_path}\n  {stats_path}", flush=True)
    return 0 if stats["accepted_n"] == stats["target_n"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
