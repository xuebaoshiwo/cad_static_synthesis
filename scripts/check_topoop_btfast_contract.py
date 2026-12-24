#!/usr/bin/env python3
"""Verify the end-to-end BT-Fast continuous_r100 SFT data contract & loader for TopoOp-CAD.

Phases:
  export  (cadquery_sandbox): Select 32 stratified samples from scale2400_topoop/samples.jsonl
                              (8 concise, 8 natural spanning thin/medium/blocky,
                               8 hard spanning all 8 Hard-80 geo tiers, 8 creative OOD,
                               covering all 12 L1 bodies), execute in cadquery_sandbox,
                              and export STEP files + official sft_records.json.
  convert (leadcad-base):     Run the EXACT official convert_sharded.py with
                              --geometry-normalization fixed_100_local
                              --step-preprocess continuous_r100 --seed 20261116.
  verify  (leadcad-base):     Check 4-artifact completeness, exact face count match
                              (cadquery_faces == graph_faces == loader_faces),
                              secondary rescaling drift vs 1.0 (<0.5%), load via official
                              Brep2ShapeCadQueryDataset, verify 0 NaN/Inf tensors,
                              and check Qwen3.5-9B chat-template seq_len <= 8192.
  all:                        Orchestrates export -> convert -> verify.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FuturesTimeoutError
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from typing import Any

WORKSPACE = Path(os.environ.get("CAD_SYNTH_ROOT", str(Path(__file__).resolve().parents[1])))
CADQUERY_PY = Path(os.environ.get("CADQUERY_PYTHON", "/shared/envs/cadquery_sandbox/bin/python"))
LEADCAD_PY = Path(os.environ.get("LEADCAD_PYTHON", "/home/ubuntu/miniconda3/envs/leadcad-base/bin/python"))
CONV_CODE = Path(os.environ.get("BTFAST_CONV_CODE", "/shared/code/leadcad_base_uv32_conversion_20261207"))
CONV_SHARDED = Path(
    os.environ.get(
        "BTFAST_CONV_SHARDED",
        "/shared/datasets/grabcad_clean_r100_datum_iou_sum_e1_fixed100_local_20261212/tools/convert_sharded.py",
    )
)
LEADCAD_BASE = Path(os.environ.get("LEADCAD_BASE_ROOT", "/home/ubuntu/ericd/leadcad_base"))
MODEL_PATH = Path(os.environ.get("QWEN_MODEL_PATH", "/shared/models/qwen3.5-9b"))
MAX_SEQ_LEN = 8192
DEFAULT_CONV_SEED = 20261116

DEFAULT_SAMPLES_JSONL = "/shared/ericd/compobrep_synth_20261224/runs/scale2400_topoop/samples.jsonl"
DEFAULT_OUT_DIR = "/shared/ericd/compobrep_synth_20261224/runs/topoop_btfast_check"

ALL_HARD80_TIERS = [
    "01_oblique_multi_axis",
    "02_freeform_loft_spline",
    "03_sweep_torus_manifold",
    "04_revolve_spoked_hub",
    "05_shell_cavity_housing",
    "06_multiview_sculpt",
    "07_prismatic_3axis_mech",
    "08_hybrid_rare_ops",
]


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _stats(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {"count": 0, "min": None, "median": None, "p95": None, "max": None, "mean": None}
    s = sorted(vals)
    n = len(s)
    p95_idx = min(n - 1, int(math.ceil(0.95 * n)) - 1)
    mid = s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    return {
        "count": n,
        "min": round(float(s[0]), 6),
        "median": round(float(mid), 6),
        "p95": round(float(s[p95_idx]), 6),
        "max": round(float(s[-1]), 6),
        "mean": round(float(sum(s) / n), 6),
    }


# ---------------------------------------------------------------------------
# Stratified 32-sample selection for TopoOp-CAD
# ---------------------------------------------------------------------------

def _select_topoop_stratified(jsonl_path: Path, n_per_regime: int, seed: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select 4*n_per_regime (default 32) TopoOp samples:
      - n_per_regime concise (diverse sub_regimes & L1 bodies)
      - n_per_regime natural (explicitly spanning thin / medium / blocky aspect buckets)
      - n_per_regime hard (covering all 8 Hard-80 geo tiers)
      - n_per_regime creative OOD (diverse L1 bodies & cross-class ops)
    Guaranteed to cover all 12 L1 bodies across the selected set, with pure seeded
    structural stratification (no filtering on r100 error or geometry outcomes).
    """
    rows: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("ok", True) and r.get("code"):
                rows.append(r)
    if not rows:
        raise ValueError(f"No valid rows in {jsonl_path}")

    all_l1_bodies = sorted({str(r.get("l1_op") or r.get("base_name") or "") for r in rows if (r.get("l1_op") or r.get("base_name"))})
    rng = random.Random(seed)

    # Shuffle deterministically inside each regime.
    by_regime: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_regime.setdefault(str(r.get("regime") or "unknown"), []).append(r)
    for reg in by_regime:
        rng.shuffle(by_regime[reg])

    selected: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    used_l1_global: Counter[str] = Counter()

    def _sid(r: dict[str, Any]) -> str:
        return str(r.get("sample_id") or r.get("uuid") or f"{r.get('regime')}_{r.get('seed')}")

    def _l1(r: dict[str, Any]) -> str:
        return str(r.get("l1_op") or r.get("base_name") or "unknown")

    def _aspect(r: dict[str, Any]) -> str:
        return str((r.get("geo") or {}).get("aspect_bucket") or "")

    def _pick_best(cands: list[dict[str, Any]], used_l1_local: Counter[str], prefer_strict_tier: str | None = None) -> dict[str, Any] | None:
        pool = [r for r in cands if _sid(r) not in used_ids]
        if not pool:
            return None
        # Purely structural priority:
        # 1) Uncovered L1 globally (guarantees 12/12 L1 bodies)
        # 2) Uncovered L1 inside this regime
        # 3) If hard tier requested, prefer strict tier match as well as geo tier match
        # 4) Least-used L1 globally (balanced distribution)
        def _score(idx_r: tuple[int, dict[str, Any]]) -> tuple[int, int, int, int, int]:
            idx, r = idx_r
            l1 = _l1(r)
            uncov_global = 0 if used_l1_global[l1] == 0 else 1
            uncov_local = 0 if used_l1_local[l1] == 0 else 1
            strict_miss = 0
            if prefer_strict_tier is not None:
                strict_miss = 0 if prefer_strict_tier in (r.get("strict_tiers") or []) else 1
            return (uncov_global, uncov_local, strict_miss, used_l1_global[l1], idx)

        _, chosen = min(enumerate(pool), key=_score)
        return chosen

    # 1) HARD (n_per_regime = 8): cover ALL 8 Hard-80 geo tiers (rarest tiers first!)
    hard_rows = by_regime.get("hard", [])
    hard_picked: list[dict[str, Any]] = []
    hard_l1: Counter[str] = Counter()
    tier_counts = Counter(t for r in hard_rows for t in (r.get("geo_tiers") or []))
    tiers_ordered = sorted(ALL_HARD80_TIERS, key=lambda t: (tier_counts[t], t))
    assigned_tiers: dict[str, str] = {}
    for tier in tiers_ordered[:n_per_regime]:
        cands = [r for r in hard_rows if tier in (r.get("geo_tiers") or [])]
        chosen = _pick_best(cands, hard_l1, prefer_strict_tier=tier)
        if chosen is None:
            chosen = _pick_best(hard_rows, hard_l1)
        if chosen is not None:
            sid = _sid(chosen)
            used_ids.add(sid)
            used_l1_global[_l1(chosen)] += 1
            hard_l1[_l1(chosen)] += 1
            assigned_tiers[sid] = tier
            hard_picked.append(chosen)
    while len(hard_picked) < n_per_regime:
        chosen = _pick_best(hard_rows, hard_l1)
        if chosen is None:
            break
        used_ids.add(_sid(chosen))
        used_l1_global[_l1(chosen)] += 1
        hard_l1[_l1(chosen)] += 1
        hard_picked.append(chosen)
    hard_picked.sort(key=lambda r: assigned_tiers.get(_sid(r), "99"))

    # 2) NATURAL (n_per_regime = 8): explicitly span thin (3) / medium (3) / blocky (2)
    nat_rows = by_regime.get("natural", [])
    nat_picked: list[dict[str, Any]] = []
    nat_l1: Counter[str] = Counter()
    bucket_plan = ["thin", "thin", "thin", "medium", "medium", "medium", "blocky", "blocky"]
    if n_per_regime != 8:
        buckets = ["thin", "medium", "blocky"]
        bucket_plan = [buckets[i % 3] for i in range(n_per_regime)]
    for bkt in bucket_plan:
        cands = [r for r in nat_rows if _aspect(r) == bkt]
        chosen = _pick_best(cands, nat_l1)
        if chosen is None:
            chosen = _pick_best(nat_rows, nat_l1)
        if chosen is not None:
            used_ids.add(_sid(chosen))
            used_l1_global[_l1(chosen)] += 1
            nat_l1[_l1(chosen)] += 1
            nat_picked.append(chosen)

    # 3) CONCISE (n_per_regime = 8): cover concise_ultra (2), concise_1feat (3), concise_2feat (3) & all 8 concise L1s
    conc_rows = by_regime.get("concise", [])
    conc_picked: list[dict[str, Any]] = []
    conc_l1: Counter[str] = Counter()
    conc_sub_plan = ["concise_ultra", "concise_ultra", "concise_1feat", "concise_1feat", "concise_1feat",
                     "concise_2feat", "concise_2feat", "concise_2feat"]
    if n_per_regime != 8:
        subs = ["concise_ultra", "concise_1feat", "concise_2feat"]
        conc_sub_plan = [subs[i % 3] for i in range(n_per_regime)]
    for sub in conc_sub_plan:
        cands = [r for r in conc_rows if str(r.get("sub_regime") or "") == sub]
        chosen = _pick_best(cands, conc_l1)
        if chosen is None:
            chosen = _pick_best(conc_rows, conc_l1)
        if chosen is not None:
            used_ids.add(_sid(chosen))
            used_l1_global[_l1(chosen)] += 1
            conc_l1[_l1(chosen)] += 1
            conc_picked.append(chosen)

    # 4) CREATIVE OOD (n_per_regime = 8): cover any remaining uncovered L1s first, then diverse L1s
    crea_rows = by_regime.get("creative", [])
    crea_picked: list[dict[str, Any]] = []
    crea_l1: Counter[str] = Counter()
    for _ in range(n_per_regime):
        chosen = _pick_best(crea_rows, crea_l1)
        if chosen is None:
            break
        used_ids.add(_sid(chosen))
        used_l1_global[_l1(chosen)] += 1
        crea_l1[_l1(chosen)] += 1
        crea_picked.append(chosen)

    selected = conc_picked + nat_picked + hard_picked + crea_picked

    covered_l1 = sorted({_l1(r) for r in selected})
    covered_hard_geo_tiers = sorted({t for r in hard_picked for t in (r.get("geo_tiers") or [])})
    covered_hard_strict_tiers = sorted({t for r in hard_picked for t in (r.get("strict_tiers") or [])})
    nat_aspect_counts = dict(sorted(Counter(_aspect(r) for r in nat_picked).items()))

    strat_meta = {
        "total_selected": len(selected),
        "regime_counts": dict(sorted(Counter(str(r.get("regime")) for r in selected).items())),
        "unique_l1_count": len(covered_l1),
        "expected_l1_count": len(all_l1_bodies),
        "covered_l1_ops": covered_l1,
        "missing_l1_ops": sorted(set(all_l1_bodies) - set(covered_l1)),
        "natural_aspect_counts": nat_aspect_counts,
        "hard_geo_tiers_covered": covered_hard_geo_tiers,
        "hard_geo_tiers_count": len(covered_hard_geo_tiers),
        "hard_strict_tiers_covered": covered_hard_strict_tiers,
        "hard_assigned_tiers": {k: v for k, v in sorted(assigned_tiers.items())},
        "concise_sub_regimes": dict(sorted(Counter(str(r.get("sub_regime")) for r in conc_picked).items())),
    }
    return selected, strat_meta


# ---------------------------------------------------------------------------
# Phase 1: export (runs in cadquery_sandbox)
# ---------------------------------------------------------------------------

def _export_shape_to_step(shape: Any, step_path: Path) -> tuple[bool, int, str]:
    import cadquery as cq

    step_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = step_path.with_name(f".{step_path.name}.tmp.{os.getpid()}")
    try:
        cq.exporters.export(shape, str(tmp), exportType="STEP")
        if not tmp.is_file() or tmp.stat().st_size < 100:
            tmp.unlink(missing_ok=True)
            return False, 0, "empty_step"
        size = tmp.stat().st_size
        tmp.replace(step_path)
        return True, size, "ok"
    except Exception as exc:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        return False, 0, f"{type(exc).__name__}: {exc}"


def _worker_export_topoop_row(args: tuple[str, dict[str, Any], str, float]) -> dict[str, Any]:
    uuid, row, step_path_str, timeout_s = args
    sys.path.insert(0, str(WORKSPACE))
    from baselines.monolithic.registry import exec_cadquery_isolated
    from compobrep.descriptors import classify_hard80_tiers_detailed, extract_brep_descriptors, extract_code_descriptors

    code = str(row.get("code") or "")
    l1_op = str(row.get("l1_op") or row.get("base_name") or "unknown")
    regime = str(row.get("regime") or "unknown")
    res = exec_cadquery_isolated(code, timeout=timeout_s, keep_shape=True)
    if not res.valid or res.shape is None:
        return {
            "ok": False,
            "stage": "exec",
            "error": str(res.error),
            "uuid": uuid,
            "sample_id": row.get("sample_id"),
            "l1_op": l1_op,
            "regime": regime,
        }

    step_path = Path(step_path_str)
    ok_exp, step_bytes, exp_msg = _export_shape_to_step(res.shape, step_path)
    if not ok_exp:
        return {
            "ok": False,
            "stage": "step_export",
            "error": exp_msg,
            "uuid": uuid,
            "sample_id": row.get("sample_id"),
            "l1_op": l1_op,
            "regime": regime,
        }

    geo = extract_brep_descriptors(res.shape)
    cd = extract_code_descriptors(code)
    tiers = classify_hard80_tiers_detailed(geo, cd)
    jsonl_faces = int((row.get("geo") or {}).get("faces") or 0)

    return {
        "ok": True,
        "uuid": uuid,
        "sample_basename": uuid,
        "sample_id": str(row.get("sample_id") or uuid),
        "regime": regime,
        "sub_regime": str(row.get("sub_regime") or ""),
        "family": str(row.get("family") or l1_op),
        "l0_ops": list(row.get("l0_ops") or []),
        "l1_op": l1_op,
        "l2_ops": list(row.get("l2_ops") or []),
        "l3_op": row.get("l3_op"),
        "op_chain": list(row.get("op_chain") or []),
        "seed": row.get("seed"),
        "code": code,
        "gt_step": str(step_path),
        "step_bytes": step_bytes,
        "r100_rel_err": float(row.get("r100_rel_err")) if row.get("r100_rel_err") is not None else None,
        "datum_origin_gap": float(row.get("datum_gap")) if row.get("datum_gap") is not None else None,
        "decoration_label": str(row.get("deco_label") or "unknown"),
        "faces": int(geo.get("faces", 0)),
        "jsonl_faces": jsonl_faces,
        "aspect_bucket": str(geo.get("aspect_bucket", "")),
        "min_ext": float(geo.get("min_ext", 0.0)) if geo.get("min_ext") is not None else None,
        "h_dir": float(geo.get("h_dir", 0.0)) if geo.get("h_dir") is not None else None,
        "hard80_strict": list(tiers.get("strict_tiers", [])),
        "hard80_geo": list(tiers.get("geo_tiers", [])),
    }


def run_phase_export(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(WORKSPACE))
    out_dir = Path(args.out_dir).resolve()
    steps_dir = out_dir / "steps"
    steps_dir.mkdir(parents=True, exist_ok=True)
    for old in steps_dir.glob("*.step"):
        old.unlink()

    t0 = time.monotonic()
    n_target = int(args.n)
    if n_target % 4 != 0:
        raise ValueError(f"--n must be divisible by 4 (got {n_target})")
    n_per_regime = n_target // 4
    n_workers = max(1, min(int(args.workers), 24))

    src_path = Path(args.samples_jsonl).resolve()
    selected, strat_meta = _select_topoop_stratified(src_path, n_per_regime=n_per_regime, seed=int(args.seed))
    print(
        f"[select] n={strat_meta['total_selected']} regimes={strat_meta['regime_counts']} "
        f"L1={strat_meta['unique_l1_count']}/{strat_meta['expected_l1_count']} "
        f"hard_geo_tiers={strat_meta['hard_geo_tiers_count']}/8 "
        f"nat_aspects={strat_meta['natural_aspect_counts']}",
        flush=True,
    )
    if strat_meta["unique_l1_count"] < strat_meta["expected_l1_count"]:
        raise RuntimeError(f"Stratified selection missed L1 bodies: {strat_meta['missing_l1_ops']}")
    if strat_meta["hard_geo_tiers_count"] < min(8, n_per_regime):
        raise RuntimeError(f"Stratified selection missed Hard-80 geo tiers: {strat_meta['hard_geo_tiers_covered']}")

    tasks = []
    for idx, row in enumerate(selected):
        reg = str(row.get("regime") or "unk")
        l1 = str(row.get("l1_op") or row.get("base_name") or "l1")
        seed_val = row.get("seed", idx)
        safe_id = "".join(
            c if (c.isalnum() or c in "_-") else "_"
            for c in f"topoop_{idx:02d}_{reg}_{l1}_s{seed_val}"
        )
        step_path = steps_dir / f"{safe_id}.step"
        tasks.append((safe_id, row, str(step_path), float(args.exec_timeout)))

    exported: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
        futs = [pool.submit(_worker_export_topoop_row, t) for t in tasks]
        for t, fut in zip(tasks, futs):
            try:
                res = fut.result(timeout=float(args.exec_timeout) + 25.0)
            except FuturesTimeoutError:
                res = {"ok": False, "stage": "timeout", "error": "future_timeout", "uuid": t[0]}
            except Exception as exc:  # noqa: BLE001
                res = {"ok": False, "stage": "worker_exc", "error": f"{type(exc).__name__}: {exc}", "uuid": t[0]}
            if res.get("ok"):
                exported.append(res)
            else:
                failures.append(res)

    exported.sort(key=lambda r: r["uuid"])
    manifest_path = out_dir / "exported_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for r in exported:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    step_list_path = out_dir / "step_list.txt"
    step_list_path.write_text("".join(f"{r['gt_step']}\n" for r in exported), encoding="utf-8")

    sft_rows = [
        {
            "uuid": r["uuid"],
            "sample_basename": r["sample_basename"],
            "gt_step": r["gt_step"],
            "conversations": [{"from": "gpt", "value": r["code"]}],
        }
        for r in exported
    ]
    _write_json(out_dir / "sft_records.json", sft_rows)

    export_summary = {
        "source_mode": "topoop_stratified_jsonl",
        "source_path": str(src_path),
        "requested_n": n_target,
        "attempts": len(tasks),
        "exported_ok": len(exported),
        "failed_attempts": len(failures),
        "step_export_pass_rate": round(len(exported) / max(1, len(tasks)), 4),
        "stratification": strat_meta,
        "exported_regime_counts": dict(sorted(Counter(r["regime"] for r in exported).items())),
        "exported_unique_l1": len({r["l1_op"] for r in exported}),
        "exported_l1_counts": dict(sorted(Counter(r["l1_op"] for r in exported).items())),
        "failure_stages": dict(Counter(f.get("stage", "unknown") for f in failures)),
        "failures": failures,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    _write_json(out_dir / "export_summary.json", export_summary)
    print(
        f"[export] ok={len(exported)}/{n_target} (failed={len(failures)}, "
        f"unique_l1={export_summary['exported_unique_l1']}/12) in {export_summary['elapsed_seconds']}s",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Phase 2: convert (runs in leadcad-base)
# ---------------------------------------------------------------------------

def run_phase_convert(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir).resolve()
    b2s_dir = out_dir / "b2s"
    step_list = out_dir / "step_list.txt"
    if not step_list.is_file():
        raise FileNotFoundError(f"Missing {step_list}; run --phase export first")

    if b2s_dir.exists():
        shutil.rmtree(b2s_dir)
    b2s_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{CONV_CODE / 'cad_encoder'}:{CONV_CODE / 'external'}"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONUNBUFFERED"] = "1"

    n_workers = max(1, min(int(args.workers), 24))
    cmd = [
        str(LEADCAD_PY),
        str(CONV_SHARDED),
        "--file-list", str(step_list),
        "--output-root", str(b2s_dir),
        "--num-processes", str(n_workers),
        "--timeout", str(int(args.conv_timeout)),
        "--geometry-normalization", "fixed_100_local",
        "--step-preprocess", "continuous_r100",
        "--seed", str(int(args.conv_seed)),
    ]
    print("[convert] running:", " ".join(cmd), flush=True)
    t0 = time.monotonic()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    elapsed = round(time.monotonic() - t0, 2)
    (out_dir / "convert_stdout.log").write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr, encoding="utf-8")

    geo_json = b2s_dir / "geometry.json"
    if not geo_json.is_file():
        _write_json(geo_json, {
            "geometry_normalization": "fixed_100_local",
            "local_frame": "per_patch",
            "step_preprocess": "continuous_r100",
            "seed": int(args.conv_seed),
        })

    conv_summary = {}
    if (b2s_dir / "summary.json").is_file():
        conv_summary = json.loads((b2s_dir / "summary.json").read_text(encoding="utf-8"))
    err_lines = []
    if (b2s_dir / "errors.log").is_file():
        err_lines = [ln.strip() for ln in (b2s_dir / "errors.log").read_text(encoding="utf-8").splitlines() if ln.strip()]

    _write_json(out_dir / "convert_wrapper_summary.json", {
        "returncode": proc.returncode,
        "elapsed_seconds": elapsed,
        "command": cmd,
        "converter_summary": conv_summary,
        "error_lines": err_lines,
    })
    print(f"[convert] rc={proc.returncode} elapsed={elapsed}s stats={conv_summary.get('stats')} errors={len(err_lines)}", flush=True)
    if proc.returncode != 0:
        print(proc.stderr[-2000:], flush=True)
        raise SystemExit(proc.returncode)


# ---------------------------------------------------------------------------
# Phase 3: verify (runs in leadcad-base)
# ---------------------------------------------------------------------------

def _check_tensors_finite(obj: Any, prefix: str = "") -> tuple[int, int, int, dict[str, dict[str, Any]]]:
    import dgl
    import torch

    n_tensors = 0
    n_nan = 0
    n_inf = 0
    shapes: dict[str, dict[str, Any]] = {}

    if isinstance(obj, torch.Tensor):
        n_tensors += 1
        if obj.is_floating_point() or obj.is_complex():
            if torch.isnan(obj).any().item():
                n_nan += 1
            if torch.isinf(obj).any().item():
                n_inf += 1
        shapes[prefix or "tensor"] = {"shape": list(obj.shape), "dtype": str(obj.dtype)}
    elif isinstance(obj, dgl.DGLGraph):
        for k, v in obj.ndata.items():
            t, na, inf, sh = _check_tensors_finite(v, f"{prefix}.ndata[{k}]")
            n_tensors += t; n_nan += na; n_inf += inf; shapes.update(sh)
        for k, v in obj.edata.items():
            t, na, inf, sh = _check_tensors_finite(v, f"{prefix}.edata[{k}]")
            n_tensors += t; n_nan += na; n_inf += inf; shapes.update(sh)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            t, na, inf, sh = _check_tensors_finite(v, f"{prefix}.{k}" if prefix else str(k))
            n_tensors += t; n_nan += na; n_inf += inf; shapes.update(sh)
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            t, na, inf, sh = _check_tensors_finite(v, f"{prefix}[{idx}]")
            n_tensors += t; n_nan += na; n_inf += inf; shapes.update(sh)
    return n_tensors, n_nan, n_inf, shapes


def run_phase_verify(args: argparse.Namespace) -> None:
    # Crucial: leadcad_base/cad_encoder MUST take precedence over CONV_CODE.
    sys.path[:0] = [str(LEADCAD_BASE), str(LEADCAD_BASE / "cad_encoder")]

    import dgl
    import torch
    from transformers import AutoTokenizer
    from leadcad.dataset.brep2shape_cadquery import (
        Brep2ShapeCadQueryDataset,
        DEFAULT_SYSTEM_PROMPT,
        build_user_text,
    )

    out_dir = Path(args.out_dir).resolve()
    b2s_dir = out_dir / "b2s"
    export_summary = json.loads((out_dir / "export_summary.json").read_text(encoding="utf-8"))
    conv_wrapper = json.loads((out_dir / "convert_wrapper_summary.json").read_text(encoding="utf-8"))
    manifest_rows = [
        json.loads(ln)
        for ln in (out_dir / "exported_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    manifest_by_uuid = {r["uuid"]: r for r in manifest_rows}
    sft_json = out_dir / "sft_records.json"

    datasplit_path = b2s_dir / "datasplit.json"
    if not datasplit_path.is_file():
        raise FileNotFoundError(f"Missing {datasplit_path}")
    datasplit = json.loads(datasplit_path.read_text(encoding="utf-8"))
    disk_items: dict[str, dict[str, str]] = {}
    for entries in datasplit.values():
        for raw in entries:
            stem = Path(raw["face"]).stem
            disk_items[stem] = raw

    artifact_ok_uuids: list[str] = []
    artifact_missing: list[dict[str, Any]] = []
    scale_factors: list[float] = []
    scale_drift_pcts: list[float] = []
    raw_radii: list[float] = []
    graph_faces_map: dict[str, int] = {}
    drift_violations: list[dict[str, Any]] = []
    face_count_mismatches: list[dict[str, Any]] = []
    per_sample_records: dict[str, dict[str, Any]] = {}

    for uuid, mrow in sorted(manifest_by_uuid.items()):
        rec: dict[str, Any] = {
            "uuid": uuid,
            "sample_id": mrow.get("sample_id"),
            "regime": mrow["regime"],
            "sub_regime": mrow.get("sub_regime"),
            "l1_op": mrow["l1_op"],
            "l0_ops": mrow.get("l0_ops", []),
            "l2_ops": mrow.get("l2_ops", []),
            "l3_op": mrow.get("l3_op"),
            "aspect_bucket": mrow.get("aspect_bucket"),
            "hard80_geo": mrow.get("hard80_geo", []),
            "hard80_strict": mrow.get("hard80_strict", []),
            "cadquery_faces": mrow["faces"],
            "jsonl_faces": mrow.get("jsonl_faces"),
            "r100_rel_err_jsonl": mrow.get("r100_rel_err"),
            "step_bytes": mrow["step_bytes"],
            "artifacts_ok": False,
            "loader_ok": False,
        }
        entry = disk_items.get(uuid)
        if entry is None:
            rec["artifact_error"] = "missing_from_datasplit"
            artifact_missing.append({"uuid": uuid, "error": "missing_from_datasplit"})
            per_sample_records[uuid] = rec
            continue

        paths = {k: b2s_dir / v for k, v in entry.items()}
        missing_keys = [k for k, p in paths.items() if not (p.is_file() and p.stat().st_size > 0)]
        if missing_keys:
            rec["artifact_error"] = f"missing_or_empty:{missing_keys}"
            artifact_missing.append({"uuid": uuid, "error": rec["artifact_error"]})
            per_sample_records[uuid] = rec
            continue

        face_data = torch.load(paths["face"], map_location="cpu", weights_only=False)
        sp = face_data.get("step_preprocess") or {}
        sf = sp.get("scale_factor")
        rr = sp.get("raw_radius")
        tr = sp.get("target_radius")
        scheme = sp.get("scheme")
        drift_pct = abs(float(sf) - 1.0) * 100.0 if sf is not None else None
        graphs, _ = dgl.load_graphs(str(paths["graph"]))
        g_faces = int(graphs[0].num_nodes())
        graph_faces_map[uuid] = g_faces

        rec.update({
            "artifacts_ok": True,
            "step_preprocess_scheme": scheme,
            "secondary_scale_factor": round(float(sf), 8) if sf is not None else None,
            "secondary_scale_drift_pct": round(float(drift_pct), 6) if drift_pct is not None else None,
            "raw_radius": round(float(rr), 6) if rr is not None else None,
            "target_radius": round(float(tr), 6) if tr is not None else None,
            "graph_faces": g_faces,
            "faces_match_cadquery_graph": (g_faces == int(mrow["faces"])),
            "face_pt_keys": sorted(face_data.keys()),
        })
        if sf is not None:
            scale_factors.append(float(sf))
            scale_drift_pcts.append(float(drift_pct))
            if drift_pct >= 0.5:
                drift_violations.append({
                    "uuid": uuid,
                    "sample_id": mrow.get("sample_id"),
                    "regime": mrow["regime"],
                    "l1_op": mrow["l1_op"],
                    "scale_factor": float(sf),
                    "drift_pct": float(drift_pct),
                    "raw_radius": float(rr) if rr is not None else None,
                })
        if rr is not None:
            raw_radii.append(float(rr))
        artifact_ok_uuids.append(uuid)
        per_sample_records[uuid] = rec

    t_load0 = time.monotonic()
    loader_error: str | None = None
    loader_stats: dict[str, Any] = {}
    loader_loaded = 0
    finite_ok_count = 0
    exact_face_match_count = 0
    nan_samples: list[str] = []
    inf_samples: list[str] = []
    sample_tensor_shapes: dict[str, dict[str, Any]] = {}
    face_token_counts: list[int] = []
    seq_lens: list[int] = []
    code_token_counts: list[int] = []
    seq_len_over_8192: list[dict[str, Any]] = []

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|brt_start|>", "<|brt_pad|>", "<|brt_end|>"]})
    user_content = [{"type": "text", "text": build_user_text()}]

    try:
        ds = Brep2ShapeCadQueryDataset(
            sft_json=sft_json,
            b2s_root=b2s_dir,
            split="train",
            preload=True,
            preload_workers=min(8, max(1, int(args.workers))),
            geometry_normalization="fixed_100_local",
            strict_loading=False,
            seed=int(args.conv_seed),
            scale_condition_mode="none",
            use_disk_cache=False,
        )
        loader_stats = ds.stats
        loader_loaded = len(ds)
        for idx in range(len(ds)):
            ex = ds[idx]
            uuid = str(ex.metadata["model_id"])
            rec = per_sample_records.get(uuid, {"uuid": uuid})
            n_t, n_nan, n_inf, shapes = _check_tensors_finite(ex.brt_graph, "brt_graph")
            if not sample_tensor_shapes:
                sample_tensor_shapes = shapes
            is_finite = (n_nan == 0 and n_inf == 0)
            if is_finite:
                finite_ok_count += 1
            if n_nan > 0:
                nan_samples.append(uuid)
            if n_inf > 0:
                inf_samples.append(uuid)

            g_obj = ex.brt_graph.get("graph") if isinstance(ex.brt_graph, dict) else None
            loader_faces = int(g_obj.num_nodes()) if g_obj is not None else graph_faces_map.get(uuid, 0)
            face_token_counts.append(loader_faces)

            cq_faces = int(rec.get("cadquery_faces") or -1)
            g_faces = int(graph_faces_map.get(uuid, -2))
            exact_faces = (cq_faces == g_faces == loader_faces)
            if exact_faces:
                exact_face_match_count += 1
            else:
                face_count_mismatches.append({
                    "uuid": uuid,
                    "cadquery_faces": cq_faces,
                    "graph_faces": g_faces,
                    "loader_faces": loader_faces,
                })

            script = str(ex.messages[2]["content"])
            code_toks = len(tokenizer.encode(script, add_special_tokens=False))
            msgs = [
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": script.strip()},
            ]
            full_toks = len(
                tokenizer.apply_chat_template(
                    msgs,
                    tokenize=True,
                    return_dict=False,
                    add_generation_prompt=False,
                    enable_thinking=False,
                )
            )
            seq_len = full_toks + max(0, loader_faces - 1)
            code_token_counts.append(code_toks)
            seq_lens.append(seq_len)
            if seq_len > MAX_SEQ_LEN:
                seq_len_over_8192.append({"uuid": uuid, "seq_len": seq_len, "code_tokens": code_toks, "faces": loader_faces})

            rec.update({
                "loader_ok": True,
                "tensors_checked": n_t,
                "tensors_nan": n_nan,
                "tensors_inf": n_inf,
                "tensors_finite": is_finite,
                "loader_faces": loader_faces,
                "faces_match_graph": (loader_faces == g_faces),
                "exact_face_count_match": exact_faces,
                "code_tokens": code_toks,
                "qwen35_seq_len": seq_len,
                "seq_len_le_8192": (seq_len <= MAX_SEQ_LEN),
            })
            per_sample_records[uuid] = rec
    except Exception as exc:  # noqa: BLE001
        import traceback
        loader_error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"

    n_exported = len(manifest_by_uuid)
    n_art_ok = len(artifact_ok_uuids)
    n_drift_ok = sum(1 for d in scale_drift_pcts if d < 0.5)
    n_seq_ok = sum(1 for L in seq_lens if L <= MAX_SEQ_LEN)

    # Per-regime breakdown
    per_regime: dict[str, dict[str, Any]] = {}
    for reg in ("concise", "natural", "hard", "creative"):
        r_recs = [r for r in per_sample_records.values() if r.get("regime") == reg]
        r_drifts = [r["secondary_scale_drift_pct"] for r in r_recs if r.get("secondary_scale_drift_pct") is not None]
        r_seqs = [float(r["qwen35_seq_len"]) for r in r_recs if r.get("qwen35_seq_len") is not None]
        r_faces = [float(r["loader_faces"]) for r in r_recs if r.get("loader_faces") is not None]
        per_regime[reg] = {
            "count": len(r_recs),
            "artifacts_ok": sum(1 for r in r_recs if r.get("artifacts_ok")),
            "loader_ok": sum(1 for r in r_recs if r.get("loader_ok")),
            "finite_ok": sum(1 for r in r_recs if r.get("tensors_finite")),
            "exact_face_match": sum(1 for r in r_recs if r.get("exact_face_count_match")),
            "drift_lt_0p5pct": sum(1 for d in r_drifts if d < 0.5),
            "drift_pct_max": round(max(r_drifts), 6) if r_drifts else None,
            "seq_len_stats": _stats(r_seqs),
            "faces_stats": _stats(r_faces),
            "unique_l1": len({r["l1_op"] for r in r_recs}),
        }

    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "arm": "topoop_cad",
        "converter": {
            "script": str(CONV_SHARDED),
            "geometry_normalization": "fixed_100_local",
            "step_preprocess": "continuous_r100",
            "seed": int(args.conv_seed),
            "returncode": conv_wrapper.get("returncode"),
            "elapsed_seconds": conv_wrapper.get("elapsed_seconds"),
            "stats": (conv_wrapper.get("converter_summary") or {}).get("stats"),
            "error_lines": conv_wrapper.get("error_lines", []),
        },
        "loader": {
            "dataset_class": "leadcad.dataset.brep2shape_cadquery.Brep2ShapeCadQueryDataset",
            "source_repo": str(LEADCAD_BASE),
            "tokenizer": str(MODEL_PATH),
            "max_seq_len": MAX_SEQ_LEN,
            "stats": loader_stats,
            "error": loader_error,
            "elapsed_seconds": round(time.monotonic() - t_load0, 2),
        },
        "sampling_and_export": {
            "source_mode": export_summary["source_mode"],
            "source_path": export_summary["source_path"],
            "requested_n": export_summary["requested_n"],
            "attempts": export_summary["attempts"],
            "exported_ok": export_summary["exported_ok"],
            "failed_attempts": export_summary["failed_attempts"],
            "step_export_pass_rate": export_summary["step_export_pass_rate"],
            "stratification": export_summary["stratification"],
            "exported_unique_l1": export_summary["exported_unique_l1"],
            "exported_l1_counts": export_summary["exported_l1_counts"],
            "failure_stages": export_summary["failure_stages"],
        },
        "metrics": {
            "exported_denominator": n_exported,
            "step_export_pass_rate": export_summary["step_export_pass_rate"],
            "btfast_4artifact_ok": n_art_ok,
            "btfast_convert_pass_rate": round(n_art_ok / max(1, n_exported), 4),
            "loader_ok": loader_loaded,
            "loader_pass_rate_of_exported": round(loader_loaded / max(1, n_exported), 4),
            "loader_pass_rate_of_converted": round(loader_loaded / max(1, n_art_ok), 4),
            "tensors_finite_ok": finite_ok_count,
            "tensors_nan_samples": nan_samples,
            "tensors_inf_samples": inf_samples,
            "exact_face_count_match_ok": exact_face_match_count,
            "exact_face_count_match_rate": round(exact_face_match_count / max(1, loader_loaded), 4),
            "face_count_mismatches": face_count_mismatches,
            "scale_drift_lt_0p5pct_ok": n_drift_ok,
            "scale_drift_lt_0p5pct_rate": round(n_drift_ok / max(1, len(scale_drift_pcts)), 4),
            "scale_drift_violations": drift_violations,
            "seq_len_le_8192_ok": n_seq_ok,
            "seq_len_le_8192_rate": round(n_seq_ok / max(1, n_exported), 4),
            "seq_len_over_8192": seq_len_over_8192,
            "secondary_scale_factor": _stats(scale_factors),
            "secondary_scale_drift_pct": _stats(scale_drift_pcts),
            "raw_radius": _stats(raw_radii),
            "face_token_count": _stats([float(x) for x in face_token_counts]),
            "code_tokens": _stats([float(x) for x in code_token_counts]),
            "qwen35_seq_len": _stats([float(x) for x in seq_lens]),
        },
        "per_regime": per_regime,
        "sample_tensor_shapes": sample_tensor_shapes,
        "artifact_missing": artifact_missing,
        "samples": [per_sample_records[k] for k in sorted(per_sample_records)],
    }

    report_path = out_dir / "btfast_sft_report.json"
    _write_json(report_path, report)
    print(f"[verify] Saved report to {report_path}", flush=True)
    print(json.dumps({
        "step_export": f"{export_summary['exported_ok']}/{export_summary['requested_n']} ({export_summary['step_export_pass_rate']*100:.2f}%)",
        "btfast_convert": f"{n_art_ok}/{n_exported} ({report['metrics']['btfast_convert_pass_rate']*100:.2f}%)",
        "loader_ok": f"{loader_loaded}/{n_exported} ({report['metrics']['loader_pass_rate_of_exported']*100:.2f}%)",
        "finite_ok": f"{finite_ok_count}/{loader_loaded}",
        "exact_face_match": f"{exact_face_match_count}/{loader_loaded}",
        "scale_drift_lt_0p5pct": f"{n_drift_ok}/{len(scale_drift_pcts)} ({report['metrics']['scale_drift_lt_0p5pct_rate']*100:.2f}%)",
        "scale_drift_pct_median": report["metrics"]["secondary_scale_drift_pct"]["median"],
        "scale_drift_pct_max": report["metrics"]["secondary_scale_drift_pct"]["max"],
        "seq_len_le_8192": f"{n_seq_ok}/{n_exported}",
        "seq_len_min_med_max": [
            report["metrics"]["qwen35_seq_len"]["min"],
            report["metrics"]["qwen35_seq_len"]["median"],
            report["metrics"]["qwen35_seq_len"]["max"],
        ],
        "faces_min_med_max": [
            report["metrics"]["face_token_count"]["min"],
            report["metrics"]["face_token_count"]["median"],
            report["metrics"]["face_token_count"]["max"],
        ],
        "unique_l1": f"{export_summary['exported_unique_l1']}/12",
        "hard_geo_tiers": f"{export_summary['stratification']['hard_geo_tiers_count']}/8",
        "loader_error": loader_error[:200] if loader_error else None,
    }, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify BT-Fast continuous_r100 SFT contract for TopoOp-CAD")
    parser.add_argument("--phase", choices=("all", "export", "convert", "verify"), default="all")
    parser.add_argument("--samples-jsonl", default=DEFAULT_SAMPLES_JSONL)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--conv-seed", type=int, default=DEFAULT_CONV_SEED)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--exec-timeout", type=float, default=25.0)
    parser.add_argument("--conv-timeout", type=int, default=180)
    args = parser.parse_args()

    if args.phase == "export":
        run_phase_export(args)
    elif args.phase == "convert":
        run_phase_convert(args)
    elif args.phase == "verify":
        run_phase_verify(args)
    else:
        script = str(Path(__file__).resolve())
        common = [
            "--samples-jsonl", str(args.samples_jsonl),
            "--out-dir", str(args.out_dir),
            "--n", str(args.n),
            "--seed", str(args.seed),
            "--conv-seed", str(args.conv_seed),
            "--workers", str(args.workers),
            "--exec-timeout", str(args.exec_timeout),
            "--conv-timeout", str(args.conv_timeout),
        ]
        for py_bin, phase in (
            (CADQUERY_PY, "export"),
            (LEADCAD_PY, "convert"),
            (LEADCAD_PY, "verify"),
        ):
            cmd = [str(py_bin), script, "--phase", phase, *common]
            print(f"=== Running phase={phase} ({py_bin.parent.parent.name}) ===", flush=True)
            proc = subprocess.run(cmd, check=False)
            if proc.returncode != 0:
                raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
