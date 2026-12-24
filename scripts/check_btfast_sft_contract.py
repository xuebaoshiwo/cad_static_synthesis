#!/usr/bin/env python3
"""Verify the end-to-end BT-Fast continuous_r100 SFT data contract & loader.

Phases:
  export  (cadquery_sandbox): Sample (or load from JSONL), normalize to r100,
                              and export STEP files + official sft_records.json.
  convert (leadcad-base):     Run the EXACT official convert_sharded.py with
                              --geometry-normalization fixed_100_local
                              --step-preprocess continuous_r100 --seed 20261116.
  verify  (leadcad-base):     Check 4-artifact completeness, secondary rescaling
                              drift vs 1.0 (<0.5%), load via official
                              Brep2ShapeCadQueryDataset, verify 0 NaN/Inf tensors,
                              and check Qwen3.5 chat-template seq_len <= 8192.
  all:                        Orchestrates export -> convert -> verify.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FuturesTimeoutError
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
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


def _worker_export_from_grammar(args: tuple[str, str, int, str, str, float]) -> dict[str, Any]:
    mod_path, grammar_id, seed, uuid, step_path_str, timeout_s = args
    sys.path.insert(0, str(WORKSPACE))
    from baselines.monolithic.registry import normalize_monolithic_to_r100_and_round
    from compobrep.descriptors import classify_hard80_tiers_detailed, extract_brep_descriptors, extract_code_descriptors
    from structgram.oracle import (
        find_unused_linear_params,
        find_unused_top_level_params,
        has_cardinal_plane_boilerplate,
        load_grammar_module,
    )

    try:
        mod, _ = load_grammar_module(Path(mod_path))
        meta = dict(mod.GRAMMAR_META)
        rng = random.Random(seed)
        code, linear_params, branch_meta = mod.sample_variant(rng)
        linear_params = list(linear_params)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "stage": "sample", "error": f"{type(exc).__name__}: {exc}", "grammar_id": grammar_id, "seed": seed}

    if has_cardinal_plane_boilerplate(code):
        return {"ok": False, "stage": "cardinal_bp", "error": "cardinal_plane_boilerplate", "grammar_id": grammar_id, "seed": seed}
    if find_unused_top_level_params(code) or find_unused_linear_params(code, linear_params):
        return {"ok": False, "stage": "unused_param", "error": "unused_param", "grammar_id": grammar_id, "seed": seed}

    norm_code, norm_res, norm_rep = normalize_monolithic_to_r100_and_round(
        code, linear_params, target_radius=100.0, timeout=timeout_s
    )
    if not norm_res.valid or norm_res.shape is None:
        return {"ok": False, "stage": "exec", "error": str(norm_rep.get("error") or norm_res.error), "grammar_id": grammar_id, "seed": seed}
    if not norm_rep.get("ok"):
        return {"ok": False, "stage": str(norm_rep.get("stage") or "norm"), "error": str(norm_rep.get("error") or ""), "grammar_id": grammar_id, "seed": seed}

    step_path = Path(step_path_str)
    ok_exp, step_bytes, exp_msg = _export_shape_to_step(norm_res.shape, step_path)
    if not ok_exp:
        return {"ok": False, "stage": "step_export", "error": exp_msg, "grammar_id": grammar_id, "seed": seed}

    geo = extract_brep_descriptors(norm_res.shape)
    cd = extract_code_descriptors(norm_code)
    tiers = classify_hard80_tiers_detailed(geo, cd)

    return {
        "ok": True,
        "uuid": uuid,
        "sample_basename": uuid,
        "grammar_id": grammar_id,
        "regime": str(meta.get("regime") or "natural"),
        "family": str(meta.get("family") or grammar_id),
        "seed": seed,
        "code": norm_code,
        "gt_step": str(step_path),
        "step_bytes": step_bytes,
        "r100_rel_err": float(norm_rep.get("r100_rel_err", 0.0)),
        "datum_origin_gap": float(norm_rep.get("datum_origin_gap", 0.0)),
        "decoration_label": str(norm_rep.get("decoration_label", "unknown")),
        "faces": int(geo.get("faces", 0)),
        "aspect_bucket": str(geo.get("aspect_bucket", "")),
        "min_ext": float(geo.get("min_ext", 0.0)) if geo.get("min_ext") is not None else None,
        "h_dir": float(geo.get("h_dir", 0.0)) if geo.get("h_dir") is not None else None,
        "hard80_strict": list(tiers.get("strict_tiers", [])),
        "hard80_geo": list(tiers.get("geo_tiers", [])),
    }


def _worker_export_from_code(args: tuple[str, str, str, str, str, float]) -> dict[str, Any]:
    uuid, grammar_id, regime, code, step_path_str, timeout_s = args
    sys.path.insert(0, str(WORKSPACE))
    from baselines.monolithic.registry import exec_cadquery_isolated
    from compobrep.descriptors import classify_hard80_tiers_detailed, extract_brep_descriptors, extract_code_descriptors

    res = exec_cadquery_isolated(code, timeout=timeout_s, keep_shape=True)
    if not res.valid or res.shape is None:
        return {"ok": False, "stage": "exec", "error": str(res.error), "uuid": uuid, "grammar_id": grammar_id}
    step_path = Path(step_path_str)
    ok_exp, step_bytes, exp_msg = _export_shape_to_step(res.shape, step_path)
    if not ok_exp:
        return {"ok": False, "stage": "step_export", "error": exp_msg, "uuid": uuid, "grammar_id": grammar_id}
    geo = extract_brep_descriptors(res.shape)
    cd = extract_code_descriptors(code)
    tiers = classify_hard80_tiers_detailed(geo, cd)
    return {
        "ok": True,
        "uuid": uuid,
        "sample_basename": uuid,
        "grammar_id": grammar_id,
        "regime": regime,
        "family": grammar_id,
        "seed": None,
        "code": code,
        "gt_step": str(step_path),
        "step_bytes": step_bytes,
        "r100_rel_err": None,
        "datum_origin_gap": None,
        "decoration_label": "from_jsonl",
        "faces": int(geo.get("faces", 0)),
        "aspect_bucket": str(geo.get("aspect_bucket", "")),
        "min_ext": float(geo.get("min_ext", 0.0)) if geo.get("min_ext") is not None else None,
        "h_dir": float(geo.get("h_dir", 0.0)) if geo.get("h_dir") is not None else None,
        "hard80_strict": list(tiers.get("strict_tiers", [])),
        "hard80_geo": list(tiers.get("geo_tiers", [])),
    }


def _select_from_jsonl(jsonl_path: Path, n: int, seed: int) -> list[dict[str, Any]]:
    rows = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"No rows in {jsonl_path}")
    by_gram: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        gid = str(r.get("grammar_id") or r.get("base_name") or "unknown")
        by_gram.setdefault(gid, []).append(r)
    rng = random.Random(seed)
    for gid in by_gram:
        rng.shuffle(by_gram[gid])
    gids = sorted(by_gram.keys())
    selected: list[dict[str, Any]] = []
    round_idx = 0
    while len(selected) < n:
        progressed = False
        for gid in gids:
            if round_idx < len(by_gram[gid]):
                selected.append(by_gram[gid][round_idx])
                progressed = True
                if len(selected) >= n:
                    break
        if not progressed:
            break
        round_idx += 1
    return selected


def run_phase_export(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(WORKSPACE))
    out_dir = Path(args.out_dir).resolve()
    steps_dir = out_dir / "steps"
    steps_dir.mkdir(parents=True, exist_ok=True)
    # Clean previous step files to keep denominator exact for this run.
    for old in steps_dir.glob("*.step"):
        old.unlink()

    t0 = time.monotonic()
    n_target = int(args.n)
    n_workers = max(1, min(int(args.workers), 24))
    exported: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    attempts = 0
    ctx = mp.get_context("fork")

    if args.samples_jsonl:
        src_mode = "samples_jsonl"
        src_path = str(Path(args.samples_jsonl).resolve())
        selected = _select_from_jsonl(Path(src_path), n_target, args.seed)
        tasks = []
        for idx, row in enumerate(selected):
            gid = str(row.get("grammar_id") or row.get("base_name") or f"g{idx:02d}")
            raw_id = str(row.get("id") or row.get("sample_id") or row.get("uuid") or f"{idx:04d}")
            safe_id = "".join(c if (c.isalnum() or c in "_-") else "_" for c in f"sg_{gid}_{idx:03d}_{raw_id[:12]}")
            code = str(row.get("code") or "")
            regime = str(row.get("regime") or "unknown")
            step_path = steps_dir / f"{safe_id}.step"
            tasks.append((safe_id, gid, regime, code, str(step_path), float(args.exec_timeout)))
        attempts = len(tasks)
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
            futs = [pool.submit(_worker_export_from_code, t) for t in tasks]
            for t, fut in zip(tasks, futs):
                try:
                    res = fut.result(timeout=float(args.exec_timeout) + 20.0)
                except FuturesTimeoutError:
                    res = {"ok": False, "stage": "timeout", "error": "future_timeout", "uuid": t[0], "grammar_id": t[1]}
                except Exception as exc:  # noqa: BLE001
                    res = {"ok": False, "stage": "worker_exc", "error": f"{type(exc).__name__}: {exc}", "uuid": t[0], "grammar_id": t[1]}
                if res.get("ok"):
                    exported.append(res)
                else:
                    failures.append(res)
    else:
        src_mode = "grammars_dir"
        src_path = str(Path(args.grammars_dir).resolve())
        from structgram.sampler import _discover_grammars

        grammars = _discover_grammars(Path(src_path))
        if not grammars:
            raise FileNotFoundError(f"No valid grammar modules found in {src_path}")
        rng = random.Random(args.seed)
        # Plan slot distribution round-robin across ALL discovered grammars.
        slots: list[dict[str, Any]] = []
        for i in range(n_target):
            slots.append(grammars[i % len(grammars)])
        per_gram_idx: Counter[str] = Counter()
        pending = list(slots)
        max_retry_rounds = 4

        for r_round in range(max_retry_rounds):
            if not pending:
                break
            tasks = []
            task_gram = []
            for g in pending:
                gid = g["grammar_id"]
                slot_no = per_gram_idx[gid]
                per_gram_idx[gid] += 1
                var_seed = rng.randint(10000, 9999999)
                uuid = f"sg_{gid}__r{r_round}_s{slot_no:02d}_{var_seed}"
                step_path = steps_dir / f"{uuid}.step"
                tasks.append((g["path"], gid, var_seed, uuid, str(step_path), float(args.exec_timeout)))
                task_gram.append(g)
            attempts += len(tasks)
            next_pending: list[dict[str, Any]] = []
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
                futs = [pool.submit(_worker_export_from_grammar, t) for t in tasks]
                for g, t, fut in zip(task_gram, tasks, futs):
                    try:
                        res = fut.result(timeout=float(args.exec_timeout) + 25.0)
                    except FuturesTimeoutError:
                        res = {"ok": False, "stage": "timeout", "error": "future_timeout", "grammar_id": t[1], "seed": t[2]}
                    except Exception as exc:  # noqa: BLE001
                        res = {"ok": False, "stage": "worker_exc", "error": f"{type(exc).__name__}: {exc}", "grammar_id": t[1], "seed": t[2]}
                    if res.get("ok"):
                        exported.append(res)
                    else:
                        failures.append(res)
                        next_pending.append(g)
            pending = next_pending

    exported.sort(key=lambda r: (r["grammar_id"], r["uuid"]))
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
        "source_mode": src_mode,
        "source_path": src_path,
        "requested_n": n_target,
        "attempts": attempts,
        "exported_ok": len(exported),
        "failed_attempts": len(failures),
        "attempt_pass_rate": round(len(exported) / max(1, attempts), 4),
        "unique_grammars": len({r["grammar_id"] for r in exported}),
        "per_grammar_counts": dict(sorted(Counter(r["grammar_id"] for r in exported).items())),
        "failure_stages": dict(Counter(f["stage"] for f in failures)),
        "failures": failures,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    _write_json(out_dir / "export_summary.json", export_summary)
    print(
        f"[export] ok={len(exported)}/{n_target} (attempts={attempts}, failed={len(failures)}, "
        f"unique_grammars={export_summary['unique_grammars']}) in {export_summary['elapsed_seconds']}s",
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

    # Clean previous b2s artifacts to prevent stale files mixing into denominator.
    if b2s_dir.exists():
        import shutil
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

    # Ensure geometry.json matches official contract (even if converter writes it too).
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
    """Recursively count total tensors, NaN tensors, Inf tensors, and record shapes/dtypes."""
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

    # Check 4-artifact completeness & step_preprocess secondary rescaling drift.
    artifact_ok_uuids: list[str] = []
    artifact_missing: list[dict[str, Any]] = []
    scale_factors: list[float] = []
    scale_drift_pcts: list[float] = []
    raw_radii: list[float] = []
    graph_faces_map: dict[str, int] = {}
    drift_violations: list[dict[str, Any]] = []
    per_sample_records: dict[str, dict[str, Any]] = {}

    for uuid, mrow in sorted(manifest_by_uuid.items()):
        rec: dict[str, Any] = {
            "uuid": uuid,
            "grammar_id": mrow["grammar_id"],
            "regime": mrow["regime"],
            "cadquery_faces": mrow["faces"],
            "r100_rel_err_export": mrow["r100_rel_err"],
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
            "face_pt_keys": sorted(face_data.keys()),
        })
        if sf is not None:
            scale_factors.append(float(sf))
            scale_drift_pcts.append(float(drift_pct))
            if drift_pct >= 0.5:
                drift_violations.append({
                    "uuid": uuid,
                    "grammar_id": mrow["grammar_id"],
                    "scale_factor": float(sf),
                    "drift_pct": float(drift_pct),
                    "raw_radius": float(rr) if rr is not None else None,
                })
        if rr is not None:
            raw_radii.append(float(rr))
        artifact_ok_uuids.append(uuid)
        per_sample_records[uuid] = rec

    # Load through the EXACT official Brep2ShapeCadQueryDataset.
    t_load0 = time.monotonic()
    loader_error: str | None = None
    loader_stats: dict[str, Any] = {}
    loader_loaded = 0
    finite_ok_count = 0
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
                "faces_match_graph": loader_faces == graph_faces_map.get(uuid),
                "code_tokens": code_toks,
                "qwen35_seq_len": seq_len,
                "seq_len_le_8192": seq_len <= MAX_SEQ_LEN,
            })
            per_sample_records[uuid] = rec
    except Exception as exc:  # noqa: BLE001
        import traceback
        loader_error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"

    n_exported = len(manifest_by_uuid)
    n_art_ok = len(artifact_ok_uuids)
    n_drift_ok = sum(1 for d in scale_drift_pcts if d < 0.5)
    n_seq_ok = sum(1 for L in seq_lens if L <= MAX_SEQ_LEN)

    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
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
            "attempt_pass_rate": export_summary["attempt_pass_rate"],
            "unique_grammars": export_summary["unique_grammars"],
            "failure_stages": export_summary["failure_stages"],
        },
        "metrics": {
            "exported_denominator": n_exported,
            "btfast_4artifact_ok": n_art_ok,
            "btfast_convert_pass_rate": round(n_art_ok / max(1, n_exported), 4),
            "loader_ok": loader_loaded,
            "loader_pass_rate_of_exported": round(loader_loaded / max(1, n_exported), 4),
            "loader_pass_rate_of_converted": round(loader_loaded / max(1, n_art_ok), 4),
            "tensors_finite_ok": finite_ok_count,
            "tensors_nan_samples": nan_samples,
            "tensors_inf_samples": inf_samples,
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
        "sample_tensor_shapes": sample_tensor_shapes,
        "artifact_missing": artifact_missing,
        "samples": [per_sample_records[k] for k in sorted(per_sample_records)],
    }

    report_path = out_dir / "btfast_sft_report.json"
    _write_json(report_path, report)
    print(f"[verify] Saved report to {report_path}", flush=True)
    print(json.dumps({
        "btfast_convert": f"{n_art_ok}/{n_exported} ({report['metrics']['btfast_convert_pass_rate']*100:.2f}%)",
        "loader_ok": f"{loader_loaded}/{n_exported} ({report['metrics']['loader_pass_rate_of_exported']*100:.2f}%)",
        "finite_ok": f"{finite_ok_count}/{loader_loaded}",
        "scale_drift_lt_0p5pct": f"{n_drift_ok}/{len(scale_drift_pcts)}",
        "scale_drift_pct_max": report["metrics"]["secondary_scale_drift_pct"]["max"],
        "scale_drift_pct_median": report["metrics"]["secondary_scale_drift_pct"]["median"],
        "seq_len_le_8192": f"{n_seq_ok}/{n_exported}",
        "seq_len_max": report["metrics"]["qwen35_seq_len"]["max"],
        "faces_min_med_max": [
            report["metrics"]["face_token_count"]["min"],
            report["metrics"]["face_token_count"]["median"],
            report["metrics"]["face_token_count"]["max"],
        ],
        "loader_error": loader_error[:200] if loader_error else None,
    }, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify BT-Fast continuous_r100 SFT data contract & loader")
    parser.add_argument("--phase", choices=("all", "export", "convert", "verify"), default="all")
    parser.add_argument("--grammars-dir", default=str(WORKSPACE / "runs/structgram_v1/grammars"))
    parser.add_argument("--samples-jsonl", default=None, help="Optional JSONL of generated samples")
    parser.add_argument("--out-dir", default=str(WORKSPACE / "runs/btfast_sft_check"))
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--conv-seed", type=int, default=DEFAULT_CONV_SEED)
    parser.add_argument("--workers", type=int, default=12)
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
            "--out-dir", str(args.out_dir),
            "--n", str(args.n),
            "--seed", str(args.seed),
            "--conv-seed", str(args.conv_seed),
            "--workers", str(args.workers),
            "--exec-timeout", str(args.exec_timeout),
            "--conv-timeout", str(args.conv_timeout),
        ]
        if args.samples_jsonl:
            common += ["--samples-jsonl", str(args.samples_jsonl)]
        else:
            common += ["--grammars-dir", str(args.grammars_dir)]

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
