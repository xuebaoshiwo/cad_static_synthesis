"""Mine the iso-budget CADEvolve-style monolithic baseline (24 whole-part parametric generators)."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

PROJECT_ROOT = Path(os.environ.get("CAD_SYNTH_ROOT", str(Path(__file__).resolve().parents[1])))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from compobrep.llm_client import RelayLLMClient

PYTHON_BIN = os.environ.get("CADQUERY_PYTHON", "/shared/envs/cadquery_sandbox/bin/python")
SEEDS_JSON = PROJECT_ROOT / "data" / "leakfree_seeds.json"
OUT_DIR = PROJECT_ROOT / "baselines" / "monolithic"
FAILED_DIR = OUT_DIR / "_failed"
REPORT_PATH = PROJECT_ROOT / "data" / "monolithic_r1_mining_report.json"
LLM_LOG_PATH = PROJECT_ROOT / "data" / "monolithic_r1_llm_log.jsonl"

# Balanced 24-seed selection from leakfree_seeds.json:
# - 12 natural seeds: 4 thin (4,18,20,22), 4 medium (1,8,13,15), 4 blocky (0,2,16,17)
# - 12 hard_tier seeds covering ALL 8 tiers (2 each for 01,02,05,08; 1 each for 03,04,06,07)
SELECTED_SEED_INDICES: list[int] = [
    # Natural - thin (4)
    4, 18, 20, 22,
    # Natural - medium (4)
    1, 8, 13, 15,
    # Natural - blocky (4)
    0, 2, 16, 17,
    # Hard-tier (12)
    24, 25,  # 01_oblique_multi_axis (2)
    27, 28,  # 02_freeform_loft_spline (2)
    31,      # 03_sweep_torus_manifold (1)
    35,      # 04_revolve_spoked_hub (1)
    37, 38,  # 05_shell_cavity_housing (2)
    39,      # 06_multiview_sculpt (1)
    43,      # 07_prismatic_3axis_mech (1)
    45, 47,  # 08_hybrid_rare_ops (2)
]

SYSTEM_PROMPT = (
    "You are an expert CadQuery CAD engineer building parametric whole-part generators "
    "in the CADEvolve/param2cq paradigm. "
    "Output ONLY valid, self-contained Python module code inside a single ```python ... ``` block. "
    "Do not include any explanation outside the code block."
)


def _slugify(text: str, max_len: int = 34) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    s = re.sub(r"_+", "_", s)
    return (s[:max_len].rstrip("_")) or "part"


def _extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Prefer the largest block
        return max(blocks, key=len).strip() + "\n"
    return text.strip() + "\n"


def _build_initial_prompt(gen_id: str, slug: str, seed: dict[str, Any]) -> str:
    seed_group = seed["seed_group"]
    target_tier = seed["target_tier"]
    family = seed.get("family", slug)
    bc = seed.get("behavior_cell", [])
    ops = seed.get("code_desc", {}).get("ops", {})
    seed_code = seed.get("code", "")
    # Keep prompt token budget reasonable for very long hard-tier scripts while preserving structure
    if len(seed_code) > 9500:
        seed_code = seed_code[:9500]

    return f"""Abstract the following real industrial CadQuery part into ONE rich **monolithic whole-part parametric generator** Python module (`{gen_id}_{slug}.py`).

Seed metadata:
- family: `{family}`
- seed_group: `{seed_group}`
- target_tier: `{target_tier}`
- behavior_cell: `{bc}`
- key ops present: `{ops}`

### Reference Seed CadQuery Code
```python
{seed_code}
```

### Required Module Contract
Your output module MUST use only Python standard library imports (`random`, `math`, etc. — do NOT import cadquery at module top level) and expose:
```python
GEN_META = {{
    "name": "{gen_id}_{slug}",
    "seed_group": "{seed_group}",
    "target_tier": "{target_tier}",
    "seed_family": "{family}",
}}

def sample_part(rng: random.Random) -> tuple[str, list[str]]:
    ...
    return code, linear_param_names
```

### Design & Parameterization Requirements
1. Preserve the seed's industrial design essence, aspect ratio class, multi-feature silhouette, and key CAD operations (e.g. revolve/sweep/loft/spline/intersect/mirror/polarArray/rarray/slot2D/hole/cbore/fillet/chamfer/oblique planes as relevant to the seed).
2. Sample **10 to 25 randomized continuous and discrete design parameters** from `rng` (lengths, widths, heights, radii, wall thicknesses, offsets, hole counts, angles, optional boolean feature toggles) with safe coupled bounds so EVERY random seed produces a distinct, valid, watertight single solid.
3. Prefer robust, clean CAD idioms that succeed reliably across random parameter combinations (avoid fragile edge-selector fillets/chamfers on disappearing edges; if using fillet/chamfer, cap radius safely relative to adjacent wall/step dimensions and select reliable edges).
4. **Datum anchor at `(0, 0, 0)`**: construct the main body so `(0, 0, 0)` lies inside or on its bounding box (`datum_origin_gap <= 0.01`, e.g., centered or starting at z=0).

### Strict Generated CadQuery Code Rules (`aicad_dataengine` clean style)
The `code` string returned by `sample_part(rng)` MUST strictly obey ALL of these:
- Starts with `import cadquery as cq` (and `import math` only if `math` is used).
- Next: top-level semantic independent parameter assignments, one per line, using simple numeric literals (`width = 64.5`, `n_holes = 6`, etc.).
- **`linear_param_names`**: list EVERY independent top-level linear length/radius/thickness/offset/depth/height/width/fillet/chamfer parameter name assigned as a single-line positive/nonzero numeric literal. Do NOT include counts, angles, booleans, or dimensionless ratios in `linear_param_names`.
- **SCALE INVARIANCE (critical!)**: An external r100 normalizer will AST-rewrite and multiply all variables in `linear_param_names` by a scale factor `s`, then round them to 2-3 decimal places. Therefore, **EVERY linear dimension, coordinate, offset, translation, radius, depth, fillet, chamfer, and thickness in the geometry body MUST be derived from `linear_param_names`** (no hardcoded nonzero linear magic numbers inside the geometry body!). Only dimensionless constants like `0`, `0.5`, `1`, `2`, angles, counts, and `math.pi` may appear inline.
- Next: derived constraint expressions (e.g., `half_w = width / 2.0`), optional helper `def`s (NEVER named `build_part`), `for`-loops, CAD construction stages.
- Ends with a top-level assignment `result = ...` evaluating to a **single valid manifold solid** (`len(Solids()) == 1`, `BRepCheck_Analyzer.IsValid()`, `volume > 0`).
- **ZERO comments (`#`)**, **ZERO docstrings**, **ZERO `print()` calls**, **ZERO `.sketch()` calls**, **ZERO `def build_part()`**, **ZERO `OCP.` imports or references**, **ZERO `try:`/`except:` blocks**.
- Pure mechanical geometry only (no engraved text, logos, or decorative surface patterns).

Return ONLY the Python module inside a single ```python ... ``` code block."""


def _build_repair_prompt(
    gen_id: str,
    slug: str,
    prev_code: str,
    eval_report: dict[str, Any],
) -> str:
    failure_lines: list[str] = []
    if eval_report.get("module_error"):
        failure_lines.append(f"Module load/validation error: {eval_report['module_error']}")
    for sres in eval_report.get("seed_results", []):
        if not sres.get("ok"):
            parts = [f"seed={sres.get('seed')}", f"stage={sres.get('stage')}"]
            if sres.get("error"):
                parts.append(f"error={str(sres['error'])[:260]}")
            if sres.get("style_issues"):
                parts.append(f"style_issues={sres['style_issues']}")
            if sres.get("r100_rel_err") is not None:
                parts.append(f"r100_rel_err={sres['r100_rel_err']:.4f}")
            if sres.get("datum_origin_gap") is not None:
                parts.append(f"datum_gap={sres['datum_origin_gap']:.4f}")
            if sres.get("decoration_label") and sres["decoration_label"] != "no_evidence":
                parts.append(f"decorations={sres['decoration_label']}")
            if sres.get("missing_or_nonconst_params"):
                parts.append(f"nonconst_linear_params={sres['missing_or_nonconst_params'][:6]}")
            failure_lines.append("  - " + ", ".join(parts))

    summary_txt = "\n".join(failure_lines[:8])
    return f"""Your previous monolithic generator `{gen_id}_{slug}.py` failed automated testing (passed {eval_report.get('n_passed', 0)}/5 seeds; need >= 4/5).

Failures observed:
{summary_txt}

Previous module code:
```python
{prev_code}
```

Fix the root cause(s) cleanly while preserving the rich 10-25 parameter design and strict `aicad_dataengine` rules:
- Only stdlib imports at module top level; expose `GEN_META` and `sample_part(rng: random.Random) -> tuple[str, list[str]]`.
- Returned CadQuery code: `import cadquery as cq` (+ `import math` if needed), ZERO comments/docstrings/prints/`.sketch()`/`def build_part()`/`OCP.`/`try-except`, ends in `result = ...`.
- ALL linear dimensions as single-line positive/nonzero top-level numeric literals listed in `linear_param_names`; NO hardcoded nonzero linear magic numbers in the geometry body so r100 AST scaling achieves `r100_rel_err < 0.015`.
- Datum anchored at `(0, 0, 0)` so `datum_origin_gap <= 0.02`.
- Single valid manifold solid (`len(Solids()) == 1`, `BRepCheck_Analyzer.IsValid()`, `vol > 0`), `audit_decorations == "no_evidence"`.
- Return ONLY the fixed Python module inside a single ```python ... ``` code block."""


# Executed in a dedicated subprocess (main thread -> SIGALRM works & keep_shape=True works!)
_EVAL_DRIVER = r'''
import ast
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]) if "__file__" in globals() else os.environ.get("CAD_SYNTH_ROOT", str(Path.cwd())))
from baselines.monolithic.registry import normalize_monolithic_to_r100_and_round

mod_path = Path(sys.argv[1])
seeds = [int(x) for x in sys.argv[2].split(",")]
per_seed_timeout = float(sys.argv[3])

out = {
    "module_ok": False,
    "module_error": None,
    "n_seeds": len(seeds),
    "n_passed": 0,
    "seed_results": [],
}

try:
    src = mod_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    spec = importlib.util.spec_from_file_location("_candidate_mono_mod", str(mod_path))
    if spec is None or spec.loader is None:
        raise ImportError("Failed to create spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "GEN_META") or not isinstance(mod.GEN_META, dict):
        raise ValueError("Missing or non-dict GEN_META")
    if not hasattr(mod, "sample_part") or not callable(mod.sample_part):
        raise ValueError("Missing callable sample_part")
    out["module_ok"] = True
    out["gen_meta"] = {k: str(v) for k, v in mod.GEN_META.items()}
except Exception as exc:
    out["module_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    print(json.dumps(out))
    raise SystemExit(0)

for s in seeds:
    rec = {"seed": s, "ok": False}
    try:
        rng = random.Random(s)
        sampled = mod.sample_part(rng)
        if not (isinstance(sampled, tuple) and len(sampled) == 2):
            rec["stage"] = "sample_part_contract"
            rec["error"] = f"expected (code, linear_param_names) tuple, got {type(sampled).__name__}"
            out["seed_results"].append(rec)
            continue
        code, lin_params = sampled
        if not isinstance(code, str) or not isinstance(lin_params, list) or not all(isinstance(x, str) for x in lin_params):
            rec["stage"] = "sample_part_contract"
            rec["error"] = "invalid return types from sample_part"
            out["seed_results"].append(rec)
            continue
        rec["code_len"] = len(code)
        rec["n_linear_params"] = len(lin_params)
        _, exec_res, rep = normalize_monolithic_to_r100_and_round(
            code, lin_params, target_radius=100.0, timeout=per_seed_timeout
        )
        rec.update(rep)
        rec["valid"] = bool(exec_res.valid)
        if not rec.get("ok"):
            rec["ok"] = False
            if not rec.get("error") and exec_res.error:
                rec["error"] = exec_res.error
        else:
            out["n_passed"] += 1
    except Exception as exc:
        rec["stage"] = "seed_exception"
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    out["seed_results"].append(rec)

print(json.dumps(out))
'''


def _evaluate_module_subprocess(
    module_code: str,
    seeds: list[int] = [0, 1, 2, 3, 4],
    per_seed_timeout: float = 20.0,
    total_timeout: float = 140.0,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="mono_eval_") as tmpdir:
        mod_path = Path(tmpdir) / "cand_mod.py"
        mod_path.write_text(module_code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [PYTHON_BIN, "-c", _EVAL_DRIVER, str(mod_path), ",".join(map(str, seeds)), str(per_seed_timeout)],
                text=True,
                capture_output=True,
                timeout=total_timeout,
            )
        except subprocess.TimeoutExpired:
            return {
                "module_ok": False,
                "module_error": f"eval_subprocess_timeout_{total_timeout}s",
                "n_seeds": len(seeds),
                "n_passed": 0,
                "seed_results": [{"seed": s, "ok": False, "stage": "timeout", "error": "subprocess_timeout"} for s in seeds],
            }
        if proc.returncode != 0:
            return {
                "module_ok": False,
                "module_error": f"eval_exit_{proc.returncode}: {proc.stderr[-300:]}",
                "n_seeds": len(seeds),
                "n_passed": 0,
                "seed_results": [{"seed": s, "ok": False, "stage": "crash", "error": f"exit_{proc.returncode}"} for s in seeds],
            }
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            return {
                "module_ok": False,
                "module_error": "eval_no_output",
                "n_seeds": len(seeds),
                "n_passed": 0,
                "seed_results": [{"seed": s, "ok": False, "stage": "no_output", "error": "no_output"} for s in seeds],
            }
        try:
            return json.loads(lines[-1])
        except json.JSONDecodeError as exc:
            return {
                "module_ok": False,
                "module_error": f"eval_json_error:{exc}",
                "n_seeds": len(seeds),
                "n_passed": 0,
                "seed_results": [],
            }


def _mine_one_seed(
    slot_idx: int,
    seed_idx: int,
    seed: dict[str, Any],
    client: RelayLLMClient,
    max_repairs: int = 2,
    pass_threshold: int = 4,
    per_seed_timeout: float = 20.0,
) -> dict[str, Any]:
    gen_id = f"m{slot_idx:02d}"
    slug = _slugify(seed.get("family", f"seed_{seed_idx}"))
    mod_name = f"{gen_id}_{slug}"
    t0 = time.monotonic()

    attempts: list[dict[str, Any]] = []
    accepted = False
    best_code = ""
    best_eval: dict[str, Any] = {"n_passed": -1, "n_seeds": 5, "seed_results": []}
    prev_code = ""
    prev_eval: dict[str, Any] = {}

    for attempt_idx in range(max_repairs + 1):
        if attempt_idx == 0:
            user_prompt = _build_initial_prompt(gen_id, slug, seed)
            tag = f"{mod_name}_init"
        else:
            user_prompt = _build_repair_prompt(gen_id, slug, prev_code, prev_eval)
            tag = f"{mod_name}_repair{attempt_idx}"

        resp = client.generate(
            user_prompt,
            system=SYSTEM_PROMPT,
            reasoning_effort="medium",
            max_output_tokens=16384,
            tag=tag,
        )
        meta = resp["meta"]
        attempt_rec: dict[str, Any] = {
            "attempt": attempt_idx,
            "tag": tag,
            "llm_ok": bool(resp["ok"]),
            "llm_meta": meta,
        }
        if not resp["ok"] or not resp["text"].strip():
            attempt_rec["eval"] = {
                "module_ok": False,
                "module_error": f"llm_failed:{meta.get('error')}",
                "n_seeds": 5,
                "n_passed": 0,
                "seed_results": [],
            }
            attempts.append(attempt_rec)
            prev_eval = attempt_rec["eval"]
            continue

        cand_code = _extract_python_code(resp["text"])
        eval_rep = _evaluate_module_subprocess(
            cand_code,
            seeds=[0, 1, 2, 3, 4],
            per_seed_timeout=per_seed_timeout,
            total_timeout=140.0,
        )
        attempt_rec["code_bytes"] = len(cand_code.encode("utf-8"))
        attempt_rec["eval"] = eval_rep
        attempts.append(attempt_rec)

        n_passed = int(eval_rep.get("n_passed", 0))
        if n_passed > int(best_eval.get("n_passed", -1)):
            best_code = cand_code
            best_eval = eval_rep

        prev_code = cand_code
        prev_eval = eval_rep

        if eval_rep.get("module_ok") and n_passed >= pass_threshold:
            accepted = True
            break

    wall_s = round(time.monotonic() - t0, 3)

    if best_eval.get("n_passed", -1) < 0:
        best_eval["n_passed"] = 0

    if accepted:
        out_path = OUT_DIR / f"{mod_name}.py"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(best_code, encoding="utf-8")
        saved_path = str(out_path)
    else:
        out_path = FAILED_DIR / f"{mod_name}.py"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if best_code:
            out_path.write_text(best_code, encoding="utf-8")
            saved_path = str(out_path)
        else:
            saved_path = None

    total_in = sum(a["llm_meta"].get("input_tokens", 0) for a in attempts)
    total_out = sum(a["llm_meta"].get("output_tokens", 0) for a in attempts)
    total_reas = sum(a["llm_meta"].get("reasoning_tokens", 0) for a in attempts)

    return {
        "slot_idx": slot_idx,
        "name": mod_name,
        "seed_idx": seed_idx,
        "seed_uuid": seed.get("uuid"),
        "seed_family": seed.get("family"),
        "seed_group": seed.get("seed_group"),
        "target_tier": seed.get("target_tier"),
        "aspect_class": seed.get("behavior_cell", [None])[0],
        "concise_flag": seed.get("concise_flag"),
        "accepted": accepted,
        "saved_path": saved_path,
        "best_n_passed": int(best_eval.get("n_passed", 0)),
        "n_seeds": 5,
        "n_attempts": len(attempts),
        "wall_s": wall_s,
        "tokens": {
            "input_tokens": total_in,
            "output_tokens": total_out,
            "reasoning_tokens": total_reas,
        },
        "best_eval": best_eval,
        "attempts": [
            {
                "attempt": a["attempt"],
                "tag": a["tag"],
                "llm_ok": a["llm_ok"],
                "llm_latency_s": a["llm_meta"].get("latency_s"),
                "input_tokens": a["llm_meta"].get("input_tokens"),
                "output_tokens": a["llm_meta"].get("output_tokens"),
                "reasoning_tokens": a["llm_meta"].get("reasoning_tokens"),
                "error": a["llm_meta"].get("error"),
                "module_ok": a["eval"].get("module_ok"),
                "module_error": a["eval"].get("module_error"),
                "n_passed": a["eval"].get("n_passed"),
                "seed_summary": [
                    {
                        "seed": sr.get("seed"),
                        "ok": sr.get("ok"),
                        "stage": sr.get("stage"),
                        "error": sr.get("error"),
                        "r100_rel_err": sr.get("r100_rel_err"),
                        "datum_origin_gap": sr.get("datum_origin_gap"),
                        "decoration_label": sr.get("decoration_label"),
                        "style_issues": sr.get("style_issues"),
                        "faces": sr.get("faces"),
                        "n_linear_params": sr.get("n_linear_params"),
                    }
                    for sr in a["eval"].get("seed_results", [])
                ],
            }
            for a in attempts
        ],
    }


def _summarize_report(
    results: list[dict[str, Any]],
    client_usage: dict[str, Any],
    total_wall_s: float,
    model: str,
    reasoning_effort: str,
    max_concurrency: int,
    max_repairs: int,
    complete: bool,
) -> dict[str, Any]:
    results_sorted = sorted(results, key=lambda r: r["slot_idx"])
    n_total_planned = len(SELECTED_SEED_INDICES)
    n_done = len(results_sorted)
    n_accepted = sum(1 for r in results_sorted if r["accepted"])
    total_seed_tests = sum(r["n_seeds"] for r in results_sorted)
    total_seed_passes = sum(r["best_n_passed"] for r in results_sorted)

    by_group: dict[str, dict[str, int]] = {}
    by_tier: dict[str, dict[str, int]] = {}
    by_aspect_nat: dict[str, dict[str, int]] = {}
    for r in results_sorted:
        g = r["seed_group"]
        by_group.setdefault(g, {"total": 0, "accepted": 0, "seed_passes": 0, "seed_total": 0})
        by_group[g]["total"] += 1
        by_group[g]["accepted"] += int(r["accepted"])
        by_group[g]["seed_passes"] += int(r["best_n_passed"])
        by_group[g]["seed_total"] += int(r["n_seeds"])

        t = r["target_tier"]
        by_tier.setdefault(t, {"total": 0, "accepted": 0, "seed_passes": 0, "seed_total": 0})
        by_tier[t]["total"] += 1
        by_tier[t]["accepted"] += int(r["accepted"])
        by_tier[t]["seed_passes"] += int(r["best_n_passed"])
        by_tier[t]["seed_total"] += int(r["n_seeds"])

        if g == "natural":
            a = str(r.get("aspect_class"))
            by_aspect_nat.setdefault(a, {"total": 0, "accepted": 0})
            by_aspect_nat[a]["total"] += 1
            by_aspect_nat[a]["accepted"] += int(r["accepted"])

    return {
        "experiment": "monolithic_r1_cadevolve_baseline",
        "complete": complete,
        "config": {
            "model": model,
            "reasoning_effort": reasoning_effort,
            "max_concurrency": max_concurrency,
            "n_generators_planned": n_total_planned,
            "max_repairs_per_generator": max_repairs,
            "pass_threshold": "4/5",
            "seeds_tested": [0, 1, 2, 3, 4],
            "selected_seed_indices": SELECTED_SEED_INDICES,
        },
        "summary": {
            "n_completed": n_done,
            "n_accepted": n_accepted,
            "acceptance_rate": round(n_accepted / max(n_done, 1), 4),
            "total_best_seed_passes": total_seed_passes,
            "total_best_seed_tests": total_seed_tests,
            "best_seed_pass_rate": round(total_seed_passes / max(total_seed_tests, 1), 4),
            "accepted_first_try": sum(1 for r in results_sorted if r["accepted"] and r["n_attempts"] == 1),
            "accepted_after_repair": sum(1 for r in results_sorted if r["accepted"] and r["n_attempts"] > 1),
            "by_group": by_group,
            "by_tier": by_tier,
            "natural_by_aspect": by_aspect_nat,
            "llm_usage": client_usage,
            "total_wall_s": round(total_wall_s, 3),
        },
        "generators": results_sorted,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt-6.3-astra")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--max-concurrency", type=int, default=2)
    parser.add_argument("--max-repairs", type=int, default=2)
    parser.add_argument("--per-seed-timeout", type=float, default=20.0)
    parser.add_argument("--limit", type=int, default=0, help="Optional limit for smoke testing (0 = all 24)")
    parser.add_argument("--resume", action="store_true", help="Skip slots already completed in report JSON")
    args = parser.parse_args()

    if args.max_concurrency > 2 or args.max_concurrency < 1:
        raise ValueError(f"max_concurrency must be 1 or 2 (sibling subagent uses 2), got {args.max_concurrency}")

    with SEEDS_JSON.open("r", encoding="utf-8") as fh:
        seed_blob = json.load(fh)
    all_seeds = seed_blob["seeds"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Clean stale report only if not resuming and running full 24
    existing_by_slot: dict[int, dict[str, Any]] = {}
    if args.resume and REPORT_PATH.is_file():
        old = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        for g in old.get("generators", []):
            existing_by_slot[int(g["slot_idx"])] = g

    indices = SELECTED_SEED_INDICES[: args.limit] if args.limit > 0 else SELECTED_SEED_INDICES
    assert len(indices) == len(set(indices)), "Duplicate seed indices selected!"

    client = RelayLLMClient(
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        max_concurrency=args.max_concurrency,
        timeout_s=240.0,
        log_jsonl=LLM_LOG_PATH,
    )

    t_start = time.monotonic()
    lock = threading.Lock()
    results: list[dict[str, Any]] = list(existing_by_slot.values())
    work_items = [(slot, sidx, all_seeds[sidx]) for slot, sidx in enumerate(indices) if slot not in existing_by_slot]

    print(
        f"[mono_mine] starting {len(work_items)}/{len(indices)} generators "
        f"(model={args.model}, effort={args.reasoning_effort}, max_concurrency={args.max_concurrency}, "
        f"max_repairs={args.max_repairs})",
        flush=True,
    )

    def _save_checkpoint(complete: bool) -> None:
        rep = _summarize_report(
            results,
            client.usage.snapshot(),
            time.monotonic() - t_start,
            args.model,
            args.reasoning_effort,
            args.max_concurrency,
            args.max_repairs,
            complete=complete,
        )
        tmp = REPORT_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        tmp.replace(REPORT_PATH)

    with ThreadPoolExecutor(max_workers=args.max_concurrency) as pool:
        futs = {
            pool.submit(
                _mine_one_seed,
                slot,
                sidx,
                seed,
                client,
                args.max_repairs,
                4,
                args.per_seed_timeout,
            ): (slot, sidx)
            for slot, sidx, seed in work_items
        }
        for fut in as_completed(futs):
            rec = fut.result()
            with lock:
                results.append(rec)
                _save_checkpoint(complete=False)
                n_acc = sum(1 for r in results if r["accepted"])
                print(
                    f"[mono_mine] {len(results):2d}/{len(indices)} | {rec['name']:40s} | "
                    f"{rec['target_tier']:23s} | accepted={str(rec['accepted']):5s} | "
                    f"pass={rec['best_n_passed']}/5 | tries={rec['n_attempts']} | "
                    f"wall={rec['wall_s']:6.1f}s | tok=({rec['tokens']['input_tokens']}/{rec['tokens']['output_tokens']}/{rec['tokens']['reasoning_tokens']}) | "
                    f"acc_so_far={n_acc}/{len(results)}",
                    flush=True,
                )

    _save_checkpoint(complete=(len(results) == len(SELECTED_SEED_INDICES)))
    final_usage = client.usage.snapshot()
    n_acc = sum(1 for r in results if r["accepted"])
    print(
        f"[mono_mine] DONE accepted={n_acc}/{len(results)} wall={time.monotonic()-t_start:.1f}s usage={final_usage}",
        flush=True,
    )


if __name__ == "__main__":
    main()
