"""Multi-turn LLM Agent Operator Miner for TopoOp-CAD."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import time
from typing import Any

from compobrep.llm_client import RelayLLMClient

from .operator_oracle import verify_operator

DEFAULT_SEEDS_PATH = "/shared/ericd/compobrep_synth_20261224/data/leakfree_seeds.json"

SYSTEM_PROMPT = """You are a principal mechanical CAD engineer implementing a reusable, compositional **TopoOp-CAD** Python operator module.

### Core Mandate (Zero Coordinate Glue, 100% Human-Idiomatic Flattened CadQuery)
Your operator emits symbolic CadQuery building blocks (`L0Emission` or `OpEmission`) that our AST fusion compiler flattens into crisp, senior-engineer hand-written CadQuery scripts.

### STRICT HYGIENE & ENGINEERING RULES (Enforced by 4 Automated Oracle Gates!)
1. **ZERO forbidden patterns in emitted `stmts` / `wire_expr` / `setup_stmts` / `path_stmts` / `derived_exprs`**:
   - NO comments (`#`), NO docstrings, NO `print()`
   - NO `def ` functions inside emitted code, NO `.sketch()` / `cq.Sketch()`, NO `OCP.`, NO `try`/`except`
   - NO coordinate glue variable names (`origin_x`, `origin_y`, `origin_z`, `embed`, `embed_depth`, `embed_margin`)
   - NO cardinal `cq.Plane(origin=..., xDir=(1,0,0), normal=(0,0,1))` boilerplate!
     - Use `cq.Workplane("XY")` / `"XZ"` / `"YZ"` or `port.wp_expr` for cardinal planes.
     - Use `cq.Plane(origin=..., xDir=..., normal=...)` ONLY for genuinely angled/oblique non-cardinal planes inside `L2` `"body_oblique"` operators!
2. **Exact `r100` Scale Equivariance**:
   - Put ALL linear lengths, widths, heights, radii, diameters, thicknesses, and non-zero offsets into `linear_params: dict[str, float]`.
   - Put counts (`int`), angles (degrees/radians), and dimensionless ratios into `aux_params: dict[str, int | float]` (NOT `linear_params`).
   - NEVER hardcode non-zero millimeter literals (like `.extrude(5)` or `.fillet(2)` or `offset=10` or `center(15, 0)`) inside `stmts`! Express them using `linear_params` or `derived_exprs` that scale linearly with `linear_params` (zero `0` is fine!).
3. **ZERO Unused or Dead Parameters**:
   - EVERY key in `linear_params` and `aux_params` MUST be read in `derived_exprs` or `stmts`.
   - EVERY key in `linear_params` MUST be strictly non-zero and actively change the solid's normalized volume/area/bbox ratio when perturbed by ±8% (`dead_param_rate == 0.0`).
   - Do NOT put tiny tolerances, hidden overlap constants, or redundant parameters in `linear_params` — compute clearances/overlaps in `derived_exprs` (e.g. `("cut_extra", "0.2 * feat_h")`, `("overlap", "0.15 * wall_t")`).
4. **Zero `cadquery-noop` Violations**:
   - Every boolean (`union`, `cut`, `intersect`), `hole`, `cboreHole`, `cskHole`, `cutBlind`, `cutThruAll`, `shell`, `fillet`, `chamfer`, `mirror` MUST genuinely alter the solid!
   - For **PlanarPort additive features** (`L2` with `requires_port == "planar"`): extrude bosses/flanges/ears/ribs **directly from `port.wp_expr`** (`result = result.{port.wp_expr}.circle(boss_r).extrude(boss_h)` — CadQuery combines directly with the host solid cleanly!). NEVER use artificial `.transformed(offset=(0, 0, -overlap))` negative-Z overlap hacks on a `PlanarPort`!
   - For **non-planar body features** (`body_oblique`, `body_cross_axis`, `body_radial`) combined via `.union(...)`: seat the feature into the host body (anchored at `(cx, cy, cz)` or using a derived overlap expression) so `.union(...)` ALWAYS produces 1 valid BRepCheck-clean solid.
   - Keep face counts moderate (do not explode faces > 180). Use clean Python `for` loops or `.polarArray`/`.rarray` for repeated elements.
5. **Randomness & Formatting**:
   - Use ONLY the passed `rng` (`random.Random`) inside `emit(...)` (never global `random`).
   - Round sampled floats cleanly (`round(val, 2)`).
   - If emitted expressions use `math.sin` / `math.cos` / `math.pi` etc., set `uses_math=True`.

### Module Protocol by Layer
Every module MUST define `OP_META = {...}` and `emit(...)` importing from `topoop.protocol`.

#### Layer L0 (`profile_2d` or `path_3d`):
```python
from topoop.protocol import L0Emission
OP_META = {
    "op_id": "<op_id>",
    "layer": "L0",
    "kind": "profile_2d",  # or "path_3d"
    "prefix": "<short_ident>",  # e.g. "arch", "lobe", "duct"
    "description": "<concise description>",
}
def emit(rng, scale_hint: float = 40.0) -> L0Emission:
    ...
```
- For `profile_2d`: emit a closed 2D profile centered near `(0, 0)` with characteristic half-size ~`scale_hint`, returning `L0Emission(kind="profile_2d", op_id=..., prefix=..., linear_params=..., aux_params=..., derived_exprs=..., setup_stmts=[...], wire_expr=".moveTo(...).close()", bbox_2d=(w, h), uses_math=...)`. `wire_expr` MUST start with `.` and attach directly to ANY `cq.Workplane(...)`!
- For `path_3d`: emit a smooth non-self-intersecting path starting at `(0, 0, 0)` along `+Z` (on `"XZ"` plane) with `start_plane="XY"`, `path_var`, `path_stmts`, and conservative `max_section_r`.

#### Layer L1 (`body`):
```python
from topoop.protocol import OpEmission
OP_META = {
    "op_id": "<op_id>",
    "layer": "L1",
    "consumes_l0": None,  # or "profile_1" | "profile_2_loft" | "profile_and_path" | "profile_2_intersect"
    "prefix": "<short_ident>",
    "description": "<concise description>",
}
def emit(rng, l0_items=None) -> OpEmission:
    ...
```
- Keep `(0, 0, 0)` inside or touching the solid bounding box (`datum_origin_gap <= 0.015`).
- If `consumes_l0 == "profile_1"`: `prof = l0_items[0]`; embed `{prof.wire_expr}` directly in `stmts`, e.g. `f'result = cq.Workplane("XY"){prof.wire_expr}.extrude(body_h)'`, sizing `body_h` from `prof.bbox_2d`.
- If `consumes_l0 == "profile_2_loft"`: `p0, p1 = l0_items[0], l0_items[1]`; prefer idiomatic fluent `cq.Workplane("XY"){p0.wire_expr}.workplane(offset=loft_h){p1.wire_expr}.loft(ruled=False)` when cleanly supported (still allowing `cq.Solid.makeLoft` if needed for 3-station stability).
- If `consumes_l0 == "profile_and_path"`: `prof, path = l0_items[0], l0_items[1]`; prefer idiomatic fluent `result = cq.Workplane("{path.start_plane}"){prof.wire_expr}.sweep({path.path_var})` cleanly producing flat end caps/ports.
- If `consumes_l0 == "profile_2_intersect"`: `p0, p1 = l0_items[0], l0_items[1]`; intersect orthogonal extrusions on `"XY"` and `"XZ"`.
- Assign final single solid to `result = ...` and optionally set `sym_hints={"depth": "..."}` or `{"height": "..."}`.

#### Layer L2 (`feature`):
```python
from topoop.protocol import OpEmission
OP_META = {
    "op_id": "<op_id>",
    "layer": "L2",
    "requires_port": "planar",  # or "body_shell" | "body_oblique" | "body_radial" | "body_cross_axis" | "body_sculpt"
    "prefix": "<short_ident>",
    "description": "<concise description>",
}
def emit(rng, port) -> OpEmission:
    ...
```
- If `requires_port == "planar"`: `port` is a `PlanarPort` with `.wp_expr`, `.inscribed_r`, `.span_u`, `.span_v`, `.depth_avail`, `.cardinal_label`, `.sym_hints`.
  - Mount DIRECTLY via `f"result = result.{port.wp_expr}..."`!
  - Stay STRICTLY inside `0.78 * port.inscribed_r` (or `0.78 * port.span_u` x `0.78 * port.span_v`) so the feature fits cleanly on ALL 5 diverse hosts (thin plate, cylindrical hub, stepped block, lofted duct, tall housing)!
  - For additive bosses/flanges/ears/collars/ribs: extrude **directly from `port.wp_expr`** (e.g. `result = result.{port.wp_expr}.circle(boss_r).extrude(boss_h)`) — CadQuery automatically fuses it into `result` with ZERO overlap hacks! NEVER use `.transformed(offset=(0, 0, -overlap))` on a `PlanarPort`!
  - For bosses/flanges with bores or fastener holes: extrude the boss directly from `port.wp_expr` FIRST, then cut bores / `.cboreHole()` / `.cskHole()` / `.hole()` *after* extruding (e.g. on `result.{port.wp_expr}` for centered bosses on extreme faces, or cut holes via `.circle(...).cutBlind(-d)` / `.cboreHole(...)` / `.cskHole(...)` / `.hole(...)`). Avoid fragile mid-air `.workplane(offset=boss_h)` chains!
  - For blind pockets/holes/recesses: clamp depth inside `[0.25 * port.depth_avail, 0.70 * port.depth_avail]`! (Optionally use `port.sym_hints.get("depth")` for through-features if present, else `.cutThruAll()` or clamped depth).
- If `requires_port` starts with `"body_"`: `port` is a `BodyPort` with `.xmin/xmax/ymin/ymax/zmin/zmax`, `.dx/dy/dz`, `.cx/cy/cz`, `.max_dim`, `.min_dim`, `.outer_radius`, `.primary_axis`, `.shell_faces`, `.mirror_planes`.
  - For `"body_oblique"`: build a genuine tilted/angled boss, gusset, side port, or bevel cut on an angled plane (tilt angle 22–52 deg in `aux_params` using `math.cos`/`math.sin` in `derived_exprs` -> `cq.Plane(origin=..., xDir=..., normal=...)` with strictly NON-cardinal normal!), sized proportionally to `port.dx, port.dy, port.dz` and positioned so it deeply intersects and merges cleanly with the host body across ALL 5 hosts!
  - For `"body_cross_axis"`: build a cross-axis bore, flange, collar, or rib on `"XZ"` or `"YZ"` cleanly intersecting `(port.cx, port.cy, port.cz)`.
  - For `"body_radial"`: build radial spokes, lugs, fins, or cooling ribs around the body using a `for` loop.
  - For `"body_shell"`: pick `face_sel = rng.choice(port.shell_faces)` and emit `result = result.faces("{face_sel}").shell(-wall_t)` with safe `wall_t` clamped to `[0.04 * port.min_dim, 0.14 * port.min_dim]`.
  - For `"body_sculpt"`: perform an orthogonal `.intersect(...)` or curved relief `.cut(...)` sculpting the body without destroying > 70% of volume.

#### Layer L3 (`finish`):
- `requires_port == "edge"`: `port` is `EdgePort` with `.selector`, `.sel_str`, `.max_safe_r`, plus disjoint companion edge group `.alt_selector`, `.alt_sel_str`, `.alt_max_safe_r` (non-None when a disjoint second edge group exists). Sample radius in `[0.35 * port.max_safe_r, 0.70 * port.max_safe_r]` and emit `result = result.{port.selector}.fillet(...)` or `.chamfer(...)` (and for mixed edge finish, combine `port.selector` and `port.alt_selector` with distinct `fillet` and `chamfer` radii!).
- `requires_port == "body_mirror"`: `port` is `BodyPort` with `.mirror_planes`. Pick `pl = rng.choice(port.mirror_planes)` and emit `result = result.mirror("{pl}", union=True)`.

Output ONLY the complete Python operator module inside a single ```python ... ``` block!
"""


def load_leakfree_seeds(path: str | Path = DEFAULT_SEEDS_PATH) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "seeds" in data:
        return list(data["seeds"])
    if isinstance(data, list):
        return data
    raise ValueError(f"Unexpected schema in {path}")


def select_seeds_for_op(
    seeds: list[dict[str, Any]],
    *,
    keywords: list[str] | None = None,
    target_tiers: list[str] | None = None,
    max_seeds: int = 2,
) -> list[dict[str, Any]]:
    """Select relevant leak-free GrabCAD seeds matching target tiers or CadQuery op keywords."""
    scored: list[tuple[int, int, dict[str, Any]]] = []
    kw_set = {k.lower() for k in (keywords or [])}
    tier_set = set(target_tiers or [])
    for idx, s in enumerate(seeds):
        score = 0
        if tier_set and s.get("target_tier") in tier_set:
            score += 5
        ops = (s.get("code_desc") or {}).get("ops") or {}
        op_names_lower = {k.lower() for k in ops}
        code_l = (s.get("code") or "").lower()
        for kw in kw_set:
            if any(kw in o for o in op_names_lower):
                score += 3
            elif kw in code_l:
                score += 1
        scored.append((score, -idx, s))
    scored.sort(reverse=True)
    return [item[2] for item in scored[:max_seeds]]


def _extract_python_code(text: str) -> str:
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        for blk in sorted(blocks, key=len, reverse=True):
            if "OP_META" in blk and "def emit" in blk:
                return blk.strip() + "\n"
        return max(blocks, key=len).strip() + "\n"
    return text.strip() + "\n"


def _truncate_seed(code: str, max_chars: int = 3400) -> str:
    if len(code) <= max_chars:
        return code
    return code[:max_chars] + "\n# ... (truncated)\n"


def _build_initial_prompt(
    op_spec: dict[str, Any],
    seed_entries: list[dict[str, Any]] | None = None,
) -> str:
    parts = [
        f"Implement the TopoOp-CAD operator module `{op_spec['op_id']}`.",
        "",
        "### Operator Specification",
        f"- `op_id`: `{op_spec['op_id']}`",
        f"- `layer`: `{op_spec['layer']}`",
    ]
    if op_spec.get("kind"):
        parts.append(f"- `kind`: `{op_spec['kind']}`")
    if "consumes_l0" in op_spec:
        parts.append(f"- `consumes_l0`: `{op_spec['consumes_l0']!r}`")
    if op_spec.get("requires_port"):
        parts.append(f"- `requires_port`: `{op_spec['requires_port']}`")
    if op_spec.get("prefix"):
        parts.append(f"- `prefix`: `{op_spec['prefix']}`")
    if op_spec.get("design_goal"):
        parts.append(f"- **Engineering Design Goal**: {op_spec['design_goal']}")
    if op_spec.get("extra_notes"):
        parts.append(f"- Notes: {op_spec['extra_notes']}")

    if seed_entries:
        parts.append("")
        parts.append("### Real Industrial GrabCAD Reference Seed(s) (Design Idiom Inspiration)")
        for idx, s in enumerate(seed_entries[:2]):
            fam = s.get("family", f"seed_{idx}")
            tier = s.get("target_tier", "natural")
            parts.append(f"Seed {idx + 1}: family=`{fam}`, tier=`{tier}`")
            parts.append("```python")
            parts.append(_truncate_seed(str(s.get("code") or "").strip()))
            parts.append("```")

    parts.extend([
        "",
        "### Verification Checklist Before Outputting",
        "1. `OP_META` matches the exact specification above (`op_id`, `layer`, `prefix`, `description`, plus layer-specific key).",
        "2. `emit(...)` returns a clean `L0Emission` (for L0) or `OpEmission` (for L1/L2/L3) using ONLY `rng`.",
        "3. ZERO comments, ZERO docstrings, ZERO `def ` in emitted `stmts`, ZERO `.sketch()`, ZERO `OCP.`, ZERO `origin_x/y/z`/`embed` glue, ZERO cardinal `cq.Plane(...)` boilerplate.",
        "4. EVERY non-zero length/offset/radius in `stmts` is in `linear_params` or linearly derived in `derived_exprs` (exact `r100` scale equivariance!), and EVERY `linear_param` actively changes geometry (`dead_param_rate == 0.0`).",
        "5. Output ONLY the complete Python module inside a single ```python ... ``` code block.",
    ])
    return "\n".join(parts)


def _compact_metrics(rep: dict[str, Any]) -> dict[str, Any]:
    g1 = rep.get("gate1_hygiene") or {}
    g2 = rep.get("gate2_geometry_editability") or {}
    g3 = rep.get("gate3_noop") or {}
    g4 = rep.get("gate4_novelty") or {}
    return {
        "hygiene_ok": g1.get("passed"),
        "valid": f"{g2.get('valid_count', 0)}/{g2.get('total_trials', 0)}",
        "distinct_hosts": g2.get("distinct_valid_hosts"),
        "max_r100_err": g2.get("max_r100_rel_err"),
        "max_scale_err": g2.get("max_scale_err"),
        "dead_param_rate": g2.get("dead_param_rate"),
        "active_edit_rate": g2.get("active_edit_rate"),
        "noop_pass": f"{g3.get('pass_count', 0)}/{g3.get('total', 0)}",
        "noop_mean_ineff": g3.get("mean_weighted_ineffective"),
        "novelty_iou": g4.get("max_peer_iou"),
    }


def _rank_report(rep: dict[str, Any]) -> tuple[int, int, int, int]:
    passed = 1 if rep.get("passed") else 0
    n_failed = len(rep.get("failed_gates") or ["module_load", "g1", "g2", "g3", "g4"])
    g2 = rep.get("gate2_geometry_editability") or {}
    return (passed, -n_failed, int(g2.get("valid_count", 0)), int(g2.get("distinct_valid_hosts", 0)))


def _strip_non_serializable(rep: dict[str, Any]) -> dict[str, Any]:
    out = dict(rep)
    out.pop("archive_entry", None)
    return out


def _run_single_attempt(
    *,
    attempt_idx: int,
    op_spec: dict[str, Any],
    seed_entries: list[dict[str, Any]] | None,
    existing_op_archive: list[dict[str, Any]] | None,
    l0_module_paths: list[str] | None,
    attempt_dir: Path,
    llm: RelayLLMClient,
    max_turns: int,
    max_output_tokens: int,
    timeout_s: float,
) -> dict[str, Any]:
    op_id = str(op_spec["op_id"])
    attempt_dir.mkdir(parents=True, exist_ok=True)
    initial_prompt = _build_initial_prompt(op_spec, seed_entries=seed_entries)

    usage_acc: dict[str, Any] = {
        "n_calls": 0,
        "n_errors": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "latency_s": 0.0,
    }
    history: list[dict[str, Any]] = []
    prev_code: str | None = None
    prev_feedback: str | None = None
    best_code: str | None = None
    best_report: dict[str, Any] | None = None
    best_score: tuple[int, int, int, int] | None = None
    best_turn = 0
    t_start = time.monotonic()

    for turn in range(1, max_turns + 1):
        t_turn = time.monotonic()
        if turn == 1 or prev_code is None or prev_feedback is None:
            user_prompt = initial_prompt
        else:
            prior_lines = "\n".join(
                f"- Turn {h['turn']}: failed={h['failed_gates']}, valid={h['metrics'].get('valid')}, "
                f"hosts={h['metrics'].get('distinct_hosts')}, dead={h['metrics'].get('dead_param_rate')}, "
                f"noop={h['metrics'].get('noop_pass')}"
                for h in history
            )
            user_prompt = (
                f"{initial_prompt}\n\n"
                f"---\n"
                f"### REPAIR TURN {turn} (Turn {turn - 1} Failed Oracle)\n"
                f"Prior turns:\n{prior_lines}\n\n"
                f"### Previous Operator Module (Turn {turn - 1})\n"
                f"```python\n{prev_code.strip()}\n```\n\n"
                f"### Exact Oracle Diagnostics (Turn {turn - 1})\n"
                f"{prev_feedback}\n\n"
                "Surgically fix ALL failing gates while keeping passing gates green and maintaining 100% "
                "clean, idiomatic CadQuery (zero coordinate glue, exact r100 scale equivariance, zero dead params). "
                "Output ONLY the complete updated Python module inside a single ```python ... ``` block."
            )

        resp = llm.generate(
            user_prompt,
            system=SYSTEM_PROMPT,
            tag=f"topoop:{op_id}:a{attempt_idx}:t{turn}",
            max_output_tokens=max_output_tokens,
        )
        # Strict per-task token accounting from this call's own response meta (no cross-thread pollution)
        llm_meta = resp.get("meta") or {}
        usage_acc["n_calls"] += 1
        if not resp.get("ok"):
            usage_acc["n_errors"] += 1
        usage_acc["input_tokens"] += int(llm_meta.get("input_tokens") or 0)
        usage_acc["output_tokens"] += int(llm_meta.get("output_tokens") or 0)
        usage_acc["reasoning_tokens"] += int(llm_meta.get("reasoning_tokens") or 0)
        usage_acc["latency_s"] = round(usage_acc["latency_s"] + float(llm_meta.get("latency_s") or 0.0), 3)

        if not resp.get("ok"):
            history.append({
                "attempt": attempt_idx,
                "turn": turn,
                "passed": False,
                "failed_gates": ["llm_error"],
                "metrics": {},
                "error": llm_meta.get("error"),
                "llm_tokens": {
                    "in": int(llm_meta.get("input_tokens") or 0),
                    "out": int(llm_meta.get("output_tokens") or 0),
                    "reasoning": int(llm_meta.get("reasoning_tokens") or 0),
                },
                "elapsed_s": round(time.monotonic() - t_turn, 2),
            })
            continue

        code = _extract_python_code(resp.get("text", ""))
        turn_py = attempt_dir / f"turn_{turn}.py"
        turn_py.write_text(code, encoding="utf-8")

        try:
            ast.parse(code)
            syntax_ok = True
        except SyntaxError as exc:
            syntax_ok = False
            rep: dict[str, Any] = {
                "passed": False,
                "failed_gates": ["module_syntax"],
                "error": f"SyntaxError: {exc.msg} at line {exc.lineno}",
                "feedback_for_agent": f"PYTHON SYNTAX ERROR at line {exc.lineno}: {exc.msg}: {exc.text}",
            }

        if syntax_ok:
            rep = verify_operator(
                turn_py,
                op_spec=op_spec,
                existing_op_archive=existing_op_archive,
                l0_module_paths=l0_module_paths,
                run_noop=True,
                run_edit=True,
                timeout_s=timeout_s,
            )

        turn_rep_path = attempt_dir / f"turn_{turn}_report.json"
        turn_rep_path.write_text(json.dumps(_strip_non_serializable(rep), indent=2), encoding="utf-8")

        score = _rank_report(rep)
        if best_score is None or score > best_score:
            best_score = score
            best_code = code
            best_report = rep
            best_turn = turn

        history.append({
            "attempt": attempt_idx,
            "turn": turn,
            "passed": bool(rep.get("passed")),
            "failed_gates": list(rep.get("failed_gates") or []),
            "metrics": _compact_metrics(rep),
            "llm_tokens": {
                "in": int(llm_meta.get("input_tokens") or 0),
                "out": int(llm_meta.get("output_tokens") or 0),
                "reasoning": int(llm_meta.get("reasoning_tokens") or 0),
            },
            "elapsed_s": round(time.monotonic() - t_turn, 2),
        })

        if rep.get("passed"):
            return {
                "attempt": attempt_idx,
                "passed": True,
                "accepted_turn": turn,
                "turns_used": turn,
                "best_turn": turn,
                "best_code": code,
                "best_report": rep,
                "best_score": score,
                "usage": usage_acc,
                "elapsed_s": round(time.monotonic() - t_start, 2),
                "history": history,
            }

        prev_code = code
        prev_feedback = rep.get("feedback_for_agent", "")

    return {
        "attempt": attempt_idx,
        "passed": False,
        "accepted_turn": None,
        "turns_used": max_turns,
        "best_turn": best_turn,
        "best_code": best_code,
        "best_report": best_report,
        "best_score": best_score,
        "usage": usage_acc,
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "history": history,
    }


def mine_operator_agent(
    op_spec: dict[str, Any],
    *,
    seed_entries: list[dict[str, Any]] | None = None,
    fallback_seed_entries: list[dict[str, Any]] | None = None,
    existing_op_archive: list[dict[str, Any]] | None = None,
    l0_module_paths: list[str] | None = None,
    output_dir: str | Path,
    client: RelayLLMClient | None = None,
    max_turns: int = 4,
    max_retries: int = 0,
    max_output_tokens: int = 8192,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Synthesize and oracle-verify one TopoOp operator module via multi-turn LLM repair.

    Per-task LLM token accounting strictly aggregates ONLY calls issued by this operator task.
    If `max_retries >= 1` and Attempt 1 fails, retries once with `fallback_seed_entries` (if given).
    """
    op_id = str(op_spec["op_id"])
    op_dir = Path(output_dir) / op_id
    op_dir.mkdir(parents=True, exist_ok=True)

    llm = (
        client
        if client is not None
        else RelayLLMClient(max_concurrency=3, reasoning_effort="medium", timeout_s=240.0)
    )
    t_start = time.monotonic()

    usage_total: dict[str, Any] = {
        "n_calls": 0,
        "n_errors": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "latency_s": 0.0,
    }

    att1 = _run_single_attempt(
        attempt_idx=1,
        op_spec=op_spec,
        seed_entries=seed_entries,
        existing_op_archive=existing_op_archive,
        l0_module_paths=l0_module_paths,
        attempt_dir=op_dir,
        llm=llm,
        max_turns=max_turns,
        max_output_tokens=max_output_tokens,
        timeout_s=timeout_s,
    )
    for k in ("n_calls", "n_errors", "input_tokens", "output_tokens", "reasoning_tokens"):
        usage_total[k] += int(att1["usage"][k])
    usage_total["latency_s"] = round(usage_total["latency_s"] + float(att1["usage"]["latency_s"]), 3)

    chosen = att1
    retried = False
    all_history = list(att1["history"])

    if not att1["passed"] and max_retries >= 1:
        retried = True
        retry_spec = dict(op_spec)
        prev_fail = list((att1.get("best_report") or {}).get("failed_gates") or ["unknown"])
        prev_notes = str(retry_spec.get("extra_notes") or "").strip()
        retry_note = (
            f"FRESH RETRY ATTEMPT: Attempt 1 failed gates {prev_fail}. "
            "Use simpler, cleaner, rock-solid CadQuery geometry that passes all 4 gates cleanly."
        )
        retry_spec["extra_notes"] = f"{prev_notes} {retry_note}".strip()
        fb_seeds = fallback_seed_entries if fallback_seed_entries else seed_entries
        att2 = _run_single_attempt(
            attempt_idx=2,
            op_spec=retry_spec,
            seed_entries=fb_seeds,
            existing_op_archive=existing_op_archive,
            l0_module_paths=l0_module_paths,
            attempt_dir=op_dir / "retry_1",
            llm=llm,
            max_turns=max_turns,
            max_output_tokens=max_output_tokens,
            timeout_s=timeout_s,
        )
        for k in ("n_calls", "n_errors", "input_tokens", "output_tokens", "reasoning_tokens"):
            usage_total[k] += int(att2["usage"][k])
        usage_total["latency_s"] = round(usage_total["latency_s"] + float(att2["usage"]["latency_s"]), 3)
        all_history.extend(att2["history"])
        if att2["passed"] or (
            att2["best_score"] is not None
            and (att1["best_score"] is None or att2["best_score"] > att1["best_score"])
        ):
            chosen = att2

    # Honest Turn-1 (Attempt 1, Turn 1) vs Final report snapshots for ablation
    t1_hist = att1["history"][0] if att1["history"] else {
        "passed": False,
        "failed_gates": ["missing_turn1"],
        "metrics": {},
    }
    turn_1_report = {
        "passed": bool(t1_hist.get("passed")),
        "failed_gates": list(t1_hist.get("failed_gates") or []),
        "metrics": dict(t1_hist.get("metrics") or {}),
    }
    best_rep = chosen.get("best_report") or {}
    final_report = {
        "passed": bool(chosen["passed"]),
        "failed_gates": list(best_rep.get("failed_gates") or []),
        "metrics": _compact_metrics(best_rep),
    }

    if chosen["passed"] and chosen.get("best_code"):
        final_py = op_dir / f"{op_id}.py"
        final_py.write_text(chosen["best_code"], encoding="utf-8")
        module_path: str | None = str(final_py)
    else:
        bt = chosen.get("best_turn") or 0
        sub = op_dir if chosen["attempt"] == 1 else (op_dir / "retry_1")
        module_path = str(sub / f"turn_{bt}.py") if bt > 0 else None

    summary = {
        "passed": bool(chosen["passed"]),
        "op_id": op_id,
        "layer": op_spec["layer"],
        "module_path": module_path,
        "accepted_attempt": chosen["attempt"] if chosen["passed"] else None,
        "accepted_turn": chosen.get("accepted_turn"),
        "turns_used": len(all_history),
        "retried": retried,
        "best_turn": chosen.get("best_turn"),
        "failed_gates": list(best_rep.get("failed_gates") or []),
        "metrics": _compact_metrics(best_rep),
        "turn_1_report": turn_1_report,
        "final_report": final_report,
        "usage": usage_total,
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "history": all_history,
    }
    (op_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {
        **summary,
        "report": _strip_non_serializable(best_rep),
        "archive_entry": best_rep.get("archive_entry") if chosen["passed"] else None,
    }
