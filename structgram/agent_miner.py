"""Multi-turn diversity-gated grammar synthesis agent for StructGram-CAD."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import time
from typing import Any

from compobrep.llm_client import RelayLLMClient
from .oracle import verify_grammar

SYSTEM_PROMPT = """You are a principal mechanical CAD engineer writing a clean, production-quality Python structural part-family grammar module for StructGram-CAD.

YOUR #1 DESIGN PRINCIPLE:
Every single emitted CadQuery script MUST read 100% as if an experienced mechanical engineer hand-wrote it for THAT single part from scratch (matching clean GrabCAD / aicad_dataengine style). ZERO fake diversity, ZERO syntax tricks, ZERO machine boilerplate!

### Module Contract (Output ONLY a single Python module in a ```python ... ``` block)
1. Define module-level dict `GRAMMAR_META`:
   ```python
   GRAMMAR_META = {
       "grammar_id": "<task grammar_id>",
       "family": "<short mechanical family name>",
       "regime": "<natural | hard_tier | public_concise>",
       "target_tier": "<tier name or None>",
       "target_aspect": "<thin | medium | blocky | None>",
       "description": "<1-sentence engineering description>",
       "layers": {
           "L1_base_topology": ["..."],
           "L2_architecture": ["..."],
           "L3_features": ["..."],
           "L4_edge_treatments": ["..."],
       },
   }
   ```
2. Define `sample_variant(rng) -> tuple[str, list[str], dict]`:
   - `rng` is a `random.Random` instance. Use ONLY `rng` (no global `random`, no numpy global rng).
   - Resolve ALL structural choices INSIDE `sample_variant(rng)`.
   - Assemble and emit ONLY the clean, linear, human-idiomatic CadQuery Python script needed for THAT realized variant.
   - Return `(code_str, linear_param_names, {"branch_config": branch_tuple})`:
     - `linear_param_names`: list of ALL top-level simple numeric linear-dimension variable names (floats/ints, e.g. `base_len`, `wall_t`, `bore_d`) that scale uniformly with part size (so the oracle can scale the part to `r100` accurately). Do NOT put angles, counts, ratios, booleans, or derived expressions in `linear_param_names`.
     - `branch_tuple`: hashable tuple capturing the realized structural choices across Layers 1–4, e.g. `(base_topo, arch, tuple(sorted(features)), edge_treat)`.

### 4-Layer REAL Mechanical Structural Branching (Anti-Shortcut-Collapse)
Build ONE mechanically coherent industrial part family with 3–4 layers of genuine engineering variation:
- **Layer 1 (Primary Base Topology — 3+ distinct real base shapes/bodies!)**: Vary the VERY FIRST modeling statements! Example: rectangular plate vs rounded/stadium plate vs L-bracket vs circular flange vs lobed/triangular flange vs U-channel body vs central cylindrical drum vs swept elbow vs lofted shroud. Because Layer 1 diverges immediately at the first modeling lines, `mean_pairwise_lcp_frac` stays naturally `<= 0.50` and 3D silhouettes diverge (`intra_nn_iou32_med <= 0.78`).
- **Layer 2 (Secondary Structural Architecture — 2–3 distinct layouts!)**: e.g., central stepped boss vs twin cheek ears vs ribbed web vs hollow shell vs angled saddle/cradle vs cross-axis manifold branch.
- **Layer 3 (Engineered Auxiliary Features — 3–5 optional/compatible features!)**: Choose a random subset (vary count & combinations so 16 seeds yield >=12 distinct branches & ASTs), e.g., counterbored/countersunk bolt ring, mounting slots, stiffening gussets, keyway, relief pocket, side port boss, cooling ribs, lightening holes.
- **Layer 4 (Edge Treatments & Clean Continuous Proportions)**: Safe fillets/chamfers (clamped to valid geometric limits) and wide, physically valid continuous dimension ranges so different seeds look genuinely distinct in 3D volume/aspect ratio.

### Strict Emitted-Code Hygiene Rules (Enforced Automatically by 5 Oracle Gates!)
In the EMITTED CadQuery string `code_str`:
- Start with `import cadquery as cq` (and `import math` only if actually used!).
- Top-level simple numeric constants first (no comments, no unused variables, every variable MUST be read!).
- Derived expressions (clearances, cut overruns, overlap margins, trig offsets, radii = d/2) MUST be expressions referencing linear params (e.g., `cut_margin = 0.15 * wall_t`, `half_span = 0.5 * span`), NEVER independent `linear_params`!
- Assign final single connected solid to top-level `result = ...`.
- **FORBIDDEN** in emitted code:
  - NO comments (`#`), NO docstrings, NO `print()`
  - NO `def build_part()`, NO `.sketch()` / `cq.Sketch()`, NO `OCP.` imports or references, NO `try`/`except`
  - NO unused top-level parameters, NO dead `if`/`else` branches left in the emitted script
  - NO literal cardinal `cq.Plane(origin=..., xDir=(1, 0, 0), normal=(0, 0, 1))` boilerplate! On cardinal planes (`XY`, `XZ`, `YZ`), ALWAYS use `cq.Workplane("XY", origin=...)`, `cq.Workplane("XZ", origin=...)`, `cq.Workplane("YZ", origin=...)`, or `.faces(">Z").workplane()`. Use `cq.Plane(origin=..., xDir=..., normal=...)` ONLY for genuinely angled/oblique planes (where normal is tilted relative to X/Y/Z)!
- **r100 & Datum**: Pick initial dimensions roughly around `40–180` mm so the part is near `r100`, and keep the world origin `(0, 0, 0)` INSIDE (or touching) the part bounding box (`datum_origin_gap <= 0.015`).
- **Code-Idiom Authenticity (Senior-Engineer Style)**:
  - For repeated geometric elements (radial spokes, ribs, bolt circles, lugs, ports, slots, fins), emit a clean Python `for` loop (or `.polarArray`/`.rarray`/`.pushPoints`) INSIDE the emitted CadQuery script rather than unrolling N verbatim copies of the same chain.
  - Prefer explicit `.fillet()` / `.chamfer()` over beveled corners in sketches/revolve profiles when stable, and avoid `clean=False` on booleans unless strictly required for complex tangent OCC stability.
  - Keep `max_faces` well-behaved (typically `6..28` for `public_concise`, `25..130` for `natural`, `55..195` for `hard_tier`) so official `bwrap` `cadquery-noop` runs fast and cleanly without timing out.
- **Avoid `cadquery-noop` failures**:
  - Every `cut`, `union`, `intersect`, `fillet`, `chamfer`, `hole`, `cboreHole`, `cskHole`, `cutThruAll`, `cutBlind` MUST genuinely change the solid volume or topology!
  - Never cut empty air, never union a duplicate/contained solid, never chain redundant `.fillet()`/`.chamfer()` on edges that don't exist or are too small.
  - Keep `fillet`/`chamfer` radii safely <= `0.25 * min_local_thickness` and only call `.fillet()`/`.chamfer()` on unambiguous edge selectors that exist on the realized branch.
  - Use generous boolean overlaps (`0.2 * wall_t` penetration into parent body) for unions so solids always merge into **1 valid solid** with clean faces.
- **Avoid dead-param editability failures**:
  - Every linear param in `linear_param_names` must actively move geometry (normalized volume, area, or bbox aspect ratio changes when perturbed by ±8%). Do NOT declare overall uniform scale multipliers or hidden tiny tolerances as `linear_params`!
  - Make sure `sample_variant(rng)` works reliably across all seeds (`0..15` AND arbitrary seeds) — >=15/16 valid single-solid BRepCheck-clean parts!
- Use clean floating-point formatting (`f"{val:.2f}".rstrip("0").rstrip(".")` or helper `_fmt(v)`).

### Quick Reference: Oracle Pass Criteria (all 5 gates)
1. **Gate 1 (Validity/r100/STEP)**: >=15/16 valid single solid, `max_r100_rel_err < 0.012`, `max_datum_gap <= 0.015`, `max_scale_err < 0.01`, STEP roundtrip 2/2 (`vol_err < 1e-3`).
2. **Gate 2 (Hygiene/Editability)**: style 100% clean, `decorations == no_evidence`, NO cardinal `cq.Plane(...)` boilerplate, ZERO unused top-level or linear params, editability 6 probes (`dead_param_rate <= 0.17`, `active_edit_rate >= 0.80`).
3. **Gate 3 (Official `cadquery-noop`)**: 3/3 diverse seeds pass official sandbox (`<= 2.0`), `mean_weighted_ineffective <= 0.5`.
4. **Gate 4 (Anti-Shortcut-Collapse)**: `uniq_ast_ratio >= 0.75`, `uniq_branches >= 12`, `mean_pairwise_lcp_frac <= 0.50`, `intra_nn_iou32_med <= 0.78` (`0.82` for `public_concise`), `intra_near_dup_90_rate <= 0.15`.
5. **Gate 5 (Target Regime Profile)**:
   - `public_concise`: median `faces` in `[4, 28]`
   - `target_aspect == "thin"`: >=60% valid samples have `min_ext < 0.15` (i.e. thickness < 15% of largest span!)
   - `hard_tier`: median `faces >= 50` AND target tier geometric signature (e.g. `01_oblique_multi_axis`: >=40% have `h_dir >= 2.10` and `oblique_area >= 0.14` — build multiple angled planes/tilted bosses/chamfered ribs/beveled housings oriented along oblique axes!).
"""


def _extract_python_code(text: str) -> str:
    """Extract Python source code from a fenced markdown block or raw response."""
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Prefer the longest block that defines sample_variant
        for blk in sorted(blocks, key=len, reverse=True):
            if "sample_variant" in blk and "GRAMMAR_META" in blk:
                return blk.strip() + "\n"
        return max(blocks, key=len).strip() + "\n"
    stripped = text.strip()
    if "def sample_variant" in stripped:
        return stripped + "\n"
    return stripped


def _truncate_seed_code(code: str, max_chars: int = 5500) -> str:
    if len(code) <= max_chars:
        return code
    return code[:max_chars] + "\n# ... (truncated for prompt budget)\n"


def _build_initial_prompt(task_spec: dict[str, Any]) -> str:
    gid = task_spec["grammar_id"]
    regime = task_spec.get("regime", "natural")
    target_tier = task_spec.get("target_tier")
    target_aspect = task_spec.get("target_aspect")
    seed_family = task_spec.get("seed_family", "industrial_part")
    seed_geo = task_spec.get("seed_geo_desc") or {}
    seed_code = task_spec.get("seed_code") or ""
    extra_notes = task_spec.get("notes") or ""

    parts = [
        f"Design and implement the StructGram-CAD grammar module `{gid}`.",
        "",
        "### Target Specification",
        f"- `grammar_id`: `{gid}`",
        f"- `regime`: `{regime}`",
        f"- `target_tier`: `{target_tier}`",
        f"- `target_aspect`: `{target_aspect}`",
        f"- `family_inspiration`: `{seed_family}`",
    ]
    if seed_geo:
        parts.append(
            f"- Seed geometry reference: faces={seed_geo.get('faces')}, "
            f"min_ext={seed_geo.get('min_ext')}, h_dir={seed_geo.get('h_dir')}, "
            f"oblique_area={seed_geo.get('oblique_area')}, solid_fill={seed_geo.get('solid_fill')}, "
            f"n_dirs={seed_geo.get('n_dirs')}"
        )

    if target_aspect == "thin":
        parts.append(
            "- **THIN REQUIREMENT**: At least 60% (aim for 90%+) of sampled variants MUST be genuinely thin "
            "(minimum bbox extent < 0.15 × maximum bbox extent, e.g. plate/bracket thickness 4–12 mm vs span 120–200 mm, "
            "with bosses/ribs kept modest so total Z height stays < 0.14 × max(L, W)!)."
        )
    elif target_aspect == "medium":
        parts.append(
            "- **MEDIUM ASPECT GUIDANCE**: Aim for most variants to have `min_ext` in `[0.16, 0.44]` "
            "(balanced flanged housings, bearing blocks, manifolds, stepped brackets)."
        )
    elif target_aspect == "blocky":
        parts.append(
            "- **BLOCKY ASPECT GUIDANCE**: Aim for most variants to have `min_ext >= 0.45` "
            "(compact housings, clevis forks, manifolds, cubic/cylindrical enclosures)."
        )

    _tier_hints = {
        "01_oblique_multi_axis": (
            "Median `faces` in `[55, 195]` AND at least 40% (aim for 80%+) MUST have `h_dir >= 2.10` AND `oblique_area >= 0.14`! "
            "Achieve this genuinely with mechanical features mounted on angled planes (`cq.Plane(origin=..., xDir=..., normal=...)` "
            "using computed trig directions at e.g. 20–55° angles!), chamfered/beveled polygonal or angled housings, "
            "tilted port bosses / gussets / oblique bolt-face pads, and multi-axis cross-bores/pockets so face normals span many "
            "non-cardinal 3D directions with substantial oblique surface area! Ensure ALL angled features solidly intersect "
            "the core body and leave the origin `(0, 0, 0)` inside the bounding box."
        ),
        "02_freeform_loft_spline": (
            "Median `faces` in `[55, 195]` AND >=50% (aim 85%+) MUST use `loft` or `spline` AND have `ff_faces >= 4` AND `h_dir >= 2.00`. "
            "Build clean freeform ducts, shrouds, sculpted fairings, or aerodynamic nozzles using multi-station `.loft(ruled=False)` "
            "and/or closed `.spline()` extrude/revolve profiles combined with mounting flanges, collars, ribs, and bolt holes (use loops!)."
        ),
        "03_sweep_torus_manifold": (
            "Median `faces` in `[55, 195]` AND >=50% (aim 85%+) MUST use `sweep` AND have (`torus_faces >= 4` OR `ff_edge >= 0.20`) AND `h_dir >= 1.95`. "
            "Build swept elbows, curved manifold tubes, U-bends, or cooling pipes along arc/spline 3D or multi-plane paths, fused with flanges, "
            "gussets, collars, and mounting pads/ports so torus/curved sweep faces and multi-axis normals are substantial."
        ),
        "04_revolve_spoked_hub": (
            "Median `faces` in `[55, 195]` AND >=50% (aim 85%+) MUST use `revolve` AND (`intersect` or `spline` or `loft` or `sweep` or `n_dirs >= 10`) AND `h_dir >= 2.05`. "
            "Build revolved pulleys, flywheels, spoked hubs, turbine/pump rotors, or wheel carriers with Python `for`-loop radial spokes/ribs/vanes/lugs, "
            "angled webs or chamfers, bolt circles, and keyways/cross-bores."
        ),
        "05_shell_cavity_housing": (
            "Median `faces` in `[55, 195]` AND >=50% (aim 85%+) MUST satisfy (`shell` AND `h_dir >= 1.75`) OR (`solid_fill <= 0.36` AND `n_ax >= 3`). "
            "Prefer real thin-walled cavity housings (using `.shell(-wall_t)` on clean open faces when stable, or deep multi-axis hollow cavities + "
            "external ribs/bosses/ports) with low `solid_fill` and features on all 3 axes (`XY`, `XZ`, `YZ`)."
        ),
        "06_multiview_sculpt": (
            "Median `faces` in `[55, 195]` AND >=50% (aim 85%+) MUST use `intersect` AND have `ff_faces >= 3` AND `ff_edge >= 0.20` AND `h_dir >= 2.05`. "
            "Sculpt the core body by intersecting orthogonal 2D profiles (e.g. `XY`, `XZ`, `YZ` spline/arc contours), then add functional ribs, "
            "mounting flanges, pockets, angled bosses, and fasteners."
        ),
        "07_prismatic_3axis_mech": (
            "Median `faces` in `[55, 195]` AND >=50% (aim 85%+) MUST have `n_ax >= 3` (workplanes on XY, XZ, YZ) AND `n_bools >= 8` AND `h_dir >= 2.05`. "
            "Build rich 3-axis machined manifolds, connector covers, sensor racks, or CNC housings with angled chamfers/bevels, oblique gussets, "
            "multi-axis pockets, bosses, ports, and bolt arrays (keep face count <= 185!)."
        ),
        "08_hybrid_rare_ops": (
            "Median `faces` in `[55, 195]` AND >=50% (aim 85%+) MUST have `n_stypes >= 4` AND use at least one of "
            "(`ellipse`, `offset2D`, `twistExtrude`, `split`) AND have `h_dir >= 2.05`. "
            "Combine rare CadQuery ops authentically (e.g. `.ellipse()` oval flanges/ports, `.offset2D()` stepped gasket walls/pockets, "
            "`.twistExtrude()` helical impellers/flutes) with multi-axis bosses, ribs, fillets, and holes."
        ),
    }
    if regime == "hard_tier" and target_tier in _tier_hints:
        parts.append(f"- **TIER `{target_tier}` REQUIREMENT**: {_tier_hints[target_tier]}")
    elif regime == "hard_tier" and target_tier:
        parts.append(
            f"- **HARD TIER `{target_tier}` REQUIREMENT**: Median `faces` in `[55, 195]` and match the tier's real geometric/op signature."
        )
    elif regime == "public_concise":
        parts.append(
            "- **PUBLIC CONCISE REQUIREMENT**: Median `faces` in `[6, 28]` (concise, crisp mechanical parts)."
        )
    elif regime == "natural":
        parts.append(
            "- **NATURAL INDUSTRIAL COMPLEXITY**: Keep median `faces` roughly in `[25, 130]` for fast, clean `cadquery-noop` validation."
        )

    if extra_notes:
        parts.append(f"- Extra notes: {extra_notes}")

    parts.append("")
    parts.append("### Reference Engineering Style (Inspiration Only — Build a Rich Multi-Branch Family!)")
    if seed_code.strip():
        parts.append("```python")
        parts.append(_truncate_seed_code(seed_code.strip()))
        parts.append("```")
    else:
        parts.append("(No seed code provided; design from mechanical engineering first principles.)")

    parts.extend([
        "",
        "### Critical Checklist Before Outputting",
        "1. `GRAMMAR_META` dict and `sample_variant(rng) -> (code, linear_params, {'branch_config': ...})` present.",
        "2. At least 3–4 genuinely distinct Layer-1 base topologies emitted right at the START of the script so `mean_pairwise_lcp_frac <= 0.50` and `intra_nn_iou32_med <= 0.78`.",
        "3. Every emitted script is clean, linear, single-solid, human-idiomatic CadQuery with NO comments, NO unused params, NO dead branches, NO `.sketch()`, NO `OCP.`, NO `try/except`, NO `def build_part()`, and NO cardinal `cq.Plane` boilerplate.",
        "4. Quick mental dry-run: verify variable names match between top-level assignments, `linear_params`, and build lines; verify derived margins are expressions (not in `linear_params`); verify `result` is always 1 valid solid with origin inside bbox.",
        "5. Output ONLY the complete Python module inside a single ```python ... ``` code block.",
    ])
    return "\n".join(parts)


def _score_report_for_ranking(rep: dict[str, Any]) -> tuple[int, int, int, float, float]:
    """Higher tuple is better when picking the best candidate across failed turns."""
    passed = 1 if rep.get("passed") else 0
    n_failed = len(rep.get("failed_gates") or ["module_load", "g1", "g2", "g3", "g4", "g5"])
    g1 = rep.get("gate1_validity") or {}
    g4 = rep.get("gate4_diversity") or {}
    valid_c = int(g1.get("valid_count", 0))
    lcp = float(g4.get("mean_pairwise_lcp_frac", 1.0))
    iou = float(g4.get("intra_nn_iou32_med", 1.0))
    return (passed, -n_failed, valid_c, -lcp, -iou)


def _summarize_metrics_compact(rep: dict[str, Any]) -> dict[str, Any]:
    g1 = rep.get("gate1_validity") or {}
    g2 = rep.get("gate2_hygiene_editability") or {}
    g3 = rep.get("gate3_noop") or {}
    g4 = rep.get("gate4_diversity") or {}
    g5 = rep.get("gate5_target_profile") or {}
    return {
        "valid": f"{g1.get('valid_count', 0)}/{g1.get('m', 0)}",
        "max_r100_rel_err": g1.get("max_r100_rel_err"),
        "max_datum_gap": g1.get("max_datum_gap"),
        "step_rt": f"{g1.get('step_rt_pass', 0)}/{g1.get('step_rt_total', 0)}",
        "style_fail": g2.get("style_fail_count"),
        "cardinal_bp": g2.get("cardinal_boilerplate_count"),
        "unused_top": g2.get("unused_top_count"),
        "unused_lin": g2.get("unused_linear_count"),
        "dead_param_rate": g2.get("dead_param_rate"),
        "active_edit_rate": g2.get("active_edit_rate"),
        "noop_pass": f"{g3.get('pass_count', 0)}/{g3.get('total', 0)}",
        "noop_mean_ineff": g3.get("mean_weighted_ineffective"),
        "uniq_ast_ratio": g4.get("uniq_ast_ratio"),
        "uniq_branches": g4.get("uniq_branches"),
        "mean_pairwise_lcp_frac": g4.get("mean_pairwise_lcp_frac"),
        "stmt_3gram_uniq_ratio": g4.get("stmt_3gram_uniq_ratio"),
        "intra_nn_iou32_med": g4.get("intra_nn_iou32_med"),
        "intra_near_dup_90_rate": g4.get("intra_near_dup_90_rate"),
        "median_faces": g5.get("median_faces"),
        "median_min_ext": g5.get("median_min_ext"),
        "thin_rate": g5.get("thin_rate"),
        "median_h_dir": g5.get("median_h_dir"),
        "median_oblique_area": g5.get("median_oblique_area"),
        "tier_hit_rate": g5.get("tier_hit_rate"),
    }


def _accumulate_llm_usage(acc: dict[str, Any], llm_meta: dict[str, Any], ok: bool) -> None:
    acc["n_calls"] += 1
    if not ok:
        acc["n_errors"] += 1
    acc["input_tokens"] += int(llm_meta.get("input_tokens") or 0)
    acc["output_tokens"] += int(llm_meta.get("output_tokens") or 0)
    acc["reasoning_tokens"] += int(llm_meta.get("reasoning_tokens") or 0)
    acc["latency_s"] = round(float(acc["latency_s"]) + float(llm_meta.get("latency_s") or 0.0), 3)


def _compact_turn_snapshot(turn_rec: dict[str, Any] | None) -> dict[str, Any] | None:
    if turn_rec is None:
        return None
    return {
        "attempt": turn_rec.get("attempt", 1),
        "turn": turn_rec.get("turn"),
        "passed": bool(turn_rec.get("passed")),
        "failed_gates": list(turn_rec.get("failed_gates") or []),
        "metrics": dict(turn_rec.get("metrics") or {}),
        "llm_meta": dict(turn_rec.get("llm_meta") or {}),
        "report_path": turn_rec.get("report_path"),
    }


def _run_single_synthesis_attempt(
    *,
    attempt_idx: int,
    task_spec: dict[str, Any],
    client: RelayLLMClient,
    attempt_dir: Path,
    max_turns: int,
    m_verify: int,
    max_workers: int,
    max_output_tokens: int,
) -> dict[str, Any]:
    gid = str(task_spec["grammar_id"])
    attempt_dir.mkdir(parents=True, exist_ok=True)
    initial_prompt = _build_initial_prompt(task_spec)
    turn_history: list[dict[str, Any]] = []
    usage_acc: dict[str, Any] = {
        "n_calls": 0,
        "n_errors": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "latency_s": 0.0,
    }
    t_start = time.monotonic()

    prev_code: str | None = None
    prev_feedback: str | None = None
    accepted = False
    best_code: str | None = None
    best_report: dict[str, Any] | None = None
    best_turn = 0
    best_turn_rec: dict[str, Any] | None = None
    best_score: tuple[int, int, int, float, float] | None = None

    for turn in range(1, max_turns + 1):
        t_turn = time.monotonic()
        if turn == 1 or prev_code is None or prev_feedback is None:
            user_prompt = initial_prompt
        else:
            prior_summary = "\n".join(
                f"- Turn {h['turn']}: failed={h['failed_gates']}, valid={h['metrics'].get('valid')}, "
                f"lcp={h['metrics'].get('mean_pairwise_lcp_frac')}, iou={h['metrics'].get('intra_nn_iou32_med')}"
                for h in turn_history
            )
            user_prompt = (
                f"{initial_prompt}\n\n"
                f"---\n"
                f"### REPAIR TURN {turn} (Previous Turn {turn - 1} Failed Oracle)\n"
                f"Prior turns summary:\n{prior_summary}\n\n"
                f"### Previous Grammar Module (Turn {turn - 1})\n"
                f"```python\n{prev_code.strip()}\n```\n\n"
                f"### Exact Oracle Diagnostics (Turn {turn - 1})\n"
                f"{prev_feedback}\n\n"
                "Surgically fix ALL failing gates while keeping passing gates green and preserving 100% "
                "human-idiomatic emitted CadQuery code (no hacks, no comments, no cardinal cq.Plane boilerplate, "
                "no dead params, use Python `for` loops/polarArray/rarray for repeated features). "
                "Output ONLY the complete updated Python module inside a single ```python ... ``` block."
            )

        tag_suffix = f"t{turn}" if attempt_idx == 1 else f"r{attempt_idx}_t{turn}"
        resp = client.generate(
            user_prompt,
            system=SYSTEM_PROMPT,
            tag=f"structgram:{gid}:{tag_suffix}",
            max_output_tokens=max_output_tokens,
        )
        llm_meta = resp.get("meta") or {}
        _accumulate_llm_usage(usage_acc, llm_meta, bool(resp.get("ok")))
        if not resp.get("ok"):
            err_msg = f"LLM call failed: {llm_meta.get('error')}"
            turn_rec = {
                "attempt": attempt_idx,
                "turn": turn,
                "passed": False,
                "failed_gates": ["llm_error"],
                "metrics": {},
                "llm_meta": {
                    "ok": llm_meta.get("ok"),
                    "input_tokens": int(llm_meta.get("input_tokens") or 0),
                    "output_tokens": int(llm_meta.get("output_tokens") or 0),
                    "reasoning_tokens": int(llm_meta.get("reasoning_tokens") or 0),
                    "latency_s": llm_meta.get("latency_s"),
                    "response_status": llm_meta.get("response_status"),
                    "error": llm_meta.get("error"),
                },
                "elapsed_s": round(time.monotonic() - t_turn, 2),
                "feedback": err_msg,
            }
            turn_history.append(turn_rec)
            continue

        code = _extract_python_code(resp.get("text", ""))
        turn_py = attempt_dir / f"turn_{turn}.py"
        turn_py.write_text(code, encoding="utf-8")

        try:
            ast.parse(code)
            syntax_ok = True
        except SyntaxError as exc:
            syntax_ok = False
            rep = {
                "passed": False,
                "failed_gates": ["module_syntax"],
                "error": f"SyntaxError: {exc.msg} at line {exc.lineno}",
                "feedback_for_agent": f"PYTHON SYNTAX ERROR in grammar module: {exc.msg} at line {exc.lineno}: {exc.text}",
            }

        if syntax_ok:
            rep = verify_grammar(
                turn_py,
                m=m_verify,
                target_spec=task_spec,
                run_noop=True,
                run_edit=True,
                max_workers=max_workers,
            )

        turn_rep_path = attempt_dir / f"turn_{turn}_report.json"
        turn_rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")

        turn_rec = {
            "attempt": attempt_idx,
            "turn": turn,
            "passed": bool(rep.get("passed")),
            "failed_gates": list(rep.get("failed_gates") or []),
            "metrics": _summarize_metrics_compact(rep),
            "llm_meta": {
                "ok": llm_meta.get("ok"),
                "input_tokens": int(llm_meta.get("input_tokens") or 0),
                "output_tokens": int(llm_meta.get("output_tokens") or 0),
                "reasoning_tokens": int(llm_meta.get("reasoning_tokens") or 0),
                "latency_s": llm_meta.get("latency_s"),
                "response_status": llm_meta.get("response_status"),
            },
            "code_path": str(turn_py),
            "report_path": str(turn_rep_path),
            "elapsed_s": round(time.monotonic() - t_turn, 2),
            "feedback": rep.get("feedback_for_agent", ""),
        }
        turn_history.append(turn_rec)

        score = _score_report_for_ranking(rep)
        if best_score is None or score > best_score:
            best_score = score
            best_code = code
            best_report = rep
            best_turn = turn
            best_turn_rec = turn_rec

        if rep.get("passed"):
            accepted = True
            break

        prev_code = code
        prev_feedback = rep.get("feedback_for_agent", "Unknown failure.")

    return {
        "attempt": attempt_idx,
        "seed_uuid": task_spec.get("seed_uuid"),
        "seed_family": task_spec.get("seed_family"),
        "accepted": accepted,
        "accepted_turn": turn_history[-1]["turn"] if accepted else None,
        "best_turn": best_turn,
        "best_code": best_code,
        "best_report": best_report,
        "best_turn_rec": best_turn_rec,
        "best_score": best_score,
        "n_turns_used": len(turn_history),
        "turn_history": turn_history,
        "usage": usage_acc,
        "elapsed_s": round(time.monotonic() - t_start, 2),
    }


def synthesize_grammar_agent(
    task_spec: dict[str, Any],
    client: RelayLLMClient,
    out_dir: str | Path,
    max_turns: int = 4,
    m_verify: int = 16,
    max_workers: int = 8,
    max_output_tokens: int = 12000,
    grammars_out_dir: str | Path | None = None,
    fallback_task_spec: dict[str, Any] | None = None,
    max_retries: int = 1,
) -> dict[str, Any]:
    """Run multi-turn LLM synthesis + 5-gate oracle repair loop for one StructGram-CAD grammar.

    If Attempt 1 does not pass all 5 gates within `max_turns` and `max_retries >= 1`,
    runs 1 fresh attempt (using `fallback_task_spec` if provided, otherwise the same spec).
    Per-task LLM token accounting strictly sums ONLY calls made by this task.
    """
    gid = str(task_spec["grammar_id"])
    base_dir = Path(out_dir)
    task_dir = base_dir / gid
    task_dir.mkdir(parents=True, exist_ok=True)
    accepted_dir = Path(grammars_out_dir) if grammars_out_dir is not None else base_dir
    accepted_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.monotonic()
    attempts: list[dict[str, Any]] = []
    usage_total: dict[str, Any] = {
        "n_calls": 0,
        "n_errors": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "latency_s": 0.0,
    }

    att1 = _run_single_synthesis_attempt(
        attempt_idx=1,
        task_spec=task_spec,
        client=client,
        attempt_dir=task_dir,
        max_turns=max_turns,
        m_verify=m_verify,
        max_workers=max_workers,
        max_output_tokens=max_output_tokens,
    )
    attempts.append(att1)
    for k in ("n_calls", "n_errors", "input_tokens", "output_tokens", "reasoning_tokens"):
        usage_total[k] += int(att1["usage"][k])
    usage_total["latency_s"] = round(float(usage_total["latency_s"]) + float(att1["usage"]["latency_s"]), 3)

    chosen = att1
    retried = False
    if not att1["accepted"] and max_retries >= 1:
        retried = True
        retry_spec = dict(fallback_task_spec if fallback_task_spec is not None else task_spec)
        retry_spec["grammar_id"] = gid
        extra = retry_spec.get("notes") or ""
        retry_note = (
            "FRESH RETRY ATTEMPT: Previous attempt failed to pass all 5 gates "
            f"(best failed={list((att1['best_report'] or {}).get('failed_gates') or [])}). "
            "Keep the geometry simpler, cleaner, and rock-solid for OCC booleans and `cadquery-noop`!"
        )
        retry_spec["notes"] = f"{extra} {retry_note}".strip()
        att2 = _run_single_synthesis_attempt(
            attempt_idx=2,
            task_spec=retry_spec,
            client=client,
            attempt_dir=task_dir / "retry_1",
            max_turns=max_turns,
            m_verify=m_verify,
            max_workers=max_workers,
            max_output_tokens=max_output_tokens,
        )
        attempts.append(att2)
        for k in ("n_calls", "n_errors", "input_tokens", "output_tokens", "reasoning_tokens"):
            usage_total[k] += int(att2["usage"][k])
        usage_total["latency_s"] = round(float(usage_total["latency_s"]) + float(att2["usage"]["latency_s"]), 3)

        if att2["accepted"]:
            chosen = att2
        elif att2["best_score"] is not None and (att1["best_score"] is None or att2["best_score"] > att1["best_score"]):
            chosen = att2

    accepted = bool(chosen["accepted"])
    accepted_path: str | None = None
    best_code = chosen["best_code"]
    best_report = chosen["best_report"]
    if accepted and best_code is not None:
        out_py = accepted_dir / f"{gid}.py"
        out_py.write_text(best_code, encoding="utf-8")
        accepted_path = str(out_py)
    elif best_code is not None:
        failed_dir = accepted_dir / "_failed"
        failed_dir.mkdir(parents=True, exist_ok=True)
        (failed_dir / f"{gid}.py").write_text(best_code, encoding="utf-8")

    # Turn-1 baseline from Attempt 1 Turn 1 (honest initial single-shot quality)
    turn_1_rec = att1["turn_history"][0] if att1["turn_history"] else None
    final_rec = chosen["best_turn_rec"]

    summary = {
        "grammar_id": gid,
        "task_spec": {k: v for k, v in task_spec.items() if k != "seed_code"},
        "accepted": accepted,
        "accepted_path": accepted_path,
        "accepted_attempt": chosen["attempt"] if accepted else None,
        "accepted_turn": chosen["accepted_turn"] if accepted else None,
        "retried": retried,
        "retry_seed_family": attempts[1]["seed_family"] if len(attempts) > 1 else None,
        "best_attempt": chosen["attempt"],
        "best_turn": chosen["best_turn"],
        "best_failed_gates": list((best_report or {}).get("failed_gates") or []),
        "best_metrics": _summarize_metrics_compact(best_report or {}),
        "turn_1_report": _compact_turn_snapshot(turn_1_rec),
        "final_report": _compact_turn_snapshot(final_rec),
        "n_turns_used": sum(int(a["n_turns_used"]) for a in attempts),
        "turn_history": [h for a in attempts for h in a["turn_history"]],
        "attempts": [
            {
                "attempt": a["attempt"],
                "seed_uuid": a["seed_uuid"],
                "seed_family": a["seed_family"],
                "accepted": a["accepted"],
                "accepted_turn": a["accepted_turn"],
                "best_turn": a["best_turn"],
                "n_turns_used": a["n_turns_used"],
                "usage": a["usage"],
                "elapsed_s": a["elapsed_s"],
            }
            for a in attempts
        ],
        "usage": usage_total,
        "total_elapsed_s": round(time.monotonic() - t_start, 2),
    }

    (task_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
