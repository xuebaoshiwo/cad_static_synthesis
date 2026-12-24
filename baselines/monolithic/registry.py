"""Registry, style checks, and r100 AST rescaling for monolithic baseline generators."""
from __future__ import annotations

import ast
import importlib.util
import io
import math
from pathlib import Path
import random
import re
import tokenize
from types import ModuleType
from typing import Any

from compobrep.witness import (
    ExecResult,
    audit_decorations,
    exec_cadquery_isolated,
    measure_r100_metrics,
)

MONOLITHIC_DIR = Path(__file__).resolve().parent


def format_clean_float(value: float, precision: int = 2) -> str:
    """Format a float cleanly without trailing `.00` noise or `-0`."""
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite parameter value: {value!r}")
    rounded = round(fval, precision)
    if abs(rounded) < 10.0 ** (-(precision + 2)):
        rounded = 0.0
    text = f"{rounded:.{precision}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("", "-0"):
        return "0"
    return text


def _extract_numeric_constant(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.USub, ast.UAdd))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        val = float(node.operand.value)
        return -val if isinstance(node.op, ast.USub) else val
    return None


def _rel_bbox_err(b1: tuple[float, ...], b2: tuple[float, ...]) -> float:
    d1 = [b1[3] - b1[0], b1[4] - b1[1], b1[5] - b1[2]]
    d2 = [b2[3] - b2[0], b2[4] - b2[1], b2[5] - b2[2]]
    return max(abs(a - b) / max(abs(b), 1e-6) for a, b in zip(d1, d2))


def validate_cadquery_style(code: str) -> tuple[bool, list[str]]:
    """Enforce the clean aicad_dataengine style contract on generated CadQuery code."""
    issues: list[str] = []
    if not isinstance(code, str) or not code.strip():
        return False, ["empty_code"]

    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, IndentationError) as exc:
        return False, [f"tokenize_error:{exc}"]
    for tok in tokens:
        if tok.type == tokenize.COMMENT:
            issues.append(f"comment_found_line_{tok.start[0]}")
            break

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"syntax_error:{exc.msg}_line_{exc.lineno}"]

    has_result_assign = False
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                if isinstance(t, ast.Name) and t.id == "result":
                    has_result_assign = True
    if not has_result_assign:
        issues.append("missing_top_level_result_assignment")

    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    issues.append("docstring_found")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "build_part":
            issues.append("forbidden_def_build_part")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "print":
                issues.append("forbidden_print")
            if isinstance(node.func, ast.Attribute) and node.func.attr == "sketch":
                issues.append("forbidden_sketch")
        if isinstance(node, (ast.Try,)):
            issues.append("forbidden_try_except")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "OCP" or alias.name.startswith("OCP."):
                    issues.append("forbidden_ocp_import")
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "OCP" or mod.startswith("OCP."):
                issues.append("forbidden_ocp_import")

    if re.search(r"\bOCP\.", code):
        issues.append("forbidden_ocp_reference")
    if re.search(r"\.sketch\s*\(", code):
        issues.append("forbidden_sketch_regex")

    # Deduplicate preserving order
    dedup = list(dict.fromkeys(issues))
    return len(dedup) == 0, dedup


def rewrite_linear_params(
    code: str,
    linear_param_names: list[str],
    scale_factor: float,
    precision: int = 2,
) -> tuple[str, list[str], list[str]]:
    """AST-rewrite top-level numeric assignments listed in `linear_param_names`.

    Returns `(rewritten_code, scaled_names, missing_or_nonconst_names)`.
    """
    tree = ast.parse(code)
    target_set = set(linear_param_names)
    lines = code.splitlines(keepends=True)
    # Track exact line replacements; verify single-line assignments
    scaled_names: list[str] = []
    seen_targets: set[str] = set()
    nonconst: list[str] = []
    replacements: dict[int, str] = {}

    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id in target_set
        ):
            name = stmt.targets[0].id
            seen_targets.add(name)
            val = _extract_numeric_constant(stmt.value)
            if val is None:
                nonconst.append(name)
                continue
            new_val = val * float(scale_factor)
            formatted = format_clean_float(new_val, precision=precision)
            # Guard against rounding a small positive linear param down to 0
            if abs(val) > 1e-12 and float(formatted) == 0.0:
                formatted = format_clean_float(new_val, precision=max(precision + 1, 3))
            if stmt.lineno == stmt.end_lineno:
                indent = lines[stmt.lineno - 1][: stmt.col_offset]
                replacements[stmt.lineno - 1] = f"{indent}{name} = {formatted}\n"
                scaled_names.append(name)
            else:
                nonconst.append(name)

    missing = [n for n in dict.fromkeys(linear_param_names) if n not in seen_targets]
    for idx, line_text in replacements.items():
        lines[idx] = line_text
    return "".join(lines), scaled_names, missing + nonconst


def normalize_monolithic_to_r100_and_round(
    code: str,
    linear_param_names: list[str],
    target_radius: float = 100.0,
    timeout: float = 20.0,
) -> tuple[str, ExecResult, dict[str, Any]]:
    """Execute raw CadQuery code, AST-scale `linear_param_names` to r100, round 2-3dp, and audit."""
    style_ok, style_issues = validate_cadquery_style(code)
    if not style_ok:
        return code, ExecResult(valid=False, error="style_violation"), {
            "ok": False,
            "stage": "style_check",
            "style_ok": False,
            "style_issues": style_issues,
        }

    if not linear_param_names:
        return code, ExecResult(valid=False, error="empty_linear_param_names"), {
            "ok": False,
            "stage": "linear_params",
            "error": "empty_linear_param_names",
        }

    deco_label = audit_decorations(code)

    raw_res = exec_cadquery_isolated(code, timeout=timeout, keep_shape=True)
    if not raw_res.valid or raw_res.shape is None:
        return code, raw_res, {
            "ok": False,
            "stage": "raw_exec",
            "error": raw_res.error,
            "decoration_label": deco_label,
            "style_ok": True,
        }

    raw_metrics = measure_r100_metrics(raw_res.shape, raw_res.bbox)
    raw_r100 = float(raw_metrics["r100_amax"])
    if not math.isfinite(raw_r100) or raw_r100 <= 1e-6:
        return code, raw_res, {
            "ok": False,
            "stage": "raw_r100",
            "error": f"degenerate_r100:{raw_r100}",
            "decoration_label": deco_label,
            "style_ok": True,
        }

    scale_factor = float(target_radius) / raw_r100
    expected_vol = raw_res.vol * (scale_factor ** 3)
    expected_area = raw_res.area * (scale_factor ** 2)
    expected_bbox = tuple(v * scale_factor for v in raw_res.bbox)

    chosen_prec: int | None = None
    chosen_code = ""
    chosen_res = ExecResult(valid=False, error="unattempted")
    chosen_errs = (1.0, 1.0, 1.0)
    chosen_scaled_names: list[str] = []
    chosen_missing: list[str] = []
    last_err: str | None = None

    for prec in (2, 3):
        cand_code, scaled_names, missing = rewrite_linear_params(
            code, linear_param_names, scale_factor, precision=prec
        )
        if not scaled_names:
            last_err = f"no_linear_params_rewritten:missing={missing[:6]}"
            continue
        cand_res = exec_cadquery_isolated(cand_code, timeout=timeout, keep_shape=True)
        if not cand_res.valid or cand_res.shape is None:
            last_err = cand_res.error
            continue
        vol_err = abs(cand_res.vol - expected_vol) / max(expected_vol, 1e-6)
        area_err = abs(cand_res.area - expected_area) / max(expected_area, 1e-6)
        bbox_err = _rel_bbox_err(cand_res.bbox, expected_bbox)
        chosen_prec = prec
        chosen_code = cand_code
        chosen_res = cand_res
        chosen_errs = (vol_err, area_err, bbox_err)
        chosen_scaled_names = scaled_names
        chosen_missing = missing
        if vol_err <= 0.002 and area_err <= 0.002 and bbox_err <= 0.002:
            break

    if not chosen_res.valid or chosen_res.shape is None:
        return chosen_code or code, chosen_res, {
            "ok": False,
            "stage": "scaled_exec",
            "error": last_err or chosen_res.error,
            "scale_factor": float(scale_factor),
            "decoration_label": deco_label,
            "style_ok": True,
        }

    final_metrics = measure_r100_metrics(chosen_res.shape, chosen_res.bbox)
    r100_err = abs(final_metrics["r100_amax"] - float(target_radius)) / float(target_radius)
    datum_gap = float(final_metrics["datum_origin_gap"])
    final_deco_label = audit_decorations(chosen_code)

    pass_deco = final_deco_label == "no_evidence"
    pass_r100 = r100_err < 0.015
    pass_datum = datum_gap <= 0.02
    pass_scale_fidelity = chosen_errs[0] <= 0.01 and chosen_errs[1] <= 0.01 and chosen_errs[2] <= 0.01
    overall_ok = (
        chosen_res.valid
        and style_ok
        and pass_deco
        and pass_r100
        and pass_datum
    )

    report: dict[str, Any] = {
        "ok": overall_ok,
        "stage": "done",
        "style_ok": style_ok,
        "style_issues": style_issues,
        "precision": chosen_prec,
        "scale_factor": float(scale_factor),
        "raw_r100_amax": raw_r100,
        "r100_amax": float(final_metrics["r100_amax"]),
        "r100_rel_err": float(r100_err),
        "r_bbox_l2": float(final_metrics["r_bbox_l2"]),
        "datum_origin_gap": datum_gap,
        "scale_vol_err": float(chosen_errs[0]),
        "scale_area_err": float(chosen_errs[1]),
        "scale_bbox_err": float(chosen_errs[2]),
        "decoration_label": final_deco_label,
        "pass_deco": pass_deco,
        "pass_r100": pass_r100,
        "pass_datum": pass_datum,
        "pass_scale_fidelity": pass_scale_fidelity,
        "n_linear_params": len(linear_param_names),
        "n_scaled_params": len(chosen_scaled_names),
        "missing_or_nonconst_params": chosen_missing,
        "bbox_dims": [final_metrics["dx"], final_metrics["dy"], final_metrics["dz"]],
        "faces": chosen_res.faces,
        "edges": chosen_res.edges,
        "vol": float(chosen_res.vol),
        "area": float(chosen_res.area),
        "surf_hist": chosen_res.surf_hist,
    }
    return chosen_code, chosen_res, report


def list_generator_files(directory: Path | None = None) -> list[Path]:
    """List accepted monolithic generator files `mXX_*.py` in sorted order."""
    base = Path(directory) if directory is not None else MONOLITHIC_DIR
    return sorted(p for p in base.glob("m[0-9][0-9]_*.py") if p.is_file())


def load_generator_module(path: Path) -> ModuleType:
    """Dynamically load a generator module from file path."""
    mod_name = f"_mono_gen_{path.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "GEN_META") or not hasattr(mod, "sample_part"):
        raise AttributeError(f"{path} missing required GEN_META or sample_part")
    return mod


def load_accepted_generators(directory: Path | None = None) -> list[dict[str, Any]]:
    """Load all accepted monolithic generator modules from disk."""
    items: list[dict[str, Any]] = []
    for path in list_generator_files(directory):
        mod = load_generator_module(path)
        items.append({
            "path": str(path),
            "stem": path.stem,
            "meta": dict(mod.GEN_META),
            "sample_part": mod.sample_part,
        })
    return items


def sample_normalized_variant(
    gen_entry: dict[str, Any],
    seed: int,
    target_radius: float = 100.0,
    timeout: float = 20.0,
) -> tuple[str, ExecResult, dict[str, Any]]:
    """Convenience helper to sample one r100-normalized variant from a loaded generator."""
    rng = random.Random(seed)
    code, linear_params = gen_entry["sample_part"](rng)
    return normalize_monolithic_to_r100_and_round(
        code, linear_params, target_radius=target_radius, timeout=timeout
    )
