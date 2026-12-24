"""Multi-sample anti-shortcut-collapse oracle for StructGram-CAD grammars."""
from __future__ import annotations

import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FuturesTimeoutError
import hashlib
import importlib.util
import math
import multiprocessing as mp
from pathlib import Path
import random
import statistics
import sys
import tempfile
import traceback
from types import ModuleType
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.monolithic.registry import (
    normalize_monolithic_to_r100_and_round,
    validate_cadquery_style,
)
from compobrep.descriptors import (
    _KEPT_NAMES,
    compute_oh48_max_iou_matrix,
    extract_brep_descriptors,
    extract_code_descriptors,
    voxelize_32,
)
from compobrep.witness import (
    audit_cadquery_noop,
    audit_decorations,
    exec_cadquery_isolated,
    step_roundtrip_check,
    test_parametric_editability,
)

# Extra math/cadquery names preserved when canonicalizing modeling statements
_EXTRA_KEPT = frozenset({
    "abs", "min", "max", "sum", "len", "range", "round", "int", "float", "enumerate", "zip",
    "True", "False", "None",
})
_CANON_KEPT = _KEPT_NAMES | _EXTRA_KEPT


class _StmtCanonicalizer(ast.NodeTransformer):
    """Canonicalize user identifiers and numeric literals inside AST statements."""

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.name = "FN"
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.name = "FN"
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = "ARG"
        node.annotation = None
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id not in _CANON_KEPT:
            node.id = "VAR"
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, (int, float, complex)) and not isinstance(node.value, bool):
            return ast.copy_location(ast.Constant(value="__NUM__"), node)
        return node

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        if isinstance(node.op, (ast.USub, ast.UAdd)) and isinstance(node.operand, ast.Constant):
            val = node.operand.value
            if isinstance(val, (int, float, complex)) and not isinstance(val, bool):
                return ast.copy_location(ast.Constant(value="__NUM__"), node)
        return self.generic_visit(node)


def _is_simple_numeric_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return True
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.USub, ast.UAdd))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        return True
    return False


def _extract_numeric_val(node: ast.AST) -> float | None:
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


def extract_canonical_modeling_stmts(code: str) -> list[str]:
    """Parse AST, strip imports & top-level simple numeric constants, and canonicalize modeling statements."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    canon = _StmtCanonicalizer()
    stmts: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and _is_simple_numeric_literal(node.value)
        ):
            continue
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.value is not None
            and _is_simple_numeric_literal(node.value)
        ):
            continue
        cloned = ast.fix_missing_locations(canon.visit(ast.parse(ast.unparse(node)).body[0]))
        stmts.append(ast.dump(cloned, include_attributes=False))
    return stmts


def _canonical_ast_hash_of_code(code: str) -> str:
    cd = extract_code_descriptors(code)
    h = cd.get("canonical_ast_hash")
    if h:
        return str(h)
    stmts = extract_canonical_modeling_stmts(code)
    return hashlib.sha1("\n".join(stmts).encode("utf-8")).hexdigest()[:16]


def _lcp_len(a: list[str], b: list[str]) -> int:
    lim = min(len(a), len(b))
    i = 0
    while i < lim and a[i] == b[i]:
        i += 1
    return i


def compute_prefix_shortcut_metrics(codes: list[str]) -> dict[str, Any]:
    """Compute whole-AST uniqueness, mean pairwise LCP fraction, and statement 3-gram uniqueness."""
    n = len(codes)
    if n == 0:
        return {
            "n_codes": 0,
            "uniq_ast_hashes": 0,
            "uniq_ast_ratio": 0.0,
            "mean_pairwise_lcp_frac": 1.0,
            "max_pairwise_lcp_frac": 1.0,
            "stmt_3gram_uniq_ratio": 0.0,
            "total_3grams": 0,
            "uniq_3grams": 0,
        }

    hashes = [_canonical_ast_hash_of_code(c) for c in codes]
    uniq_ast = len(set(hashes))
    stmt_lists = [extract_canonical_modeling_stmts(c) for c in codes]

    if n < 2:
        lcp_mean = 0.0
        lcp_max = 0.0
    else:
        pair_fracs: list[float] = []
        for i in range(n):
            si = stmt_lists[i]
            for j in range(i + 1, n):
                sj = stmt_lists[j]
                denom = max(1, min(len(si), len(sj)))
                pair_fracs.append(_lcp_len(si, sj) / denom)
        lcp_mean = float(sum(pair_fracs) / len(pair_fracs))
        lcp_max = float(max(pair_fracs))

    all_3grams: list[tuple[str, str, str]] = []
    for stmts in stmt_lists:
        if len(stmts) >= 3:
            for k in range(len(stmts) - 2):
                all_3grams.append((stmts[k], stmts[k + 1], stmts[k + 2]))
    total_3g = len(all_3grams)
    uniq_3g = len(set(all_3grams))
    ratio_3g = float(uniq_3g / total_3g) if total_3g > 0 else 0.0

    return {
        "n_codes": n,
        "uniq_ast_hashes": int(uniq_ast),
        "uniq_ast_ratio": round(float(uniq_ast / n), 4),
        "mean_pairwise_lcp_frac": round(lcp_mean, 4),
        "max_pairwise_lcp_frac": round(lcp_max, 4),
        "stmt_3gram_uniq_ratio": round(ratio_3g, 4),
        "total_3grams": int(total_3g),
        "uniq_3grams": int(uniq_3g),
    }


def _extract_literal_vec3(node: ast.AST) -> tuple[float, float, float] | None:
    if isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) == 3:
        vals = [_extract_numeric_val(e) for e in node.elts]
        if all(v is not None for v in vals):
            return (float(vals[0]), float(vals[1]), float(vals[2]))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "Vector"
        and len(node.args) == 3
    ):
        vals = [_extract_numeric_val(a) for a in node.args]
        if all(v is not None for v in vals):
            return (float(vals[0]), float(vals[1]), float(vals[2]))
    return None


def _is_axis_aligned(vec: tuple[float, float, float], tol: float = 1e-3) -> bool:
    norm = math.sqrt(vec[0] ** 2 + vec[1] ** 2 + vec[2] ** 2)
    if norm < 1e-9:
        return False
    u = (abs(vec[0]) / norm, abs(vec[1]) / norm, abs(vec[2]) / norm)
    return max(u) >= (1.0 - tol)


def has_cardinal_plane_boilerplate(code: str) -> bool:
    """Flag literal axis-aligned `cq.Plane(... xDir=(1,0,0), normal=(0,0,1))` boilerplate."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        is_plane_call = (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "Plane")
            or (isinstance(node.func, ast.Name) and node.func.id == "Plane")
        )
        if not is_plane_call:
            continue

        # cq.Plane(origin=(0,0,0), xDir=None, normal=(0,0,1))
        kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
        normal_node = kw.get("normal")
        xdir_node = kw.get("xDir")
        if normal_node is None and len(node.args) >= 3:
            normal_node = node.args[2]
        if xdir_node is None and len(node.args) >= 2:
            xdir_node = node.args[1]

        if normal_node is None:
            continue
        nvec = _extract_literal_vec3(normal_node)
        if nvec is None or not _is_axis_aligned(nvec):
            continue
        if xdir_node is None or (isinstance(xdir_node, ast.Constant) and xdir_node.value is None):
            return True
        xvec = _extract_literal_vec3(xdir_node)
        if xvec is not None and _is_axis_aligned(xvec):
            return True
    return False


def find_unused_top_level_params(code: str) -> list[str]:
    """Return top-level simple parameter names that are assigned and never read anywhere else."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    assigned: list[str] = []
    assigned_nodes: set[int] = set()
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id != "result"
        ):
            name = stmt.targets[0].id
            if not name.startswith("_"):
                assigned.append(name)
                assigned_nodes.add(id(stmt.targets[0]))
    loads: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            loads.add(node.id)
    seen: set[str] = set()
    unused: list[str] = []
    for name in assigned:
        if name not in seen and name not in loads:
            unused.append(name)
            seen.add(name)
    return unused


def find_unused_linear_params(code: str, linear_params: list[str]) -> list[str]:
    """Return declared linear_params that are missing from top-level constants or never read."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return list(linear_params)
    top_consts: set[str] = set()
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and _is_simple_numeric_literal(stmt.value)
        ):
            top_consts.add(stmt.targets[0].id)
    loads: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            loads.add(node.id)
    return [p for p in dict.fromkeys(linear_params) if p not in top_consts or p not in loads]


def load_grammar_module(module_path_or_source: str | Path) -> tuple[ModuleType, Path | None]:
    """Load a grammar module from a file path or Python source string into an isolated namespace."""
    tmp_path: Path | None = None
    if isinstance(module_path_or_source, Path) or (
        isinstance(module_path_or_source, str)
        and "\n" not in module_path_or_source
        and Path(module_path_or_source).is_file()
    ):
        mod_path = Path(module_path_or_source).resolve()
    else:
        source = str(module_path_or_source)
        fd = tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", prefix="structgram_mod_", delete=False, encoding="utf-8"
        )
        fd.write(source)
        fd.close()
        mod_path = Path(fd.name)
        tmp_path = mod_path

    tag = hashlib.sha1(f"{mod_path}:{mod_path.stat().st_mtime_ns}".encode()).hexdigest()[:12]
    mod_name = f"_structgram_loaded_{tag}"
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise

    if not hasattr(mod, "GRAMMAR_META") or not isinstance(mod.GRAMMAR_META, dict):
        raise AttributeError("Grammar module missing required dict `GRAMMAR_META`")
    if not hasattr(mod, "sample_variant") or not callable(mod.sample_variant):
        raise AttributeError("Grammar module missing required callable `sample_variant(rng)`")
    return mod, tmp_path


def _canonical_branch_key(meta: Any) -> str:
    if isinstance(meta, dict) and "branch_config" in meta:
        bc = meta["branch_config"]
        if isinstance(bc, dict):
            return repr(tuple(sorted((str(k), repr(v)) for k, v in bc.items())))
        if isinstance(bc, (list, tuple)):
            return repr(tuple(str(x) for x in bc))
        return repr(bc)
    if isinstance(meta, dict):
        return repr(tuple(sorted((str(k), repr(v)) for k, v in meta.items())))
    return repr(meta)


def _worker_eval_seed(args: tuple[str, int, float, bool]) -> dict[str, Any]:
    mod_path_str, seed, timeout_s, need_voxel = args
    try:
        mod, _ = load_grammar_module(Path(mod_path_str))
        rng = random.Random(seed)
        sampled = mod.sample_variant(rng)
        if not isinstance(sampled, (tuple, list)) or len(sampled) != 3:
            return {"seed": seed, "valid": False, "stage": "sample_variant", "error": "must_return_3_tuple"}
        code, linear_params, branch_meta = sampled
        if not isinstance(code, str) or not code.strip():
            return {"seed": seed, "valid": False, "stage": "sample_variant", "error": "empty_code"}
        if not isinstance(linear_params, (list, tuple)) or not all(isinstance(p, str) for p in linear_params):
            return {"seed": seed, "valid": False, "stage": "sample_variant", "error": "bad_linear_params"}
        linear_params = list(linear_params)
        branch_key = _canonical_branch_key(branch_meta)
    except Exception as exc:
        return {
            "seed": seed,
            "valid": False,
            "stage": "sample_variant_exc",
            "error": f"{type(exc).__name__}: {exc}",
        }

    style_ok, style_issues = validate_cadquery_style(code)
    cardinal_bp = has_cardinal_plane_boilerplate(code)
    unused_top = find_unused_top_level_params(code)
    unused_lin = find_unused_linear_params(code, linear_params)
    deco_raw = audit_decorations(code)

    if not style_ok:
        return {
            "seed": seed,
            "valid": False,
            "stage": "style_check",
            "error": ",".join(style_issues),
            "style_ok": False,
            "style_issues": style_issues,
            "cardinal_boilerplate": cardinal_bp,
            "unused_top_params": unused_top,
            "unused_linear_params": unused_lin,
            "deco_label": deco_raw,
            "branch_key": branch_key,
            "branch_meta": branch_meta if isinstance(branch_meta, dict) else {"raw": str(branch_meta)},
            "code": code,
            "linear_params": linear_params,
        }

    norm_code, norm_res, norm_rep = normalize_monolithic_to_r100_and_round(
        code, linear_params, target_radius=100.0, timeout=timeout_s
    )
    if not norm_res.valid or norm_res.shape is None:
        return {
            "seed": seed,
            "valid": False,
            "stage": norm_rep.get("stage", "norm_exec"),
            "error": norm_rep.get("error") or norm_res.error,
            "style_ok": bool(norm_rep.get("style_ok", True)),
            "style_issues": norm_rep.get("style_issues", []),
            "cardinal_boilerplate": has_cardinal_plane_boilerplate(norm_code),
            "unused_top_params": find_unused_top_level_params(norm_code),
            "unused_linear_params": find_unused_linear_params(norm_code, linear_params),
            "deco_label": norm_rep.get("decoration_label", deco_raw),
            "branch_key": branch_key,
            "branch_meta": branch_meta if isinstance(branch_meta, dict) else {"raw": str(branch_meta)},
            "code": code,
            "linear_params": linear_params,
        }

    geo_desc = extract_brep_descriptors(norm_res.shape)
    code_desc = extract_code_descriptors(norm_code)
    packed_vox = None
    if need_voxel:
        grid = voxelize_32(norm_res.shape, seed=0)
        if grid is not None:
            packed_vox = np.packbits(grid.reshape(-1)).astype(np.uint8)

    scale_err = max(
        float(norm_rep.get("scale_vol_err", 1.0)),
        float(norm_rep.get("scale_area_err", 1.0)),
        float(norm_rep.get("scale_bbox_err", 1.0)),
    )
    return {
        "seed": seed,
        "valid": True,
        "stage": "ok",
        "error": None,
        "code": norm_code,
        "linear_params": linear_params,
        "branch_key": branch_key,
        "branch_meta": branch_meta if isinstance(branch_meta, dict) else {"raw": str(branch_meta)},
        "style_ok": bool(norm_rep.get("style_ok", True)),
        "style_issues": norm_rep.get("style_issues", []),
        "cardinal_boilerplate": has_cardinal_plane_boilerplate(norm_code),
        "unused_top_params": find_unused_top_level_params(norm_code),
        "unused_linear_params": find_unused_linear_params(norm_code, linear_params),
        "deco_label": str(norm_rep.get("decoration_label", "unknown")),
        "r100_rel_err": float(norm_rep.get("r100_rel_err", 1.0)),
        "datum_gap": float(norm_rep.get("datum_origin_gap", 1.0)),
        "scale_err": scale_err,
        "precision": norm_rep.get("precision"),
        "norm_ok": bool(norm_rep.get("ok", False)),
        "geo": geo_desc,
        "code_desc": code_desc,
        "packed_vox": packed_vox,
    }


def _worker_step_rt(args: tuple[str, float]) -> dict[str, Any]:
    code, timeout_s = args
    res = exec_cadquery_isolated(code, timeout=timeout_s, keep_shape=True)
    if not res.valid or res.shape is None:
        return {"ok": False, "error": f"exec_fail:{res.error}", "vol_err": 1.0, "area_err": 1.0}
    try:
        return step_roundtrip_check(res.shape)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}:{exc}", "vol_err": 1.0, "area_err": 1.0}


def _worker_edit(args: tuple[str, list[str], int, float, float]) -> dict[str, Any]:
    code, linear_params, n_probes, delta, timeout_s = args
    try:
        return test_parametric_editability(
            code, linear_params, n_probes=n_probes, delta=delta, timeout=timeout_s
        )
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}:{exc}",
            "dead_param_rate": 1.0,
            "active_edit_rate": 0.0,
            "n_probed": 0,
            "n_passed": 0,
            "probes": [],
        }


def _worker_noop(args: tuple[str, float]) -> dict[str, Any]:
    code, timeout_s = args
    try:
        return audit_cadquery_noop(code, timeout=timeout_s, sandbox=True)
    except Exception as exc:
        return {
            "status": f"exception:{type(exc).__name__}",
            "verdict": "error",
            "weighted_ineffective": None,
            "pass_official": False,
            "pass_strict": False,
            "n_operations": 0,
            "findings": [str(exc)[:240]],
        }


def _pick_diverse_samples(valid_items: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    if len(valid_items) <= k:
        return list(valid_items)
    picked: list[dict[str, Any]] = []
    seen_branches: set[str] = set()
    # First pass: distinct branches spread across the list
    step = max(1, len(valid_items) // k)
    order = list(range(0, len(valid_items), step)) + list(range(len(valid_items)))
    seen_idx: set[int] = set()
    for idx in order:
        if idx in seen_idx or idx >= len(valid_items):
            continue
        seen_idx.add(idx)
        item = valid_items[idx]
        if item["branch_key"] not in seen_branches:
            picked.append(item)
            seen_branches.add(item["branch_key"])
            if len(picked) == k:
                return picked
    for item in valid_items:
        if item not in picked:
            picked.append(item)
            if len(picked) == k:
                break
    return picked


def _check_hard_tier_profile(tier: str, valid_items: list[dict[str, Any]]) -> tuple[bool, float, str]:
    n = len(valid_items)
    if n == 0:
        return False, 0.0, "no_valid_samples"

    def _hit(it: dict[str, Any]) -> bool:
        g = it["geo"]
        ops = it["code_desc"].get("ops", {}) or {}
        h_dir = float(g.get("h_dir", 0.0))
        oblique = float(g.get("oblique_area", 0.0))
        ff_faces = int(g.get("ff_faces", 0))
        ff_edge = float(g.get("ff_edge", 0.0))
        torus_faces = int(g.get("torus_faces", 0))
        n_dirs = int(g.get("n_dirs", 0))
        n_stypes = int(g.get("n_stypes", 0))
        solid_fill = float(g.get("solid_fill", 1.0))
        n_ax = int(it["code_desc"].get("n_ax", 0))
        n_bools = int(it["code_desc"].get("n_bools", 0))
        if tier == "01_oblique_multi_axis":
            return h_dir >= 2.10 and oblique >= 0.14
        if tier == "02_freeform_loft_spline":
            return ("loft" in ops or "spline" in ops) and ff_faces >= 4 and h_dir >= 2.00
        if tier == "03_sweep_torus_manifold":
            return ("sweep" in ops) and (torus_faces >= 4 or ff_edge >= 0.20) and h_dir >= 1.95
        if tier == "04_revolve_spoked_hub":
            return (
                "revolve" in ops
                and (any(k in ops for k in ("intersect", "spline", "loft", "sweep")) or n_dirs >= 10)
                and h_dir >= 2.05
            )
        if tier == "05_shell_cavity_housing":
            return ("shell" in ops and h_dir >= 1.75) or (solid_fill <= 0.36 and n_ax >= 3)
        if tier == "06_multiview_sculpt":
            return ("intersect" in ops) and ff_faces >= 3 and ff_edge >= 0.20 and h_dir >= 2.05
        if tier == "07_prismatic_3axis_mech":
            return n_ax >= 3 and n_bools >= 8 and h_dir >= 2.05
        if tier == "08_hybrid_rare_ops":
            return n_stypes >= 4 and any(k in ops for k in ("ellipse", "offset2D", "twistExtrude", "split")) and h_dir >= 2.05
        return True

    hits = sum(1 for it in valid_items if _hit(it))
    rate = hits / n
    floor = 0.40 if tier == "01_oblique_multi_axis" else 0.50
    desc = {
        "01_oblique_multi_axis": "h_dir>=2.10 & oblique_area>=0.14 (>=40%)",
        "02_freeform_loft_spline": "loft/spline & ff_faces>=4 & h_dir>=2.00 (>=50%)",
        "03_sweep_torus_manifold": "sweep & (torus_faces>=4|ff_edge>=0.20) & h_dir>=1.95 (>=50%)",
        "04_revolve_spoked_hub": "revolve & (intersect|spline|loft|sweep|n_dirs>=10) & h_dir>=2.05 (>=50%)",
        "05_shell_cavity_housing": "(shell & h_dir>=1.75) | (solid_fill<=0.36 & n_ax>=3) (>=50%)",
        "06_multiview_sculpt": "intersect & ff_faces>=3 & ff_edge>=0.20 & h_dir>=2.05 (>=50%)",
        "07_prismatic_3axis_mech": "n_ax>=3 & n_bools>=8 & h_dir>=2.05 (>=50%)",
        "08_hybrid_rare_ops": "n_stypes>=4 & (ellipse|offset2D|twistExtrude|split) & h_dir>=2.05 (>=50%)",
    }.get(tier, f"tier={tier}")
    return rate >= floor, round(rate, 4), desc


def _build_feedback(report: dict[str, Any]) -> str:
    if report["passed"]:
        return "ALL 5 ORACLE GATES PASSED."
    lines: list[str] = [f"FAILED GATES: {', '.join(report['failed_gates'])}"]
    g1 = report.get("gate1_validity", {})
    if "gate1_validity" in report["failed_gates"]:
        lines.append(
            f"[Gate 1] valid={g1.get('valid_count')}/{g1.get('m')} (need >= {g1.get('min_valid')}), "
            f"max_r100_rel_err={g1.get('max_r100_rel_err')} (<0.012), "
            f"max_datum_gap={g1.get('max_datum_gap')} (<=0.015), "
            f"max_scale_err={g1.get('max_scale_err')} (<0.01), "
            f"step_rt={g1.get('step_rt_pass')}/{g1.get('step_rt_total')}"
        )
        for err in g1.get("sample_errors", [])[:6]:
            lines.append(f"  - seed {err['seed']} [{err['stage']}]: {err['error']}")

    g2 = report.get("gate2_hygiene_editability", {})
    if "gate2_hygiene_editability" in report["failed_gates"]:
        lines.append(
            f"[Gate 2] style_fail={g2.get('style_fail_count')}, "
            f"deco_fail={g2.get('deco_fail_count')}, "
            f"cardinal_plane_bp={g2.get('cardinal_boilerplate_count')}, "
            f"unused_top={g2.get('unused_top_count')}, unused_lin={g2.get('unused_linear_count')}, "
            f"dead_param_rate={g2.get('dead_param_rate')} (<=0.17), "
            f"active_edit_rate={g2.get('active_edit_rate')} (>=0.80)"
        )
        if g2.get("style_issues_sample"):
            lines.append(f"  - style_issues: {g2['style_issues_sample'][:5]}")
        if g2.get("unused_params_sample"):
            lines.append(f"  - unused_params: {g2['unused_params_sample'][:8]}")
        if g2.get("dead_or_failed_probes"):
            for p in g2["dead_or_failed_probes"][:6]:
                lines.append(f"  - edit probe seed {p.get('seed')} param `{p.get('param')}`: {p.get('reason')}")
        if g2.get("cardinal_boilerplate_count", 0) > 0:
            lines.append("  - Remove literal axis-aligned cq.Plane(origin=..., xDir=(1,0,0), normal=(0,0,1)). Use cq.Workplane('XY'/'XZ'/'YZ', origin=...) or .faces(...).workplane().")

    g3 = report.get("gate3_noop", {})
    if "gate3_noop" in report["failed_gates"]:
        lines.append(
            f"[Gate 3] noop pass={g3.get('pass_count')}/{g3.get('total')} (need 3/3), "
            f"mean_weighted_ineffective={g3.get('mean_weighted_ineffective')} (<=0.5)"
        )
        for nr in g3.get("runs", []):
            if not nr.get("pass_official") or (nr.get("weighted_ineffective") or 0.0) > 0.5:
                lines.append(
                    f"  - seed {nr.get('seed')}: status={nr.get('status')}, "
                    f"weighted_ineff={nr.get('weighted_ineffective')}, findings={nr.get('findings', [])[:5]}"
                )

    g4 = report.get("gate4_diversity", {})
    if "gate4_diversity" in report["failed_gates"]:
        lines.append(
            f"[Gate 4] uniq_ast_ratio={g4.get('uniq_ast_ratio')} (>=0.75), "
            f"uniq_branches={g4.get('uniq_branches')} (>={g4.get('min_branches')}), "
            f"mean_pairwise_lcp_frac={g4.get('mean_pairwise_lcp_frac')} (<=0.50), "
            f"intra_nn_iou32_med={g4.get('intra_nn_iou32_med')} (<={g4.get('max_nn_iou32')}), "
            f"intra_near_dup_90_rate={g4.get('intra_near_dup_90_rate')} (<=0.15)"
        )
        if (g4.get("mean_pairwise_lcp_frac") or 0.0) > 0.50:
            lines.append("  - LCP is too high! Move structural branching to the FIRST modeling statements (vary Layer 1 base profile/body topology directly, NOT just a fixed body with trailing optional features).")
        if (g4.get("intra_nn_iou32_med") or 0.0) > (g4.get("max_nn_iou32") or 0.78):
            lines.append("  - Shapes are too geometrically similar! Widen aspect/proportion variations AND make base topologies visibly distinct in 3D silhouette.")

    g5 = report.get("gate5_target_profile", {})
    if "gate5_target_profile" in report["failed_gates"]:
        lines.append(f"[Gate 5] failed checks: {g5.get('failures', [])}")
        lines.append(
            f"  - observed: median_faces={g5.get('median_faces')}, thin_rate={g5.get('thin_rate')}, "
            f"median_h_dir={g5.get('median_h_dir')}, median_oblique_area={g5.get('median_oblique_area')}, "
            f"tier_hit_rate={g5.get('tier_hit_rate')} ({g5.get('tier_rule')})"
        )
    return "\n".join(lines)


def verify_grammar(
    module_path_or_source: str | Path,
    m: int = 16,
    target_spec: dict[str, Any] | None = None,
    run_noop: bool = True,
    run_edit: bool = True,
    max_workers: int = 8,
    sample_timeout: float = 15.0,
) -> dict[str, Any]:
    """Run all 5 StructGram-CAD oracle gates across m deterministic seeds."""
    spec = dict(target_spec or {})
    tmp_path: Path | None = None
    try:
        mod, tmp_path = load_grammar_module(module_path_or_source)
        grammar_meta = dict(mod.GRAMMAR_META)
        mod_path = tmp_path if tmp_path is not None else Path(module_path_or_source).resolve()
    except Exception as exc:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        tb = traceback.format_exc(limit=4)
        rep = {
            "passed": False,
            "failed_gates": ["module_load"],
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": tb,
        }
        rep["feedback_for_agent"] = f"FAILED TO LOAD GRAMMAR MODULE:\n{rep['error']}\n{tb}"
        return rep

    regime = str(spec.get("regime") or grammar_meta.get("regime") or "natural")
    target_aspect = spec.get("target_aspect") or grammar_meta.get("target_aspect")
    target_tier = spec.get("target_tier") or grammar_meta.get("target_tier")

    ctx = mp.get_context("fork")
    n_workers = max(1, min(max_workers, 24, m))
    per_seed_results: list[dict[str, Any]] = []

    try:
        tasks = [(str(mod_path), seed, sample_timeout, True) for seed in range(m)]
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            futs = {ex.submit(_worker_eval_seed, t): t[1] for t in tasks}
            for fut, seed in futs.items():
                try:
                    per_seed_results.append(fut.result(timeout=sample_timeout * 3.5 + 15.0))
                except FuturesTimeoutError:
                    per_seed_results.append({
                        "seed": seed, "valid": False, "stage": "pool_timeout", "error": "worker_timeout"
                    })
                except Exception as exc:
                    per_seed_results.append({
                        "seed": seed, "valid": False, "stage": "pool_exc", "error": f"{type(exc).__name__}: {exc}"
                    })
        per_seed_results.sort(key=lambda x: x["seed"])

        valid_items = [r for r in per_seed_results if r.get("valid")]
        valid_count = len(valid_items)
        min_valid = max(1, m - 1) if m >= 2 else 1

        # ---------- Gate 1: Validity + r100 + datum + scale + STEP roundtrip ----------
        max_r100_err = max((r["r100_rel_err"] for r in valid_items), default=1.0)
        max_datum_gap = max((r["datum_gap"] for r in valid_items), default=1.0)
        max_scale_err = max((r["scale_err"] for r in valid_items), default=1.0)

        rt_picked = _pick_diverse_samples(valid_items, min(2, valid_count))
        rt_results: list[dict[str, Any]] = []
        if rt_picked:
            with ProcessPoolExecutor(max_workers=min(2, len(rt_picked)), mp_context=ctx) as ex:
                rt_futs = [(it["seed"], ex.submit(_worker_step_rt, (it["code"], sample_timeout))) for it in rt_picked]
                for seed, fut in rt_futs:
                    try:
                        out = fut.result(timeout=sample_timeout + 15.0)
                    except Exception as exc:
                        out = {"ok": False, "error": f"{type(exc).__name__}:{exc}", "vol_err": 1.0, "area_err": 1.0}
                    out["seed"] = seed
                    rt_results.append(out)
        rt_pass = sum(1 for r in rt_results if r.get("ok") and float(r.get("vol_err", 1.0)) < 1e-3)
        rt_total = len(rt_results)

        g1_ok = (
            valid_count >= min_valid
            and max_r100_err < 0.012
            and max_datum_gap <= 0.015
            and max_scale_err < 0.01
            and rt_total == min(2, max(1, valid_count))
            and rt_pass == rt_total
        )
        gate1 = {
            "passed": bool(g1_ok),
            "m": m,
            "min_valid": min_valid,
            "valid_count": valid_count,
            "max_r100_rel_err": round(float(max_r100_err), 5),
            "max_datum_gap": round(float(max_datum_gap), 5),
            "max_scale_err": round(float(max_scale_err), 5),
            "step_rt_pass": rt_pass,
            "step_rt_total": rt_total,
            "step_rt_runs": rt_results,
            "sample_errors": [
                {"seed": r["seed"], "stage": r.get("stage"), "error": r.get("error")}
                for r in per_seed_results if not r.get("valid")
            ],
        }

        # ---------- Gate 2: Hygiene + active parametric editability ----------
        style_fail_count = sum(1 for r in valid_items if not r.get("style_ok", False))
        deco_fail_count = sum(1 for r in valid_items if r.get("deco_label") != "no_evidence")
        cardinal_bp_count = sum(1 for r in valid_items if r.get("cardinal_boilerplate", False))
        unused_top_count = sum(1 for r in valid_items if r.get("unused_top_params"))
        unused_lin_count = sum(1 for r in valid_items if r.get("unused_linear_params"))

        style_issues_sample: list[str] = []
        unused_params_sample: list[str] = []
        for r in valid_items:
            if r.get("style_issues"):
                style_issues_sample.extend(r["style_issues"])
            for p in r.get("unused_top_params", []):
                unused_params_sample.append(f"unused_top:{p}(seed {r['seed']})")
            for p in r.get("unused_linear_params", []):
                unused_params_sample.append(f"unused_lin:{p}(seed {r['seed']})")

        edit_runs: list[dict[str, Any]] = []
        total_probed = 0
        total_active = 0
        total_dead = 0
        dead_or_failed_probes: list[dict[str, Any]] = []
        if run_edit and valid_items:
            edit_picked = _pick_diverse_samples(valid_items, min(2, valid_count))
            with ProcessPoolExecutor(max_workers=min(2, len(edit_picked)), mp_context=ctx) as ex:
                efuts = [
                    (it["seed"], ex.submit(_worker_edit, (it["code"], it["linear_params"], 3, 0.08, sample_timeout)))
                    for it in edit_picked
                ]
                for seed, fut in efuts:
                    try:
                        out = fut.result(timeout=sample_timeout * 7.0 + 15.0)
                    except Exception as exc:
                        out = {
                            "ok": False, "error": f"{type(exc).__name__}:{exc}",
                            "dead_param_rate": 1.0, "active_edit_rate": 0.0,
                            "n_probed": 3, "n_passed": 0, "probes": [],
                        }
                    out["seed"] = seed
                    edit_runs.append(out)
                    np_ = int(out.get("n_probed", 0))
                    na_ = int(out.get("n_passed", 0))
                    total_probed += np_
                    total_active += na_
                    for pr in out.get("probes", []):
                        if pr.get("dead"):
                            total_dead += 1
                        if not pr.get("ok"):
                            dead_or_failed_probes.append({"seed": seed, **pr})
            dead_param_rate = float(total_dead / max(total_probed, 1)) if total_probed else 1.0
            active_edit_rate = float(total_active / max(total_probed, 1)) if total_probed else 0.0
            edit_ok = total_probed > 0 and dead_param_rate <= 0.17 and active_edit_rate >= 0.80
        else:
            dead_param_rate = 0.0 if not run_edit else 1.0
            active_edit_rate = 1.0 if not run_edit else 0.0
            edit_ok = not run_edit

        g2_ok = (
            valid_count > 0
            and style_fail_count == 0
            and deco_fail_count == 0
            and cardinal_bp_count == 0
            and unused_top_count == 0
            and unused_lin_count == 0
            and edit_ok
        )
        gate2 = {
            "passed": bool(g2_ok),
            "style_fail_count": style_fail_count,
            "deco_fail_count": deco_fail_count,
            "cardinal_boilerplate_count": cardinal_bp_count,
            "unused_top_count": unused_top_count,
            "unused_linear_count": unused_lin_count,
            "style_issues_sample": list(dict.fromkeys(style_issues_sample))[:10],
            "unused_params_sample": list(dict.fromkeys(unused_params_sample))[:12],
            "edit_checked": bool(run_edit),
            "n_probed": total_probed,
            "n_active": total_active,
            "n_dead": total_dead,
            "dead_param_rate": round(dead_param_rate, 4),
            "active_edit_rate": round(active_edit_rate, 4),
            "dead_or_failed_probes": dead_or_failed_probes[:10],
            "edit_runs": edit_runs,
        }

        # ---------- Gate 3: Official bwrap sandbox cadquery-noop ----------
        noop_runs: list[dict[str, Any]] = []
        if run_noop and valid_items:
            noop_picked = _pick_diverse_samples(valid_items, min(3, valid_count))
            with ProcessPoolExecutor(max_workers=min(3, len(noop_picked)), mp_context=ctx) as ex:
                nfuts = [(it["seed"], ex.submit(_worker_noop, (it["code"], 45.0))) for it in noop_picked]
                for seed, fut in nfuts:
                    try:
                        out = fut.result(timeout=70.0)
                    except Exception as exc:
                        out = {
                            "status": f"exception:{type(exc).__name__}",
                            "verdict": "error",
                            "weighted_ineffective": None,
                            "pass_official": False,
                            "pass_strict": False,
                            "n_operations": 0,
                            "findings": [str(exc)[:240]],
                        }
                    out["seed"] = seed
                    noop_runs.append(out)
            noop_pass = sum(1 for r in noop_runs if r.get("pass_official"))
            ineff_vals = [
                float(r["weighted_ineffective"])
                for r in noop_runs
                if r.get("weighted_ineffective") is not None and math.isfinite(float(r["weighted_ineffective"]))
            ]
            mean_ineff = float(sum(ineff_vals) / len(ineff_vals)) if len(ineff_vals) == len(noop_runs) and noop_runs else float("inf")
            g3_ok = len(noop_runs) == min(3, max(1, valid_count)) and noop_pass == len(noop_runs) and mean_ineff <= 0.5
        else:
            noop_pass = 0
            mean_ineff = 0.0 if not run_noop else float("inf")
            g3_ok = not run_noop

        gate3 = {
            "passed": bool(g3_ok),
            "checked": bool(run_noop),
            "pass_count": noop_pass,
            "total": len(noop_runs),
            "mean_weighted_ineffective": round(mean_ineff, 4) if math.isfinite(mean_ineff) else None,
            "runs": noop_runs,
        }

        # ---------- Gate 4: Intra-grammar anti-shortcut-collapse ----------
        valid_codes = [r["code"] for r in valid_items]
        prefix_m = compute_prefix_shortcut_metrics(valid_codes)
        uniq_branches = len({r["branch_key"] for r in valid_items})
        min_branches = min(12, math.ceil(0.75 * m)) if m < 16 else 12

        vox_arr = [r["packed_vox"] for r in valid_items if r.get("packed_vox") is not None]
        if len(vox_arr) >= 2:
            stacked = np.stack(vox_arr, axis=0)
            iou_mat = compute_oh48_max_iou_matrix(stacked, stacked, chunk_a=16)
            np.fill_diagonal(iou_mat, -1.0)
            nn_ious = iou_mat.max(axis=1)
            nn_med = float(np.median(nn_ious))
            nn_p90 = float(np.quantile(nn_ious, 0.90))
            near_dup_90_rate = float(np.mean(nn_ious >= 0.90))
        else:
            nn_med = 1.0
            nn_p90 = 1.0
            near_dup_90_rate = 1.0

        max_nn_iou = 0.82 if regime == "public_concise" else 0.78
        g4_ok = (
            valid_count >= 2
            and prefix_m["uniq_ast_ratio"] >= 0.75
            and uniq_branches >= min_branches
            and prefix_m["mean_pairwise_lcp_frac"] <= 0.50
            and nn_med <= max_nn_iou
            and near_dup_90_rate <= 0.15
        )
        gate4 = {
            "passed": bool(g4_ok),
            **prefix_m,
            "uniq_branches": uniq_branches,
            "min_branches": min_branches,
            "n_voxelized": len(vox_arr),
            "intra_nn_iou32_med": round(nn_med, 4),
            "intra_nn_iou32_p90": round(nn_p90, 4),
            "max_nn_iou32": max_nn_iou,
            "intra_near_dup_90_rate": round(near_dup_90_rate, 4),
        }

        # ---------- Gate 5: Target regime / behavioral profile ----------
        faces_list = [int(r["geo"]["faces"]) for r in valid_items] if valid_items else []
        min_ext_list = [float(r["geo"]["min_ext"]) for r in valid_items] if valid_items else []
        h_dir_list = [float(r["geo"]["h_dir"]) for r in valid_items] if valid_items else []
        oblique_list = [float(r["geo"]["oblique_area"]) for r in valid_items] if valid_items else []
        stx_list = [int(r["code_desc"]["syntax_tokens"]) for r in valid_items] if valid_items else []

        med_faces = float(statistics.median(faces_list)) if faces_list else 0.0
        med_min_ext = float(statistics.median(min_ext_list)) if min_ext_list else 1.0
        thin_rate = float(sum(1 for x in min_ext_list if x < 0.15) / max(len(min_ext_list), 1))
        med_h_dir = float(statistics.median(h_dir_list)) if h_dir_list else 0.0
        med_oblique = float(statistics.median(oblique_list)) if oblique_list else 0.0
        med_stx = float(statistics.median(stx_list)) if stx_list else 0.0

        g5_failures: list[str] = []
        tier_hit_rate: float | None = None
        tier_rule: str | None = None

        if valid_count == 0:
            g5_failures.append("no_valid_samples")
        if regime == "public_concise":
            if not (4 <= med_faces <= 28):
                g5_failures.append(f"median_faces={med_faces:.1f}_not_in_[4,28]")
        if target_aspect == "thin":
            if thin_rate < 0.60:
                g5_failures.append(f"thin_rate={thin_rate:.3f}_lt_0.60")
        if regime == "hard_tier":
            if med_faces < 50:
                g5_failures.append(f"median_faces={med_faces:.1f}_lt_50")
            if target_tier:
                t_ok, t_rate, t_desc = _check_hard_tier_profile(str(target_tier), valid_items)
                tier_hit_rate = t_rate
                tier_rule = t_desc
                if not t_ok:
                    g5_failures.append(f"tier_{target_tier}_hit_rate={t_rate:.3f}_failed({t_desc})")

        gate5 = {
            "passed": len(g5_failures) == 0,
            "regime": regime,
            "target_aspect": target_aspect,
            "target_tier": target_tier,
            "median_faces": round(med_faces, 2),
            "median_min_ext": round(med_min_ext, 4),
            "thin_rate": round(thin_rate, 4),
            "median_h_dir": round(med_h_dir, 4),
            "median_oblique_area": round(med_oblique, 4),
            "median_syntax_tokens": round(med_stx, 1),
            "tier_hit_rate": tier_hit_rate,
            "tier_rule": tier_rule,
            "failures": g5_failures,
        }

        gates = [
            ("gate1_validity", gate1),
            ("gate2_hygiene_editability", gate2),
            ("gate3_noop", gate3),
            ("gate4_diversity", gate4),
            ("gate5_target_profile", gate5),
        ]
        failed_gates = [name for name, g in gates if not g["passed"]]

        # Collect brief op histogram across valid samples
        op_counts: Counter[str] = Counter()
        for r in valid_items:
            for k, v in (r["code_desc"].get("ops") or {}).items():
                op_counts[k] += int(v)

        report: dict[str, Any] = {
            "passed": len(failed_gates) == 0,
            "failed_gates": failed_gates,
            "grammar_meta": grammar_meta,
            "gate1_validity": gate1,
            "gate2_hygiene_editability": gate2,
            "gate3_noop": gate3,
            "gate4_diversity": gate4,
            "gate5_target_profile": gate5,
            "op_counts_total": dict(op_counts.most_common(25)),
            "sample_branches": [
                {"seed": r["seed"], "valid": r["valid"], "branch_key": r.get("branch_key")}
                for r in per_seed_results
            ],
        }
        report["feedback_for_agent"] = _build_feedback(report)
        return report
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
