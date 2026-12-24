"""Zero-glue AST fusion compiler, tokenize-safe symbol renamer, r100 normalizer,
and live OCC incremental backtracking composer for TopoOp-CAD."""
from __future__ import annotations

import ast
import builtins
import inspect
import io
import keyword
import math
import random
import re
import tokenize
from typing import Any

from baselines.monolithic.registry import format_clean_float, validate_cadquery_style
from compobrep.witness import (
    ExecResult,
    audit_decorations,
    exec_cadquery_isolated,
    measure_r100_metrics,
)
from structgram.oracle import (
    find_unused_linear_params,
    find_unused_top_level_params,
    has_cardinal_plane_boilerplate,
)

from .ports import extract_live_ports
from .protocol import (
    BodyPort,
    CompiledProgram,
    EdgePort,
    L0Emission,
    LoadedOperator,
    OpEmission,
    OperatorLibrary,
    PlanarPort,
    PortBundle,
)

BASE_RESERVED_NAMES: frozenset[str] = (
    frozenset(keyword.kwlist)
    | frozenset(dir(builtins))
    | frozenset({"cq", "cadquery", "math", "result", "show_object"})
)

_LOOP_ITER_NAMES: frozenset[str] = frozenset({"i", "j", "k"})

_CARDINAL_QUALIFIERS: dict[str, str] = {
    "+Z": "top",
    "-Z": "bot",
    "+X": "right",
    "-X": "left",
    "+Y": "rear",
    "-Y": "front",
    "OBLIQUE": "ang",
}

_SECONDARY_QUALIFIERS: tuple[str, ...] = (
    "sec",
    "alt",
    "upper",
    "lower",
    "outer",
    "inner",
    "side",
    "aux",
)

_FORBIDDEN_IDENT_RE = re.compile(r"\b(origin_[xyz]|embed(_depth|_margin)?)\b")


def _line_offsets(src: str) -> list[int]:
    offsets = [0]
    for line in src.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    return offsets


def _pos_to_offset(offsets: list[int], lineno: int, col: int) -> int:
    return offsets[lineno - 1] + col


def rename_identifiers_safe(src: str, rename_map: dict[str, str]) -> str:
    """Replace exact Python identifier tokens in `src` using `tokenize`.

    NEVER renames:
    - attribute accesses after `.` (e.g. `obj.width`)
    - keyword argument names inside calls (e.g. `func(width=val)` keeps `width=`)
    - strings or comments
    Preserves exact formatting, spacing, and indentation via span replacement.
    """
    if not src or not rename_map:
        return src

    try:
        raw_tokens = list(tokenize.generate_tokens(io.StringIO(src).readline))
    except (tokenize.TokenError, IndentationError):
        return src

    skip_types = {
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENCODING,
        tokenize.ENDMARKER,
        tokenize.COMMENT,
    }
    sig_tokens = [tok for tok in raw_tokens if tok.type not in skip_types]
    if not sig_tokens:
        return src

    offsets = _line_offsets(src)
    replacements: list[tuple[int, int, str]] = []
    paren_depth = 0

    for idx, tok in enumerate(sig_tokens):
        if tok.type == tokenize.OP:
            if tok.string in ("(", "[", "{"):
                paren_depth += 1
            elif tok.string in (")", "]", "}"):
                paren_depth = max(0, paren_depth - 1)
            continue

        if tok.type != tokenize.NAME or tok.string not in rename_map:
            continue

        prev_tok = sig_tokens[idx - 1] if idx > 0 else None
        next_tok = sig_tokens[idx + 1] if idx + 1 < len(sig_tokens) else None

        # Never rename attribute access `obj.attr`
        if prev_tok is not None and prev_tok.type == tokenize.OP and prev_tok.string == ".":
            continue

        # Never rename keyword argument name `fn(arg=value)`
        if (
            paren_depth > 0
            and next_tok is not None
            and next_tok.type == tokenize.OP
            and next_tok.string == "="
        ):
            continue

        start_off = _pos_to_offset(offsets, tok.start[0], tok.start[1])
        end_off = _pos_to_offset(offsets, tok.end[0], tok.end[1])
        replacements.append((start_off, end_off, rename_map[tok.string]))

    if not replacements:
        return src

    out_parts: list[str] = []
    cursor = 0
    for s_off, e_off, rep in replacements:
        out_parts.append(src[cursor:s_off])
        out_parts.append(rep)
        cursor = e_off
    out_parts.append(src[cursor:])
    return "".join(out_parts)


def _extract_stmt_assigned_names(stmts: list[str]) -> tuple[list[str], set[str]]:
    """Return (assigned_names_in_order, for_loop_only_names) excluding `result`."""
    if not stmts:
        return [], set()
    code = "\n".join(stmts)
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return [], set()

    for_targets: set[str] = set()
    non_for_stores: set[str] = set()
    ordered: list[str] = []
    seen: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.For):
            for sub in ast.walk(node.target):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    for_targets.add(sub.id)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                for sub in ast.walk(tgt):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        non_for_stores.add(sub.id)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            if isinstance(node.target, ast.Name):
                non_for_stores.add(node.target.id)

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            name = node.id
            if name != "result" and name not in seen:
                seen.add(name)
                ordered.append(name)

    loop_only = {n for n in for_targets if n not in non_for_stores}
    return ordered, loop_only


def _pick_clean_replacement(
    old_name: str,
    prefix: str,
    taken: set[str],
    qualifier: str | None = None,
) -> str:
    """Pick a short, human-idiomatic non-colliding identifier (never `v_001` or `op3_`)."""
    cands: list[str] = []
    if qualifier:
        if not old_name.startswith(f"{qualifier}_"):
            cands.append(f"{qualifier}_{old_name}")
    if prefix and not old_name.startswith(f"{prefix}_"):
        cands.append(f"{prefix}_{old_name}")
    if qualifier and prefix and not old_name.startswith(f"{prefix}_"):
        cands.append(f"{qualifier}_{prefix}_{old_name}")
    for q in _SECONDARY_QUALIFIERS:
        if not old_name.startswith(f"{q}_"):
            cands.append(f"{q}_{old_name}")
    for c in cands:
        if c not in taken and not keyword.iskeyword(c):
            return c
    base = f"{prefix}_{old_name}" if prefix and not old_name.startswith(f"{prefix}_") else old_name
    n = 2
    while True:
        cand = f"{base}_{n}"
        if cand not in taken and not keyword.iskeyword(cand):
            return cand
        n += 1


def rename_emission_symbols(
    emission: L0Emission | OpEmission,
    used_names: set[str],
    *,
    qualifier: str | None = None,
) -> tuple[L0Emission | OpEmission, dict[str, str], set[str]]:
    """Collision-free semantic renaming of an L0Emission or OpEmission against `used_names`."""
    em = emission.clone()
    prefix = str(em.prefix or "feat").strip().lower()

    # Collect all defined symbols in declaration order
    declared_top: list[str] = []
    for k in em.linear_params:
        if k not in declared_top:
            declared_top.append(k)
    for k in em.aux_params:
        if k not in declared_top:
            declared_top.append(k)
    for lhs, _ in em.derived_exprs:
        if lhs not in declared_top:
            declared_top.append(lhs)

    if isinstance(em, L0Emission):
        stmt_list = em.setup_stmts if em.kind == "profile_2d" else em.path_stmts
    else:
        stmt_list = em.stmts

    local_names, loop_only = _extract_stmt_assigned_names(stmt_list)
    if isinstance(em, L0Emission) and em.kind == "path_3d" and em.path_var:
        if em.path_var not in local_names and em.path_var not in declared_top:
            local_names.append(em.path_var)

    declared_top_set = set(declared_top)
    all_defined: list[str] = list(declared_top)
    for ln in local_names:
        if ln not in declared_top_set:
            # Keep single-letter loop iterators (i, j, k) natural unless they collide with existing symbols
            if ln in _LOOP_ITER_NAMES and ln in loop_only and ln not in used_names:
                continue
            all_defined.append(ln)

    taken = set(BASE_RESERVED_NAMES) | set(used_names)
    rename_map: dict[str, str] = {}
    claimed: set[str] = set()

    for name in all_defined:
        if name in taken:
            new_name = _pick_clean_replacement(name, prefix, taken | claimed, qualifier=qualifier)
            rename_map[name] = new_name
            claimed.add(new_name)
        else:
            claimed.add(name)

    if rename_map:
        em.linear_params = {rename_map.get(k, k): v for k, v in em.linear_params.items()}
        em.aux_params = {rename_map.get(k, k): v for k, v in em.aux_params.items()}
        em.derived_exprs = [
            (rename_map.get(lhs, lhs), rename_identifiers_safe(rhs, rename_map))
            for lhs, rhs in em.derived_exprs
        ]
        if isinstance(em, L0Emission):
            em.wire_expr = rename_identifiers_safe(em.wire_expr, rename_map)
            em.setup_stmts = [rename_identifiers_safe(s, rename_map) for s in em.setup_stmts]
            em.path_var = rename_map.get(em.path_var, em.path_var)
            em.path_stmts = [rename_identifiers_safe(s, rename_map) for s in em.path_stmts]
        else:
            em.stmts = [rename_identifiers_safe(s, rename_map) for s in em.stmts]
            em.sym_hints = {
                k: (rename_identifiers_safe(v, rename_map) if isinstance(v, str) else v)
                for k, v in em.sym_hints.items()
            }

    return em, rename_map, claimed


def _code_uses_math(derived_exprs: list[tuple[str, str]], stmts: list[str]) -> bool:
    blob = "\n".join([rhs for _, rhs in derived_exprs] + stmts)
    if "math" not in blob:
        return False
    try:
        toks = [
            t for t in tokenize.generate_tokens(io.StringIO(blob).readline)
            if t.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING, tokenize.ENDMARKER)
        ]
    except (tokenize.TokenError, IndentationError):
        return bool(re.search(r"\bmath\.", blob))
    for i in range(len(toks) - 1):
        if (
            toks[i].type == tokenize.NAME
            and toks[i].string == "math"
            and toks[i + 1].type == tokenize.OP
            and toks[i + 1].string == "."
        ):
            return True
    return False


def assemble_code(
    linear_params: dict[str, float],
    aux_params: dict[str, int | float],
    derived_exprs: list[tuple[str, str]],
    stmts: list[str],
    *,
    precision: int = 2,
) -> str:
    """Assemble one flat, crisp, human-idiomatic CadQuery script from TopoOp blocks."""
    lines: list[str] = ["import cadquery as cq"]
    if _code_uses_math(derived_exprs, stmts):
        lines.append("import math")
    lines.append("")

    # Block 1: independent top-level numeric constants
    has_consts = False
    for name, val in linear_params.items():
        lines.append(f"{name} = {format_clean_float(float(val), precision)}")
        has_consts = True
    for name, val in aux_params.items():
        if isinstance(val, bool):
            lines.append(f"{name} = {val}")
        elif isinstance(val, int):
            lines.append(f"{name} = {val}")
        else:
            lines.append(f"{name} = {format_clean_float(float(val), max(precision, 2))}")
        has_consts = True
    if has_consts:
        lines.append("")

    # Block 2: derived symbolic expressions
    clean_derived = [(lhs.strip(), rhs.strip()) for lhs, rhs in derived_exprs if lhs.strip() and rhs.strip()]
    if clean_derived:
        for lhs, rhs in clean_derived:
            lines.append(f"{lhs} = {rhs}")
        lines.append("")

    # Block 3: flat sequential CadQuery modeling statements
    for stmt in stmts:
        s = stmt.rstrip()
        if s.strip():
            lines.append(s)

    return "\n".join(lines).rstrip() + "\n"


def _eval_sym_hints(
    linear_params: dict[str, float],
    aux_params: dict[str, int | float],
    derived_exprs: list[tuple[str, str]],
    sym_hints: dict[str, str | None],
) -> dict[str, float]:
    """Safely evaluate current symbolic hint expressions against current parameter values."""
    if not sym_hints:
        return {}
    ns: dict[str, Any] = {
        "math": math,
        "abs": abs,
        "min": min,
        "max": max,
        "round": round,
    }
    for k, v in linear_params.items():
        ns[k] = float(v)
    for k, v in aux_params.items():
        ns[k] = v
    for lhs, rhs in derived_exprs:
        try:
            ns[lhs] = eval(rhs, {"__builtins__": {}}, ns)  # noqa: S307
        except Exception:
            continue
    vals: dict[str, float] = {}
    for k, expr in sym_hints.items():
        if not expr:
            continue
        try:
            val = eval(expr, {"__builtins__": {}}, ns)  # noqa: S307
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                vals[k] = float(val)
        except Exception:
            continue
    return vals


def _rel_bbox_err(b1: tuple[float, ...], b2: tuple[float, ...]) -> float:
    d1 = [b1[3] - b1[0], b1[4] - b1[1], b1[5] - b1[2]]
    d2 = [b2[3] - b2[0], b2[4] - b2[1], b2[5] - b2[2]]
    return max(abs(a - b) / max(abs(b), 1e-6) for a, b in zip(d1, d2))


def check_hygiene(code: str, linear_param_names: list[str]) -> tuple[bool, list[str]]:
    """Run strict zero-glue CadQuery hygiene checks on assembled code."""
    issues: list[str] = []
    style_ok, style_issues = validate_cadquery_style(code)
    if not style_ok:
        issues.extend(style_issues)

    if has_cardinal_plane_boilerplate(code):
        issues.append("cardinal_plane_boilerplate")

    # Forbid def anywhere inside composed script (flattened idiomatic CadQuery)
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                issues.append(f"forbidden_def:{node.name}")
    except SyntaxError as exc:
        issues.append(f"syntax_error:{exc.msg}")

    m_forb = _FORBIDDEN_IDENT_RE.search(code)
    if m_forb:
        issues.append(f"forbidden_glue_identifier:{m_forb.group(0)}")

    unused_top = find_unused_top_level_params(code)
    if unused_top:
        issues.append(f"unused_top_params:{unused_top}")

    unused_lin = find_unused_linear_params(code, linear_param_names)
    if unused_lin:
        issues.append(f"unused_linear_params:{unused_lin}")

    deco = audit_decorations(code)
    if deco != "no_evidence":
        issues.append(f"decorations:{deco}")

    return len(issues) == 0, issues


def normalize_program_r100(
    linear_params: dict[str, float],
    aux_params: dict[str, int | float],
    derived_exprs: list[tuple[str, str]],
    stmts: list[str],
    *,
    target_radius: float = 100.0,
    timeout: float = 15.0,
    precomputed_raw_res: ExecResult | None = None,
) -> tuple[str, dict[str, float], ExecResult, dict[str, Any]]:
    """Scale ONLY `linear_params` uniformly to exact `r100`, re-round cleanly, and verify in OCC."""
    raw_code = assemble_code(linear_params, aux_params, derived_exprs, stmts, precision=3)
    raw_res = (
        precomputed_raw_res
        if (precomputed_raw_res is not None and precomputed_raw_res.valid and precomputed_raw_res.shape is not None)
        else exec_cadquery_isolated(raw_code, timeout=timeout, keep_shape=True)
    )
    if not raw_res.valid or raw_res.shape is None:
        return raw_code, dict(linear_params), raw_res, {
            "ok": False,
            "stage": "raw_exec",
            "error": raw_res.error,
        }

    raw_metrics = measure_r100_metrics(raw_res.shape, raw_res.bbox)
    raw_r100 = float(raw_metrics["r100_amax"])
    if raw_r100 <= 1e-6:
        return raw_code, dict(linear_params), raw_res, {
            "ok": False,
            "stage": "raw_r100_zero",
            "error": "degenerate_r100_amax",
        }

    scale_factor = float(target_radius) / raw_r100
    expected_vol = raw_res.vol * (scale_factor ** 3)
    expected_area = raw_res.area * (scale_factor ** 2)
    expected_bbox = tuple(v * scale_factor for v in raw_res.bbox)

    chosen_prec = 2
    chosen_code = ""
    chosen_lin: dict[str, float] = {}
    chosen_res = ExecResult(valid=False, error="unattempted")
    chosen_errs = (1.0, 1.0, 1.0)
    last_err = None

    for prec in (2, 3):
        scaled_lin = {k: round(float(v) * scale_factor, prec) for k, v in linear_params.items()}
        cand_code = assemble_code(scaled_lin, aux_params, derived_exprs, stmts, precision=prec)
        cand_res = exec_cadquery_isolated(cand_code, timeout=timeout, keep_shape=True)
        if not cand_res.valid or cand_res.shape is None:
            last_err = cand_res.error
            continue
        vol_err = abs(cand_res.vol - expected_vol) / max(expected_vol, 1e-6)
        area_err = abs(cand_res.area - expected_area) / max(expected_area, 1e-6)
        bbox_err = _rel_bbox_err(cand_res.bbox, expected_bbox)
        chosen_prec = prec
        chosen_code = cand_code
        chosen_lin = scaled_lin
        chosen_res = cand_res
        chosen_errs = (vol_err, area_err, bbox_err)
        if vol_err <= 0.003 and area_err <= 0.003 and bbox_err <= 0.003:
            break

    if not chosen_res.valid or chosen_res.shape is None:
        return chosen_code or raw_code, dict(linear_params), chosen_res, {
            "ok": False,
            "stage": "scaled_exec",
            "error": last_err or chosen_res.error,
            "scale_factor": scale_factor,
        }

    final_metrics = measure_r100_metrics(chosen_res.shape, chosen_res.bbox)
    r100_err = abs(float(final_metrics["r100_amax"]) - float(target_radius)) / float(target_radius)
    datum_gap = float(final_metrics["datum_origin_gap"])
    hygiene_ok, hygiene_issues = check_hygiene(chosen_code, list(chosen_lin.keys()))

    pass_r100 = r100_err < 0.015
    pass_datum = datum_gap <= 0.015
    pass_scale_fidelity = chosen_errs[0] <= 0.01 and chosen_errs[1] <= 0.01 and chosen_errs[2] <= 0.01
    overall_ok = chosen_res.valid and pass_r100 and pass_datum and pass_scale_fidelity and hygiene_ok

    report: dict[str, Any] = {
        "ok": overall_ok,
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
        "pass_r100": pass_r100,
        "pass_datum": pass_datum,
        "pass_scale_fidelity": pass_scale_fidelity,
        "hygiene_ok": hygiene_ok,
        "hygiene_issues": hygiene_issues,
        "bbox_dims": [final_metrics["dx"], final_metrics["dy"], final_metrics["dz"]],
        "faces": chosen_res.faces,
        "edges": chosen_res.edges,
        "vol": float(chosen_res.vol),
        "area": float(chosen_res.area),
    }
    return chosen_code, chosen_lin, chosen_res, report


def _invoke_l1_emit(l1_op: LoadedOperator, rng: random.Random, l0_proxies: list[L0Emission]) -> OpEmission:
    sig = inspect.signature(l1_op.emit)
    params = list(sig.parameters.values())
    if len(params) >= 2:
        return l1_op.emit(rng, l0_proxies)
    return l1_op.emit(rng)


def fuse_l0_and_l1(
    l1_op: LoadedOperator,
    l0_emissions: list[L0Emission],
    rng: random.Random,
    *,
    l0_qualifiers: list[str | None] | None = None,
) -> tuple[dict[str, float], dict[str, int | float], list[tuple[str, str]], list[str], dict[str, str | None], set[str]]:
    """Fuse 0..2 L0 emissions with an L1 operator via proxy substitution (zero symbol collisions)."""
    used_names: set[str] = set()
    renamed_l0s: list[L0Emission] = []
    proxies: list[L0Emission] = []

    lin: dict[str, float] = {}
    aux: dict[str, int | float] = {}
    derived: list[tuple[str, str]] = []

    for idx, raw_l0 in enumerate(l0_emissions):
        qual = l0_qualifiers[idx] if (l0_qualifiers and idx < len(l0_qualifiers)) else None
        r_l0, _, claimed = rename_emission_symbols(raw_l0, used_names, qualifier=qual)
        assert isinstance(r_l0, L0Emission)
        used_names |= claimed
        renamed_l0s.append(r_l0)
        lin.update(r_l0.linear_params)
        aux.update(r_l0.aux_params)
        derived.extend(r_l0.derived_exprs)

        proxy = r_l0.clone()
        if proxy.kind == "profile_2d":
            proxy.wire_expr = f".__L0_WIRE_{idx}__"
            proxy.setup_stmts = []
        else:
            proxy.path_var = f"__L0_PATH_{idx}__"
            proxy.path_stmts = []
        proxies.append(proxy)

    raw_l1 = _invoke_l1_emit(l1_op, rng, proxies)
    if not isinstance(raw_l1, OpEmission):
        raise TypeError(f"L1 operator {l1_op.op_id} must return OpEmission, got {type(raw_l1).__name__}")

    r_l1, _, claimed_l1 = rename_emission_symbols(raw_l1, used_names)
    assert isinstance(r_l1, OpEmission)
    used_names |= claimed_l1

    lin.update(r_l1.linear_params)
    aux.update(r_l1.aux_params)
    derived.extend(r_l1.derived_exprs)

    # Expand proxies cleanly and splice L0 setup_stmts / path_stmts immediately before first use
    spliced: set[int] = set()
    final_stmts: list[str] = []
    for stmt in r_l1.stmts:
        expanded = stmt
        for idx, r_l0 in enumerate(renamed_l0s):
            if r_l0.kind == "profile_2d":
                token = f".__L0_WIRE_{idx}__"
                alt_token = f"__L0_WIRE_{idx}__"
                if token in expanded or alt_token in expanded:
                    if idx not in spliced:
                        final_stmts.extend(r_l0.setup_stmts)
                        spliced.add(idx)
                    wire = r_l0.wire_expr.strip()
                    if not wire.startswith("."):
                        wire = "." + wire
                    expanded = expanded.replace(token, wire).replace(alt_token, wire)
            else:
                token = f"__L0_PATH_{idx}__"
                if token in expanded:
                    if idx not in spliced:
                        final_stmts.extend(r_l0.path_stmts)
                        spliced.add(idx)
                    expanded = expanded.replace(token, r_l0.path_var)
        final_stmts.append(expanded)

    return lin, aux, derived, final_stmts, dict(r_l1.sym_hints), used_names


def _sample_l0_for_l1(
    l1_op: LoadedOperator,
    library: OperatorLibrary,
    rng: random.Random,
) -> tuple[list[L0Emission], list[str | None], list[dict[str, Any]]] | None:
    consumes = l1_op.consumes_l0
    if consumes is None:
        return [], [], []

    if consumes == "profile_1":
        if not library.l0_profiles:
            return None
        op0 = rng.choice(library.l0_profiles)
        em0 = op0.emit(rng, scale_hint=rng.uniform(26.0, 52.0))
        return [em0], [None], [{"layer": "L0", "op_id": op0.op_id, "role": "profile_1"}]

    if consumes == "profile_2_loft":
        if not library.l0_profiles:
            return None
        if len(library.l0_profiles) >= 2 and rng.random() < 0.7:
            op_a, op_b = rng.sample(library.l0_profiles, 2)
        else:
            op_a = rng.choice(library.l0_profiles)
            op_b = rng.choice(library.l0_profiles)
        s_bot = rng.uniform(32.0, 54.0)
        s_top = s_bot * rng.uniform(0.48, 0.85)
        em_a = op_a.emit(rng, scale_hint=s_bot)
        em_b = op_b.emit(rng, scale_hint=s_top)
        return (
            [em_a, em_b],
            ["bot", "top"],
            [
                {"layer": "L0", "op_id": op_a.op_id, "role": "loft_bot"},
                {"layer": "L0", "op_id": op_b.op_id, "role": "loft_top"},
            ],
        )

    if consumes == "profile_and_path":
        if not library.l0_profiles or not library.l0_paths:
            return None
        op_path = rng.choice(library.l0_paths)
        em_path = op_path.emit(rng, scale_hint=rng.uniform(60.0, 105.0))
        op_prof = rng.choice(library.l0_profiles)
        sec_hint = min(rng.uniform(8.0, 15.0), max(4.5, 0.45 * float(em_path.max_section_r)))
        em_prof = op_prof.emit(rng, scale_hint=sec_hint)
        return (
            [em_prof, em_path],
            ["sec", "path"],
            [
                {"layer": "L0", "op_id": op_prof.op_id, "role": "sweep_profile"},
                {"layer": "L0", "op_id": op_path.op_id, "role": "sweep_path"},
            ],
        )

    if consumes == "profile_2_intersect":
        if not library.l0_profiles:
            return None
        if len(library.l0_profiles) >= 2:
            op_a, op_b = rng.sample(library.l0_profiles, 2)
        else:
            op_a = op_b = library.l0_profiles[0]
        s_ref = rng.uniform(32.0, 52.0)
        em_a = op_a.emit(rng, scale_hint=s_ref)
        em_b = op_b.emit(rng, scale_hint=s_ref * rng.uniform(0.85, 1.15))
        return (
            [em_a, em_b],
            ["xy", "xz"],
            [
                {"layer": "L0", "op_id": op_a.op_id, "role": "intersect_a"},
                {"layer": "L0", "op_id": op_b.op_id, "role": "intersect_b"},
            ],
        )

    return None


def _is_l1_compatible(l1_op: LoadedOperator, library: OperatorLibrary) -> bool:
    c = l1_op.consumes_l0
    if c is None:
        return True
    if c in ("profile_1", "profile_2_loft", "profile_2_intersect"):
        return len(library.l0_profiles) > 0
    if c == "profile_and_path":
        return len(library.l0_profiles) > 0 and len(library.l0_paths) > 0
    return False


def _port_qualifier(port: PlanarPort | EdgePort | BodyPort) -> str | None:
    if isinstance(port, PlanarPort):
        return _CARDINAL_QUALIFIERS.get(port.cardinal_label, "face")
    return None


def filter_planar_ports_for_op(
    ports: PortBundle,
    op: LoadedOperator,
    *,
    min_depth: float = 1.2,
    narrow_ratio: float = 0.075,
) -> list[PlanarPort]:
    """Filter PlanarPorts proportionally to body size to reject tiny narrow collars/edges."""
    op_min_r = max(2.0, float(op.min_inscribed_r))
    targets_narrow = (op_min_r <= 3.0) and (op.category == "narrow_edge")
    if targets_narrow or ports.body is None:
        eff_min_r = op_min_r
    else:
        body_mean_extent = (ports.body.dx + ports.body.dy + ports.body.dz) / 3.0
        eff_min_r = max(op_min_r, narrow_ratio * body_mean_extent)
    return ports.best_planar(min_r=eff_min_r, min_depth=min_depth)


def filter_edge_ports_for_op(
    ports: PortBundle,
    op: LoadedOperator,
) -> list[EdgePort]:
    """Order and filter EdgePorts according to operator metadata (preferred selectors / alt edge)."""
    cands = list(ports.edges)
    if op.meta.get("requires_alt_edge"):
        cands = [e for e in cands if e.alt_selector is not None and e.alt_max_safe_r >= 0.35]
    prefs = op.preferred_edge_selectors
    if prefs:
        pref_set = set(prefs)
        preferred = [e for e in cands if e.sel_str in pref_set]
        rest = [e for e in cands if e.sel_str not in pref_set]
        return preferred + rest
    return cands


def _geometric_delta_ok(
    prev_res: ExecResult,
    curr_res: ExecResult,
    *,
    is_l3: bool = False,
) -> tuple[bool, str]:
    if not curr_res.valid:
        return False, f"invalid:{curr_res.error}"
    if curr_res.solids != 1:
        return False, f"multi_solid:{curr_res.solids}"
    if curr_res.vol < 0.12 * prev_res.vol:
        return False, f"destructive_vol_ratio:{curr_res.vol / max(prev_res.vol, 1e-6):.4f}"
    dvol = abs(curr_res.vol - prev_res.vol) / max(prev_res.vol, 1e-6)
    darea = abs(curr_res.area - prev_res.area) / max(prev_res.area, 1e-6)
    dfaces = curr_res.faces - prev_res.faces
    if is_l3:
        if dvol >= 0.0005 or darea >= 0.001 or dfaces != 0:
            return True, f"ok:dvol={dvol:.4f},darea={darea:.4f},dfaces={dfaces:+d}"
        return False, f"noop_l3:dvol={dvol:.5f},darea={darea:.5f},dfaces={dfaces}"
    if dvol >= 0.003 or darea >= 0.003 or dfaces != 0:
        return True, f"ok:dvol={dvol:.4f},darea={darea:.4f},dfaces={dfaces:+d}"
    return False, f"noop_l2:dvol={dvol:.5f},darea={darea:.5f},dfaces={dfaces}"


def compose_one(
    rng: random.Random,
    library: OperatorLibrary,
    regime_cfg: dict[str, Any] | None = None,
    *,
    timeout_s: float = 12.0,
    trace_attempts: list[dict[str, Any]] | None = None,
) -> CompiledProgram | None:
    """Live OCC incremental composition with backtracking across L0 -> L1 -> L2* -> L3 -> r100."""
    cfg = dict(regime_cfg or {})
    min_l2 = int(cfg.get("min_l2", 1))
    max_l2 = int(cfg.get("max_l2", 3))
    try_l3 = bool(cfg.get("try_l3", True))
    l3_prob = float(cfg.get("l3_prob", 0.75))
    max_faces = int(cfg.get("max_faces", 195))
    max_l1_retries = int(cfg.get("max_l1_retries", 5))
    max_step_retries = int(cfg.get("max_step_retries", 6))
    run_r100 = bool(cfg.get("run_r100", True))
    avoid_repeat_l2 = bool(cfg.get("avoid_repeat_l2", True))
    preferred_l1_ids = set(cfg.get("preferred_l1_ids") or [])
    preferred_l2_ids = set(cfg.get("preferred_l2_ids") or [])
    preferred_l3_ids = set(cfg.get("preferred_l3_ids") or [])
    required_l2_port_kinds = list(cfg.get("require_l2_port_kinds") or [])
    required_l2_ids = list(cfg.get("require_l2_ids") or [])

    def _log_attempt(layer: str, op_id: str, ok: bool, reason: str = "") -> None:
        if trace_attempts is not None:
            trace_attempts.append({"layer": layer, "op_id": op_id, "ok": ok, "reason": reason})

    compat_l1 = [op for op in library.l1_bodies if _is_l1_compatible(op, library)]
    if not compat_l1:
        return None
    if preferred_l1_ids:
        pref = [op for op in compat_l1 if op.op_id in preferred_l1_ids]
        if pref:
            compat_l1 = pref

    # ---------- Stage 1: L0(s) -> L1 Base Body ----------
    base_state = None
    for _ in range(max_l1_retries):
        l1_op = rng.choice(compat_l1)
        l0_pack = _sample_l0_for_l1(l1_op, library, rng)
        if l0_pack is None:
            _log_attempt("L1", l1_op.op_id, False, "no_l0")
            continue
        l0_ems, l0_quals, l0_trace = l0_pack
        try:
            lin, aux, derived, stmts, sym_hints, used_names = fuse_l0_and_l1(
                l1_op, l0_ems, rng, l0_qualifiers=l0_quals
            )
            code = assemble_code(lin, aux, derived, stmts, precision=3)
        except Exception as exc:
            _log_attempt("L1", l1_op.op_id, False, f"fuse:{type(exc).__name__}")
            continue

        hyg_ok, _ = check_hygiene(code, list(lin.keys()))
        if not hyg_ok:
            _log_attempt("L1", l1_op.op_id, False, "hygiene")
            continue

        res = exec_cadquery_isolated(code, timeout=timeout_s, keep_shape=True)
        if not res.valid or res.solids != 1 or res.shape is None or res.faces > max_faces:
            _log_attempt("L1", l1_op.op_id, False, res.error or f"faces:{res.faces}")
            continue

        try:
            sym_vals = _eval_sym_hints(lin, aux, derived, sym_hints)
            ports = extract_live_ports(res.shape, sym_hints=sym_hints, sym_values=sym_vals)
        except Exception as exc:
            _log_attempt("L1", l1_op.op_id, False, f"ports:{type(exc).__name__}")
            continue

        _log_attempt("L1", l1_op.op_id, True, "ok")
        ops_used = l0_trace + [{"layer": "L1", "op_id": l1_op.op_id, "faces": res.faces}]
        base_state = {
            "lin": lin,
            "aux": aux,
            "derived": derived,
            "stmts": stmts,
            "sym_hints": sym_hints,
            "used_names": used_names,
            "res": res,
            "ports": ports,
            "ops_used": ops_used,
            "used_l2_ops": set(),
            "used_planar_labels": [],
            "shelled": False,
        }
        break

    if base_state is None:
        return None

    # ---------- Stage 2: Incremental L2 Features with Live Port Re-Extraction & Backtracking ----------
    target_k = rng.randint(min_l2, max(min_l2, max_l2)) if library.l2_features else 0
    l2_pool = list(library.l2_features)
    if preferred_l2_ids:
        pref_l2 = [op for op in l2_pool if op.op_id in preferred_l2_ids]
        if pref_l2:
            l2_pool = pref_l2

    for step_idx in range(target_k):
        ports: PortBundle = base_state["ports"]
        req_kind = (
            required_l2_port_kinds[step_idx]
            if step_idx < len(required_l2_port_kinds)
            else None
        )
        req_op_id = (
            required_l2_ids[step_idx]
            if step_idx < len(required_l2_ids)
            else None
        )

        # Build compatible (l2_op, port) candidates with proportional planar port filtering
        candidates: list[tuple[LoadedOperator, PlanarPort | BodyPort]] = []
        step_pool = [op for op in library.l2_features if op.op_id == req_op_id] if req_op_id else l2_pool
        if not step_pool:
            step_pool = l2_pool
        for l2_op in step_pool:
            pk = str(l2_op.requires_port or "")
            if req_kind is not None and pk != req_kind:
                continue
            if pk == "body_shell" and base_state["shelled"]:
                continue
            if not ports.has_port_kind(pk):
                continue
            if avoid_repeat_l2 and l2_op.op_id in base_state["used_l2_ops"] and len(step_pool) > 1:
                continue

            if pk == "planar":
                valid_planar = filter_planar_ports_for_op(ports, l2_op, min_depth=1.2)
                if not valid_planar:
                    continue
                # Prefer planar faces we haven't mounted on yet to spread features across axes
                fresh_planar = [
                    p for p in valid_planar
                    if p.cardinal_label not in base_state["used_planar_labels"]
                ]
                usable = fresh_planar if fresh_planar else valid_planar
                for p in usable[:4]:
                    candidates.append((l2_op, p))
            elif ports.body is not None:
                candidates.append((l2_op, ports.body))

        if not candidates and avoid_repeat_l2:
            # Allow reusing an L2 operator on a fresh face if pool is small or filtered
            for l2_op in l2_pool:
                pk = str(l2_op.requires_port or "")
                if pk == "body_shell" and base_state["shelled"]:
                    continue
                if not ports.has_port_kind(pk):
                    continue
                if pk == "planar":
                    for p in filter_planar_ports_for_op(ports, l2_op, min_depth=1.2)[:3]:
                        candidates.append((l2_op, p))
                elif ports.body is not None:
                    candidates.append((l2_op, ports.body))

        if not candidates:
            break

        rng.shuffle(candidates)
        for l2_op, port in candidates[:max_step_retries]:
            try:
                raw_em = l2_op.emit(rng, port)
                if not isinstance(raw_em, OpEmission):
                    _log_attempt("L2", l2_op.op_id, False, "bad_return")
                    continue
                qual = _port_qualifier(port)
                r_em, _, claimed = rename_emission_symbols(
                    raw_em, base_state["used_names"], qualifier=qual
                )
                assert isinstance(r_em, OpEmission)
            except Exception as exc:
                _log_attempt("L2", l2_op.op_id, False, f"emit:{type(exc).__name__}")
                continue

            cand_lin = dict(base_state["lin"])
            cand_lin.update(r_em.linear_params)
            cand_aux = dict(base_state["aux"])
            cand_aux.update(r_em.aux_params)
            cand_derived = list(base_state["derived"]) + list(r_em.derived_exprs)
            cand_stmts = list(base_state["stmts"]) + list(r_em.stmts)
            cand_code = assemble_code(cand_lin, cand_aux, cand_derived, cand_stmts, precision=3)

            hyg_ok, _ = check_hygiene(cand_code, list(cand_lin.keys()))
            if not hyg_ok:
                _log_attempt("L2", l2_op.op_id, False, "hygiene")
                continue

            cand_res = exec_cadquery_isolated(cand_code, timeout=timeout_s, keep_shape=True)
            if cand_res.faces > max_faces:
                _log_attempt("L2", l2_op.op_id, False, f"max_faces:{cand_res.faces}")
                continue
            delta_ok, delta_msg = _geometric_delta_ok(base_state["res"], cand_res, is_l3=False)
            if not delta_ok or cand_res.shape is None:
                _log_attempt("L2", l2_op.op_id, False, delta_msg)
                continue

            cand_hints = dict(base_state["sym_hints"])
            cand_hints.update(r_em.sym_hints)
            try:
                sym_vals = _eval_sym_hints(cand_lin, cand_aux, cand_derived, cand_hints)
                new_ports = extract_live_ports(cand_res.shape, sym_hints=cand_hints, sym_values=sym_vals)
            except Exception as exc:
                _log_attempt("L2", l2_op.op_id, False, f"ports:{type(exc).__name__}")
                continue

            # Commit step!
            _log_attempt("L2", l2_op.op_id, True, "ok")
            base_state["lin"] = cand_lin
            base_state["aux"] = cand_aux
            base_state["derived"] = cand_derived
            base_state["stmts"] = cand_stmts
            base_state["sym_hints"] = cand_hints
            base_state["used_names"] = base_state["used_names"] | claimed
            base_state["res"] = cand_res
            base_state["ports"] = new_ports
            base_state["used_l2_ops"].add(l2_op.op_id)
            if isinstance(port, PlanarPort):
                base_state["used_planar_labels"].append(port.cardinal_label)
            if l2_op.requires_port == "body_shell":
                base_state["shelled"] = True
            base_state["ops_used"].append({
                "layer": "L2",
                "op_id": l2_op.op_id,
                "port": port.selector if isinstance(port, PlanarPort) else l2_op.requires_port,
                "delta": delta_msg,
                "faces": cand_res.faces,
            })
            break

    # ---------- Stage 3: Optional L3 Finish (Mirror / Edge Fillet / Chamfer) ----------
    if try_l3 and library.l3_finishes and rng.random() <= l3_prob:
        ports = base_state["ports"]
        l3_pool = list(library.l3_finishes)
        if preferred_l3_ids:
            pref_l3 = [op for op in l3_pool if op.op_id in preferred_l3_ids]
            if pref_l3:
                l3_pool = pref_l3
        l3_cands: list[tuple[LoadedOperator, EdgePort | BodyPort]] = []
        for l3_op in l3_pool:
            pk = str(l3_op.requires_port or "")
            if pk == "edge" and ports.edges:
                for ep in filter_edge_ports_for_op(ports, l3_op)[:3]:
                    l3_cands.append((l3_op, ep))
            elif pk == "body_mirror" and ports.body is not None and ports.body.mirror_planes:
                l3_cands.append((l3_op, ports.body))
        rng.shuffle(l3_cands)

        for l3_op, port in l3_cands[:max_step_retries]:
            try:
                raw_em = l3_op.emit(rng, port)
                if not isinstance(raw_em, OpEmission):
                    _log_attempt("L3", l3_op.op_id, False, "bad_return")
                    continue
                r_em, _, claimed = rename_emission_symbols(raw_em, base_state["used_names"])
                assert isinstance(r_em, OpEmission)
            except Exception as exc:
                _log_attempt("L3", l3_op.op_id, False, f"emit:{type(exc).__name__}")
                continue

            cand_lin = dict(base_state["lin"])
            cand_lin.update(r_em.linear_params)
            cand_aux = dict(base_state["aux"])
            cand_aux.update(r_em.aux_params)
            cand_derived = list(base_state["derived"]) + list(r_em.derived_exprs)
            cand_stmts = list(base_state["stmts"]) + list(r_em.stmts)
            cand_code = assemble_code(cand_lin, cand_aux, cand_derived, cand_stmts, precision=3)

            hyg_ok, _ = check_hygiene(cand_code, list(cand_lin.keys()))
            if not hyg_ok:
                _log_attempt("L3", l3_op.op_id, False, "hygiene")
                continue

            cand_res = exec_cadquery_isolated(cand_code, timeout=timeout_s, keep_shape=True)
            if cand_res.faces > max_faces:
                _log_attempt("L3", l3_op.op_id, False, f"max_faces:{cand_res.faces}")
                continue
            delta_ok, delta_msg = _geometric_delta_ok(base_state["res"], cand_res, is_l3=True)
            if not delta_ok or cand_res.shape is None:
                _log_attempt("L3", l3_op.op_id, False, delta_msg)
                continue

            _log_attempt("L3", l3_op.op_id, True, "ok")
            base_state["lin"] = cand_lin
            base_state["aux"] = cand_aux
            base_state["derived"] = cand_derived
            base_state["stmts"] = cand_stmts
            base_state["used_names"] = base_state["used_names"] | claimed
            base_state["res"] = cand_res
            base_state["ops_used"].append({
                "layer": "L3",
                "op_id": l3_op.op_id,
                "port": port.selector if isinstance(port, EdgePort) else "body_mirror",
                "delta": delta_msg,
                "faces": cand_res.faces,
            })
            break

    # ---------- Stage 4: Exact r100 Normalization & Final Verification ----------
    if run_r100:
        final_code, final_lin, final_res, r100_rep = normalize_program_r100(
            base_state["lin"],
            base_state["aux"],
            base_state["derived"],
            base_state["stmts"],
            target_radius=100.0,
            timeout=timeout_s,
            precomputed_raw_res=base_state["res"],
        )
        if not r100_rep.get("ok"):
            return None
    else:
        final_lin = dict(base_state["lin"])
        final_code = assemble_code(
            final_lin, base_state["aux"], base_state["derived"], base_state["stmts"], precision=2
        )
        final_res = base_state["res"]
        r100_rep = {"ok": True, "skipped": True}

    return CompiledProgram(
        code=final_code,
        linear_params=list(final_lin.keys()),
        aux_params=list(base_state["aux"].keys()),
        derived_vars=[lhs for lhs, _ in base_state["derived"]],
        ops_used=base_state["ops_used"],
        r100_report=r100_rep,
        exec_result=final_res,
        metrics={
            "faces": final_res.faces,
            "edges": final_res.edges,
            "vol": float(final_res.vol),
            "area": float(final_res.area),
            "r100_rel_err": r100_rep.get("r100_rel_err"),
            "datum_origin_gap": r100_rep.get("datum_origin_gap"),
        },
    )
