"""DesignDAG representation and idiomatic CadQuery code realizer."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
import io
import math
import re
import tokenize


def format_number(value: float | int, kind: str = "linear", precision: int = 2) -> str:
    """Format a numeric parameter without trailing `.00` noise or `-0.0`."""
    if isinstance(value, bool):
        raise ValueError("boolean value is not a numeric parameter")
    if kind == "count" or (isinstance(value, int) and not isinstance(value, float)):
        return str(int(round(value)))
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"non-finite parameter value: {value!r}")
    if precision < 0 or precision > 6:
        raise ValueError(f"unsupported precision: {precision}")
    rounded = round(fval, precision)
    if abs(rounded) < 10.0 ** (-(precision + 2)):
        rounded = 0.0
    text = f"{rounded:.{precision}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("", "-0"):
        return "0"
    return text


def format_float_literal(value: float, precision: int = 2) -> str:
    """Convenience wrapper for formatting inline float literals cleanly."""
    return format_number(value, kind="linear", precision=precision)


@dataclass
class ParamSpec:
    name: str
    value: float | int
    kind: str = "linear"  # "linear" | "angle" | "count" | "ratio"
    precision: int = 2

    def __post_init__(self) -> None:
        if not self.name.isidentifier():
            raise ValueError(f"Invalid parameter name: {self.name!r}")
        if self.kind not in {"linear", "angle", "count", "ratio"}:
            raise ValueError(f"Invalid parameter kind: {self.kind!r}")
        if self.kind == "count":
            self.value = int(round(self.value))
        else:
            self.value = float(self.value)


@dataclass
class DerivedSpec:
    name: str
    expr: str

    def __post_init__(self) -> None:
        if not self.name.isidentifier():
            raise ValueError(f"Invalid derived name: {self.name!r}")


@dataclass
class HelperDef:
    name: str
    source: str

    def __post_init__(self) -> None:
        if self.name == "build_part":
            raise ValueError("Helper function 'build_part' is forbidden")
        if not self.name.isidentifier():
            raise ValueError(f"Invalid helper name: {self.name!r}")


@dataclass
class StageBlock:
    stage_id: str
    op_tags: list[str]
    stmts: list[str]
    out_var: str


@dataclass
class DesignDAG:
    regime: str
    family_tag: str
    params: list[ParamSpec] = field(default_factory=list)
    derived: list[DerivedSpec] = field(default_factory=list)
    helpers: list[HelperDef] = field(default_factory=list)
    stages: list[StageBlock] = field(default_factory=list)
    imports: set[str] = field(default_factory=set)
    final_var: str = "result"

    def clone(self) -> "DesignDAG":
        return DesignDAG(
            regime=self.regime,
            family_tag=self.family_tag,
            params=[ParamSpec(p.name, p.value, p.kind, p.precision) for p in self.params],
            derived=[DerivedSpec(d.name, d.expr) for d in self.derived],
            helpers=[HelperDef(h.name, h.source) for h in self.helpers],
            stages=[
                StageBlock(s.stage_id, list(s.op_tags), list(s.stmts), s.out_var)
                for s in self.stages
            ],
            imports=set(self.imports),
            final_var=self.final_var,
        )

    def get_param(self, name: str) -> ParamSpec:
        for p in self.params:
            if p.name == name:
                return p
        raise KeyError(name)

    def add_param(
        self,
        name: str,
        value: float | int,
        kind: str = "linear",
        precision: int = 2,
    ) -> str:
        for p in self.params:
            if p.name == name:
                return p.name
        self.params.append(ParamSpec(name, value, kind, precision))
        return name

    def add_derived(self, name: str, expr: str) -> str:
        for d in self.derived:
            if d.name == name:
                return d.name
        self.derived.append(DerivedSpec(name, expr))
        return name

    def add_helper(self, helper: HelperDef) -> None:
        if helper.name == "build_part":
            raise ValueError("Helper function 'build_part' is forbidden")
        if any(h.name == helper.name for h in self.helpers):
            return
        self.helpers.append(helper)


class NameRegistry:
    """Collision-free variable and helper name allocator for CompoBRep composition."""

    _RESERVED = frozenset({
        "cq", "math", "result", "build_part",
        "True", "False", "None", "and", "or", "not", "in", "is",
        "for", "while", "if", "elif", "else", "def", "class", "return",
        "import", "from", "as", "with", "try", "except", "finally",
        "lambda", "pass", "break", "continue", "yield", "del", "global",
        "nonlocal", "assert", "raise", "sum", "min", "max", "len", "range",
        "abs", "round", "int", "float", "list", "tuple", "dict", "set",
    })

    _SEMANTIC_PREFIXES = (
        "side", "upper", "rear", "aux", "lower", "front", "inner", "outer", "alt", "sub",
    )

    def __init__(self, initial: set[str] | None = None) -> None:
        self._used: set[str] = set(self._RESERVED)
        if initial:
            self._used.update(initial)

    def claim(self, preferred: str) -> str:
        clean = re.sub(r"[^a-zA-Z0-9_]", "_", preferred).strip("_")
        if not clean or clean[0].isdigit():
            clean = f"p_{clean}" if clean else "var"
        if clean not in self._used:
            self._used.add(clean)
            return clean
        for prefix in self._SEMANTIC_PREFIXES:
            if clean.startswith(f"{prefix}_"):
                continue
            cand = f"{prefix}_{clean}"
            if cand not in self._used:
                self._used.add(cand)
                return cand
        idx = 2
        while f"{clean}_{idx}" in self._used:
            idx += 1
        name = f"{clean}_{idx}"
        self._used.add(name)
        return name

    def alloc(self, preferred: str) -> str:
        """Alias for claim(), useful for module authors."""
        return self.claim(preferred)

    def fresh(self, prefix: str = "s") -> str:
        clean = re.sub(r"[^a-zA-Z0-9_]", "_", prefix).strip("_") or "v"
        if clean[0].isdigit():
            clean = f"v_{clean}"
        if clean not in self._used:
            self._used.add(clean)
            return clean
        for sem in self._SEMANTIC_PREFIXES:
            if clean.startswith(f"{sem}_"):
                continue
            cand = f"{sem}_{clean}"
            if cand not in self._used:
                self._used.add(cand)
                return cand
        idx = 2
        while f"{clean}_{idx}" in self._used:
            idx += 1
        name = f"{clean}_{idx}"
        self._used.add(name)
        return name

    def mark_used(self, name: str) -> None:
        self._used.add(name)


def _strip_comments_from_source(source: str) -> str:
    """Remove Python `#` comments while preserving exact formatting and literals."""
    lines = source.splitlines(keepends=True)
    if not lines:
        return source
    comment_spans: dict[int, int] = {}
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.COMMENT:
            row, col = tok.start
            comment_spans[row - 1] = col
    out: list[str] = []
    for idx, line in enumerate(lines):
        if idx in comment_spans:
            col = comment_spans[idx]
            stripped = line[:col].rstrip()
            if stripped:
                out.append(stripped + "\n")
        else:
            out.append(line)
    return "".join(out)


def _strip_docstrings_and_validate(tree: ast.Module, *, strip_comments: bool) -> None:
    """Check forbidden constructs and ensure no docstrings remain when stripping."""
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "build_part":
            raise ValueError("Forbidden function definition 'build_part'")
        if isinstance(node, ast.Attribute) and node.attr == "sketch":
            raise ValueError("Forbidden '.sketch()' call in generated code")
        if strip_comments:
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
                raise ValueError("Forbidden 'print()' call in generated code")
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.body and isinstance(node.body[0], ast.Expr):
                    val = node.body[0].value
                    if isinstance(val, ast.Constant) and isinstance(val.value, str):
                        raise ValueError("Docstring found in generated code")


def _uses_name(body_text: str, symbol: str) -> bool:
    try:
        tree = ast.parse(body_text)
    except SyntaxError:
        return re.search(rf"\b{re.escape(symbol)}\b", body_text) is not None
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == symbol:
            return True
    return False


def _coalesce_sequential_body_vars(stmts: list[str], final_var: str) -> tuple[list[str], str]:
    """Collapse linear `body_1 -> body_2 -> body_3` chains into in-place `body = ...` reassignment.

    Only collapses when a `body_k` variable is never loaded after the next `body_m` assignment,
    guaranteeing exact semantic preservation.
    """
    if not stmts:
        return stmts, final_var
    pattern = re.compile(r"^body_\d+$")
    joined = "\n".join(stmts)
    try:
        tree = ast.parse(joined)
    except SyntaxError:
        return stmts, final_var

    has_plain_body = any(
        isinstance(n, ast.Name) and n.id == "body"
        for n in ast.walk(tree)
    )
    if has_plain_body:
        return stmts, final_var

    body_defs: list[tuple[int, str]] = []
    for idx, node in enumerate(tree.body):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and pattern.match(node.targets[0].id)
        ):
            body_defs.append((idx, node.targets[0].id))
    if not body_defs:
        return stmts, final_var

    last_load_stmt: dict[str, int] = {}
    for idx, node in enumerate(tree.body):
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and pattern.match(sub.id):
                last_load_stmt[sub.id] = idx

    rename_set: set[str] = set()
    active_var: str | None = None
    for def_idx, var_name in body_defs:
        if active_var is not None and active_var != var_name:
            if last_load_stmt.get(active_var, -1) > def_idx:
                return stmts, final_var
        rename_set.add(var_name)
        active_var = var_name

    if pattern.match(final_var) and final_var not in rename_set:
        return stmts, final_var

    out_stmts: list[str] = []
    for stmt in stmts:
        try:
            tokens = list(tokenize.generate_tokens(io.StringIO(stmt).readline))
            rebuilt_parts: list[str] = []
            lines_s = stmt.splitlines(keepends=True)

            def _offset(pos: tuple[int, int]) -> int:
                row, col = pos
                return sum(len(lines_s[i]) for i in range(row - 1)) + col

            cursor = 0
            for tok in tokens:
                start_off = _offset(tok.start)
                end_off = _offset(tok.end)
                rebuilt_parts.append(stmt[cursor:start_off])
                if tok.type == tokenize.NAME and tok.string in rename_set:
                    rebuilt_parts.append("body")
                else:
                    rebuilt_parts.append(stmt[start_off:end_off])
                cursor = end_off
            rebuilt_parts.append(stmt[cursor:])
            out_stmts.append("".join(rebuilt_parts))
        except tokenize.TokenError:
            return stmts, final_var

    new_final = "body" if final_var in rename_set else final_var
    return out_stmts, new_final


def _rewrite_final_assignment(stmts: list[str], final_var: str) -> list[str]:
    """If the last statement is a simple assignment `final_var = <rhs>`, emit `result = <rhs>`."""
    if not stmts:
        return [f"result = {final_var}"]
    if final_var == "result":
        return list(stmts)
    last = stmts[-1].strip()
    try:
        mod = ast.parse(last)
    except SyntaxError:
        return list(stmts) + [f"result = {final_var}"]
    if (
        len(mod.body) == 1
        and isinstance(mod.body[0], ast.Assign)
        and len(mod.body[0].targets) == 1
        and isinstance(mod.body[0].targets[0], ast.Name)
        and mod.body[0].targets[0].id == final_var
    ):
        match = re.match(rf"^\s*{re.escape(final_var)}\s*=\s*(.+)$", last, re.DOTALL)
        if match:
            return list(stmts[:-1]) + [f"result = {match.group(1)}"]
    return list(stmts) + [f"result = {final_var}"]


def compile_dag(dag: DesignDAG, *, strip_comments: bool = True) -> str:
    """Compile a DesignDAG into clean, idiomatic, executable CadQuery Python code."""
    seen_params: set[str] = set()
    param_lines: list[str] = []
    for p in dag.params:
        if p.name in seen_params:
            continue
        seen_params.add(p.name)
        param_lines.append(f"{p.name} = {format_number(p.value, p.kind, p.precision)}")

    seen_derived: set[str] = set()
    derived_lines: list[str] = []
    for d in dag.derived:
        if d.name in seen_derived:
            continue
        seen_derived.add(d.name)
        derived_lines.append(f"{d.name} = {d.expr}")

    seen_helpers: set[str] = set()
    helper_blocks: list[str] = []
    for h in dag.helpers:
        if h.name == "build_part":
            raise ValueError("Helper function 'build_part' is forbidden")
        if h.name in seen_helpers:
            continue
        seen_helpers.add(h.name)
        src = h.source.strip("\n")
        if strip_comments:
            src = _strip_comments_from_source(src).strip("\n")
        helper_blocks.append(src)

    stage_stmts: list[str] = []
    for stage in dag.stages:
        raw_stage = "\n".join(s.rstrip() for s in stage.stmts if s.rstrip())
        if not raw_stage.strip():
            continue
        if strip_comments:
            raw_stage = _strip_comments_from_source(raw_stage).rstrip()
        if raw_stage.strip():
            stage_stmts.append(raw_stage)

    stage_stmts, effective_final = _coalesce_sequential_body_vars(stage_stmts, dag.final_var)
    stage_stmts = _rewrite_final_assignment(stage_stmts, effective_final)

    body_sections: list[str] = []
    if param_lines:
        body_sections.append("\n".join(param_lines))
    if derived_lines:
        body_sections.append("\n".join(derived_lines))
    for hb in helper_blocks:
        body_sections.append(hb)
    if stage_stmts:
        body_sections.append("\n".join(stage_stmts))
    body_text = "\n\n".join(body_sections) + "\n"

    import_lines: list[str] = ["import cadquery as cq"]
    candidate_imports = set(dag.imports)
    if _uses_name(body_text, "math"):
        candidate_imports.add("import math")
    extra_imports: list[str] = []
    for imp in sorted(candidate_imports):
        imp_s = imp.strip()
        if not imp_s or imp_s == "import cadquery as cq":
            continue
        if imp_s == "import math" and not _uses_name(body_text, "math"):
            continue
        extra_imports.append(imp_s)
    import_lines.extend(extra_imports)

    code = "\n".join(import_lines) + "\n\n" + body_text
    if strip_comments:
        code = _strip_comments_from_source(code)
    code = re.sub(r"\n{3,}", "\n\n", code.strip()) + "\n"

    tree = ast.parse(code)
    _strip_docstrings_and_validate(tree, strip_comments=strip_comments)
    return code
