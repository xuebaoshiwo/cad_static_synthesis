"""Core protocol dataclasses, OP_META validation, and module loader for TopoOp-CAD."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import importlib.util
import keyword
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Callable

Vec3 = tuple[float, float, float]

VALID_LAYERS: tuple[str, ...] = ("L0", "L1", "L2", "L3")
VALID_L0_KINDS: tuple[str, ...] = ("profile_2d", "path_3d")
VALID_L1_CONSUMES: tuple[str | None, ...] = (
    None,
    "profile_1",
    "profile_2_loft",
    "profile_and_path",
    "profile_2_intersect",
)
VALID_L2_PORTS: tuple[str, ...] = (
    "planar",
    "body_shell",
    "body_oblique",
    "body_radial",
    "body_cross_axis",
    "body_sculpt",
)
VALID_L3_PORTS: tuple[str, ...] = ("edge", "body_mirror")

_IDENT_RE = re.compile(r"^[a-z][a-z0-9_]{1,15}$")
_OP_ID_RE = re.compile(r"^[a-z][a-z0-9_]{2,63}$")


@dataclass
class PlanarPort:
    """Verified planar face attachment port extracted live from OCC."""

    port_id: str
    selector: str
    wp_expr: str
    cardinal_label: str
    origin: Vec3
    x_dir: Vec3
    y_dir: Vec3
    normal: Vec3
    inscribed_r: float
    span_u: float
    span_v: float
    depth_avail: float
    area: float
    sym_hints: dict[str, str | None] = field(default_factory=dict)

    @property
    def half_u(self) -> float:
        return 0.5 * self.span_u

    @property
    def half_v(self) -> float:
        return 0.5 * self.span_v


@dataclass
class EdgePort:
    """Verified edge-group finishing port extracted live from OCC."""

    port_id: str
    selector: str
    sel_str: str
    edge_count: int
    min_edge_len: float
    max_safe_r: float
    geom_types: tuple[str, ...] = ()
    alt_selector: str | None = None
    alt_sel_str: str | None = None
    alt_max_safe_r: float = 0.0


@dataclass
class BodyPort:
    """Global solid envelope and structural affordance port extracted live from OCC."""

    xmin: float
    xmax: float
    ymin: float
    ymax: float
    zmin: float
    zmax: float
    dx: float
    dy: float
    dz: float
    cx: float
    cy: float
    cz: float
    max_dim: float
    min_dim: float
    vol: float
    area: float
    faces: int
    is_cylindrical_like: bool = False
    primary_axis: str = "Z"
    outer_radius: float = 0.0
    shell_faces: list[str] = field(default_factory=list)
    mirror_planes: list[str] = field(default_factory=list)
    sym_hints: dict[str, str | None] = field(default_factory=dict)


@dataclass
class PortBundle:
    """Complete live port inventory extracted from an OCC solid."""

    planar: list[PlanarPort] = field(default_factory=list)
    edges: list[EdgePort] = field(default_factory=list)
    body: BodyPort | None = None

    def best_planar(
        self,
        *,
        preferred_labels: tuple[str, ...] | None = None,
        min_r: float = 2.0,
        min_depth: float = 1.0,
    ) -> list[PlanarPort]:
        cands = [
            p for p in self.planar
            if p.inscribed_r >= min_r and p.depth_avail >= min_depth
        ]
        if preferred_labels:
            pref = [p for p in cands if p.cardinal_label in preferred_labels]
            rest = [p for p in cands if p.cardinal_label not in preferred_labels]
            return pref + rest
        return cands

    def has_port_kind(self, kind: str) -> bool:
        if kind == "planar":
            return any(p.inscribed_r >= 2.0 and p.depth_avail >= 1.0 for p in self.planar)
        if kind == "edge":
            return len(self.edges) > 0
        if self.body is None:
            return False
        if kind == "body_shell":
            return len(self.body.shell_faces) > 0 and self.body.min_dim >= 5.0
        if kind == "body_mirror":
            return len(self.body.mirror_planes) > 0
        if kind in ("body_oblique", "body_radial", "body_cross_axis", "body_sculpt"):
            return True
        return False


@dataclass
class L0Emission:
    """Symbolic emission from an L0 2D closed profile or 3D sweep path operator."""

    kind: str  # "profile_2d" | "path_3d"
    op_id: str
    prefix: str
    linear_params: dict[str, float] = field(default_factory=dict)
    aux_params: dict[str, int | float] = field(default_factory=dict)
    derived_exprs: list[tuple[str, str]] = field(default_factory=list)
    wire_expr: str = ""
    setup_stmts: list[str] = field(default_factory=list)
    path_var: str = "sweep_path"
    path_stmts: list[str] = field(default_factory=list)
    start_plane: str = "XY"
    start_origin: Vec3 = (0.0, 0.0, 0.0)
    bbox_2d: tuple[float, float] = (40.0, 40.0)
    max_section_r: float = 12.0
    uses_math: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def clone(self) -> L0Emission:
        return L0Emission(
            kind=self.kind,
            op_id=self.op_id,
            prefix=self.prefix,
            linear_params=dict(self.linear_params),
            aux_params=dict(self.aux_params),
            derived_exprs=list(self.derived_exprs),
            wire_expr=self.wire_expr,
            setup_stmts=list(self.setup_stmts),
            path_var=self.path_var,
            path_stmts=list(self.path_stmts),
            start_plane=self.start_plane,
            start_origin=tuple(self.start_origin),
            bbox_2d=tuple(self.bbox_2d),
            max_section_r=float(self.max_section_r),
            uses_math=bool(self.uses_math),
            meta=dict(self.meta),
        )


@dataclass
class OpEmission:
    """Symbolic emission from an L1 body, L2 feature, or L3 finish operator."""

    layer: str  # "L1" | "L2" | "L3"
    op_id: str
    prefix: str
    linear_params: dict[str, float] = field(default_factory=dict)
    aux_params: dict[str, int | float] = field(default_factory=dict)
    derived_exprs: list[tuple[str, str]] = field(default_factory=list)
    stmts: list[str] = field(default_factory=list)
    sym_hints: dict[str, str | None] = field(default_factory=dict)
    uses_math: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def clone(self) -> OpEmission:
        return OpEmission(
            layer=self.layer,
            op_id=self.op_id,
            prefix=self.prefix,
            linear_params=dict(self.linear_params),
            aux_params=dict(self.aux_params),
            derived_exprs=list(self.derived_exprs),
            stmts=list(self.stmts),
            sym_hints=dict(self.sym_hints),
            uses_math=bool(self.uses_math),
            meta=dict(self.meta),
        )


@dataclass
class CompiledProgram:
    """Flattened, r100-normalized, verified CadQuery program composed from TopoOp layers."""

    code: str
    linear_params: list[str]
    aux_params: list[str] = field(default_factory=list)
    derived_vars: list[str] = field(default_factory=list)
    ops_used: list[dict[str, Any]] = field(default_factory=list)
    r100_report: dict[str, Any] = field(default_factory=dict)
    exec_result: Any = None
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class LoadedOperator:
    """Runtime handle for a validated TopoOp operator module."""

    op_id: str
    layer: str
    meta: dict[str, Any]
    emit: Callable[..., Any]
    module_path: str | None = None

    @property
    def kind(self) -> str | None:
        return self.meta.get("kind")

    @property
    def consumes_l0(self) -> str | None:
        return self.meta.get("consumes_l0")

    @property
    def requires_port(self) -> str | None:
        return self.meta.get("requires_port")

    @property
    def prefix(self) -> str:
        return str(self.meta.get("prefix", "op"))

    @property
    def min_inscribed_r(self) -> float:
        return float(self.meta.get("min_inscribed_r", 2.5))

    @property
    def category(self) -> str:
        return str(self.meta.get("category", ""))

    @property
    def preferred_edge_selectors(self) -> tuple[str, ...]:
        raw = self.meta.get("preferred_edge_selectors") or ()
        return tuple(str(x) for x in raw)


@dataclass
class OperatorLibrary:
    """Grouped collection of L0, L1, L2, and L3 operators ready for composition."""

    l0_profiles: list[LoadedOperator] = field(default_factory=list)
    l0_paths: list[LoadedOperator] = field(default_factory=list)
    l1_bodies: list[LoadedOperator] = field(default_factory=list)
    l2_features: list[LoadedOperator] = field(default_factory=list)
    l3_finishes: list[LoadedOperator] = field(default_factory=list)

    @classmethod
    def from_operators(cls, ops: list[LoadedOperator]) -> OperatorLibrary:
        lib = cls()
        for op in ops:
            lib.add(op)
        return lib

    def add(self, op: LoadedOperator) -> None:
        if op.layer == "L0":
            if op.kind == "profile_2d":
                self.l0_profiles.append(op)
            elif op.kind == "path_3d":
                self.l0_paths.append(op)
        elif op.layer == "L1":
            self.l1_bodies.append(op)
        elif op.layer == "L2":
            self.l2_features.append(op)
        elif op.layer == "L3":
            self.l3_finishes.append(op)

    def all_operators(self) -> list[LoadedOperator]:
        return (
            self.l0_profiles
            + self.l0_paths
            + self.l1_bodies
            + self.l2_features
            + self.l3_finishes
        )

    @classmethod
    def load_from_dir(cls, directory: str | Path) -> OperatorLibrary:
        base = Path(directory)
        ops: list[LoadedOperator] = []
        for path in sorted(base.rglob("*.py")):
            if path.name.startswith("_") or path.name.startswith("turn_"):
                continue
            try:
                loaded, _ = load_operator_module(path)
                ops.append(loaded)
            except Exception:
                continue
        return cls.from_operators(ops)


def validate_op_meta(meta: Any) -> tuple[bool, list[str]]:
    """Validate an operator module's OP_META dictionary against the TopoOp protocol."""
    issues: list[str] = []
    if not isinstance(meta, dict):
        return False, ["OP_META must be a dict"]

    op_id = meta.get("op_id")
    if not isinstance(op_id, str) or not _OP_ID_RE.match(op_id):
        issues.append(f"invalid op_id: {op_id!r} (expected lowercase snake_case, 3-64 chars)")

    layer = meta.get("layer")
    if layer not in VALID_LAYERS:
        issues.append(f"invalid layer: {layer!r} (expected one of {VALID_LAYERS})")

    prefix = meta.get("prefix")
    if (
        not isinstance(prefix, str)
        or not _IDENT_RE.match(prefix)
        or keyword.iskeyword(prefix)
        or prefix in ("cq", "math", "result", "op", "var")
    ):
        issues.append(
            f"invalid prefix: {prefix!r} (expected short semantic identifier like 'boss', 'rib', 'lobe')"
        )

    desc = meta.get("description")
    if not isinstance(desc, str) or len(desc.strip()) < 6:
        issues.append("OP_META['description'] must be a concise engineering description (>= 6 chars)")

    if layer == "L0":
        kind = meta.get("kind")
        if kind not in VALID_L0_KINDS:
            issues.append(f"L0 invalid kind: {kind!r} (expected one of {VALID_L0_KINDS})")
    elif layer == "L1":
        consumes = meta.get("consumes_l0", None)
        if consumes not in VALID_L1_CONSUMES:
            issues.append(f"L1 invalid consumes_l0: {consumes!r} (expected one of {VALID_L1_CONSUMES})")
    elif layer == "L2":
        req = meta.get("requires_port")
        if req not in VALID_L2_PORTS:
            issues.append(f"L2 invalid requires_port: {req!r} (expected one of {VALID_L2_PORTS})")
    elif layer == "L3":
        req = meta.get("requires_port")
        if req not in VALID_L3_PORTS:
            issues.append(f"L3 invalid requires_port: {req!r} (expected one of {VALID_L3_PORTS})")

    return len(issues) == 0, issues


def load_operator_module(module_path_or_source: str | Path) -> tuple[LoadedOperator, Path | None]:
    """Load and validate a TopoOp operator module from a file path or Python source string."""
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
            mode="w", suffix=".py", prefix="topoop_mod_", delete=False, encoding="utf-8"
        )
        fd.write(source)
        fd.close()
        mod_path = Path(fd.name)
        tmp_path = mod_path

    tag = hashlib.sha1(f"{mod_path}:{mod_path.stat().st_mtime_ns}".encode()).hexdigest()[:12]
    mod_name = f"_topoop_loaded_{tag}"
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

    if not hasattr(mod, "OP_META"):
        raise AttributeError("Operator module missing required dict `OP_META`")
    ok, issues = validate_op_meta(mod.OP_META)
    if not ok:
        raise ValueError("Invalid OP_META: " + "; ".join(issues))

    if not hasattr(mod, "emit") or not callable(mod.emit):
        raise AttributeError("Operator module missing required callable `emit(...)`")

    meta = dict(mod.OP_META)
    loaded = LoadedOperator(
        op_id=str(meta["op_id"]),
        layer=str(meta["layer"]),
        meta=meta,
        emit=mod.emit,
        module_path=str(mod_path) if tmp_path is None else None,
    )
    return loaded, tmp_path
