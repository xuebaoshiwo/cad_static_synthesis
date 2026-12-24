"""Canonical intrinsic B-Rep & AST descriptors, 32^3 voxelization, O_h-48 IoU,
Hard-80 v2 tier classification, and MAP-Elites behavioral cell mapping.

Definitions match the team's canonical scripts:
- /shared/datasets/grabcad_hard80_v2_20261219/build_stage12_broad.py
- /shared/datasets/grabcad_hard80_v2_20261219/select_hard80_v2.py
- /home/ubuntu/ericd/leadcad_base/leadcad/benchmark/{grids,voxels,code_features}.py
"""
from __future__ import annotations

import ast
import builtins
import hashlib
import io
import itertools
import keyword
import os
import sys
import tokenize
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

_LEADCAD_BASE = os.environ.get("LEADCAD_BASE_ROOT", "/home/ubuntu/ericd/leadcad_base")
if _LEADCAD_BASE not in sys.path and Path(_LEADCAD_BASE).is_dir():
    sys.path.insert(0, _LEADCAD_BASE)

SURF_TYPES: tuple[str, ...] = (
    "plane", "cylinder", "cone", "sphere", "torus", "bspline", "bezier", "other",
)

OPERATION_GROUPS: dict[str, frozenset[str]] = {
    name: frozenset(methods)
    for name, methods in {
        "extrude": {"extrude"},
        "cutBlind/cutThruAll": {"cutBlind", "cutThruAll"},
        "revolve": {"revolve"},
        "loft": {"loft"},
        "sweep": {"sweep", "sweep_multi"},
        "twistExtrude": {"twistExtrude"},
        "hole": {"hole"},
        "cbore/cskHole": {"cboreHole", "cskHole"},
        "fillet": {"fillet"},
        "chamfer": {"chamfer"},
        "shell": {"shell"},
        "union": {"union"},
        "cut": {"cut"},
        "intersect": {"intersect"},
        "split": {"split"},
        "rarray": {"rarray"},
        "polarArray": {"polarArray"},
        "mirror": {"mirror", "mirrorX", "mirrorY"},
        "box": {"box"},
        "cylinder": {"cylinder"},
        "sphere": {"sphere"},
        "cone": {"cone"},
        "torus": {"torus"},
        "wedge": {"wedge"},
        "text": {"text"},
        "circle": {"circle"},
        "rect": {"rect"},
        "polygon": {"polygon"},
        "slot2D": {"slot2D"},
        "polyline": {"polyline"},
        "lineTo": {"lineTo", "line", "hLine", "vLine", "hLineTo", "vLineTo"},
        "arc": {"threePointArc", "radiusArc", "tangentArcPoint", "sagittaArc"},
        "spline": {"spline", "splineApprox"},
        "ellipse": {"ellipse", "ellipseArc"},
        "parametricCurve": {"parametricCurve", "parametricSurface"},
        "sketch": {"sketch", "placeSketch"},
        "offset2D": {"offset2D"},
        "pushPoints": {"pushPoints"},
        "transformed": {"transformed"},
    }.items()
}

_KEPT_NAMES = frozenset(keyword.kwlist) | frozenset(dir(builtins)) | {
    "cq", "cadquery", "math", "np", "numpy", "self",
}
_DROPPED_TOKENS = {
    tokenize.COMMENT,
    tokenize.NL,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.ENCODING,
    tokenize.ENDMARKER,
}
_OPEN_BRACKETS = {"(", "[", "{"}
_CLOSE_BRACKETS = {")", "]", "}"}
_MAX_KEPT_STRING = 16
_NON_CQ_MODULES = frozenset({"math", "np", "numpy", "os", "sys", "re", "json", "random", "itertools"})

# Hard-80 v2 tier names in canonical order
HARD80_TIERS: tuple[str, ...] = (
    "01_oblique_multi_axis",
    "02_freeform_loft_spline",
    "03_sweep_torus_manifold",
    "04_revolve_spoked_hub",
    "05_shell_cavity_housing",
    "06_multiview_sculpt",
    "07_prismatic_3axis_mech",
    "08_hybrid_rare_ops",
)


# --------------------------------------------------------------------------- shape loading

def _coerce_ocp_shape(shape_or_step_path: Any) -> Any | None:
    """Return an OCP TopoDS_Shape from a STEP path, cq.Workplane, cq.Shape, or TopoDS_Shape."""
    if isinstance(shape_or_step_path, (str, Path)):
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.STEPControl import STEPControl_Reader

        path = Path(shape_or_step_path)
        if not path.is_file():
            return None
        reader = STEPControl_Reader()
        if reader.ReadFile(str(path)) != IFSelect_RetDone:
            return None
        reader.TransferRoots()
        return reader.OneShape()

    # cq.Workplane
    if hasattr(shape_or_step_path, "val") and callable(shape_or_step_path.val):
        try:
            val = shape_or_step_path.val()
            if hasattr(val, "wrapped"):
                return val.wrapped
            return val
        except Exception:
            return None

    # cq.Shape
    if hasattr(shape_or_step_path, "wrapped"):
        return shape_or_step_path.wrapped

    # Raw OCP TopoDS_Shape
    return shape_or_step_path


def aspect_bucket_of(min_ext: float) -> str:
    if min_ext < 0.15:
        return "thin"
    if min_ext < 0.40:
        return "medium"
    return "blocky"


# --------------------------------------------------------------------------- B-Rep descriptors

def extract_brep_descriptors(shape_or_step_path: Any) -> dict[str, Any] | None:
    """Extract canonical intrinsic B-Rep descriptors matching ``build_stage12_broad.py``.

    Returns ``None`` if the STEP fails to load, does not have exactly 1 solid, fails
    ``BRepCheck_Analyzer``, or has non-positive volume/surface area.
    """
    try:
        from OCP.Bnd import Bnd_Box
        from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
        from OCP.BRepBndLib import BRepBndLib
        from OCP.BRepCheck import BRepCheck_Analyzer
        from OCP.BRepGProp import BRepGProp
        from OCP.GeomAbs import (
            GeomAbs_BezierSurface,
            GeomAbs_BSplineSurface,
            GeomAbs_Circle,
            GeomAbs_Cone,
            GeomAbs_Cylinder,
            GeomAbs_Line,
            GeomAbs_Plane,
            GeomAbs_Sphere,
            GeomAbs_Torus,
        )
        from OCP.GProp import GProp_GProps
        from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID, TopAbs_WIRE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS

        shape = _coerce_ocp_shape(shape_or_step_path)
        if shape is None:
            return None

        n_solids = 0
        exp_s = TopExp_Explorer(shape, TopAbs_SOLID)
        while exp_s.More():
            n_solids += 1
            exp_s.Next()
        if n_solids != 1:
            return None

        if not BRepCheck_Analyzer(shape).IsValid():
            return None

        vp = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, vp)
        vol = float(vp.Mass())
        sp = GProp_GProps()
        BRepGProp.SurfaceProperties_s(shape, sp)
        area = float(sp.Mass())
        if not np.isfinite(vol) or not np.isfinite(area) or vol <= 0.0 or area <= 0.0:
            return None

        bb = Bnd_Box()
        BRepBndLib.Add_s(shape, bb)
        xmin, ymin, zmin, xmax, ymax, zmax = bb.Get()
        dx = max(xmax - xmin, 1e-9)
        dy = max(ymax - ymin, 1e-9)
        dz = max(zmax - zmin, 1e-9)
        max_dim = max(dx, dy, dz)
        extents = sorted([dx / max_dim, dy / max_dim, dz / max_dim], reverse=True)
        min_ext = float(extents[2])

        solid_fill = vol / max(dx * dy * dz, 1e-12)
        cube_fill = vol / max(max_dim ** 3, 1e-12)
        t_eff = 2.0 * vol / max(area * max_dim, 1e-12)

        surf_map = {
            GeomAbs_Plane: 0,
            GeomAbs_Cylinder: 1,
            GeomAbs_Cone: 2,
            GeomAbs_Sphere: 3,
            GeomAbs_Torus: 4,
            GeomAbs_BSplineSurface: 5,
            GeomAbs_BezierSurface: 6,
        }
        surf_hist = [0] * len(SURF_TYPES)
        dirs: set[tuple[int, int, int]] = set()
        dir_areas: dict[Any, float] = {}
        card_areas = [0.0, 0.0, 0.0]
        total_area = oblique_area = ff_area = curved_area = 0.0
        n_faces = n_wires = 0

        exp_f = TopExp_Explorer(shape, TopAbs_FACE)
        while exp_f.More():
            face = TopoDS.Face_s(exp_f.Current())
            n_faces += 1
            ew = TopExp_Explorer(face, TopAbs_WIRE)
            while ew.More():
                n_wires += 1
                ew.Next()

            gp = GProp_GProps()
            BRepGProp.SurfaceProperties_s(face, gp)
            fa = max(float(gp.Mass()), 0.0)
            total_area += fa

            surf = BRepAdaptor_Surface(face, True)
            st = surf.GetType()
            surf_hist[surf_map.get(st, 7)] += 1
            d = None
            if st == GeomAbs_Plane:
                ax = surf.Plane().Axis().Direction()
                d = (ax.X(), ax.Y(), ax.Z())
            elif st == GeomAbs_Cylinder:
                ax = surf.Cylinder().Axis().Direction()
                d = (ax.X(), ax.Y(), ax.Z())
                curved_area += fa
            elif st == GeomAbs_Cone:
                ax = surf.Cone().Axis().Direction()
                d = (ax.X(), ax.Y(), ax.Z())
                curved_area += fa
            elif st in (GeomAbs_Sphere, GeomAbs_Torus):
                curved_area += fa
            else:
                ff_area += fa
                curved_area += fa

            if d is not None:
                v = np.array(d, dtype=np.float64)
                nrm = float(np.linalg.norm(v))
                if nrm > 1e-9:
                    v /= nrm
                    for c in v:
                        if abs(c) > 1e-3:
                            if c < 0:
                                v = -v
                            break
                    key = tuple(int(x) for x in np.round(v * 6).astype(int))
                    dirs.add(key)
                    dir_areas[key] = dir_areas.get(key, 0.0) + fa
                    if float(np.max(np.abs(v))) < 0.985:
                        oblique_area += fa
                    else:
                        card_areas[int(np.argmax(np.abs(v)))] += fa
            else:
                key_ff = ("ff", int(st))
                dir_areas[key_ff] = dir_areas.get(key_ff, 0.0) + fa

            exp_f.Next()

        tot_da = sum(dir_areas.values())
        probs = np.array([v / max(tot_da, 1e-12) for v in dir_areas.values() if v > 0.0], dtype=np.float64)
        h_dir = float(-np.sum(probs * np.log2(probs))) if len(probs) else 0.0
        dom_axis = float(max(card_areas) / max(total_area, 1e-12))

        n_edges = ff_edges = 0
        exp_e = TopExp_Explorer(shape, TopAbs_EDGE)
        while exp_e.More():
            edge = TopoDS.Edge_s(exp_e.Current())
            ct = BRepAdaptor_Curve(edge).GetType()
            n_edges += 1
            if ct not in (GeomAbs_Line, GeomAbs_Circle):
                ff_edges += 1
            exp_e.Next()

        curved_faces = int(sum(surf_hist[1:]))
        ff_faces = int(surf_hist[5] + surf_hist[6] + surf_hist[7])
        torus_faces = int(surf_hist[4])
        n_stypes = int(sum(1 for x in surf_hist if x > 0))

        return {
            "solids": n_solids,
            "faces": int(n_faces),
            "edges": int(n_edges),
            "n_inner_wires": int(max(0, n_wires - n_faces)),
            "vol": float(vol),
            "area": float(area),
            "max_dim": float(max_dim),
            "extents": [round(float(x), 5) for x in extents],
            "min_ext": float(min_ext),
            "aspect_bucket": aspect_bucket_of(min_ext),
            "solid_fill": round(float(solid_fill), 5),
            "cube_fill": round(float(cube_fill), 5),
            "t_eff": round(float(t_eff), 6),
            "surf_hist": [int(x) for x in surf_hist],
            "n_stypes": n_stypes,
            "curved_faces": curved_faces,
            "curved_ratio": round(curved_faces / max(n_faces, 1), 5),
            "ff_faces": ff_faces,
            "torus_faces": torus_faces,
            "ff_area": round(ff_area / max(total_area, 1e-12), 5),
            "curved_area": round(curved_area / max(total_area, 1e-12), 5),
            "oblique_area": round(oblique_area / max(total_area, 1e-12), 5),
            "n_dirs": int(len(dirs)),
            "h_dir": round(h_dir, 5),
            "dom_axis": round(dom_axis, 5),
            "ff_edge": round(ff_edges / max(n_edges, 1), 5),
        }
    except Exception:
        return None


# --------------------------------------------------------------------------- voxelization & O_h-48 IoU

def _shape_to_trimesh(shape: Any, linear_deflection: float | None = None) -> Any | None:
    import trimesh
    from OCP.Bnd import Bnd_Box
    from OCP.BRep import BRep_Tool
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    bbox = Bnd_Box()
    BRepBndLib.Add_s(shape, bbox)
    xmin, ymin, zmin, xmax, ymax, zmax = bbox.Get()
    size = max(xmax - xmin, ymax - ymin, zmax - zmin)
    if size <= 1e-12 or not np.isfinite(size):
        return None
    if linear_deflection is None:
        linear_deflection = size * 0.01
    BRepMesh_IncrementalMesh(shape, linear_deflection)

    vertices, faces_arr, voff = [], [], 0
    exp_f = TopExp_Explorer(shape, TopAbs_FACE)
    while exp_f.More():
        face = TopoDS.Face_s(exp_f.Current())
        loc = face.Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None and tri.NbNodes() > 0 and tri.NbTriangles() > 0:
            trsf = loc.Transformation()
            fv = np.array(
                [
                    [
                        tri.Node(i).Transformed(trsf).X(),
                        tri.Node(i).Transformed(trsf).Y(),
                        tri.Node(i).Transformed(trsf).Z(),
                    ]
                    for i in range(1, tri.NbNodes() + 1)
                ],
                dtype=np.float64,
            )
            ff = np.array(
                [[n - 1 for n in tri.Triangle(i).Get()] for i in range(1, tri.NbTriangles() + 1)],
                dtype=np.int64,
            )
            vertices.append(fv)
            faces_arr.append(ff + voff)
            voff += len(fv)
        exp_f.Next()
    if not vertices:
        return None
    mesh = trimesh.Trimesh(vertices=np.vstack(vertices), faces=np.vstack(faces_arr))
    mesh.merge_vertices()
    return mesh


def _surface_occupancy_fallback(mesh: Any, resolution: int, *, density: float = 24.0,
                                min_samples: int = 20_000, max_samples: int = 3_000_000,
                                seed: int = 0) -> np.ndarray:
    import scipy.ndimage as ndi
    import trimesh

    pitch = 1.0 / resolution
    count = int(min(max_samples, max(min_samples, mesh.area / pitch ** 2 * density)))
    points, _ = trimesh.sample.sample_surface(mesh, count, seed=seed)
    cells = np.floor((np.vstack([points, mesh.vertices]) + 0.5) / pitch).astype(np.int64) + 1
    cells = cells[np.all((cells >= 0) & (cells < resolution + 2), axis=1)]
    padded = np.zeros((resolution + 2,) * 3, bool)
    padded[cells[:, 0], cells[:, 1], cells[:, 2]] = True
    return ndi.binary_fill_holes(padded)[1:-1, 1:-1, 1:-1]


def voxelize_32(
    shape_or_step_path: Any,
    *,
    density: float = 24.0,
    min_samples: int = 20_000,
    max_samples: int = 3_000_000,
    seed: int = 0,
) -> np.ndarray | None:
    """Produce canonical normalized (32, 32, 32) uint8 occupancy grid in {0, 1}.

    Reuses ``leadcad.benchmark.voxels.surface_occupancy`` and
    ``leadcad.evaluation.metrics.voxels.normalize_to_own_box`` whenever importable.
    """
    try:
        try:
            from leadcad.benchmark.voxels import step_shape_and_mesh, surface_occupancy
            from leadcad.evaluation.metrics.voxels import normalize_to_own_box
            use_leadcad = True
        except Exception:
            use_leadcad = False

        if isinstance(shape_or_step_path, (str, Path)):
            path = Path(shape_or_step_path)
            if not path.is_file():
                return None
            if use_leadcad:
                solids, _faces, _sh, mesh = step_shape_and_mesh(str(path))
                if solids != 1:
                    return None
                norm = normalize_to_own_box(mesh)
                grid = surface_occupancy(norm, 32, density=density, min_samples=min_samples, max_samples=max_samples, seed=seed)
                return grid.astype(np.uint8)
            shape = _coerce_ocp_shape(path)
        else:
            shape = _coerce_ocp_shape(shape_or_step_path)

        if shape is None:
            return None
        mesh = _shape_to_trimesh(shape)
        if mesh is None or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            return None
        if use_leadcad:
            norm = normalize_to_own_box(mesh)
            grid = surface_occupancy(norm, 32, density=density, min_samples=min_samples, max_samples=max_samples, seed=seed)
        else:
            scale = float(np.max(mesh.extents))
            if scale <= 1e-9:
                return None
            norm = mesh.copy()
            norm.apply_translation(-mesh.bounds.mean(axis=0))
            norm.apply_scale(1.0 / scale)
            grid = _surface_occupancy_fallback(norm, 32, density=density, min_samples=min_samples, max_samples=max_samples, seed=seed)
        return grid.astype(np.uint8)
    except Exception:
        return None


@lru_cache(maxsize=4)
def _oh_perms(resolution: int = 32) -> np.ndarray:
    try:
        from leadcad.benchmark.grids import oh_symmetry_permutations
        return oh_symmetry_permutations(resolution)
    except Exception:
        proper, improper = [], []
        for perm in itertools.permutations((0, 1, 2)):
            for signs in itertools.product((1, -1), repeat=3):
                mat = np.zeros((3, 3), dtype=np.int8)
                for row, (col, sgn) in enumerate(zip(perm, signs)):
                    mat[row, col] = sgn
                if int(round(np.linalg.det(mat))) == 1:
                    proper.append(mat)
                else:
                    improper.append(mat)
        mats = np.stack(proper + improper)
        coords = np.meshgrid(np.arange(resolution), np.arange(resolution), np.arange(resolution), indexing="ij")
        dst = np.stack([c.reshape(-1) for c in coords], axis=0)
        perms = []
        for mat in mats:
            rt = mat.T
            src = np.empty_like(dst)
            for axis in range(3):
                col = int(np.flatnonzero(rt[axis])[0])
                sgn = int(rt[axis, col])
                src[axis] = dst[col] if sgn == 1 else (resolution - 1 - dst[col])
            perms.append(((src[0] * resolution + src[1]) * resolution + src[2]).astype(np.int64))
        return np.stack(perms)


def _flatten_grids32(grids: Any) -> np.ndarray:
    arr = np.asarray(grids)
    if arr.ndim == 1:
        if arr.size == 4096 and arr.dtype == np.uint8:
            arr = np.unpackbits(arr[None, :], axis=1)
        elif arr.size == 32768:
            arr = arr[None, :]
        else:
            raise ValueError(f"Unsupported grid shape: {arr.shape}")
    elif arr.ndim == 3 and arr.shape == (32, 32, 32):
        arr = arr.reshape(1, 32768)
    elif arr.ndim == 4 and arr.shape[1:] == (32, 32, 32):
        arr = arr.reshape(len(arr), 32768)
    elif arr.ndim == 2 and arr.shape[1] == 4096 and arr.dtype == np.uint8:
        arr = np.unpackbits(arr, axis=1)
    elif arr.ndim == 2 and arr.shape[1] == 32768:
        pass
    else:
        raise ValueError(f"Unsupported grids shape: {arr.shape}")
    return (arr > 0).astype(np.float32)


def compute_oh48_max_iou_matrix(grids_a: Any, grids_b: Any, *, chunk_a: int = 32) -> np.ndarray:
    """Exact max IoU over the 48-element O_h symmetry group between two sets of 32^3 grids.

    Accepts (N, 32, 32, 32), (N, 32768), or bit-packed uint8 (N, 4096) arrays.
    Returns float32 matrix of shape (N_a, N_b).
    """
    a = _flatten_grids32(grids_a)
    b = _flatten_grids32(grids_b)
    n_a, n_b = len(a), len(b)
    if n_a == 0 or n_b == 0:
        return np.zeros((n_a, n_b), dtype=np.float32)

    perms = _oh_perms(32)  # (48, 32768)
    ca = a.sum(axis=1)
    cb = b.sum(axis=1)
    out = np.zeros((n_a, n_b), dtype=np.float32)
    b_t = b.T  # (32768, n_b)

    for s in range(0, n_a, chunk_a):
        e = min(n_a, s + chunk_a)
        a_sub = a[s:e]
        ca_sub = ca[s:e]
        best = np.zeros((e - s, n_b), dtype=np.float32)
        for perm in perms:
            inter = a_sub[:, perm] @ b_t
            union = ca_sub[:, None] + cb[None, :] - inter
            np.maximum(best, inter / np.maximum(union, 1.0), out=best)
        out[s:e] = best
    return out


# --------------------------------------------------------------------------- code descriptors

def _docstring_lines(tree: ast.AST) -> set[int]:
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
                and first.end_lineno is not None
            ):
                lines.update(range(first.lineno, first.end_lineno + 1))
    return lines


def _skeleton_token_count(code: str, tree: ast.AST) -> int:
    """Exact match to ``leadcad.benchmark.code_features.canonical_streams`` skeleton length (stx)."""
    docstrings = _docstring_lines(tree)
    raw = [
        tok
        for tok in tokenize.generate_tokens(io.StringIO(code).readline)
        if tok.type not in _DROPPED_TOKENS
        and not (tok.type == tokenize.STRING and tok.start[0] in docstrings)
    ]
    skel_len = 0
    prev_semi = False
    for tok in raw:
        if tok.type == tokenize.NEWLINE:
            if skel_len > 0 and not prev_semi:
                skel_len += 1
                prev_semi = True
            continue
        skel_len += 1
        prev_semi = False
    return skel_len


class _TemplateCanonicalizer(ast.NodeTransformer):
    """Canonicalizes variable names, function/arg names, and numeric literals."""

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
        if node.id not in _KEPT_NAMES:
            node.id = "VAR"
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, (int, float, complex)) and not isinstance(node.value, bool):
            return ast.copy_location(ast.Constant(value=0), node)
        return node

    def visit_Expr(self, node: ast.Expr) -> ast.AST | None:
        # Drop pure docstring expressions
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return None
        return self.generic_visit(node)


def _canonical_template_ast_hash(tree: ast.AST) -> str:
    import copy

    cloned = copy.deepcopy(tree)
    canon = _TemplateCanonicalizer().visit(cloned)
    ast.fix_missing_locations(canon)
    return hashlib.sha256(ast.dump(canon, include_attributes=False).encode("utf-8")).hexdigest()


def _extract_op_sequence(tree: ast.AST) -> list[str]:
    calls: list[tuple[int, int, int, int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            # Skip math.* / np.* / stdlib utility calls
            if isinstance(node.func.value, ast.Name) and node.func.value.id in _NON_CQ_MODULES:
                continue
            calls.append((
                getattr(node, "end_lineno", getattr(node, "lineno", 0)) or 0,
                getattr(node, "end_col_offset", getattr(node, "col_offset", 0)) or 0,
                getattr(node, "lineno", 0) or 0,
                getattr(node, "col_offset", 0) or 0,
                node.func.attr,
            ))
    # Sort by call end position (execution order along fluent method chains: Workplane -> rect -> extrude)
    calls.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    return [c[4] for c in calls]


def extract_code_descriptors(code_str: str) -> dict[str, Any]:
    """Extract canonical AST and CadQuery API descriptors from a Python CAD script."""
    import re

    lines_list = code_str.splitlines()
    chars = len(code_str)
    lines = len(lines_list)
    nonempty_lines = sum(1 for ln in lines_list if ln.strip())

    has_comments = False
    raw_syntax_tokens = 0
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code_str).readline):
            if tok.type == tokenize.COMMENT:
                has_comments = True
            elif tok.type not in (
                tokenize.COMMENT,
                tokenize.NL,
                tokenize.NEWLINE,
                tokenize.INDENT,
                tokenize.DEDENT,
                tokenize.ENCODING,
                tokenize.ENDMARKER,
            ):
                if tok.string.strip():
                    raw_syntax_tokens += 1
    except Exception:
        pass

    try:
        tree = ast.parse(code_str)
        parse_ok = True
    except SyntaxError:
        tree = None
        parse_ok = False

    if tree is not None:
        try:
            syntax_tokens = _skeleton_token_count(code_str, tree)
        except Exception:
            syntax_tokens = raw_syntax_tokens

        has_def = any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in ast.walk(tree))
        has_for = any(isinstance(n, (ast.For, ast.AsyncFor)) for n in ast.walk(tree))
        raw_calls: dict[str, int] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                raw_calls[node.func.attr] = raw_calls.get(node.func.attr, 0) + 1
        ops = {
            group: sum(raw_calls.get(m, 0) for m in methods)
            for group, methods in OPERATION_GROUPS.items()
        }
        ops = {g: c for g, c in ops.items() if c > 0}
        op_count = int(sum(ops.values()))
        n_bools = int(sum(ops.get(k, 0) for k in ("union", "cut", "intersect")))
        canonical_ast_hash = _canonical_template_ast_hash(tree)
        op_seq = _extract_op_sequence(tree)
        op_bigrams = [f"{op_seq[i]}->{op_seq[i + 1]}" for i in range(len(op_seq) - 1)]
        has_sketch = ("sketch" in ops) or ("Sketch" in code_str)
        has_build_part = bool(re.search(r"\bdef\s+build_part\b", code_str)) or bool(
            re.search(r"\bdef\s+build\b", code_str)
        )
    else:
        syntax_tokens = raw_syntax_tokens
        has_def = False
        has_for = False
        ops = {}
        op_count = 0
        n_bools = 0
        canonical_ast_hash = ""
        op_bigrams = []
        has_sketch = False
        has_build_part = False

    ax_set: set[str] = set()
    for m in re.findall(r'Workplane\(\s*["\']([A-Za-z]+)["\']', code_str):
        ml = m.lower()
        if ml in ("xy", "yx", "top", "bottom"):
            ax_set.add("Z")
        elif ml in ("xz", "zx", "front", "back"):
            ax_set.add("Y")
        elif ml in ("yz", "zy", "left", "right"):
            ax_set.add("X")
    has_rot = bool(
        re.search(r"\.(rotate|rotateAboutCenter|transformed)\s*\(", code_str)
        or re.search(r"cq\.Plane\s*\(", code_str)
    )

    return {
        "parse_ok": parse_ok,
        "chars": chars,
        "lines": lines,
        "nonempty_lines": nonempty_lines,
        "syntax_tokens": int(syntax_tokens),
        "raw_syntax_tokens": int(raw_syntax_tokens),
        "has_def": has_def,
        "has_for": has_for,
        "has_comments": has_comments,
        "has_sketch": has_sketch,
        "has_build_part": has_build_part,
        "ops": ops,
        "op_count": op_count,
        "n_bools": n_bools,
        "n_ax": int(len(ax_set)),
        "has_rot": has_rot,
        "canonical_ast_hash": canonical_ast_hash,
        "op_bigrams": op_bigrams,
    }


# --------------------------------------------------------------------------- Hard-80 v2 tiers

def _is_true3d(r: dict[str, Any], h_min: float = 2.20, dom_max: float = 0.45) -> bool:
    if r["min_ext"] < 0.15:
        return r["h_dir"] >= max(2.10, h_min - 0.10) and (r["n_dirs"] >= 14 or r["oblique_area"] >= 0.16)
    return r["h_dir"] >= h_min and r["dom_axis"] <= dom_max


def _merged_tier_record(geo_desc: dict[str, Any], code_desc: dict[str, Any]) -> dict[str, Any]:
    return {
        "min_ext": float(geo_desc.get("min_ext", 1.0)),
        "h_dir": float(geo_desc.get("h_dir", 0.0)),
        "dom_axis": float(geo_desc.get("dom_axis", 1.0)),
        "n_dirs": int(geo_desc.get("n_dirs", 0)),
        "oblique_area": float(geo_desc.get("oblique_area", 0.0)),
        "ff_faces": int(geo_desc.get("ff_faces", 0)),
        "ff_area": float(geo_desc.get("ff_area", 0.0)),
        "ff_edge": float(geo_desc.get("ff_edge", 0.0)),
        "torus_faces": int(geo_desc.get("torus_faces", 0)),
        "n_stypes": int(geo_desc.get("n_stypes", 0)),
        "solid_fill": float(geo_desc.get("solid_fill", 1.0)),
        "faces": int(geo_desc.get("faces", 0)),
        "ops": code_desc.get("ops", {}) or {},
        "stx": int(code_desc.get("syntax_tokens", code_desc.get("stx", 0))),
        "has_rot": bool(code_desc.get("has_rot", False)),
        "n_ax": int(code_desc.get("n_ax", 0)),
        "n_bools": int(code_desc.get("n_bools", 0)),
        "op_count": int(code_desc.get("op_count", 0)),
    }


def _eval_hard80_predicates(r: dict[str, Any], *, strict: bool) -> list[str]:
    ops = r["ops"]
    hits: list[str] = []

    if strict:
        preds = [
            ("01_oblique_multi_axis", (
                _is_true3d(r, 2.25, 0.44)
                and r["n_dirs"] >= 13 and r["oblique_area"] >= 0.16
                and (r["has_rot"] or r["n_ax"] >= 2)
                and r["faces"] >= 70 and r["stx"] >= 1500
            )),
            ("02_freeform_loft_spline", (
                _is_true3d(r, 2.15, 0.46)
                and ("loft" in ops or "spline" in ops)
                and r["ff_faces"] >= 4 and r["ff_edge"] >= 0.20
                and r["faces"] >= 60 and r["stx"] >= 1350
            )),
            ("03_sweep_torus_manifold", (
                _is_true3d(r, 2.05, 0.48)
                and "sweep" in ops
                and (r["n_dirs"] >= 7 or r["ff_edge"] >= 0.20 or r["torus_faces"] >= 4)
                and r["faces"] >= 55 and r["stx"] >= 1250
            )),
            ("04_revolve_spoked_hub", (
                _is_true3d(r, 2.20, 0.44)
                and "revolve" in ops
                and ("intersect" in ops or "spline" in ops or "loft" in ops or "sweep" in ops or r["n_dirs"] >= 11)
                and r["faces"] >= 80 and r["stx"] >= 1500
            )),
            ("05_shell_cavity_housing", (
                ("shell" in ops and r["h_dir"] >= 1.75 and r["dom_axis"] <= 0.55 and r["faces"] >= 55)
                or (
                    _is_true3d(r, 2.20, 0.44)
                    and r["solid_fill"] <= 0.36
                    and "cut" in ops and ("fillet" in ops or "chamfer" in ops)
                    and r["n_ax"] >= 3 and r["faces"] >= 80 and r["stx"] >= 1500
                )
            )),
            ("06_multiview_sculpt", (
                _is_true3d(r, 2.20, 0.44)
                and "intersect" in ops
                and r["ff_edge"] >= 0.24 and r["ff_faces"] >= 3
                and r["faces"] >= 80 and r["stx"] >= 1500
            )),
            ("07_prismatic_3axis_mech", (
                _is_true3d(r, 2.18, 0.45)
                and r["ff_area"] < 0.04 and r["ff_faces"] <= 6
                and r["n_ax"] >= 3
                and (r["n_dirs"] >= 10 or r["oblique_area"] >= 0.12)
                and r["n_bools"] >= 12 and r["op_count"] >= 26
                and r["faces"] >= 80 and r["stx"] >= 1550
            )),
            ("08_hybrid_rare_ops", (
                _is_true3d(r, 2.25, 0.44)
                and (
                    r["n_stypes"] >= 5
                    or (any(k in ops for k in ("ellipse", "split", "offset2D", "twistExtrude")) and r["n_stypes"] >= 4)
                )
                and r["faces"] >= 80 and r["stx"] >= 1500
            )),
        ]
    else:
        # Relaxed geometry + high-order-op tier check (no stx length floor; slightly lower face floor
        # so concise synthetic scripts with genuine True-3D geometry are tracked separately).
        preds = [
            ("01_oblique_multi_axis", (
                _is_true3d(r, 2.25, 0.44)
                and r["n_dirs"] >= 13 and r["oblique_area"] >= 0.16
                and (r["has_rot"] or r["n_ax"] >= 2)
                and r["faces"] >= 50
            )),
            ("02_freeform_loft_spline", (
                _is_true3d(r, 2.15, 0.46)
                and ("loft" in ops or "spline" in ops)
                and r["ff_faces"] >= 4 and r["ff_edge"] >= 0.20
                and r["faces"] >= 40
            )),
            ("03_sweep_torus_manifold", (
                _is_true3d(r, 2.05, 0.48)
                and "sweep" in ops
                and (r["n_dirs"] >= 7 or r["ff_edge"] >= 0.20 or r["torus_faces"] >= 4)
                and r["faces"] >= 35
            )),
            ("04_revolve_spoked_hub", (
                _is_true3d(r, 2.20, 0.44)
                and "revolve" in ops
                and ("intersect" in ops or "spline" in ops or "loft" in ops or "sweep" in ops or r["n_dirs"] >= 11)
                and r["faces"] >= 50
            )),
            ("05_shell_cavity_housing", (
                ("shell" in ops and r["h_dir"] >= 1.75 and r["dom_axis"] <= 0.55 and r["faces"] >= 40)
                or (
                    _is_true3d(r, 2.20, 0.44)
                    and r["solid_fill"] <= 0.36
                    and "cut" in ops and ("fillet" in ops or "chamfer" in ops)
                    and r["n_ax"] >= 3 and r["faces"] >= 50
                )
            )),
            ("06_multiview_sculpt", (
                _is_true3d(r, 2.20, 0.44)
                and "intersect" in ops
                and r["ff_edge"] >= 0.24 and r["ff_faces"] >= 3
                and r["faces"] >= 50
            )),
            ("07_prismatic_3axis_mech", (
                _is_true3d(r, 2.18, 0.45)
                and r["ff_area"] < 0.04 and r["ff_faces"] <= 6
                and r["n_ax"] >= 3
                and (r["n_dirs"] >= 10 or r["oblique_area"] >= 0.12)
                and r["n_bools"] >= 8 and r["op_count"] >= 18
                and r["faces"] >= 50
            )),
            ("08_hybrid_rare_ops", (
                _is_true3d(r, 2.25, 0.44)
                and (
                    r["n_stypes"] >= 5
                    or (any(k in ops for k in ("ellipse", "split", "offset2D", "twistExtrude")) and r["n_stypes"] >= 4)
                )
                and r["faces"] >= 50
            )),
        ]

    for name, ok in preds:
        if ok:
            hits.append(name)
    return hits


def classify_hard80_tiers(geo_desc: dict[str, Any], code_desc: dict[str, Any], *, strict: bool = True) -> list[str]:
    """Return Hard-80 v2 tier names matched by (geo_desc, code_desc).

    When ``strict=True`` (default), uses the exact ``select_hard80_v2.py`` predicates.
    When ``strict=False``, returns the geometry-only / relaxed ``geo_tiers`` (no ``stx`` floor).
    """
    r = _merged_tier_record(geo_desc, code_desc)
    return _eval_hard80_predicates(r, strict=strict)


def classify_hard80_tiers_detailed(geo_desc: dict[str, Any], code_desc: dict[str, Any]) -> dict[str, list[str]]:
    """Return both ``strict_tiers`` (exact select_hard80_v2.py) and relaxed ``geo_tiers``."""
    r = _merged_tier_record(geo_desc, code_desc)
    return {
        "strict_tiers": _eval_hard80_predicates(r, strict=True),
        "geo_tiers": _eval_hard80_predicates(r, strict=False),
    }


# --------------------------------------------------------------------------- MAP-Elites cell

def behavior_cell(geo_desc: dict[str, Any], code_desc: dict[str, Any]) -> tuple[str, str, str, str, str]:
    """Discrete MAP-Elites behavioral cell: (aspect_bucket, face_bucket, h_dir_bucket, curved_bucket, op_family)."""
    asp = geo_desc.get("aspect_bucket") or aspect_bucket_of(float(geo_desc.get("min_ext", 1.0)))

    faces = int(geo_desc.get("faces", 0))
    if faces <= 20:
        face_b = "f<=20"
    elif faces <= 50:
        face_b = "f21-50"
    elif faces <= 100:
        face_b = "f51-100"
    elif faces <= 200:
        face_b = "f101-200"
    else:
        face_b = "f>200"

    h_dir = float(geo_desc.get("h_dir", 0.0))
    if h_dir < 1.2:
        h_b = "h<1.2"
    elif h_dir < 1.8:
        h_b = "h1.2-1.8"
    elif h_dir < 2.2:
        h_b = "h1.8-2.2"
    else:
        h_b = "h>=2.2"

    ff_faces = int(geo_desc.get("ff_faces", 0))
    curved_ratio = float(geo_desc.get("curved_ratio", 0.0))
    if ff_faces > 0 or curved_ratio >= 0.65:
        curv_b = "high_curved_or_ff"
    elif curved_ratio < 0.05:
        curv_b = "flat"
    elif curved_ratio < 0.35:
        curv_b = "low_curved"
    else:
        curv_b = "mod_curved"

    ops = code_desc.get("ops", {}) or {}
    n_bools = int(code_desc.get("n_bools", sum(ops.get(k, 0) for k in ("union", "cut", "intersect"))))
    if "shell" in ops:
        op_fam = "shell"
    elif "loft" in ops:
        op_fam = "loft"
    elif "sweep" in ops:
        op_fam = "sweep"
    elif "revolve" in ops:
        op_fam = "revolve"
    elif "intersect" in ops:
        op_fam = "intersect"
    elif "spline" in ops:
        op_fam = "spline"
    elif "sketch" in ops:
        op_fam = "sketch"
    elif any(k in ops for k in ("polarArray", "rarray", "mirror")):
        op_fam = "pattern_mirror"
    elif n_bools >= 2:
        op_fam = "prismatic_bool"
    else:
        op_fam = "simple_extrude"

    return (asp, face_b, h_b, curv_b, op_fam)
