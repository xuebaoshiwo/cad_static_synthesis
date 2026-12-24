"""Execution, differential witnessing, r100 datum normalization, and official audits."""
from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass, field
import io
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import contextlib
from types import ModuleType
from typing import Callable

import cadquery as cq
import numpy as np

from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps

_DATAENGINE_ROOT = Path(os.environ.get("AICAD_DATAENGINE_ROOT", "/data/leadcad_sft_clean_r100_prod/repo"))
OFFICIAL_PATHS = (
    str(_DATAENGINE_ROOT / "packages/data-cleaning/src"),
    str(_DATAENGINE_ROOT / "packages/cadquery-noop/src"),
    str(_DATAENGINE_ROOT / "packages/aicad-core/src"),
)
for _p in OFFICIAL_PATHS:
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)

from aicad_core.step_normalization import DEFAULT_SEED, sample_points
from aicad_cleaning.strategies import decorations as _decorations
from cadquery_noop import runner as _noop_runner
from cadquery_noop import verdict as _noop_verdict

from .compiler import DesignDAG, compile_dag

_DEFAULT_CQ_PY = "/shared/envs/cadquery_sandbox/bin/python"
PYTHON_BIN = os.environ.get(
    "CADQUERY_PYTHON",
    _DEFAULT_CQ_PY if Path(_DEFAULT_CQ_PY).is_file() else sys.executable,
)


@dataclass
class ExecResult:
    valid: bool
    error: str | None = None
    solids: int = 0
    faces: int = 0
    edges: int = 0
    vol: float = 0.0
    area: float = 0.0
    bbox: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    surf_hist: dict[str, int] = field(default_factory=dict)
    shape: cq.Shape | None = field(default=None, repr=False)


class _ExecTimeout(TimeoutError):
    pass


def _extract_result_shape(obj) -> cq.Shape:
    if isinstance(obj, cq.Workplane):
        vals = obj.vals()
        if not vals:
            raise ValueError("result Workplane is empty")
        if not all(isinstance(v, cq.Shape) for v in vals):
            raise ValueError("result Workplane contains non-Shape objects")
        return vals[0] if len(vals) == 1 else cq.Compound.makeCompound(vals)
    if isinstance(obj, cq.Shape):
        return obj
    raise ValueError(f"result is not CadQuery geometry: {type(obj).__name__}")


def _inspect_shape(shape: cq.Shape, *, keep_shape: bool = True) -> ExecResult:
    if shape.wrapped.IsNull():
        return ExecResult(valid=False, error="null_shape")
    solids = shape.Solids()
    n_solids = len(solids)
    if n_solids != 1:
        return ExecResult(valid=False, error=f"expected_1_solid_got_{n_solids}", solids=n_solids)
    solid = solids[0]
    analyzer = BRepCheck_Analyzer(solid.wrapped, True)
    if not analyzer.IsValid():
        return ExecResult(valid=False, error="brepcheck_invalid", solids=n_solids)

    vprops = GProp_GProps()
    BRepGProp.VolumeProperties_s(solid.wrapped, vprops)
    vol = float(vprops.Mass())
    if not math.isfinite(vol) or vol <= 0.0:
        return ExecResult(valid=False, error=f"nonpositive_volume:{vol}", solids=n_solids)

    sprops = GProp_GProps()
    BRepGProp.SurfaceProperties_s(solid.wrapped, sprops)
    area = float(sprops.Mass())
    if not math.isfinite(area) or area <= 0.0:
        return ExecResult(valid=False, error=f"nonpositive_area:{area}", solids=n_solids)

    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(solid.wrapped, box, False, False)
    xmin, ymin, zmin, xmax, ymax, zmax = (float(v) for v in box.Get())
    if not all(math.isfinite(v) for v in (xmin, ymin, zmin, xmax, ymax, zmax)):
        return ExecResult(valid=False, error="nonfinite_bbox", solids=n_solids)

    faces_list = solid.Faces()
    edges_list = solid.Edges()
    hist = dict(sorted(Counter(f.geomType() for f in faces_list).items()))
    return ExecResult(
        valid=True,
        error=None,
        solids=n_solids,
        faces=len(faces_list),
        edges=len(edges_list),
        vol=vol,
        area=area,
        bbox=(xmin, ymin, zmin, xmax, ymax, zmax),
        surf_hist=hist,
        shape=solid if keep_shape else None,
    )


def _exec_inprocess(code: str, *, keep_shape: bool = True) -> ExecResult:
    mod_name = "_compobrep_exec_"
    module = ModuleType(mod_name)
    module.__dict__["show_object"] = lambda *args, **kwargs: None
    previous = sys.modules.get(mod_name)
    sys.modules[mod_name] = module
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            compiled = compile(code, "<compobrep>", "exec", dont_inherit=True)
            exec(compiled, module.__dict__)
        if "result" not in module.__dict__:
            return ExecResult(valid=False, error="missing_result")
        shape = _extract_result_shape(module.__dict__["result"])
        return _inspect_shape(shape, keep_shape=keep_shape)
    except _ExecTimeout:
        return ExecResult(valid=False, error="timeout")
    except Exception as exc:
        return ExecResult(valid=False, error=f"{type(exc).__name__}: {str(exc)[:300]}")
    finally:
        if previous is None:
            sys.modules.pop(mod_name, None)
        else:
            sys.modules[mod_name] = previous


def _exec_subprocess(code: str, timeout: float) -> ExecResult:
    import json
    driver = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})\n"
        "from compobrep.witness import _exec_inprocess\n"
        "src = sys.stdin.read()\n"
        "r = _exec_inprocess(src, keep_shape=False)\n"
        "print(json.dumps({'valid': r.valid, 'error': r.error, 'solids': r.solids, "
        "'faces': r.faces, 'edges': r.edges, 'vol': r.vol, 'area': r.area, "
        "'bbox': list(r.bbox), 'surf_hist': r.surf_hist}))\n"
    )
    try:
        proc = subprocess.run(
            [PYTHON_BIN, "-c", driver],
            input=code,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return ExecResult(valid=False, error="timeout")
    if proc.returncode != 0:
        return ExecResult(valid=False, error=f"subprocess_exit_{proc.returncode}: {proc.stderr[-250:]}")
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    if not lines:
        return ExecResult(valid=False, error="subprocess_no_output")
    try:
        data = json.loads(lines[-1])
        return ExecResult(
            valid=bool(data["valid"]),
            error=data.get("error"),
            solids=int(data.get("solids", 0)),
            faces=int(data.get("faces", 0)),
            edges=int(data.get("edges", 0)),
            vol=float(data.get("vol", 0.0)),
            area=float(data.get("area", 0.0)),
            bbox=tuple(float(x) for x in data.get("bbox", (0.0,) * 6)),
            surf_hist=dict(data.get("surf_hist", {})),
            shape=None,
        )
    except Exception as exc:
        return ExecResult(valid=False, error=f"subprocess_parse_error: {exc}")


def exec_cadquery_isolated(code: str, timeout: float = 15.0, *, keep_shape: bool = True) -> ExecResult:
    """Execute a CadQuery script with a hard timeout and strict B-Rep validity checks."""
    if threading.current_thread() is threading.main_thread():
        def _handler(signum, frame):
            raise _ExecTimeout(f"exceeded {timeout}s")

        prev_handler = signal.getsignal(signal.SIGALRM)
        prev_timer = signal.setitimer(signal.ITIMER_REAL, float(timeout))
        signal.signal(signal.SIGALRM, _handler)
        try:
            return _exec_inprocess(code, keep_shape=keep_shape)
        except _ExecTimeout:
            return ExecResult(valid=False, error="timeout")
        finally:
            signal.setitimer(signal.ITIMER_REAL, prev_timer[0], prev_timer[1])
            signal.signal(signal.SIGALRM, prev_handler)
    return _exec_subprocess(code, timeout)


def differential_witness(prev: ExecResult, curr: ExecResult) -> tuple[bool, str]:
    """Verify a stage produced a valid, non-trivial, non-destructive geometric change."""
    if not curr.valid:
        return False, f"invalid_curr:{curr.error}"
    if curr.solids != 1:
        return False, f"multi_solid:{curr.solids}"
    if not prev.valid or prev.vol <= 0.0:
        return False, "invalid_prev"
    if curr.vol < 0.08 * prev.vol:
        return False, f"catastrophic_destruction:ratio={curr.vol / prev.vol:.4f}"
    dvol = abs(curr.vol - prev.vol) / max(prev.vol, 1e-6)
    darea = abs(curr.area - prev.area) / max(prev.area, 1e-6)
    if dvol < 0.002 and darea < 0.005:
        return False, f"trivial_change:dvol={dvol:.5f},darea={darea:.5f}"
    if curr.faces == prev.faces and curr.surf_hist == prev.surf_hist and dvol < 0.005:
        return False, f"no_topo_or_significant_vol_change:dvol={dvol:.5f}"
    return True, f"ok:dvol={dvol:.4f},darea={darea:.4f},dfaces={curr.faces - prev.faces:+d}"


def measure_r100_metrics(shape: cq.Shape, bbox: tuple[float, float, float, float, float, float] | None = None) -> dict:
    """Measure official btfast_target_mean_amax_v1 scale, bbox L2 radius, and datum origin gap."""
    points = sample_points(shape, seed=DEFAULT_SEED)
    center = points.mean(axis=(0, 1))
    r100_amax = max(float(np.abs(points - center).max()), 1e-7)

    if bbox is None:
        box = Bnd_Box()
        BRepBndLib.AddOptimal_s(shape.wrapped, box, False, False)
        bbox = tuple(float(v) for v in box.Get())
    xmin, ymin, zmin, xmax, ymax, zmax = bbox
    dx, dy, dz = xmax - xmin, ymax - ymin, zmax - zmin
    max_dim = max(dx, dy, dz, 1e-9)
    bbox_center = np.array([0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.5 * (zmin + zmax)])
    pts_flat = points.reshape(-1, 3)
    r_bbox_l2 = float(np.linalg.norm(pts_flat - bbox_center, axis=1).max())

    # Origin (0,0,0) gap to bbox along each axis, normalized by max_dim
    gaps = (
        max(0.0, xmin, -xmax),
        max(0.0, ymin, -ymax),
        max(0.0, zmin, -zmax),
    )
    datum_origin_gap = max(gaps) / max_dim
    return {
        "r100_amax": r100_amax,
        "r100_center": [float(c) for c in center.tolist()],
        "r_bbox_l2": r_bbox_l2,
        "datum_origin_gap": float(datum_origin_gap),
        "dx": float(dx),
        "dy": float(dy),
        "dz": float(dz),
        "max_dim": float(max_dim),
    }


def step_roundtrip_check(shape: cq.Shape) -> dict:
    """Export shape to STEP and re-import to verify geometric fidelity (< 0.001 rel err)."""
    v_ref = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.wrapped, v_ref)
    vol0 = float(v_ref.Mass())
    s_ref = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape.wrapped, s_ref)
    area0 = float(s_ref.Mass())

    with tempfile.TemporaryDirectory(prefix="compobrep_step_") as tmpdir:
        step_path = Path(tmpdir) / "part.step"
        cq.exporters.export(shape, str(step_path))
        reimp = cq.importers.importStep(str(step_path))
        vals = reimp.vals()
        re_shape = vals[0] if len(vals) == 1 else cq.Compound.makeCompound(vals)
        solids = re_shape.Solids()
        if len(solids) != 1:
            return {"ok": False, "error": f"reimport_solids_{len(solids)}", "vol_err": 1.0, "area_err": 1.0}
        v_re = GProp_GProps()
        BRepGProp.VolumeProperties_s(solids[0].wrapped, v_re)
        vol1 = float(v_re.Mass())
        s_re = GProp_GProps()
        BRepGProp.SurfaceProperties_s(solids[0].wrapped, s_re)
        area1 = float(s_re.Mass())
        vol_err = abs(vol1 - vol0) / max(abs(vol0), 1e-9)
        area_err = abs(area1 - area0) / max(abs(area0), 1e-9)
        ok = vol_err < 0.001 and area_err < 0.001
        return {
            "ok": ok,
            "vol_err": float(vol_err),
            "area_err": float(area_err),
            "faces_match": len(solids[0].Faces()) == len(shape.Faces()),
        }


def _rel_bbox_err(b1: tuple[float, ...], b2: tuple[float, ...]) -> float:
    d1 = [b1[3] - b1[0], b1[4] - b1[1], b1[5] - b1[2]]
    d2 = [b2[3] - b2[0], b2[4] - b2[1], b2[5] - b2[2]]
    return max(abs(a - b) / max(abs(b), 1e-6) for a, b in zip(d1, d2))


def normalize_dag_to_r100_and_round(
    dag: DesignDAG,
    compiler_fn: Callable[[DesignDAG], str] | None = None,
    target_radius: float = 100.0,
    timeout: float = 20.0,
) -> tuple[str, ExecResult, dict]:
    """Scale linear DAG params to official r100 (btfast_target_mean_amax_v1), round cleanly, and audit."""
    comp = compiler_fn if compiler_fn is not None else (lambda d: compile_dag(d, strip_comments=True))

    raw_code = comp(dag)
    raw_res = exec_cadquery_isolated(raw_code, timeout=timeout, keep_shape=True)
    if not raw_res.valid or raw_res.shape is None:
        return raw_code, raw_res, {
            "ok": False,
            "stage": "raw_exec",
            "error": raw_res.error,
        }

    raw_metrics = measure_r100_metrics(raw_res.shape, raw_res.bbox)
    scale_factor = float(target_radius) / raw_metrics["r100_amax"]

    expected_vol = raw_res.vol * (scale_factor ** 3)
    expected_area = raw_res.area * (scale_factor ** 2)
    expected_bbox = tuple(v * scale_factor for v in raw_res.bbox)

    chosen_prec = None
    chosen_code = ""
    chosen_res = ExecResult(valid=False, error="unattempted")
    chosen_errs = (1.0, 1.0, 1.0)
    last_err = None

    for prec in (2, 3):
        scaled_dag = dag.clone()
        for p in scaled_dag.params:
            if p.kind == "linear":
                p.value = float(p.value) * scale_factor
                p.precision = prec
            elif p.kind in ("angle", "ratio"):
                p.precision = max(p.precision, prec)
        cand_code = comp(scaled_dag)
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
        if vol_err <= 0.002 and area_err <= 0.002 and bbox_err <= 0.002:
            break

    if not chosen_res.valid or chosen_res.shape is None:
        return chosen_code or raw_code, chosen_res, {
            "ok": False,
            "stage": "scaled_exec",
            "error": last_err or chosen_res.error,
            "scale_factor": scale_factor,
        }

    final_metrics = measure_r100_metrics(chosen_res.shape, chosen_res.bbox)
    r100_err = abs(final_metrics["r100_amax"] - float(target_radius)) / float(target_radius)
    step_rt = step_roundtrip_check(chosen_res.shape)

    pass_datum = final_metrics["datum_origin_gap"] <= 0.01
    pass_r100 = r100_err < 0.015
    pass_scale_fidelity = chosen_errs[0] <= 0.005 and chosen_errs[1] <= 0.005 and chosen_errs[2] <= 0.005
    pass_step = bool(step_rt["ok"])
    overall_ok = chosen_res.valid and pass_datum and pass_r100 and pass_step and pass_scale_fidelity

    report = {
        "ok": overall_ok,
        "precision": chosen_prec,
        "scale_factor": float(scale_factor),
        "raw_r100_amax": float(raw_metrics["r100_amax"]),
        "r100_amax": float(final_metrics["r100_amax"]),
        "r100_rel_err": float(r100_err),
        "r_bbox_l2": float(final_metrics["r_bbox_l2"]),
        "datum_origin_gap": float(final_metrics["datum_origin_gap"]),
        "scale_vol_err": float(chosen_errs[0]),
        "scale_area_err": float(chosen_errs[1]),
        "scale_bbox_err": float(chosen_errs[2]),
        "step_roundtrip": step_rt,
        "pass_datum": pass_datum,
        "pass_r100": pass_r100,
        "pass_scale_fidelity": pass_scale_fidelity,
        "pass_step": pass_step,
        "bbox_dims": [final_metrics["dx"], final_metrics["dy"], final_metrics["dz"]],
    }
    return chosen_code, chosen_res, report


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


def _rewrite_top_level_param(code: str, name: str, new_value: float) -> str | None:
    tree = ast.parse(code)
    lines = code.splitlines(keepends=True)
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == name
        ):
            val = _extract_numeric_constant(stmt.value)
            if val is None or abs(val) < 1e-12:
                return None
            idx = stmt.lineno - 1
            # Keep clean replacement on the single line of the assignment
            formatted = f"{new_value:.4f}".rstrip("0").rstrip(".")
            if formatted in ("", "-0"):
                formatted = "0"
            lines[idx] = f"{name} = {formatted}\n"
            return "".join(lines)
    return None


def _normalized_signature(res: ExecResult) -> tuple[float, float, float, float, float]:
    xmin, ymin, zmin, xmax, ymax, zmax = res.bbox
    dx, dy, dz = xmax - xmin, ymax - ymin, zmax - zmin
    max_d = max(dx, dy, dz, 1e-9)
    return (
        res.vol / (max_d ** 3),
        res.area / (max_d ** 2),
        dx / max_d,
        dy / max_d,
        dz / max_d,
    )


def test_parametric_editability(
    code: str,
    linear_param_names: list[str],
    n_probes: int = 3,
    delta: float = 0.08,
    timeout: float = 15.0,
) -> dict:
    """Perturb top-level linear parameters and verify valid, non-uniform shape change."""
    base = exec_cadquery_isolated(code, timeout=timeout, keep_shape=False)
    if not base.valid:
        return {
            "ok": False,
            "error": f"base_exec_failed:{base.error}",
            "dead_param_rate": 1.0,
            "active_edit_rate": 0.0,
            "probes": [],
        }
    base_sig = _normalized_signature(base)

    # Spread probes across the parameter list deterministically
    names = list(dict.fromkeys(linear_param_names))
    if len(names) > n_probes:
        step = len(names) / n_probes
        chosen = [names[int(i * step)] for i in range(n_probes)]
    else:
        chosen = names

    tree = ast.parse(code)
    val_map: dict[str, float] = {}
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            v = _extract_numeric_constant(stmt.value)
            if v is not None:
                val_map[stmt.targets[0].id] = v

    probes: list[dict] = []
    n_active = 0
    n_dead = 0
    for pname in chosen:
        if pname not in val_map or abs(val_map[pname]) < 1e-9:
            n_dead += 1
            probes.append({"param": pname, "ok": False, "dead": True, "reason": "not_found_or_zero"})
            continue
        orig = val_map[pname]
        probe_entry = {"param": pname, "orig": orig, "ok": False, "dead": False, "reason": "untested"}
        for mult in (1.0 + delta, 1.0 - delta):
            mod_code = _rewrite_top_level_param(code, pname, orig * mult)
            if mod_code is None:
                continue
            mod_res = exec_cadquery_isolated(mod_code, timeout=timeout, keep_shape=False)
            if not mod_res.valid:
                probe_entry["reason"] = f"exec_failed:{mod_res.error}"
                continue
            mod_sig = _normalized_signature(mod_res)
            vol_norm_diff = abs(mod_sig[0] - base_sig[0])
            area_norm_diff = abs(mod_sig[1] - base_sig[1])
            bbox_ratio_diff = max(abs(mod_sig[i] - base_sig[i]) for i in (2, 3, 4))
            is_active = (vol_norm_diff > 1e-5) or (area_norm_diff > 1e-5) or (bbox_ratio_diff > 1e-4)
            is_dead = max(vol_norm_diff, area_norm_diff, bbox_ratio_diff) < 1e-7
            if is_active:
                probe_entry = {
                    "param": pname,
                    "orig": orig,
                    "mult": mult,
                    "ok": True,
                    "dead": False,
                    "vol_norm_diff": float(vol_norm_diff),
                    "area_norm_diff": float(area_norm_diff),
                    "bbox_ratio_diff": float(bbox_ratio_diff),
                }
                n_active += 1
                break
            else:
                probe_entry = {
                    "param": pname,
                    "orig": orig,
                    "mult": mult,
                    "ok": False,
                    "dead": bool(is_dead),
                    "reason": "dead_param" if is_dead else "no_shape_ratio_change",
                    "vol_norm_diff": float(vol_norm_diff),
                    "area_norm_diff": float(area_norm_diff),
                    "bbox_ratio_diff": float(bbox_ratio_diff),
                }
        if not probe_entry["ok"] and probe_entry.get("dead"):
            n_dead += 1
        probes.append(probe_entry)

    denom = max(len(chosen), 1)
    dead_param_rate = float(n_dead / denom) if chosen else 1.0
    active_edit_rate = float(n_active / denom) if chosen else 0.0
    ok = bool(chosen) and n_active == len(chosen)
    return {
        "ok": ok,
        "n_probed": len(chosen),
        "n_passed": n_active,
        "dead_param_rate": dead_param_rate,
        "active_edit_rate": active_edit_rate,
        "probes": probes,
    }


def audit_decorations(code: str) -> str:
    """Run official `aicad_cleaning.strategies.decorations.analyze` and return its label."""
    return str(_decorations.analyze(code)["label"])


def audit_cadquery_noop(code: str, timeout: float = 45.0, *, sandbox: bool = True) -> dict:
    """Run the official isolated `cadquery_noop` analyzer and return pass/score metrics."""
    config = {
        "python": PYTHON_BIN,
        "timeout_seconds": int(max(10, timeout)),
        "sandbox": bool(sandbox),
        "max_replays": 64,
        "max_operations": 20000,
        "max_code_bytes": 2_000_000,
        "max_log_bytes": 200_000,
    }
    with tempfile.TemporaryDirectory(prefix="compobrep_noop_") as tmpdir:
        src_path = Path(tmpdir) / "candidate.py"
        src_path.write_text(code, encoding="utf-8")
        audit = _noop_runner.run_worker(src_path, config)
    summary = audit.get("summary") or {}
    score = summary.get("weighted_ineffective_operations")
    if score is None:
        score = float("inf")
    else:
        score = float(score)
    decision, details = _noop_verdict.decide(
        audit,
        max_weighted_ineffective_operations=2.0,
        allow_incomplete_operation_evidence=True,
    )
    return {
        "status": audit.get("status"),
        "verdict": decision,
        "weighted_ineffective": score if math.isfinite(score) else None,
        "pass_official": audit.get("status") == "ok" and score <= 2.0,
        "pass_strict": audit.get("status") == "ok" and score <= 1.0,
        "n_operations": len(audit.get("operations", [])),
        "findings": details[:10],
    }
