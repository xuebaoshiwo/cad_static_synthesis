#!/usr/bin/env python3
"""Build crisp 4-view CAD engineering renders, contact sheets, exported .py scripts,
and a standalone zero-dependency offline HTML inspection gallery for TopoOp-CAD.

Outputs in --out-dir (default: /shared/ericd/compobrep_synth_20261224/runs/topoop_review_gallery):
  - contact_sheet_cross_composition.png : 2 reusable L2 operators x 4 distinct L1 base bodies (2x4)
                                          with pairwise Oh48 IoU32 stats proving zero-glue cross-host composability
  - contact_sheet_topoop_24.png         : 24-part multi-regime showcase (4x6 grid:
                                          6 Concise cyan + 6 Natural blue [thin/med/blocky] +
                                          6 Hard-80 orange + 6 Creative OOD purple, covering all 12 L1 bodies)
  - index.html                          : Standalone offline HTML gallery (zero CDN, embedded base64 PNGs,
                                          filter tabs All/Concise/Natural/Hard-80/Creative OOD/Cross-Host Proof,
                                          L0->L1->L2*->L3 operator chain pills, bwrap cadquery-noop badge,
                                          click-to-zoom lightbox, syntax-highlighted source + one-click Copy)
  - samples_24/*.py                     : Exported executable CadQuery scripts for the 24 showcase parts
  - samples_cross_host/*.py             : Exported executable CadQuery scripts for the 8 cross-host parts
  - gallery_summary.json                : Complete quantitative summary & verification ledger
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FuturesTimeoutError
import html
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import shutil
import sys
import time
import tokenize
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORKSPACE = Path(os.environ.get("CAD_SYNTH_ROOT", str(Path(__file__).resolve().parents[1])))
DEFAULT_SAMPLES_JSONL = "/shared/ericd/compobrep_synth_20261224/runs/scale2400_topoop/samples.jsonl"
DEFAULT_OUT_DIR = "/shared/ericd/compobrep_synth_20261224/runs/topoop_review_gallery"

# Reuse the exact crisp OCC tessellation + smooth-per-face numpy Z-buffer CAD renderer
# from build_review_gallery.py without duplicating low-level rasterizer code.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_review_gallery import (  # noqa: E402
    _aspect_ratio_of,
    _compute_pairwise_iou_oh48,
    _extract_brep_mesh_and_edges,
    _highlight_python_html,
    _img_to_b64,
    _load_font,
    _rasterize_view,
    _summarize_ops,
)


# ---------------------------------------------------------------------------
# TopoOp 4-Regime Palette & Labels
# ---------------------------------------------------------------------------

def _regime_group(regime: str) -> str:
    r = regime.lower()
    if "concise" in r or "public" in r:
        return "concise"
    if "hard" in r:
        return "hard80"
    if "creative" in r or "ood" in r:
        return "creative"
    return "natural"


def _regime_label(regime: str) -> str:
    g = _regime_group(regime)
    return {
        "concise": "CONCISE PUBLIC",
        "natural": "NATURAL INDUSTRIAL",
        "hard80": "HARD-80 HIGH-ORDER",
        "creative": "CREATIVE OOD",
    }[g]


def _regime_badge_color(regime: str) -> tuple[int, int, int]:
    g = _regime_group(regime)
    return {
        "concise": (8, 145, 178),     # cyan (#0891b2)
        "natural": (29, 78, 216),     # blue (#1d4ed8)
        "hard80": (234, 88, 12),      # orange (#ea580c)
        "creative": (124, 58, 237),   # purple (#7c3aed)
    }[g]


def _short_op(op: str | None) -> str:
    if not op:
        return "-"
    return str(op)


def _format_chain_text(row: dict[str, Any], max_len: int = 86) -> str:
    l0 = ",".join(row.get("l0_ops") or [])
    l1 = str(row.get("l1_op") or row.get("base_name") or "")
    l2 = "+".join(row.get("l2_ops") or [])
    l3 = str(row.get("l3_op") or "")
    parts = [p for p in (l0, l1, l2, l3) if p]
    s = " -> ".join(parts)
    if len(s) > max_len:
        s = s[: max_len - 1] + "…"
    return s


# ---------------------------------------------------------------------------
# 4-View CAD Engineering Card Renderer (TopoOp palette)
# ---------------------------------------------------------------------------

def render_topoop_4view_card(
    occ_shape: Any,
    title: str,
    subtitle: str,
    regime: str,
    out_png: Path,
    thumb_png: Path | None = None,
    view_w: int = 440,
    view_h: int = 330,
) -> dict[str, Any]:
    """Render a crisp 2x2 4-view CAD engineering PNG + optional ISO FR thumbnail."""
    tris, vnorms, edges, bmin, bmax = _extract_brep_mesh_and_edges(occ_shape)
    center = 0.5 * (bmin + bmax)
    ext = bmax - bmin
    radius = 0.5 * float(np.linalg.norm(ext))

    # Consistent steel-blue CAD surface tint for clean cross-part comparison.
    base_rgb = (0.44, 0.60, 0.78)
    v_iso_fr = _rasterize_view(tris, vnorms, edges, center, radius, 38.0, 26.0, view_w, view_h, base_rgb, "ISO FR")
    v_iso_bl = _rasterize_view(tris, vnorms, edges, center, radius, -142.0, 26.0, view_w, view_h, base_rgb, "ISO BL")
    v_top = _rasterize_view(tris, vnorms, edges, center, radius, 0.0, 90.0, view_w, view_h, base_rgb, "TOP XY")
    v_front = _rasterize_view(tris, vnorms, edges, center, radius, -90.0, 0.0, view_w, view_h, base_rgb, "FRONT XZ")

    hdr_h = 50
    pad = 6
    canvas_w = view_w * 2 + pad * 3
    canvas_h = hdr_h + view_h * 2 + pad * 3
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    draw.rectangle([0, 0, canvas_w, hdr_h], fill=(15, 23, 42))
    rcol = _regime_badge_color(regime)
    draw.rectangle([0, hdr_h - 4, canvas_w, hdr_h], fill=rcol)
    f_title = _load_font(14, bold=True)
    f_sub = _load_font(11, bold=False)

    t_disp = title if len(title) <= 78 else (title[:77] + "…")
    s_disp = subtitle if len(subtitle) <= 104 else (subtitle[:103] + "…")
    draw.text((14, 7), t_disp, fill=(248, 250, 252), font=f_title)
    draw.text((14, 27), s_disp, fill=(203, 213, 225), font=f_sub)

    bbox_txt = f"bbox {ext[0]:.1f}×{ext[1]:.1f}×{ext[2]:.1f}"
    draw.text((canvas_w - 178, 10), bbox_txt, fill=(148, 163, 184), font=f_sub)

    canvas.paste(v_iso_fr, (pad, hdr_h + pad))
    canvas.paste(v_iso_bl, (pad * 2 + view_w, hdr_h + pad))
    canvas.paste(v_top, (pad, hdr_h + pad * 2 + view_h))
    canvas.paste(v_front, (pad * 2 + view_w, hdr_h + pad * 2 + view_h))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, format="PNG", optimize=True)
    if thumb_png is not None:
        thumb_png.parent.mkdir(parents=True, exist_ok=True)
        v_iso_fr.save(thumb_png, format="PNG", optimize=True)

    return {
        "triangles": int(len(tris)),
        "edges": int(len(edges)),
        "bbox": [round(float(ext[0]), 2), round(float(ext[1]), 2), round(float(ext[2]), 2)],
    }


# ---------------------------------------------------------------------------
# Sample Selection: Cross-Composition Proof (2x4) & 24-Part Showcase (4x6)
# ---------------------------------------------------------------------------

def _select_cross_composition(
    rows: list[dict[str, Any]],
    planar_l2: str,
    highorder_l2: str,
    seed: int,
) -> list[dict[str, Any]]:
    """Select 2 reusable L2 operators, each mounted on 4 completely distinct L1 base bodies."""
    rng = random.Random(seed)
    used_ids: set[str] = set()

    # Hand-picked maximally contrasting L1 body host quartets (thin plate vs loft vs revolved vs frame/housing/helix).
    specs = [
        {
            "l2_op": planar_l2,
            "role": "Planar 2D/2.5D Reusable Feature",
            "preferred_l1s": [
                "l1_b01_thin_plate_extrude",
                "l1_b04_freeform_loft_duct",
                "l1_b07_revolved_stepped_hub",
                "l1_b10_hollow_channel_frame",
                "l1_b08_twist_helical_body",
                "l1_b05_swept_manifold_body",
            ],
        },
        {
            "l2_op": highorder_l2,
            "role": "High-Order 3D Reusable Feature",
            "preferred_l1s": [
                "l1_b02_prismatic_extrude",
                "l1_b04_freeform_loft_duct",
                "l1_b09_oblique_beveled_housing",
                "l1_w2_revolved_spoked_rotor",
                "l1_b08_twist_helical_body",
                "l1_b06_multiview_intersect_sculpt",
            ],
        },
    ]

    groups: list[dict[str, Any]] = []
    for sp in specs:
        l2_op = sp["l2_op"]
        cands_all = [r for r in rows if l2_op in (r.get("l2_ops") or []) and r.get("sample_id") not in used_ids]
        by_l1: dict[str, list[dict[str, Any]]] = {}
        for r in cands_all:
            by_l1.setdefault(str(r["l1_op"]), []).append(r)

        # Pick 4 distinct L1 hosts, honoring contrasting preference order first.
        host_l1s: list[str] = []
        for pref in sp["preferred_l1s"]:
            if pref in by_l1 and len(host_l1s) < 4:
                host_l1s.append(pref)
        for l1_k in sorted(by_l1.keys()):
            if l1_k not in host_l1s and len(host_l1s) < 4:
                host_l1s.append(l1_k)

        chosen_rows: list[dict[str, Any]] = []
        for l1_k in host_l1s:
            pool = list(by_l1[l1_k])
            rng.shuffle(pool)
            # Prefer clean, visually legible samples where the shared L2 op is prominent
            # (fewer extra L2 features, moderate face count 18-115, clean r100 error).
            def _rank(idx_r: tuple[int, dict[str, Any]]) -> tuple[int, int, int, int]:
                idx, r = idx_r
                n_l2 = len(r.get("l2_ops") or [])
                faces = int((r.get("geo") or {}).get("faces") or 0)
                r100_ok = 0 if float(r.get("r100_rel_err") or 0.0) < 0.002 else 1
                face_pen = 0 if 16 <= faces <= 115 else 1
                return (r100_ok, n_l2, face_pen, idx)

            _, best = min(enumerate(pool), key=_rank)
            used_ids.add(str(best["sample_id"]))
            chosen_rows.append(best)

        groups.append({
            "l2_op": l2_op,
            "role": sp["role"],
            "rows": chosen_rows,
        })
    return groups


def _select_showcase_24(
    rows: list[dict[str, Any]],
    exclude_ids: set[str],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select 24 distinct TopoOp parts (6 concise + 6 natural [2 thin/2 med/2 blocky]
    + 6 hard [6 distinct geo tiers] + 6 creative OOD), covering ALL 12 L1 bodies
    and diverse L0/L2/L3 combinations."""
    rng = random.Random(seed + 17)
    all_l1s = sorted({str(r["l1_op"]) for r in rows})
    by_reg: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if str(r.get("sample_id")) in exclude_ids:
            continue
        by_reg.setdefault(str(r.get("regime")), []).append(r)
    for k in by_reg:
        rng.shuffle(by_reg[k])

    used_ids: set[str] = set(exclude_ids)
    used_l1_global: Counter[str] = Counter()
    used_l0_global: Counter[str] = Counter()
    used_l2_global: Counter[str] = Counter()
    used_l3_global: Counter[str] = Counter()

    def _register(r: dict[str, Any]) -> None:
        used_ids.add(str(r["sample_id"]))
        used_l1_global[str(r["l1_op"])] += 1
        for op in (r.get("l0_ops") or []):
            used_l0_global[str(op)] += 1
        for op in (r.get("l2_ops") or []):
            used_l2_global[str(op)] += 1
        if r.get("l3_op"):
            used_l3_global[str(r["l3_op"])] += 1

    def _pick(
        pool: list[dict[str, Any]],
        used_l1_local: Counter[str],
        require_l1_uncov_global: bool = False,
        prefer_strict_tier: str | None = None,
        prefer_rich_ops: bool = False,
    ) -> dict[str, Any] | None:
        cands = [r for r in pool if str(r["sample_id"]) not in used_ids]
        if not cands:
            return None

        def _score(idx_r: tuple[int, dict[str, Any]]) -> tuple[int, ...]:
            idx, r = idx_r
            l1 = str(r["l1_op"])
            r100_pen = 0 if float(r.get("r100_rel_err") or 0.0) < 0.003 else 1
            uncov_l1_g = 0 if used_l1_global[l1] == 0 else 1
            uncov_l1_l = 0 if used_l1_local[l1] == 0 else 1
            new_l0 = sum(1 for op in (r.get("l0_ops") or []) if used_l0_global[op] == 0)
            new_l2 = sum(1 for op in (r.get("l2_ops") or []) if used_l2_global[op] == 0)
            new_l3 = 1 if (r.get("l3_op") and used_l3_global[str(r["l3_op"])] == 0) else 0
            strict_pen = 0
            if prefer_strict_tier is not None:
                strict_pen = 0 if prefer_strict_tier in (r.get("strict_tiers") or []) else 1
            rich_pen = 0
            if prefer_rich_ops:
                has_l3 = 1 if r.get("l3_op") else 0
                n_l2 = len(r.get("l2_ops") or [])
                rich_pen = -(has_l3 * 2 + min(n_l2, 3))
            if require_l1_uncov_global:
                return (uncov_l1_g, r100_pen, uncov_l1_l, strict_pen, -new_l2, -new_l0, -new_l3, rich_pen, idx)
            return (r100_pen, uncov_l1_l, uncov_l1_g, strict_pen, -new_l2, -new_l0, -new_l3, rich_pen, used_l1_global[l1], idx)

        _, chosen = min(enumerate(cands), key=_score)
        return chosen

    # 1) 6 CONCISE PUBLIC (2 concise_ultra + 2 concise_1feat + 2 concise_2feat)
    conc_picked: list[dict[str, Any]] = []
    conc_l1: Counter[str] = Counter()
    for sub in ("concise_ultra", "concise_ultra", "concise_1feat", "concise_1feat", "concise_2feat", "concise_2feat"):
        cands = [r for r in by_reg.get("concise", []) if str(r.get("sub_regime")) == sub]
        ch = _pick(cands, conc_l1)
        if ch is None:
            ch = _pick(by_reg.get("concise", []), conc_l1)
        if ch is not None:
            _register(ch)
            conc_l1[str(ch["l1_op"])] += 1
            conc_picked.append(ch)

    # 2) 6 NATURAL INDUSTRIAL (2 thin + 2 medium + 2 blocky)
    nat_picked: list[dict[str, Any]] = []
    nat_l1: Counter[str] = Counter()
    for bkt in ("thin", "thin", "medium", "medium", "blocky", "blocky"):
        cands = [r for r in by_reg.get("natural", []) if str((r.get("geo") or {}).get("aspect_bucket")) == bkt]
        ch = _pick(cands, nat_l1)
        if ch is None:
            ch = _pick(by_reg.get("natural", []), nat_l1)
        if ch is not None:
            _register(ch)
            nat_l1[str(ch["l1_op"])] += 1
            nat_picked.append(ch)

    # 3) 6 HARD-80 HIGH-ORDER (6 distinct signature Hard-80 geo tiers!)
    hard_picked: list[dict[str, Any]] = []
    hard_l1: Counter[str] = Counter()
    hard_tiers_plan = [
        "01_oblique_multi_axis",
        "02_freeform_loft_spline",
        "03_sweep_torus_manifold",
        "04_revolve_spoked_hub",
        "05_shell_cavity_housing",
        "06_multiview_sculpt",
    ]
    for tier in hard_tiers_plan:
        cands = [r for r in by_reg.get("hard", []) if tier in (r.get("geo_tiers") or [])]
        ch = _pick(cands, hard_l1, prefer_strict_tier=tier)
        if ch is None:
            ch = _pick(by_reg.get("hard", []), hard_l1)
        if ch is not None:
            _register(ch)
            hard_l1[str(ch["l1_op"])] += 1
            hard_picked.append(ch)

    # 4) 6 CREATIVE CROSS-CLASS OOD (first guarantee any remaining uncovered L1 bodies -> 12/12!)
    crea_picked: list[dict[str, Any]] = []
    crea_l1: Counter[str] = Counter()
    for _ in range(6):
        missing_l1 = [l1 for l1 in all_l1s if used_l1_global[l1] == 0]
        if missing_l1:
            ch = _pick(by_reg.get("creative", []), crea_l1, require_l1_uncov_global=True, prefer_rich_ops=True)
        else:
            ch = _pick(by_reg.get("creative", []), crea_l1, prefer_rich_ops=True)
        if ch is not None:
            _register(ch)
            crea_l1[str(ch["l1_op"])] += 1
            crea_picked.append(ch)

    showcase = conc_picked + nat_picked + hard_picked + crea_picked
    cov_l1 = sorted({str(r["l1_op"]) for r in showcase})
    cov_l0 = sorted({op for r in showcase for op in (r.get("l0_ops") or [])})
    cov_l2 = sorted({op for r in showcase for op in (r.get("l2_ops") or [])})
    cov_l3 = sorted({str(r["l3_op"]) for r in showcase if r.get("l3_op")})
    meta = {
        "total": len(showcase),
        "regime_counts": dict(sorted(Counter(str(r["regime"]) for r in showcase).items())),
        "natural_aspect_counts": dict(sorted(Counter(str((r.get("geo") or {}).get("aspect_bucket")) for r in nat_picked).items())),
        "hard_geo_tiers": sorted({t for r in hard_picked for t in (r.get("geo_tiers") or [])}),
        "hard_strict_tiers": sorted({t for r in hard_picked for t in (r.get("strict_tiers") or [])}),
        "unique_l1_count": len(cov_l1),
        "expected_l1_count": len(all_l1s),
        "covered_l1_ops": cov_l1,
        "missing_l1_ops": sorted(set(all_l1s) - set(cov_l1)),
        "unique_l0_count": len(cov_l0),
        "unique_l2_count": len(cov_l2),
        "unique_l3_count": len(cov_l3),
    }
    return showcase, meta


# ---------------------------------------------------------------------------
# Live Verification + Rendering Worker (runs in cadquery_sandbox)
# ---------------------------------------------------------------------------

def _worker_build_topoop_card(args: tuple[dict[str, Any], str, str, str, bool, float]) -> dict[str, Any]:
    row, tag, out_png_str, thumb_png_str, run_noop, timeout_s = args
    sys.path.insert(0, str(WORKSPACE))
    from baselines.monolithic.registry import exec_cadquery_isolated
    from compobrep.descriptors import (
        classify_hard80_tiers_detailed,
        extract_brep_descriptors,
        extract_code_descriptors,
        voxelize_32,
    )
    from structgram.oracle import audit_cadquery_noop

    code = str(row.get("code") or "")
    sid = str(row.get("sample_id") or tag)
    l1_op = str(row.get("l1_op") or row.get("base_name") or "unknown")
    regime = str(row.get("regime") or "natural")
    sub_regime = str(row.get("sub_regime") or "")
    seed = row.get("seed")

    res = exec_cadquery_isolated(code, timeout=timeout_s, keep_shape=True)
    if not res.valid or res.shape is None:
        return {"ok": False, "stage": "exec", "error": str(res.error), "sample_id": sid, "l1_op": l1_op}

    geo = extract_brep_descriptors(res.shape)
    cd = extract_code_descriptors(code)
    tiers = classify_hard80_tiers_detailed(geo, cd)
    grid = voxelize_32(res.shape, seed=0)
    if grid is None:
        return {"ok": False, "stage": "vox_fail", "sample_id": sid, "l1_op": l1_op}
    packed_vox = np.packbits(grid.reshape(-1)).astype(np.uint8)

    noop_info: dict[str, Any] = {"verdict": "skipped", "weighted_ineffective": None, "sandbox": "bwrap"}
    if run_noop:
        try:
            np_res = audit_cadquery_noop(code, timeout=35.0, sandbox=True)
            noop_info = {
                "verdict": str(np_res.get("verdict") or "unknown"),
                "weighted_ineffective": np_res.get("weighted_ineffective"),
                "sandbox": "bwrap",
            }
        except Exception as exc:  # noqa: BLE001
            noop_info = {"verdict": "error", "weighted_ineffective": None, "sandbox": "bwrap", "error": str(exc)}

    faces = int(geo.get("faces", 0))
    aspect = _aspect_ratio_of(geo)
    aspect_bucket = str(geo.get("aspect_bucket") or "")
    h_dir = float(geo.get("h_dir", 0.0) or 0.0)
    r100_err = float(row.get("r100_rel_err") or 0.0)
    noop_tag = noop_info["verdict"]
    if noop_info.get("weighted_ineffective") is not None:
        noop_tag += f"({noop_info['weighted_ineffective']:.2f})"

    chain_txt = _format_chain_text(row, max_len=74)
    card_title = f"{tag}  ·  {l1_op}  (seed={seed})"
    subtitle = (
        f"{_regime_label(regime)} | {chain_txt} | "
        f"f={faces} | asp={aspect:.1f}x ({aspect_bucket}) | r100={r100_err:.1e} | noop={noop_tag}"
    )
    occ_shape = res.shape.val().wrapped if hasattr(res.shape, "val") else res.shape.wrapped
    try:
        render_meta = render_topoop_4view_card(
            occ_shape,
            title=card_title,
            subtitle=subtitle,
            regime=regime,
            out_png=Path(out_png_str),
            thumb_png=Path(thumb_png_str),
        )
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "stage": "render", "error": f"{type(exc).__name__}: {exc}", "sample_id": sid, "l1_op": l1_op}

    return {
        "ok": True,
        "tag": tag,
        "sample_id": sid,
        "regime": regime,
        "sub_regime": sub_regime,
        "regime_group": _regime_group(regime),
        "regime_label": _regime_label(regime),
        "seed": seed,
        "l0_ops": list(row.get("l0_ops") or []),
        "l1_op": l1_op,
        "l2_ops": list(row.get("l2_ops") or []),
        "l3_op": row.get("l3_op"),
        "op_chain": list(row.get("op_chain") or []),
        "code": code,
        "code_lines": len(code.splitlines()),
        "faces": faces,
        "aspect_max": round(aspect, 3),
        "aspect_bucket": aspect_bucket,
        "h_dir": round(h_dir, 3),
        "r100_rel_err": r100_err,
        "datum_origin_gap": float(row.get("datum_gap") or 0.0),
        "decoration_label": str(row.get("deco_label") or "no_evidence"),
        "noop": noop_info,
        "hard80_strict": list(tiers.get("strict_tiers", [])),
        "hard80_geo": list(tiers.get("geo_tiers", [])),
        "ops": _summarize_ops(cd),
        "render_png": out_png_str,
        "thumb_png": thumb_png_str,
        "render_meta": render_meta,
        "packed_vox": packed_vox,
    }


# ---------------------------------------------------------------------------
# Contact Sheet Builders
# ---------------------------------------------------------------------------

def build_contact_sheet_cross_composition(
    cross_groups: list[dict[str, Any]],
    out_path: Path,
) -> None:
    tw, th = 430, 322
    label_h = 72
    row_hdr_h = 50
    pad = 14
    title_h = 62
    cols = 4
    rows = len(cross_groups)
    W = pad + cols * (tw + pad)
    H = title_h + rows * (row_hdr_h + th + label_h + pad) + pad
    img = Image.new("RGB", (W, H), (241, 245, 249))
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, W, title_h], fill=(15, 23, 42))
    draw.text(
        (20, 11),
        "TopoOp-CAD Cross-Host Composition Proof — 2 Reusable L2 Operators × 4 Distinct L1 Base Bodies",
        fill=(248, 250, 252),
        font=_load_font(20, bold=True),
    )
    draw.text(
        (20, 38),
        "Each row mounts the EXACT same L2 operator on 4 completely different L1 bodies via typed port contracts (zero per-pair glue). Pairwise Oh48 IoU32 proves host diversity.",
        fill=(148, 163, 184),
        font=_load_font(12),
    )

    y = title_h + pad
    row_accents = [(8, 145, 178), (234, 88, 12)]
    for g_idx, cg in enumerate(cross_groups):
        accent = row_accents[g_idx % len(row_accents)]
        draw.rectangle([pad, y, W - pad, y + row_hdr_h - 6], fill=(255, 255, 255), outline=(203, 213, 225))
        draw.rectangle([pad, y, pad + 7, y + row_hdr_h - 6], fill=accent)
        st = cg["iou_stats"]
        hdr_txt = (
            f"Shared L2 Operator: {cg['l2_op']}   [{cg['role']}]   |   "
            f"4 Distinct L1 Hosts   |   Pairwise Oh48 IoU32: min={st['min']:.3f}  mean={st['mean']:.3f}  max={st['max']:.3f}"
        )
        draw.text((pad + 18, y + 12), hdr_txt, fill=(15, 23, 42), font=_load_font(14, bold=True))
        y += row_hdr_h

        for c_idx, v in enumerate(cg["variants"][:cols]):
            x = pad + c_idx * (tw + pad)
            rcol = _regime_badge_color(v["regime"])
            draw.rectangle([x, y, x + tw, y + th + label_h], fill=(255, 255, 255), outline=(203, 213, 225))
            draw.rectangle([x, y, x + tw, y + 5], fill=rcol)
            thumb = Image.open(v["thumb_png"]).convert("RGB").resize((tw - 4, th - 7), Image.LANCZOS)
            img.paste(thumb, (x + 2, y + 5))

            host_txt = f"Host {c_idx+1}: {v['l1_op']}"
            if len(host_txt) > 44:
                host_txt = host_txt[:43] + "…"
            draw.text((x + 10, y + th + 6), host_txt, fill=(15, 23, 42), font=_load_font(13, bold=True))

            l0_s = ",".join(v["l0_ops"]) if v["l0_ops"] else "-"
            l3_s = v["l3_op"] or "none"
            other_l2 = [op for op in v["l2_ops"] if op != cg["l2_op"]]
            chain_line = f"L0={l0_s}  |  +L2={','.join(other_l2) if other_l2 else 'none'}  |  L3={l3_s}"
            if len(chain_line) > 64:
                chain_line = chain_line[:63] + "…"
            draw.text((x + 10, y + th + 26), chain_line, fill=(51, 65, 85), font=_load_font(10))

            noop_s = v["noop"]["verdict"]
            draw.text(
                (x + 10, y + th + 45),
                f"[{v['regime_label']}]  faces={v['faces']}  asp={v['aspect_max']:.1f}x ({v['aspect_bucket']})  noop={noop_s}  lines={v['code_lines']}",
                fill=(100, 116, 139),
                font=_load_font(10),
            )
        y += th + label_h + pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG", optimize=True)


def build_contact_sheet_topoop_24(items: list[dict[str, Any]], out_path: Path) -> None:
    cols = 6
    rows = max(1, math.ceil(len(items) / cols))
    tw, th = 340, 255
    label_h = 66
    pad = 12
    title_h = 62
    W = pad + cols * (tw + pad)
    H = title_h + pad + rows * (th + label_h + pad)
    img = Image.new("RGB", (W, H), (241, 245, 249))
    draw = ImageDraw.Draw(img)

    n_l1 = len({it["l1_op"] for it in items})
    draw.rectangle([0, 0, W, title_h], fill=(15, 23, 42))
    draw.text(
        (20, 11),
        f"TopoOp-CAD {len(items)}-Part Multi-Regime Showcase — 4 Regimes × 6 Parts ({n_l1}/12 L1 Base Bodies Covered)",
        fill=(248, 250, 252),
        font=_load_font(20, bold=True),
    )
    draw.text(
        (20, 38),
        "Banner color:  CYAN = Concise Public (6)   |   BLUE = Natural Industrial [thin/med/blocky] (6)   |   ORANGE = Hard-80 High-Order (6)   |   PURPLE = Creative Cross-Class OOD (6)",
        fill=(148, 163, 184),
        font=_load_font(12),
    )

    for idx, it in enumerate(items):
        r = idx // cols
        c = idx % cols
        x = pad + c * (tw + pad)
        y = title_h + pad + r * (th + label_h + pad)
        rcol = _regime_badge_color(it["regime"])
        draw.rectangle([x, y, x + tw, y + th + label_h], fill=(255, 255, 255), outline=(203, 213, 225))
        draw.rectangle([x, y, x + tw, y + 6], fill=rcol)
        thumb = Image.open(it["thumb_png"]).convert("RGB").resize((tw - 4, th - 8), Image.LANCZOS)
        img.paste(thumb, (x + 2, y + 6))

        l1_disp = f"#{idx+1:02d} {it['l1_op']}"
        if len(l1_disp) > 36:
            l1_disp = l1_disp[:35] + "…"
        draw.text((x + 8, y + th + 5), l1_disp, fill=(15, 23, 42), font=_load_font(12, bold=True))

        l2_str = "+".join(it["l2_ops"]) if it["l2_ops"] else "none"
        if len(l2_str) > 46:
            l2_str = l2_str[:45] + "…"
        draw.text((x + 8, y + th + 23), f"L2: {l2_str}", fill=(51, 65, 85), font=_load_font(10))

        t_str = (
            ",".join(it["hard80_strict"][:1])
            if it["hard80_strict"]
            else (",".join(it["hard80_geo"][:1]) if it["hard80_geo"] else it["aspect_bucket"])
        )
        draw.text(
            (x + 8, y + th + 39),
            f"f={it['faces']}  asp={it['aspect_max']:.1f}x  noop={it['noop']['verdict']}  [{t_str}]",
            fill=(100, 116, 139),
            font=_load_font(10),
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG", optimize=True)


# ---------------------------------------------------------------------------
# Standalone Zero-Dependency Offline HTML Gallery Builder
# ---------------------------------------------------------------------------

def _render_chain_pills_html(item: dict[str, Any], highlight_l2: str | None = None) -> str:
    pills: list[str] = []
    for op in item.get("l0_ops") or []:
        pills.append(f'<span class="op-pill op-l0"><b>L0</b> {html.escape(op)}</span>')
    pills.append(f'<span class="op-pill op-l1"><b>L1</b> {html.escape(item["l1_op"])}</span>')
    for op in item.get("l2_ops") or []:
        hi = " op-l2-hi" if (highlight_l2 and op == highlight_l2) else ""
        pills.append(f'<span class="op-pill op-l2{hi}"><b>L2</b> {html.escape(op)}</span>')
    if item.get("l3_op"):
        pills.append(f'<span class="op-pill op-l3"><b>L3</b> {html.escape(str(item["l3_op"]))}</span>')
    return '<span class="op-arrow">&rarr;</span>'.join(pills)


def _render_card_html(
    item: dict[str, Any],
    card_id: str,
    section_tag: str,
    variant_tag: str = "",
    highlight_l2: str | None = None,
    default_open: bool = False,
) -> str:
    img_uri = _img_to_b64(Path(item["render_png"]))
    grp = item["regime_group"]
    rlabel = item["regime_label"]
    noop_v = item["noop"]["verdict"]
    noop_cls = (
        "badge-ok"
        if noop_v.lower() in ("keep", "pass", "clean", "ok")
        else ("badge-warn" if noop_v.lower() in ("skipped", "unknown", "review") else "badge-bad")
    )
    noop_txt = f"bwrap noop: {noop_v}"
    if item["noop"].get("weighted_ineffective") is not None:
        noop_txt += f" ({item['noop']['weighted_ineffective']:.2f})"

    tiers_strict = ", ".join(item["hard80_strict"]) if item["hard80_strict"] else "none"
    tiers_geo = ", ".join(item["hard80_geo"]) if item["hard80_geo"] else "none"
    ops_txt = item["ops"] or "standard"
    chain_html = _render_chain_pills_html(item, highlight_l2=highlight_l2)
    code_hl = _highlight_python_html(item["code"])
    code_raw_escaped = html.escape(item["code"])
    title_extra = f" · {html.escape(variant_tag)}" if variant_tag else ""
    open_attr = " open" if default_open else ""

    search_blob = " ".join([
        item["sample_id"],
        item["l1_op"],
        item["regime"],
        item["sub_regime"],
        item["aspect_bucket"],
        " ".join(item["l0_ops"]),
        " ".join(item["l2_ops"]),
        str(item["l3_op"] or ""),
        tiers_strict,
        tiers_geo,
        ops_txt,
    ]).lower()

    r100_cls = "badge-ok" if item["r100_rel_err"] < 0.005 else "badge-warn"

    return f"""
<article class="card" data-section="{section_tag}" data-group="{grp}" data-search="{html.escape(search_blob)}">
  <div class="card-head head-{grp}">
    <div>
      <div class="card-title">{html.escape(item['l1_op'])}{title_extra}</div>
      <div class="card-fam">{html.escape(item['sample_id'])} &middot; {html.escape(item['sub_regime'])} &middot; seed={html.escape(str(item['seed']))}</div>
    </div>
    <span class="regime-pill pill-{grp}">{rlabel}</span>
  </div>
  <div class="card-body">
    <div class="chain-row">{chain_html}</div>
    <div class="render-wrap">
      <img src="{img_uri}" alt="{html.escape(item['sample_id'])} 4-view CAD render" loading="lazy" onclick="openModal(this.src, '{html.escape(item['l1_op'] + title_extra + ' (' + item['sample_id'] + ')')}')"/>
    </div>
    <div class="badges">
      <span class="badge">faces: <b>{item['faces']}</b></span>
      <span class="badge">aspect: <b>{item['aspect_max']:.2f}x</b> ({html.escape(item['aspect_bucket'])})</span>
      <span class="badge">h_dir: <b>{item['h_dir']:.3f}</b></span>
      <span class="badge {r100_cls}">r100_err: <b>{item['r100_rel_err']:.2e}</b></span>
      <span class="badge {noop_cls}">{html.escape(noop_txt)}</span>
      <span class="badge">lines: <b>{item['code_lines']}</b></span>
      <span class="badge">tris/edges: <b>{item['render_meta']['triangles']}/{item['render_meta']['edges']}</b></span>
    </div>
    <div class="meta-line">
      <span><b>hard80 strict:</b> {html.escape(tiers_strict)}</span>
      <span><b>geo:</b> {html.escape(tiers_geo)}</span>
      <span><b>cq ops:</b> {html.escape(ops_txt)}</span>
    </div>
    <details class="code-box"{open_attr}>
      <summary>
        <span>Complete CadQuery Source Code ({item['code_lines']} lines, r100-normalized)</span>
        <button type="button" class="copy-btn" onclick="event.stopPropagation(); copyCode('{card_id}', this)">Copy</button>
      </summary>
      <div class="code-scroll">{code_hl}</div>
      <textarea id="raw-{card_id}" class="sr-raw" readonly>{code_raw_escaped}</textarea>
    </details>
  </div>
</article>
"""


def build_html_gallery(
    cross_groups: list[dict[str, Any]],
    showcase_24: list[dict[str, Any]],
    out_html: Path,
    summary_stats: dict[str, Any],
) -> None:
    cnt_grp = Counter(it["regime_group"] for it in showcase_24)
    n_cross = sum(len(cg["variants"]) for cg in cross_groups)
    n_total = len(showcase_24) + n_cross

    sec1_blocks: list[str] = []
    for cg_idx, cg in enumerate(cross_groups):
        mat = cg["iou_matrix"]
        st = cg["iou_stats"]
        rows_tr = []
        for r in range(len(mat)):
            host_short = cg["variants"][r]["l1_op"].replace("l1_", "")
            cells = [f'<th title="{html.escape(cg["variants"][r]["l1_op"])}">H{r+1}</th>']
            for c in range(len(mat)):
                val = mat[r][c]
                if r == c:
                    cells.append('<td class="m-diag">1.000</td>')
                else:
                    cls = "m-low" if val < 0.65 else ("m-mid" if val < 0.80 else "m-high")
                    cells.append(f'<td class="{cls}">{val:.3f}</td>')
            rows_tr.append("<tr>" + "".join(cells) + "</tr>")
        hdr_cols = "<th></th>" + "".join(f"<th>H{c+1}</th>" for c in range(len(mat)))
        cards = "\n".join(
            _render_card_html(
                v,
                f"ch_{cg_idx}_{v_idx}",
                section_tag="crosshost",
                variant_tag=f"Host {v_idx+1}",
                highlight_l2=cg["l2_op"],
                default_open=False,
            )
            for v_idx, v in enumerate(cg["variants"])
        )
        sec1_blocks.append(f"""
<div class="ch-block">
  <div class="ch-header">
    <div>
      <h3>
        <span class="op-pill op-l2 op-l2-hi"><b>SHARED L2</b> {html.escape(cg['l2_op'])}</span>
        <span class="role-chip">{html.escape(cg['role'])}</span>
      </h3>
      <p class="ch-sub">Mounted on <b>4 completely distinct L1 base bodies</b> via typed port contracts (zero per-pair glue) &rarr;
         pairwise Oh48 max IoU<sub>32</sub>:
         <b>min {st['min']:.3f}</b> &middot; <b>mean {st['mean']:.3f}</b> &middot; <b>max {st['max']:.3f}</b></p>
    </div>
    <table class="iou-mat" title="Pairwise Oh48 rotation-invariant 32^3 voxel IoU across the 4 distinct L1 host bodies">
      <thead><tr>{hdr_cols}</tr></thead>
      <tbody>{''.join(rows_tr)}</tbody>
    </table>
  </div>
  <div class="grid-2">{cards}</div>
</div>
""")

    sec2_cards = "\n".join(
        _render_card_html(
            it,
            f"sc_{idx}",
            section_tag="showcase",
            variant_tag=f"#{idx+1:02d}",
            default_open=False,
        )
        for idx, it in enumerate(showcase_24)
    )

    noop_v = summary_stats.get("noop_verdicts") or {}
    noop_summary_txt = ", ".join(f"{k}:{v}" for k, v in sorted(noop_v.items()))
    cross_iou_summary = " / ".join(
        f"{cg['l2_op'].split('_')[1]}={cg['iou_stats']['mean']:.3f}" for cg in cross_groups
    )

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>TopoOp-CAD 3D Engineering Review Gallery</title>
<style>
  :root {{
    --bg: #f1f5f9;
    --card: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --line: #cbd5e1;
    --concise: #0891b2;
    --natural: #1d4ed8;
    --hard80: #ea580c;
    --creative: #7c3aed;
    --crosshost: #0f766e;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--ink); }}
  header {{ background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); color: #f8fafc; padding: 22px 28px; border-bottom: 4px solid #0891b2; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 23px; letter-spacing: -0.015em; }}
  header p {{ margin: 0; color: #94a3b8; font-size: 13px; max-width: 1180px; }}
  .stats-row {{ display: flex; flex-wrap: wrap; gap: 9px; margin-top: 14px; }}
  .stat-chip {{ background: rgba(15,23,42,.65); border: 1px solid #334155; border-radius: 6px; padding: 6px 11px; font-size: 12px; color: #e2e8f0; }}
  .stat-chip b {{ color: #38bdf8; }}
  .sticky-bar {{ position: sticky; top: 0; z-index: 50; background: rgba(241,245,249,.95); backdrop-filter: blur(8px); border-bottom: 1px solid var(--line); padding: 12px 24px; }}
  .toolbar {{ max-width: 1720px; margin: 0 auto; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 7px; }}
  .tab {{ border: 1px solid var(--line); background: #fff; color: var(--ink); padding: 7px 13px; border-radius: 999px; cursor: pointer; font-size: 12.5px; font-weight: 700; transition: all .12s ease; }}
  .tab:hover {{ border-color: #64748b; }}
  .tab.active {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
  .tab[data-tab="concise"].active {{ background: var(--concise); border-color: var(--concise); }}
  .tab[data-tab="natural"].active {{ background: var(--natural); border-color: var(--natural); }}
  .tab[data-tab="hard80"].active {{ background: var(--hard80); border-color: var(--hard80); }}
  .tab[data-tab="creative"].active {{ background: var(--creative); border-color: var(--creative); }}
  .tab[data-tab="crosshost"].active {{ background: var(--crosshost); border-color: var(--crosshost); }}
  .tools-right {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .search {{ padding: 7px 12px; border: 1px solid var(--line); border-radius: 6px; font-size: 12.5px; min-width: 260px; background: #fff; }}
  .util-btn {{ border: 1px solid var(--line); background: #fff; color: #334155; padding: 6px 10px; border-radius: 6px; cursor: pointer; font-size: 11.5px; font-weight: 600; }}
  .util-btn:hover {{ background: #e2e8f0; }}
  main {{ max-width: 1720px; margin: 0 auto; padding: 20px 24px 64px; }}
  section {{ margin-bottom: 36px; }}
  .sec-title {{ font-size: 18px; margin: 0 0 12px 0; padding-bottom: 7px; border-bottom: 2px solid #cbd5e1; display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }}
  .sec-sub {{ font-size: 12.5px; font-weight: 500; color: var(--muted); }}
  .ch-block {{ background: #e2e8f0; border: 1px solid #cbd5e1; border-radius: 10px; padding: 14px; margin-bottom: 20px; }}
  .ch-header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 12px; background: #fff; padding: 12px 16px; border-radius: 8px; border: 1px solid var(--line); }}
  .ch-header h3 {{ margin: 0 0 5px 0; font-size: 15px; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .role-chip {{ font-size: 11px; font-weight: 600; color: #334155; background: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 999px; padding: 2px 9px; }}
  .ch-sub {{ margin: 0; font-size: 12.5px; color: var(--muted); }}
  table.iou-mat {{ border-collapse: collapse; font-size: 11px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  table.iou-mat th, table.iou-mat td {{ border: 1px solid #cbd5e1; padding: 3px 7px; text-align: center; }}
  table.iou-mat th {{ background: #f8fafc; color: #334155; }}
  td.m-diag {{ background: #e2e8f0; color: #64748b; }}
  td.m-low {{ background: #dcfce7; color: #166534; font-weight: 600; }}
  td.m-mid {{ background: #fef9c3; color: #854d0e; font-weight: 600; }}
  td.m-high {{ background: #fee2e2; color: #991b1b; font-weight: 600; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }}
  @media (max-width: 1120px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .card {{ background: var(--card); border: 1px solid var(--line); border-radius: 9px; overflow: hidden; box-shadow: 0 1px 3px rgba(15,23,42,.06); }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; padding: 10px 14px; border-bottom: 1px solid var(--line); background: #f8fafc; }}
  .head-concise {{ border-left: 5px solid var(--concise); }}
  .head-natural {{ border-left: 5px solid var(--natural); }}
  .head-hard80 {{ border-left: 5px solid var(--hard80); }}
  .head-creative {{ border-left: 5px solid var(--creative); }}
  .card-title {{ font-size: 14px; font-weight: 700; color: var(--ink); }}
  .card-fam {{ font-size: 11px; color: var(--muted); margin-top: 2px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .regime-pill {{ font-size: 10px; font-weight: 700; padding: 3px 9px; border-radius: 999px; color: #fff; letter-spacing: .04em; white-space: nowrap; }}
  .pill-concise {{ background: var(--concise); }}
  .pill-natural {{ background: var(--natural); }}
  .pill-hard80 {{ background: var(--hard80); }}
  .pill-creative {{ background: var(--creative); }}
  .card-body {{ padding: 10px 12px 12px; }}
  .chain-row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 5px; margin-bottom: 9px; padding: 6px 8px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; }}
  .op-pill {{ font-size: 10.5px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; padding: 2px 7px; border-radius: 5px; border: 1px solid transparent; display: inline-flex; align-items: center; gap: 4px; }}
  .op-pill b {{ font-size: 9.5px; opacity: .82; }}
  .op-l0 {{ background: #e0f2fe; border-color: #7dd3fc; color: #0c4a6e; }}
  .op-l1 {{ background: #e0e7ff; border-color: #a5b4fc; color: #1e1b4b; font-weight: 600; }}
  .op-l2 {{ background: #fef3c7; border-color: #fcd34d; color: #78350f; }}
  .op-l2-hi {{ background: #0f766e; border-color: #0f766e; color: #ffffff; font-weight: 700; box-shadow: 0 0 0 2px rgba(15,118,110,.22); }}
  .op-l3 {{ background: #f3e8ff; border-color: #d8b4fe; color: #581c87; }}
  .op-arrow {{ color: #94a3b8; font-weight: 700; font-size: 11px; }}
  .render-wrap {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; overflow: hidden; }}
  .render-wrap img {{ width: 100%; height: auto; display: block; cursor: zoom-in; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 5px; margin-top: 9px; }}
  .badge {{ font-size: 11px; background: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 4px; padding: 2px 6px; color: #334155; }}
  .badge-ok {{ background: #dcfce7; border-color: #86efac; color: #166534; }}
  .badge-warn {{ background: #fef9c3; border-color: #fde047; color: #854d0e; }}
  .badge-bad {{ background: #fee2e2; border-color: #fca5a5; color: #991b1b; }}
  .meta-line {{ margin-top: 7px; font-size: 11px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 12px; }}
  details.code-box {{ margin-top: 9px; border: 1px solid #cbd5e1; border-radius: 6px; background: #0f172a; color: #e2e8f0; }}
  details.code-box summary {{ cursor: pointer; padding: 7px 10px; font-size: 12px; font-weight: 600; display: flex; align-items: center; justify-content: space-between; list-style: none; user-select: none; background: #1e293b; border-radius: 5px; }}
  details.code-box[open] summary {{ border-bottom: 1px solid #334155; border-bottom-left-radius: 0; border-bottom-right-radius: 0; }}
  .copy-btn {{ background: #0891b2; color: #fff; border: none; border-radius: 4px; padding: 3px 10px; font-size: 11px; font-weight: 600; cursor: pointer; }}
  .copy-btn:hover {{ background: #0e7490; }}
  .code-scroll {{ max-height: 440px; overflow: auto; padding: 8px 0; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11.5px; line-height: 1.45; }}
  .cl {{ display: flex; padding: 0 10px 0 0; white-space: pre; }}
  .cl:hover {{ background: rgba(255,255,255,.05); }}
  .ln {{ width: 42px; text-align: right; padding-right: 10px; color: #64748b; user-select: none; flex-shrink: 0; }}
  .tok-kw {{ color: #93c5fd; font-weight: 600; }}
  .tok-str {{ color: #86efac; }}
  .tok-num {{ color: #fcd34d; }}
  .tok-com {{ color: #64748b; font-style: italic; }}
  .tok-bi {{ color: #f9a8d4; }}
  .sr-raw {{ display: none; }}
  .modal {{ display: none; position: fixed; inset: 0; background: rgba(15,23,42,.90); z-index: 999; align-items: center; justify-content: center; padding: 20px; flex-direction: column; }}
  .modal.open {{ display: flex; }}
  .modal img {{ max-width: 96vw; max-height: 88vh; border-radius: 6px; box-shadow: 0 20px 50px rgba(0,0,0,.55); }}
  .modal-cap {{ color: #e2e8f0; margin-top: 10px; font-size: 13px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .hidden {{ display: none !important; }}
</style>
</head>
<body>
<header>
  <h1>TopoOp-CAD — 3D Multi-View Engineering Inspection Gallery</h1>
  <p>Zero-dependency standalone offline review gallery for <code>scale2400_topoop</code>: 4-view Phong-shaded B-Rep meshes with depth-tested topological edges, typed <code>L0 &rarr; L1 &rarr; L2* &rarr; L3</code> operator chains, cross-host composability proof, official <code>bwrap</code> <code>cadquery-noop</code> verification, and complete r100-normalized CadQuery source code.</p>
  <div class="stats-row">
    <span class="stat-chip">Total Cards: <b>{n_total}</b> ({n_cross} Cross-Host + {len(showcase_24)} Showcase)</span>
    <span class="stat-chip">L1 Bodies Covered: <b>{summary_stats['showcase_meta']['unique_l1_count']}/{summary_stats['showcase_meta']['expected_l1_count']}</b></span>
    <span class="stat-chip">Cross-Host Oh48 IoU<sub>32</sub> Mean: <b>{html.escape(cross_iou_summary)}</b></span>
    <span class="stat-chip">bwrap cadquery-noop: <b>{html.escape(noop_summary_txt)}</b></span>
    <span class="stat-chip">Build Failures: <b>{len(summary_stats.get('build_failures', []))}</b></span>
    <span class="stat-chip">Generated: <b>{html.escape(summary_stats.get('created_at', ''))}</b></span>
  </div>
</header>

<div class="sticky-bar">
  <div class="toolbar">
    <div class="tabs">
      <button class="tab active" data-tab="all" onclick="filterTab('all', this)">All ({n_total})</button>
      <button class="tab" data-tab="concise" onclick="filterTab('concise', this)">Concise ({cnt_grp['concise']})</button>
      <button class="tab" data-tab="natural" onclick="filterTab('natural', this)">Natural ({cnt_grp['natural']})</button>
      <button class="tab" data-tab="hard80" onclick="filterTab('hard80', this)">Hard-80 ({cnt_grp['hard80']})</button>
      <button class="tab" data-tab="creative" onclick="filterTab('creative', this)">Creative OOD ({cnt_grp['creative']})</button>
      <button class="tab" data-tab="crosshost" onclick="filterTab('crosshost', this)">Cross-Host Proof ({n_cross})</button>
    </div>
    <div class="tools-right">
      <input class="search" type="search" placeholder="Search L0/L1/L2/L3 op, tier, aspect, sample_id..." oninput="filterSearch(this.value)"/>
      <button type="button" class="util-btn" onclick="toggleAllCode(true)">Expand Code</button>
      <button type="button" class="util-btn" onclick="toggleAllCode(false)">Collapse Code</button>
    </div>
  </div>
</div>

<main>
  <section id="sec-crosshost">
    <h2 class="sec-title">
      <span>Section 1 &mdash; Cross-Host Composition Proof (2 Reusable L2 Operators &times; 4 Distinct L1 Base Bodies)</span>
      <span class="sec-sub">Zero per-pair glue &middot; Typed port contracts &middot; Pairwise Oh48 IoU<sub>32</sub></span>
    </h2>
    {''.join(sec1_blocks)}
  </section>

  <section id="sec-showcase">
    <h2 class="sec-title">
      <span>Section 2 &mdash; {len(showcase_24)}-Part Multi-Regime Showcase (6 Concise &middot; 6 Natural &middot; 6 Hard-80 &middot; 6 Creative OOD)</span>
      <span class="sec-sub">All {summary_stats['showcase_meta']['unique_l1_count']}/12 L1 bodies &middot; {summary_stats['showcase_meta']['unique_l0_count']} L0 &middot; {summary_stats['showcase_meta']['unique_l2_count']} L2 &middot; {summary_stats['showcase_meta']['unique_l3_count']} L3 ops</span>
    </h2>
    <div id="sec2-grid" class="grid-2">{sec2_cards}</div>
  </section>
</main>

<div id="modal" class="modal" onclick="this.classList.remove('open')">
  <img id="modal-img" src="" alt="zoom"/>
  <div id="modal-cap" class="modal-cap"></div>
</div>

<script>
  let curTab = 'all';
  let curQuery = '';

  function applyFilters() {{
    const secCH = document.getElementById('sec-crosshost');
    const secSC = document.getElementById('sec-showcase');

    const showCH = (curTab === 'all' || curTab === 'crosshost');
    const showSC = (curTab !== 'crosshost');

    secCH.classList.toggle('hidden', !showCH);
    secSC.classList.toggle('hidden', !showSC);

    if (showCH) {{
      secCH.querySelectorAll('.card').forEach(c => {{
        const qOk = (!curQuery) || (c.dataset.search || '').includes(curQuery);
        c.style.display = qOk ? '' : 'none';
      }});
    }}
    if (showSC) {{
      secSC.querySelectorAll('.card').forEach(c => {{
        const gOk = (curTab === 'all') || (c.dataset.group === curTab);
        const qOk = (!curQuery) || (c.dataset.search || '').includes(curQuery);
        c.style.display = (gOk && qOk) ? '' : 'none';
      }});
    }}
  }}

  function filterTab(tab, btn) {{
    curTab = tab;
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    btn.classList.add('active');
    applyFilters();
  }}

  function filterSearch(q) {{
    curQuery = (q || '').trim().toLowerCase();
    applyFilters();
  }}

  function toggleAllCode(openState) {{
    document.querySelectorAll('details.code-box').forEach(d => {{ d.open = openState; }});
  }}

  function copyCode(id, btn) {{
    const ta = document.getElementById('raw-' + id);
    if (!ta) return;
    const text = ta.value;
    if (navigator.clipboard && navigator.clipboard.writeText) {{
      navigator.clipboard.writeText(text).then(() => flashBtn(btn));
    }} else {{
      ta.style.display = 'block'; ta.select(); document.execCommand('copy'); ta.style.display = 'none'; flashBtn(btn);
    }}
  }}

  function flashBtn(btn) {{
    const old = btn.textContent;
    btn.textContent = 'Copied!';
    setTimeout(() => btn.textContent = old, 1200);
  }}

  function openModal(src, cap) {{
    document.getElementById('modal-img').src = src;
    document.getElementById('modal-cap').textContent = cap;
    document.getElementById('modal').classList.add('open');
  }}

  document.addEventListener('keydown', e => {{
    if (e.key === 'Escape') document.getElementById('modal').classList.remove('open');
  }});
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page, encoding="utf-8")


# ---------------------------------------------------------------------------
# Export .py scripts helper
# ---------------------------------------------------------------------------

def _export_scripts(items: list[dict[str, Any]], out_dir: Path, prefix_fn) -> list[str]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for idx, it in enumerate(items):
        fname = prefix_fn(idx, it)
        fpath = out_dir / fname
        code = it["code"]
        if not code.endswith("\n"):
            code += "\n"
        fpath.write_text(code, encoding="utf-8")
        written.append(str(fpath))
    return written


# ---------------------------------------------------------------------------
# Main Orchestration
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Build TopoOp-CAD 3D multi-view renders & standalone HTML gallery")
    parser.add_argument("--samples-jsonl", default=DEFAULT_SAMPLES_JSONL)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--planar-l2", default="l2_f01_cbore_bolt_ring")
    parser.add_argument("--highorder-l2", default="l2_f15_swept_bypass_tube")
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=25.0)
    parser.add_argument("--skip-noop", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, str(WORKSPACE))
    t0 = time.monotonic()
    out_dir = Path(args.out_dir).resolve()
    renders_dir = out_dir / "renders"
    thumbs_dir = out_dir / "thumbs"
    renders_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        json.loads(ln)
        for ln in Path(args.samples_jsonl).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    rows = [r for r in rows if r.get("ok", True) and r.get("code")]
    print(f"[gallery] Loaded {len(rows)} valid samples from {args.samples_jsonl}", flush=True)

    # 1) Select Cross-Composition Proof (2 L2 ops x 4 distinct L1 hosts)
    cross_plan = _select_cross_composition(
        rows,
        planar_l2=args.planar_l2,
        highorder_l2=args.highorder_l2,
        seed=int(args.seed),
    )
    cross_ids = {str(r["sample_id"]) for cg in cross_plan for r in cg["rows"]}
    for cg in cross_plan:
        print(
            f"[select-cross] {cg['l2_op']} -> {len(cg['rows'])} hosts: {[r['l1_op'] for r in cg['rows']]}",
            flush=True,
        )

    # 2) Select 24-Part Multi-Regime Showcase (disjoint from cross-host proof, covering all 12 L1 bodies)
    showcase_plan, showcase_meta = _select_showcase_24(rows, exclude_ids=cross_ids, seed=int(args.seed))
    print(
        f"[select-24] total={showcase_meta['total']} regimes={showcase_meta['regime_counts']} "
        f"L1={showcase_meta['unique_l1_count']}/{showcase_meta['expected_l1_count']} "
        f"nat_aspects={showcase_meta['natural_aspect_counts']} "
        f"hard_tiers={len(showcase_meta['hard_geo_tiers'])} "
        f"L0={showcase_meta['unique_l0_count']} L2={showcase_meta['unique_l2_count']} L3={showcase_meta['unique_l3_count']}",
        flush=True,
    )
    if showcase_meta["unique_l1_count"] < showcase_meta["expected_l1_count"]:
        raise RuntimeError(f"Showcase 24 missed L1 bodies: {showcase_meta['missing_l1_ops']}")

    # 3) Build & render all 32 cards in parallel (with official bwrap cadquery-noop audit)
    run_noop = not bool(args.skip_noop)
    n_workers = max(1, min(int(args.workers), 24))
    ctx = mp.get_context("fork")

    tasks: list[tuple[str, int, int, tuple[dict[str, Any], str, str, str, bool, float]]] = []
    for cg_idx, cg in enumerate(cross_plan):
        for h_idx, row in enumerate(cg["rows"]):
            tag = f"CH{cg_idx+1}-H{h_idx+1}"
            out_png = renders_dir / f"ch_{cg_idx+1}_{cg['l2_op']}_h{h_idx+1}_{row['l1_op']}.png"
            thumb_png = thumbs_dir / f"ch_{cg_idx+1}_{cg['l2_op']}_h{h_idx+1}_{row['l1_op']}.png"
            tasks.append(("cross", cg_idx, h_idx, (row, tag, str(out_png), str(thumb_png), run_noop, float(args.timeout))))

    for s_idx, row in enumerate(showcase_plan):
        tag = f"S{s_idx+1:02d}"
        out_png = renders_dir / f"s24_{s_idx+1:02d}_{row['regime']}_{row['l1_op']}.png"
        thumb_png = thumbs_dir / f"s24_{s_idx+1:02d}_{row['regime']}_{row['l1_op']}.png"
        tasks.append(("showcase", 0, s_idx, (row, tag, str(out_png), str(thumb_png), run_noop, float(args.timeout))))

    cross_results: list[list[dict[str, Any]]] = [[] for _ in cross_plan]
    showcase_results: list[tuple[int, dict[str, Any]]] = []
    build_failures: list[dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
        futs = [(kind, g_idx, i_idx, pool.submit(_worker_build_topoop_card, payload)) for kind, g_idx, i_idx, payload in tasks]
        for kind, g_idx, i_idx, fut in futs:
            try:
                res = fut.result(timeout=float(args.timeout) + 60.0)
            except FuturesTimeoutError:
                res = {"ok": False, "stage": "timeout", "kind": kind, "idx": i_idx}
            except Exception as exc:  # noqa: BLE001
                res = {"ok": False, "stage": "worker_exc", "error": f"{type(exc).__name__}: {exc}", "kind": kind, "idx": i_idx}
            if res.get("ok"):
                if kind == "cross":
                    cross_results[g_idx].append((i_idx, res))  # type: ignore[arg-type]
                else:
                    showcase_results.append((i_idx, res))
            else:
                build_failures.append(res)

    cross_groups: list[dict[str, Any]] = []
    for cg_idx, cg in enumerate(cross_plan):
        ordered = [r for _, r in sorted(cross_results[cg_idx], key=lambda t: t[0])]  # type: ignore[index]
        mat, st = _compute_pairwise_iou_oh48(ordered) if len(ordered) >= 2 else ([], {"min": 0.0, "mean": 0.0, "max": 0.0})
        cross_groups.append({
            "l2_op": cg["l2_op"],
            "role": cg["role"],
            "variants": ordered,
            "iou_matrix": mat,
            "iou_stats": st,
        })
        print(
            f"[cross-host] {cg['l2_op']}: {len(ordered)}/4 ok, distinct_L1={len({v['l1_op'] for v in ordered})}, "
            f"Oh48 IoU32 min/mean/max={st['min']}/{st['mean']}/{st['max']}",
            flush=True,
        )

    showcase_24 = [r for _, r in sorted(showcase_results, key=lambda t: t[0])]
    print(f"[showcase-24] rendered={len(showcase_24)}/24, failures={len(build_failures)}", flush=True)

    # 4) Contact sheets
    cs_cross = out_dir / "contact_sheet_cross_composition.png"
    cs_24 = out_dir / "contact_sheet_topoop_24.png"
    build_contact_sheet_cross_composition(cross_groups, cs_cross)
    build_contact_sheet_topoop_24(showcase_24, cs_24)

    # 5) Export standalone .py scripts
    cross_flat = [
        (cg_idx + 1, cg["l2_op"], v)
        for cg_idx, cg in enumerate(cross_groups)
        for v in cg["variants"]
    ]
    scripts_24 = _export_scripts(
        showcase_24,
        out_dir / "samples_24",
        lambda i, it: f"{i+1:02d}_{it['regime']}_{it['l1_op']}_s{it['seed']}.py",
    )
    cross_scripts_dir = out_dir / "samples_cross_host"
    if cross_scripts_dir.exists():
        shutil.rmtree(cross_scripts_dir)
    cross_scripts_dir.mkdir(parents=True, exist_ok=True)
    scripts_cross: list[str] = []
    for row_no, l2_op, it in cross_flat:
        h_idx = it["tag"].split("-H")[-1]
        fname = f"row{row_no}_{l2_op}__host{h_idx}_{it['l1_op']}_s{it['seed']}.py"
        fpath = cross_scripts_dir / fname
        code = it["code"] if it["code"].endswith("\n") else (it["code"] + "\n")
        fpath.write_text(code, encoding="utf-8")
        scripts_cross.append(str(fpath))

    all_cards = [v for cg in cross_groups for v in cg["variants"]] + showcase_24
    noop_audited = sum(1 for c in all_cards if c["noop"]["verdict"] != "skipped")

    summary_stats = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source": str(Path(args.samples_jsonl).resolve()),
        "total_cards": len(all_cards),
        "showcase_count": len(showcase_24),
        "cross_host_count": sum(len(cg["variants"]) for cg in cross_groups),
        "showcase_meta": showcase_meta,
        "cross_composition_groups": [
            {
                "l2_op": cg["l2_op"],
                "role": cg["role"],
                "n_hosts": len(cg["variants"]),
                "distinct_l1_hosts": [v["l1_op"] for v in cg["variants"]],
                "sample_ids": [v["sample_id"] for v in cg["variants"]],
                "regimes": [v["regime"] for v in cg["variants"]],
                "faces": [v["faces"] for v in cg["variants"]],
                "noop_verdicts": [v["noop"]["verdict"] for v in cg["variants"]],
                "iou_stats": cg["iou_stats"],
                "iou_matrix": cg["iou_matrix"],
            }
            for cg in cross_groups
        ],
        "showcase_items": [
            {
                "idx": i + 1,
                "sample_id": it["sample_id"],
                "regime": it["regime"],
                "sub_regime": it["sub_regime"],
                "l0_ops": it["l0_ops"],
                "l1_op": it["l1_op"],
                "l2_ops": it["l2_ops"],
                "l3_op": it["l3_op"],
                "faces": it["faces"],
                "aspect_max": it["aspect_max"],
                "aspect_bucket": it["aspect_bucket"],
                "r100_rel_err": it["r100_rel_err"],
                "noop": it["noop"],
                "hard80_strict": it["hard80_strict"],
                "hard80_geo": it["hard80_geo"],
                "code_lines": it["code_lines"],
            }
            for i, it in enumerate(showcase_24)
        ],
        "noop_audited": noop_audited,
        "noop_verdicts": dict(sorted(Counter(c["noop"]["verdict"] for c in all_cards).items())),
        "build_failures": build_failures,
        "outputs": {
            "html_gallery": str(out_dir / "index.html"),
            "contact_sheet_cross_composition": str(cs_cross),
            "contact_sheet_topoop_24": str(cs_24),
            "samples_24_dir": str(out_dir / "samples_24"),
            "samples_24_count": len(scripts_24),
            "samples_cross_host_dir": str(cross_scripts_dir),
            "samples_cross_host_count": len(scripts_cross),
        },
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }

    build_html_gallery(cross_groups, showcase_24, out_dir / "index.html", summary_stats)
    (out_dir / "gallery_summary.json").write_text(json.dumps(summary_stats, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "html": str(out_dir / "index.html"),
        "html_mb": round((out_dir / "index.html").stat().st_size / (1024 * 1024), 2),
        "contact_sheet_cross_composition": str(cs_cross),
        "contact_sheet_topoop_24": str(cs_24),
        "total_cards": len(all_cards),
        "build_failures": len(build_failures),
        "showcase_l1_coverage": f"{showcase_meta['unique_l1_count']}/{showcase_meta['expected_l1_count']}",
        "cross_host_iou": {cg["l2_op"]: cg["iou_stats"] for cg in cross_groups},
        "noop_verdicts": summary_stats["noop_verdicts"],
        "samples_24_count": len(scripts_24),
        "samples_cross_host_count": len(scripts_cross),
        "elapsed_seconds": summary_stats["elapsed_seconds"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
