#!/usr/bin/env python3
"""Build crisp 4-view CAD renders, contact sheets, and a standalone offline HTML
inspection gallery for StructGram grammars or sampled JSONL archives.

Zero external CDN dependencies: all renders are embedded as base64 PNGs inside
index.html so it opens instantaneously via file:// in any browser.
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
import os
from pathlib import Path
import random
import re
import sys
import time
import tokenize
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORKSPACE = Path(os.environ.get("CAD_SYNTH_ROOT", str(Path(__file__).resolve().parents[1])))


# ---------------------------------------------------------------------------
# Font helper
# ---------------------------------------------------------------------------

def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for p in candidates:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# OCC tessellation + smooth-per-face numpy Z-buffer CAD renderer
# ---------------------------------------------------------------------------

def _extract_brep_mesh_and_edges(occ_shape: Any) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]:
    """Tessellate an OCC TopoDS_Shape into triangles, per-face smooth vertex normals, and edge polylines.

    Returns:
        tris: (T, 3, 3) float32 vertex coordinates
        vnorms: (T, 3, 3) float32 per-face smooth vertex normals (sharp across B-Rep face seams)
        edges: list of (K, 3) float32 polylines
        bmin, bmax: (3,) float32 bounds
    """
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.Bnd import Bnd_Box
    from OCP.GCPnts import GCPnts_UniformDeflection
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(occ_shape, box)
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    diag = float(math.sqrt((xmax - xmin) ** 2 + (ymax - ymin) ** 2 + (zmax - zmin) ** 2))
    diag = max(diag, 1e-3)

    lin_def = 0.0045 * diag
    mesh = BRepMesh_IncrementalMesh(occ_shape, lin_def, False, 0.24, True)
    mesh.Perform()

    tri_chunks: list[np.ndarray] = []
    norm_chunks: list[np.ndarray] = []

    f_exp = TopExp_Explorer(occ_shape, TopAbs_FACE)
    while f_exp.More():
        face = TopoDS.Face_s(f_exp.Current())
        f_exp.Next()
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None:
            continue
        nb_nodes = tri.NbNodes()
        nb_tris = tri.NbTriangles()
        if nb_nodes < 3 or nb_tris < 1:
            continue
        trsf = loc.Transformation()
        verts = np.empty((nb_nodes, 3), dtype=np.float32)
        for i in range(1, nb_nodes + 1):
            p = tri.Node(i).Transformed(trsf)
            verts[i - 1, 0] = p.X()
            verts[i - 1, 1] = p.Y()
            verts[i - 1, 2] = p.Z()

        idx = np.empty((nb_tris, 3), dtype=np.int32)
        rev = face.Orientation() == TopAbs_REVERSED
        for i in range(1, nb_tris + 1):
            t = tri.Triangle(i)
            n1, n2, n3 = t.Get()
            if rev:
                idx[i - 1] = (n1 - 1, n3 - 1, n2 - 1)
            else:
                idx[i - 1] = (n1 - 1, n2 - 1, n3 - 1)

        ft = verts[idx]  # (nb_tris, 3, 3)
        e1 = ft[:, 1] - ft[:, 0]
        e2 = ft[:, 2] - ft[:, 0]
        fn = np.cross(e1, e2)  # area-weighted face normal per triangle
        vnorm_accum = np.zeros_like(verts, dtype=np.float64)
        np.add.at(vnorm_accum, idx[:, 0], fn)
        np.add.at(vnorm_accum, idx[:, 1], fn)
        np.add.at(vnorm_accum, idx[:, 2], fn)
        lens = np.linalg.norm(vnorm_accum, axis=1, keepdims=True)
        lens = np.where(lens < 1e-12, 1.0, lens)
        vnorm_unit = (vnorm_accum / lens).astype(np.float32)
        tri_chunks.append(ft)
        norm_chunks.append(vnorm_unit[idx])

    if not tri_chunks:
        raise ValueError("Empty triangulation from OCC shape")

    tris = np.concatenate(tri_chunks, axis=0)
    vnorms = np.concatenate(norm_chunks, axis=0)

    # Extract unique B-Rep topological edges for crisp dark edge overlay.
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedMapOfShape

    edge_map = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(occ_shape, TopAbs_EDGE, edge_map)

    edges: list[np.ndarray] = []
    edge_def = 0.0035 * diag
    for ei in range(1, edge_map.Extent() + 1):
        edge = TopoDS.Edge_s(edge_map.FindKey(ei))
        if BRep_Tool.Degenerated_s(edge):
            continue
        try:
            curve = BRepAdaptor_Curve(edge)
            first = curve.FirstParameter()
            last = curve.LastParameter()
            if not (math.isfinite(first) and math.isfinite(last)) or last <= first:
                continue
            algo = GCPnts_UniformDeflection(curve, edge_def, first, last, True)
            if algo.IsDone() and algo.NbPoints() >= 2:
                pts = np.empty((algo.NbPoints(), 3), dtype=np.float32)
                for i in range(1, algo.NbPoints() + 1):
                    p = algo.Value(i)
                    pts[i - 1] = (p.X(), p.Y(), p.Z())
                edges.append(pts)
                continue
        except Exception:
            pass
        # Fallback uniform parameter sampling.
        try:
            curve = BRepAdaptor_Curve(edge)
            first, last = curve.FirstParameter(), curve.LastParameter()
            if math.isfinite(first) and math.isfinite(last) and last > first:
                ts = np.linspace(first, last, 20)
                pts = np.empty((len(ts), 3), dtype=np.float32)
                for i, tval in enumerate(ts):
                    p = curve.Value(float(tval))
                    pts[i] = (p.X(), p.Y(), p.Z())
                edges.append(pts)
        except Exception:
            continue

    bmin = np.array([xmin, ymin, zmin], dtype=np.float32)
    bmax = np.array([xmax, ymax, zmax], dtype=np.float32)
    return tris, vnorms, edges, bmin, bmax


def _camera_basis(az_deg: float, el_deg: float) -> np.ndarray:
    """Return 3x3 rotation matrix R mapping world xyz -> camera (right, up, forward-toward-viewer)."""
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    # Viewer direction from origin toward camera.
    vx = math.cos(el) * math.cos(az)
    vy = math.cos(el) * math.sin(az)
    vz = math.sin(el)
    forward = np.array([vx, vy, vz], dtype=np.float32)
    up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if abs(float(np.dot(forward, up_hint))) > 0.99:
        up_hint = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(up_hint, forward)
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    up /= np.linalg.norm(up)
    return np.stack([right, up, forward], axis=0)  # (3, 3)


def _make_bg_gradient(w: int, h: int) -> np.ndarray:
    top = np.array([247, 250, 253], dtype=np.float32)
    bot = np.array([229, 236, 244], dtype=np.float32)
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    grad = top[None, None, :] * (1.0 - t) + bot[None, None, :] * t
    return np.repeat(grad, w, axis=1)


def _rasterize_view(
    tris: np.ndarray,
    vnorms: np.ndarray,
    edges: list[np.ndarray],
    center: np.ndarray,
    scale_radius: float,
    az_deg: float,
    el_deg: float,
    w: int,
    h: int,
    base_rgb: tuple[float, float, float] = (0.45, 0.61, 0.78),
    label: str = "",
    draw_triad: bool = True,
) -> Image.Image:
    """Orthographic Z-buffered Phong-shaded CAD view with depth-tested dark B-Rep edge overlay."""
    R = _camera_basis(az_deg, el_deg)

    # Transform triangles & normals into camera space (centered at bbox center).
    tc = (tris - center[None, None, :]) @ R.T  # (T, 3, 3)
    nc = vnorms @ R.T  # (T, 3, 3)

    # Orthographic fit to bounding sphere of this view's projected extents with clean margin.
    # Use a slightly tight per-view fit blended with global sphere so views stay readable.
    px_all = tc[:, :, 0]
    py_all = tc[:, :, 1]
    pz_all = tc[:, :, 2]
    span_x = float(px_all.max() - px_all.min())
    span_y = float(py_all.max() - py_all.min())
    cx_p = 0.5 * float(px_all.max() + px_all.min())
    cy_p = 0.5 * float(py_all.max() + py_all.min())
    half_w = max(span_x, 1e-3) * 0.5
    half_h = max(span_y, 1e-3) * 0.5
    fit_scale = min((w * 0.80) / (2.0 * half_w), (h * 0.78) / (2.0 * half_h))

    sx = (px_all - cx_p) * fit_scale + (w * 0.5)
    sy = -(py_all - cy_p) * fit_scale + (h * 0.52)
    sz = pz_all

    z_min = float(sz.min())
    z_max = float(sz.max())
    z_span = max(z_max - z_min, 1e-3)

    img = _make_bg_gradient(w, h)
    zbuf = np.full((h, w), -np.inf, dtype=np.float32)

    # Camera-space lighting (SolidWorks-inspired studio 3-point + hemisphere).
    l_key = np.array([-0.45, 0.55, 0.70], dtype=np.float32); l_key /= np.linalg.norm(l_key)
    l_fill = np.array([0.70, -0.20, 0.68], dtype=np.float32); l_fill /= np.linalg.norm(l_fill)
    l_rim = np.array([0.25, 0.72, -0.64], dtype=np.float32); l_rim /= np.linalg.norm(l_rim)
    view_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    half_key = l_key + view_dir; half_key /= np.linalg.norm(half_key)
    base = np.array(base_rgb, dtype=np.float32) * 255.0
    spec_col = np.array([235.0, 244.0, 255.0], dtype=np.float32)

    # Rasterize triangles (tight bbox per triangle, vectorized inside bbox).
    # Sort front-to-back? Not strictly necessary with z-buffer, slight speedup on opaque parts.
    # For fast execution, precompute integer bboxes and clip to screen.
    x0 = sx[:, 0]; y0 = sy[:, 0]; z0 = sz[:, 0]
    x1 = sx[:, 1]; y1 = sy[:, 1]; z1 = sz[:, 1]
    x2 = sx[:, 2]; y2 = sy[:, 2]; z2 = sz[:, 2]

    area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    valid = np.abs(area) > 1e-4

    # Rasterize triangle by triangle (for 2k-15k triangles this takes ~0.05-0.18s in numpy).
    v_idx = np.nonzero(valid)[0]
    # Precompute average face normal direction for subtle interior shading.
    for ti in v_idx:
        ax, ay, az = float(x0[ti]), float(y0[ti]), float(z0[ti])
        bx, by, bz = float(x1[ti]), float(y1[ti]), float(z1[ti])
        cx, cy, cz = float(x2[ti]), float(y2[ti]), float(z2[ti])
        inv_a = 1.0 / float(area[ti])

        minx = max(0, int(math.floor(min(ax, bx, cx))))
        maxx = min(w - 1, int(math.ceil(max(ax, bx, cx))))
        miny = max(0, int(math.floor(min(ay, by, cy))))
        maxy = min(h - 1, int(math.ceil(max(ay, by, cy))))
        if maxx < minx or maxy < miny:
            continue

        xs = np.arange(minx, maxx + 1, dtype=np.float32)[None, :] + 0.5
        ys = np.arange(miny, maxy + 1, dtype=np.float32)[:, None] + 0.5

        w0 = ((bx - xs) * (cy - ys) - (cx - xs) * (by - ys)) * inv_a
        w1 = ((cx - xs) * (ay - ys) - (ax - xs) * (cy - ys)) * inv_a
        w2 = 1.0 - w0 - w1

        mask = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not mask.any():
            continue

        z_pix = w0 * az + w1 * bz + w2 * cz
        zb_sub = zbuf[miny:maxy + 1, minx:maxx + 1]
        vis = mask & (z_pix > zb_sub)
        if not vis.any():
            continue

        zb_sub[vis] = z_pix[vis]

        # Interpolate smooth-per-B-Rep-face normal for visible pixels.
        w0v = w0[vis]; w1v = w1[vis]; w2v = w2[vis]
        n0, n1, n2 = nc[ti, 0], nc[ti, 1], nc[ti, 2]
        nx = w0v * n0[0] + w1v * n1[0] + w2v * n2[0]
        ny = w0v * n0[1] + w1v * n1[1] + w2v * n2[1]
        nz = w0v * n0[2] + w1v * n1[2] + w2v * n2[2]
        nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
        nlen = np.where(nlen < 1e-8, 1.0, nlen)
        nx /= nlen; ny /= nlen; nz /= nlen

        # Flip inward-facing normals (double-sided for interior bores/pockets) with subtle darkening.
        flip = nz < 0.0
        if flip.any():
            nx = np.where(flip, -nx, nx)
            ny = np.where(flip, -ny, ny)
            nz = np.where(flip, -nz, nz)

        nd_key = np.maximum(0.0, nx * l_key[0] + ny * l_key[1] + nz * l_key[2])
        nd_fill = np.maximum(0.0, nx * l_fill[0] + ny * l_fill[1] + nz * l_fill[2])
        nd_rim = np.maximum(0.0, nx * l_rim[0] + ny * l_rim[1] + nz * l_rim[2])
        nh = np.maximum(0.0, nx * half_key[0] + ny * half_key[1] + nz * half_key[2])
        spec = np.power(nh, 28.0) * 0.24

        # Subtle depth fog & hemisphere ambient.
        hemi = 0.36 + 0.08 * ny
        shade = hemi + 0.50 * nd_key + 0.22 * nd_fill + 0.16 * nd_rim
        if flip.any():
            shade = np.where(flip, shade * 0.86, shade)

        rgb = base[None, :] * shade[:, None] + spec_col[None, :] * spec[:, None]
        img_sub = img[miny:maxy + 1, minx:maxx + 1]
        img_sub[vis] = np.clip(rgb, 0.0, 255.0)

    # Depth-tested B-Rep topological edges (crisp dark CAD ink, hidden lines cleanly occluded).
    edge_rgb = np.array([22.0, 36.0, 54.0], dtype=np.float32)
    z_bias = 0.0065 * z_span
    for poly in edges:
        if len(poly) < 2:
            continue
        pc = (poly - center[None, :]) @ R.T
        ex = (pc[:, 0] - cx_p) * fit_scale + (w * 0.5)
        ey = -(pc[:, 1] - cy_p) * fit_scale + (h * 0.52)
        ez = pc[:, 2] + z_bias
        for k in range(len(pc) - 1):
            x_a, y_a, z_a = float(ex[k]), float(ey[k]), float(ez[k])
            x_b, y_b, z_b = float(ex[k + 1]), float(ey[k + 1]), float(ez[k + 1])
            dist = max(abs(x_b - x_a), abs(y_b - y_a))
            steps = max(1, int(math.ceil(dist * 1.25)))
            ts = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)
            px = x_a + (x_b - x_a) * ts
            py = y_a + (y_b - y_a) * ts
            pz = z_a + (z_b - z_a) * ts
            ix = np.rint(px).astype(np.int32)
            iy = np.rint(py).astype(np.int32)
            inb = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
            if not inb.any():
                continue
            ix, iy, pz = ix[inb], iy[inb], pz[inb]
            vis = pz >= zbuf[iy, ix]
            if not vis.any():
                continue
            ix, iy = ix[vis], iy[vis]
            # Slight alpha blend for crispness without harsh aliasing.
            img[iy, ix] = img[iy, ix] * 0.22 + edge_rgb * 0.78

    pil_img = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(pil_img)

    # Viewport border.
    draw.rectangle([0, 0, w - 1, h - 1], outline=(203, 213, 225), width=1)

    if label:
        font = _load_font(12, bold=True)
        draw.rectangle([8, 7, 16 + len(label) * 8, 27], fill=(255, 255, 255))
        draw.text((12, 10), label, fill=(30, 41, 59), font=font)

    if draw_triad:
        ox, oy = 32, h - 30
        alen = 18.0
        axes = [
            (np.array([1.0, 0.0, 0.0], dtype=np.float32), (220, 38, 38), "X"),
            (np.array([0.0, 1.0, 0.0], dtype=np.float32), (22, 163, 74), "Y"),
            (np.array([0.0, 0.0, 1.0], dtype=np.float32), (37, 99, 235), "Z"),
        ]
        # Draw back-to-front by camera z.
        axes_proj = [(float((a @ R.T)[2]), a @ R.T, col, nm) for a, col, nm in axes]
        axes_proj.sort(key=lambda t: t[0])
        tfont = _load_font(10, bold=True)
        for _, v, col, nm in axes_proj:
            tx = ox + float(v[0]) * alen
            ty = oy - float(v[1]) * alen
            draw.line([ox, oy, tx, ty], fill=col, width=2)
            draw.text((ox + float(v[0]) * (alen + 8) - 3, oy - float(v[1]) * (alen + 8) - 5), nm, fill=col, font=tfont)

    return pil_img


def _regime_badge_color(regime: str) -> tuple[int, int, int]:
    r = regime.lower()
    if "public" in r or "concise" in r or "regime_a" in r:
        return (14, 116, 144)  # teal
    if "hard" in r or "regime_c" in r:
        return (180, 83, 9)  # amber-rust
    return (29, 78, 216)  # royal blue (natural)


def _regime_label(regime: str) -> str:
    r = regime.lower()
    if "public" in r or "concise" in r or "regime_a" in r:
        return "PUBLIC CONCISE"
    if "hard" in r or "regime_c" in r:
        return "HARD-80"
    return "NATURAL"


def _regime_group(regime: str) -> str:
    r = regime.lower()
    if "public" in r or "concise" in r or "regime_a" in r:
        return "public"
    if "hard" in r or "regime_c" in r:
        return "hard80"
    return "natural"


def render_4view_card_png(
    occ_shape: Any,
    title: str,
    subtitle: str,
    regime: str,
    out_png: Path,
    thumb_png: Path | None = None,
    view_w: int = 440,
    view_h: int = 330,
) -> dict[str, Any]:
    """Render a crisp 2×2 4-view CAD PNG + optional single isometric thumbnail."""
    tris, vnorms, edges, bmin, bmax = _extract_brep_mesh_and_edges(occ_shape)
    center = 0.5 * (bmin + bmax)
    ext = bmax - bmin
    radius = 0.5 * float(np.linalg.norm(ext))

    # Subtle steel-blue base tint (kept consistent across parts for clean visual comparison).
    base_rgb = (0.44, 0.60, 0.78)
    v_iso_fr = _rasterize_view(tris, vnorms, edges, center, radius, 38.0, 26.0, view_w, view_h, base_rgb, "ISO FR")
    v_iso_bl = _rasterize_view(tris, vnorms, edges, center, radius, -142.0, 26.0, view_w, view_h, base_rgb, "ISO BL")
    v_top = _rasterize_view(tris, vnorms, edges, center, radius, 0.0, 90.0, view_w, view_h, base_rgb, "TOP XY")
    v_front = _rasterize_view(tris, vnorms, edges, center, radius, -90.0, 0.0, view_w, view_h, base_rgb, "FRONT XZ")

    hdr_h = 46
    pad = 6
    canvas_w = view_w * 2 + pad * 3
    canvas_h = hdr_h + view_h * 2 + pad * 3
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    # Header bar
    draw.rectangle([0, 0, canvas_w, hdr_h], fill=(15, 23, 42))
    rcol = _regime_badge_color(regime)
    draw.rectangle([0, hdr_h - 3, canvas_w, hdr_h], fill=rcol)
    f_title = _load_font(15, bold=True)
    f_sub = _load_font(12, bold=False)
    draw.text((14, 7), title, fill=(248, 250, 252), font=f_title)
    draw.text((14, 26), subtitle, fill=(203, 213, 225), font=f_sub)

    bbox_txt = f"bbox {ext[0]:.1f} × {ext[1]:.1f} × {ext[2]:.1f}"
    draw.text((canvas_w - 190, 15), bbox_txt, fill=(148, 163, 184), font=f_sub)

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
# Sampling + Verification Worker
# ---------------------------------------------------------------------------

def _summarize_ops(code_desc: dict[str, Any]) -> str:
    ops = code_desc.get("ops") or {}
    if isinstance(ops, dict):
        return ", ".join(f"{k}({v})" if v > 1 else str(k) for k, v in sorted(ops.items(), key=lambda kv: (-kv[1], kv[0])))
    return ", ".join(str(x) for x in ops)


def _aspect_ratio_of(geo: dict[str, Any]) -> float:
    min_ext = float(geo.get("min_ext") or 0.0)
    if min_ext > 1e-6:
        return 1.0 / min_ext
    return 0.0


def _worker_build_variant(args: tuple[str, str, int, str, str, bool, float]) -> dict[str, Any]:
    mod_path, grammar_id, seed, out_png_str, thumb_png_str, run_noop, timeout_s = args
    sys.path.insert(0, str(WORKSPACE))
    from baselines.monolithic.registry import normalize_monolithic_to_r100_and_round
    from compobrep.descriptors import (
        classify_hard80_tiers_detailed,
        extract_brep_descriptors,
        extract_code_descriptors,
        voxelize_32,
    )
    from structgram.oracle import (
        audit_cadquery_noop,
        find_unused_linear_params,
        find_unused_top_level_params,
        has_cardinal_plane_boilerplate,
        load_grammar_module,
    )

    try:
        mod, _ = load_grammar_module(Path(mod_path))
        meta = dict(mod.GRAMMAR_META)
        rng = random.Random(seed)
        code, linear_params, branch_meta = mod.sample_variant(rng)
        linear_params = list(linear_params)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "stage": "sample", "error": f"{type(exc).__name__}: {exc}", "grammar_id": grammar_id, "seed": seed}

    if has_cardinal_plane_boilerplate(code):
        return {"ok": False, "stage": "cardinal_bp", "grammar_id": grammar_id, "seed": seed}
    if find_unused_top_level_params(code) or find_unused_linear_params(code, linear_params):
        return {"ok": False, "stage": "unused_param", "grammar_id": grammar_id, "seed": seed}

    norm_code, norm_res, norm_rep = normalize_monolithic_to_r100_and_round(
        code, linear_params, target_radius=100.0, timeout=timeout_s
    )
    if not norm_res.valid or norm_res.shape is None or not norm_rep.get("ok"):
        return {
            "ok": False,
            "stage": str(norm_rep.get("stage") or "exec"),
            "error": str(norm_rep.get("error") or norm_res.error),
            "grammar_id": grammar_id,
            "seed": seed,
        }

    geo = extract_brep_descriptors(norm_res.shape)
    cd = extract_code_descriptors(norm_code)
    tiers = classify_hard80_tiers_detailed(geo, cd)
    grid = voxelize_32(norm_res.shape, seed=0)
    if grid is None:
        return {"ok": False, "stage": "vox_fail", "grammar_id": grammar_id, "seed": seed}
    packed_vox = np.packbits(grid.reshape(-1)).astype(np.uint8)

    noop_info: dict[str, Any] = {"verdict": "skipped", "weighted_ineffective": None}
    if run_noop:
        try:
            np_res = audit_cadquery_noop(norm_code, timeout=30.0, sandbox=True)
            noop_info = {
                "verdict": str(np_res.get("verdict") or "unknown"),
                "weighted_ineffective": np_res.get("weighted_ineffective"),
            }
        except Exception as exc:  # noqa: BLE001
            noop_info = {"verdict": "error", "weighted_ineffective": None, "error": str(exc)}

    occ_shape = norm_res.shape.val().wrapped if hasattr(norm_res.shape, "val") else norm_res.shape.wrapped
    regime = str(meta.get("regime") or "natural")
    faces = int(geo.get("faces", 0))
    aspect = _aspect_ratio_of(geo)
    aspect_bucket = str(geo.get("aspect_bucket") or "")
    h_dir = float(geo.get("h_dir", 0.0) or 0.0)
    r100_err = float(norm_rep.get("r100_rel_err", 0.0))
    noop_tag = noop_info["verdict"]
    if noop_info.get("weighted_ineffective") is not None:
        noop_tag += f"({noop_info['weighted_ineffective']:.2f})"
    subtitle = (
        f"{_regime_label(regime)} | faces={faces} | aspect={aspect:.1f}x ({aspect_bucket}) | "
        f"r100_err={r100_err:.2e} | noop={noop_tag}"
    )

    try:
        render_meta = render_4view_card_png(
            occ_shape,
            title=f"{grammar_id}  (seed={seed})",
            subtitle=subtitle,
            regime=regime,
            out_png=Path(out_png_str),
            thumb_png=Path(thumb_png_str),
        )
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "stage": "render", "error": f"{type(exc).__name__}: {exc}", "grammar_id": grammar_id, "seed": seed}

    return {
        "ok": True,
        "grammar_id": grammar_id,
        "family": str(meta.get("family") or grammar_id),
        "regime": regime,
        "regime_group": _regime_group(regime),
        "regime_label": _regime_label(regime),
        "seed": seed,
        "code": norm_code,
        "code_lines": len(norm_code.splitlines()),
        "faces": faces,
        "aspect_max": round(aspect, 3),
        "h_dir": round(h_dir, 3),
        "r100_rel_err": r100_err,
        "datum_origin_gap": float(norm_rep.get("datum_origin_gap", 0.0)),
        "decoration_label": str(norm_rep.get("decoration_label", "unknown")),
        "noop": noop_info,
        "hard80_strict": list(tiers.get("strict_tiers", [])),
        "hard80_geo": list(tiers.get("geo_tiers", [])),
        "ops": _summarize_ops(cd),
        "render_png": out_png_str,
        "thumb_png": thumb_png_str,
        "render_meta": render_meta,
        "packed_vox": packed_vox,
        "branch_meta": branch_meta if isinstance(branch_meta, dict) else {},
    }


def _worker_build_from_jsonl_row(args: tuple[dict[str, Any], str, str, bool, float]) -> dict[str, Any]:
    row, out_png_str, thumb_png_str, run_noop, timeout_s = args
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
    gid = str(row.get("grammar_id") or row.get("base_name") or "unknown")
    regime = str(row.get("regime") or "natural")
    seed = row.get("seed")
    res = exec_cadquery_isolated(code, timeout=timeout_s, keep_shape=True)
    if not res.valid or res.shape is None:
        return {"ok": False, "stage": "exec", "error": str(res.error), "grammar_id": gid, "seed": seed}

    geo = extract_brep_descriptors(res.shape)
    cd = extract_code_descriptors(code)
    tiers = classify_hard80_tiers_detailed(geo, cd)
    grid = voxelize_32(res.shape, seed=0)
    if grid is None:
        return {"ok": False, "stage": "vox_fail", "grammar_id": gid, "seed": seed}
    packed_vox = np.packbits(grid.reshape(-1)).astype(np.uint8)

    noop_info: dict[str, Any] = {"verdict": "skipped", "weighted_ineffective": None}
    if run_noop:
        try:
            np_res = audit_cadquery_noop(code, timeout=30.0, sandbox=True)
            noop_info = {
                "verdict": str(np_res.get("verdict") or "unknown"),
                "weighted_ineffective": np_res.get("weighted_ineffective"),
            }
        except Exception as exc:  # noqa: BLE001
            noop_info = {"verdict": "error", "weighted_ineffective": None, "error": str(exc)}

    faces = int(geo.get("faces", 0))
    aspect = _aspect_ratio_of(geo)
    h_dir = float(geo.get("h_dir", 0.0) or 0.0)
    r100_err = float(row.get("r100_rel_err") or 0.0)
    noop_tag = noop_info["verdict"]
    if noop_info.get("weighted_ineffective") is not None:
        noop_tag += f"({noop_info['weighted_ineffective']:.2f})"
    subtitle = f"{_regime_label(regime)} | faces={faces} | aspect={aspect:.1f}x | r100_err={r100_err:.2e} | noop={noop_tag}"
    try:
        render_meta = render_4view_card_png(
            res.shape.val().wrapped if hasattr(res.shape, "val") else res.shape.wrapped,
            title=f"{gid}  (seed={seed})",
            subtitle=subtitle,
            regime=regime,
            out_png=Path(out_png_str),
            thumb_png=Path(thumb_png_str),
        )
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "stage": "render", "error": f"{type(exc).__name__}: {exc}", "grammar_id": gid, "seed": seed}

    return {
        "ok": True,
        "grammar_id": gid,
        "family": str(row.get("family_tag") or gid),
        "regime": regime,
        "regime_group": _regime_group(regime),
        "regime_label": _regime_label(regime),
        "seed": seed,
        "code": code,
        "code_lines": len(code.splitlines()),
        "faces": faces,
        "aspect_max": round(aspect, 3),
        "h_dir": round(h_dir, 3),
        "r100_rel_err": r100_err,
        "datum_origin_gap": float(row.get("datum_origin_gap") or row.get("datum_gap") or 0.0),
        "decoration_label": str(row.get("deco_label") or "unknown"),
        "noop": noop_info,
        "hard80_strict": list(tiers.get("strict_tiers", [])),
        "hard80_geo": list(tiers.get("geo_tiers", [])),
        "ops": _summarize_ops(cd),
        "render_png": out_png_str,
        "thumb_png": thumb_png_str,
        "render_meta": render_meta,
        "packed_vox": packed_vox,
        "branch_meta": {},
    }


# ---------------------------------------------------------------------------
# Contact sheet builders
# ---------------------------------------------------------------------------

def build_contact_sheet_same_family(
    family_groups: list[dict[str, Any]],
    out_path: Path,
) -> None:
    tw, th = 420, 315
    label_h = 56
    row_hdr_h = 46
    pad = 14
    title_h = 58
    cols = 4
    rows = len(family_groups)
    W = pad + cols * (tw + pad)
    H = title_h + rows * (row_hdr_h + th + label_h + pad) + pad
    img = Image.new("RGB", (W, H), (241, 245, 249))
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, W, title_h], fill=(15, 23, 42))
    draw.text(
        (20, 12),
        "StructGram Same-Grammar Anti-Collapse Proof — 2 Families × 4 Distinct Variants",
        fill=(248, 250, 252),
        font=_load_font(20, bold=True),
    )
    draw.text(
        (20, 36),
        "Each row samples 4 distinct parametric/branch variants from the exact same Python grammar module (Oh48 IoU32 reported per pair).",
        fill=(148, 163, 184),
        font=_load_font(12),
    )

    y = title_h + pad
    for fg in family_groups:
        rcol = _regime_badge_color(fg["regime"])
        draw.rectangle([pad, y, W - pad, y + row_hdr_h - 6], fill=(255, 255, 255), outline=(203, 213, 225))
        draw.rectangle([pad, y, pad + 6, y + row_hdr_h - 6], fill=rcol)
        st = fg["iou_stats"]
        hdr_txt = (
            f"{fg['grammar_id']}   [{_regime_label(fg['regime'])}]   "
            f"Pairwise Oh48 IoU32: min={st['min']:.3f}  mean={st['mean']:.3f}  max={st['max']:.3f}"
        )
        draw.text((pad + 16, y + 10), hdr_txt, fill=(15, 23, 42), font=_load_font(15, bold=True))
        y += row_hdr_h
        for c_idx, v in enumerate(fg["variants"][:cols]):
            x = pad + c_idx * (tw + pad)
            draw.rectangle([x, y, x + tw, y + th + label_h], fill=(255, 255, 255), outline=(203, 213, 225))
            thumb = Image.open(v["thumb_png"]).convert("RGB").resize((tw - 4, th - 4), Image.LANCZOS)
            img.paste(thumb, (x + 2, y + 2))
            draw.text(
                (x + 10, y + th + 6),
                f"Variant {c_idx+1}  (seed={v['seed']})",
                fill=(15, 23, 42),
                font=_load_font(13, bold=True),
            )
            noop_s = v["noop"]["verdict"]
            draw.text(
                (x + 10, y + th + 26),
                f"faces={v['faces']}  aspect={v['aspect_max']:.2f}  noop={noop_s}  lines={v['code_lines']}",
                fill=(71, 85, 105),
                font=_load_font(11),
            )
        y += th + label_h + pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG", optimize=True)


def build_contact_sheet_24(items: list[dict[str, Any]], out_path: Path) -> None:
    cols = 6
    rows = max(1, math.ceil(len(items) / cols))
    tw, th = 330, 248
    label_h = 54
    pad = 12
    title_h = 58
    W = pad + cols * (tw + pad)
    H = title_h + pad + rows * (th + label_h + pad)
    img = Image.new("RGB", (W, H), (241, 245, 249))
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, W, title_h], fill=(15, 23, 42))
    draw.text(
        (20, 11),
        f"StructGram Full {len(items)}-Family Showcase — 1 Verified r100-Normalized Variant per Accepted Grammar",
        fill=(248, 250, 252),
        font=_load_font(20, bold=True),
    )
    draw.text(
        (20, 36),
        "Color bar:  TEAL = Public Concise   |   BLUE = GrabCAD Natural   |   AMBER = Hard-80 Long-Tail   (Shaded B-Rep mesh + depth-tested topological edges)",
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
        draw.rectangle([x, y, x + tw, y + 4], fill=rcol)
        thumb = Image.open(it["thumb_png"]).convert("RGB").resize((tw - 4, th - 6), Image.LANCZOS)
        img.paste(thumb, (x + 2, y + 4))
        gid = it["grammar_id"]
        if len(gid) > 32:
            gid = gid[:31] + "…"
        draw.text((x + 8, y + th + 5), gid, fill=(15, 23, 42), font=_load_font(12, bold=True))
        t_str = ",".join(it["hard80_strict"][:2]) if it["hard80_strict"] else (",".join(it["hard80_geo"][:2]) if it["hard80_geo"] else "-")
        draw.text(
            (x + 8, y + th + 23),
            f"f={it['faces']}  asp={it['aspect_max']:.1f}  noop={it['noop']['verdict']}",
            fill=(71, 85, 105),
            font=_load_font(10),
        )
        draw.text(
            (x + 8, y + th + 37),
            f"tier={t_str}  lines={it['code_lines']}",
            fill=(100, 116, 139),
            font=_load_font(10),
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG", optimize=True)


# ---------------------------------------------------------------------------
# Zero-dependency Python syntax highlighter + Standalone HTML builder
# ---------------------------------------------------------------------------

_PY_KEYWORDS = {
    "False", "None", "True", "and", "as", "assert", "async", "await", "break",
    "class", "continue", "def", "del", "elif", "else", "except", "finally",
    "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal",
    "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
}
_PY_BUILTINS = {"abs", "len", "list", "max", "min", "range", "round", "sum", "tuple", "zip", "float", "int", "math"}


def _highlight_python_html(code: str) -> str:
    """Return syntax-highlighted HTML with line numbers using stdlib tokenize."""
    lines = code.splitlines()
    if not lines:
        return ""
    spans_by_line: list[list[tuple[int, int, str]]] = [[] for _ in lines]
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            tt, ts, (srow, scol), (erow, ecol), _ = tok
            if srow != erow or srow < 1 or srow > len(lines):
                continue
            cls = ""
            if tt == tokenize.COMMENT:
                cls = "tok-com"
            elif tt == tokenize.STRING:
                cls = "tok-str"
            elif tt == tokenize.NUMBER:
                cls = "tok-num"
            elif tt == tokenize.NAME:
                if ts in _PY_KEYWORDS:
                    cls = "tok-kw"
                elif ts in _PY_BUILTINS:
                    cls = "tok-bi"
            if cls:
                spans_by_line[srow - 1].append((scol, ecol, cls))
    except Exception:
        pass

    out_lines: list[str] = []
    for idx, raw_line in enumerate(lines):
        spans = sorted(spans_by_line[idx], key=lambda x: x[0])
        parts: list[str] = []
        pos = 0
        for sc, ec, cls in spans:
            if sc < pos or sc > len(raw_line):
                continue
            if sc > pos:
                parts.append(html.escape(raw_line[pos:sc]))
            parts.append(f'<span class="{cls}">{html.escape(raw_line[sc:ec])}</span>')
            pos = ec
        if pos < len(raw_line):
            parts.append(html.escape(raw_line[pos:]))
        ln_html = "".join(parts) if parts else "&nbsp;"
        out_lines.append(f'<div class="cl"><span class="ln">{idx + 1:>3}</span><span class="lc">{ln_html}</span></div>')
    return "\n".join(out_lines)


def _img_to_b64(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _render_card_html(item: dict[str, Any], card_id: str, variant_tag: str = "", default_open: bool = False) -> str:
    img_uri = _img_to_b64(Path(item["render_png"]))
    grp = item["regime_group"]
    rlabel = item["regime_label"]
    noop_v = item["noop"]["verdict"]
    noop_cls = "badge-ok" if noop_v.lower() in ("keep", "pass", "clean", "ok") else ("badge-warn" if noop_v.lower() in ("skipped", "unknown") else "badge-bad")
    noop_txt = f"noop: {noop_v}"
    if item["noop"].get("weighted_ineffective") is not None:
        noop_txt += f" ({item['noop']['weighted_ineffective']:.2f})"
    tiers_strict = ", ".join(item["hard80_strict"]) if item["hard80_strict"] else "none"
    tiers_geo = ", ".join(item["hard80_geo"]) if item["hard80_geo"] else "none"
    ops_txt = item["ops"] or "standard"
    code_hl = _highlight_python_html(item["code"])
    code_raw_escaped = html.escape(item["code"])
    title_extra = f" · {html.escape(variant_tag)}" if variant_tag else ""
    open_attr = " open" if default_open else ""

    return f"""
<article class="card" data-group="{grp}" data-search="{html.escape((item['grammar_id'] + ' ' + item['family'] + ' ' + tiers_strict + ' ' + ops_txt).lower())}">
  <div class="card-head head-{grp}">
    <div>
      <div class="card-title">{html.escape(item['grammar_id'])}{title_extra}</div>
      <div class="card-fam">{html.escape(item['family'])} &middot; seed={html.escape(str(item['seed']))}</div>
    </div>
    <span class="regime-pill pill-{grp}">{rlabel}</span>
  </div>
  <div class="card-body">
    <div class="render-wrap">
      <img src="{img_uri}" alt="{html.escape(item['grammar_id'])} 4-view CAD render" loading="lazy" onclick="openModal(this.src, '{html.escape(item['grammar_id'] + title_extra)}')"/>
    </div>
    <div class="badges">
      <span class="badge">faces: <b>{item['faces']}</b></span>
      <span class="badge">aspect: <b>{item['aspect_max']:.2f}</b></span>
      <span class="badge">h_dir: <b>{item['h_dir']:.3f}</b></span>
      <span class="badge badge-ok">r100_err: <b>{item['r100_rel_err']:.2e}</b></span>
      <span class="badge {noop_cls}">{html.escape(noop_txt)}</span>
      <span class="badge">lines: <b>{item['code_lines']}</b></span>
      <span class="badge">tris/edges: <b>{item['render_meta']['triangles']}/{item['render_meta']['edges']}</b></span>
    </div>
    <div class="meta-line">
      <span><b>hard80 strict:</b> {html.escape(tiers_strict)}</span>
      <span><b>geo:</b> {html.escape(tiers_geo)}</span>
      <span><b>ops:</b> {html.escape(ops_txt)}</span>
    </div>
    <details class="code-box"{open_attr}>
      <summary>
        <span>Full CadQuery Source Code ({item['code_lines']} lines, r100-normalized)</span>
        <button type="button" class="copy-btn" onclick="event.stopPropagation(); copyCode('{card_id}', this)">Copy</button>
      </summary>
      <div class="code-scroll">{code_hl}</div>
      <textarea id="raw-{card_id}" class="sr-raw" readonly>{code_raw_escaped}</textarea>
    </details>
  </div>
</article>
"""


def build_html_gallery(
    family_groups: list[dict[str, Any]],
    showcase_24: list[dict[str, Any]],
    out_html: Path,
    summary_stats: dict[str, Any],
) -> None:
    cnt_grp = Counter(it["regime_group"] for it in showcase_24)

    sec1_html = []
    for fg_idx, fg in enumerate(family_groups):
        mat = fg["iou_matrix"]
        st = fg["iou_stats"]
        rows_tr = []
        for r in range(len(mat)):
            cells = [f"<th>V{r+1}</th>"]
            for c in range(len(mat)):
                val = mat[r][c]
                if r == c:
                    cells.append('<td class="m-diag">1.000</td>')
                else:
                    cls = "m-low" if val < 0.70 else ("m-mid" if val < 0.85 else "m-high")
                    cells.append(f'<td class="{cls}">{val:.3f}</td>')
            rows_tr.append("<tr>" + "".join(cells) + "</tr>")
        hdr_cols = "<th></th>" + "".join(f"<th>V{c+1}</th>" for c in range(len(mat)))
        cards = "\n".join(
            _render_card_html(v, f"sf_{fg_idx}_{v_idx}", variant_tag=f"Variant {v_idx+1}", default_open=False)
            for v_idx, v in enumerate(fg["variants"])
        )
        sec1_html.append(f"""
<div class="sf-block">
  <div class="sf-header">
    <div>
      <h3>{html.escape(fg['grammar_id'])} <span class="regime-pill pill-{_regime_group(fg['regime'])}">{_regime_label(fg['regime'])}</span></h3>
      <p class="sf-sub">Same Python grammar sampled 4 times &rarr; pairwise Oh48 max IoU<sub>32</sub>:
         <b>min {st['min']:.3f}</b> &middot; <b>mean {st['mean']:.3f}</b> &middot; <b>max {st['max']:.3f}</b></p>
    </div>
    <table class="iou-mat">
      <thead><tr>{hdr_cols}</tr></thead>
      <tbody>{''.join(rows_tr)}</tbody>
    </table>
  </div>
  <div class="grid-2">{cards}</div>
</div>
""")

    sec2_cards = "\n".join(
        _render_card_html(it, f"g_{idx}", default_open=False)
        for idx, it in enumerate(showcase_24)
    )

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>StructGram 3D CAD Inspection Gallery</title>
<style>
  :root {{
    --bg: #f1f5f9;
    --card: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --line: #cbd5e1;
    --public: #0e7490;
    --natural: #1d4ed8;
    --hard80: #b45309;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--ink); }}
  header {{ background: #0f172a; color: #f8fafc; padding: 20px 28px; border-bottom: 4px solid #2563eb; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 22px; letter-spacing: -0.01em; }}
  header p {{ margin: 0; color: #94a3b8; font-size: 13px; }}
  .stats-row {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; }}
  .stat-chip {{ background: #1e293b; border: 1px solid #334155; border-radius: 6px; padding: 6px 11px; font-size: 12px; color: #e2e8f0; }}
  .stat-chip b {{ color: #60a5fa; }}
  main {{ max-width: 1720px; margin: 0 auto; padding: 20px 24px 60px; }}
  section {{ margin-bottom: 34px; }}
  .sec-title {{ font-size: 18px; margin: 0 0 12px 0; padding-bottom: 6px; border-bottom: 2px solid #cbd5e1; display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }}
  .sf-block {{ background: #e2e8f0; border: 1px solid #cbd5e1; border-radius: 10px; padding: 14px; margin-bottom: 18px; }}
  .sf-header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 12px; background: #fff; padding: 12px 16px; border-radius: 8px; border: 1px solid var(--line); }}
  .sf-header h3 {{ margin: 0 0 4px 0; font-size: 16px; display: flex; align-items: center; gap: 8px; }}
  .sf-sub {{ margin: 0; font-size: 13px; color: var(--muted); }}
  table.iou-mat {{ border-collapse: collapse; font-size: 11px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  table.iou-mat th, table.iou-mat td {{ border: 1px solid #cbd5e1; padding: 3px 7px; text-align: center; }}
  table.iou-mat th {{ background: #f8fafc; color: #334155; }}
  td.m-diag {{ background: #e2e8f0; color: #64748b; }}
  td.m-low {{ background: #dcfce7; color: #166534; font-weight: 600; }}
  td.m-mid {{ background: #fef9c3; color: #854d0e; font-weight: 600; }}
  td.m-high {{ background: #fee2e2; color: #991b1b; font-weight: 600; }}
  .toolbar {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 14px; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .tab {{ border: 1px solid var(--line); background: #fff; color: var(--ink); padding: 7px 14px; border-radius: 999px; cursor: pointer; font-size: 13px; font-weight: 600; }}
  .tab.active {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
  .search {{ padding: 7px 12px; border: 1px solid var(--line); border-radius: 6px; font-size: 13px; min-width: 240px; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }}
  @media (max-width: 1100px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .card {{ background: var(--card); border: 1px solid var(--line); border-radius: 9px; overflow: hidden; box-shadow: 0 1px 2px rgba(15,23,42,.05); }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; padding: 10px 14px; border-bottom: 1px solid var(--line); background: #f8fafc; }}
  .head-public {{ border-left: 5px solid var(--public); }}
  .head-natural {{ border-left: 5px solid var(--natural); }}
  .head-hard80 {{ border-left: 5px solid var(--hard80); }}
  .card-title {{ font-size: 14px; font-weight: 700; color: var(--ink); }}
  .card-fam {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .regime-pill {{ font-size: 10px; font-weight: 700; padding: 3px 8px; border-radius: 999px; color: #fff; letter-spacing: .04em; white-space: nowrap; }}
  .pill-public {{ background: var(--public); }}
  .pill-natural {{ background: var(--natural); }}
  .pill-hard80 {{ background: var(--hard80); }}
  .card-body {{ padding: 10px 12px 12px; }}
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
  .copy-btn {{ background: #2563eb; color: #fff; border: none; border-radius: 4px; padding: 3px 9px; font-size: 11px; font-weight: 600; cursor: pointer; }}
  .copy-btn:hover {{ background: #1d4ed8; }}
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
  .modal {{ display: none; position: fixed; inset: 0; background: rgba(15,23,42,.88); z-index: 999; align-items: center; justify-content: center; padding: 20px; flex-direction: column; }}
  .modal.open {{ display: flex; }}
  .modal img {{ max-width: 96vw; max-height: 86vh; border-radius: 8px; background: #fff; }}
  .modal-cap {{ color: #e2e8f0; margin-top: 10px; font-size: 14px; font-weight: 600; }}
</style>
</head>
<body>
<header>
  <h1>StructGram 3D CAD &amp; Code Inspection Gallery</h1>
  <p>Standalone offline HTML &mdash; zero external CDN dependencies. Click any 4-view render to zoom; expand any card for full verbatim CadQuery source code.</p>
  <div class="stats-row">
    <span class="stat-chip">Families: <b>{len(showcase_24)}</b></span>
    <span class="stat-chip">Public Concise: <b>{cnt_grp['public']}</b></span>
    <span class="stat-chip">GrabCAD Natural: <b>{cnt_grp['natural']}</b></span>
    <span class="stat-chip">Hard-80 Long-Tail: <b>{cnt_grp['hard80']}</b></span>
    <span class="stat-chip">Same-Family Proof: <b>{len(family_groups)} &times; 4 variants</b></span>
    <span class="stat-chip">No-op Audited: <b>{summary_stats.get('noop_audited', 0)}/{summary_stats.get('total_cards', 0)}</b></span>
    <span class="stat-chip">Generated: <b>{html.escape(summary_stats.get('created_at', ''))}</b></span>
  </div>
</header>
<main>
  <section>
    <h2 class="sec-title">Section 1 &mdash; Same-Grammar Anti-Collapse Proof (2 Families &times; 4 Variants)</h2>
    {''.join(sec1_html)}
  </section>
  <section>
    <h2 class="sec-title">Section 2 &mdash; Full {len(showcase_24)}-Family Showcase (1 Variant per Grammar)</h2>
    <div class="toolbar">
      <div class="tabs">
        <button class="tab active" onclick="filterGroup('all', this)">All ({len(showcase_24)})</button>
        <button class="tab" onclick="filterGroup('public', this)">Public Concise ({cnt_grp['public']})</button>
        <button class="tab" onclick="filterGroup('natural', this)">GrabCAD Natural ({cnt_grp['natural']})</button>
        <button class="tab" onclick="filterGroup('hard80', this)">Hard-80 Long-Tail ({cnt_grp['hard80']})</button>
      </div>
      <input class="search" type="search" placeholder="Filter by family, tier, op..." oninput="filterSearch(this.value)"/>
    </div>
    <div id="sec2-grid" class="grid-2">{sec2_cards}</div>
  </section>
</main>
<div id="modal" class="modal" onclick="this.classList.remove('open')">
  <img id="modal-img" src="" alt="zoom"/>
  <div id="modal-cap" class="modal-cap"></div>
</div>
<script>
  let curGroup = 'all';
  let curQuery = '';
  function applyFilters() {{
    const cards = document.querySelectorAll('#sec2-grid .card');
    cards.forEach(c => {{
      const gOk = (curGroup === 'all') || (c.dataset.group === curGroup);
      const qOk = (!curQuery) || (c.dataset.search || '').includes(curQuery);
      c.style.display = (gOk && qOk) ? '' : 'none';
    }});
  }}
  function filterGroup(g, btn) {{
    curGroup = g;
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    btn.classList.add('active');
    applyFilters();
  }}
  function filterSearch(q) {{
    curQuery = (q || '').trim().toLowerCase();
    applyFilters();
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
    const old = btn.textContent; btn.textContent = 'Copied!'; setTimeout(() => btn.textContent = old, 1200);
  }}
  function openModal(src, cap) {{
    document.getElementById('modal-img').src = src;
    document.getElementById('modal-cap').textContent = cap;
    document.getElementById('modal').classList.add('open');
  }}
  document.addEventListener('keydown', e => {{ if (e.key === 'Escape') document.getElementById('modal').classList.remove('open'); }});
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------

def _pick_pair_families(grammars: list[dict[str, Any]], pref_nat: str | None, pref_hard: str | None) -> list[dict[str, Any]]:
    by_id = {g["grammar_id"]: g for g in grammars}
    chosen: list[dict[str, Any]] = []
    if pref_nat and pref_nat in by_id:
        chosen.append(by_id[pref_nat])
    else:
        for cand in ("g08_nat_med_pillow_bearing_block", "g05_nat_thin_flanged_plate", "g11_nat_blocky_machined_housing"):
            if cand in by_id:
                chosen.append(by_id[cand])
                break
        if not chosen:
            nats = [g for g in grammars if _regime_group(str(g["meta"].get("regime", ""))) == "natural"]
            if nats:
                chosen.append(nats[0])

    if pref_hard and pref_hard in by_id:
        chosen.append(by_id[pref_hard])
    else:
        for cand in ("g15_hard_t03_sweep_torus_elbow", "g13_hard_t01_oblique_hub_manifold", "g17_hard_t04_revolve_spoked_hub"):
            if cand in by_id and cand not in {c["grammar_id"] for c in chosen}:
                chosen.append(by_id[cand])
                break
        if len(chosen) < 2:
            hards = [g for g in grammars if _regime_group(str(g["meta"].get("regime", ""))) == "hard80"]
            if hards:
                chosen.append(hards[0])
    return chosen


def _compute_pairwise_iou_oh48(variants: list[dict[str, Any]]) -> tuple[list[list[float]], dict[str, float]]:
    from compobrep.descriptors import compute_oh48_max_iou_matrix

    packed = np.stack([v["packed_vox"] for v in variants], axis=0)
    mat = compute_oh48_max_iou_matrix(packed, packed)
    n = len(variants)
    mat_list = [[round(float(mat[i, j]), 4) for j in range(n)] for i in range(n)]
    off = [float(mat[i, j]) for i in range(n) for j in range(n) if i < j]
    stats = {
        "min": round(min(off), 4) if off else 0.0,
        "mean": round(sum(off) / len(off), 4) if off else 0.0,
        "max": round(max(off), 4) if off else 0.0,
    }
    return mat_list, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 3D CAD multi-view renders & standalone HTML gallery")
    parser.add_argument("--grammars-dir", default=str(WORKSPACE / "runs/structgram_v1/grammars"))
    parser.add_argument("--samples-jsonl", default=None, help="Optional JSONL archive instead of live grammar sampling")
    parser.add_argument("--out-dir", default=str(WORKSPACE / "runs/review_gallery"))
    parser.add_argument("--same-family-nat", default=None)
    parser.add_argument("--same-family-hard", default=None)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--workers", type=int, default=12)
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

    run_noop = not bool(args.skip_noop)
    n_workers = max(1, min(int(args.workers), 24))
    ctx = mp.get_context("fork")
    rng = random.Random(args.seed)

    family_groups: list[dict[str, Any]] = []
    showcase_24: list[dict[str, Any]] = []
    build_failures: list[dict[str, Any]] = []

    if args.samples_jsonl:
        rows = [json.loads(ln) for ln in Path(args.samples_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
        by_gid: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            gid = str(r.get("grammar_id") or r.get("base_name") or "unknown")
            by_gid.setdefault(gid, []).append(r)
        gids = sorted(by_gid.keys())
        for gid in gids:
            rng.shuffle(by_gid[gid])

        # Showcase: 1 per grammar
        tasks_24 = []
        for gid in gids:
            r = by_gid[gid][0]
            out_png = renders_dir / f"s24_{gid}.png"
            thumb_png = thumbs_dir / f"s24_{gid}.png"
            tasks_24.append((r, str(out_png), str(thumb_png), run_noop, float(args.timeout)))
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
            for res in pool.map(_worker_build_from_jsonl_row, tasks_24):
                if res.get("ok"):
                    showcase_24.append(res)
                else:
                    build_failures.append(res)
        showcase_24.sort(key=lambda x: x["grammar_id"])

        # Same-family: pick 1 natural + 1 hard with >= 4 samples
        nat_cands = [g for g in gids if len(by_gid[g]) >= 4 and _regime_group(str(by_gid[g][0].get("regime", ""))) == "natural"]
        hard_cands = [g for g in gids if len(by_gid[g]) >= 4 and _regime_group(str(by_gid[g][0].get("regime", ""))) == "hard80"]
        pair_gids = []
        for pref, cands in ((args.same_family_nat, nat_cands), (args.same_family_hard, hard_cands)):
            if pref and pref in by_gid and len(by_gid[pref]) >= 4:
                pair_gids.append(pref)
            elif cands:
                pair_gids.append(cands[0])
        for gid in pair_gids:
            tasks_sf = []
            for idx in range(4):
                r = by_gid[gid][idx]
                out_png = renders_dir / f"sf_{gid}_v{idx+1}.png"
                thumb_png = thumbs_dir / f"sf_{gid}_v{idx+1}.png"
                tasks_sf.append((r, str(out_png), str(thumb_png), run_noop, float(args.timeout)))
            vars_ok = []
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
                for res in pool.map(_worker_build_from_jsonl_row, tasks_sf):
                    if res.get("ok"):
                        vars_ok.append(res)
                    else:
                        build_failures.append(res)
            if len(vars_ok) >= 2:
                mat, st = _compute_pairwise_iou_oh48(vars_ok)
                family_groups.append({
                    "grammar_id": gid,
                    "regime": vars_ok[0]["regime"],
                    "variants": vars_ok,
                    "iou_matrix": mat,
                    "iou_stats": st,
                })
    else:
        from structgram.sampler import _discover_grammars

        grammars = _discover_grammars(Path(args.grammars_dir))
        if not grammars:
            raise FileNotFoundError(f"No valid grammars found in {args.grammars_dir}")

        # 1) Full 24-family showcase (1 verified variant per grammar, retry if a random seed fails)
        pending = list(grammars)
        by_gid_ok: dict[str, dict[str, Any]] = {}
        for attempt_round in range(5):
            if not pending:
                break
            tasks = []
            for g in pending:
                gid = g["grammar_id"]
                s = rng.randint(10000, 9999999)
                out_png = renders_dir / f"s24_{gid}.png"
                thumb_png = thumbs_dir / f"s24_{gid}.png"
                tasks.append((g["path"], gid, s, str(out_png), str(thumb_png), run_noop, float(args.timeout)))
            next_pending = []
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
                futs = [pool.submit(_worker_build_variant, t) for t in tasks]
                for g, fut in zip(pending, futs):
                    try:
                        res = fut.result(timeout=float(args.timeout) + 55.0)
                    except FuturesTimeoutError:
                        res = {"ok": False, "stage": "timeout", "grammar_id": g["grammar_id"]}
                    except Exception as exc:  # noqa: BLE001
                        res = {"ok": False, "stage": "exc", "error": str(exc), "grammar_id": g["grammar_id"]}
                    if res.get("ok"):
                        by_gid_ok[g["grammar_id"]] = res
                    else:
                        build_failures.append(res)
                        next_pending.append(g)
            pending = next_pending
        showcase_24 = [by_gid_ok[g["grammar_id"]] for g in grammars if g["grammar_id"] in by_gid_ok]
        print(f"[gallery] showcase_24: {len(showcase_24)}/{len(grammars)} rendered", flush=True)

        # 2) Same-grammar anti-collapse proof (2 families × 4 distinct variants)
        pair = _pick_pair_families(grammars, args.same_family_nat, args.same_family_hard)
        for g in pair:
            gid = g["grammar_id"]
            candidates: list[dict[str, Any]] = []
            # Over-sample 6 candidates and pick the 4 most diverse by Oh48 IoU32!
            tasks = []
            for idx in range(7):
                s = rng.randint(10000, 9999999)
                out_png = renders_dir / f"sf_{gid}_c{idx}.png"
                thumb_png = thumbs_dir / f"sf_{gid}_c{idx}.png"
                tasks.append((g["path"], gid, s, str(out_png), str(thumb_png), run_noop, float(args.timeout)))
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
                futs = [pool.submit(_worker_build_variant, t) for t in tasks]
                for fut in futs:
                    try:
                        res = fut.result(timeout=float(args.timeout) + 55.0)
                    except FuturesTimeoutError:
                        res = {"ok": False, "stage": "timeout", "grammar_id": gid}
                    except Exception as exc:  # noqa: BLE001
                        res = {"ok": False, "stage": "exc", "error": str(exc), "grammar_id": gid}
                    if res.get("ok"):
                        candidates.append(res)
                    else:
                        build_failures.append(res)

            if len(candidates) >= 4:
                # Greedy farthest-point selection on Oh48 max IoU32 (minimize max pairwise similarity).
                from compobrep.descriptors import compute_oh48_max_iou_matrix

                packed = np.stack([c["packed_vox"] for c in candidates], axis=0)
                mat_all = compute_oh48_max_iou_matrix(packed, packed)
                selected_idx = [0]
                while len(selected_idx) < 4:
                    best_i = None
                    best_score = 9.0
                    for i in range(len(candidates)):
                        if i in selected_idx:
                            continue
                        worst_sim = max(float(mat_all[i, j]) for j in selected_idx)
                        if worst_sim < best_score:
                            best_score = worst_sim
                            best_i = i
                    if best_i is None:
                        break
                    selected_idx.append(best_i)
                chosen_vars = [candidates[i] for i in selected_idx]
            else:
                chosen_vars = candidates[:4]

            if len(chosen_vars) >= 2:
                mat, st = _compute_pairwise_iou_oh48(chosen_vars)
                family_groups.append({
                    "grammar_id": gid,
                    "regime": str(g["meta"].get("regime") or "natural"),
                    "variants": chosen_vars,
                    "iou_matrix": mat,
                    "iou_stats": st,
                })
                print(f"[gallery] same_family {gid}: {len(chosen_vars)} variants, IoU32 min/mean/max={st['min']}/{st['mean']}/{st['max']}", flush=True)

    # Contact sheets
    cs_same = out_dir / "contact_sheet_same_family.png"
    cs_24 = out_dir / "contact_sheet_24_families.png"
    if family_groups:
        build_contact_sheet_same_family(family_groups, cs_same)
    if showcase_24:
        build_contact_sheet_24(showcase_24, cs_24)

    all_cards = showcase_24 + [v for fg in family_groups for v in fg["variants"]]
    noop_audited = sum(1 for c in all_cards if c["noop"]["verdict"] != "skipped")
    summary_stats = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source": str(args.samples_jsonl or args.grammars_dir),
        "showcase_count": len(showcase_24),
        "same_family_groups": [
            {
                "grammar_id": fg["grammar_id"],
                "regime": fg["regime"],
                "n_variants": len(fg["variants"]),
                "iou_stats": fg["iou_stats"],
                "iou_matrix": fg["iou_matrix"],
                "seeds": [v["seed"] for v in fg["variants"]],
            }
            for fg in family_groups
        ],
        "total_cards": len(all_cards),
        "noop_audited": noop_audited,
        "noop_verdicts": dict(Counter(c["noop"]["verdict"] for c in all_cards)),
        "build_failures": build_failures,
        "outputs": {
            "html_gallery": str(out_dir / "index.html"),
            "contact_sheet_same_family": str(cs_same) if cs_same.is_file() else None,
            "contact_sheet_24_families": str(cs_24) if cs_24.is_file() else None,
        },
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }

    build_html_gallery(family_groups, showcase_24, out_dir / "index.html", summary_stats)
    (out_dir / "gallery_summary.json").write_text(json.dumps(summary_stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "html": str(out_dir / "index.html"),
        "html_mb": round((out_dir / "index.html").stat().st_size / (1024 * 1024), 2),
        "contact_sheet_same_family": str(cs_same),
        "contact_sheet_24_families": str(cs_24),
        "showcase_count": len(showcase_24),
        "same_family_iou": {fg["grammar_id"]: fg["iou_stats"] for fg in family_groups},
        "noop_verdicts": summary_stats["noop_verdicts"],
        "elapsed_seconds": summary_stats["elapsed_seconds"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
