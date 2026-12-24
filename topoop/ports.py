"""Live OCC topological port extraction with verified CadQuery selectors and clearances."""
from __future__ import annotations

import math
from typing import Any

import cadquery as cq
import numpy as np

from OCP.Bnd import Bnd_Box
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepGProp import BRepGProp
from OCP.BRepIntCurveSurface import BRepIntCurveSurface_Inter
from OCP.ElSLib import ElSLib
from OCP.Geom import Geom_Line
from OCP.GeomAbs import (
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Plane,
    GeomAbs_Torus,
)
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt, gp_Pnt2d
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_IN, TopAbs_ON, TopAbs_OUT

from .protocol import BodyPort, EdgePort, PlanarPort, PortBundle, Vec3

# Prioritized clean, human-idiomatic face selector chains (shortest & cleanest first).
# Each tuple is (selector_code_str, list_of_faces_selector_args).
_PLANAR_CANDIDATE_SELECTORS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ('faces(">Z")', (">Z",)),
    ('faces("<Z")', ("<Z",)),
    ('faces(">X")', (">X",)),
    ('faces("<X")', ("<X",)),
    ('faces(">Y")', (">Y",)),
    ('faces("<Y")', ("<Y",)),
    ('faces("+Z")', ("+Z",)),
    ('faces("-Z")', ("-Z",)),
    ('faces("+X")', ("+X",)),
    ('faces("-X")', ("-X",)),
    ('faces("+Y")', ("+Y",)),
    ('faces("-Y")', ("-Y",)),
    ('faces("+Z").faces(">Z")', ("+Z", ">Z")),
    ('faces("-Z").faces("<Z")', ("-Z", "<Z")),
    ('faces("+X").faces(">X")', ("+X", ">X")),
    ('faces("-X").faces("<X")', ("-X", "<X")),
    ('faces("+Y").faces(">Y")', ("+Y", ">Y")),
    ('faces("-Y").faces("<Y")', ("-Y", "<Y")),
    ('faces("+Z").faces(">Z[-2]")', ("+Z", ">Z[-2]")),
    ('faces("-Z").faces("<Z[-2]")', ("-Z", "<Z[-2]")),
    ('faces("+X").faces(">X[-2]")', ("+X", ">X[-2]")),
    ('faces("-X").faces("<X[-2]")', ("-X", "<X[-2]")),
    ('faces("+Y").faces(">Y[-2]")', ("+Y", ">Y[-2]")),
    ('faces("-Y").faces("<Y[-2]")', ("-Y", "<Y[-2]")),
    ('faces("+Z").faces(">X")', ("+Z", ">X")),
    ('faces("+Z").faces("<X")', ("+Z", "<X")),
    ('faces("+Z").faces(">Y")', ("+Z", ">Y")),
    ('faces("+Z").faces("<Y")', ("+Z", "<Y")),
    ('faces("+X").faces(">Z")', ("+X", ">Z")),
    ('faces("+X").faces("<Z")', ("+X", "<Z")),
    ('faces("-X").faces(">Z")', ("-X", ">Z")),
    ('faces("-X").faces("<Z")', ("-X", "<Z")),
    ('faces("+Y").faces(">Z")', ("+Y", ">Z")),
    ('faces("+Y").faces("<Z")', ("+Y", "<Z")),
    ('faces("-Y").faces(">Z")', ("-Y", ">Z")),
    ('faces("-Y").faces("<Z")', ("-Y", "<Z")),
)

_EDGE_CANDIDATE_SELECTORS: tuple[str, ...] = (
    "|Z",
    ">Z",
    "<Z",
    "|X",
    "|Y",
    "#Z",
    ">X",
    "<X",
    ">Y",
    "<Y",
    ">Z and |X",
    ">Z and |Y",
    "<Z and |X",
    "<Z and |Y",
)


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("Cannot normalize zero vector")
    return v / n


def _to_vec3(v: np.ndarray) -> Vec3:
    return (float(v[0]), float(v[1]), float(v[2]))


def _cardinal_label(normal: np.ndarray) -> str:
    abs_n = np.abs(normal)
    if float(abs_n.max()) < 0.985:
        return "OBLIQUE"
    idx = int(np.argmax(abs_n))
    axis = ("X", "Y", "Z")[idx]
    sign = "+" if normal[idx] >= 0 else "-"
    return f"{sign}{axis}"


def _unwrap_solid(shape_or_wp: Any) -> tuple[cq.Solid, Any]:
    obj = shape_or_wp
    if isinstance(obj, cq.Workplane):
        vals = obj.vals()
        if not vals:
            raise ValueError("Empty Workplane passed to extract_live_ports")
        obj = vals[0]
    if not isinstance(obj, cq.Shape):
        obj = cq.Shape.cast(obj)
    solids = obj.Solids()
    if len(solids) != 1:
        raise ValueError(f"Expected single solid for port extraction, got {len(solids)}")
    solid = solids[0]
    return solid, solid.wrapped


def _classify_point_3d(solid_wrapped: Any, pt: np.ndarray, tol: float = 1e-6) -> int:
    clf = BRepClass3d_SolidClassifier(
        solid_wrapped,
        gp_Pnt(float(pt[0]), float(pt[1]), float(pt[2])),
        tol,
    )
    return int(clf.State())


def _point_in_face(
    face_wrapped: Any,
    pln: Any,
    pt3: np.ndarray,
    tol: float = 1e-5,
    *,
    strict_in: bool = True,
) -> bool:
    u, v = ElSLib.Parameters_s(pln, gp_Pnt(float(pt3[0]), float(pt3[1]), float(pt3[2])))
    clf = BRepClass_FaceClassifier(face_wrapped, gp_Pnt2d(float(u), float(v)), tol)
    st = clf.State()
    if st == TopAbs_IN:
        return True
    return (not strict_in) and st == TopAbs_ON


def _ray_extent_in_face(
    face_wrapped: Any,
    pln: Any,
    origin: np.ndarray,
    direction: np.ndarray,
    max_span: float,
) -> float:
    """Ray-march from origin along unit direction strictly inside face_wrapped, accounting for holes."""
    if not _point_in_face(face_wrapped, pln, origin, strict_in=True):
        return 0.0
    n_steps = 28
    step = max(0.35, max_span / float(n_steps))
    hi = 0.0
    d = step
    while d <= max_span:
        if _point_in_face(face_wrapped, pln, origin + d * direction, strict_in=True):
            hi = d
            d += step
        else:
            break
    lo = hi
    top = min(d, max_span)
    if top > lo and not _point_in_face(face_wrapped, pln, origin + top * direction, strict_in=True):
        for _ in range(14):
            mid = 0.5 * (lo + top)
            if _point_in_face(face_wrapped, pln, origin + mid * direction, strict_in=True):
                lo = mid
            else:
                top = mid
    return float(lo)


def _measure_face_clearance(
    face_wrapped: Any,
    pln: Any,
    origin: np.ndarray,
    x_dir: np.ndarray,
    y_dir: np.ndarray,
    max_span: float,
) -> tuple[float, float, float]:
    """Compute OCC-verified (inscribed_r, span_u, span_v) strictly inside face_wrapped."""
    if not _point_in_face(face_wrapped, pln, origin, strict_in=True):
        return 0.0, 0.0, 0.0

    # 1. Inscribed circle radius via 12 radial rays + ring verification (catches inner wires/holes)
    n_rays = 12
    ray_dists: list[float] = []
    for k in range(n_rays):
        ang = (2.0 * math.pi * k) / n_rays
        dvec = math.cos(ang) * x_dir + math.sin(ang) * y_dir
        r_k = _ray_extent_in_face(face_wrapped, pln, origin, dvec, max_span)
        if r_k <= 1e-4:
            return 0.0, 0.0, 0.0
        ray_dists.append(r_k)
    r_cand = min(ray_dists)

    # Verify rings at 0.50*r and 0.96*r across 16 angles to guarantee no tiny inner hole sits between rays
    for _ in range(8):
        ok = True
        for frac in (0.50, 0.96):
            rr = frac * r_cand
            for k in range(16):
                ang = (2.0 * math.pi * k) / 16.0
                pt = origin + rr * (math.cos(ang) * x_dir + math.sin(ang) * y_dir)
                if not _point_in_face(face_wrapped, pln, pt, strict_in=True):
                    ok = False
                    break
            if not ok:
                break
        if ok:
            break
        r_cand *= 0.80
        if r_cand < 0.25:
            return 0.0, 0.0, 0.0

    inscribed_r = float(0.95 * r_cand)

    # 2. Symmetric interior rectangle span_u x span_v centered at origin (5x5 grid verified)
    xp = ray_dists[0]
    xn = ray_dists[n_rays // 2]
    yp = ray_dists[n_rays // 4]
    yn = ray_dists[(3 * n_rays) // 4]
    hu = min(xp, xn)
    hv = min(yp, yn)

    def _grid_ok(a: float, b: float) -> bool:
        if a <= 1e-4 or b <= 1e-4:
            return False
        for sx in (-1.0, -0.5, 0.0, 0.5, 1.0):
            for sy in (-1.0, -0.5, 0.0, 0.5, 1.0):
                if sx == 0.0 and sy == 0.0:
                    continue
                pt = origin + (sx * a) * x_dir + (sy * b) * y_dir
                if not _point_in_face(face_wrapped, pln, pt, strict_in=True):
                    return False
        return True

    if not _grid_ok(hu, hv):
        lo_s, hi_s = 0.0, 1.0
        for _ in range(12):
            mid = 0.5 * (lo_s + hi_s)
            if _grid_ok(hu * mid, hv * mid):
                lo_s = mid
            else:
                hi_s = mid
        hu *= lo_s
        hv *= lo_s

    span_u = float(2.0 * 0.95 * hu)
    span_v = float(2.0 * 0.95 * hv)
    # Guarantee inscribed circle fits inside reported spans if square-like
    inscribed_r = min(inscribed_r, 0.5 * max(span_u, span_v) + 1e-6)
    return inscribed_r, span_u, span_v


def _single_ray_solid_depth(
    solid_wrapped: Any,
    start_pt: np.ndarray,
    inward: np.ndarray,
    max_diag: float,
) -> float:
    """Measure continuous solid material depth along `inward` from `start_pt` via ray + solid classifier."""
    eps = max(1e-3, min(0.05, 2e-4 * max_diag))
    p0 = start_pt + eps * inward
    st0 = _classify_point_3d(solid_wrapped, p0)
    if st0 == TopAbs_OUT:
        return 0.0

    # First exact intersection with any boundary face along inward ray
    line_geom = Geom_Line(gp_Lin(
        gp_Pnt(float(p0[0]), float(p0[1]), float(p0[2])),
        gp_Dir(float(inward[0]), float(inward[1]), float(inward[2])),
    ))
    inter = BRepIntCurveSurface_Inter()
    inter.Init(solid_wrapped, line_geom.Lin(), 1e-6)
    hits: list[float] = []
    while inter.More():
        w = float(inter.W())
        if w > eps * 0.5:
            hits.append(w)
        inter.Next()
    hits.sort()

    # Check first exit distance; verify solid continuity up to the first exit hit
    if hits:
        for w in hits:
            # Test just beyond hit to confirm we exited solid (handles internal seam edges cleanly)
            beyond = p0 + (w + eps) * inward
            if _classify_point_3d(solid_wrapped, beyond) == TopAbs_OUT:
                # Double-check midpoint is inside solid
                mid = p0 + (0.5 * w) * inward
                if _classify_point_3d(solid_wrapped, mid) != TopAbs_OUT:
                    return float(min(w + eps, max_diag))
                break

    # Fallback: step march with BRepClass3d_SolidClassifier + binary refinement
    step = max(0.5, max_diag / 32.0)
    hi = 0.0
    d = step
    while d <= max_diag:
        if _classify_point_3d(solid_wrapped, start_pt + d * inward) != TopAbs_OUT:
            hi = d
            d += step
        else:
            break
    lo = hi
    top = min(d, max_diag)
    if top > lo and _classify_point_3d(solid_wrapped, start_pt + top * inward) == TopAbs_OUT:
        for _ in range(12):
            mid = 0.5 * (lo + top)
            if _classify_point_3d(solid_wrapped, start_pt + mid * inward) != TopAbs_OUT:
                lo = mid
            else:
                top = mid
    return float(lo)


def _measure_safe_depth_avail(
    solid_wrapped: Any,
    origin: np.ndarray,
    x_dir: np.ndarray,
    y_dir: np.ndarray,
    normal: np.ndarray,
    inscribed_r: float,
    max_diag: float,
) -> float:
    """Measure available solid depth behind the safe zone (center + 4 half-radius probes)."""
    inward = -_normalize(normal)
    hr = 0.5 * inscribed_r
    probes = [
        origin,
        origin + hr * x_dir,
        origin - hr * x_dir,
        origin + hr * y_dir,
        origin - hr * y_dir,
    ]
    depths: list[float] = []
    for pt in probes:
        d = _single_ray_solid_depth(solid_wrapped, pt, inward, max_diag)
        if d <= 1e-4:
            return 0.0
        depths.append(d)
    return float(0.96 * min(depths))


def _eval_face_selector(wp: cq.Workplane, sel_args: tuple[str, ...]) -> tuple[cq.Workplane | None, cq.Face | None]:
    cur = wp
    try:
        for s in sel_args:
            cur = cur.faces(s)
        vals = cur.vals()
    except Exception:
        return None, None
    if len(vals) != 1 or not isinstance(vals[0], cq.Face):
        return None, None
    return cur, vals[0]


def _extract_body_port(
    solid: cq.Solid,
    solid_wrapped: Any,
    wp: cq.Workplane,
    sym_hints: dict[str, str | None] | None = None,
    sym_values: dict[str, float] | None = None,
) -> BodyPort:
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(solid_wrapped, box, False, False)
    xmin, ymin, zmin, xmax, ymax, zmax = (float(v) for v in box.Get())
    dx = max(xmax - xmin, 1e-6)
    dy = max(ymax - ymin, 1e-6)
    dz = max(zmax - zmin, 1e-6)
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    cz = 0.5 * (zmin + zmax)
    max_dim = max(dx, dy, dz)
    min_dim = min(dx, dy, dz)

    vprops = GProp_GProps()
    BRepGProp.VolumeProperties_s(solid_wrapped, vprops)
    vol = float(vprops.Mass())
    sprops = GProp_GProps()
    BRepGProp.SurfaceProperties_s(solid_wrapped, sprops)
    area = float(sprops.Mass())
    faces = solid.Faces()

    # Detect cylindrical-like bodies and dominant axis
    cyl_area = 0.0
    axis_area = {"X": 0.0, "Y": 0.0, "Z": 0.0}
    max_cyl_r = 0.0
    for f in faces:
        try:
            ad = BRepAdaptor_Surface(f.wrapped, True)
            st = ad.GetType()
            fp = GProp_GProps()
            BRepGProp.SurfaceProperties_s(f.wrapped, fp)
            fa = float(fp.Mass())
            if st in (GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Torus):
                cyl_area += fa
                if st == GeomAbs_Cylinder:
                    cyl = ad.Cylinder()
                    d = cyl.Axis().Direction()
                    ax = ("X", "Y", "Z")[int(np.argmax([abs(d.X()), abs(d.Y()), abs(d.Z())]))]
                    axis_area[ax] += fa
                    max_cyl_r = max(max_cyl_r, float(cyl.Radius()))
                elif st == GeomAbs_Cone:
                    cone = ad.Cone()
                    d = cone.Axis().Direction()
                    ax = ("X", "Y", "Z")[int(np.argmax([abs(d.X()), abs(d.Y()), abs(d.Z())]))]
                    axis_area[ax] += fa
        except Exception:
            continue

    is_cyl = (cyl_area / max(area, 1e-6)) >= 0.30
    if max(axis_area.values()) > 0.0:
        primary_axis = max(axis_area, key=lambda k: axis_area[k])
    else:
        primary_axis = ("X", "Y", "Z")[int(np.argmax([dx, dy, dz]))]

    if is_cyl and max_cyl_r > 0.0:
        outer_radius = float(max_cyl_r)
    elif primary_axis == "Z":
        outer_radius = 0.5 * min(dx, dy)
    elif primary_axis == "X":
        outer_radius = 0.5 * min(dy, dz)
    else:
        outer_radius = 0.5 * min(dx, dz)

    # Usable single planar open faces for .faces(sel).shell(-t)
    shell_faces: list[str] = []
    for s in (">Z", "<Z", ">X", "<X", ">Y", "<Y"):
        try:
            vals = wp.faces(s).vals()
            if len(vals) != 1 or not isinstance(vals[0], cq.Face):
                continue
            ad = BRepAdaptor_Surface(vals[0].wrapped, True)
            if ad.GetType() != GeomAbs_Plane:
                continue
            fp = GProp_GProps()
            BRepGProp.SurfaceProperties_s(vals[0].wrapped, fp)
            if float(fp.Mass()) >= 0.04 * area:
                shell_faces.append(s)
        except Exception:
            continue

    # Safe mirror planes that guarantee single connected solid AND non-trivial change
    mirror_planes: list[str] = []
    tol_touch = 0.02 * max_dim
    # Plane "YZ" mirrors across X=0; "XZ" across Y=0; "XY" across Z=0
    for plane_name, lo, hi, span in (
        ("YZ", xmin, xmax, dx),
        ("XZ", ymin, ymax, dy),
        ("XY", zmin, zmax, dz),
    ):
        touches_zero = (abs(lo) <= tol_touch and hi > 0.12 * max_dim) or (
            abs(hi) <= tol_touch and lo < -0.12 * max_dim
        )
        straddles_asym = (lo < -0.05 * span) and (hi > 0.05 * span) and (abs(lo + hi) > 0.12 * span)
        if touches_zero or straddles_asym:
            mirror_planes.append(plane_name)

    matched_hints: dict[str, str | None] = {}
    if sym_hints and sym_values:
        dim_map = {"dx": dx, "dy": dy, "dz": dz, "height": dz, "radius": outer_radius}
        for k, expr in sym_hints.items():
            if not expr or k not in dim_map:
                continue
            val = sym_values.get(k)
            if val is not None and abs(val - dim_map[k]) / max(dim_map[k], 1e-6) < 0.03:
                matched_hints[k] = expr

    return BodyPort(
        xmin=xmin, xmax=xmax,
        ymin=ymin, ymax=ymax,
        zmin=zmin, zmax=zmax,
        dx=dx, dy=dy, dz=dz,
        cx=cx, cy=cy, cz=cz,
        max_dim=max_dim, min_dim=min_dim,
        vol=vol, area=area, faces=len(faces),
        is_cylindrical_like=is_cyl,
        primary_axis=primary_axis,
        outer_radius=outer_radius,
        shell_faces=shell_faces,
        mirror_planes=mirror_planes,
        sym_hints=matched_hints,
    )


def _evaluate_workplane_option(
    sel_wp: cq.Workplane,
    selector_code: str,
    face_wrapped: Any,
    pln: Any,
    solid_wrapped: Any,
    max_span: float,
    max_diag: float,
    *,
    use_com: bool,
) -> dict[str, Any] | None:
    eps = max(1e-3, min(0.05, 4e-4 * max_diag))
    try:
        if use_com:
            fwp = sel_wp.workplane(centerOption="CenterOfMass")
            wp_expr = f'{selector_code}.workplane(centerOption="CenterOfMass")'
        else:
            fwp = sel_wp.workplane()
            wp_expr = f"{selector_code}.workplane()"
    except Exception:
        return None

    origin = np.array(fwp.plane.origin.toTuple(), dtype=float)
    x_dir = _normalize(np.array(fwp.plane.xDir.toTuple(), dtype=float))
    y_dir = _normalize(np.array(fwp.plane.yDir.toTuple(), dtype=float))
    normal = _normalize(np.array(fwp.plane.zDir.toTuple(), dtype=float))

    # Verify outward normal; invert if OCC orientation caused inward zDir
    out_st = _classify_point_3d(solid_wrapped, origin + eps * normal)
    in_st = _classify_point_3d(solid_wrapped, origin - eps * normal)
    if out_st == TopAbs_IN and in_st == TopAbs_OUT:
        try:
            if use_com:
                fwp = sel_wp.workplane(centerOption="CenterOfMass", invert=True)
                wp_expr = f'{selector_code}.workplane(centerOption="CenterOfMass", invert=True)'
            else:
                fwp = sel_wp.workplane(invert=True)
                wp_expr = f"{selector_code}.workplane(invert=True)"
        except Exception:
            return None
        origin = np.array(fwp.plane.origin.toTuple(), dtype=float)
        x_dir = _normalize(np.array(fwp.plane.xDir.toTuple(), dtype=float))
        y_dir = _normalize(np.array(fwp.plane.yDir.toTuple(), dtype=float))
        normal = _normalize(np.array(fwp.plane.zDir.toTuple(), dtype=float))
        out_st = _classify_point_3d(solid_wrapped, origin + eps * normal)
        in_st = _classify_point_3d(solid_wrapped, origin - eps * normal)
        if out_st == TopAbs_IN:
            return None

    inscribed_r, span_u, span_v = _measure_face_clearance(
        face_wrapped, pln, origin, x_dir, y_dir, max_span
    )
    if inscribed_r <= 1e-3 or span_u <= 1e-3 or span_v <= 1e-3:
        return None

    return {
        "wp_expr": wp_expr,
        "origin": _to_vec3(origin),
        "x_dir": _to_vec3(x_dir),
        "y_dir": _to_vec3(y_dir),
        "normal": _to_vec3(normal),
        "origin_arr": origin,
        "x_arr": x_dir,
        "y_arr": y_dir,
        "n_arr": normal,
        "inscribed_r": inscribed_r,
        "span_u": span_u,
        "span_v": span_v,
    }


def _extract_planar_ports(
    solid: cq.Solid,
    solid_wrapped: Any,
    wp: cq.Workplane,
    body: BodyPort,
    *,
    sym_hints: dict[str, str | None] | None = None,
    sym_values: dict[str, float] | None = None,
    max_ports: int = 12,
) -> list[PlanarPort]:
    max_diag = math.sqrt(body.dx ** 2 + body.dy ** 2 + body.dz ** 2)
    min_safe_r = max(1.5, 0.025 * body.max_dim)
    min_depth = max(0.8, 0.012 * body.max_dim)

    seen_faces: list[Any] = []
    ports: list[PlanarPort] = []

    for sel_code, sel_args in _PLANAR_CANDIDATE_SELECTORS:
        if len(ports) >= max_ports:
            break
        sel_wp, face = _eval_face_selector(wp, sel_args)
        if sel_wp is None or face is None:
            continue

        # Deduplicate physical TopoDS_Face so each face keeps its shortest selector
        if any(face.wrapped.IsSame(sf) for sf in seen_faces):
            continue

        try:
            adaptor = BRepAdaptor_Surface(face.wrapped, True)
            if adaptor.GetType() != GeomAbs_Plane:
                continue
            pln = adaptor.Plane()
        except Exception:
            continue

        sprops = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face.wrapped, sprops)
        area = float(sprops.Mass())
        if area < (2.0 * min_safe_r) ** 2:
            continue

        max_span = max(math.sqrt(area) * 1.2, body.max_dim * 0.75)
        proj_info = _evaluate_workplane_option(
            sel_wp, sel_code, face.wrapped, pln, solid_wrapped, max_span, max_diag, use_com=False
        )
        com_info = _evaluate_workplane_option(
            sel_wp, sel_code, face.wrapped, pln, solid_wrapped, max_span, max_diag, use_com=True
        )

        # Prefer clean .workplane() when projected origin lies strictly inside with good clearance
        chosen = None
        if proj_info is not None and proj_info["inscribed_r"] >= min_safe_r:
            com_r = com_info["inscribed_r"] if com_info is not None else 0.0
            if proj_info["inscribed_r"] >= 0.60 * com_r:
                chosen = proj_info
        if chosen is None and com_info is not None and com_info["inscribed_r"] >= min_safe_r:
            chosen = com_info
        if chosen is None:
            continue

        depth_avail = _measure_safe_depth_avail(
            solid_wrapped,
            chosen["origin_arr"],
            chosen["x_arr"],
            chosen["y_arr"],
            chosen["n_arr"],
            chosen["inscribed_r"],
            max_diag,
        )
        if depth_avail < min_depth:
            continue

        seen_faces.append(face.wrapped)
        label = _cardinal_label(chosen["n_arr"])

        # Attach verified symbolic hints ONLY when numerically matching live OCC measurement
        port_hints: dict[str, str | None] = {}
        if sym_hints and sym_values:
            d_expr = sym_hints.get("depth")
            d_val = sym_values.get("depth")
            raw_depth = depth_avail / 0.96
            if d_expr and d_val is not None and abs(d_val - raw_depth) / max(raw_depth, 1e-6) < 0.03:
                port_hints["depth"] = d_expr

        ports.append(PlanarPort(
            port_id=f"P{len(ports)}_{label.replace('+', 'p').replace('-', 'm')}",
            selector=sel_code,
            wp_expr=chosen["wp_expr"],
            cardinal_label=label,
            origin=chosen["origin"],
            x_dir=chosen["x_dir"],
            y_dir=chosen["y_dir"],
            normal=chosen["normal"],
            inscribed_r=chosen["inscribed_r"],
            span_u=chosen["span_u"],
            span_v=chosen["span_v"],
            depth_avail=depth_avail,
            area=area,
            sym_hints=port_hints,
        ))

    ports.sort(key=lambda p: (p.inscribed_r * math.sqrt(max(p.area, 1e-6))), reverse=True)
    for idx, p in enumerate(ports):
        p.port_id = f"P{idx}_{p.cardinal_label.replace('+', 'p').replace('-', 'm')}"
    return ports


def _extract_edge_ports(
    wp: cq.Workplane,
    body: BodyPort,
    *,
    max_ports: int = 12,
) -> list[EdgePort]:
    out: list[EdgePort] = []
    seen_sets: list[list[Any]] = []
    min_dim = max(body.min_dim, 1e-3)

    for sel_str in _EDGE_CANDIDATE_SELECTORS:
        if len(out) >= max_ports:
            break
        try:
            edges = wp.edges(sel_str).vals()
        except Exception:
            continue
        if not edges or len(edges) > 48:
            continue

        # Deduplicate identical edge selections
        dup = False
        for prev in seen_sets:
            if len(prev) == len(edges) and all(
                any(e.wrapped.IsSame(pe.wrapped) for pe in prev) for e in edges
            ):
                dup = True
                break
        if dup:
            continue

        lengths = [float(e.Length()) for e in edges if e.Length() > 1e-6]
        if len(lengths) != len(edges):
            continue
        min_len = min(lengths)
        if min_len < 1.0:
            continue

        gtypes = tuple(sorted({str(e.geomType()) for e in edges}))
        max_safe_r = min(0.18 * min_len, 0.07 * min_dim, 6.0)
        if max_safe_r < 0.35:
            continue

        seen_sets.append(edges)
        out.append(EdgePort(
            port_id=f"E{len(out)}",
            selector=f'edges("{sel_str}")',
            sel_str=sel_str,
            edge_count=len(edges),
            min_edge_len=min_len,
            max_safe_r=float(max_safe_r),
            geom_types=gtypes,
        ))

    # Pair each EdgePort with a disjoint companion EdgePort (preferring vertex-disjoint pairs
    # such as ">Z" + "<Z" so mixed fillet + chamfer finishes never interfere at shared corners)
    raw_pairs: list[tuple[EdgePort, list[Any], set[tuple[int, int, int]]]] = []
    for ep, edge_list in zip(out, seen_sets):
        vkeys: set[tuple[int, int, int]] = set()
        for e in edge_list:
            try:
                for v in e.Vertices():
                    p = v.Center()
                    vkeys.add((int(round(p.x * 100)), int(round(p.y * 100)), int(round(p.z * 100))))
            except Exception:
                pass
        raw_pairs.append((ep, edge_list, vkeys))

    for i, (ep_i, edges_i, vkeys_i) in enumerate(raw_pairs):
        best_j = None
        best_rank = None
        for j, (ep_j, edges_j, vkeys_j) in enumerate(raw_pairs):
            if i == j:
                continue
            # Must have zero shared OCC edges
            if any(any(ei.wrapped.IsSame(ej.wrapped) for ej in edges_j) for ei in edges_i):
                continue
            vertex_disjoint = 1 if (not (vkeys_i & vkeys_j)) else 0
            analytic = 1 if all(g in ("LINE", "CIRCLE") for g in ep_j.geom_types) else 0
            rank = (vertex_disjoint, analytic, ep_j.max_safe_r, -ep_j.edge_count)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_j = j
        if best_j is not None:
            comp = raw_pairs[best_j][0]
            ep_i.alt_selector = comp.selector
            ep_i.alt_sel_str = comp.sel_str
            ep_i.alt_max_safe_r = float(comp.max_safe_r)

    # Prefer clean analytic edge sets (LINE/CIRCLE) before BSPLINE edge sets
    out.sort(
        key=lambda e: (
            0 if all(g in ("LINE", "CIRCLE") for g in e.geom_types) else 1,
            -e.max_safe_r,
            e.edge_count,
        )
    )
    for idx, e in enumerate(out):
        e.port_id = f"E{idx}"
    return out


def extract_live_ports(
    shape_or_wp: Any,
    sym_hints: dict[str, str | None] | None = None,
    sym_values: dict[str, float] | None = None,
    *,
    max_planar: int = 12,
    max_edges: int = 12,
) -> PortBundle:
    """Extract live OCC-verified PlanarPort, EdgePort, and BodyPort objects from a single solid."""
    solid, solid_wrapped = _unwrap_solid(shape_or_wp)
    wp = cq.Workplane(obj=solid)
    body = _extract_body_port(solid, solid_wrapped, wp, sym_hints=sym_hints, sym_values=sym_values)
    planar = _extract_planar_ports(
        solid,
        solid_wrapped,
        wp,
        body,
        sym_hints=sym_hints,
        sym_values=sym_values,
        max_ports=max_planar,
    )
    edges = _extract_edge_ports(wp, body, max_ports=max_edges)
    return PortBundle(planar=planar, edges=edges, body=body)
