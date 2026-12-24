"""Live OCC GeometricPort typing and extraction system."""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import cadquery as cq
import numpy as np

from OCP.Bnd import Bnd_Box
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepGProp import BRepGProp, BRepGProp_Face
from OCP.BRepIntCurveSurface import BRepIntCurveSurface_Inter
from OCP.BRepTools import BRepTools
from OCP.ElSLib import ElSLib
from OCP.Geom import Geom_Line
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt, gp_Pnt2d, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_IN, TopAbs_ON, TopAbs_OUT

Vec3 = tuple[float, float, float]


@dataclass
class PlanarPort:
    port_id: str
    origin: Vec3
    x_dir: Vec3
    y_dir: Vec3
    normal: Vec3
    safe_u: float
    safe_v: float
    mat_depth: float
    area: float
    is_oblique: bool
    cardinal_label: str


@dataclass
class CylindricalPort:
    port_id: str
    origin: Vec3
    axis: Vec3
    x_dir: Vec3
    radius: float
    axial_min: float
    axial_max: float
    axial_len: float
    is_outer: bool
    area: float


@dataclass
class ObliquePort:
    port_id: str
    origin: Vec3
    x_dir: Vec3
    y_dir: Vec3
    normal: Vec3
    safe_u: float
    safe_v: float
    mat_depth: float
    source_kind: str  # "real_planar" | "synth_planar" | "synth_cylindrical"
    tilt_deg: float
    embed_depth: float


@dataclass
class EnvelopePort:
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
    vol: float
    area: float


@dataclass
class EdgePort:
    selector: str
    edge_count: int
    min_edge_len: float
    max_safe_r: float


@dataclass
class PortBundle:
    planar: list[PlanarPort] = field(default_factory=list)
    cylindrical: list[CylindricalPort] = field(default_factory=list)
    oblique: list[ObliquePort] = field(default_factory=list)
    envelope: EnvelopePort | None = None
    edges: list[EdgePort] = field(default_factory=list)


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("Cannot normalize zero vector")
    return v / n


def _to_vec3(v: np.ndarray) -> Vec3:
    return (float(v[0]), float(v[1]), float(v[2]))


def _ortho_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Construct a clean right-handed orthonormal basis (x_dir, y_dir, normal)."""
    n = _normalize(normal)
    candidates = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    ]
    ref = min(candidates, key=lambda c: abs(float(np.dot(c, n))))
    x = _normalize(ref - float(np.dot(ref, n)) * n)
    dom = int(np.argmax(np.abs(x)))
    if x[dom] < 0 and abs(float(np.dot(n, candidates[2]))) > 0.985:
        x = -x
    y = _normalize(np.cross(n, x))
    return x, y


def _cardinal_label(normal: np.ndarray) -> tuple[str, bool]:
    abs_n = np.abs(normal)
    max_c = float(abs_n.max())
    if max_c < 0.985:
        return "OBLIQUE", True
    idx = int(np.argmax(abs_n))
    axis = ("X", "Y", "Z")[idx]
    sign = "+" if normal[idx] >= 0 else "-"
    return f"{sign}{axis}", False


def _rotate_about_axis(vec: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    k = _normalize(axis)
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return _normalize(vec * c + np.cross(k, vec) * s + k * float(np.dot(k, vec)) * (1.0 - c))


def _unwrap_solid(shape: cq.Shape | object):
    if isinstance(shape, cq.Workplane):
        vals = shape.vals()
        if not vals:
            raise ValueError("Empty Workplane passed to port extractor")
        shape = vals[0]
    if isinstance(shape, cq.Shape):
        return shape, shape.wrapped
    wrapped = shape
    cq_shape = cq.Shape.cast(wrapped)
    return cq_shape, wrapped


def _classify_point_3d(solid_wrapped, pt: np.ndarray, tol: float = 1e-6) -> int:
    clf = BRepClass3d_SolidClassifier(solid_wrapped, gp_Pnt(float(pt[0]), float(pt[1]), float(pt[2])), tol)
    return int(clf.State())


def _point_on_face(face_wrapped, pln, pt3: np.ndarray, tol: float = 1e-5, *, allow_on: bool = True) -> bool:
    u, v = ElSLib.Parameters_s(pln, gp_Pnt(float(pt3[0]), float(pt3[1]), float(pt3[2])))
    clf = BRepClass_FaceClassifier(face_wrapped, gp_Pnt2d(u, v), tol)
    st = clf.State()
    if st == TopAbs_IN:
        return True
    return allow_on and st == TopAbs_ON


def _extract_envelope(cq_shape: cq.Shape, wrapped) -> EnvelopePort:
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(wrapped, box, False, False)
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    dx = float(xmax - xmin)
    dy = float(ymax - ymin)
    dz = float(zmax - zmin)
    cx = float(0.5 * (xmin + xmax))
    cy = float(0.5 * (ymin + ymax))
    cz = float(0.5 * (zmin + zmax))
    vprops = GProp_GProps()
    BRepGProp.VolumeProperties_s(wrapped, vprops)
    sprops = GProp_GProps()
    BRepGProp.SurfaceProperties_s(wrapped, sprops)
    return EnvelopePort(
        xmin=float(xmin), xmax=float(xmax),
        ymin=float(ymin), ymax=float(ymax),
        zmin=float(zmin), zmax=float(zmax),
        dx=dx, dy=dy, dz=dz,
        cx=cx, cy=cy, cz=cz,
        max_dim=max(dx, dy, dz),
        vol=float(vprops.Mass()),
        area=float(sprops.Mass()),
    )


def _ray_material_depth(solid_wrapped, origin: np.ndarray, normal: np.ndarray, max_diag: float) -> float:
    eps = max(1e-4, min(0.05, 1e-4 * max_diag))
    inward = -_normalize(normal)
    start = origin + eps * inward
    line_geom = Geom_Line(gp_Lin(
        gp_Pnt(float(start[0]), float(start[1]), float(start[2])),
        gp_Dir(float(inward[0]), float(inward[1]), float(inward[2])),
    ))
    inter = BRepIntCurveSurface_Inter()
    inter.Init(solid_wrapped, line_geom.Lin(), 1e-6)
    min_t = None
    while inter.More():
        w = float(inter.W())
        if w > eps * 0.5:
            if min_t is None or w < min_t:
                min_t = w
        inter.Next()
    if min_t is None:
        probe = origin + 0.5 * inward
        if _classify_point_3d(solid_wrapped, probe) == TopAbs_IN:
            return min(max_diag, 1.0)
        return 0.0
    return float(min(min_t + eps, max_diag))


def _measure_half_extent(face_wrapped, pln, origin: np.ndarray, direction: np.ndarray, max_span: float) -> float:
    if not _point_on_face(face_wrapped, pln, origin, allow_on=True):
        return 0.0
    step = max(0.5, max_span / 24.0)
    hi = 0.0
    d = step
    while d <= max_span:
        if _point_on_face(face_wrapped, pln, origin + d * direction, allow_on=True):
            hi = d
            d += step
        else:
            break
    lo = hi
    top = min(d, max_span)
    if top > lo and not _point_on_face(face_wrapped, pln, origin + top * direction, allow_on=True):
        for _ in range(14):
            mid = 0.5 * (lo + top)
            if _point_on_face(face_wrapped, pln, origin + mid * direction, allow_on=True):
                lo = mid
            else:
                top = mid
    return float(lo)


def _rect_all_inside(face_wrapped, pln, origin: np.ndarray, x_dir: np.ndarray, y_dir: np.ndarray, hu: float, hv: float) -> bool:
    if hu <= 0.0 or hv <= 0.0:
        return False
    for sx in (-1.0, 0.0, 1.0):
        for sy in (-1.0, 0.0, 1.0):
            pt = origin + (sx * hu) * x_dir + (sy * hv) * y_dir
            if not _point_on_face(face_wrapped, pln, pt, allow_on=True):
                return False
    return True


def _safe_rect_at(
    face_wrapped,
    pln,
    origin: np.ndarray,
    x_dir: np.ndarray,
    y_dir: np.ndarray,
    max_span: float,
) -> tuple[float, float]:
    """Find largest axis-aligned rectangle centered at `origin` where all 9 points lie ON/IN face."""
    if not _point_on_face(face_wrapped, pln, origin, allow_on=True):
        return 0.0, 0.0
    xp = _measure_half_extent(face_wrapped, pln, origin, x_dir, max_span)
    xn = _measure_half_extent(face_wrapped, pln, origin, -x_dir, max_span)
    yp = _measure_half_extent(face_wrapped, pln, origin, y_dir, max_span)
    yn = _measure_half_extent(face_wrapped, pln, origin, -y_dir, max_span)
    hu = min(xp, xn) * 0.96
    hv = min(yp, yn) * 0.96
    if hu <= 0.0 or hv <= 0.0:
        return 0.0, 0.0
    if _rect_all_inside(face_wrapped, pln, origin, x_dir, y_dir, hu, hv):
        return float(2.0 * hu), float(2.0 * hv)
    lo, hi = 0.0, 1.0
    best_hu, best_hv = 0.0, 0.0
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        if _rect_all_inside(face_wrapped, pln, origin, x_dir, y_dir, hu * mid, hv * mid):
            best_hu, best_hv = hu * mid, hv * mid
            lo = mid
        else:
            hi = mid
    if best_hu > 0.0 and best_hv > 0.0:
        lo_u, hi_u = best_hu, hu
        for _ in range(10):
            mid_u = 0.5 * (lo_u + hi_u)
            if _rect_all_inside(face_wrapped, pln, origin, x_dir, y_dir, mid_u, best_hv):
                best_hu = mid_u
                lo_u = mid_u
            else:
                hi_u = mid_u
        lo_v, hi_v = best_hv, hv
        for _ in range(10):
            mid_v = 0.5 * (lo_v + hi_v)
            if _rect_all_inside(face_wrapped, pln, origin, x_dir, y_dir, best_hu, mid_v):
                best_hv = mid_v
                lo_v = mid_v
            else:
                hi_v = mid_v
    return float(2.0 * best_hu), float(2.0 * best_hv)


def _find_best_planar_anchor(
    face_wrapped,
    adaptor: BRepAdaptor_Surface,
    pln,
    centroid: np.ndarray,
    x_dir: np.ndarray,
    y_dir: np.ndarray,
    u0: float, u1: float, v0: float, v1: float,
    max_span: float,
) -> tuple[np.ndarray, float, float]:
    """Pick centroid if inside with good safe box, else probe UV grid (handles holed/annular faces)."""
    best_origin = centroid
    best_u, best_v = (0.0, 0.0)
    if _point_on_face(face_wrapped, pln, centroid, allow_on=True):
        best_u, best_v = _safe_rect_at(face_wrapped, pln, centroid, x_dir, y_dir, max_span)
        best_origin = centroid
    if best_u < 8.0 or best_v < 8.0:
        for fu in (0.18, 0.34, 0.5, 0.66, 0.82):
            for fv in (0.18, 0.34, 0.5, 0.66, 0.82):
                u = u0 + fu * (u1 - u0)
                v = v0 + fv * (v1 - v0)
                p = adaptor.Value(u, v)
                pt = np.array([p.X(), p.Y(), p.Z()], dtype=float)
                if not _point_on_face(face_wrapped, pln, pt, allow_on=False):
                    continue
                su, sv = _safe_rect_at(face_wrapped, pln, pt, x_dir, y_dir, max_span)
                if min(su, sv) > min(best_u, best_v) + 1e-3 or (
                    abs(min(su, sv) - min(best_u, best_v)) <= 1e-3 and su * sv > best_u * best_v
                ):
                    best_origin, best_u, best_v = pt, su, sv
    return best_origin, best_u, best_v


def _extract_planar_ports(
    cq_shape: cq.Shape,
    solid_wrapped,
    env: EnvelopePort,
    *,
    max_ports: int = 16,
    min_safe: float = 4.0,
    min_depth: float = 1.5,
) -> list[PlanarPort]:
    max_diag = max(math.sqrt(env.dx**2 + env.dy**2 + env.dz**2), 1e-3)
    eps = max(1e-3, min(0.05, 5e-4 * env.max_dim))
    raw_ports: list[PlanarPort] = []

    for face in cq_shape.Faces():
        adaptor = BRepAdaptor_Surface(face.wrapped, True)
        if adaptor.GetType() != GeomAbs_Plane:
            continue
        sprops = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face.wrapped, sprops)
        area = float(sprops.Mass())
        if area < min_safe * min_safe:
            continue
        u0, u1, v0, v1 = BRepTools.UVBounds_s(face.wrapped)
        if not all(math.isfinite(x) for x in (u0, u1, v0, v1)):
            continue
        pln = adaptor.Plane()
        gface = BRepGProp_Face(face.wrapped)
        gp_p = gp_Pnt()
        gp_v = gp_Vec()
        gface.Normal(0.5 * (u0 + u1), 0.5 * (v0 + v1), gp_p, gp_v)
        if gp_v.Magnitude() < 1e-12:
            continue
        normal = _normalize(np.array([gp_v.X(), gp_v.Y(), gp_v.Z()], dtype=float))
        x_dir, y_dir = _ortho_basis(normal)

        com = sprops.CentreOfMass()
        centroid = np.array([com.X(), com.Y(), com.Z()], dtype=float)
        p_u, p_v = ElSLib.Parameters_s(pln, gp_Pnt(float(centroid[0]), float(centroid[1]), float(centroid[2])))
        proj = ElSLib.Value_s(p_u, p_v, pln)
        centroid = np.array([proj.X(), proj.Y(), proj.Z()], dtype=float)

        max_span = max(math.hypot(u1 - u0, v1 - v0) * 0.65, env.max_dim * 0.6)
        origin, safe_u, safe_v = _find_best_planar_anchor(
            face.wrapped, adaptor, pln, centroid, x_dir, y_dir, u0, u1, v0, v1, max_span
        )
        if safe_u < min_safe or safe_v < min_safe:
            continue

        out_state = _classify_point_3d(solid_wrapped, origin + eps * normal)
        in_state = _classify_point_3d(solid_wrapped, origin - eps * normal)
        if out_state == TopAbs_IN and in_state == TopAbs_OUT:
            normal = -normal
            x_dir, y_dir = _ortho_basis(normal)
            safe_u, safe_v = _safe_rect_at(face.wrapped, pln, origin, x_dir, y_dir, max_span)
            if safe_u < min_safe or safe_v < min_safe:
                continue
        elif out_state != TopAbs_OUT and in_state != TopAbs_IN:
            eps2 = eps * 0.1
            out2 = _classify_point_3d(solid_wrapped, origin + eps2 * normal)
            in2 = _classify_point_3d(solid_wrapped, origin - eps2 * normal)
            if out2 == TopAbs_IN and in2 == TopAbs_OUT:
                normal = -normal
                x_dir, y_dir = _ortho_basis(normal)
                safe_u, safe_v = _safe_rect_at(face.wrapped, pln, origin, x_dir, y_dir, max_span)
                if safe_u < min_safe or safe_v < min_safe:
                    continue

        mat_depth = _ray_material_depth(solid_wrapped, origin, normal, max_diag)
        if mat_depth < min_depth:
            continue

        label, is_oblique = _cardinal_label(normal)
        raw_ports.append(PlanarPort(
            port_id="",
            origin=_to_vec3(origin),
            x_dir=_to_vec3(x_dir),
            y_dir=_to_vec3(y_dir),
            normal=_to_vec3(normal),
            safe_u=safe_u,
            safe_v=safe_v,
            mat_depth=mat_depth,
            area=area,
            is_oblique=is_oblique,
            cardinal_label=label,
        ))

    raw_ports.sort(key=lambda p: p.area, reverse=True)
    selected: list[PlanarPort] = []
    seen_buckets: set[str] = set()
    used_idx: set[int] = set()
    for i, p in enumerate(raw_ports):
        bucket = p.cardinal_label if not p.is_oblique else (
            f"OBLIQUE_{round(p.normal[0], 1)}_{round(p.normal[1], 1)}_{round(p.normal[2], 1)}"
        )
        if bucket not in seen_buckets:
            selected.append(p)
            seen_buckets.add(bucket)
            used_idx.add(i)
            if len(selected) >= max_ports:
                break
    for i, p in enumerate(raw_ports):
        if len(selected) >= max_ports:
            break
        if i not in used_idx:
            selected.append(p)
    selected.sort(key=lambda p: p.area, reverse=True)
    for idx, p in enumerate(selected):
        p.port_id = f"P{idx}_{p.cardinal_label.replace('+', 'p').replace('-', 'm')}"
    return selected


def _canonical_axis_sign(axis: np.ndarray) -> np.ndarray:
    a = _normalize(axis)
    for c in a:
        if abs(c) > 1e-6:
            return a if c > 0 else -a
    return a


def _extract_cylindrical_ports(
    cq_shape: cq.Shape,
    solid_wrapped,
    env: EnvelopePort,
    *,
    max_ports: int = 16,
    min_radius: float = 1.0,
    min_axial_len: float = 1.5,
) -> list[CylindricalPort]:
    eps = max(1e-3, min(0.05, 5e-4 * env.max_dim))
    merged: list[dict] = []

    for face in cq_shape.Faces():
        adaptor = BRepAdaptor_Surface(face.wrapped, True)
        if adaptor.GetType() != GeomAbs_Cylinder:
            continue
        cyl = adaptor.Cylinder()
        radius = float(cyl.Radius())
        if radius < min_radius:
            continue
        u0, u1, v0, v1 = BRepTools.UVBounds_s(face.wrapped)
        if not all(math.isfinite(x) for x in (u0, u1, v0, v1)):
            continue
        sprops = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face.wrapped, sprops)
        area = float(sprops.Mass())

        ax_loc = cyl.Axis().Location()
        ax_dir = cyl.Axis().Direction()
        loc = np.array([ax_loc.X(), ax_loc.Y(), ax_loc.Z()], dtype=float)
        axis_raw = _normalize(np.array([ax_dir.X(), ax_dir.Y(), ax_dir.Z()], dtype=float))
        axis = _canonical_axis_sign(axis_raw)
        sign = 1.0 if float(np.dot(axis, axis_raw)) >= 0 else -1.0

        origin_proj = loc - float(np.dot(loc, axis)) * axis
        t_loc = float(np.dot(loc - origin_proj, axis))
        ta = t_loc + sign * v0
        tb = t_loc + sign * v1
        axial_min = min(ta, tb)
        axial_max = max(ta, tb)
        axial_len = axial_max - axial_min
        if axial_len < min_axial_len:
            continue

        u_mid = 0.5 * (u0 + u1)
        v_mid = 0.5 * (v0 + v1)
        p_mid = adaptor.Value(u_mid, v_mid)
        pt = np.array([p_mid.X(), p_mid.Y(), p_mid.Z()], dtype=float)
        on_axis = origin_proj + float(np.dot(pt - origin_proj, axis)) * axis
        radial = _normalize(pt - on_axis)
        probe_step = min(eps, 0.25 * radius)
        out_state = _classify_point_3d(solid_wrapped, pt + probe_step * radial)
        in_state = _classify_point_3d(solid_wrapped, pt - probe_step * radial)
        if out_state == TopAbs_OUT and in_state == TopAbs_IN:
            is_outer = True
        elif out_state == TopAbs_IN and in_state == TopAbs_OUT:
            is_outer = False
        else:
            continue

        matched = None
        for rec in merged:
            if (
                rec["is_outer"] == is_outer
                and abs(rec["radius"] - radius) < 1e-3
                and float(np.dot(rec["axis"], axis)) > 0.9999
                and float(np.linalg.norm(rec["origin_proj"] - origin_proj)) < 1e-2
            ):
                if not (axial_max < rec["axial_min"] - 0.1 or axial_min > rec["axial_max"] + 0.1):
                    matched = rec
                    break
        if matched is not None:
            matched["axial_min"] = min(matched["axial_min"], axial_min)
            matched["axial_max"] = max(matched["axial_max"], axial_max)
            matched["area"] += area
        else:
            merged.append({
                "origin_proj": origin_proj,
                "axis": axis,
                "radius": radius,
                "axial_min": axial_min,
                "axial_max": axial_max,
                "is_outer": is_outer,
                "area": area,
            })

    merged.sort(key=lambda r: r["area"], reverse=True)
    ports: list[CylindricalPort] = []
    for idx, rec in enumerate(merged[:max_ports]):
        axis = rec["axis"]
        x_dir, _ = _ortho_basis(axis)
        axial_mid = 0.5 * (rec["axial_min"] + rec["axial_max"])
        origin = rec["origin_proj"] + axial_mid * axis
        kind_tag = "OUT" if rec["is_outer"] else "IN"
        ports.append(CylindricalPort(
            port_id=f"C{idx}_{kind_tag}",
            origin=_to_vec3(origin),
            axis=_to_vec3(axis),
            x_dir=_to_vec3(x_dir),
            radius=float(rec["radius"]),
            axial_min=float(rec["axial_min"]),
            axial_max=float(rec["axial_max"]),
            axial_len=float(rec["axial_max"] - rec["axial_min"]),
            is_outer=bool(rec["is_outer"]),
            area=float(rec["area"]),
        ))
    return ports


def synthesize_oblique_ports(
    planar: list[PlanarPort],
    cylindrical: list[CylindricalPort],
    env: EnvelopePort,
    *,
    max_ports: int = 4,
    tilt_range_deg: tuple[float, float] = (18.0, 55.0),
) -> list[ObliquePort]:
    """Promote real oblique planar ports and synthesize embedded angled ports."""
    out: list[ObliquePort] = []
    for p in planar:
        if p.is_oblique:
            n = np.array(p.normal, dtype=float)
            o = np.array(p.origin, dtype=float)
            embed = min(0.5 * p.mat_depth, 0.04 * env.max_dim, 2.5)
            out.append(ObliquePort(
                port_id=f"O{len(out)}_REAL",
                origin=_to_vec3(o - embed * n),
                x_dir=p.x_dir,
                y_dir=p.y_dir,
                normal=p.normal,
                safe_u=p.safe_u,
                safe_v=p.safe_v,
                mat_depth=p.mat_depth,
                source_kind="real_planar",
                tilt_deg=0.0,
                embed_depth=float(embed),
            ))
            if len(out) >= max_ports:
                return out

    lo_deg, hi_deg = tilt_range_deg
    preset_tilts = (24.0, 35.0, 45.0, 30.0)
    for idx, p in enumerate(planar):
        if p.is_oblique or len(out) >= max_ports:
            continue
        tilt = float(max(lo_deg, min(hi_deg, preset_tilts[idx % len(preset_tilts)])))
        n = np.array(p.normal, dtype=float)
        x = np.array(p.x_dir, dtype=float)
        y = np.array(p.y_dir, dtype=float)
        rot_axis = x if idx % 2 == 0 else y
        sign = 1.0 if (idx // 2) % 2 == 0 else -1.0
        tilted_n = _rotate_about_axis(n, rot_axis, math.radians(sign * tilt))
        tx, ty = _ortho_basis(tilted_n)
        embed = min(0.45 * p.mat_depth, max(2.0, 0.05 * env.max_dim), 6.0)
        o = np.array(p.origin, dtype=float) - embed * n
        out.append(ObliquePort(
            port_id=f"O{len(out)}_PL{idx}",
            origin=_to_vec3(o),
            x_dir=_to_vec3(tx),
            y_dir=_to_vec3(ty),
            normal=_to_vec3(tilted_n),
            safe_u=float(p.safe_u * math.cos(math.radians(tilt))),
            safe_v=float(p.safe_v * 0.85),
            mat_depth=float(p.mat_depth),
            source_kind="synth_planar",
            tilt_deg=tilt,
            embed_depth=float(embed),
        ))

    for idx, c in enumerate(cylindrical):
        if len(out) >= max_ports:
            break
        if not c.is_outer:
            continue
        tilt = float(max(lo_deg, min(hi_deg, 32.0 + 6.0 * (idx % 3))))
        axis = np.array(c.axis, dtype=float)
        radial = np.array(c.x_dir, dtype=float)
        rot_axis = _normalize(np.cross(axis, radial))
        tilted_n = _rotate_about_axis(radial, rot_axis, math.radians(tilt))
        tx, ty = _ortho_basis(tilted_n)
        embed = min(0.4 * c.radius, 4.0)
        o = np.array(c.origin, dtype=float) + max(0.5, c.radius - embed) * radial
        out.append(ObliquePort(
            port_id=f"O{len(out)}_CY{idx}",
            origin=_to_vec3(o),
            x_dir=_to_vec3(tx),
            y_dir=_to_vec3(ty),
            normal=_to_vec3(tilted_n),
            safe_u=float(min(c.axial_len, 1.4 * c.radius)),
            safe_v=float(1.2 * c.radius),
            mat_depth=float(2.0 * c.radius),
            source_kind="synth_cylindrical",
            tilt_deg=tilt,
            embed_depth=float(embed),
        ))
    return out


def _extract_edge_ports(cq_shape: cq.Shape, env: EnvelopePort) -> list[EdgePort]:
    selectors = ("|Z", ">Z", "<Z", "|X", "|Y", "#Z", ">X", ">Y")
    min_dim = max(min(env.dx, env.dy, env.dz), 1e-3)
    wp = cq.Workplane(obj=cq_shape)
    out: list[EdgePort] = []
    for sel in selectors:
        try:
            edges = wp.edges(sel).vals()
        except Exception:
            continue
        if not edges:
            continue
        lengths = [float(e.Length()) for e in edges if e.Length() > 1e-6]
        if not lengths:
            continue
        min_len = min(lengths)
        max_safe_r = min(0.22 * min_len, 0.08 * min_dim)
        out.append(EdgePort(
            selector=sel,
            edge_count=len(edges),
            min_edge_len=min_len,
            max_safe_r=float(max_safe_r),
        ))
    return out


def extract_all_ports(
    shape: cq.Shape | object,
    *,
    max_planar: int = 16,
    max_cylindrical: int = 16,
    max_oblique: int = 4,
) -> PortBundle:
    """Extract typed, physically verified geometric attachment ports from a single valid solid."""
    cq_shape, wrapped = _unwrap_solid(shape)
    solids = cq_shape.Solids()
    if len(solids) != 1:
        raise ValueError(f"Expected single solid for port extraction, got {len(solids)}")
    solid_wrapped = solids[0].wrapped
    env = _extract_envelope(solids[0], solid_wrapped)
    planar = _extract_planar_ports(solids[0], solid_wrapped, env, max_ports=max_planar)
    cylindrical = _extract_cylindrical_ports(solids[0], solid_wrapped, env, max_ports=max_cylindrical)
    oblique = synthesize_oblique_ports(planar, cylindrical, env, max_ports=max_oblique)
    edges = _extract_edge_ports(solids[0], env)
    return PortBundle(
        planar=planar,
        cylindrical=cylindrical,
        oblique=oblique,
        envelope=env,
        edges=edges,
    )
