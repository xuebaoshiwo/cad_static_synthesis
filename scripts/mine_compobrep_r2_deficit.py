"""Mine and unit-test the 6 Round-2 deficit-targeted CompoBRep typed modules.

- 3 Base Modules:
    b11_thin_flanged_sheet_bracket
    b12_multiaxis_poly_manifold_core
    b13_freeform_loft_sculpt_housing
- 3 Macro Port-Typed Feature Modules:
    f15_macro_oblique_faceted_cluster
    f16_macro_3d_swept_manifold_arm
    f17_macro_multiview_chamfer_sculpt

Outputs:
- compobrep/modules/bases/b11..b13*.py
- compobrep/modules/features/f15..f17*.py
- data/compobrep_r2_mining_report.json
- data/compobrep_r2_llm_log.jsonl
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import importlib.util
import json
from pathlib import Path
import random
import re
import statistics
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compobrep.compiler import DesignDAG, NameRegistry, StageBlock, compile_dag
from compobrep.descriptors import extract_brep_descriptors, extract_code_descriptors
from compobrep.llm_client import RelayLLMClient
from compobrep.ports import extract_all_ports
from compobrep.witness import (
    audit_decorations,
    differential_witness,
    exec_cadquery_isolated,
    normalize_dag_to_r100_and_round,
    test_parametric_editability,
)

SEEDS_PATH = ROOT / "data" / "leakfree_seeds.json"
DEFICIT_PATH = ROOT / "runs" / "r1_compobrep" / "deficit_report.json"
BASES_DIR = ROOT / "compobrep" / "modules" / "bases"
FEATURES_DIR = ROOT / "compobrep" / "modules" / "features"
FAILED_DIR = ROOT / "compobrep" / "modules" / "_failed_r2"
REPORT_PATH = ROOT / "data" / "compobrep_r2_mining_report.json"
LLM_LOG_PATH = ROOT / "data" / "compobrep_r2_llm_log.jsonl"


# ---------------------------------------------------------------------------
# Deficit-Driven Module Specifications (3 Bases + 3 Macro Features)
# ---------------------------------------------------------------------------

BASE_SPECS: list[dict[str, Any]] = [
    {
        "name": "b11_thin_flanged_sheet_bracket",
        "target_regimes": ["natural", "regime_a"],
        "hard_tiers": ["07_prismatic_3axis_mech"],
        "seed_indices": [4, 9, 43],
        "unit_check": "thin_bracket",
        "description": (
            "Thin-aspect industrial sheet/plate bracket, flanged mounting plate, slotted rail, or "
            "slender gusseted L/U/Z profile bracket whose normalized minimum bounding-box extent "
            "strictly satisfies `min(dx, dy, dz) / max(dx, dy, dz) in [0.04, 0.13]` on EVERY seed! "
            "CRITICAL ASPECT GEOMETRY: "
            "- Variant A (flat mounting plate / slotted rail): X span `L` in [130, 190], Y span `W` in [55, 115], "
            "  plate thickness `t` in [0.045, 0.105] * L. Any raised boss/rib/collar height MUST stay <= 0.025 * L "
            "  so total Z extent <= 0.13 * L. "
            "- Variant B (slender L/U/Z bracket profile): draw the L/U/Z profile on the XY plane (X span in [130, 190], "
            "  Y span in [60, 110]) and extrude along Z by `depth` in [0.05, 0.115] * max(X, Y), OR draw L/U/Z on XZ "
            "  and extrude along Y by thin `depth` <= 0.115 * max_span. Do NOT add tall perpendicular flanges that blow up min_ext! "
            "Include real mechanical detail: `slot2D` slots (linear/oblong mounting slots), `mirror` symmetric features/tabs, "
            "`cboreHole` or `cskHole` (and/or `rarray`/`polarArray` fastener holes), and explicit `fillet` and/or `chamfer` "
            "(using conservative radii like `0.25 * sheet_t` or `0.12 * tab_w` so edges never fail). "
            "Use `Workplane('XY')` (and optionally `XZ`/`YZ` for cross slots/cuts), keeping bottom at z=0. "
            "Aim for 25-65 faces across seeds and clean, realistic mechanical styling."
        ),
    },
    {
        "name": "b12_multiaxis_poly_manifold_core",
        "target_regimes": ["hard_tier", "natural"],
        "hard_tiers": [
            "01_oblique_multi_axis",
            "03_sweep_torus_manifold",
            "07_prismatic_3axis_mech",
        ],
        "seed_indices": [24, 25, 30, 31],
        "unit_check": "multiaxis_manifold",
        "description": (
            "Macro true-3D multi-axis industrial manifold core / faceted distribution hub designed to break "
            "Hard-80 directional entropy (`h_dir >= 2.05`, `n_dirs >= 12`, `oblique_area >= 0.16`, `faces >= 45`). "
            "KEY PHYSICS OF `h_dir`: directional entropy is computed over SURFACE AREA grouped by quantized normal/axis "
            "direction (`round(v*6)`). Therefore do NOT let a big flat XY base plate dominate surface area! "
            "Build balanced macro 3D area across MANY distinct tilted directions: "
            "1. Central faceted/octagonal or chamfered polyhedral core (e.g., 8- or 12-sided polygon/revolved chamfered hub "
            "   spanning height ~0.7..1.0 * width, seated with bottom at z=0). "
            "2. **3 to 6 macro angled branches/ports** (length `0.30..0.50 * core_d`, outer radius `0.16..0.26 * core_d`) "
            "   radiating at diverse azimuths (spread around 360°) AND diverse elevation tilt angles (`18°..55°`) using "
            "   `cq.Plane(origin=(...), xDir=(...), normal=(...))`. Give each branch a chamfered/hex/octagonal outer boss "
            "   or bolted end flange + deep central coaxial bore cut (`hole` or extruded circle cut). Overlap branch roots "
            "   deeply into the core using a derived expression (e.g. `root_in = 0.35 * core_r`, NEVER an independent ParamSpec!). "
            "3. A **macro curved multi-bend `sweep` pipe elbow/loop** (bend radius >= 2.1 * pipe_r to avoid self-intersection, "
            "   using line + tangentArcPoint/threePointArc on XZ or YZ plane) bridging out of the core with an end flange "
            "   so the part contains genuine `torus` / curved swept faces. "
            "4. Cross-axis ports/cuts using explicit `Workplane('XZ')` and `Workplane('YZ')` (so `n_ax >= 3`!) plus "
            "   explicit `chamfer` and/or `fillet` on safe outer edges. "
            "Keep bottom at z=0 (verify via core resting at z=0 and branches angled upward z >= 0). "
            "Every branch length, radius, flange size, bore radius, and non-zero coordinate MUST be scaled linearly "
            "(either a `linear` ParamSpec or a `dag.add_derived` expression of linear params). "
            "Unit vectors in `cq.Plane` stay as literals (rounded to 4dp, scale-invariant!). NEVER put raw floats for dimensions!"
        ),
    },
    {
        "name": "b13_freeform_loft_sculpt_housing",
        "target_regimes": ["hard_tier", "natural"],
        "hard_tiers": [
            "02_freeform_loft_spline",
            "05_shell_cavity_housing",
            "06_multiview_sculpt",
            "08_hybrid_rare_ops",
        ],
        "seed_indices": [28, 36, 39, 46],
        "unit_check": "freeform_loft_housing",
        "description": (
            "Macro true-3D sculpted/lofted/shelled industrial housing designed to break Hard-80 freeform & shell tiers "
            "(`h_dir >= 1.95`, `ff_faces >= 4`, `ff_edge >= 0.20`, `faces >= 45`). "
            "Build a balanced, robust, truly 3D organic-mechanical body: "
            "1. **Multi-station twisted/offset `loft`** across 3 to 4 Z-stations (bottom at z=0, total height ~0.65..1.1 * width) "
            "   combining varied closed sections: e.g., `spline` lobed/scalloped profile (8-12 smooth polar points with moderate "
            "   harmonic modulation 0.12..0.22 so it NEVER self-intersects!), `ellipse`, and rotated/scaled `polygon`/`rect`! "
            "   Using `spline` or `ellipse` stations in `.loft(ruled=False)` reliably generates smooth BSpline freeform faces "
            "   (`ff_faces >= 4`). Keep station twist/offset moderate (<= 22° and <= 0.18 * radius) to stay valid! "
            "2. **Macro orthogonal/angled `intersect` curved silhouette sculpting**: construct a wide curved/arched/spline "
            "   profile on `Workplane('XZ')` or `Workplane('YZ')` and intersect (`body = body.intersect(sculpt_cutter)`) "
            "   removing 10-30% volume cleanly without disconnecting the solid! "
            "3. **Hollow cavity**: include a clean `.shell(-wall_t)` on a simple rounded housing base stage (opening `>Z`) "
            "   OR loft outer + cut scaled inner loft for cavity with ribs! Actually, if you shell a rounded base block "
            "   BEFORE unioning the sculpted lofted shroud/ribs (or shell cleanly), you trigger BOTH the `'shell'` rare op "
            "   AND tier `05_shell_cavity_housing` reliably! "
            "4. Add radial/mirrored stiffening ribs or `offset2D` / `twistExtrude` mounting pads + cross-axis holes (`XZ`/`YZ`) "
            "   + explicit safe `fillet` and/or `chamfer`. "
            "Make sure `h_dir >= 1.95` (keep height comparable to width/depth, add angled ribs/bosses or curved loft tapering "
            "so normals spread across many orientations!). Bottom at z=0. Zero dead overrun params!"
        ),
    },
]

FEATURE_SPECS: list[dict[str, Any]] = [
    {
        "name": "f15_macro_oblique_faceted_cluster",
        "port_types": ["envelope", "planar", "cylindrical"],
        "hard_tiers": [
            "01_oblique_multi_axis",
            "04_revolve_spoked_hub",
            "07_prismatic_3axis_mech",
        ],
        "op_tags": ["Plane", "union", "chamfer", "mirror", "cboreHole"],
        "seed_indices": [24, 25, 26],
        "unit_check": "macro_oblique",
        "description": (
            "Add a **MACRO-SCALE** (`0.22..0.42 * max_dim`, NOT tiny warts!) polar or bilateral cluster of "
            "**3 to 6 angled chamfered bosses, tilted lug arms, or faceted oblique shoulders** radiating from the "
            "existing solid around its envelope center `(cx, cy, cz)`. "
            "CRITICAL FOR `h_dir >= 2.25` and `oblique_area >= 0.16`: "
            "- Make each arm/shoulder genuinely substantial: length `0.24..0.42 * env.max_dim`, cross-section "
            "  width/radius `0.11..0.19 * env.max_dim`. "
            "- Orient each arm at a distinct azimuth (evenly spaced around 360° or mirrored bilateral pairs using `mirror`) "
            "  AND distinct elevation tilt angle (`20°..55°` from Z or horizontal!) using `cq.Plane(origin=(...), xDir=(...), normal=(...))`. "
            "- Use faceted octagonal/chamfered or hex/trapezoidal cross-sections (e.g. `polygon(6, ...)` or chamfered rect) "
            "  so they create high `n_dirs` (10+ new unique quantized normal directions!) AND high `oblique_area`! "
            "- Root each arm deeply inside the parent body using a derived expression (`root_in = 0.28 * arm_len`, "
            "  NEVER an independent ParamSpec!) so single-solid union succeeds across ALL bases "
            "  (plate_block, stepped_revolved_hub, uchannel_oblique). "
            "- Drill a clean blind `cboreHole` or `cskHole` or `hole` at the distal end face of each arm (depth derived from `arm_len`), "
            "  and bevel via tapered extrude (`taper=angle`) or safe `chamfer`/`fillet` on the distal end edges. "
            "- Ensure bottom stays >= `env.zmin` (tilt pointing upward `nz > 0` so datum at z=0 is preserved!). "
            "- Register `cx, cy, cz` (if non-zero), arm length, width/dia, hole dia, etc. as `linear` ParamSpecs, "
            "  and derive root_in/cut depths via `dag.add_derived`!"
        ),
    },
    {
        "name": "f16_macro_3d_swept_manifold_arm",
        "port_types": ["planar", "cylindrical", "oblique"],
        "hard_tiers": [
            "03_sweep_torus_manifold",
            "02_freeform_loft_spline",
            "04_revolve_spoked_hub",
        ],
        "op_tags": ["sweep", "loft", "Plane", "polarArray", "union"],
        "seed_indices": [30, 31, 32],
        "unit_check": "macro_sweep",
        "description": (
            "Add a **MACRO-SCALE** (`0.25..0.48 * max_dim`) 3D swept tubular manifold arm/arch OR multi-section tilted "
            "lofted flared nozzle shroud anchored on a compatible port (planar, cylindrical, or oblique): "
            "- Mode A (75% prob): **Multi-bend 3D `sweep` tubular manifold arm/arch** starting inside the parent "
            "  body along the port normal/axis (`root_in = 0.30 * pipe_r` derived!), sweeping smoothly through TWO curved bends "
            "  (line -> `threePointArc` / `tangentArcPoint` -> line -> `threePointArc` / `spline` -> line) in a local `cq.Plane` "
            "  with bend radius `>= 2.1 * pipe_r` (ZERO self-intersection!) and total arm reach `0.28..0.46 * env.max_dim` "
            "  and outer radius `0.07..0.12 * env.max_dim`. This yields `>= 4` torus/freeform faces! Add a bolted end flange "
            "  collar at the distal end with a `polarArray` of 4-6 shallow blind bolt holes + central recessed bore cut. "
            "- Mode B (25% prob): **Multi-section tilted `loft` flared nozzle shroud** across 3 offset stations (using mixed "
            "  `circle` / `ellipse` / rounded `spline` cross-sections, reach `0.26..0.44 * env.max_dim`) with a bolted end flange "
            "  and recessed coaxial bore cut. "
            "CRITICAL DATUM SAFETY: route the sweep/loft upward or sideways so its minimum Z stays >= `env.zmin`! "
            "(If anchored on a `-Z` face, skip that face and pick `+Z`, `+X`, `-X`, `+Y`, `-Y`, or oblique upward face.) "
            "For `CylindricalPort`, choose the upper/side direction so the arm exits outward cleanly. "
            "Ensure ALL linear dimensions and non-zero port origin coords are `linear` ParamSpecs, and derive root_in/depths "
            "with `dag.add_derived`!"
        ),
    },
    {
        "name": "f17_macro_multiview_chamfer_sculpt",
        "port_types": ["envelope"],
        "hard_tiers": [
            "06_multiview_sculpt",
            "07_prismatic_3axis_mech",
            "08_hybrid_rare_ops",
        ],
        "op_tags": ["intersect", "mirror", "ellipse", "offset2D", "chamfer", "fillet"],
        "seed_indices": [39, 40, 45],
        "unit_check": "macro_sculpt",
        "description": (
            "Perform a **MACRO-SCALE** multi-view silhouette sculpt + rare-op/mirror detail pass using `ports.envelope` "
            "to close deficits on `intersect`, `mirror`, `chamfer`, `fillet`, `ellipse`, `offset2D`, and Hard-80 tiers `06/07/08`! "
            "Steps (compose cleanly in stages on `body = dag.final_var`): "
            "1. **Macro cross-plane `intersect` silhouette sculpt**: build a wide enclosing cutter on `Workplane('XZ')` or "
            "   `Workplane('YZ')` whose cross-section combines angled chamfers AND a smooth curved top/side `threePointArc` "
            "   or `spline` profile spanning slightly wider/taller than the envelope (derived span = `1.18 * env_span`!), "
            "   and run `body = body.intersect(cutter)`. Design the silhouette to cleanly trim **15-32% of volume** "
            "   (never collapsing or splitting the solid!) — especially trimming sharp upper outer corners at 30-45° angles "
            "   and crowning the top with a curved arch so BOTH `oblique_area` and `ff_edge` jump! "
            "   Make sure the bottom flat segment sits slightly below `zmin` (derived!) so datum `z=0` stays intact! "
            "2. **Mirrored macro side pads/ears or angled chamfered relief ribs** using explicit `.mirror(...)` AND/OR "
            "   bilateral `+X/-X` (`+Y/-Y`) `union` of an `ellipse` or `offset2D` contoured pad (anchored deeply inside "
            "   the body via derived root_in, `zmin` safe, length/height `0.20..0.35 * max_dim`). "
            "3. **Explicit safe `chamfer` or `fillet`** using a conservative selector (if `ports.edges` has a safe selector "
            "   with `max_safe_r >= 1.5`, pick `min(0.42 * max_safe_r, 0.03 * max_dim)` and apply `.fillet(...)` or `.chamfer(...)` "
            "   on the newly added pad or safe outer edges). Keep bottom flat at `zmin`! "
            "Zero independent overrun/clearance ParamSpecs — derive all spans/depths via `dag.add_derived`!"
        ),
    },
]


# ---------------------------------------------------------------------------
# Dead Overrun / Clearance Independent Param Audit
# ---------------------------------------------------------------------------

_FORBIDDEN_INDEP_PARAM_RE = re.compile(
    r"(overrun|clearance|margin|overlap|embed|thru_pad|cut_ext|cut_over|pad_cut|eps|slop|overshoot)",
    re.IGNORECASE,
)


def _audit_no_dead_overrun_params(dag: DesignDAG) -> list[str]:
    issues: list[str] = []
    for p in dag.params:
        if p.kind == "linear" and _FORBIDDEN_INDEP_PARAM_RE.search(p.name):
            issues.append(f"forbidden_indep_overrun_param:{p.name}")
    return issues


# ---------------------------------------------------------------------------
# Fixed Test Bases for Feature Module Verification
# ---------------------------------------------------------------------------

def _make_test_bases() -> list[dict[str, Any]]:
    bases_raw: list[tuple[str, DesignDAG]] = []

    d1 = DesignDAG(regime="test", family_tag="test_plate_block")
    d1.add_param("plate_w", 100.0, "linear")
    d1.add_param("plate_d", 70.0, "linear")
    d1.add_param("plate_h", 24.0, "linear")
    d1.stages.append(StageBlock(
        "base",
        ["extrude", "rect"],
        ["body = cq.Workplane('XY').rect(plate_w, plate_d).extrude(plate_h)"],
        "body",
    ))
    d1.final_var = "body"
    bases_raw.append(("plate_block", d1))

    d2 = DesignDAG(regime="test", family_tag="test_stepped_hub")
    d2.add_param("flange_r", 52.0, "linear")
    d2.add_param("hub_r", 32.0, "linear")
    d2.add_param("bore_r", 14.0, "linear")
    d2.add_param("flange_h", 16.0, "linear")
    d2.add_param("hub_h", 28.0, "linear")
    d2.stages.append(StageBlock(
        "base",
        ["revolve", "polyline"],
        [
            "rev_pts = [(bore_r, 0), (flange_r, 0), (flange_r, flange_h), "
            "(hub_r, flange_h), (hub_r, flange_h + hub_h), (bore_r, flange_h + hub_h)]",
            "body = cq.Workplane('XZ').polyline(rev_pts).close().revolve(360, (0, 0, 0), (0, 1, 0))",
        ],
        "body",
    ))
    d2.final_var = "body"
    bases_raw.append(("stepped_revolved_hub", d2))

    d3 = DesignDAG(regime="test", family_tag="test_uchannel_oblique")
    d3.add_param("ch_w", 100.0, "linear")
    d3.add_param("ch_d", 64.0, "linear")
    d3.add_param("ch_h", 38.0, "linear")
    d3.add_param("wall_t", 14.0, "linear")
    d3.add_param("cut_x", 22.0, "linear")
    d3.stages.append(StageBlock(
        "base",
        ["extrude", "cut", "polyline"],
        [
            "u_pts = [(-ch_w / 2, -ch_d / 2), (ch_w / 2, -ch_d / 2), (ch_w / 2, ch_d / 2), "
            "(-ch_w / 2, ch_d / 2)]",
            "body = cq.Workplane('XY').polyline(u_pts).close().extrude(ch_h)",
            "ob_cut = cq.Workplane('XZ').polyline([(cut_x, ch_h + 2), (ch_w / 2 + 4, ch_h + 2), "
            "(ch_w / 2 + 4, ch_h * 0.35)]).close().extrude(ch_d + 10, both=True)",
            "body = body.cut(ob_cut)",
            "body = body.faces('>Z').workplane().rect(ch_w * 0.42, ch_d - 2 * wall_t).cutBlind(-ch_h * 0.32)",
        ],
        "body",
    ))
    d3.final_var = "body"
    bases_raw.append(("uchannel_oblique", d3))

    built: list[dict[str, Any]] = []
    for name, dag in bases_raw:
        code = compile_dag(dag, strip_comments=True)
        res = exec_cadquery_isolated(code, timeout=20.0, keep_shape=True)
        if not res.valid or res.shape is None:
            raise RuntimeError(f"Test base {name} failed to build: {res.error}")
        ports = extract_all_ports(res.shape)
        geo = extract_brep_descriptors(res.shape) or {}
        built.append({"name": name, "dag": dag, "code": code, "res": res, "ports": ports, "geo": geo})
        print(
            f"[test_base] {name}: faces={res.faces}, h_dir={geo.get('h_dir', 0):.3f}, "
            f"obl={geo.get('oblique_area', 0):.3f}, torus={geo.get('torus_faces', 0)}, "
            f"ff={geo.get('ff_faces', 0)}, planar={len(ports.planar)}, cyl={len(ports.cylindrical)}, "
            f"oblique={len(ports.oblique)}, edges={len(ports.edges)}",
            flush=True,
        )
    return built


# ---------------------------------------------------------------------------
# API Reference & Prompt Templates
# ---------------------------------------------------------------------------

API_REF = """
## Exact CompoBRep API Reference (DO NOT hallucinate names)

From `compobrep.compiler`:
- `ParamSpec(name: str, value: float | int, kind: str = "linear", precision: int = 2)`
  - `kind` MUST be one of: `"linear"` | `"angle"` | `"count"` | `"ratio"`
- `DerivedSpec(name: str, expr: str)`
- `HelperDef(name: str, source: str)` (must NOT be named `build_part`)
- `StageBlock(stage_id: str, op_tags: list[str], stmts: list[str], out_var: str)`
- `DesignDAG(regime: str, family_tag: str, params=[], derived=[], helpers=[], stages=[], imports=set(), final_var="body")`
  - `dag.add_param(name, value, kind="linear", precision=2) -> str`
  - `dag.add_derived(name, expr) -> str`
  - `dag.add_helper(HelperDef(name, source))`
  - `dag.imports.add("import math")` (if using `math.*`; compiler also auto-adds `import math`)
- `NameRegistry`:
  - `reg.claim(preferred: str) -> str` (collision-free identifier)
  - `reg.fresh(prefix: str = "v") -> str`

From `compobrep.ports`:
- `PortBundle`: `.planar: list[PlanarPort]`, `.cylindrical: list[CylindricalPort]`, `.oblique: list[ObliquePort]`, `.envelope: EnvelopePort | None`, `.edges: list[EdgePort]`
- `PlanarPort`: `.port_id, .origin (x,y,z), .x_dir, .y_dir, .normal, .safe_u, .safe_v, .mat_depth, .area, .is_oblique, .cardinal_label`
- `CylindricalPort`: `.port_id, .origin (x,y,z), .axis, .x_dir, .radius, .axial_min, .axial_max, .axial_len, .is_outer, .area`
- `ObliquePort`: `.port_id, .origin (x,y,z), .x_dir, .y_dir, .normal, .safe_u, .safe_v, .mat_depth, .source_kind, .tilt_deg, .embed_depth`
- `EnvelopePort`: `.xmin, .xmax, .ymin, .ymax, .zmin, .zmax, .dx, .dy, .dz, .cx, .cy, .cz, .max_dim, .vol, .area`
- `EdgePort`: `.selector (str), .edge_count (int), .min_edge_len (float), .max_safe_r (float)`

## CRITICAL ROUND-2 STRICT RULES
1. **SCALING INVARIANCE (`r100`)**:
   During normalization, EVERY `ParamSpec` with `kind="linear"` is multiplied by scale factor `s` (e.g. 0.5x to 2.5x).
   - NEVER bake raw Python float literals for lengths/radii/thicknesses/non-zero coordinates into `stmts`!
   - Interpolate registered parameter names (`{param_name}`) or derived names (`{derived_name}`).
   - Unit direction vectors (`xDir`, `normal`, `axis`) and dimensionless ratios (`0.5`, `0.25`, `1`, `-1`, `0`) stay as literals (unit vectors rounded to 4dp).
2. **NO DEAD OVERRUN / CLEARANCE INDEPENDENT PARAMS (STRICTLY ENFORCED)**:
   ANY boolean cut overrun, clearance, overlap, embed depth, margin, overshoot, or pad thickness MUST be computed as a
   **derived expression** via `dag.add_derived(name, f"0.18 * {wall_t}")` (or inline expression like `0.25 * {arm_len}`),
   **NEVER** registered via `dag.add_param(..., kind="linear")`! Also do NOT name any `linear` ParamSpec with words like
   `overrun`, `clearance`, `margin`, `overlap`, `embed`, `thru_pad`, `cut_ext`, `cut_over`, `pad_cut`, `eps`, `slop`, `overshoot`.
3. **CODE HYGIENE**:
   In emitted CadQuery `stmts` and `HelperDef.source`: NO `.sketch()`, NO `def build_part()`, NO `# comments`, NO docstrings,
   NO `print()`, NO `OCP.` imports, NO `try:`/`except:` blocks!
4. **DATUM**:
   For Base modules, bottom bounding box `zmin` MUST be `0.0` (tolerance `<= 0.02`), and part must be centered near XY origin
   (so `r100` normalization gives `datum_origin_gap <= 0.02`). Note: in CQ `Workplane('XZ')`, local Y maps to world Z!
   For Feature modules, do NOT push `zmin` below the parent solid's `zmin` unless strictly intended, and NEVER mutate `dag` or `reg` when returning `False`.
5. **MACRO SCALE (for Hard-80 modules b12, b13, f15, f16, f17)**:
   Every added feature/branch/arm MUST be macro-scale (`0.22..0.48 * max_dim`), NEVER tiny decorative warts!
   Keep code clean, readable, and deterministic given `rng`.
6. Output ONLY a single fenced Python code block (```python ... ```) containing the complete module file.
""".strip()


def _truncate_seed(code: str, max_chars: int = 1200) -> str:
    code = code.strip()
    if len(code) <= max_chars:
        return code
    return code[:max_chars] + "\n# ... (truncated)"


def _build_base_messages(spec: dict[str, Any], seeds: list[dict[str, Any]]) -> tuple[str, str]:
    seed_texts = []
    for idx in spec["seed_indices"]:
        s = seeds[idx]
        seed_texts.append(
            f"### Seed Idiom ({s['family']}, tier={s['target_tier']})\n```python\n{_truncate_seed(s['code'], 1100)}\n```"
        )
    seeds_block = "\n\n".join(seed_texts)
    meta_json = json.dumps({
        "name": spec["name"],
        "role": "base",
        "target_regimes": spec["target_regimes"],
        "hard_tiers": spec["hard_tiers"],
    })
    system = (
        "You are a senior CadQuery CAD library engineer writing rock-solid, parametric, "
        "scale-invariant, macro-3D Python generator modules for CompoBRep Round 2. Return ONLY a single ```python``` block."
    )
    user = f"""Write the CompoBRep Round-2 **Base Module** `{spec['name']}`.

MODULE_META = {meta_json}

## Geometric Family Goal
{spec['description']}

## Required Module Interface
```python
from __future__ import annotations
import math
import random
from compobrep.compiler import DesignDAG, DerivedSpec, HelperDef, NameRegistry, ParamSpec, StageBlock

MODULE_META = {meta_json}

def build_base(rng: random.Random, reg: NameRegistry) -> DesignDAG:
    ...
```

## Reference Leak-Free Seed Idioms (for style/API inspiration only)
{seeds_block}

{API_REF}
"""
    return system, user


def _build_feature_messages(spec: dict[str, Any], seeds: list[dict[str, Any]]) -> tuple[str, str]:
    seed_texts = []
    for idx in spec["seed_indices"]:
        s = seeds[idx]
        seed_texts.append(
            f"### Seed Idiom ({s['family']}, tier={s['target_tier']})\n```python\n{_truncate_seed(s['code'], 1100)}\n```"
        )
    seeds_block = "\n\n".join(seed_texts)
    meta_json = json.dumps({
        "name": spec["name"],
        "role": "feature",
        "port_types": spec["port_types"],
        "hard_tiers": spec["hard_tiers"],
        "op_tags": spec["op_tags"],
    })
    system = (
        "You are a senior CadQuery CAD library engineer writing rock-solid, port-typed, parametric, "
        "scale-invariant, macro-3D feature attachment modules for CompoBRep Round 2. Return ONLY a single ```python``` block."
    )
    user = f"""Write the CompoBRep Round-2 **Port-Typed Feature Module** `{spec['name']}`.

MODULE_META = {meta_json}

## Geometric Feature Goal
{spec['description']}

## Required Module Interface
```python
from __future__ import annotations
import math
import random
from compobrep.compiler import DesignDAG, DerivedSpec, HelperDef, NameRegistry, ParamSpec, StageBlock
from compobrep.ports import PortBundle

MODULE_META = {meta_json}

def apply_feature(dag: DesignDAG, ports: PortBundle, rng: random.Random, reg: NameRegistry) -> bool:
    ...
```

## Important Feature Contract
1. Inspect `ports` FIRST before mutating `dag` or `reg`! If no compatible port exists, return `False` without mutating `dag` or `reg`.
2. Append 1 or more `StageBlock`s reading from `dag.final_var` (e.g. `body`) and updating `dag.final_var`.
3. Every added stage MUST visibly modify the solid so `differential_witness` passes (single connected valid solid, meaningful delta in volume/area/faces).
4. Must work cleanly across diverse bases: flat rectangular plate (`100x70x24`), stepped revolved hub (`r=52, h=44`), and U-channel with oblique face (`100x64x38`).
5. Anchor coordinates from `ports.envelope` or selected port using `linear` ParamSpecs (for non-zero coords!). Do NOT hardcode numeric coordinates!

## Reference Leak-Free Seed Idioms (for style/API inspiration only)
{seeds_block}

{API_REF}
"""
    return system, user


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        for b in blocks:
            if "def build_base" in b or "def apply_feature" in b:
                return b.strip() + "\n"
        return max(blocks, key=len).strip() + "\n"
    return text.strip() + "\n"


def _check_emitted_hygiene(code: str) -> list[str]:
    issues: list[str] = []
    if ".sketch(" in code:
        issues.append("forbidden_.sketch()")
    if re.search(r"\bOCP\.", code):
        issues.append("forbidden_OCP_import")
    if re.search(r"\bprint\s*\(", code):
        issues.append("forbidden_print()")
    if re.search(r"\bdef\s+build_part\b", code):
        issues.append("forbidden_build_part")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax_error_emitted:{exc.msg}@L{exc.lineno}"]
    for node in ast.walk(tree):
        if isinstance(node, (ast.Try, ast.ExceptHandler)):
            issues.append("forbidden_try_except_in_emitted_code")
            break
    return issues


def _load_temp_module(source: str, mod_name: str):
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(source)
        tmp_path = Path(tf.name)
    try:
        spec = importlib.util.spec_from_file_location(mod_name, tmp_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not create spec for {mod_name}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        tmp_path.unlink(missing_ok=True)


def _dag_fingerprint(dag: DesignDAG) -> tuple:
    return (
        tuple((p.name, p.value, p.kind) for p in dag.params),
        tuple((d.name, d.expr) for d in dag.derived),
        tuple((h.name, h.source) for h in dag.helpers),
        tuple((s.stage_id, tuple(s.stmts), s.out_var) for s in dag.stages),
        tuple(sorted(dag.imports)),
        dag.final_var,
    )


# ---------------------------------------------------------------------------
# Strict Round-2 Unit Test Runners (with Macro Geometry Checks)
# ---------------------------------------------------------------------------

def _test_base_module(source: str, spec: dict[str, Any]) -> dict[str, Any]:
    mod_name = spec["name"]
    unit_check = spec["unit_check"]
    try:
        ast.parse(source)
    except SyntaxError as exc:
        return {"accepted": False, "n_pass": 0, "n_total": 5, "error": f"module_syntax_error:{exc.msg}@L{exc.lineno}", "trials": []}
    try:
        mod = _load_temp_module(source, f"_cand_r2_base_{mod_name}")
    except Exception as exc:
        return {"accepted": False, "n_pass": 0, "n_total": 5, "error": f"module_import_error:{type(exc).__name__}:{exc}", "trials": []}

    meta = getattr(mod, "MODULE_META", None)
    fn = getattr(mod, "build_base", None)
    if not isinstance(meta, dict) or not callable(fn):
        return {"accepted": False, "n_pass": 0, "n_total": 5, "error": "missing_MODULE_META_or_build_base", "trials": []}

    trials: list[dict[str, Any]] = []
    n_pass = 0
    sample_code = ""
    sample_edit = None
    passing_geos: list[dict[str, Any]] = []
    dead_param_issues_all: list[str] = []

    for seed in range(5):
        t: dict[str, Any] = {"seed": seed, "ok": False}
        try:
            rng = random.Random(100 + seed)
            reg = NameRegistry()
            dag = fn(rng, reg)
            if not isinstance(dag, DesignDAG):
                t["error"] = f"wrong_return_type:{type(dag).__name__}"
                trials.append(t)
                continue
            if dag.final_var != "body":
                t["error"] = f"final_var_must_be_body_got_{dag.final_var}"
                trials.append(t)
                continue
            dp_issues = _audit_no_dead_overrun_params(dag)
            if dp_issues:
                dead_param_issues_all.extend(dp_issues)
                t["error"] = "dead_overrun_param:" + ",".join(dp_issues)
                trials.append(t)
                continue
            raw_code = compile_dag(dag, strip_comments=True)
            hygiene = _check_emitted_hygiene(raw_code)
            if hygiene:
                t["error"] = "hygiene:" + ",".join(hygiene)
                trials.append(t)
                continue
            deco = audit_decorations(raw_code)
            t["deco"] = deco
            raw_res = exec_cadquery_isolated(raw_code, timeout=25.0, keep_shape=False)
            if not raw_res.valid:
                t["error"] = f"raw_exec:{raw_res.error}"
                trials.append(t)
                continue
            norm_code, norm_res, norm_rep = normalize_dag_to_r100_and_round(
                dag, compile_dag, target_radius=100.0, timeout=25.0
            )
            t["faces"] = int(norm_res.faces) if norm_res.valid else int(raw_res.faces)
            t["r100_rel_err"] = round(float(norm_rep.get("r100_rel_err", 999.0)), 5) if "r100_rel_err" in norm_rep else None
            t["datum_gap"] = round(float(norm_rep.get("datum_origin_gap", 999.0)), 5) if "datum_origin_gap" in norm_rep else None
            t["scale_vol_err"] = round(float(norm_rep.get("scale_vol_err", 999.0)), 5) if "scale_vol_err" in norm_rep else None
            t["norm_ok"] = bool(norm_rep.get("ok"))

            geo = extract_brep_descriptors(norm_res.shape) if (norm_res.valid and norm_res.shape is not None) else None
            if geo:
                t["min_ext"] = round(float(geo["min_ext"]), 4)
                t["h_dir"] = round(float(geo["h_dir"]), 4)
                t["dom_axis"] = round(float(geo["dom_axis"]), 4)
                t["n_dirs"] = int(geo["n_dirs"])
                t["oblique_area"] = round(float(geo["oblique_area"]), 4)
                t["ff_faces"] = int(geo["ff_faces"])
                t["ff_edge"] = round(float(geo["ff_edge"]), 4)
                t["torus_faces"] = int(geo["torus_faces"])
                t["n_stypes"] = int(geo["n_stypes"])
            else:
                t["min_ext"] = None

            cd = extract_code_descriptors(norm_code)
            t["stx"] = int(cd["syntax_tokens"])
            t["n_ax"] = int(cd["n_ax"])
            t["ops"] = sorted(cd["ops"].keys())

            ok_valid = bool(norm_res.valid and norm_res.solids == 1 and geo is not None)
            ok_r100 = (t["r100_rel_err"] is not None and t["r100_rel_err"] < 0.015)
            ok_datum = (t["datum_gap"] is not None and t["datum_gap"] <= 0.02)
            ok_deco = (deco == "no_evidence")
            if ok_valid and ok_r100 and ok_datum and ok_deco:
                t["ok"] = True
                n_pass += 1
                passing_geos.append(geo)
                if not sample_code:
                    sample_code = norm_code
                    lin_names = [p.name for p in dag.params if p.kind == "linear"]
                    sample_edit = test_parametric_editability(norm_code, lin_names, n_probes=3, timeout=15.0)
            else:
                reasons = []
                if not ok_valid:
                    reasons.append(f"norm_exec:{norm_rep.get('error') or norm_res.error}")
                if not ok_r100:
                    reasons.append(f"r100_err={t['r100_rel_err']}")
                if not ok_datum:
                    reasons.append(f"datum_gap={t['datum_gap']}")
                if not ok_deco:
                    reasons.append(f"deco={deco}")
                t["error"] = ";".join(reasons)
        except Exception as exc:
            t["error"] = f"exception:{type(exc).__name__}:{str(exc)[:240]}"
        trials.append(t)

    macro_ok = False
    macro_diag: dict[str, Any] = {}
    if passing_geos:
        med_h = float(statistics.median(g["h_dir"] for g in passing_geos))
        med_faces = float(statistics.median(g["faces"] for g in passing_geos))
        med_obl = float(statistics.median(g["oblique_area"] for g in passing_geos))
        med_ff = float(statistics.median(g["ff_faces"] for g in passing_geos))
        med_torus = float(statistics.median(g["torus_faces"] for g in passing_geos))
        med_min_ext = float(statistics.median(g["min_ext"] for g in passing_geos))
        thin_cnt = sum(1 for g in passing_geos if g["min_ext"] < 0.15)
        macro_diag = {
            "med_min_ext": round(med_min_ext, 4),
            "thin_count": thin_cnt,
            "med_h_dir": round(med_h, 4),
            "med_faces": round(med_faces, 1),
            "med_oblique_area": round(med_obl, 4),
            "med_ff_faces": round(med_ff, 1),
            "med_torus_faces": round(med_torus, 1),
        }
        if unit_check == "thin_bracket":
            macro_ok = thin_cnt >= 4
            if not macro_ok:
                macro_diag["fail"] = f"thin_count={thin_cnt}/5 < 4 (med_min_ext={med_min_ext:.3f}, need <0.15)"
        elif unit_check == "multiaxis_manifold":
            macro_ok = (med_h >= 2.05 and med_faces >= 45)
            if not macro_ok:
                macro_diag["fail"] = f"need med_h_dir>=2.05 & med_faces>=45 (got h={med_h:.3f}, faces={med_faces:.1f})"
        elif unit_check == "freeform_loft_housing":
            macro_ok = (med_h >= 1.95 and med_ff >= 4 and med_faces >= 45)
            if not macro_ok:
                macro_diag["fail"] = (
                    f"need med_h_dir>=1.95 & med_ff_faces>=4 & med_faces>=45 "
                    f"(got h={med_h:.3f}, ff={med_ff:.1f}, faces={med_faces:.1f})"
                )
        else:
            macro_ok = True

    accepted = (n_pass >= 4) and macro_ok and (not dead_param_issues_all)
    return {
        "accepted": accepted,
        "n_pass": n_pass,
        "n_total": 5,
        "macro_ok": macro_ok,
        "macro_diag": macro_diag,
        "dead_param_issues": sorted(set(dead_param_issues_all)),
        "trials": trials,
        "sample_editability": (
            {
                "ok": sample_edit.get("ok"),
                "dead_param_rate": sample_edit.get("dead_param_rate"),
                "active_edit_rate": sample_edit.get("active_edit_rate"),
            }
            if isinstance(sample_edit, dict)
            else None
        ),
        "sample_code_snippet": sample_code[:600] if sample_code else "",
    }


def _test_feature_module(source: str, spec: dict[str, Any], test_bases: list[dict[str, Any]]) -> dict[str, Any]:
    mod_name = spec["name"]
    unit_check = spec["unit_check"]
    try:
        ast.parse(source)
    except SyntaxError as exc:
        return {"accepted": False, "n_pass": 0, "n_total": 6, "error": f"module_syntax_error:{exc.msg}@L{exc.lineno}", "trials": []}
    try:
        mod = _load_temp_module(source, f"_cand_r2_feat_{mod_name}")
    except Exception as exc:
        return {"accepted": False, "n_pass": 0, "n_total": 6, "error": f"module_import_error:{type(exc).__name__}:{exc}", "trials": []}

    meta = getattr(mod, "MODULE_META", None)
    fn = getattr(mod, "apply_feature", None)
    if not isinstance(meta, dict) or not callable(fn):
        return {"accepted": False, "n_pass": 0, "n_total": 6, "error": "missing_MODULE_META_or_apply_feature", "trials": []}

    trials: list[dict[str, Any]] = []
    n_pass = 0
    mutated_on_false = False
    sample_code = ""
    passing_stats: list[dict[str, Any]] = []
    dead_param_issues_all: list[str] = []

    for tb in test_bases:
        base_geo = tb["geo"]
        for seed in (0, 1):
            t: dict[str, Any] = {"base": tb["name"], "seed": seed, "ok": False, "applied": False}
            try:
                trial_dag = tb["dag"].clone()
                fp_before = _dag_fingerprint(trial_dag)
                used_init = (
                    {p.name for p in trial_dag.params}
                    | {d.name for d in trial_dag.derived}
                    | {h.name for h in trial_dag.helpers}
                    | {trial_dag.final_var}
                )
                reg = NameRegistry(initial=used_init)
                rng = random.Random(200 + seed * 17 + len(tb["name"]))
                applied = bool(fn(trial_dag, tb["ports"], rng, reg))
                t["applied"] = applied
                if not applied:
                    if _dag_fingerprint(trial_dag) != fp_before:
                        mutated_on_false = True
                        t["error"] = "mutated_dag_when_returning_False"
                    else:
                        t["error"] = "returned_False_no_compatible_port"
                    trials.append(t)
                    continue

                dp_issues = _audit_no_dead_overrun_params(trial_dag)
                if dp_issues:
                    dead_param_issues_all.extend(dp_issues)
                    t["error"] = "dead_overrun_param:" + ",".join(dp_issues)
                    trials.append(t)
                    continue

                raw_code = compile_dag(trial_dag, strip_comments=True)
                hygiene = _check_emitted_hygiene(raw_code)
                if hygiene:
                    t["error"] = "hygiene:" + ",".join(hygiene)
                    trials.append(t)
                    continue
                deco = audit_decorations(raw_code)
                t["deco"] = deco
                feat_res = exec_cadquery_isolated(raw_code, timeout=25.0, keep_shape=False)
                if not feat_res.valid:
                    t["error"] = f"feat_exec:{feat_res.error}"
                    trials.append(t)
                    continue
                w_ok, w_reason = differential_witness(tb["res"], feat_res)
                t["witness"] = w_reason
                if not w_ok:
                    t["error"] = f"witness_fail:{w_reason}"
                    trials.append(t)
                    continue
                norm_code, norm_res, norm_rep = normalize_dag_to_r100_and_round(
                    trial_dag, compile_dag, target_radius=100.0, timeout=25.0
                )
                t["faces"] = int(norm_res.faces) if norm_res.valid else int(feat_res.faces)
                t["dfaces"] = int(feat_res.faces - tb["res"].faces)
                t["r100_rel_err"] = round(float(norm_rep.get("r100_rel_err", 999.0)), 5) if "r100_rel_err" in norm_rep else None
                t["scale_vol_err"] = round(float(norm_rep.get("scale_vol_err", 999.0)), 5) if "scale_vol_err" in norm_rep else None
                t["norm_ok"] = bool(norm_rep.get("ok"))

                geo = extract_brep_descriptors(norm_res.shape) if (norm_res.valid and norm_res.shape is not None) else None
                if geo:
                    dh = float(geo["h_dir"] - base_geo.get("h_dir", 0.0))
                    dtor = int(geo["torus_faces"] - base_geo.get("torus_faces", 0))
                    dff = int(geo["ff_faces"] - base_geo.get("ff_faces", 0))
                    t["h_dir"] = round(float(geo["h_dir"]), 4)
                    t["delta_h_dir"] = round(dh, 4)
                    t["oblique_area"] = round(float(geo["oblique_area"]), 4)
                    t["n_dirs"] = int(geo["n_dirs"])
                    t["torus_faces"] = int(geo["torus_faces"])
                    t["ff_faces"] = int(geo["ff_faces"])
                    t["delta_torus_or_ff"] = dtor + dff

                ok_valid = bool(norm_res.valid and norm_res.solids == 1 and geo is not None)
                ok_r100 = (t["r100_rel_err"] is not None and t["r100_rel_err"] < 0.015)
                ok_deco = (deco == "no_evidence")
                if ok_valid and ok_r100 and ok_deco:
                    t["ok"] = True
                    n_pass += 1
                    passing_stats.append(t)
                    if not sample_code:
                        sample_code = norm_code
                else:
                    reasons = []
                    if not ok_valid:
                        reasons.append(f"norm_exec:{norm_rep.get('error') or norm_res.error}")
                    if not ok_r100:
                        reasons.append(f"r100_err={t['r100_rel_err']}")
                    if not ok_deco:
                        reasons.append(f"deco={deco}")
                    t["error"] = ";".join(reasons)
            except Exception as exc:
                t["error"] = f"exception:{type(exc).__name__}:{str(exc)[:240]}"
            trials.append(t)

    macro_ok = False
    macro_diag: dict[str, Any] = {}
    if passing_stats:
        h_boost_cnt = sum(
            1 for p in passing_stats if (p.get("delta_h_dir", -9) > 0.15 or p.get("h_dir", 0) >= 1.9)
        )
        tor_ff_cnt = sum(1 for p in passing_stats if p.get("delta_torus_or_ff", 0) >= 2)
        med_h = float(statistics.median(p.get("h_dir", 0) for p in passing_stats))
        med_dh = float(statistics.median(p.get("delta_h_dir", 0) for p in passing_stats))
        med_obl = float(statistics.median(p.get("oblique_area", 0) for p in passing_stats))
        need_half = max(1, (len(passing_stats) + 1) // 2)
        macro_diag = {
            "med_h_dir": round(med_h, 4),
            "med_delta_h_dir": round(med_dh, 4),
            "med_oblique_area": round(med_obl, 4),
            "h_boost_cnt": h_boost_cnt,
            "tor_ff_cnt": tor_ff_cnt,
            "need_half": need_half,
        }
        if unit_check == "macro_oblique":
            macro_ok = h_boost_cnt >= need_half
            if not macro_ok:
                macro_diag["fail"] = f"h_boost_cnt={h_boost_cnt}/{len(passing_stats)} < {need_half} (med_dh={med_dh:.3f}, med_h={med_h:.3f})"
        elif unit_check == "macro_sweep":
            macro_ok = tor_ff_cnt >= need_half
            if not macro_ok:
                macro_diag["fail"] = f"tor_ff_cnt={tor_ff_cnt}/{len(passing_stats)} < {need_half}"
        else:
            macro_ok = True

    accepted = (n_pass >= 4) and (not mutated_on_false) and macro_ok and (not dead_param_issues_all)
    return {
        "accepted": accepted,
        "n_pass": n_pass,
        "n_total": 6,
        "mutated_on_false": mutated_on_false,
        "macro_ok": macro_ok,
        "macro_diag": macro_diag,
        "dead_param_issues": sorted(set(dead_param_issues_all)),
        "trials": trials,
        "sample_code_snippet": sample_code[:600] if sample_code else "",
    }


def _summarize_failures(eval_res: dict[str, Any]) -> str:
    lines: list[str] = []
    if eval_res.get("error"):
        lines.append(str(eval_res["error"]))
    if eval_res.get("macro_diag", {}).get("fail"):
        lines.append(f"MACRO_GEOMETRY_FAIL: {eval_res['macro_diag']['fail']}")
    if eval_res.get("dead_param_issues"):
        lines.append(f"DEAD_OVERRUN_PARAM_FAIL: {eval_res['dead_param_issues']}")
    for t in eval_res.get("trials", []):
        if not t.get("ok"):
            tag = f"base={t['base']},seed={t['seed']}" if "base" in t else f"seed={t['seed']}"
            lines.append(
                f"- [{tag}] {t.get('error')} (r100_err={t.get('r100_rel_err')}, "
                f"datum_gap={t.get('datum_gap')}, h_dir={t.get('h_dir')}, min_ext={t.get('min_ext')}, "
                f"ff={t.get('ff_faces')}, torus={t.get('torus_faces')})"
            )
    return "\n".join(lines[:12])


def _finalize_module(state: dict[str, Any]) -> dict[str, Any]:
    role = state["role"]
    name = state["name"]
    out_dir = BASES_DIR if role == "base" else FEATURES_DIR
    out_path = out_dir / f"{name}.py"
    out_dir.mkdir(parents=True, exist_ok=True)
    FAILED_DIR.mkdir(parents=True, exist_ok=True)
    best_eval = state["best_eval"]
    best_source = state["best_source"]
    if best_eval["accepted"]:
        out_path.write_text(best_source, encoding="utf-8")
        saved_path = str(out_path)
        status = "accepted"
    else:
        fail_path = FAILED_DIR / f"{name}.py"
        if best_source:
            fail_path.write_text(best_source, encoding="utf-8")
        saved_path = str(fail_path) if best_source else ""
        status = "failed"
    return {
        "name": name,
        "role": role,
        "status": status,
        "attempts": len(state["history"]),
        "path": saved_path,
        "history": state["history"],
        **best_eval,
    }


def _make_llm_call(client: RelayLLMClient, system: str, prompt: str, tag: str) -> dict[str, Any]:
    return client.generate(
        prompt,
        system=system,
        tag=tag,
        max_output_tokens=6500,
        reasoning_effort="medium",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-concurrency", type=int, default=3)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--only", type=str, default="")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    if args.max_concurrency > 5:
        raise ValueError("STRICT RULE: max_concurrency must be <= 5")

    t0 = time.monotonic()
    seeds_data = json.loads(SEEDS_PATH.read_text(encoding="utf-8"))
    seeds = seeds_data["seeds"]
    deficit = json.loads(DEFICIT_PATH.read_text(encoding="utf-8")) if DEFICIT_PATH.is_file() else {}
    print(
        f"[DEFICIT] Loaded R1 deficit report: n_samples={deficit.get('n_samples')}, "
        f"hard80_gaps={len(deficit.get('hard80_tier_deficits', []))}, "
        f"rare_op_deficits={len(deficit.get('rare_op_deficits', []))}",
        flush=True,
    )

    only_set = {x.strip() for x in args.only.split(",") if x.strip()}
    tasks: list[tuple[str, dict[str, Any]]] = []
    for sp in BASE_SPECS:
        if not only_set or sp["name"] in only_set:
            tasks.append(("base", sp))
    for sp in FEATURE_SPECS:
        if not only_set or sp["name"] in only_set:
            tasks.append(("feature", sp))

    test_bases = _make_test_bases() if any(r == "feature" for r, _ in tasks) else []
    client = RelayLLMClient(
        model="gpt-6.3-astra",
        reasoning_effort="medium",
        max_concurrency=args.max_concurrency,
        timeout_s=240.0,
        log_jsonl=LLM_LOG_PATH,
    )

    print(
        f"[START] Mining {len(tasks)} Round-2 deficit modules with "
        f"max_concurrency={args.max_concurrency}, max_retries={args.max_retries}",
        flush=True,
    )
    results: list[dict[str, Any]] = []
    pending_queue: list[dict[str, Any]] = []

    for role, sp in tasks:
        name = sp["name"]
        out_dir = BASES_DIR if role == "base" else FEATURES_DIR
        out_path = out_dir / f"{name}.py"
        if args.skip_existing and out_path.is_file():
            src = out_path.read_text(encoding="utf-8")
            ev = _test_base_module(src, sp) if role == "base" else _test_feature_module(src, sp, test_bases)
            if ev["accepted"]:
                print(f"[SKIP-OK] {role}/{name}: {ev['n_pass']}/{ev['n_total']} macro={ev['macro_diag']}", flush=True)
                results.append({"name": name, "role": role, "status": "accepted_cached", "attempts": 0, "path": str(out_path), **ev})
                continue
        system, base_prompt = _build_base_messages(sp, seeds) if role == "base" else _build_feature_messages(sp, seeds)
        pending_queue.append({
            "role": role,
            "name": name,
            "spec": sp,
            "system": system,
            "base_prompt": base_prompt,
            "prompt": base_prompt,
            "attempt": 0,
            "history": [],
            "best_source": "",
            "best_eval": {"accepted": False, "n_pass": -1, "n_total": 5 if role == "base" else 6},
        })

    in_flight: dict[Any, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=args.max_concurrency) as ex:
        def _fill_pool() -> None:
            while pending_queue and len(in_flight) < args.max_concurrency:
                st = pending_queue.pop(0)
                tag = f"{st['role']}:{st['name']}:a{st['attempt']}"
                fut = ex.submit(_make_llm_call, client, st["system"], st["prompt"], tag)
                in_flight[fut] = st

        _fill_pool()
        while in_flight:
            done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                st = in_flight.pop(fut)
                tag = f"{st['role']}:{st['name']}:a{st['attempt']}"
                try:
                    resp = fut.result()
                except Exception as exc:
                    resp = {"ok": False, "text": "", "meta": {"error": f"{type(exc).__name__}:{exc}"}}

                if not resp["ok"]:
                    st["history"].append({"attempt": st["attempt"], "llm_ok": False, "error": resp["meta"].get("error")})
                    print(f"[LLM-ERR] {tag}: {resp['meta'].get('error')}", flush=True)
                    if st["attempt"] < args.max_retries:
                        st["attempt"] += 1
                        pending_queue.insert(0, st)
                    else:
                        results.append(_finalize_module(st))
                    continue

                code_src = _extract_python_code(resp["text"])
                ev = (
                    _test_base_module(code_src, st["spec"])
                    if st["role"] == "base"
                    else _test_feature_module(code_src, st["spec"], test_bases)
                )
                st["history"].append({
                    "attempt": st["attempt"],
                    "llm_ok": True,
                    "n_pass": ev["n_pass"],
                    "n_total": ev["n_total"],
                    "accepted": ev["accepted"],
                    "macro_ok": ev.get("macro_ok"),
                    "macro_diag": ev.get("macro_diag"),
                    "error": ev.get("error"),
                    "input_tokens": resp["meta"]["input_tokens"],
                    "output_tokens": resp["meta"]["output_tokens"],
                    "reasoning_tokens": resp["meta"]["reasoning_tokens"],
                    "latency_s": resp["meta"]["latency_s"],
                })
                if ev["accepted"] or (
                    not st["best_eval"]["accepted"] and ev["n_pass"] > st["best_eval"]["n_pass"]
                ) or (
                    not st["best_eval"]["accepted"] and ev["n_pass"] == st["best_eval"]["n_pass"] and ev.get("macro_ok")
                ):
                    st["best_source"] = code_src
                    st["best_eval"] = ev

                err_note = ""
                if not ev["accepted"]:
                    err_note = " | err=" + _summarize_failures(ev).replace("\n", " // ")[:260]
                print(
                    f"[TEST] {tag}: {ev['n_pass']}/{ev['n_total']} macro_ok={ev.get('macro_ok')} "
                    f"accepted={ev['accepted']} macro={ev.get('macro_diag')} "
                    f"(tok={resp['meta']['input_tokens']}+{resp['meta']['output_tokens']}, "
                    f"r={resp['meta']['reasoning_tokens']}, t={resp['meta']['latency_s']}s){err_note}",
                    flush=True,
                )
                if ev["accepted"] or st["attempt"] >= args.max_retries:
                    results.append(_finalize_module(st))
                else:
                    diag = _summarize_failures(ev)
                    st["attempt"] += 1
                    st["prompt"] = (
                        f"{st['base_prompt']}\n\n"
                        f"## Previous Attempt (FAILED {ev['n_pass']}/{ev['n_total']}, macro_ok={ev.get('macro_ok')})\n"
                        f"```python\n{code_src}\n```\n\n"
                        f"## Unit Test & Macro Geometry Diagnostics\n{diag}\n\n"
                        "Diagnose EVERY failure above (r100 scaling invariance, forbidden independent overrun/clearance param, "
                        "thin-aspect min_ext >= 0.15, insufficient h_dir/faces/ff_faces/torus_faces, self-intersecting sweep/spline, "
                        "disconnected union lacking derived embed, datum gap, invalid fillet radius, or mutating dag on False) "
                        "and return a COMPLETE fixed Python module inside a single ```python``` block."
                    )
                    pending_queue.insert(0, st)
            _fill_pool()

    results.sort(key=lambda r: (0 if r["role"] == "base" else 1, r["name"]))
    wall_s = round(time.monotonic() - t0, 2)
    acc_bases = [r for r in results if r["role"] == "base" and r.get("accepted")]
    acc_feats = [r for r in results if r["role"] == "feature" and r.get("accepted")]
    tot_bases = sum(1 for r in results if r["role"] == "base")
    tot_feats = sum(1 for r in results if r["role"] == "feature")

    report = {
        "summary": {
            "accepted_bases": len(acc_bases),
            "total_bases": tot_bases,
            "accepted_features": len(acc_feats),
            "total_features": tot_feats,
            "accepted_total": len(acc_bases) + len(acc_feats),
            "total_modules": len(results),
            "wall_time_s": wall_s,
            "llm_usage": client.usage.snapshot(),
            "model": client.model,
            "max_concurrency": args.max_concurrency,
        },
        "modules": results,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] {json.dumps(report['summary'])}", flush=True)
    print(f"[REPORT] {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
