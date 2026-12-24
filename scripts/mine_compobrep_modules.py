"""Mine and unit-test the 24 Round-1 CompoBRep typed modules via gm402-4 local relay.

- 10 Base Modules -> compobrep/modules/bases/<name>.py
- 14 Port-Typed Feature Modules -> compobrep/modules/features/<name>.py
- Report -> data/compobrep_r1_mining_report.json
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib.util
import json
from pathlib import Path
import random
import re
import sys
import tempfile
import threading
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compobrep.compiler import DesignDAG, NameRegistry, StageBlock, compile_dag
from compobrep.llm_client import RelayLLMClient
from compobrep.ports import PortBundle, extract_all_ports
from compobrep.witness import (
    ExecResult,
    audit_decorations,
    differential_witness,
    exec_cadquery_isolated,
    normalize_dag_to_r100_and_round,
    test_parametric_editability,
)

SEEDS_PATH = ROOT / "data" / "leakfree_seeds.json"
BASES_DIR = ROOT / "compobrep" / "modules" / "bases"
FEATURES_DIR = ROOT / "compobrep" / "modules" / "features"
FAILED_DIR = ROOT / "compobrep" / "modules" / "_failed"
REPORT_PATH = ROOT / "data" / "compobrep_r1_mining_report.json"
LLM_LOG_PATH = ROOT / "data" / "compobrep_r1_llm_log.jsonl"


# ---------------------------------------------------------------------------
# Module Specifications (10 Base + 14 Feature)
# ---------------------------------------------------------------------------

BASE_SPECS: list[dict[str, Any]] = [
    {
        "name": "b01_revolved_stepped_hub",
        "target_regimes": ["natural", "hard_tier"],
        "hard_tiers": ["04_revolve_spoked_hub"],
        "seed_indices": [33, 13],
        "description": (
            "Multi-step revolved flanged hub / bushing / pulley with coaxial central bore, "
            "2-4 stepped outer shoulders, and optional recessed groove or chamfered step on the revolved profile. "
            "Revolve around Z axis (Workplane('XZ').polyline(...).close().revolve(360, (0,0,0), (0,1,0)) "
            "Wait: in CQ XZ plane local Y maps to world Z! So revolve axis (0,0,0)->(0,1,0) produces Z-axis revolution with bottom at z=0)."
        ),
    },
    {
        "name": "b02_shell_rounded_housing",
        "target_regimes": ["natural", "hard_tier"],
        "hard_tiers": ["05_shell_cavity_housing"],
        "seed_indices": [36, 37],
        "description": (
            "Thin-walled rounded housing / enclosure formed by extruding a rounded-rectangle or multi-step "
            "contoured outer envelope (e.g. rect + fillet edges('|Z') or polyline with rounded corners), "
            "applying shell(-wall_t) on the open face (e.g. faces('>Z').shell(-wall_t)), and optionally adding "
            "a flange rim collar or internal cross web."
        ),
    },
    {
        "name": "b03_loft_transition_duct",
        "target_regimes": ["hard_tier"],
        "hard_tiers": ["02_freeform_loft_spline"],
        "seed_indices": [38, 28],
        "description": (
            "Multi-station lofted transition duct / adapter body transitioning smoothly between varied closed profiles "
            "(e.g. rounded rect / polygon / ellipse / circle across 2-3 Z-planes using workplane(offset=...)) "
            "with optional flat base flange collar and coaxial through-bore or hollow cavity cut."
        ),
    },
    {
        "name": "b04_sweep_elbow_manifold",
        "target_regimes": ["hard_tier"],
        "hard_tiers": ["03_sweep_torus_manifold"],
        "seed_indices": [30, 31],
        "description": (
            "Curved swept tubular elbow / S-bend / manifold pipe along a smooth multi-segment line+arc or spline path "
            "on XZ or YZ plane (ensure path radius > 1.8 * outer_r to avoid self-intersection!), "
            "optionally capped with mounting flange plates at the ends and/or a smaller swept bore cut."
        ),
    },
    {
        "name": "b05_oblique_yoke_bracket",
        "target_regimes": ["natural", "hard_tier"],
        "hard_tiers": ["01_oblique_multi_axis"],
        "seed_indices": [24, 25],
        "description": (
            "Multi-axis angled fork / clevis / yoke / tilted arm bracket combining a horizontal base plate "
            "with one or two angled arms or bosses built on tilted cq.Plane(origin=..., xDir=..., normal=...) "
            "using math.cos/math.sin of an angle param (kind='angle'), plus cross-axis pin holes."
        ),
    },
    {
        "name": "b06_multiview_sculpted_body",
        "target_regimes": ["hard_tier"],
        "hard_tiers": ["06_multiview_sculpt"],
        "seed_indices": [39, 40],
        "description": (
            "True-3D contoured body sculpted by intersecting 2 or 3 orthogonal curved-profile extrusions "
            "(XY, XZ, YZ planes using threePointArc / spline / polyline with chamfered/arched silhouettes), "
            "producing smooth multi-plane curvature while keeping bottom on z=0 or centered on origin."
        ),
    },
    {
        "name": "b07_structural_channel_frame",
        "target_regimes": ["natural", "hard_tier"],
        "hard_tiers": ["07_prismatic_3axis_mech"],
        "seed_indices": [42, 43],
        "description": (
            "U/C/H-channel or boxed structural frame rail with thick side walls, end web plates, "
            "stepped internal mounting shelves, and cut lightening windows through the side walls or base web."
        ),
    },
    {
        "name": "b08_spoked_wheel_hub",
        "target_regimes": ["hard_tier"],
        "hard_tiers": ["04_revolve_spoked_hub"],
        "seed_indices": [34, 35],
        "description": (
            "Revolved or extruded outer rim + coaxial inner bored hub joined cleanly by N radial spokes "
            "(N in [4, 5, 6, 8], kind='count') built via a clean Python for-loop with slight overlap into both "
            "hub and rim so union always produces a single connected solid."
        ),
    },
    {
        "name": "b09_spline_organic_plate",
        "target_regimes": ["hard_tier"],
        "hard_tiers": ["02_freeform_loft_spline", "08_hybrid_rare_ops"],
        "seed_indices": [27, 45],
        "description": (
            "Contoured organic cam, flange, or housing plate using a closed periodic spline / ellipse / offset2D "
            "outer boundary (smooth non-self-intersecting polar control points parameterized by radii & ratios), "
            "plus a stepped upper boss deck or central bore."
        ),
    },
    {
        "name": "b10_hybrid_twist_branched_body",
        "target_regimes": ["hard_tier"],
        "hard_tiers": ["08_hybrid_rare_ops"],
        "seed_indices": [46, 47],
        "description": (
            "Hybrid industrial casting combining a revolved or extruded core body with a fluted/twisted "
            "twistExtrude section (moderate twist angle 18-45 deg, kind='angle'), conical/stepped transition, "
            "and cleanly overlapping side mounting pads or radial ribs."
        ),
    },
]

FEATURE_SPECS: list[dict[str, Any]] = [
    {
        "name": "f01_oblique_angled_branch",
        "port_types": ["oblique", "planar"],
        "hard_tiers": ["01_oblique_multi_axis"],
        "op_tags": ["plane", "extrude", "union", "cut"],
        "seed_indices": [24],
        "description": (
            "Select a suitable ObliquePort (or PlanarPort fallback if oblique empty) with sufficient safe_u/safe_v. "
            "Anchor a tilted cq.Plane(origin=..., xDir=..., normal=...) at the port origin (registering non-zero origin coords as linear params!). "
            "Add an angled cylindrical or hexagonal port boss extending outward (embedded slightly inside base so union is solid) "
            "with a coaxial blind or shallow bore cut inside it."
        ),
    },
    {
        "name": "f02_swept_pipe_handle",
        "port_types": ["planar", "oblique"],
        "hard_tiers": ["03_sweep_torus_manifold"],
        "op_tags": ["sweep", "spline", "union"],
        "seed_indices": [30],
        "description": (
            "Pick a PlanarPort (prefer cardinal +Z, +X, -X, +Y, or -Y with safe_u >= 18, safe_v >= 14). "
            "Build a curved tubular handle/arm/conduit exiting the port along a smooth multi-point spline or arc path "
            "constructed in a perpendicular plane anchored at the port origin (register origin coords and path dimensions as linear params), "
            "swept with a circular profile embedded slightly into the base for a clean single-solid union. "
            "Avoid self-intersection (bend radius >= 2.0 * tube_r)."
        ),
    },
    {
        "name": "f03_lofted_transition_nozzle",
        "port_types": ["planar"],
        "hard_tiers": ["02_freeform_loft_spline"],
        "op_tags": ["loft", "union", "cut"],
        "seed_indices": [38],
        "description": (
            "Pick a PlanarPort with safe_u >= 16, safe_v >= 16. Build a lofted boss/nozzle anchored on a cq.Plane "
            "at the port origin (embedded slightly inside the solid for reliable boolean union) transitioning from a "
            "rectangle, hexagon, or ellipse base profile to a smaller circular or offset circular top profile, "
            "optionally with a shallow coaxial bore cut."
        ),
    },
    {
        "name": "f04_spline_contour_pocket",
        "port_types": ["planar"],
        "hard_tiers": ["02_freeform_loft_spline"],
        "op_tags": ["spline", "extrude", "cut"],
        "seed_indices": [27],
        "description": (
            "Pick a large PlanarPort (safe_u >= 22, safe_v >= 22). Either cut a smooth closed spline organic relief pocket "
            "(if mat_depth >= 8) OR extrude a raised contoured spline boss pad (if shallow). "
            "Construct polar closed-spline points scaled strictly within safe_u/safe_v (< 0.42 * min(safe_u, safe_v)) "
            "so the contour stays safely inside the planar face."
        ),
    },
    {
        "name": "f05_radial_fins_or_spokes",
        "port_types": ["cylindrical"],
        "hard_tiers": ["04_revolve_spoked_hub"],
        "op_tags": ["extrude", "union", "polar_loop"],
        "seed_indices": [34],
        "description": (
            "Pick an outer CylindricalPort (is_outer=True, axial_len >= 12, radius >= 16). "
            "Use a clean Python for-loop over N in [4, 6, 8] (count param) to union radial cooling fins, ribs, or lug bosses "
            "protruding outward from the cylinder, overlapping inward into the cylinder by ~0.18*radius for guaranteed single-solid union. "
            "Anchor plane origin/axis from the port (register non-zero origin coords as linear params)."
        ),
    },
    {
        "name": "f06_coaxial_flange_bolt_ring",
        "port_types": ["cylindrical", "planar"],
        "hard_tiers": ["04_revolve_spoked_hub"],
        "op_tags": ["extrude", "polarArray", "hole", "union"],
        "seed_indices": [2],
        "description": (
            "Prefer an outer CylindricalPort (is_outer=True) or a large cardinal PlanarPort. "
            "Add a coaxial flanged collar/ring overlapping slightly onto the port end, then cut a polarArray of "
            "N (4, 6, or 8, count param) through-holes (or blind holes inside collar height) around the flange bolt circle."
        ),
    },
    {
        "name": "f07_symmetric_mount_lugs",
        "port_types": ["envelope", "planar"],
        "hard_tiers": ["07_prismatic_3axis_mech"],
        "op_tags": ["extrude", "union", "hole", "helper_def"],
        "seed_indices": [4],
        "description": (
            "Use ports.envelope to attach symmetric side mounting ears/tabs along +X/-X or +Y/-Y at the base (zmin) "
            "using a clean helper def and `for side in (-1, 1):` loop. Overlap tabs inward into the main body slightly, "
            "round or chamfer outer ends if simple, and drill a vertical mounting hole through each ear."
        ),
    },
    {
        "name": "f08_patterned_cbore_csk_holes",
        "port_types": ["planar"],
        "hard_tiers": ["07_prismatic_3axis_mech"],
        "op_tags": ["rarray", "pushPoints", "cboreHole", "cskHole", "hole"],
        "seed_indices": [1],
        "description": (
            "Pick a cardinal PlanarPort with safe_u >= 22, safe_v >= 22, mat_depth >= 10. "
            "Cut a clean grid/pair of cboreHole, cskHole, or hole features using cq.Plane anchored at the port origin "
            "(register non-zero origin coords as linear params!) with symbolic inset constraints staying strictly inside "
            "0.72 * safe_u by 0.72 * safe_v. Cut blind (depth <= 0.85 * mat_depth) or thru cleanly."
        ),
    },
    {
        "name": "f09_pocket_with_standoff_bosses",
        "port_types": ["planar"],
        "hard_tiers": ["05_shell_cavity_housing"],
        "op_tags": ["cutBlind", "extrude", "union", "hole"],
        "seed_indices": [37],
        "description": (
            "Pick a PlanarPort with safe_u >= 28, safe_v >= 28, mat_depth >= 10. "
            "Cut a recessed rectangular or stadium pocket (depth <= 0.55 * mat_depth) inside safe_u/safe_v, "
            "then add 2 or 4 internal cylindrical standoff bosses growing up from the pocket floor "
            "(height ~0.75 * pocket_depth) with small blind pilot holes centered in each standoff."
        ),
    },
    {
        "name": "f10_multiview_silhouette_sculpt",
        "port_types": ["envelope"],
        "hard_tiers": ["06_multiview_sculpt"],
        "op_tags": ["intersect", "threePointArc", "polyline"],
        "seed_indices": [39],
        "description": (
            "Use ports.envelope to construct an orthogonal cross-plane sculpting cutter (XZ or YZ plane) "
            "with an arched/tapered/curved silhouette spanning the full body width/depth/height cleanly, "
            "and intersect `body = body.intersect(silhouette)` so a meaningful 5-35% of volume is sculpted away "
            "without destroying the solid or disconnecting it."
        ),
    },
    {
        "name": "f11_cross_axis_bore_keyway",
        "port_types": ["envelope", "planar"],
        "hard_tiers": ["07_prismatic_3axis_mech"],
        "op_tags": ["cut", "extrude", "circle", "rect"],
        "seed_indices": [43],
        "description": (
            "Use ports.envelope (or a side PlanarPort) to cut a transverse cross-axis through-bore along X or Y "
            "through the solid's center (or upper third), combined with a small keyway notch or rectangular/hex nut slot "
            "so it creates rich multi-axis internal geometry without splitting the solid."
        ),
    },
    {
        "name": "f12_stiffening_gusset_ribs",
        "port_types": ["planar"],
        "hard_tiers": ["07_prismatic_3axis_mech"],
        "op_tags": ["polyline", "extrude", "union"],
        "seed_indices": [42],
        "description": (
            "Pick a suitable PlanarPort (prefer +Z or side cardinal face with safe_u >= 18, safe_v >= 14). "
            "Build 1 or 2 paired triangular or sloped stiffening gusset ribs/fins anchored directly on the planar port "
            "(slightly embedded into the base face along -normal by ~10% of rib thickness/height for clean solid union), "
            "oriented symmetrically via a helper or loop."
        ),
    },
    {
        "name": "f13_rare_op_injector",
        "port_types": ["planar", "envelope"],
        "hard_tiers": ["08_hybrid_rare_ops"],
        "op_tags": ["ellipse", "offset2D", "twistExtrude", "mirror"],
        "seed_indices": [45],
        "description": (
            "Pick a PlanarPort with safe_u >= 18, safe_v >= 18 (or envelope fallback) and randomly select one rare CadQuery op: "
            "(a) ellipse raised boss or slot cut, (b) offset2D raised gasket rim collar, "
            "(c) twistExtrude fluted polygonal lug (twist 20-40 deg, angle param), or "
            "(d) mirrored symmetric flange tab. Anchor strictly inside safe_u/safe_v with small embed into base."
        ),
    },
    {
        "name": "f14_edge_fillet_chamfer_finish",
        "port_types": ["edges"],
        "hard_tiers": ["01_oblique_multi_axis", "05_shell_cavity_housing", "07_prismatic_3axis_mech"],
        "op_tags": ["fillet", "chamfer"],
        "seed_indices": [3],
        "description": (
            "Inspect ports.edges and pick an EdgePort with max_safe_r >= 1.2 (preferring '|Z', '>Z', '<Z', '|X', '|Y'). "
            "Apply explicit `body = body.edges(selector).fillet(r)` or `.chamfer(r)` with a visible conservative radius "
            "in [0.45 * ep.max_safe_r, 0.72 * ep.max_safe_r] (registered as a linear ParamSpec) so differential witness "
            "sees real geometry change (dvol >= 0.002 or darea >= 0.005) while avoiding OCC fillet failures."
        ),
    },
]


# ---------------------------------------------------------------------------
# Fixed Test Bases for Feature Module Verification
# ---------------------------------------------------------------------------

def _make_test_bases() -> list[dict[str, Any]]:
    """Build 3 diverse fixed test bases + pre-executed shapes & PortBundles."""
    bases_raw: list[tuple[str, DesignDAG]] = []

    # 1. Rectangular plate/block (100 x 70 x 24, bottom on z=0)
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

    # 2. Stepped revolved hub (bottom on z=0)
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

    # 3. U-channel / oblique-cut block (100 x 64 x 38, bottom on z=0, real oblique face)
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
        built.append({"name": name, "dag": dag, "code": code, "res": res, "ports": ports})
        print(
            f"[test_base] {name}: faces={res.faces}, vol={res.vol:.1f}, "
            f"planar={len(ports.planar)}, cyl={len(ports.cylindrical)}, "
            f"oblique={len(ports.oblique)}, edges={len(ports.edges)}",
            flush=True,
        )
    return built


# ---------------------------------------------------------------------------
# Prompt Construction & Code Hygiene Helpers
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
  - `reg.claim(preferred: str) -> str` (or alias `reg.alloc(preferred) -> str`) returns collision-free identifier
  - `reg.fresh(prefix: str = "v") -> str` returns collision-free variable name

From `compobrep.ports`:
- `PortBundle`: `.planar: list[PlanarPort]`, `.cylindrical: list[CylindricalPort]`, `.oblique: list[ObliquePort]`, `.envelope: EnvelopePort | None`, `.edges: list[EdgePort]`
- `PlanarPort`: `.port_id, .origin (x,y,z), .x_dir, .y_dir, .normal, .safe_u, .safe_v, .mat_depth, .area, .is_oblique, .cardinal_label`
- `CylindricalPort`: `.port_id, .origin (x,y,z), .axis, .x_dir, .radius, .axial_min, .axial_max, .axial_len, .is_outer, .area`
- `ObliquePort`: `.port_id, .origin (x,y,z), .x_dir, .y_dir, .normal, .safe_u, .safe_v, .mat_depth, .source_kind, .tilt_deg, .embed_depth`
- `EnvelopePort`: `.xmin, .xmax, .ymin, .ymax, .zmin, .zmax, .dx, .dy, .dz, .cx, .cy, .cz, .max_dim, .vol, .area`
- `EdgePort`: `.selector (str), .edge_count (int), .min_edge_len (float), .max_safe_r (float)`

CRITICAL SCALING INVARIANCE RULE:
During `r100` normalization, EVERY `ParamSpec` with `kind="linear"` is multiplied by a scale factor `s` (e.g., 0.5x to 2.5x) and `compile_dag` is re-run!
Therefore:
1. NEVER bake Python float numbers directly into `stmts` using `{val}`! ALWAYS interpolate the PARAMETER NAME `{param_name}` registered via `dag.add_param(param_name, val, "linear")`!
2. ALL non-zero coordinates (e.g., port origins `(ox, oy, oz)`), radii, lengths, thicknesses, offsets, depths, clearances MUST be registered as `ParamSpec(..., kind="linear")` and referenced by variable name in `stmts`!
   Example:
   ```python
   ox = reg.claim("port_ox")
   dag.add_param(ox, round(p.origin[0], 2), "linear")
   # then in stmts use f"cq.Plane(origin=({ox}, {oy}, {oz}), xDir=(...), normal=(...))"
   ```
   Unit direction vectors (`xDir`, `normal`, `axis`) and dimensionless ratios (`0.5`, `0.25`, `1`, `-1`, `0`) are scale-invariant and stay as literals (rounded to 4dp for unit vectors).
3. In emitted CadQuery `stmts` and `HelperDef.source`: NO `.sketch()`, NO `def build_part()`, NO `# comments`, NO docstrings, NO `print()`, NO `OCP.` imports, NO `try:`/`except:` blocks!
4. Keep `stmts` as valid top-level Python statements using `cadquery as cq` (and optionally `math`). Always verify parentheses and indentation!
5. Output ONLY a single fenced Python code block (```python ... ```) containing the complete module file. No extra prose outside the code block.
""".strip()


def _truncate_seed(code: str, max_chars: int = 1800) -> str:
    code = code.strip()
    if len(code) <= max_chars:
        return code
    return code[:max_chars] + "\n# ... (truncated)"


def _build_base_messages(spec: dict[str, Any], seeds: list[dict[str, Any]]) -> tuple[str, str]:
    seed_texts = []
    for idx in spec["seed_indices"]:
        s = seeds[idx]
        seed_texts.append(
            f"### Seed Idiom ({s['family']}, tier={s['target_tier']})\n```python\n{_truncate_seed(s['code'], 1400)}\n```"
        )
    seeds_block = "\n\n".join(seed_texts)
    meta_json = json.dumps({
        "name": spec["name"],
        "role": "base",
        "target_regimes": spec["target_regimes"],
        "hard_tiers": spec["hard_tiers"],
    })
    system = (
        "You are a senior CadQuery CAD library engineer writing clean, rock-solid, parametric, "
        "scale-invariant Python generator modules for CompoBRep. Return ONLY a single ```python``` block."
    )
    user = f"""Write the CompoBRep **Base Module** `{spec['name']}`.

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

## Strict Requirements
1. Return a `DesignDAG` with `final_var="body"`.
2. Assign final variable `body` (or `body = ...` statements) so `dag.final_var == "body"`.
3. Every dimensional parameter (lengths, widths, heights, radii, wall thicknesses, offsets, depths, non-zero coordinates) MUST be registered with `kind="linear"`. Angles use `kind="angle"`, integer counts use `kind="count"`, dimensionless fractions use `kind="ratio"`.
4. Parametric scaling invariance: interpolate parameter *names* (strings), NEVER raw float values, into `stmts`!
5. Datum at origin `(0, 0, 0)`: bottom on XY plane (`z=0`) or centered on origin so `datum_origin_gap <= 0.01`.
6. Must produce a **single connected valid solid** (`len(Solids()) == 1`, `BRepCheck_Analyzer.IsValid()`) across ALL random seeds (use conservative proportions so ribs/spokes/bosses overlap cleanly, sweep bend radii > 1.8 * tube_r, shell thickness < 0.22 * min_dim, bore_r < 0.65 * min_outer_r, no zero-thickness edges).
7. Clean `aicad_dataengine` style in emitted code: NO `.sketch()`, NO `def build_part`, NO comments/docstrings/prints, NO `OCP.` imports, NO `try/except`. Helper `def`s (e.g. `profile_pts`, `axial_plane`) and `for`-loops are encouraged where natural!
8. Abstract a general reusable parametric family inspired by these leak-free real CAD idioms (do NOT copy exact seed dimensions or hardcode specific seed features):

{seeds_block}

{API_REF}
"""
    return system, user


def _build_feature_messages(spec: dict[str, Any], seeds: list[dict[str, Any]]) -> tuple[str, str]:
    seed_texts = []
    for idx in spec["seed_indices"]:
        s = seeds[idx]
        seed_texts.append(
            f"### Style Snippet ({s['family']}, tier={s['target_tier']})\n```python\n{_truncate_seed(s['code'], 900)}\n```"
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
        "You are a senior CadQuery CAD library engineer writing clean, rock-solid, port-typed, "
        "parametric, scale-invariant feature attachment modules for CompoBRep. Return ONLY a single ```python``` block."
    )
    user = f"""Write the CompoBRep **Port-Typed Feature Module** `{spec['name']}`.

MODULE_META = {meta_json}

## Feature Goal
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

## Strict Requirements
1. Inspect `ports` (`ports.planar`, `ports.cylindrical`, `ports.oblique`, `ports.envelope`, `ports.edges`) and pick a compatible port (use `rng.choice` among viable candidates so repeated seeds vary!). Return `False` cleanly if no compatible port meets minimum safe size constraints.
2. **NEVER mutate `dag` or `reg` if returning `False`!** Do all port selection and viability checks before calling `dag.add_param(...)`, `dag.add_derived(...)`, `dag.add_helper(...)`, `dag.stages.append(...)`, or `dag.imports.add(...)`.
3. **PARAMETRIC SCALING INVARIANCE**: Whenever anchoring to a port's numeric `origin = (ox, oy, oz)` (or any non-zero bbox coordinate), register those coordinates as `kind="linear"` params in `dag` via `reg.claim(...)` and reference those variable names in `cq.Plane(origin=({{ox}}, {{oy}}, {{oz}}), xDir=..., normal=...)` or `.workplane(offset=...)`! NEVER interpolate raw floats for coordinates, radii, lengths, widths, depths, or offsets!
   - Unit direction vectors (`x_dir`, `normal`, `axis`) are dimensionless unit vectors: round cleanly to 4dp, e.g. `f"({{nx:.4f}}, {{ny:.4f}}, {{nz:.4f}})"`.
4. All feature dimensions MUST be bounded safely by the chosen port (`port.safe_u`, `port.safe_v`, `port.mat_depth`, `port.radius`, `port.axial_len`, `ep.max_safe_r`, or `env.dx/dy/dz`) so the feature fits without breaking or disconnecting the solid, AND large enough to pass `differential_witness` (`dvol >= 0.002` or `darea >= 0.005`).
5. Read current solid variable via `base_var = dag.final_var` (usually `"body"`). Append a `StageBlock` mutating it, e.g.:
   `body = body.union(...)` / `body = body.cut(...)` / `body = body.intersect(...)` / `body = body.edges(...).fillet(...)`
   (use `out_var = base_var` and set `dag.final_var = base_var` so code uses clean in-place reassignment!).
6. Note: `dag.params` may already contain parameters from base/earlier features. ALWAYS allocate fresh names via `reg.claim(...)` / `reg.fresh(...)`!
7. Keep emitted CadQuery code clean (`aicad_dataengine` style): NO `.sketch()`, NO `def build_part`, NO comments/docstrings/prints, NO `OCP.` imports, NO `try/except`.
8. Make sure to include `dag.imports.add("import math")` if emitted code uses `math.*`.
9. Test bases your module will be evaluated on:
   - `plate_block`: 100 x 70 x 24 centered rect plate (z=0..24)
   - `stepped_revolved_hub`: stepped revolved hub (flange_r=52, hub_r=32, bore_r=14, flange_h=16, hub_h=28)
   - `uchannel_oblique`: 100 x 64 x 38 block with 30-deg oblique cut corner and top pocket

{seeds_block}

{API_REF}
"""
    return system, user


def _extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Pick largest block containing def build_base or def apply_feature if multiple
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
# Unit Test Runners
# ---------------------------------------------------------------------------

def _test_base_module(source: str, mod_name: str) -> dict[str, Any]:
    try:
        ast.parse(source)
    except SyntaxError as exc:
        return {"accepted": False, "n_pass": 0, "n_total": 5, "error": f"module_syntax_error:{exc.msg}@L{exc.lineno}", "trials": []}
    try:
        mod = _load_temp_module(source, f"_cand_base_{mod_name}")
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

    for seed in range(5):
        t: dict[str, Any] = {"seed": seed, "ok": False}
        try:
            rng = random.Random(seed)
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
            raw_code = compile_dag(dag, strip_comments=True)
            hygiene = _check_emitted_hygiene(raw_code)
            if hygiene:
                t["error"] = "hygiene:" + ",".join(hygiene)
                trials.append(t)
                continue
            deco = audit_decorations(raw_code)
            t["deco"] = deco
            raw_res = exec_cadquery_isolated(raw_code, timeout=22.0, keep_shape=False)
            if not raw_res.valid:
                t["error"] = f"raw_exec:{raw_res.error}"
                trials.append(t)
                continue
            norm_code, norm_res, norm_rep = normalize_dag_to_r100_and_round(dag, compile_dag, target_radius=100.0, timeout=22.0)
            t["faces"] = int(norm_res.faces) if norm_res.valid else int(raw_res.faces)
            t["r100_rel_err"] = round(float(norm_rep.get("r100_rel_err", 999.0)), 5) if "r100_rel_err" in norm_rep else None
            t["datum_gap"] = round(float(norm_rep.get("datum_origin_gap", 999.0)), 5) if "datum_origin_gap" in norm_rep else None
            t["scale_vol_err"] = round(float(norm_rep.get("scale_vol_err", 999.0)), 5) if "scale_vol_err" in norm_rep else None
            t["norm_ok"] = bool(norm_rep.get("ok"))
            t["norm_stage"] = norm_rep.get("stage")
            t["norm_error"] = norm_rep.get("error")

            ok_valid = bool(norm_res.valid and norm_res.solids == 1)
            ok_r100 = (t["r100_rel_err"] is not None and t["r100_rel_err"] < 0.015)
            ok_datum = (t["datum_gap"] is not None and t["datum_gap"] <= 0.02)
            ok_deco = (deco == "no_evidence")
            if ok_valid and ok_r100 and ok_datum and ok_deco:
                t["ok"] = True
                n_pass += 1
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

    return {
        "accepted": n_pass >= 4,
        "n_pass": n_pass,
        "n_total": 5,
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


def _test_feature_module(source: str, mod_name: str, test_bases: list[dict[str, Any]]) -> dict[str, Any]:
    try:
        ast.parse(source)
    except SyntaxError as exc:
        return {"accepted": False, "n_pass": 0, "n_total": 6, "error": f"module_syntax_error:{exc.msg}@L{exc.lineno}", "trials": []}
    try:
        mod = _load_temp_module(source, f"_cand_feat_{mod_name}")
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

    for b_idx, tb in enumerate(test_bases):
        for seed in (0, 1):
            t: dict[str, Any] = {"base": tb["name"], "seed": seed, "ok": False, "applied": False}
            try:
                trial_dag = tb["dag"].clone()
                fp_before = _dag_fingerprint(trial_dag)
                used_init = {p.name for p in trial_dag.params} | {d.name for d in trial_dag.derived} | {h.name for h in trial_dag.helpers} | {trial_dag.final_var}
                reg = NameRegistry(initial=used_init)
                rng = random.Random(b_idx * 100 + seed + 7)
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

                raw_code = compile_dag(trial_dag, strip_comments=True)
                hygiene = _check_emitted_hygiene(raw_code)
                if hygiene:
                    t["error"] = "hygiene:" + ",".join(hygiene)
                    trials.append(t)
                    continue
                deco = audit_decorations(raw_code)
                t["deco"] = deco
                feat_res = exec_cadquery_isolated(raw_code, timeout=22.0, keep_shape=False)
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
                norm_code, norm_res, norm_rep = normalize_dag_to_r100_and_round(trial_dag, compile_dag, target_radius=100.0, timeout=22.0)
                t["faces"] = int(norm_res.faces) if norm_res.valid else int(feat_res.faces)
                t["dfaces"] = int(feat_res.faces - tb["res"].faces)
                t["r100_rel_err"] = round(float(norm_rep.get("r100_rel_err", 999.0)), 5) if "r100_rel_err" in norm_rep else None
                t["scale_vol_err"] = round(float(norm_rep.get("scale_vol_err", 999.0)), 5) if "scale_vol_err" in norm_rep else None
                t["norm_ok"] = bool(norm_rep.get("ok"))

                ok_valid = bool(norm_res.valid and norm_res.solids == 1)
                ok_r100 = (t["r100_rel_err"] is not None and t["r100_rel_err"] < 0.015)
                ok_deco = (deco == "no_evidence")
                if ok_valid and ok_r100 and ok_deco:
                    t["ok"] = True
                    n_pass += 1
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

    return {
        "accepted": (n_pass >= 3) and (not mutated_on_false),
        "n_pass": n_pass,
        "n_total": 6,
        "mutated_on_false": mutated_on_false,
        "trials": trials,
        "sample_code_snippet": sample_code[:600] if sample_code else "",
    }


def _summarize_failures(eval_res: dict[str, Any]) -> str:
    if eval_res.get("error"):
        return str(eval_res["error"])
    lines = []
    for t in eval_res.get("trials", []):
        if not t.get("ok"):
            tag = f"base={t['base']},seed={t['seed']}" if "base" in t else f"seed={t['seed']}"
            lines.append(f"- [{tag}] {t.get('error')} (r100_err={t.get('r100_rel_err')}, datum_gap={t.get('datum_gap')}, scale_vol_err={t.get('scale_vol_err')})")
    return "\n".join(lines[:10])


# ---------------------------------------------------------------------------
# Per-Module Mining Loop (2-Thread LLM Pool + Main-Thread SIGALRM CAD Eval)
# ---------------------------------------------------------------------------

def _finalize_module(state: dict[str, Any]) -> dict[str, Any]:
    role = state['role']
    name = state['name']
    out_dir = BASES_DIR if role == 'base' else FEATURES_DIR
    out_path = out_dir / f'{name}.py'
    out_dir.mkdir(parents=True, exist_ok=True)
    FAILED_DIR.mkdir(parents=True, exist_ok=True)
    best_eval = state['best_eval']
    best_source = state['best_source']
    if best_eval['accepted']:
        out_path.write_text(best_source, encoding='utf-8')
        saved_path = str(out_path)
        status = 'accepted'
    else:
        fail_path = FAILED_DIR / f'{name}.py'
        if best_source:
            fail_path.write_text(best_source, encoding='utf-8')
        saved_path = str(fail_path) if best_source else ''
        status = 'failed'
    return {
        'name': name,
        'role': role,
        'status': status,
        'attempts': len(state['history']),
        'path': saved_path,
        'history': state['history'],
        **best_eval,
    }


def _make_llm_call(client: RelayLLMClient, system: str, prompt: str, tag: str) -> dict[str, Any]:
    return client.generate(
        prompt,
        system=system,
        tag=tag,
        max_output_tokens=6000,
        reasoning_effort='medium',
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-concurrency', type=int, default=2)
    parser.add_argument('--max-retries', type=int, default=2)
    parser.add_argument('--only', type=str, default='')
    parser.add_argument('--skip-existing', action='store_true')
    args = parser.parse_args()

    t0 = time.monotonic()
    seeds_data = json.loads(SEEDS_PATH.read_text(encoding='utf-8'))
    seeds = seeds_data['seeds']

    only_set = {x.strip() for x in args.only.split(',') if x.strip()}
    tasks: list[tuple[str, dict[str, Any]]] = []
    for sp in BASE_SPECS:
        if not only_set or sp['name'] in only_set:
            tasks.append(('base', sp))
    for sp in FEATURE_SPECS:
        if not only_set or sp['name'] in only_set:
            tasks.append(('feature', sp))

    test_bases = _make_test_bases() if any(r == 'feature' for r, _ in tasks) else []
    client = RelayLLMClient(
        model='gpt-6.3-astra',
        reasoning_effort='medium',
        max_concurrency=args.max_concurrency,
        timeout_s=240.0,
        log_jsonl=LLM_LOG_PATH,
    )

    print(f'[START] Mining {len(tasks)} modules with max_concurrency={args.max_concurrency}, max_retries={args.max_retries} (main-thread SIGALRM eval)', flush=True)
    results: list[dict[str, Any]] = []
    pending_queue: list[dict[str, Any]] = []

    for role, sp in tasks:
        name = sp['name']
        out_dir = BASES_DIR if role == 'base' else FEATURES_DIR
        out_path = out_dir / f'{name}.py'
        if args.skip_existing and out_path.is_file():
            src = out_path.read_text(encoding='utf-8')
            ev = _test_base_module(src, name) if role == 'base' else _test_feature_module(src, name, test_bases)
            if ev['accepted']:
                print(f'[SKIP-OK] {role}/{name}: {ev["n_pass"]}/{ev["n_total"]}', flush=True)
                results.append({'name': name, 'role': role, 'status': 'accepted_cached', 'attempts': 0, 'path': str(out_path), **ev})
                continue
        system, base_prompt = _build_base_messages(sp, seeds) if role == 'base' else _build_feature_messages(sp, seeds)
        pending_queue.append({
            'role': role,
            'name': name,
            'spec': sp,
            'system': system,
            'base_prompt': base_prompt,
            'prompt': base_prompt,
            'attempt': 0,
            'history': [],
            'best_source': '',
            'best_eval': {'accepted': False, 'n_pass': -1, 'n_total': 5 if role == 'base' else 6},
        })

    from concurrent.futures import FIRST_COMPLETED, wait
    in_flight: dict[Any, dict[str, Any]] = {}

    with ThreadPoolExecutor(max_workers=args.max_concurrency) as ex:
        def _fill_pool() -> None:
            while pending_queue and len(in_flight) < args.max_concurrency:
                st = pending_queue.pop(0)
                tag = f"{st['role']}:{st['name']}:a{st['attempt']}"
                fut = ex.submit(_make_llm_call, client, st['system'], st['prompt'], tag)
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
                    resp = {'ok': False, 'text': '', 'meta': {'error': f'{type(exc).__name__}:{exc}'}}

                if not resp['ok']:
                    st['history'].append({'attempt': st['attempt'], 'llm_ok': False, 'error': resp['meta'].get('error')})
                    print(f"[LLM-ERR] {tag}: {resp['meta'].get('error')}", flush=True)
                    if st['attempt'] < args.max_retries:
                        st['attempt'] += 1
                        pending_queue.insert(0, st)
                    else:
                        results.append(_finalize_module(st))
                    continue

                code_src = _extract_python_code(resp['text'])
                ev = _test_base_module(code_src, st['name']) if st['role'] == 'base' else _test_feature_module(code_src, st['name'], test_bases)
                st['history'].append({
                    'attempt': st['attempt'],
                    'llm_ok': True,
                    'n_pass': ev['n_pass'],
                    'n_total': ev['n_total'],
                    'accepted': ev['accepted'],
                    'error': ev.get('error'),
                    'input_tokens': resp['meta']['input_tokens'],
                    'output_tokens': resp['meta']['output_tokens'],
                    'reasoning_tokens': resp['meta']['reasoning_tokens'],
                    'latency_s': resp['meta']['latency_s'],
                })
                if ev['n_pass'] > st['best_eval']['n_pass'] or (ev['accepted'] and not st['best_eval']['accepted']):
                    st['best_source'] = code_src
                    st['best_eval'] = ev

                err_note = ""
                if not ev["accepted"]:
                    err_note = " | err=" + _summarize_failures(ev).replace("\n", " // ")[:220]
                print(
                    f"[TEST] {tag}: {ev['n_pass']}/{ev['n_total']} accepted={ev['accepted']} "
                    f"(tok={resp['meta']['input_tokens']}+{resp['meta']['output_tokens']}, r={resp['meta']['reasoning_tokens']}, t={resp['meta']['latency_s']}s){err_note}",
                    flush=True,
                )
                if ev["accepted"] or st["attempt"] >= args.max_retries:
                    results.append(_finalize_module(st))
                else:
                    diag = _summarize_failures(ev)
                    st["attempt"] += 1
                    st["prompt"] = (
                        f"{st['base_prompt']}\n\n"
                        f"## Previous Attempt (FAILED {ev['n_pass']}/{ev['n_total']})\n"
                        f"```python\n{code_src}\n```\n\n"
                        f"## Unit Test Failure Diagnostics\n{diag}\n\n"
                        "Please diagnose the root cause (e.g. hardcoded float instead of param name breaking r100 scaling, "
                        "self-intersecting spline/sweep, disconnected union lacking overlap, invalid fillet radius, syntax error, "
                        "or mutating dag when returning False) and return a COMPLETE fixed Python module inside a single ```python``` block."
                    )
                    pending_queue.insert(0, st)
            _fill_pool()

    results.sort(key=lambda r: (0 if r['role'] == 'base' else 1, r['name']))
    wall_s = round(time.monotonic() - t0, 2)
    acc_bases = [r for r in results if r['role'] == 'base' and r.get('accepted')]
    acc_feats = [r for r in results if r['role'] == 'feature' and r.get('accepted')]
    tot_bases = sum(1 for r in results if r['role'] == 'base')
    tot_feats = sum(1 for r in results if r['role'] == 'feature')

    report = {
        'summary': {
            'accepted_bases': len(acc_bases),
            'total_bases': tot_bases,
            'accepted_features': len(acc_feats),
            'total_features': tot_feats,
            'accepted_total': len(acc_bases) + len(acc_feats),
            'total_modules': len(results),
            'wall_time_s': wall_s,
            'llm_usage': client.usage.snapshot(),
            'model': client.model,
            'max_concurrency': args.max_concurrency,
        },
        'modules': results,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'[DONE] {json.dumps(report["summary"])}', flush=True)
    print(f'[REPORT] {REPORT_PATH}', flush=True)


if __name__ == '__main__':
    main()
