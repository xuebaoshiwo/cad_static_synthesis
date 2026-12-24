#!/usr/bin/env python3
"""Profile 4 real CAD benchmarks and extract strictly leak-free real GrabCAD seeds.

Outputs:
  - /shared/ericd/compobrep_synth_20261224/data/benchmark_profiles.json
  - /shared/ericd/compobrep_synth_20261224/data/benchmark_voxels.npz
  - /shared/ericd/compobrep_synth_20261224/data/leakfree_seeds.json
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(os.environ.get("CAD_SYNTH_ROOT", str(Path(__file__).resolve().parents[1])))
LEADCAD_BASE = Path(os.environ.get("LEADCAD_BASE_ROOT", "/home/ubuntu/ericd/leadcad_base"))
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(LEADCAD_BASE))

from compobrep.descriptors import (
    HARD80_TIERS,
    _coerce_ocp_shape,
    behavior_cell,
    classify_hard80_tiers_detailed,
    compute_oh48_max_iou_matrix,
    extract_brep_descriptors,
    extract_code_descriptors,
    voxelize_32,
)
from leadcad.benchmark.forking import run_forked
from leadcad.benchmark.workspace import family_of

DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DEEPCAD_DIR = Path("/shared/datasets/deepcad")
F360_DIR = Path("/shared/datasets/fusion360_reconstruction")
GRABCAD_CLEAN_DIR = Path("/shared/datasets/grabcad_clean_r100_datum_iou_sum")
NAT_SEL_DIR = Path("/shared/datasets/grabcad_natural_bench1k_20261216/selection")
FRZ_SEL_DIR = Path("/shared/datasets/grabcad_frozen_bench1k_w25_w37_20261217/selection")
H80_V2_DIR = Path("/shared/datasets/grabcad_hard80_v2_20261219")
H80_PREV_SEL_DIR = Path("/shared/datasets/grabcad_hard80_preview_20261218/selection")

WORKERS = 24
STEP_TIMEOUT_S = 20.0
BENCH_SAMPLE_N = 300
SEED = 42

BAD_CODE_SUBSTRS = ("OCP.", "from OCP", "import OCP", "importers", "BRep", "eval(", "exec(")
BAD_FAM_RE = re.compile(
    r"^(part|test|sample|cube|box|model|untitled|assembly|body|solid|new|tmp|temp|"
    r"noname|cad|step|piece|component|shape|object|design|demo|proj|project|file|"
    r"a|b|c|x|y|z)?[-_0-9]*$",
    re.I,
)
WEIRD_NAME_RE = re.compile(
    r"(logo|text|font|sign\b|letter|emoji|coin|medal|keychain|ornament|statue|figurine|"
    r"minecraft|pokemon|skull|dragon|anime|toy\b|chess|trophy|vase|pendant|bracelet|earring|"
    r"guitar|sword|knife|dagger|gun\b|rifle|pistol|revolver|christmas|halloween|star-?wars|"
    r"iron-?man|batman|marvel|lego|dice|fidget|minion|pikachu|darth|yoda|ironman|spiderman|"
    r"badge|emblem|ring-|wedding|jewelry|necklace|mask\b|cosplay|bust\b|sculpture|angry-?bird|"
    r"cartoon|character|avatar|doll|bunny|cat-|dog-|bear-|animal|flower|rose-|heart-|angel|devil|"
    r"children-?s-?slide|playground|jukebox|meme|superman|avengers|gundam|naruto|disney|mickey|"
    r"barbie|santa|snowman|pumpkin|cinema-chair|perfume)",
    re.I,
)

GEO_QUANTILE_KEYS = [
    "faces", "edges", "n_inner_wires", "min_ext", "solid_fill", "cube_fill",
    "t_eff", "n_stypes", "curved_ratio", "ff_faces", "torus_faces",
    "ff_area", "curved_area", "oblique_area", "n_dirs", "h_dir", "dom_axis", "ff_edge",
]
CODE_QUANTILE_KEYS = [
    "lines", "nonempty_lines", "chars", "syntax_tokens", "raw_syntax_tokens",
    "op_count", "n_bools", "n_ax",
]
DESC_MATRIX_KEYS = GEO_QUANTILE_KEYS


# --------------------------------------------------------------------------- worker helpers

def _analyze_step_and_voxel(step_path: str) -> dict[str, Any]:
    shape = _coerce_ocp_shape(step_path)
    if shape is None:
        return {"ok": False, "reason": "step_read_failed"}
    geo = extract_brep_descriptors(shape)
    if geo is None:
        return {"ok": False, "reason": "brep_invalid_or_multisolid"}
    grid = voxelize_32(shape)
    if grid is None or int(grid.sum()) == 0:
        return {"ok": False, "reason": "voxel_failed", "geo": geo}
    return {"ok": True, "geo": geo, "packed": np.packbits(grid.reshape(-1))}


def _analyze_step_only(step_path: str) -> dict[str, Any]:
    geo = extract_brep_descriptors(step_path)
    if geo is None:
        return {"ok": False, "reason": "brep_invalid_or_multisolid"}
    return {"ok": True, "geo": geo}


def _worker_init() -> None:
    # Warm up heavy imports before per-case fork
    try:
        import OCP.STEPControl  # noqa: F401
        import trimesh  # noqa: F401
        import scipy.ndimage  # noqa: F401
    except Exception:
        pass


def _process_bench_item(item: dict[str, Any]) -> dict[str, Any]:
    step_path = item["step_path"]
    outcome = run_forked(_analyze_step_and_voxel, step_path, STEP_TIMEOUT_S)
    res: dict[str, Any] = {
        "benchmark": item["benchmark"],
        "id": item["id"],
        "step_path": step_path,
        "code_path": item.get("code_path"),
    }
    if not outcome.ok:
        res["ok"] = False
        res["reason"] = outcome.error or "fork_error"
        return res
    val = outcome.value
    if not val.get("ok"):
        res["ok"] = False
        res["reason"] = val.get("reason", "unknown")
        return res

    res["ok"] = True
    res["geo"] = val["geo"]
    res["packed"] = val["packed"]

    code_path = item.get("code_path")
    if code_path and Path(code_path).is_file():
        code_str = Path(code_path).read_text(encoding="utf-8", errors="replace")
        cd = extract_code_descriptors(code_str)
        # Keep summary without huge bigram list in JSON profile
        res["code"] = cd
        tiers = classify_hard80_tiers_detailed(val["geo"], cd)
        res["strict_tiers"] = tiers["strict_tiers"]
        res["geo_tiers"] = tiers["geo_tiers"]
        res["cell"] = list(behavior_cell(val["geo"], cd))
    return res


def _process_seed_step(item: dict[str, Any]) -> dict[str, Any]:
    outcome = run_forked(_analyze_step_only, item["step_path"], STEP_TIMEOUT_S)
    if not outcome.ok:
        return {"uuid": item["uuid"], "ok": False, "reason": outcome.error}
    val = outcome.value
    if not val.get("ok"):
        return {"uuid": item["uuid"], "ok": False, "reason": val.get("reason", "brep_failed")}
    return {"uuid": item["uuid"], "ok": True, "geo": val["geo"]}


# --------------------------------------------------------------------------- stats helpers

def _quantiles(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "min": round(float(np.min(arr)), 5),
        "p10": round(float(np.percentile(arr, 10)), 5),
        "p25": round(float(np.percentile(arr, 25)), 5),
        "p50": round(float(np.percentile(arr, 50)), 5),
        "p75": round(float(np.percentile(arr, 75)), 5),
        "p90": round(float(np.percentile(arr, 90)), 5),
        "max": round(float(np.max(arr)), 5),
        "mean": round(float(np.mean(arr)), 5),
    }


def _summarize_benchmark(name: str, items: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    attempted = len(items)
    fail_reasons = Counter(r["reason"] for r in items if not r["ok"])
    ok_rows = [r for r in items if r["ok"]]
    n_ok = len(ok_rows)

    geo_stats = {
        k: _quantiles([float(r["geo"][k]) for r in ok_rows])
        for k in GEO_QUANTILE_KEYS
    }
    aspect_counts = dict(Counter(r["geo"]["aspect_bucket"] for r in ok_rows))

    # Surface type share across faces and case presence
    surf_names = ("plane", "cylinder", "cone", "sphere", "torus", "bspline", "bezier", "other")
    total_faces = sum(r["geo"]["faces"] for r in ok_rows)
    surf_face_frac = {}
    surf_case_frac = {}
    for idx, sn in enumerate(surf_names):
        cnt = sum(r["geo"]["surf_hist"][idx] for r in ok_rows)
        cases = sum(1 for r in ok_rows if r["geo"]["surf_hist"][idx] > 0)
        surf_face_frac[sn] = round(cnt / max(total_faces, 1), 5)
        surf_case_frac[sn] = round(cases / max(n_ok, 1), 5)

    # Internal O_h-48 max IoU32 NN stats
    nn_stats: dict[str, Any] = {}
    if n_ok >= 2:
        packed = np.stack([r["packed"] for r in ok_rows], axis=0)
        iou_mat = compute_oh48_max_iou_matrix(packed, packed, chunk_a=32)
        np.fill_diagonal(iou_mat, -1.0)
        nn = iou_mat.max(axis=1)
        upper = iou_mat[np.triu_indices(n_ok, k=1)]
        nn_stats = {
            "nn_max_iou32_48": _quantiles(nn.tolist()),
            "pairwise_max_iou32_48": round(float(np.max(upper)), 5),
            "pairwise_p99_iou32_48": round(float(np.percentile(upper, 99)), 5),
        }

    summary: dict[str, Any] = {
        "benchmark": name,
        "counts": {
            "attempted": attempted,
            "ok": n_ok,
            "failed": attempted - n_ok,
            "ok_rate": round(n_ok / max(attempted, 1), 5),
            "fail_reasons": dict(fail_reasons),
        },
        "aspect_counts": aspect_counts,
        "surf_face_fraction": surf_face_frac,
        "surf_case_presence": surf_case_frac,
        "geo_quantiles": geo_stats,
        "internal_diversity": nn_stats,
    }

    code_rows = [r for r in ok_rows if "code" in r]
    if code_rows:
        nc = len(code_rows)
        summary["code_quantiles"] = {
            k: _quantiles([float(r["code"][k]) for r in code_rows])
            for k in CODE_QUANTILE_KEYS
        }
        api_doc = Counter()
        api_calls = Counter()
        strict_hits = Counter()
        geo_hits = Counter()
        cell_counts = Counter()
        ast_hashes = set()
        for r in code_rows:
            cd = r["code"]
            ast_hashes.add(cd["canonical_ast_hash"])
            for op, cnt in cd["ops"].items():
                api_doc[op] += 1
                api_calls[op] += cnt
            for t in r.get("strict_tiers", []):
                strict_hits[t] += 1
            for t in r.get("geo_tiers", []):
                geo_hits[t] += 1
            if "cell" in r:
                cell_counts["|".join(r["cell"])] += 1

        summary["api_doc_freq"] = {
            op: round(cnt / nc, 5) for op, cnt in api_doc.most_common()
        }
        summary["api_call_counts"] = dict(api_calls.most_common())
        summary["code_flags_rate"] = {
            "has_rot": round(sum(1 for r in code_rows if r["code"]["has_rot"]) / nc, 5),
            "has_def": round(sum(1 for r in code_rows if r["code"]["has_def"]) / nc, 5),
            "has_for": round(sum(1 for r in code_rows if r["code"]["has_for"]) / nc, 5),
            "has_sketch": round(sum(1 for r in code_rows if r["code"]["has_sketch"]) / nc, 5),
            "has_comments": round(sum(1 for r in code_rows if r["code"]["has_comments"]) / nc, 5),
            "has_build_part": round(sum(1 for r in code_rows if r["code"]["has_build_part"]) / nc, 5),
        }
        summary["strict_hard80_tier_hits"] = {t: int(strict_hits.get(t, 0)) for t in HARD80_TIERS}
        summary["strict_hard80_any_count"] = int(sum(1 for r in code_rows if r.get("strict_tiers")))
        summary["strict_hard80_any_rate"] = round(summary["strict_hard80_any_count"] / nc, 5)
        summary["geo_hard80_tier_hits"] = {t: int(geo_hits.get(t, 0)) for t in HARD80_TIERS}
        summary["geo_hard80_any_count"] = int(sum(1 for r in code_rows if r.get("geo_tiers")))
        summary["geo_hard80_any_rate"] = round(summary["geo_hard80_any_count"] / nc, 5)
        summary["unique_canonical_ast_hashes"] = int(len(ast_hashes))
        summary["unique_behavior_cells"] = int(len(cell_counts))
        summary["behavior_cell_counts"] = dict(cell_counts.most_common())

    return summary, ok_rows


# --------------------------------------------------------------------------- benchmark loaders

def _load_benchmark_tasks(rng: random.Random) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 1. DeepCAD (300 random ok single-solid STEPs)
    dc_rows = [
        json.loads(ln) for ln in (DEEPCAD_DIR / "test_manifest.jsonl").open(encoding="utf-8") if ln.strip()
    ]
    dc_ok = [r for r in dc_rows if r.get("status") == "ok" and r.get("solids") == 1]
    dc_pick = rng.sample(dc_ok, min(BENCH_SAMPLE_N, len(dc_ok)))
    for r in dc_pick:
        tasks.append({
            "benchmark": "deepcad",
            "id": str(r["id"]),
            "step_path": str(DEEPCAD_DIR / r["step"]),
            "code_path": None,
        })

    # 2. Fusion360 (300 random ok single-solid STEPs)
    f3_rows = [
        json.loads(ln) for ln in (F360_DIR / "test_manifest.jsonl").open(encoding="utf-8") if ln.strip()
    ]
    f3_ok = [r for r in f3_rows if r.get("status") == "ok" and r.get("solids") == 1]
    f3_pick = rng.sample(f3_ok, min(BENCH_SAMPLE_N, len(f3_ok)))
    for r in f3_pick:
        tasks.append({
            "benchmark": "fusion360",
            "id": str(r["id"]),
            "step_path": str(F360_DIR / r["step"]),
            "code_path": None,
        })

    # 3. GrabCAD Natural (300 random cases)
    nat_rows = [
        json.loads(ln) for ln in (NAT_SEL_DIR / "bench.jsonl").open(encoding="utf-8") if ln.strip()
    ]
    nat_pick = rng.sample(nat_rows, min(BENCH_SAMPLE_N, len(nat_rows)))
    for r in nat_pick:
        uuid = r["uuid"]
        step_p = r.get("gt_step") or str(GRABCAD_CLEAN_DIR / "cases" / uuid / f"{uuid}.step")
        code_p = r.get("code_path") or str(GRABCAD_CLEAN_DIR / "cases" / uuid / f"{uuid}.py")
        tasks.append({
            "benchmark": "grabcad_natural",
            "id": uuid,
            "step_path": step_p,
            "code_path": code_p,
        })

    # 4. GrabCAD Hard-80 v2 (ALL 80 cases)
    h80_sel = json.loads((H80_V2_DIR / "selected_80_v2.json").read_text(encoding="utf-8"))
    h80_bench_map = {}
    bench_p = H80_V2_DIR / "selection" / "bench.jsonl"
    if bench_p.is_file():
        for ln in bench_p.open(encoding="utf-8"):
            if ln.strip():
                br = json.loads(ln)
                h80_bench_map[br["uuid"]] = br
    for r in h80_sel:
        uuid = r["uuid"]
        br = h80_bench_map.get(uuid, {})
        step_p = br.get("gt_step") or str(GRABCAD_CLEAN_DIR / "cases" / uuid / f"{uuid}.step")
        code_p = br.get("code_path") or str(GRABCAD_CLEAN_DIR / "cases" / uuid / f"{uuid}.py")
        tasks.append({
            "benchmark": "grabcad_hard80",
            "id": uuid,
            "step_path": step_p,
            "code_path": code_p,
        })

    return tasks


# --------------------------------------------------------------------------- leak-free seed extraction

def _code_is_clean_text(code: str) -> bool:
    return not any(bad in code for bad in BAD_CODE_SUBSTRS)


def _extract_leakfree_seeds(pool: Pool, rng: random.Random) -> dict[str, Any]:
    print("[seeds] Loading forbidden UUIDs/families and train_allowed_uuids...", flush=True)
    train_allowed = set(json.loads((NAT_SEL_DIR / "train_allowed_uuids.json").read_text(encoding="utf-8")))

    forbidden_uuids: set[str] = set()
    forbidden_families: set[str] = set()
    source_counts: dict[str, dict[str, int]] = {}

    def _add_jsonl(label: str, path: Path) -> None:
        u_cnt = f_cnt = 0
        for ln in path.open(encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            if "uuid" in r:
                forbidden_uuids.add(r["uuid"])
                u_cnt += 1
            if "family" in r and r["family"]:
                forbidden_families.add(r["family"])
                f_cnt += 1
            elif "sample_basename" in r and r["sample_basename"]:
                forbidden_families.add(family_of(r["sample_basename"]))
                f_cnt += 1
        source_counts[label] = {"uuids": u_cnt, "families": f_cnt}

    def _add_json_list_uuids(label: str, path: Path) -> set[str]:
        uuids = set(json.loads(path.read_text(encoding="utf-8")))
        forbidden_uuids.update(uuids)
        source_counts[label] = {"uuids": len(uuids), "families": 0}
        return uuids

    _add_jsonl("natural_bench", NAT_SEL_DIR / "bench.jsonl")
    _add_jsonl("natural_stress", NAT_SEL_DIR / "stress_bench.jsonl")
    nat_q = _add_json_list_uuids("natural_quarantine", NAT_SEL_DIR / "quarantine_uuids.json")

    _add_jsonl("frozen_bench", FRZ_SEL_DIR / "bench.jsonl")
    _add_jsonl("frozen_stress", FRZ_SEL_DIR / "stress_bench.jsonl")
    frz_q = _add_json_list_uuids("frozen_quarantine", FRZ_SEL_DIR / "quarantine_uuids.json")

    _add_jsonl("hard80_preview", H80_PREV_SEL_DIR / "bench.jsonl")

    h80_v2 = json.loads((H80_V2_DIR / "selected_80_v2.json").read_text(encoding="utf-8"))
    for r in h80_v2:
        forbidden_uuids.add(r["uuid"])
        forbidden_families.add(r["family"])
    source_counts["hard80_v2"] = {"uuids": len(h80_v2), "families": len({r["family"] for r in h80_v2})}

    # Stream manifest.jsonl once to:
    # (a) resolve families for quarantine UUIDs so family exclusion covers quarantined assemblies too
    # (b) collect clean leak-free natural seed candidates
    all_q = nat_q | frz_q
    q_fams_resolved = 0
    nat_candidates: list[dict[str, Any]] = []
    manifest_path = GRABCAD_CLEAN_DIR / "manifest.jsonl"
    print("[seeds] Scanning grabcad_clean manifest.jsonl...", flush=True)
    with manifest_path.open(encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            uuid = r["case_id"]
            sb = r.get("sample_basename", "")
            fam = family_of(sb)
            if uuid in all_q:
                forbidden_families.add(fam)
                q_fams_resolved += 1
                continue
            if uuid not in train_allowed or uuid in forbidden_uuids:
                continue
            if len(fam) < 4 or BAD_FAM_RE.match(fam) or WEIRD_NAME_RE.search(fam) or WEIRD_NAME_RE.search(uuid):
                continue
            nat_candidates.append({
                "uuid": uuid,
                "family": fam,
                "pipeline": r.get("pipeline", ""),
                "code_path": str(GRABCAD_CLEAN_DIR / r["code"]),
                "step_path": str(GRABCAD_CLEAN_DIR / r["step"]),
            })

    # Now filter nat_candidates by resolved forbidden_families (including quarantine families)
    nat_candidates = [c for c in nat_candidates if c["family"] not in forbidden_families]
    print(f"[seeds] Resolved {q_fams_resolved} quarantine UUID->family entries; "
          f"total forbidden_uuids={len(forbidden_uuids)}, forbidden_families={len(forbidden_families)}; "
          f"eligible natural pool={len(nat_candidates)}", flush=True)

    # Shuffle and inspect a generous subset for clean concise natural scripts (30 <= lines <= 130, chars <= 4200)
    rng.shuffle(nat_candidates)
    nat_screened: list[dict[str, Any]] = []
    seen_nat_fams: set[str] = set()
    target_ops = (
        "revolve", "fillet", "chamfer", "hole", "cbore/cskHole",
        "slot2D", "intersect", "polarArray", "rarray", "mirror",
    )
    for c in nat_candidates:
        if len(nat_screened) >= 360:
            break
        if c["family"] in seen_nat_fams:
            continue
        cp = Path(c["code_path"])
        sp = Path(c["step_path"])
        if not cp.is_file() or not sp.is_file():
            continue
        code = cp.read_text(encoding="utf-8", errors="replace")
        n_lines = len(code.splitlines())
        if not (30 <= n_lines <= 130) or len(code) > 4200:
            continue
        if not _code_is_clean_text(code):
            continue
        cd = extract_code_descriptors(code)
        if not cd["parse_ok"] or cd["op_count"] < 4:
            continue
        has_plane = "cq.Plane(" in code
        has_core_op = has_plane or any(op in cd["ops"] for op in target_ops)
        if not has_core_op:
            continue
        c_rec = dict(c)
        c_rec["code"] = code
        c_rec["code_desc"] = cd
        c_rec["has_plane"] = has_plane
        nat_screened.append(c_rec)
        seen_nat_fams.add(c["family"])

    print(f"[seeds] Screened {len(nat_screened)} clean natural seed candidates; validating B-Rep...", flush=True)
    nat_geo_res = pool.map(_process_seed_step, nat_screened, chunksize=4)
    nat_valid: list[dict[str, Any]] = []
    for c_rec, gres in zip(nat_screened, nat_geo_res):
        if gres.get("ok"):
            c_rec["geo_desc"] = gres["geo"]
            nat_valid.append(c_rec)
    print(f"[seeds] Valid single-solid natural candidates: {len(nat_valid)}", flush=True)

    # Greedy stratified selection of 24 natural seeds across aspect (8/8/8) & core ops
    nat_selected: list[dict[str, Any]] = []
    used_uuids: set[str] = set()
    used_fams: set[str] = set()
    asp_counts = Counter()
    op_cov = Counter()
    CORE_KEYS = [
        "revolve", "fillet", "chamfer", "hole", "cbore/cskHole",
        "slot2D", "intersect", "plane", "polarArray", "rarray", "mirror",
    ]

    def _core_tags(c_rec: dict[str, Any]) -> set[str]:
        tags = {k for k in CORE_KEYS if k != "plane" and k in c_rec["code_desc"]["ops"]}
        if c_rec.get("has_plane"):
            tags.add("plane")
        return tags

    for _ in range(24):
        best_c = None
        best_score = -1e9
        for c_rec in nat_valid:
            if c_rec["uuid"] in used_uuids or c_rec["family"] in used_fams:
                continue
            asp = c_rec["geo_desc"]["aspect_bucket"]
            asp_bonus = 3.0 if asp_counts[asp] < 8 else -1.5
            tags = _core_tags(c_rec)
            # Strongly reward under-represented core ops
            cov_bonus = sum(1.8 / (1.0 + op_cov[t]) for t in tags)
            # Prefer clean, readable mid-length code
            lines = c_rec["code_desc"]["lines"]
            len_bonus = 0.6 if 40 <= lines <= 105 else 0.2
            op_bonus = 0.15 * min(len(tags), 5)
            score = asp_bonus + cov_bonus + len_bonus + op_bonus
            if score > best_score:
                best_score = score
                best_c = c_rec
        if best_c is None:
            break
        used_uuids.add(best_c["uuid"])
        used_fams.add(best_c["family"])
        asp_counts[best_c["geo_desc"]["aspect_bucket"]] += 1
        for t in _core_tags(best_c):
            op_cov[t] += 1
        nat_selected.append(best_c)

    print(f"[seeds] Selected {len(nat_selected)} natural seeds: aspects={dict(asp_counts)}, op_cov={dict(op_cov)}", flush=True)

    # Hard-Tier seeds: 3 per each of the 8 Hard-80 v2 tiers from stage2_broad.json
    stage2 = json.loads((H80_V2_DIR / "stage2_broad.json").read_text(encoding="utf-8"))
    s2_clean = [
        r for r in stage2
        if r["uuid"] in train_allowed
        and r["uuid"] not in forbidden_uuids
        and r["family"] not in forbidden_families
    ]
    print(f"[seeds] stage2_broad total={len(stage2)}, leak-free eligible={len(s2_clean)}", flush=True)

    # Match exact strict predicates from descriptors.py (using stage2_broad metrics directly)
    from compobrep.descriptors import _eval_hard80_predicates

    hard_tier_pools: dict[str, list[dict[str, Any]]] = {t: [] for t in HARD80_TIERS}
    for r in s2_clean:
        uuid = r["uuid"]
        cp = GRABCAD_CLEAN_DIR / "cases" / uuid / f"{uuid}.py"
        sp = GRABCAD_CLEAN_DIR / "cases" / uuid / f"{uuid}.step"
        if not cp.is_file() or not sp.is_file():
            continue
        code = cp.read_text(encoding="utf-8", errors="replace")
        if not _code_is_clean_text(code):
            continue
        strict_t = _eval_hard80_predicates(r, strict=True)
        if not strict_t:
            continue
        n_lines = len(code.splitlines())
        n_chars = len(code)
        concise = (n_lines <= 180 and n_chars <= 6500)
        rec = {
            "uuid": uuid,
            "family": r["family"],
            "pipeline": r.get("pipeline", ""),
            "code_path": str(cp),
            "step_path": str(sp),
            "code": code,
            "lines": n_lines,
            "chars": n_chars,
            "concise": concise,
            "cq": int(r.get("cq", 0)),
            "struct": int(r.get("struct", 0)),
            "h_dir": float(r.get("h_dir", 0.0)),
            "strict_tiers_s2": strict_t,
        }
        for t in strict_t:
            hard_tier_pools[t].append(rec)

    # Sort each tier: prefer concise (lines<=180, chars<=6500), then higher cq+struct, then shorter chars
    for t in HARD80_TIERS:
        hard_tier_pools[t].sort(
            key=lambda x: (0 if x["concise"] else 1, -(x["cq"] + x["struct"]), x["chars"])
        )
        print(
            f"[seeds]   tier {t:25s}: {len(hard_tier_pools[t]):4d} leak-free candidates "
            f"({sum(x['concise'] for x in hard_tier_pools[t]):3d} concise)",
            flush=True,
        )

    # Pick 3 unique-family valid seeds per tier (pick rarest tiers first!)
    tier_order = sorted(HARD80_TIERS, key=lambda t: len(hard_tier_pools[t]))
    hard_selected: list[dict[str, Any]] = []
    tier_counts = Counter()

    for t in tier_order:
        picked = 0
        # Test top candidates in batches for valid single-solid B-Rep
        cands = [x for x in hard_tier_pools[t] if x["uuid"] not in used_uuids and x["family"] not in used_fams]
        for start in range(0, min(len(cands), 40), 8):
            if picked >= 3:
                break
            batch = [x for x in cands[start:start + 8] if x["uuid"] not in used_uuids and x["family"] not in used_fams]
            if not batch:
                continue
            gres_list = pool.map(_process_seed_step, batch, chunksize=1)
            for rec, gres in zip(batch, gres_list):
                if picked >= 3:
                    break
                if rec["uuid"] in used_uuids or rec["family"] in used_fams:
                    continue
                if not gres.get("ok"):
                    continue
                cd = extract_code_descriptors(rec["code"])
                if not cd["parse_ok"]:
                    continue
                tiers_now = classify_hard80_tiers_detailed(gres["geo"], cd)
                if t not in tiers_now["strict_tiers"]:
                    continue
                rec["geo_desc"] = gres["geo"]
                rec["code_desc"] = cd
                rec["target_tier"] = t
                rec["strict_tiers"] = tiers_now["strict_tiers"]
                rec["geo_tiers"] = tiers_now["geo_tiers"]
                used_uuids.add(rec["uuid"])
                used_fams.add(rec["family"])
                hard_selected.append(rec)
                tier_counts[t] += 1
                picked += 1

    # Re-sort hard_selected by canonical tier order
    tier_rank = {t: i for i, t in enumerate(HARD80_TIERS)}
    hard_selected.sort(key=lambda x: (tier_rank[x["target_tier"]], x["chars"]))

    # Serialize seeds cleanly
    def _serialize_seed(rec: dict[str, Any], seed_group: str, target_tier: str) -> dict[str, Any]:
        cd = rec["code_desc"]
        gd = rec["geo_desc"]
        tiers = classify_hard80_tiers_detailed(gd, cd)
        cd_summary = {k: v for k, v in cd.items() if k != "op_bigrams"}
        cd_summary["n_op_bigrams"] = len(cd.get("op_bigrams", []))
        return {
            "seed_group": seed_group,
            "target_tier": target_tier,
            "uuid": rec["uuid"],
            "family": rec["family"],
            "pipeline": rec.get("pipeline", ""),
            "code_path": rec["code_path"],
            "step_path": rec["step_path"],
            "concise_flag": bool(cd["lines"] <= 180 and cd["chars"] <= 6500),
            "strict_tiers": tiers["strict_tiers"],
            "geo_tiers": tiers["geo_tiers"],
            "behavior_cell": list(behavior_cell(gd, cd)),
            "geo_desc": gd,
            "code_desc": cd_summary,
            "code": rec["code"],
        }

    seeds_out = (
        [_serialize_seed(r, "natural", "natural") for r in nat_selected]
        + [_serialize_seed(r, "hard_tier", r["target_tier"]) for r in hard_selected]
    )

    # Explicit independent leakage audit
    seed_uuids = [s["uuid"] for s in seeds_out]
    seed_fams = [s["family"] for s in seeds_out]
    overlap_uuids = sorted(set(seed_uuids) & forbidden_uuids)
    overlap_families = sorted(set(seed_fams) & forbidden_families)
    not_in_allowed = sorted(set(seed_uuids) - train_allowed)
    dup_uuids = len(seed_uuids) - len(set(seed_uuids))
    dup_fams = len(seed_fams) - len(set(seed_fams))

    audit = {
        "n_natural_seeds": len(nat_selected),
        "n_hard_tier_seeds": len(hard_selected),
        "n_total_seeds": len(seeds_out),
        "natural_aspect_counts": dict(asp_counts),
        "natural_core_op_coverage": dict(op_cov),
        "hard_tier_counts": {t: int(tier_counts.get(t, 0)) for t in HARD80_TIERS},
        "hard_concise_count": int(sum(1 for s in seeds_out if s["seed_group"] == "hard_tier" and s["concise_flag"])),
        "forbidden_sources": source_counts,
        "quarantine_families_resolved": q_fams_resolved,
        "total_forbidden_uuids": len(forbidden_uuids),
        "total_forbidden_families": len(forbidden_families),
        "overlap_uuids": len(overlap_uuids),
        "overlap_families": len(overlap_families),
        "not_in_train_allowed": len(not_in_allowed),
        "duplicate_seed_uuids": dup_uuids,
        "duplicate_seed_families": dup_fams,
        "leak_free_passed": (
            len(overlap_uuids) == 0
            and len(overlap_families) == 0
            and len(not_in_allowed) == 0
            and dup_uuids == 0
            and dup_fams == 0
        ),
    }

    return {"leakage_audit": audit, "seeds": seeds_out}


# --------------------------------------------------------------------------- main

def main() -> None:
    t0 = time.time()
    rng = random.Random(SEED)
    tasks = _load_benchmark_tasks(rng)
    print(f"[bench] Total benchmark tasks: {len(tasks)} "
          f"({dict(Counter(t['benchmark'] for t in tasks))})", flush=True)

    seeds_only = "--seeds-only" in sys.argv
    with Pool(processes=WORKERS, initializer=_worker_init) as pool:
        if not seeds_only:
            results = pool.map(_process_bench_item, tasks, chunksize=4)
            print(f"[bench] Done profiling benchmarks in {time.time() - t0:.1f}s", flush=True)

            # Group by benchmark
            by_bench: dict[str, list[dict[str, Any]]] = {}
            for r in results:
                by_bench.setdefault(r["benchmark"], []).append(r)

            profiles: dict[str, Any] = {
                "meta": {
                    "seed": SEED,
                    "workers": WORKERS,
                    "step_timeout_s": STEP_TIMEOUT_S,
                    "target_sample_n": BENCH_SAMPLE_N,
                    "desc_matrix_keys": DESC_MATRIX_KEYS,
                },
                "benchmarks": {},
            }
            npz_dict: dict[str, np.ndarray] = {
                "desc_keys": np.array(DESC_MATRIX_KEYS),
            }
            all_bench, all_ids, all_packed, all_desc = [], [], [], []
            for bname in ("deepcad", "fusion360", "grabcad_natural", "grabcad_hard80"):
                b_items = by_bench.get(bname, [])
                summary, ok_rows = _summarize_benchmark(bname, b_items)
                profiles["benchmarks"][bname] = summary
                print(
                    f"[bench] {bname:16s}: ok={summary['counts']['ok']}/{summary['counts']['attempted']} "
                    f"fails={summary['counts']['fail_reasons']}",
                    flush=True,
                )
                if ok_rows:
                    packed_b = np.stack([r["packed"] for r in ok_rows], axis=0)
                    desc_b = np.array(
                        [[float(r["geo"][k]) for k in DESC_MATRIX_KEYS] for r in ok_rows],
                        dtype=np.float32,
                    )
                    ids_b = np.array([r["id"] for r in ok_rows])
                    npz_dict[f"{bname}_packed"] = packed_b
                    npz_dict[f"{bname}_desc"] = desc_b
                    npz_dict[f"{bname}_ids"] = ids_b
                    all_bench.extend([bname] * len(ok_rows))
                    all_ids.extend([r["id"] for r in ok_rows])
                    all_packed.append(packed_b)
                    all_desc.append(desc_b)

            if all_packed:
                npz_dict["benchmark"] = np.array(all_bench)
                npz_dict["ids"] = np.array(all_ids)
                npz_dict["packed_grids"] = np.concatenate(all_packed, axis=0)
                npz_dict["desc_matrix"] = np.concatenate(all_desc, axis=0)

            prof_path = DATA_DIR / "benchmark_profiles.json"
            npz_path = DATA_DIR / "benchmark_voxels.npz"
            prof_path.write_text(json.dumps(profiles, indent=2), encoding="utf-8")
            np.savez_compressed(npz_path, **npz_dict)
            print(f"[bench] Saved {prof_path} and {npz_path}", flush=True)

        # Extract leak-free seeds
        t1 = time.time()
        seeds_payload = _extract_leakfree_seeds(pool, rng)
        seeds_path = DATA_DIR / "leakfree_seeds.json"
        seeds_path.write_text(json.dumps(seeds_payload, indent=2), encoding="utf-8")
        print(f"[seeds] Done in {time.time() - t1:.1f}s -> {seeds_path}", flush=True)
        print(f"[seeds] Leakage audit: {json.dumps(seeds_payload['leakage_audit'], indent=2)}", flush=True)

    print(f"[all] Finished in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
