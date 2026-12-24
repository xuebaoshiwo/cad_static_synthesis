#!/usr/bin/env python3
"""2-grammar multi-turn Agent smoke test for StructGram-CAD on gm402-4."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.monolithic.registry import normalize_monolithic_to_r100_and_round
from compobrep.llm_client import RelayLLMClient
from structgram.agent_miner import synthesize_grammar_agent
from structgram.oracle import load_grammar_module

OUT_DIR = ROOT / "runs" / "structgram_smoke"
SEEDS_PATH = ROOT / "data" / "leakfree_seeds.json"


def _find_seed(seeds_data: dict, family: str) -> dict:
    for s in seeds_data["seeds"]:
        if s.get("family") == family:
            return s
    raise KeyError(f"Seed family not found: {family}")


def _extract_sample_codes(mod_path: str, grammar_id: str, seeds: tuple[int, ...] = (0, 3)) -> dict[str, dict]:
    mod, _ = load_grammar_module(Path(mod_path))
    samples_dir = OUT_DIR / "sample_scripts"
    samples_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, dict] = {}
    for s in seeds:
        rng = random.Random(s)
        raw_code, lin_params, branch_meta = mod.sample_variant(rng)
        norm_code, norm_res, norm_rep = normalize_monolithic_to_r100_and_round(
            raw_code, list(lin_params), target_radius=100.0, timeout=20.0
        )
        code_file = samples_dir / f"{grammar_id}_seed{s}.py"
        code_file.write_text(norm_code, encoding="utf-8")
        out[f"seed_{s}"] = {
            "path": str(code_file),
            "valid": bool(norm_res.valid),
            "faces": int(norm_res.faces),
            "edges": int(norm_res.edges),
            "r100_rel_err": norm_rep.get("r100_rel_err"),
            "datum_gap": norm_rep.get("datum_origin_gap"),
            "branch_meta": branch_meta,
            "linear_params": list(lin_params),
            "code": norm_code,
        }
    return out


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seeds_data = json.loads(SEEDS_PATH.read_text(encoding="utf-8"))

    seed_thin = _find_seed(seeds_data, "aztechs-gear-box-1")
    seed_t01 = _find_seed(seeds_data, "holder-isitici-1")

    tasks = [
        {
            "grammar_id": "sg_smoke01_thin_flange_plate",
            "regime": "natural",
            "target_tier": None,
            "target_aspect": "thin",
            "seed_uuid": seed_thin["uuid"],
            "seed_family": seed_thin["family"],
            "seed_geo_desc": seed_thin["geo_desc"],
            "seed_code": seed_thin["code"],
            "notes": "Thin flanged mounting bracket / gearbox end-plate family. Keep thickness modest so >=80% variants satisfy min_ext < 0.15.",
        },
        {
            "grammar_id": "sg_smoke02_oblique_hub_manifold",
            "regime": "hard_tier",
            "target_tier": "01_oblique_multi_axis",
            "target_aspect": None,
            "seed_uuid": seed_t01["uuid"],
            "seed_family": seed_t01["family"],
            "seed_geo_desc": seed_t01["geo_desc"],
            "seed_code": seed_t01["code"],
            "notes": "Multi-axis angled industrial hub / manifold housing family. Use genuine tilted cq.Plane faces (computed trig normals at 18-55 deg), beveled cheeks, angled port bosses, and cross-bores so median faces >= 50, h_dir >= 2.10, and oblique_area >= 0.14.",
        },
    ]

    client = RelayLLMClient(
        model="gpt-6.3-astra",
        reasoning_effort="medium",
        max_concurrency=2,
        timeout_s=240.0,
        log_jsonl=OUT_DIR / "llm_log.jsonl",
    )

    def _run_one(task: dict) -> dict:
        return synthesize_grammar_agent(
            task,
            client=client,
            out_dir=OUT_DIR / "grammars",
            max_turns=4,
            m_verify=16,
            max_workers=8,
            max_output_tokens=16000,
        )

    summaries: list[dict] = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_run_one, t) for t in tasks]
        for fut in futs:
            summaries.append(fut.result())

    # Extract seed 0 and seed 3 emitted scripts for visual inspection
    sample_scripts: dict[str, dict] = {}
    for sm in summaries:
        gid = sm["grammar_id"]
        mod_path = sm.get("accepted_path") or str(OUT_DIR / "grammars" / "_failed" / f"{gid}.py")
        if Path(mod_path).is_file():
            try:
                sample_scripts[gid] = _extract_sample_codes(mod_path, gid, seeds=(0, 3))
            except Exception as exc:
                sample_scripts[gid] = {"error": f"{type(exc).__name__}: {exc}"}
        else:
            sample_scripts[gid] = {"error": f"module_not_found:{mod_path}"}

    report = {
        "total_elapsed_s": round(time.monotonic() - t0, 2),
        "total_usage": client.usage.snapshot(),
        "summaries": summaries,
        "sample_scripts": sample_scripts,
    }
    report_path = OUT_DIR / "smoke_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Compact console summary
    print("=== STRUCTGRAM 2-GRAMMAR SMOKE REPORT ===")
    print(f"Elapsed: {report['total_elapsed_s']}s | Total LLM usage: {report['total_usage']}")
    for sm in summaries:
        print(f"\n[{sm['grammar_id']}] accepted={sm['accepted']} accepted_turn={sm['accepted_turn']} best_turn={sm['best_turn']} usage={sm['usage']}")
        for h in sm["turn_history"]:
            m = h["metrics"]
            print(
                f"  T{h['turn']}: passed={h['passed']} failed={h['failed_gates']} | "
                f"valid={m.get('valid')} rt={m.get('step_rt')} noop={m.get('noop_pass')}({m.get('noop_mean_ineff')}) "
                f"dead={m.get('dead_param_rate')} act={m.get('active_edit_rate')} | "
                f"ast={m.get('uniq_ast_ratio')} br={m.get('uniq_branches')} lcp={m.get('mean_pairwise_lcp_frac')} "
                f"iou={m.get('intra_nn_iou32_med')} | f={m.get('median_faces')} ext={m.get('median_min_ext')} "
                f"thin={m.get('thin_rate')} hdir={m.get('median_h_dir')} obl={m.get('median_oblique_area')} "
                f"tier={m.get('tier_hit_rate')} | {h['elapsed_s']}s"
            )
    print(f"\nSaved report: {report_path}")


if __name__ == "__main__":
    main()
