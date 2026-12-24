#!/usr/bin/env python3
"""Compare multiple evaluated synthetic CAD generation arms side-by-side.

Loads eval.json and gen_stats.json from each specified arm directory and writes
a structured JSON summary plus a Markdown comparison table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


BENCHMARKS = ("deepcad", "fusion360", "grabcad_natural", "grabcad_hard80")

HARD80_TIERS = (
    "01_oblique_multi_axis",
    "02_freeform_loft_spline",
    "03_sweep_torus_manifold",
    "04_revolve_spoked_hub",
    "05_shell_cavity_housing",
    "06_multiview_sculpt",
    "07_prismatic_3axis_mech",
    "08_hybrid_rare_ops",
)

KEY_RARE_OPS = (
    "loft",
    "sweep",
    "shell",
    "revolve",
    "spline",
    "fillet",
    "chamfer",
    "intersect",
    "mirror",
    "Plane",
)


def _get(d: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def extract_arm_metrics(arm_dir: Path) -> Dict[str, Any]:
    eval_path = arm_dir / "eval.json"
    if not eval_path.exists():
        raise FileNotFoundError(f"Missing eval.json in {arm_dir}")
    ev = _load_json(eval_path)

    gen_stats_path = arm_dir / "gen_stats.json"
    gs = _load_json(gen_stats_path) if gen_stats_path.exists() else {}
    gs_ev = ev.get("gen_stats_summary") or {}

    arm_name = ev.get("arm") or gs.get("arm") or arm_dir.name
    n_samples = ev.get("n_samples")

    # Prefer gen_stats.json when available, fall back to eval.json's summary
    yield_rate = gs.get("yield_rate", gs_ev.get("yield_rate"))
    sps_per_core = gs.get(
        "samples_per_sec_per_core", gs_ev.get("samples_per_sec_per_core")
    )
    sps_total = gs.get("samples_per_sec_total", gs_ev.get("samples_per_sec_total"))
    attempted_n = gs.get("attempted_n", gs_ev.get("attempted_n"))
    accepted_n = gs.get("accepted_n", n_samples)
    wall_time_s = gs.get("wall_time_s", gs_ev.get("wall_time_s"))
    workers = gs.get("workers", gs_ev.get("workers"))

    compliance = {
        "yield_rate": yield_rate,
        "accepted_n": accepted_n,
        "attempted_n": attempted_n,
        "wall_time_s": wall_time_s,
        "workers": workers,
        "sps_total": sps_total,
        "sps_per_core": sps_per_core,
        "r100_rel_err_med": _get(ev, "compliance", "r100_rel_err", "median"),
        "r100_rel_err_p95": _get(ev, "compliance", "r100_rel_err", "p95"),
        "r100_rel_err_max": _get(ev, "compliance", "r100_rel_err", "max"),
        "datum_gap_med": _get(ev, "compliance", "datum_gap", "median"),
        "datum_gap_max": _get(ev, "compliance", "datum_gap", "max"),
        "deco_clean_rate": _get(ev, "compliance", "deco_clean_rate"),
        "step_roundtrip_pass": _get(ev, "compliance", "step_roundtrip", "pass_rate"),
        "step_roundtrip_n": _get(ev, "compliance", "step_roundtrip", "n_tested"),
        "noop_official_pass": _get(
            ev, "compliance", "cadquery_noop_sandbox", "pass_official_rate"
        ),
        "noop_strict_pass": _get(
            ev, "compliance", "cadquery_noop_sandbox", "pass_strict_rate"
        ),
        "noop_mean_score": _get(
            ev, "compliance", "cadquery_noop_sandbox", "weighted_ineffective", "mean"
        ),
        "noop_n": _get(ev, "compliance", "cadquery_noop_sandbox", "n_tested"),
        "active_edit_rate": _get(ev, "compliance", "editability", "active_edit_rate"),
        "dead_param_rate": _get(ev, "compliance", "editability", "dead_param_rate"),
        "all_active_rate": _get(ev, "compliance", "editability", "all_active_rate"),
        "editability_n": _get(ev, "compliance", "editability", "n_tested"),
    }

    diversity = {
        "uniq_ast_hashes": _get(ev, "code_realism", "uniq_ast_hashes"),
        "uniq_ast_ratio": _get(ev, "code_realism", "uniq_ast_ratio"),
        "uniq_op_sets": _get(ev, "code_realism", "uniq_op_sets"),
        "op_bigram_entropy": _get(ev, "code_realism", "op_bigram_entropy"),
        "uniq_behavior_cells": _get(ev, "geo_diversity", "uniq_behavior_cells"),
        "behavior_cell_entropy": _get(ev, "geo_diversity", "behavior_cell_entropy"),
        "vendi_desc": _get(ev, "geo_diversity", "vendi_desc"),
        "vendi_iou": _get(ev, "geo_diversity", "vendi_iou"),
        "nn_iou32_med": _get(ev, "geo_diversity", "nn_oh48_iou", "median"),
        "nn_iou32_mean": _get(ev, "geo_diversity", "nn_oh48_iou", "mean"),
        "nn_iou32_p90": _get(ev, "geo_diversity", "nn_oh48_iou", "p90"),
        "nn_iou32_p95": _get(ev, "geo_diversity", "nn_oh48_iou", "p95"),
        "nn_iou32_max": _get(ev, "geo_diversity", "nn_oh48_iou", "max"),
        "near_dup_rate_85": _get(ev, "geo_diversity", "near_dup_rate_85"),
        "near_dup_rate_90": _get(ev, "geo_diversity", "near_dup_rate_90"),
    }

    code_realism = {
        "api_cosine_vs_grabcad_natural": _get(
            ev, "code_realism", "api_cosine_vs_grabcad_natural"
        ),
        "api_cosine_vs_grabcad_natural_counts": _get(
            ev, "code_realism", "api_cosine_vs_grabcad_natural_counts"
        ),
        "regime_b_api_cosine_vs_grabcad_natural": _get(
            ev, "code_realism", "regime_b_api_cosine_vs_grabcad_natural"
        ),
        "has_def": _get(ev, "code_realism", "has_def_rate"),
        "has_for": _get(ev, "code_realism", "has_for_rate"),
        "has_comments": _get(ev, "code_realism", "has_comments_rate"),
        "has_sketch": _get(ev, "code_realism", "has_sketch_rate"),
        "has_build_part": _get(ev, "code_realism", "has_build_part_rate"),
        "has_rot": _get(ev, "code_realism", "has_rot_rate"),
        "syntax_tokens_p50": _get(ev, "code_realism", "syntax_tokens", "p50"),
        "syntax_tokens_p10": _get(ev, "code_realism", "syntax_tokens", "p10"),
        "syntax_tokens_p90": _get(ev, "code_realism", "syntax_tokens", "p90"),
        "syntax_tokens_mean": _get(ev, "code_realism", "syntax_tokens", "mean"),
    }

    benchmarks: Dict[str, Dict[str, Any]] = {}
    for b in BENCHMARKS:
        bd = _get(ev, "benchmark_coverage", b, default={}) or {}
        nn = bd.get("bench_to_synth_nn_iou") or {}
        entry: Dict[str, Any] = {
            "n_bench": bd.get("n_bench"),
            "b2s_nn_mean": nn.get("mean"),
            "b2s_nn_med": nn.get("median"),
            "b2s_nn_p10": nn.get("p10"),
            "b2s_nn_p90": nn.get("p90"),
            "recall_60": nn.get("recall_60"),
            "recall_70": nn.get("recall_70"),
            "recall_80": nn.get("recall_80"),
            "aspect_tvd": bd.get("aspect_tvd"),
            "strict_leak_clones_95": bd.get("strict_leak_clones_95"),
        }
        if "aspect_tvd_regime_b" in bd:
            entry["aspect_tvd_regime_b"] = bd.get("aspect_tvd_regime_b")
        if "synth_to_natural_max_iou_p95" in bd:
            entry["synth_to_natural_max_iou_p95"] = bd.get(
                "synth_to_natural_max_iou_p95"
            )
        if "synth_to_natural_max_iou_max" in bd:
            entry["synth_to_natural_max_iou_max"] = bd.get(
                "synth_to_natural_max_iou_max"
            )
        if "wasserstein_all" in bd:
            entry["wasserstein_all"] = bd.get("wasserstein_all")
        if "wasserstein_matching_regime" in bd:
            entry["wasserstein_matching_regime"] = bd.get(
                "wasserstein_matching_regime"
            )
        benchmarks[b] = entry

    h80 = ev.get("hard80_coverage") or {}
    geo_counts = {t: int(_get(h80, "geo_tier_counts", t, default=0) or 0) for t in HARD80_TIERS}
    strict_counts = {
        t: int(_get(h80, "strict_tier_counts", t, default=0) or 0) for t in HARD80_TIERS
    }
    hard80_coverage = {
        "hard80_geo_any": h80.get("any_geo_count"),
        "hard80_geo_any_rate": h80.get("any_geo_rate"),
        "hard80_geo_tiers_covered": sum(1 for v in geo_counts.values() if v > 0),
        "hard80_geo_tiers_ge_5": h80.get("geo_tiers_ge_5"),
        "hard80_geo_tiers_ge_10": h80.get("geo_tiers_ge_10"),
        "hard80_strict_any": h80.get("any_strict_count"),
        "hard80_strict_any_rate": h80.get("any_strict_rate"),
        "hard80_strict_tiers_covered": sum(1 for v in strict_counts.values() if v > 0),
        "hard80_strict_tiers_ge_5": h80.get("strict_tiers_ge_5"),
        "hard80_strict_tiers_ge_10": h80.get("strict_tiers_ge_10"),
        "geo_tier_counts": geo_counts,
        "strict_tier_counts": strict_counts,
    }

    rare_ops_raw = ev.get("rare_ops_pct") or {}
    rare_ops_pct = {op: rare_ops_raw.get(op) for op in KEY_RARE_OPS}

    return {
        "arm": arm_name,
        "arm_dir": str(arm_dir),
        "eval_path": str(eval_path),
        "gen_stats_path": str(gen_stats_path) if gen_stats_path.exists() else None,
        "n_samples": n_samples,
        "regime_counts": ev.get("regime_counts"),
        "aspect_counts": ev.get("aspect_counts"),
        "compliance": compliance,
        "diversity": diversity,
        "code_realism": code_realism,
        "benchmarks": benchmarks,
        "hard80_coverage": hard80_coverage,
        "rare_ops_pct": rare_ops_pct,
        "rare_ops_pct_all": rare_ops_raw,
        "eval_wall_time_s": ev.get("eval_wall_time_s"),
    }


def _fmt(val: Any, kind: str = "float3") -> str:
    if val is None:
        return "-"
    if kind == "int":
        return f"{int(val)}"
    if kind == "float2":
        return f"{float(val):.2f}"
    if kind == "float3":
        return f"{float(val):.3f}"
    if kind == "float4":
        return f"{float(val):.4f}"
    if kind == "pct1":
        return f"{float(val) * 100:.1f}%"
    if kind == "pct2":
        return f"{float(val) * 100:.2f}%"
    if kind == "pct_raw1":
        return f"{float(val):.2f}%"
    if kind == "sci":
        v = float(val)
        return "0" if v == 0.0 else f"{v:.2e}"
    if kind == "tiers8":
        return f"{int(val)}/8"
    return str(val)


def _md_table(headers: List[str], rows: List[List[str]]) -> str:
    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(headers) - 1)) + " |",
    ]
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def render_markdown(arms: List[Dict[str, Any]]) -> str:
    names = [a["arm"] for a in arms]
    headers = ["Metric"] + names

    sections: List[str] = ["# Multi-Arm Evaluation Comparison", ""]

    def add_section(title: str, specs: List[Tuple[str, Any, str]]) -> None:
        sections.append(f"## {title}")
        sections.append("")
        rows = []
        for label, getter, kind in specs:
            vals = [_fmt(getter(a), kind) for a in arms]
            rows.append([label] + vals)
        sections.append(_md_table(headers, rows))
        sections.append("")

    add_section(
        "1. Compliance & Efficiency",
        [
            ("n_samples", lambda a: a["n_samples"], "int"),
            ("attempted_n", lambda a: a["compliance"]["attempted_n"], "int"),
            ("yield_rate", lambda a: a["compliance"]["yield_rate"], "pct1"),
            ("wall_time_s", lambda a: a["compliance"]["wall_time_s"], "float2"),
            ("workers", lambda a: a["compliance"]["workers"], "int"),
            ("sps_per_core", lambda a: a["compliance"]["sps_per_core"], "float4"),
            ("r100_rel_err (med)", lambda a: a["compliance"]["r100_rel_err_med"], "sci"),
            ("r100_rel_err (max)", lambda a: a["compliance"]["r100_rel_err_max"], "sci"),
            ("datum_gap_max", lambda a: a["compliance"]["datum_gap_max"], "sci"),
            ("deco_clean_rate", lambda a: a["compliance"]["deco_clean_rate"], "pct1"),
            ("step_roundtrip_pass", lambda a: a["compliance"]["step_roundtrip_pass"], "pct1"),
            ("noop_official_pass", lambda a: a["compliance"]["noop_official_pass"], "pct1"),
            ("noop_strict_pass", lambda a: a["compliance"]["noop_strict_pass"], "pct1"),
            ("noop_mean_score", lambda a: a["compliance"]["noop_mean_score"], "float4"),
            ("active_edit_rate", lambda a: a["compliance"]["active_edit_rate"], "pct1"),
            ("dead_param_rate", lambda a: a["compliance"]["dead_param_rate"], "pct1"),
        ],
    )

    add_section(
        "2. Diversity & Anti-Homogenization",
        [
            ("uniq_ast_hashes", lambda a: a["diversity"]["uniq_ast_hashes"], "int"),
            ("uniq_ast_ratio", lambda a: a["diversity"]["uniq_ast_ratio"], "float3"),
            ("uniq_op_sets", lambda a: a["diversity"]["uniq_op_sets"], "int"),
            ("op_bigram_entropy", lambda a: a["diversity"]["op_bigram_entropy"], "float3"),
            ("uniq_behavior_cells", lambda a: a["diversity"]["uniq_behavior_cells"], "int"),
            ("behavior_cell_entropy", lambda a: a["diversity"]["behavior_cell_entropy"], "float3"),
            ("vendi_desc", lambda a: a["diversity"]["vendi_desc"], "float2"),
            ("vendi_iou", lambda a: a["diversity"]["vendi_iou"], "float2"),
            ("nn_iou32_med", lambda a: a["diversity"]["nn_iou32_med"], "float3"),
            ("nn_iou32_p90", lambda a: a["diversity"]["nn_iou32_p90"], "float3"),
            ("near_dup_rate_85", lambda a: a["diversity"]["near_dup_rate_85"], "pct1"),
            ("near_dup_rate_90", lambda a: a["diversity"]["near_dup_rate_90"], "pct1"),
        ],
    )

    add_section(
        "3. Code Realism",
        [
            ("api_cosine_vs_grabcad_natural", lambda a: a["code_realism"]["api_cosine_vs_grabcad_natural"], "float4"),
            ("has_def", lambda a: a["code_realism"]["has_def"], "pct1"),
            ("has_for", lambda a: a["code_realism"]["has_for"], "pct1"),
            ("has_comments", lambda a: a["code_realism"]["has_comments"], "pct1"),
            ("has_sketch", lambda a: a["code_realism"]["has_sketch"], "pct1"),
            ("has_build_part", lambda a: a["code_realism"]["has_build_part"], "pct1"),
            ("syntax_tokens_p50", lambda a: a["code_realism"]["syntax_tokens_p50"], "float2"),
        ],
    )

    bench_specs: List[Tuple[str, Any, str]] = []
    for b in BENCHMARKS:
        bench_specs.extend(
            [
                (f"{b}.b2s_nn_mean", lambda a, _b=b: a["benchmarks"][_b]["b2s_nn_mean"], "float3"),
                (f"{b}.b2s_nn_med", lambda a, _b=b: a["benchmarks"][_b]["b2s_nn_med"], "float3"),
                (f"{b}.recall_60", lambda a, _b=b: a["benchmarks"][_b]["recall_60"], "pct1"),
                (f"{b}.recall_70", lambda a, _b=b: a["benchmarks"][_b]["recall_70"], "pct1"),
                (f"{b}.recall_80", lambda a, _b=b: a["benchmarks"][_b]["recall_80"], "pct1"),
            ]
        )
        if b == "grabcad_natural":
            bench_specs.extend(
                [
                    (f"{b}.aspect_tvd", lambda a, _b=b: a["benchmarks"][_b]["aspect_tvd"], "float3"),
                    (f"{b}.strict_leak_clones_95", lambda a, _b=b: a["benchmarks"][_b]["strict_leak_clones_95"], "int"),
                    (f"{b}.synth_to_nat_max_iou_p95", lambda a, _b=b: a["benchmarks"][_b].get("synth_to_natural_max_iou_p95"), "float3"),
                    (f"{b}.synth_to_nat_max_iou_max", lambda a, _b=b: a["benchmarks"][_b].get("synth_to_natural_max_iou_max"), "float3"),
                ]
            )
    add_section("4. 4-Benchmark Coverage", bench_specs)

    h80_specs: List[Tuple[str, Any, str]] = [
        ("hard80_geo_any (count)", lambda a: a["hard80_coverage"]["hard80_geo_any"], "int"),
        ("hard80_geo_any (rate)", lambda a: a["hard80_coverage"]["hard80_geo_any_rate"], "pct2"),
        ("hard80_geo_tiers_covered", lambda a: a["hard80_coverage"]["hard80_geo_tiers_covered"], "tiers8"),
        ("hard80_geo_tiers_ge_5", lambda a: a["hard80_coverage"]["hard80_geo_tiers_ge_5"], "tiers8"),
        ("hard80_strict_any (count)", lambda a: a["hard80_coverage"]["hard80_strict_any"], "int"),
        ("hard80_strict_any (rate)", lambda a: a["hard80_coverage"]["hard80_strict_any_rate"], "pct2"),
        ("hard80_strict_tiers_covered", lambda a: a["hard80_coverage"]["hard80_strict_tiers_covered"], "tiers8"),
        ("hard80_strict_tiers_ge_5", lambda a: a["hard80_coverage"]["hard80_strict_tiers_ge_5"], "tiers8"),
    ]
    for t in HARD80_TIERS:
        h80_specs.append(
            (f"geo.{t}", lambda a, _t=t: a["hard80_coverage"]["geo_tier_counts"][_t], "int")
        )
    for t in HARD80_TIERS:
        h80_specs.append(
            (f"strict.{t}", lambda a, _t=t: a["hard80_coverage"]["strict_tier_counts"][_t], "int")
        )
    add_section("5. Hard-80 8-Tier Coverage", h80_specs)

    rare_specs = [
        (op, lambda a, _op=op: a["rare_ops_pct"].get(_op), "pct_raw1")
        for op in KEY_RARE_OPS
    ]
    add_section("6. Key Rare-Op Rates (% of samples)", rare_specs)

    return "\n".join(sections).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare evaluated synthetic CAD generation arms side-by-side."
    )
    parser.add_argument(
        "arms",
        nargs="+",
        help="Arm directories containing eval.json (and optionally gen_stats.json).",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output JSON path for structured comparison.",
    )
    parser.add_argument(
        "--md-out",
        default=None,
        help="Optional output Markdown table path.",
    )
    args = parser.parse_args()

    arm_dirs = [Path(p).resolve() for p in args.arms]
    extracted = [extract_arm_metrics(d) for d in arm_dirs]
    markdown = render_markdown(extracted)

    payload = {
        "arms_order": [a["arm"] for a in extracted],
        "arms": {a["arm"]: a for a in extracted},
        "markdown_table": markdown,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    if args.md_out:
        md_path = Path(args.md_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(markdown, encoding="utf-8")

    print(markdown)
    print(f"Saved comparison JSON to {out_path}")


if __name__ == "__main__":
    main()
