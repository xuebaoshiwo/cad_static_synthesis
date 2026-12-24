"""Core CompoBRep smoke tests: ports, witness, r100 normalization, Regime-A grammar, and LLM relay."""
from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cadquery as cq

from compobrep.compiler import compile_dag
from compobrep.llm_client import RelayLLMClient
from compobrep.ports import extract_all_ports
from compobrep.regime_a_grammar import generate_regime_a_sample
from compobrep.witness import (
    audit_cadquery_noop,
    audit_decorations,
    exec_cadquery_isolated,
    normalize_dag_to_r100_and_round,
    test_parametric_editability,
)


def test_ports() -> dict:
    # 1. Box with central bore
    box_bore = cq.Workplane("XY").box(80, 60, 24).faces(">Z").workplane().hole(20).val()
    # 2. Stepped revolved hub
    hub = (
        cq.Workplane("XZ")
        .polyline([(12, 0), (50, 0), (50, 14), (30, 14), (30, 42), (12, 42)])
        .close()
        .revolve(360, (0, 0, 0), (0, 1, 0))
        .val()
    )
    # 3. Oblique cut block (45-deg chamfered/cut face on +X/+Z corner)
    cutter = (
        cq.Workplane("XZ")
        .polyline([(20, 40), (70, 40), (70, -10)])
        .close()
        .extrude(80, both=True)
    )
    oblique_block = cq.Workplane("XY").box(90, 60, 40).cut(cutter).val()

    cases = [
        ("box_with_bore", box_bore),
        ("stepped_revolved_hub", hub),
        ("oblique_cut_block", oblique_block),
    ]
    report = {}
    for name, solid in cases:
        pb = extract_all_ports(solid)
        assert pb.envelope is not None
        assert len(pb.planar) > 0, f"{name}: no planar ports"
        assert len(pb.oblique) > 0, f"{name}: no oblique ports"
        assert len(pb.edges) > 0, f"{name}: no edge ports"
        if name == "box_with_bore":
            inner_cyls = [c for c in pb.cylindrical if not c.is_outer]
            assert len(inner_cyls) >= 1, "box_with_bore: missing inner bore cylindrical port"
            top_p = [p for p in pb.planar if p.cardinal_label == "+Z"][0]
            assert top_p.mat_depth > 20.0, f"box_with_bore: unexpected mat_depth {top_p.mat_depth}"
            # Verify safe rect does not fall inside the bore
            assert top_p.safe_u >= 4.0 and top_p.safe_v >= 4.0
        elif name == "stepped_revolved_hub":
            outer_cyls = [c for c in pb.cylindrical if c.is_outer]
            inner_cyls = [c for c in pb.cylindrical if not c.is_outer]
            assert len(outer_cyls) >= 2, f"hub: expected >=2 outer cyls, got {len(outer_cyls)}"
            assert len(inner_cyls) >= 1, f"hub: expected >=1 inner cyl, got {len(inner_cyls)}"
        elif name == "oblique_cut_block":
            real_ob = [p for p in pb.planar if p.is_oblique]
            assert len(real_ob) >= 1, "oblique_cut_block: missing real oblique planar port"
            real_ob_promoted = [o for o in pb.oblique if o.source_kind == "real_planar"]
            assert len(real_ob_promoted) >= 1, "oblique_cut_block: oblique planar not promoted"

        report[name] = {
            "n_planar": len(pb.planar),
            "n_planar_oblique": sum(1 for p in pb.planar if p.is_oblique),
            "n_cyl_outer": sum(1 for c in pb.cylindrical if c.is_outer),
            "n_cyl_inner": sum(1 for c in pb.cylindrical if not c.is_outer),
            "n_oblique_ports": len(pb.oblique),
            "n_edge_ports": len(pb.edges),
            "sample_planar": {
                "id": pb.planar[0].port_id,
                "label": pb.planar[0].cardinal_label,
                "safe_u": round(pb.planar[0].safe_u, 2),
                "safe_v": round(pb.planar[0].safe_v, 2),
                "mat_depth": round(pb.planar[0].mat_depth, 2),
                "area": round(pb.planar[0].area, 1),
            },
            "cyl_summary": [
                {"id": c.port_id, "r": round(c.radius, 2), "len": round(c.axial_len, 2), "outer": c.is_outer}
                for c in pb.cylindrical[:5]
            ],
            "oblique_summary": [
                {"id": o.port_id, "kind": o.source_kind, "tilt_deg": o.tilt_deg, "embed": round(o.embed_depth, 2)}
                for o in pb.oblique[:4]
            ],
        }
    return report


def test_regime_a_batch() -> tuple[dict, str]:
    rng = random.Random(20261224)
    specs = [("deepcad_f360", i) for i in range(12)] + [("zero2cad_mid", i) for i in range(8)]
    rows = []
    noop_indices = {0, 3, 7, 12, 16}
    example_code = ""
    t0 = time.monotonic()

    for idx, (sub_reg, _j) in enumerate(specs):
        row = {"idx": idx, "sub_regime": sub_reg}
        try:
            dag, _raw_res, _ports = generate_regime_a_sample(rng, sub_regime=sub_reg)
            row["family_tag"] = dag.family_tag
            code, res, norm_rep = normalize_dag_to_r100_and_round(dag, compile_dag, target_radius=100.0)
            row["norm_ok"] = bool(norm_rep.get("ok"))
            row["exec_valid"] = bool(res.valid)
            row["faces"] = int(res.faces)
            row["precision"] = norm_rep.get("precision")
            row["r100_amax"] = norm_rep.get("r100_amax")
            row["r100_rel_err"] = norm_rep.get("r100_rel_err")
            row["datum_origin_gap"] = norm_rep.get("datum_origin_gap")
            row["scale_vol_err"] = norm_rep.get("scale_vol_err")
            row["step_ok"] = bool((norm_rep.get("step_roundtrip") or {}).get("ok"))
            row["step_vol_err"] = (norm_rep.get("step_roundtrip") or {}).get("vol_err")
            row["step_area_err"] = (norm_rep.get("step_roundtrip") or {}).get("area_err")
            if not norm_rep.get("ok"):
                row["norm_error"] = norm_rep.get("error") or {
                    k: norm_rep.get(k) for k in ("pass_datum", "pass_r100", "pass_scale_fidelity", "pass_step")
                }

            deco = audit_decorations(code)
            row["decorations"] = deco
            row["deco_clean"] = deco == "no_evidence"

            lin_names = [p.name for p in dag.params if p.kind == "linear"]
            edit_rep = test_parametric_editability(code, lin_names, n_probes=3, delta=0.08)
            row["edit_ok"] = bool(edit_rep.get("ok"))
            row["edit_passed"] = f"{edit_rep.get('n_passed', 0)}/{edit_rep.get('n_probed', 0)}"
            if not edit_rep.get("ok"):
                row["edit_probes"] = edit_rep.get("probes")

            if idx in noop_indices:
                noop_rep = audit_cadquery_noop(code, timeout=45.0, sandbox=True)
                row["noop"] = noop_rep

            if idx == 12 or (not example_code and idx == 0):
                example_code = code
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            row["norm_ok"] = False
            row["exec_valid"] = False
            row["deco_clean"] = False
            row["edit_ok"] = False
            row["step_ok"] = False
        rows.append(row)

    elapsed = time.monotonic() - t0
    n = len(rows)
    deep_faces = [r["faces"] for r in rows if r["sub_regime"] == "deepcad_f360" and "faces" in r]
    z2c_faces = [r["faces"] for r in rows if r["sub_regime"] == "zero2cad_mid" and "faces" in r]
    noop_rows = [r["noop"] for r in rows if "noop" in r]

    summary = {
        "n_total": n,
        "elapsed_s": round(elapsed, 2),
        "exec_valid_rate": f"{sum(1 for r in rows if r.get('exec_valid'))}/{n}",
        "norm_ok_rate": f"{sum(1 for r in rows if r.get('norm_ok'))}/{n}",
        "step_ok_rate": f"{sum(1 for r in rows if r.get('step_ok'))}/{n}",
        "deco_clean_rate": f"{sum(1 for r in rows if r.get('deco_clean'))}/{n}",
        "edit_ok_rate": f"{sum(1 for r in rows if r.get('edit_ok'))}/{n}",
        "deepcad_f360_faces": {"min": min(deep_faces), "max": max(deep_faces), "vals": deep_faces} if deep_faces else {},
        "zero2cad_mid_faces": {"min": min(z2c_faces), "max": max(z2c_faces), "vals": z2c_faces} if z2c_faces else {},
        "max_r100_rel_err": max((r["r100_rel_err"] for r in rows if r.get("r100_rel_err") is not None), default=None),
        "max_datum_origin_gap": max((r["datum_origin_gap"] for r in rows if r.get("datum_origin_gap") is not None), default=None),
        "max_step_vol_err": max((r["step_vol_err"] for r in rows if r.get("step_vol_err") is not None), default=None),
        "noop_checked": len(noop_rows),
        "noop_pass_official": f"{sum(1 for nr in noop_rows if nr.get('pass_official'))}/{len(noop_rows)}",
        "noop_pass_strict": f"{sum(1 for nr in noop_rows if nr.get('pass_strict'))}/{len(noop_rows)}",
        "noop_scores": [nr.get("weighted_ineffective") for nr in noop_rows],
        "rows": rows,
    }
    return summary, example_code


def test_llm_ping() -> dict:
    log_path = ROOT / "tests" / "llm_ping_log.jsonl"
    client = RelayLLMClient(
        model="gpt-6.3-astra",
        reasoning_effort="low",
        max_concurrency=3,
        timeout_s=60.0,
        log_jsonl=log_path,
    )
    resp = client.generate(
        "Reply with exact text OK.",
        max_output_tokens=32,
        reasoning_effort="low",
        tag="smoke_ping",
    )
    return {
        "ok": resp["ok"],
        "reply_preview": resp["text"][:80],
        "meta": resp["meta"],
        "usage": client.usage.snapshot(),
    }


def main() -> None:
    print("=== [1/3] Port extraction smoke test ===")
    port_rep = test_ports()
    print(json.dumps(port_rep, indent=2))

    print("\n=== [2/3] Regime-A 20-sample batch test ===")
    batch_rep, example_code = test_regime_a_batch()
    summary_only = {k: v for k, v in batch_rep.items() if k != "rows"}
    print(json.dumps(summary_only, indent=2))
    print("\n--- Example generated script (idx=12 zero2cad_mid) ---")
    print(example_code)

    print("=== [3/3] Local relay LLM ping ===")
    llm_rep = test_llm_ping()
    print(json.dumps(llm_rep, indent=2))

    out_path = ROOT / "tests" / "core_smoke_report.json"
    out_path.write_text(
        json.dumps(
            {
                "ports": port_rep,
                "regime_a": batch_rep,
                "example_code": example_code,
                "llm_ping": llm_rep,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved structured report to {out_path}")


if __name__ == "__main__":
    main()
