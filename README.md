# CAD Static Synthesis (`StructGram-CAD` & `TopoOp-CAD`)

High-leverage, anti-modality-shortcut synthesis frameworks for million-scale **`B-Rep -> CadQuery`** training data, grounded in real leak-free GrabCAD industrial parts and verified end-to-end against `r100` linear-scale equivariance, official `bwrap` `cadquery-noop`, active parametric editability, `bench1k` strict-clone anti-leakage, and downstream **BT-Fast + Qwen3.5-9B SFT** loading.

## Two Complementary Synthesis Paradigms

1. **`TopoOp-CAD` (`topoop/` — 4-Layer Topological-Symbolic Compositional Operator Synthesis, Recommended for 1M Scale)**
   - **4 Orthogonal GrabCAD-Mined Operator Layers (`topoop/library/`)**: `14 L0` (2D profiles & 3D sweep paths) × `12 L1` (macro bodies: thin/prismatic/stepped extrude, freeform loft, swept manifold, multiview intersect, revolved hub/rotor, twistExtrude, oblique housing, channel frame) × `18 L2` (functional features) × `4 L3` (symmetry & edge finishes) = **48 verified operators** (`> 1.08 × 10⁸` combinatorial AST lower bound).
   - **Zero Variable-Name Coupling & Zero Coordinate Glue**: Live OCC port extraction (`topoop/ports.py`) exposes unambiguous CadQuery selectors (`faces(">Z").workplane()` / `centerOption="CenterOfMass"`), hole-safe `inscribed_r`, and cavity-safe `depth_avail` after every incremental composition step, completely solving Topological Naming Drift.
   - **AST Flattening Fusion Compiler (`topoop/compiler.py`)**: Tokenize-safe semantic symbol renaming + flattened human-idiomatic script emission + incremental OCC backtracking + exact `r100` linear scaling.
   - **Multi-Host 4-Gate Operator Oracle (`topoop/operator_oracle.py`)**: Every L2/L3 operator must mount cleanly onto 5 heterogeneous host bodies with `0.0` dead params and `0.0` `bwrap` `cadquery-noop` waste (`68.75% -> 100.0%` Turn-1 to Final across 48 ops, averaging only **`1.35` LLM calls/op**!).
   - **Million-Scale `ScalableDedupIndex` (`topoop/sampler.py`)**: 64-bit $O_h$-48-invariant SimHash + 8-band LSH + behavior-cell bucketing (`3.88 GB` RAM for 1M parts, `100%` rotated-clone recall, `98.6%` IoU recovery at `top_128`).

2. **`StructGram-CAD` (`structgram/` — Branch-Resolved Structural Part-Family Grammars)**
   - **24 verified part-family grammars (`grammars/structgram_v1/`)** with 3–4 layers of real mechanical branching resolved inside each generator to emit zero-`if/else` single-part CadQuery scripts, verified by a 5-gate multi-sample anti-collapse oracle (`45.8% -> 100.0%` Turn-1 to Final).

## Repository Structure

```text
cad_static_synthesis/
├── topoop/                     # TopoOp-CAD 4-layer compositional synthesis engine
│   ├── protocol.py             # Typed Ports (Planar/Edge/Body), L0/Op emissions, OperatorLibrary
│   ├── ports.py                # Live OCC port extraction (hole-safe inscribed_r, cavity-safe depth_avail)
│   ├── compiler.py             # Tokenize-safe renaming, AST fusion, incremental backtracking, r100
│   ├── operator_oracle.py      # 5-host 4-gate operator verification & novelty oracle
│   ├── operator_miner.py       # Multi-turn GrabCAD-grounded operator mining agent
│   ├── deficit.py              # Closed-loop B-Rep behavioral deficit analyzer
│   ├── sampler.py              # Multi-regime scheduler + 64-bit Oh48-invariant LSH dedup sampler
│   └── library/{l0,l1,l2,l3}/  # 48 verified operators (14 L0 + 12 L1 + 18 L2 + 4 L3)
├── structgram/                 # StructGram-CAD family-grammar synthesis engine
├── grammars/structgram_v1/     # 24 verified StructGram-CAD family grammars
├── compobrep/                  # Shared CAD witness, Oh48 descriptors, LLM client, & CompoBRep ablation
├── baselines/                  # Iso-budget 24-slot Monolithic (CADEvolve-style) baseline arm
├── scripts/                    # Mining, N=2400 scaling & 5-arm eval, BT-Fast SFT checks, 3D galleries
├── tests/                      # Smoke tests (test_core_smoke.py, test_structgram_smoke.py, test_topoop_smoke.py)
├── docs/
│   ├── TopoOp_Feasibility_Report.md
│   ├── StructGram_Feasibility_Report.md
│   ├── results_topoop/         # Structured JSON reports for TopoOp-CAD & 5-arm comparison
│   └── results/                # Structured JSON reports for StructGram-CAD
├── .env.example
└── pyproject.toml
```

## Five-Arm Feasibility Summary (`N = 2,400`, except `CompoBRep R1` at `N = 600`)

| Metric | `IdiomBRep-v2` (Static) | `Monolithic` (`CADEvolve`-style) | `CompoBRep R1` (Coord-Stitch, `N=600`) | `StructGram-CAD` (24 Grammars) | **`TopoOp-CAD` (48 Compositional Ops)** |
|---|---:|---:|---:|---:|---:|
| Canonical AST Uniqueness | 98.6% | 1.08% *(26)* | 100.0% | **100.0%** | **100.0%** *(2,400/2,400)* |
| Statement 3-gram Uniqueness | 13.81% | 0.92% | 12.52% *(N=600)* | 5.38% | **9.63%** *(1.79× SG)* |
| Behavior Cells / Entropy (bits) | 250 / 6.12 | 36 / 4.84 | 182 / 6.82 *(N=600)* | 207 / 6.60 | **439 / 7.73** *(2.12× SG)* |
| `vendi_desc` / `vendi_iou` | 11.70 / 148.35 | 9.26 / 27.83 | 11.47 / 80.55 | 10.76 / **170.01** | **13.82** / 151.54 |
| 3D Near-Clones (`>=0.85` / `>=0.90`) | 11.3% / 4.7% | 100.0% / 98.8% | 15.5% / 3.7% | **0.0% / 0.0%** | **0.0% / 0.0%** |
| Active Param Editability / Dead Rate | 95.0% / 5.0% *(N=600)* | 93.3% / 6.7% *(N=600)* | 75.8% / 21.7% | 95.0% / 5.0% | **96.7% / 2.5%** *(98.3% at N=600)* |
| `DeepCAD` (`mean / R@70 / R@80`) | 0.626 / 44.2% / 20.4% | 0.557 / 15.7% / 2.0% | 0.602 / 34.8% / 16.1% | 0.690 / 51.5% / 23.4% | **0.715 / 63.6% / 39.1%** |
| `Fusion 360` (`mean / R@60 / R@80`) | 0.553 / 44.7% / 13.0% | 0.537 / 35.7% / 1.3% | 0.542 / 40.0% / 12.3% | 0.650 / 65.0% / 17.7% | **0.664 / 66.3% / 23.7%** |
| `GrabCAD Natural` (`mean / R@60`) | 0.494 / 31.3% | 0.443 / 17.0% | 0.478 / 26.3% | **0.557 / 41.7%** | 0.543 / 38.7% |
| `GrabCAD Hard-80` (`med` / Strict / Geo `>=10`) | 0.451 / 0/8 / 0/8 | 0.368 / 5/8 / 7/8 | 0.426 / 0/8 / 1/8 | 0.455 / 6/8 / 7/8 | **0.456 / 7/8 / 8/8** |
| 18 High-Order/Rare Ops Coverage | 10 / 18 | 15 / 18 | 18 / 18 | 18 / 18 | **18 / 18** *(all >= 8.67%)* |
| `bench1k` (`M=2,000`) Strict Leaks | 0 | 0 | 0 | 0 | **0** |
| BT-Fast + Qwen3.5-9B SFT Check (`32/32`) | — | — | — | **32/32** *(drift 0.021%)* | **32/32** *(drift 0.022%)* |
| **Projected 1M LLM Calls (Out Tokens)** | — | — | — | 19,167 (`96.1M`) | **65–271 (`0.04M–0.16M`, 71×–295× fewer)** |

See [`docs/TopoOp_Feasibility_Report.md`](docs/TopoOp_Feasibility_Report.md) and [`docs/StructGram_Feasibility_Report.md`](docs/StructGram_Feasibility_Report.md) for complete protocols, ablations, and million-scale engineering plans.

## Quick Start

```bash
cp .env.example .env
# Inside CadQuery 2.8+ / OCP 7.9+ environment (e.g., /shared/envs/cadquery_sandbox/bin/python):

# Run TopoOp-CAD smoke tests (protocol + live OCC ports + composition)
python tests/test_topoop_smoke.py

# Mine 4-layer GrabCAD operators (Wave 1 -> Deficit Preview -> Wave 2)
python scripts/mine_topoop_library.py

# Synthesize 2,400 deduplicated TopoOp-CAD samples and run full 5-arm evaluation
python scripts/run_topoop_2400_and_eval.py --step all

# Verify BT-Fast continuous_r100 + Qwen3.5-9B SFT contract & build 3D HTML gallery
python scripts/check_topoop_btfast_contract.py --phase all
python scripts/build_topoop_review_gallery.py
```
