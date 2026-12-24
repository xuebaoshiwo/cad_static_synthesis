# StructGram-CAD (`cad_static_synthesis`)

**Anti-Modality-Shortcut Structural Part-Family Grammar Synthesis for Million-Scale `B-Rep -> CadQuery` Training Data.**

## Overview

`StructGram-CAD` breaks the **cost vs. collapse dilemma** in large-scale `B-Rep -> CadQuery` data synthesis:
- **Branch-Resolved Structural Part-Family Grammars (`structgram/agent_miner.py`)**: Each multi-turn LLM agent builds a 3–4 layer mechanically coherent structural grammar ($G_k$) whose branches are resolved inside the generator, emitting pure, linear, zero-boilerplate human-idiomatic CadQuery scripts with **no `if/else` leakage and no $O(N)$ LLM rewriting**.
- **5-Gate Multi-Sample Anti-Collapse Oracle (`structgram/oracle.py`)**: Evaluates $m = 16$ sampled variants per turn for:
  1. Single-solid validity, exact `r100` linear scaling equivariance, datum origin alignment, and STEP roundtrip;
  2. Human-idiomatic code hygiene (no comments, no `.sketch()`, no dead parameters, high active editability);
  3. Official `bwrap` sandbox `cadquery-noop` zero-waste verification;
  4. Intra-family anti-shortcut diversity (canonical AST uniqueness $\ge 75\%$, prefix `LCP <= 0.50`, 48-symmetry $O_h$-IoU32 median $\le 0.78$);
  5. Target B-Rep behavioral manifold & high-order feature coverage.
- **Closed-Loop B-Rep Behavioral Deficit Illumination (`structgram/deficit.py`)**: Diagnoses aspect-ratio, rare-operator, Hard-80 tier, and real-benchmark coverage deficits between mining waves to steer subsequent grammar synthesis.
- **100× CPU Production Sampling & Global Deduplication (`structgram/sampler.py`)**: Scales each verified grammar 100× on pure CPU under global unique-AST, $O_h$-IoU32 $< 0.85$ deduplication, and strict-clone anti-leakage against `bench1k` ($O_h$-IoU32 $\ge 0.95$).

## Repository Structure

```text
cad_static_synthesis/
├── structgram/               # Core StructGram-CAD package (oracle, agent_miner, deficit, sampler)
├── compobrep/                # Shared CAD witness, B-Rep/Oh48 descriptors, LLM client, & CompoBRep ablation
├── baselines/                # Iso-budget 24-slot Monolithic (CADEvolve-style) baseline arm
├── grammars/
│   └── structgram_v1/        # 24 verified StructGram-CAD family grammars (g01..g24)
├── scripts/                  # Mining, 2400-sample scaling, 4-arm evaluation, BT-Fast contract & gallery tools
├── tests/                    # Core & StructGram smoke test suites
├── docs/
│   ├── StructGram_Feasibility_Report.md
│   └── results/              # Structured JSON feasibility & ablation reports
├── .env.example
└── pyproject.toml
```

## Key Feasibility Results (24 Families → 2,400 Verified Samples, 100× Leverage)

| Metric ($N=2{,}400$ except `CompoBRep R1` at $N=600$) | `IdiomBRep-v2` (Static) | `Monolithic` (`CADEvolve`-style, 24 slots) | `CompoBRep R1` (Port-Stitching, $N=600$) | **`StructGram-CAD` (Ours, 24 slots)** |
|---|---:|---:|---:|---:|
| Canonical AST Uniqueness | 98.6% | 1.08% *(26/2400)* | 100.0% | **100.0%** *(2400/2400)* |
| 3D Near-Clone Rate ($O_h$-IoU $\ge 0.85$ / $\ge 0.90$) | 11.3% / 4.7% | 100.0% / 98.8% | 15.5% / 3.7% | **0.0% / 0.0%** |
| Within-Family Prefix Shortcut LCP (↓) | 0.1828 | 1.0000 | 0.1466 | **0.0753** *(13.3× lower)* |
| Geometric Vendi Score (↑) | 148.35 | 27.83 | 80.55 | **170.01** *(6.1× Monolithic)* |
| Official `bwrap` `cadquery-noop` Pass Rate | 100.0% | 61.1% | 100.0% | **97.2%** *(35/35 completed: 0.0 waste)* |
| Active Parameter Editability / Dead-Param Rate | 95.0% / 5.0% | 93.3% / 6.7% | 75.8% / 21.7% | **97.5% / 2.5%** |
| `DeepCAD` Coverage (`mean IoU / R@60`) | 0.626 / 61.2% | 0.557 / 41.5% | 0.602 / 55.2% | **0.690 / 79.9%** |
| `Fusion 360` Coverage (`mean IoU / R@60`) | 0.553 / 44.7% | 0.537 / 35.7% | 0.542 / 40.0% | **0.650 / 65.0%** |
| `GrabCAD Natural` Coverage (`mean IoU / R@60`) | 0.494 / 31.3% | 0.443 / 17.0% | 0.478 / 26.3% | **0.557 / 41.7%** |
| `GrabCAD Hard-80` (`med IoU` / 18 Rare Ops) | 0.451 / 10/18 | 0.368 / 15/18 | 0.426 / 18/18 | **0.455 / 18/18** |
| Strict Clone Leakage vs `bench1k` ($M=2{,}000$, $\ge 0.95$) | 0 | 0 | 0 | **0** |

- **Multi-Turn Oracle Ablation (Turn 1 → Final across 24 families)**: 5-gate pass rate `45.8% -> 100.0%` (`+54.2 pp`), intra-family near-clone rate `dup@90` `12.2% -> 1.0%` (`11.7×` reduction), averaging only `1.92` LLM calls/family.
- **Downstream BT-Fast + Qwen3.5-9B SFT Contract**: `32/32` (`100%`) end-to-end pass across all 24 families (0 NaN/Inf, exact face-count match, median secondary `continuous_r100` scale drift `0.021%`, all `seq_len <= 8192`).

See [`docs/StructGram_Feasibility_Report.md`](docs/StructGram_Feasibility_Report.md) and [`docs/results/`](docs/results/) for full details.

## Quick Start

1. Configure environment variables (see `.env.example`):
   ```bash
   cp .env.example .env
   # Set LEADCAD_TEACHER_API_KEY and optional cluster paths
   ```
2. Run inside a CadQuery 2.8+ / OCP 7.9+ Python environment (e.g. `/shared/envs/cadquery_sandbox/bin/python`):
   ```bash
   # Sample from the 24 verified StructGram-CAD families
   python -c "from pathlib import Path; from structgram.sampler import sample_structgram_dataset; print('StructGram ready')"

   # Mine 24 grammar families (Wave 1 -> Deficit Analysis -> Wave 2)
   python scripts/mine_structgram_24.py

   # Sample 2,400 deduplicated variants and run full evaluation
   python scripts/run_structgram_2400_and_eval.py --step all
   ```
