"""StructGram-CAD: diversity-gated structural CAD grammar synthesis package."""
from __future__ import annotations

from .oracle import (
    compute_prefix_shortcut_metrics,
    extract_canonical_modeling_stmts,
    has_cardinal_plane_boilerplate,
    verify_grammar,
)
from .agent_miner import synthesize_grammar_agent
from .sampler import sample_from_grammars

__all__ = [
    "extract_canonical_modeling_stmts",
    "compute_prefix_shortcut_metrics",
    "has_cardinal_plane_boilerplate",
    "verify_grammar",
    "synthesize_grammar_agent",
    "sample_from_grammars",
]
