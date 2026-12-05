"""Native MLX cross-encoder reranker (XLM-RoBERTa family). Issue #369."""

from applerum.engine.rerank.config import RerankerConfig
from applerum.engine.rerank.model import XLMRobertaCrossEncoder
from applerum.engine.rerank.weights import detect_layout, load_cross_encoder

__all__ = [
    "RerankerConfig",
    "XLMRobertaCrossEncoder",
    "detect_layout",
    "load_cross_encoder",
]
