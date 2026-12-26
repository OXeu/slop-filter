"""SlopFilter: orthogonal 8-dimension bilingual text classifier and preference filter."""

from .taxonomy import (
    DEFAULT_WEIGHTS,
    DIM_INDEX,
    DIM_LABELS_EN,
    DIM_LABELS_ZH,
    DIM_NAMES,
    DIM_RUBRIC_ZH,
    NORMAL_DIM_INDICES,
    NOISE_DIM_INDICES,
    NUM_DIMS,
    POLICY_PRESETS,
    compute_policy_score,
    top_k_dims,
)

__all__ = [
    "DEFAULT_WEIGHTS",
    "DIM_INDEX",
    "DIM_LABELS_EN",
    "DIM_LABELS_ZH",
    "DIM_NAMES",
    "DIM_RUBRIC_ZH",
    "NORMAL_DIM_INDICES",
    "NOISE_DIM_INDICES",
    "NUM_DIMS",
    "POLICY_PRESETS",
    "compute_policy_score",
    "top_k_dims",
]
