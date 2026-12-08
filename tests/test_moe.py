"""Mixture-of-experts parameter counting and its effect on memory and FLOPs (MODELING.md §9)."""

from fractions import Fraction

import pytest

from engine.memory import activation_bytes_per_token_per_layer
from engine.models import ModelSpec, Precision, Recompute
from engine.performance import flops_per_token
from engine.presets import MODEL_PRESETS

BASE = {
    "name": "tiny",
    "n_layers": 4,
    "d_model": 64,
    "n_heads": 4,
    "n_kv_heads": 2,
    "d_ff": 128,
    "vocab_size": 1000,
}
DENSE = ModelSpec.model_validate(BASE)
MOE = ModelSpec.model_validate(
    {**BASE, "n_experts": 8, "n_active_experts": 2, "d_ff_expert": 32, "n_dense_layers": 1}
)


def test_param_counts_by_hand() -> None:
    attn_norm = 12288 + 128  # 2*64*64 + 2*64*32, plus 2*64
    dense_ffn = 3 * 64 * 128  # 24576
    expert = 3 * 64 * 32  # 6144
    router = 64 * 8  # 512
    embeddings = 2 * 1000 * 64
    assert MOE.n_moe_layers == 3
    assert MOE.n_params == 4 * attn_norm + dense_ffn + 3 * (8 * expert + router) + embeddings
    assert MOE.n_active_params == (
        4 * attn_norm + dense_ffn + 3 * (2 * expert + router) + embeddings
    )
    assert MOE.n_params - MOE.n_active_params == 3 * 6 * expert


def test_dense_model_is_unchanged() -> None:
    assert DENSE.n_moe_layers == 0
    assert DENSE.n_active_params == DENSE.n_params == 4 * (12288 + 128 + 24576) + 128_000
    assert DENSE.ffn_active_width == 128


def test_flops_use_active_params_and_activations_use_active_width() -> None:
    assert flops_per_token(MOE, 16, Recompute.NONE) == 6 * MOE.n_active_params + 12 * 4 * 16 * 64
    # one dense layer of width 128 and three MoE layers of 2 active experts * 32
    assert MOE.ffn_active_width == Fraction(128 + 3 * 64, 4) == 80
    # ACTIVATION_COEFFS["none"] = (18, 8): (18*64 + 8*80) * 2 bytes / 2 / tp
    got = activation_bytes_per_token_per_layer(MOE, Precision.BF16, Recompute.NONE, 1)
    assert got == 18 * 64 + 8 * 80


def test_deepseek_v3_preset_matches_reported_totals() -> None:
    spec = MODEL_PRESETS["deepseek-v3"]
    assert spec.n_params == pytest.approx(671e9, rel=0.01)
    assert spec.n_active_params == pytest.approx(37e9, rel=0.06)


@pytest.mark.parametrize(
    "extra",
    [
        {"n_experts": 8, "n_active_experts": 0, "d_ff_expert": 32},
        {"n_experts": 8, "n_active_experts": 9, "d_ff_expert": 32},
        {"n_experts": 8, "n_active_experts": 2, "d_ff_expert": 0},
        {"n_experts": 8, "n_active_experts": 2, "d_ff_expert": 32, "n_dense_layers": 5},
        {"n_active_experts": 2},
    ],
)
def test_invalid_expert_fields_are_rejected(extra: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        ModelSpec.model_validate({**BASE, **extra})
