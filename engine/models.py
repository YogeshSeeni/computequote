"""Pydantic models shared by the engine, API and tests.

Every numeric field carries its unit in its name (docs/MODELING.md §0).
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from enum import StrEnum
from fractions import Fraction
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator


class Precision(StrEnum):
    BF16 = "bf16"
    FP8 = "fp8"


class Recompute(StrEnum):
    NONE = "none"
    SELECTIVE = "selective"
    FULL = "full"


ZeroStage = Literal[0, 1, 2, 3]


class ModelSpec(BaseModel):
    """Decoder-only transformer, dense or mixture-of-experts (MODELING.md §1, §9)."""

    model_config = ConfigDict(frozen=True)

    name: str
    n_layers: int = Field(gt=0)
    d_model: int = Field(gt=0)
    n_heads: int = Field(gt=0)
    n_kv_heads: int = Field(gt=0)
    d_ff: int = Field(gt=0)
    vocab_size: int = Field(gt=0)
    ffn_gated: bool = True
    tied_embeddings: bool = False
    # §9 mixture of experts; n_experts = 0 means a dense model.
    n_experts: int = Field(default=0, ge=0)
    n_active_experts: int = Field(default=0, ge=0)
    d_ff_expert: int = Field(default=0, ge=0)
    n_dense_layers: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _check_heads(self) -> ModelSpec:
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.n_experts:
            if not 0 < self.n_active_experts <= self.n_experts:
                raise ValueError("n_active_experts must be between 1 and n_experts")
            if self.d_ff_expert <= 0:
                raise ValueError("d_ff_expert must be positive for a mixture-of-experts model")
            if self.n_dense_layers > self.n_layers:
                raise ValueError("n_dense_layers cannot exceed n_layers")
        elif self.n_active_experts or self.d_ff_expert or self.n_dense_layers:
            raise ValueError("expert fields require n_experts > 0")
        return self

    @property
    def n_moe_layers(self) -> int:
        """§9: layers whose FFN is a set of experts (0 for a dense model)."""
        return self.n_layers - self.n_dense_layers if self.n_experts else 0

    def _params_with_experts(self, experts_per_layer: int) -> int:
        """§9: parameter count with `experts_per_layer` experts counted in each MoE layer."""
        ffn_matrices = 3 if self.ffn_gated else 2
        expert_params = ffn_matrices * self.d_model * self.d_ff_expert
        router_params = self.d_model * self.n_experts
        return (
            self.n_layers * (self.attention_params_per_layer + self.norm_params_per_layer)
            + (self.n_layers - self.n_moe_layers) * self.ffn_params_per_layer
            + self.n_moe_layers * (experts_per_layer * expert_params + router_params)
            + self.embedding_params
        )

    @property
    def ffn_active_width(self) -> Fraction:
        """§9: FFN hidden width a token passes through, averaged over layers (`d_ff` if dense)."""
        dense_layers = self.n_layers - self.n_moe_layers
        active = dense_layers * self.d_ff + self.n_moe_layers * (
            self.n_active_experts * self.d_ff_expert
        )
        return Fraction(active, self.n_layers)

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @property
    def d_kv(self) -> int:
        return self.n_kv_heads * self.d_head

    @property
    def attention_params_per_layer(self) -> int:
        """§1.1: Q and O projections d×d, K and V projections d×d_kv."""
        return 2 * self.d_model * self.d_model + 2 * self.d_model * self.d_kv

    @property
    def ffn_params_per_layer(self) -> int:
        """§1.1: gated FFN (SwiGLU) has three d×d_ff matrices, plain FFN has two."""
        return (3 if self.ffn_gated else 2) * self.d_model * self.d_ff

    @property
    def norm_params_per_layer(self) -> int:
        return 2 * self.d_model

    @property
    def params_per_layer(self) -> int:
        return (
            self.attention_params_per_layer + self.ffn_params_per_layer + self.norm_params_per_layer
        )

    @property
    def embedding_params(self) -> int:
        """§1.1: input embedding, plus an untied LM head if present."""
        return self.vocab_size * self.d_model * (1 if self.tied_embeddings else 2)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def n_params(self) -> int:
        """Total parameters: what must be stored (§1.1, §9)."""
        return self._params_with_experts(self.n_experts)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def n_active_params(self) -> int:
        """Parameters a token passes through: what costs FLOPs (§9). Equals `n_params` if dense."""
        return self._params_with_experts(self.n_active_experts)


class GPUSpec(BaseModel):
    """One accelerator type (MODELING.md §1.2)."""

    model_config = ConfigDict(frozen=True)

    slug: str
    name: str
    memory_bytes: int = Field(gt=0)
    peak_flops_per_s_bf16: float = Field(gt=0)
    peak_flops_per_s_fp8: float | None = None
    hbm_bandwidth_bytes_per_s: float = Field(gt=0)
    nvlink_bandwidth_bytes_per_s: float = Field(gt=0)
    gpus_per_node: int = Field(gt=0)
    internode_bandwidth_bytes_per_s: float = Field(gt=0)

    def peak_flops_per_s(self, precision: Precision) -> float:
        if precision is Precision.FP8:
            if self.peak_flops_per_s_fp8 is None:
                raise ValueError(f"{self.name} has no FP8 tensor cores")
            return self.peak_flops_per_s_fp8
        return self.peak_flops_per_s_bf16


class TrainJob(BaseModel):
    """What the user wants to train and on what (MODELING.md §1.3)."""

    model_config = ConfigDict(frozen=True)

    model: ModelSpec
    gpu: GPUSpec
    n_gpus: int = Field(gt=0)
    seq_len: int = Field(gt=0)
    global_batch_tokens: int = Field(gt=0)
    total_tokens: int = Field(gt=0)
    precision: Precision = Precision.BF16
    zero_stage: ZeroStage | Literal["auto"] = "auto"
    recompute: Recompute | Literal["auto"] = "auto"

    @model_validator(mode="after")
    def _check(self) -> TrainJob:
        if self.global_batch_tokens % self.seq_len:
            raise ValueError("global_batch_tokens must be a multiple of seq_len")
        if self.precision is Precision.FP8 and self.gpu.peak_flops_per_s_fp8 is None:
            raise ValueError(f"{self.gpu.name} does not support fp8 training")
        return self

    @property
    def global_batch_seqs(self) -> int:
        return self.global_batch_tokens // self.seq_len


class ParallelConfig(BaseModel):
    """3D parallelism plus micro-batch size (MODELING.md §1.4)."""

    model_config = ConfigDict(frozen=True)

    tp: int = Field(ge=1)
    pp: int = Field(ge=1)
    dp: int = Field(ge=1)
    micro_batch_seqs: int = Field(ge=1)

    @property
    def n_gpus(self) -> int:
        return self.tp * self.pp * self.dp

    def n_microbatches(self, global_batch_seqs: int) -> int:
        per_step = self.dp * self.micro_batch_seqs
        if global_batch_seqs % per_step:
            raise ValueError(
                f"global batch of {global_batch_seqs} seqs is not divisible by "
                f"dp*micro_batch = {per_step}"
            )
        return global_batch_seqs // per_step


class MemoryBreakdown(BaseModel):
    """Per-GPU memory at peak, in bytes (MODELING.md §2)."""

    weights_bytes: int
    grads_bytes: int
    optimizer_bytes: int
    activation_bytes: int
    logits_bytes: int
    overhead_bytes: int
    capacity_bytes: int

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_bytes(self) -> int:
        return (
            self.weights_bytes
            + self.grads_bytes
            + self.optimizer_bytes
            + self.activation_bytes
            + self.logits_bytes
            + self.overhead_bytes
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def fits(self) -> bool:
        return self.total_bytes <= self.capacity_bytes


class PerfEstimate(BaseModel):
    """One training step on one parallel config (MODELING.md §3)."""

    flops_per_token: float
    flops_per_step: float
    compute_time_s: float
    tp_comm_time_s: float
    pp_comm_time_s: float
    dp_comm_time_s: float
    bubble_time_s: float
    step_time_s: float
    mfu: float
    tokens_per_s: float


class ConfigResult(BaseModel):
    """A parallel config evaluated for a job (MODELING.md §4)."""

    parallel: ParallelConfig
    zero_stage: ZeroStage
    recompute: Recompute
    memory: MemoryBreakdown
    perf: PerfEstimate | None = None
    reason: str | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def feasible(self) -> bool:
        return self.memory.fits


class PriceObservation(BaseModel):
    """One observed rental price (MODELING.md §5)."""

    model_config = ConfigDict(frozen=True)

    provider: str
    gpu_slug: str
    price_usd_per_gpu_hour: Decimal
    billing: str = "on-demand"
    source_url: str
    observed_date: date


class ProviderCost(BaseModel):
    provider: str
    billing: str
    price_usd_per_gpu_hour: Decimal
    cost_usd: Decimal
    observed_date: date
    is_stale: bool
    source_url: str


class CostEstimate(BaseModel):
    """Run cost for one config (MODELING.md §5)."""

    steps: int
    wall_clock_s: float
    gpu_hours: float
    by_provider: list[ProviderCost]
    min_cost_usd: Decimal | None
    median_cost_usd: Decimal | None


class InferJob(BaseModel):
    """What the user wants to serve and on what (MODELING.md §8)."""

    model_config = ConfigDict(frozen=True)

    model: ModelSpec
    gpu: GPUSpec
    n_gpus: int = Field(gt=0)
    prompt_tokens: int = Field(gt=0)
    output_tokens: int = Field(gt=0)
    precision: Precision = Precision.BF16
    batch_seqs: int | Literal["auto"] = "auto"
    utilization: float = Field(default=1.0, gt=0, le=1)

    @model_validator(mode="after")
    def _check(self) -> InferJob:
        if self.precision is Precision.FP8 and self.gpu.peak_flops_per_s_fp8 is None:
            raise ValueError(f"{self.gpu.name} does not support fp8 inference")
        if isinstance(self.batch_seqs, int) and self.batch_seqs < 1:
            raise ValueError("batch_seqs must be at least 1")
        return self

    @property
    def context_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens


class InferMemory(BaseModel):
    """Per-GPU serving memory, in bytes (MODELING.md §8.1)."""

    weights_bytes: int
    kv_cache_bytes: int
    overhead_bytes: int
    capacity_bytes: int

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_bytes(self) -> int:
        return self.weights_bytes + self.kv_cache_bytes + self.overhead_bytes

    @computed_field  # type: ignore[prop-decorator]
    @property
    def fits(self) -> bool:
        return self.total_bytes <= self.capacity_bytes


class InferEstimate(BaseModel):
    """One serving replica of `tp` GPUs running `batch_seqs` sequences (MODELING.md §8)."""

    tp: int
    n_replicas: int
    batch_seqs: int
    max_batch_seqs: int
    memory: InferMemory
    prefill_time_s: float
    decode_step_time_s: float
    decode_compute_time_s: float
    decode_hbm_time_s: float
    decode_tp_comm_time_s: float
    decode_bound: Literal["compute", "memory-bandwidth"]
    time_to_first_token_s: float
    request_time_s: float
    output_tokens_per_s_per_seq: float
    output_tokens_per_s_per_replica: float
    output_tokens_per_s_total: float
    gpu_hours_per_million_output_tokens: float
    reason: str | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def feasible(self) -> bool:
        return self.reason is None and self.memory.fits


class InferProviderCost(BaseModel):
    provider: str
    billing: str
    price_usd_per_gpu_hour: Decimal
    usd_per_million_output_tokens: Decimal
    usd_per_million_total_tokens: Decimal
    observed_date: date
    is_stale: bool
    source_url: str


class InferCostEstimate(BaseModel):
    """Serving cost per million tokens for one replica config (MODELING.md §8.5)."""

    gpu_hours_per_million_output_tokens: float
    by_provider: list[InferProviderCost]
    min_usd_per_million_output_tokens: Decimal | None
    median_usd_per_million_output_tokens: Decimal | None


class SensitivityCase(BaseModel):
    """One input moved while the rest of the scenario is held fixed (MODELING.md §10)."""

    lever: Literal["gpus", "batch", "precision", "efficiency", "price"]
    label: str
    gpu_hours: float | None
    wall_clock_s: float | None
    cost_delta_fraction: float | None
    """Change in dollars at a fixed price per GPU-hour, relative to the scenario."""
    wall_clock_delta_fraction: float | None
    reason: str | None = None
