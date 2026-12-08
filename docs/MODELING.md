# ComputeQuote Modeling Spec (v0.2)

Source of truth for every equation in `engine/`. Each engine function cites the
section it implements. Changing an equation means changing this file and a test.

## §0 Units and naming
- Every numeric name carries its unit: `memory_bytes`, `step_time_s`,
  `peak_flops_per_s`, `price_usd_per_gpu_hour`, `global_batch_tokens`.
- Bytes are bytes (not GB). FLOPs are floating-point operations (a multiply-add
  is 2 FLOPs). Dollars are `Decimal`, rounded half-up to cents only at the end.
- Symbols: `L` layers, `d` d_model, `h` heads, `h_kv` KV heads, `d_ff` FFN
  width, `V` vocab, `s` seq_len, `b` micro-batch in sequences, `m` micro-batches
  per step per pipeline, `N` parameter count, `tp`/`pp`/`dp` parallel degrees.

## §1 Inputs

### §1.1 ModelSpec (dense decoder-only transformer)
- `d_head = d / h`, `d_kv = h_kv · d_head` (GQA; MHA when `h_kv = h`).
- Attention params per layer: `2·d² + 2·d·d_kv` (Q, O are d×d; K, V are d×d_kv).
- FFN params per layer: `3·d·d_ff` if gated (SwiGLU) else `2·d·d_ff`.
- Norm params per layer: `2·d`.
- Embedding params: `V·d`, plus another `V·d` for an untied LM head.
- `N = L·(attn + ffn + norm) + embeddings`.
- Check: Llama 3 70B → 70.55B; Llama 3.1 405B → 405.8B; Llama 2 7B → 6.74B.

### §1.2 GPUSpec
`memory_bytes`, `peak_flops_per_s_bf16`, `peak_flops_per_s_fp8` (None if
unsupported), `hbm_bandwidth_bytes_per_s`, `nvlink_bandwidth_bytes_per_s`
(per-GPU all-reduce bus bandwidth inside a node), `gpus_per_node`,
`internode_bandwidth_bytes_per_s` (per-GPU share of the node's NIC bandwidth).
Peak FLOP/s are **dense** tensor-core figures (no 2:4 sparsity).

### §1.3 TrainJob
`model, gpu, n_gpus, seq_len, global_batch_tokens, total_tokens, precision ∈
{bf16, fp8}, zero_stage ∈ {0,1,2,3,auto}, recompute ∈ {none, selective, full,
auto}`. Optimizer is AdamW with fp32 master weights. `global_batch_seqs =
global_batch_tokens / seq_len` must be an integer.

### §1.4 ParallelConfig
`tp, pp, dp, micro_batch_seqs`. Constraints: `tp·pp·dp = n_gpus`;
`tp | gpus_per_node` (TP stays inside a node); `tp | h_kv` (each TP rank owns
whole KV heads); `pp ≤ L` (stages may be uneven: the largest stage holds
`ceil(L / pp)` layers and governs memory and time); `m = global_batch_seqs /
(dp · micro_batch_seqs)` is an integer ≥ 1. Pipeline schedule is 1F1B.

## §2 Memory model (bytes per GPU at peak)

### §2.1 Parameters, gradients, optimizer
Bytes per parameter: weights 2 (bf16; fp8 training still keeps a bf16 copy),
grads 2, optimizer 12 (fp32 master + Adam m + v). `params_per_gpu = N / (tp·pp)`
(a known approximation: parameters are split evenly over stages and the
embeddings are not placed on a particular stage, while activations in §2.3 use
the largest stage's `ceil(L / pp)` layers, so parameter memory on the largest
stage is slightly understated when `pp` does not divide `L`).

ZeRO shards over `dp`:
| stage | weights        | grads          | optimizer       |
|-------|----------------|----------------|-----------------|
| 0     | 2·P            | 2·P            | 12·P            |
| 1     | 2·P            | 2·P            | 12·P / dp       |
| 2     | 2·P            | 2·P / dp       | 12·P / dp       |
| 3     | 2·P / dp       | 2·P / dp       | 12·P / dp       |
where `P = params_per_gpu`.

### §2.2 Activation bytes per token per layer
Assumes sequence parallelism whenever `tp > 1`, FlashAttention (no `s²` score
tensor), no dropout, gated FFN. Derived from Korthikanti et al. 2022 §4.
`act_bytes = 2` for bf16, `1` for fp8.

| recompute  | stored per token per layer                 | notes |
|------------|--------------------------------------------|-------|
| none       | `(18·d + 8·d_ff) · act_bytes/2 / tp`        | attention block 12d, FFN 2d + 8·d_ff, norms 4d |
| selective  | `(8·d + 8·d_ff) · act_bytes/2 / tp`         | attention block recomputed, only its input kept |
| full       | `2·d / tp` + one layer of `none` transient  | only layer inputs kept; one layer rebuilt at a time |

### §2.3 Activations at peak
- `layers_per_gpu = ceil(L / pp)` (largest stage); micro-batches resident on
  the first stage under 1F1B: `min(pp, m)`.
- `activation_bytes = layers_per_gpu · min(pp, m) · b · s · per_token_per_layer`
  (+ for `full`: `b · s · (18·d + 8·d_ff) · act_bytes/2 / tp` once).
- Logits on the last stage in fp32: `logits_bytes = b · s · V · 4 / tp`.

### §2.4 Total and feasibility
`total_bytes = weights + grads + optimizer + activations + logits +
FRAMEWORK_OVERHEAD_BYTES` (4 GiB). Feasible iff `total_bytes ≤ memory_bytes`.

Invariants: weights+grads+optimizer are non-increasing in `tp`, `pp`, `dp` and
ZeRO stage; activations are non-increasing in `tp` and in recompute strictness
(none ≥ selective ≥ full); infeasible configs are never ranked.

## §3 Performance model (one training step)

### §3.1 FLOPs
- Dense fwd+bwd per token: `6·N`. Attention core (QKᵀ and AV, fwd+bwd):
  `12·L·s·d`.
- `flops_per_token = 6·N + 12·L·s·d`, plus recompute: `selective` adds
  `4·L·s·d`; `full` adds `2·N + 4·L·s·d` (a second forward).
- `flops_per_step = global_batch_tokens · flops_per_token`;
  `flops_per_gpu = flops_per_step / n_gpus`.

### §3.2 Roofline compute time
- `t_compute = flops_per_gpu / (peak_flops_per_s(precision) · MATMUL_EFFICIENCY)`.
- HBM floor: `bytes_moved = 3 · params_per_gpu · 2 + 2 · activation_bytes_total`
  where `activation_bytes_total` is the whole step's activations written and
  read once (`m` micro-batches × §2.3 per-micro-batch bytes);
  `t_hbm = bytes_moved / hbm_bandwidth_bytes_per_s`.
- `t_work = max(t_compute, t_hbm)`.

### §3.3 Tensor-parallel communication
Per layer per micro-batch, 4 collectives (2 forward, 2 backward), each a
reduce-scatter/all-gather pair moving `2·(tp−1)/tp · b·s·d·act_bytes` through
`nvlink_bandwidth_bytes_per_s`. Total
`t_tp = 4 · layers_per_gpu · m · 2·(tp−1)/tp · b·s·d·act_bytes / nvlink_bw`
when `tp > 1`, else 0. Not overlapped (`TP_OVERLAP_FRACTION = 0`).

### §3.4 Data-parallel communication
Gradient reduce-scatter + all-gather: `2·(dp−1)/dp · params_per_gpu · 2` bytes.
ZeRO-3 adds two parameter all-gathers of the same volume (×3 total). Link is
NVLink if `n_gpus ≤ gpus_per_node`, else inter-node. Exposed time
`t_dp = volume / bw · (1 − DP_OVERLAP_FRACTION)`; 0 when `dp = 1`.

### §3.5 Pipeline communication and bubble
- Point-to-point activations: `t_pp = 2·(pp−1)·m · b·s·d·act_bytes / link_bw`
  (link = NVLink if `tp·pp ≤ gpus_per_node`, else inter-node); 0 when `pp = 1`.
- 1F1B bubble: `bubble_fraction = (pp−1)/m`;
  `t_step = (t_work + t_tp + t_dp) · (1 + (pp−1)/m) + t_pp`;
  `bubble_time_s = (t_work + t_tp + t_dp) · (pp−1)/m`.

### §3.6 Derived
- `MFU = global_batch_tokens · 6·N / (t_step · n_gpus · peak_flops_per_s)`
  (model-FLOPs convention, as in the Llama and PaLM papers; attention and
  recompute FLOPs are excluded from the numerator).
- `tokens_per_s = global_batch_tokens / t_step`.

## §4 Config search
Enumerate `tp ∈ divisors(gpus_per_node) ∩ divisors(h_kv)`, `pp ∈ 1..L`
with `tp·pp | n_gpus`, `dp = n_gpus / (tp·pp)`, `micro_batch_seqs ∈
MICRO_BATCH_CANDIDATES` with `global_batch_seqs % (dp·b) = 0`; if `zero_stage`
or `recompute` is `auto`, enumerate all values. Evaluate §2 → infeasible configs
carry a reason (`needs X GB, GPU has Y GB`); feasible configs get §3 and are
ranked by ascending `step_time_s`. Ties break toward smaller `pp`, then smaller
`tp`. Target: p95 search time < 1 s.

## §5 Cost
- `steps = ceil(total_tokens / global_batch_tokens)`.
- `wall_clock_s = steps · step_time_s`; `gpu_hours = n_gpus · wall_clock_s / 3600`.
- `cost_usd = Decimal(gpu_hours) · price_usd_per_gpu_hour`, quantized to cents
  half-up. Computed per price observation for the job's GPU; `min` and `median`
  reported. An observation is `is_stale` if older than `STALE_AFTER_DAYS` (14)
  relative to the supplied `today`.
- Prices are a list of observations `(provider, gpu_slug, price_usd_per_gpu_hour,
  billing, source_url, observed_date)`. Nightly collectors (`collectors/`) write
  `data/prices.json`: RunPod list prices per cloud tier, and for Vast.ai the
  median per-GPU price over rentable, verified, on-demand offers (at least 3),
  where per-GPU price is `dph_total / num_gpus`.
- The curated table (`engine/prices.py`) covers providers without a collector.
  `merge_prices` drops a curated observation when a collected one exists for the
  same `(provider, gpu_slug)`. Curated rows keep their original observation date,
  so they are flagged stale until re-verified.
- The engine takes the observation list and `today` as arguments (no file,
  network or clock I/O); the API loads the file and passes it in.

## §6 Validation against published runs
`engine/validation.py` holds reported GPU-hours for 11 public runs with the
cluster size, sequence length and global batch used for each (stated where the
source gives them, otherwise assumed and marked so in the run's notes). For each
run the search picks the best config and `gpu_hours` is compared with the
reported figure. Target: `|predicted / reported − 1| ≤ 0.25`.

| run | source | reported GPU-h | ratio at v0.2 |
|---|---|---|---|
| LLaMA 7B / 13B / 33B / 65B (A100) | LLaMA paper, Tables 2 and 15 | 82,432 / 135,168 / 530,432 / 1,022,362 | 0.97 / 1.11 / 1.02 / 1.04 |
| Llama 2 7B / 13B / 70B (A100) | Llama 2 paper, Table 2 | 184,320 / 368,640 / 1,720,320 | 0.92 / 0.86 / 0.96 |
| Llama 3.1 8B / 70B / 405B (H100) | Llama 3.1 model card | 1.46M / 7.0M / 30.84M | 0.38 / 0.67 / 1.11 |
| DeepSeek-V3 (2048 H800, FP8, MoE) | DeepSeek-V3 report, Table 1 | 2.664M | 0.57 |

8 of 11 runs are within ±25%. `MATMUL_EFFICIENCY = 0.55` was calibrated on
2026-11-05 against the Llama 2 and Llama 3.1 runs only; the four LLaMA runs were
added on 2026-12-07 with no constant changed, so they are an out-of-sample
check. They are not independent of each other: all four share the A100 and the
same efficiency constant.

Reported figures include restarts, evaluation and checkpointing, which the
engine does not model. Llama 3.1 8B (0.38) and 70B (0.67) miss because the
model-card GPU-hours cover every training stage, not just the 15T-token
pretraining run that is modeled. DeepSeek-V3 (0.57) misses because §9 does not
model expert-parallel communication or the lower efficiency of many small
expert GEMMs. All three stay in the table as known misses rather than being
fitted. `GET /v1/validation` and the web validation page serve this
table live from the engine.

## §7 Assumptions (engine/constants.py)
| constant | value | why |
|---|---|---|
| `BYTES_PER_PARAM_*` | 2 / 2 / 12 | mixed-precision AdamW, Megatron/ZeRO convention |
| `FRAMEWORK_OVERHEAD_BYTES` | 4 GiB | CUDA context, NCCL buffers, fragmentation |
| `ACTIVATION_COEFFS` | see §2.2 | Korthikanti et al. 2022 adapted to gated FFN, no dropout |
| `MATMUL_EFFICIENCY` | 0.55 | effective fraction of peak over a whole step (GEMMs ~0.65–0.75 diluted by memory-bound kernels); started at 0.70, calibrated to 0.55 on the §6 runs on 2026-11-05 |
| `DP_OVERLAP_FRACTION` | 0.8 | gradient all-reduce overlapped with backward |
| `TP_OVERLAP_FRACTION` | 0.0 | TP collectives sit on the critical path |
| `MICRO_BATCH_CANDIDATES` | 1…32 | powers of two |
| `STALE_AFTER_DAYS` | 14 | price freshness flag |
| `SENSITIVITY_*` | ×0.5 and ×2; ±20%; 0.45 and 0.65 | lever sizes for §10 |
| `KV_CACHE_BYTES_PER_ELEMENT` | 2 | KV cache kept in bf16 (§8.1) |
| `INFERENCE_MAX_BATCH_SEQS` | 256 | cap on the automatic serving batch (§8.1) |

## §8 Inference (serving)
Symbols: `p` prompt tokens and `o` output tokens per request, `c = p + o` full
context, `b` sequences served at once by one replica, `tp` GPUs per replica,
`w` weight bytes per parameter (2 for bf16, 1 for fp8).

**Status: not validated.** §6 checks training only. §8 reuses
`MATMUL_EFFICIENCY`, which was calibrated on training steps, and assumes a
batch-synchronous server: all `b` sequences prefill together and then decode
together. Real servers use continuous batching, so time to first token here is
pessimistic at large `b`, and tokens per second is a roofline upper bound.

### §8.1 Memory (bytes per GPU)
- Weights: `ceil(N · w / tp)`.
- KV cache per sequence: `2 · L · d_kv · c · 2` bytes (K and V, bf16, sized for
  the full context); per GPU `ceil(b · kv_per_seq / tp)`.
- Overhead: `FRAMEWORK_OVERHEAD_BYTES`.
- `max_batch_seqs = floor((capacity − overhead − weights) · tp / kv_per_seq)`,
  0 if the weights alone do not fit. With `batch_seqs = auto`,
  `b = max(1, min(max_batch_seqs, INFERENCE_MAX_BATCH_SEQS))`.

### §8.2 One forward pass
A pass computes `n` new tokens per sequence against `c'` tokens of context.
- `forward_flops_per_token = 2·N + 4·L·c'·d` (the forward third of §3.1).
- `t_compute = b · n · forward_flops_per_token / tp / (peak_flops_per_s · MATMUL_EFFICIENCY)`.
- HBM floor: every weight and the batch's KV cache are read once:
  `t_hbm = (N·w + b · 2·L·d_kv·c'·2) / tp / hbm_bandwidth_bytes_per_s`.
- Tensor parallel: 2 collectives per layer, each `2·(tp−1)/tp · b·n·d·2` bytes:
  `t_tp = 2 · L · 2·(tp−1)/tp · b·n·d·2 / nvlink_bw`; 0 when `tp = 1`.
- `t_pass = max(t_compute, t_hbm) + t_tp`.
- Prefill: `n = p`, `c' = p`. Decode step: `n = 1`, `c' = p + o/2` (mean context
  over the generation). `decode_bound` names the larger of `t_compute`, `t_hbm`.

### §8.3 Replica size
Candidates: `tp | gpus_per_node`, `tp | h_kv`, `tp ≤ n_gpus`. Each is evaluated;
feasible ones are ranked by GPU-hours per million output tokens.
`n_replicas = floor(n_gpus / tp)`.

### §8.4 Latency and throughput
- `request_time_s = t_prefill + o · t_decode`.
- `time_to_first_token_s = t_prefill + t_decode`.
- `output_tokens_per_s_per_seq = 1 / t_decode`.
- `output_tokens_per_s_per_replica = b · o / request_time_s`.
- `output_tokens_per_s_total = per_replica · n_replicas · utilization`.
- `gpu_hours_per_million_output_tokens = tp / per_replica / utilization · 10⁶ / 3600`,
  where `utilization ∈ (0, 1]` is the fraction of time replicas are busy.

### §8.5 Cost
`usd_per_million_output_tokens = gpu_hours_per_million_output_tokens · price`,
charging the whole request to its output tokens;
`usd_per_million_total_tokens` multiplies that by `o / (p + o)`. Both are
quantized half-up to $0.0001. Computed per price observation as in §5.

## §9 Mixture of experts (MoE)
`ModelSpec` gains `n_experts` (experts per MoE layer, shared ones included; 0
means dense), `n_active_experts` (experts a token passes through, shared ones
included), `d_ff_expert` (hidden width of one expert) and `n_dense_layers`
(leading layers that keep the dense FFN of width `d_ff`).
`n_moe_layers = L − n_dense_layers`.

- Expert params: `3·d·d_ff_expert` if gated else `2·d·d_ff_expert`. Router
  params per MoE layer: `d · n_experts`.
- `N` (stored) `= L·(attn + norm) + n_dense_layers·ffn(d_ff)
  + n_moe_layers·(n_experts·expert + router) + embeddings`.
- `N_active` (computed per token) is the same with `n_active_experts` in place
  of `n_experts`. For a dense model `N_active = N`.
- Memory (§2.1) and data-parallel gradient volume (§3.4) use `N`: every expert
  is stored, has gradients and optimizer state.
- FLOPs (§3.1), MFU (§3.6) and inference forward FLOPs (§8.2) use `N_active`.
- Activation memory (§2.2) uses `ffn_active_width`, the layer-averaged FFN
  width a token passes through:
  `(n_dense_layers·d_ff + n_moe_layers·n_active_experts·d_ff_expert) / L`,
  in place of `d_ff`.
- Check: DeepSeek-V3 preset → `N` = 672.2B, `N_active` = 38.7B (report: 671B
  and 37B; the preset uses standard attention in place of MLA).

**Not modeled:** expert parallelism and its all-to-all token exchange, load
imbalance across experts, and the lower GEMM efficiency of many small expert
matrices. The search still partitions with `tp`, `pp` and `dp` only, so MoE
predictions are expected to run low (DeepSeek-V3: 0.57, §6).

## §10 Sensitivity analysis
For a feasible training scenario the search is re-run with one input moved and
everything else held fixed. Each case reports `gpu_hours`, `wall_clock_s`,
`cost_delta_fraction = gpu_hours / base_gpu_hours − 1` (the change in dollars at
a fixed price per GPU-hour) and `wall_clock_delta_fraction`.

| lever | cases |
|---|---|
| `gpus` | `n_gpus × 0.5` and `× 2` |
| `batch` | `global_batch_tokens × 0.5` and `× 2` |
| `precision` | the other of bf16 / fp8 |
| `efficiency` | `MATMUL_EFFICIENCY` = 0.45 and 0.65 (calibrated value 0.55) |
| `price` | price per GPU-hour −20% and +20%: `cost_delta_fraction` is the delta itself and time is unchanged |

A case whose job is invalid (for example a batch that is no longer a multiple
of `seq_len`, or fp8 on a GPU without it) or has no feasible config carries a
`reason` and no numbers. The efficiency lever shows how much of the estimate
rests on the one calibrated constant.
