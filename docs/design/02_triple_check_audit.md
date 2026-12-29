# 02 — Triple-Check Red-Team Audit of Every Benchmark Decision

*Every major methodological choice was audited in 3 passes before writing code:*
*`Pass 1 (Initial Proposal)` → `Pass 2 (Hostile Reviewer #2 / X Reply-Guy Attack)` → `Pass 3 (Hardened Resolution)`.*

---

## Decision 1: What Is the Fair Apple-to-Apple Baseline & X-Axis?

- **Pass 1:** Compare all 4 methods at "50%, 37.5%, 25% compression" against dense `bf16`.
- **Pass 2 (Attacks):**
  1. *"50% sparsity in SWAN CSR-8b is actually `75.8%` memory (`(3k+2)/(2 d_h)`), not `50%`! And KIVI INT4 with group-64 scales/zeros is `28.1%`, not `25%`! Putting nominal ratios on the x-axis fakes the Pareto frontier."*
  2. *"Even dense `bf16` cached decoding vs `bf16` prefill forward pass has `~3.2%` clip rate (`SWAN-here-and-there` Step 1). Without plotting that noise floor, readers mistake CUDA numerical noise for compression drift."*
  3. *"On short sequences (~350 tok), a `b=64` dense buffer + `s=4` sinks is already ~20% uncompressed. What if a dummy sliding window (`s=4, b=64`, zero middle tokens) already solves half the task?"*
  4. *"If KIVI buffers `64..127` tokens before flushing a 64-token channel group while SWAN buffers strictly `64`, KIVI silently gets +32 free uncompressed tokens!"*
- **Pass 3 (Hardened Resolution):**
  1. **Dual-anchor reference stack on EVERY plot:**
     - **Ceiling + Noise Floor:** `dense_bf16` (`1.00×` memory) — gives both accuracy ceiling and exact numerical self-drift floor (dashed horizontal reference line).
     - **Dumb Floor:** `sliding_window` (`s=4` sinks + `b=64` recent, `m_comp = 0.0`) — proves how much of each task actually depends on compressed long-range history.
  2. **Continuous, honest x-axis = Effective Bytes Ratio** (relative to dense `bf16` = `16 bits/elem`), reporting **BOTH**:
     - `m_comp`: asymptotic per-compressed-token byte ratio (including every scale, zero-point, L2 norm, 1-bit QJL sign, and sparse bitmap/CSR index!).
     - `M_eff(L)`: actual realized sequence-level byte ratio averaged over true uncompressed buffer tokens vs compressed tokens in every rollout.
  3. **Identical chunked compression schedule across ALL 4 paradigms (zero buffer-size bias!):** strictly `s = 4` initial sink tokens + `b_min = 64` trailing recent tokens flushed in **identical chunks of `C = 32` tokens** whenever `uncompressed_recent == 96` (`b_min + C`). At every single decode step `t`, every method (Eviction, KIVI with `G = 32`, TurboQuant, FP8, Palu, SWAN) has the **exact same uncompressed token count** (`64..95`, mean `79.5`) and compresses the **exact same token indices** on the exact same steps!
  4. **Uniform per-layer budget contract:** all 4 primary paradigms use **uniform per-layer budgets** (no PyramidKV, no Palu Fisher per-layer rank search, no mixed-precision layers) so we strictly isolate the 4 compression *mechanisms* from orthogonal layer-allocation tricks.
  5. **Honest sparse metadata for SWAN:** plot SWAN using its tightest lossless encoding (**1-bit occupancy bitmap**: `k/d_h + 1/16`), AND report SWAN paper's exact **CSR-8b** (`(3k+2)/(2 d_h)`) alongside it in tables and optional overlay.

---

## Decision 2: Representative Algorithm for Each Paradigm (No Strawmen!)

### 2A. Eviction
- **Pass 1:** Use H2O (cumulative attention heavy-hitters).
- **Pass 2 (Attacks):**
  1. *"Raw cumulative attention $\sum_t A(t, i)$ has severe age bias — early tokens accumulate sums over 1,000 steps while recent tokens only get 10 steps!"*
  2. *"H2O is 2023! Everyone in reasoning uses **R-KV** (NeurIPS 2025: recent-window attention importance minus `λ=0.1` cosine-similarity redundancy) specifically because H2O hoards repetitive CoT tokens."*
  3. *"What about GQA? KV heads are shared across `G = N_q / N_kv` query heads!"*
- **Pass 3 (Hardened Resolution):**
  - Implement **exact R-KV pre-softmax observation-window scoring** (slicing attention logits to historical tokens *before* softmax over the observation window so recent tokens don't steal probability mass from older prefix tokens — verified from NeurIPS 2025 R-KV!) with **per-KV-head** eviction (mean across each KV head's `G` query heads) on the shared `C = 32` flush schedule.
  - Run **BOTH** `evict_h2o` (`λ = 0.0`, pure pre-softmax observation-window importance) AND `evict_rkv` (`λ = 0.1`, exact NeurIPS 2025 redundancy-penalized scoring with diagonal & recent-`-β` cosine masking) — they share 95% of the exact same code!
  - **Query-Agnostic Prefill Fairness on Workload 3 (4K Recall):** compress the 4K context **BEFORE** the question arrives so Eviction can't cheat by peeking at the question (matching Quantization, Low-Rank, SWAN, and real multi-turn/prefix-cache serving) — PLUS a tiny 2-minute `evict_rkv_qaware` ablation to explicitly visualize the query-aware vs. query-agnostic eviction gap!
  - Simulate irreversible per-head eviction via a **permanent `-inf` additive mask** on evicted `(batch, kv_head, pos)` slots — verified bit-for-bit (`< 1e-6` fp32) against physical tensor compaction in Step 0!

### 2B. Quantization
- **Pass 1:** Use KIVI (per-channel K, per-token V at INT8/INT4/INT3/INT2).
- **Pass 2 (Attacks):**
  1. *"Every production RLVR / vLLM stack runs **FP8 E4M3** KV cache (`0.50×`) today — where is it?"*
  2. *"It's late 2026! **TurboQuant** (`arXiv:2504.19874`, ICLR 2026: random orthogonal rotation + Beta Lloyd-Max + 1-bit QJL) is the hottest KV quantization paper on X. Skipping it guarantees immediate 'cool, now test TurboQuant' replies."*
  3. *"Does TurboQuant's 1-bit QJL residual sketch actually reduce logprob drift, or does its random-projection variance hurt tail `p99 |log ρ|` compared to deterministic Lloyd-Max MSE?"*
- **Pass 3 (Hardened Resolution):**
  - Include all three clean quantization tiers:
    1. **`quant_fp8`:** Exact `torch.float8_e4m3fn` with per-head absmax scaling (`0.500×`) — the production default anchor.
    2. **`quant_kivi`:** True asymmetric KIVI (per-channel K along sequence groups of `G=32` matching the shared `C=32` flush stride, per-token V along hidden groups of `G=32`) at `INT8 (0.563×)`, `INT4 (0.313×)`, `INT3 (0.250×)`, `INT2 (0.188×)`.
    3. **`quant_turboquant`:** Exact `arXiv:2504.19874` (fixed random orthogonal $\Pi$ per `(layer, kv_head)`, exact precomputed 1D Beta($d_h$) Lloyd-Max centroids, plus 1-bit QJL unbiased dot-product sketch on K residuals; uniform data-oblivious bits across all channels) at `TQ-4 (0.262×)`, `TQ-3 (0.199×)`, `TQ-2 (0.137×)` — PLUS `TQ-4-mse (0.258×)` and `TQ-3-mse (0.195×)` ablations (no QJL) to directly test QJL's bias-vs-variance trade-off on softmax & logprob drift!

### 2C. Low-Rank
- **Pass 1:** Truncated SVD on KV heads (post-RoPE or naive weight SVD).
- **Pass 2 (Attacks):**
  1. *"Naive weight SVD ignores input activation covariance — Palu / SVD-LLM uses activation-aware SVD!"*
  2. *"Post-RoPE keys have artificially inflated rank due to position rotations! Doing post-RoPE SVD handicaps low-rank unfairly!"*
  3. *"Palu's main ICLR 2025 trick is **Group-Head Low-Rank Decomposition (G-LRD)** across KV heads, not strictly independent per-head SVD!"*
  4. *"`Qwen3` applies **QK-Norm** (`k_norm`) before RoPE, AND `transformers 5.27.1` does NOT pass `cos/sin` into `cache.update(..., kwargs=kwargs)`!"* (Verified directly via `inspect.getsource(Qwen3Attention.forward)`!)
- **Pass 3 (Hardened Resolution):**
  - Hook `model.model.rotary_emb` once per forward pass to capture exact `(cos, sin)`. Un-apply exact inverse RoPE `(cos, -sin)` to recover exact pre-RoPE keys (post-`k_norm` on Qwen3!).
  - Calibrate **activation-aware pre-RoPE SVD** via streaming `float64` Gram matrices on the exact same 64 train-split calibration sequences as SWAN:
    1. **Primary (`lowrank_palu`):** Pre-RoPE activation-aware **Cross-KV-Head Joint SVD (G-LRD)** across concatenated KV heads (`N_kv * d_h`), keeping rank `R = r_ratio * N_kv * d_h` (`r_ratio ∈ {0.50, 0.375, 0.25, 0.1875}`).
    2. **Ablation 1 (`lowrank_perhead`):** Pre-RoPE Per-KV-Head SVD (`0.50, 0.25`) — measures cross-head sharing gain.
    3. **Ablation 2 (`lowrank_postrope`):** Post-RoPE static top-`r` columns of SWAN's exact $P_{QK}, P_{VO}$ (`0.50, 0.375, 0.25`) — directly contrasts static low-rank vs. dynamic coordinate pruning in the *same* basis AND proves why pre-RoPE matters!

### 2D. Coordinate Pruning
- **Pass 1:** Exact SWAN (`P_QK, P_VO` + top-`k` pruning).
- **Pass 2 (Attacks):**
  1. *"How much of SWAN's gain is the SVD rotation vs. just zeroing small coordinates?"*
  2. *"In `SWAN-here-and-there` Step 1, exact Algorithm 1 pruned the first ~20 prompt/sink tokens because `prompt_len > b=64`!"*
- **Pass 3 (Hardened Resolution):**
  - Primary: **`prune_swan`** with `s=4` protected sinks + `b=64` recent buffer (fixing the sink-pruning quirk so all 4 paradigms share identical sink protection), swept at `k/d_h ∈ {0.50, 0.4375, 0.375, 0.3125, 0.25, 0.1875}` (hitting exact `0.500, 0.375, 0.250` effective memory with 1-bit bitmap AND matching `SWAN-here-and-there` ratios!).
  - Ablation: **`prune_unrotated`** (raw top-`k` without $P_{QK}, P_{VO}$) at `k/d_h ∈ {0.4375, 0.3125}` to isolate the exact value of SWAN's orthogonal basis.

---

## Decision 3: Confounding in Drift Measurement (Trajectory Divergence Trap!)

- **Pass 1:** Generate rollouts with compressed cache, then run dense forward pass on those rollouts to measure `ρ_t = π_dense / π_comp`.
- **Pass 2 (Attack):**
  - *"Hold on! If Eviction collapses into a repetitive loop ('so x = 1, so x = 1, ...'), those looping tokens are super predictable (low entropy), which can make Eviction's `mean |log ρ|` look ARTIFICIALLY LOW even while its accuracy died! Comparing drift across DIFFERENT method-generated strings is confounded!"*
- **Pass 3 (Hardened Resolution — Dual Drift Protocol):**
  - **Mode 1 — On-Policy Rollout Drift (RLVR Ground Truth):** Score each method's own generated rollouts with dense $\pi_{\text{dense}}$. This is the EXACT importance ratio $\rho_t$ an online RLVR trainer (GRPO/PPO/TIS/IcePop) actually experiences!
  - **Mode 2 — Teacher-Forced Matched-Trajectory Drift (Zero-Confounder Distribution Audit):** Take the **exact same dense-generated greedy trajectories** and replay them step-by-step under every compressed cache alongside a dense cache! Computes **exact full-vocabulary 152K-vocab `KL(π_dense || π_comp)`**, **`JSD`**, **`TV`**, **`top1_flip_rate`**, **`first_divergence_step`**, and **layer-wise attention output L2 error** on 100% identical prefixes!

---

## Decision 4: Left-Padding, Prefill-vs-Decode, Sampling & Calibration Traps

- **Pass 1:** Reuse `swan_rlvr` batch loop directly.
- **Pass 2 (Attacks):**
  1. **Left-Padding Sink Bug:** Under `padding_side="left"`, slicing `[:, :, :4, :]` protects PAD tokens instead of true BOS/sink tokens!
  2. **Prefill-Only Retrieval Bug:** On long-prompt / short-answer retrieval (4K Multi-Needle), if compression only triggers on decode step 1 (`s_new == 1`), then **token 0 of the answer is generated from 100% uncompressed prefill logits**!
  3. **Qwen3 `<think>` Sampling & Calibration Trap:** `Qwen3` thinking mode loops under greedy `T=0`, and plain MATH train answers don't contain `<think>` blocks (calibration shift for SWAN/Palu!). Also `top_p < 1.0` warps sampling probabilities and corrupts exact `ρ_t = π_dense / π_comp`.
  4. **Symbolic Grading Bug:** Regex float parsing fails on MATH-500 symbolic answers (`\frac{\sqrt{3}}{2}`, `2\pi`, coordinates).
- **Pass 3 (Hardened Resolutions):**
  1. **Per-sample `pad_len` tracking:** Compute `first_valid_idx = (attention_mask == 1).float().argmax(dim=1)` at prefill; protect `[first_valid_idx[b], first_valid_idx[b] + s)` per batch item and never count pad slots in eviction budgets or KIVI groups.
  2. **Two-stage Context → Question prefill on Workload 3 (4K Recall):** Prefill the 4K context → compress `[s, L_ctx - b)` immediately → prefill the short question + decode answer against the compressed context cache so even token 0 reads compressed KV!
  3. **Clean unwarped sampling + in-domain `<think>` calibration:** Use `T = 0.6, top_p = 1.0, top_k = 0` for `Qwen3` (`T = 0.8, top_p = 1.0, top_k = 0` for `Qwen2.5`), plus greedy `T = 0` for deterministic `C→W` & `first_divergence`. Generate 64 dense `<think>` trajectories on **MATH train split** (zero eval leakage!) to calibrate SWAN & Palu in-domain, AND add a targeted **out-of-domain calibration check** (WikiText-2 basis evaluated on MATH-500) to honestly expose calibration sensitivity of data-dependent methods!
  4. **Exact symbolic grading:** Use `math-verify` + `sympy` fallback on MATH-500, unit-tested on 50 diverse gold expressions in Step 0.

---

## Decision 5: Workloads, Model Scale & Statistical Power

- **Pass 1:** Run only `Qwen2.5-1.5B` GSM8K (`~350 tok`) + `Qwen3-1.7B` MATH-500.
- **Pass 2 (Attacks):**
  1. *"Both models are ~1.5B–1.7B — people will ask if the paradigm ranking holds at 8B!"*
  2. *"Math-only benchmarks miss prefill-heavy long-context recall where eviction and quantization diverge sharply!"*
  3. *"Single-number accuracy diffs without confidence intervals get dismissed as noise!"*
- **Pass 3 (Hardened 3-Workload + Scale-Check Design):**
  1. **Workload 1 (Short CoT + Tight GQA `N_kv=2`):** `Qwen2.5-1.5B-Instruct`, GSM8K (`N=200`, `G=4` sampled + `1` greedy, `max_new=512`). Direct bridge to `SWAN-here-and-there`.
  2. **Workload 2 (Main Event — Long `<think>` CoT + Wide GQA `N_kv=8` + QK-Norm):** `Qwen3-1.7B`, MATH-500 (`N=100` stratified: 20 per Level 1–5, `G=4` sampled + `1` greedy, `max_new=3072`).
  3. **Workload 3 (Prefill-Heavy Long-Context Exact Recall):** `Qwen3-1.7B`, synthetic 4K **Multi-Key/Multi-Value Needle + Variable Tracking** (`N=100` prompts across depths `0%..100%`, greedy + exact answer-token logprob/KL).
  4. **Scale Verification Slice:** `Qwen3-8B` at 1 matched mid-budget (`~0.28–0.38×`) across all 4 primary methods + `dense` + `sliding_window` on MATH-500 + 4K Recall to verify paradigm ranking persists at 8B.
  5. **Paired Bootstrap Significance:** Every accuracy delta vs. `dense_bf16` reports **95% paired bootstrap CI** and paired p-value across prompt IDs (since all methods share identical prompt IDs and seeds!).

---

## Decision 6: "No Regrets" Telemetry Persistence

- **Pass 1:** Aggregate metrics into JSON during the run and discard per-token tensors.
- **Pass 2 (Attack):** *"Once Modal shuts down, if you want a new IcePop threshold (`[0.8, 1.25]` vs `[0.5, 2.0]`), a different entropy cutoff, or CTPO cumulative sequence ratios, you'd have to re-run GPUs!"*
- **Pass 3 (Hardened Resolution):**
  - Save lightweight compressed **`tokens.npz`** (`float16`/`uint16`, ~5–15 MB/run) + **`rollouts.jsonl`** for EVERY run! Any new quantile, clip epsilon, IcePop window, sequence MIS/CTPO statistic, reflection-token filter, or bootstrap test can be computed locally on CPU in 2 seconds for `$0`.
