# 03 — Master Benchmark Specification & Parameter Schema

*Pre-run design blueprint locked before implementation. Final executed run covers 113 configs across W1 (`N=200`), W2 (`N=150`), and W3 (`N=100`, plus prompt-protected `R-KV` ablations; `W4` 8B scale slice skipped) — see [README.md](../../README.md) and `results/` for final verified numbers.*

---

## 1. Unified Fairness Contract (Applies to ALL Methods)

1. **Identical Uncompressed Window & Flush Schedule:** `s = 4` true initial sink tokens (accounting for left-padding per sequence!) + `b_min = 64` trailing recent tokens flushed in **identical `C = 32` token chunks** whenever `uncompressed_recent == 96`. Every method compresses the exact same token indices on the exact same decode steps — zero buffer-size asymmetry (including KIVI `G=32` and chunked R-KV).
2. **Uniform Per-Layer Budgets:** All 4 primary methods allocate uniform memory across layers (no PyramidKV, Fisher rank search, or mixed-precision layers), cleanly isolating compression *mechanisms* from orthogonal layer-budgeting tricks.
3. **Query-Agnostic Prefill Compression (W3 Recall):** On 4K Multi-Needle / Variable Tracking, the 4K context is compressed *before* the question is seen (so Eviction cannot cheat by peeking at the query; a small `evict_rkv_qaware` ablation explicitly measures the query-aware vs. query-agnostic gap).
4. **Shared Calibration Set + OOD Robustness Check (Zero Leakage):** Calibrated methods (`prune_swan`, `lowrank_palu`, `lowrank_perhead`, `lowrank_postrope`) fit their `float64` Gram matrices on the **exact same 64 train-split sequences** (GSM8K train for W1; 64 dense `<think>` MATH-train rollouts for W2–W3). Data-oblivious methods (`evict_*`, `quant_*`, `prune_unrotated`) use zero calibration. A dedicated **WikiText-2 OOD calibration probe** tests SWAN & Palu on MATH-500 and 4K Recall to honestly quantify calibration dependence.
5. **Shared Eval Prompts, Seeds & Unwarped Sampler:** Identical prompt order, identical RNG seed per config, unwarped temperature sampling (`top_p = 1.0, top_k = 0`) so `log_softmax(logits / T)` matches the exact sampling distribution with zero warper bias.
6. **Honest Byte Accounting (Primary X-Axis):** Every point records BOTH asymptotic compressed-token ratio `m_comp` (including all metadata bits) and true sequence-averaged `M_eff(L)` from actual uncompressed vs. compressed token counts.
7. **Scope Honesty:** Exact algorithmic simulation in PyTorch (`bf16` compute, `fp32` logprob/metric accumulation) isolating mathematical accuracy and distribution drift at matched memory footprint — NOT custom CUDA/Triton throughput kernels.

---

## 2. Exact Method & Memory Matrix (`d_h = 128`, Dense `bf16` = `16.0 bits/elem`)

| Family | Method Key | Exact Algorithm | Sweep Points (`m_comp` vs Dense `bf16`) | Notes / Metadata Formula |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline** | `dense_bf16` | Stock SDPA `bf16` KV cache | `1.000` | Accuracy ceiling + `bf16` numerical drift noise floor |
| **Baseline** | `sliding_window` | `s=4` sinks + `b=64` recent only | `0.000` | Lower-bound floor proving task relies on long-range KV |
| **1. Eviction** | `evict_h2o` | Per-KV-head pre-softmax observation-window attn (`λ=0`) | `0.500, 0.375, 0.250, 0.125` | `m_comp = r` (token index amortized `~0.8%`, noted) |
| **1. Eviction** | `evict_rkv` | Per-KV-head R-KV (`I - 0.1·R`, NeurIPS 2025, exact pre-softmax) | `0.500, 0.375, 0.250, 0.125` | `m_comp = r`; fixes CoT repetition hoarding (+ W3 `qaware` ablation) |
| **2. Quant** | `quant_fp8` | Per-head absmax `float8_e4m3fn` | `0.500` | Production vLLM/SGLang baseline |
| **2. Quant** | `quant_kivi` | Per-channel K (`G=32`) + per-token V (`G=32`) | `INT8 (0.563), INT4 (0.313), INT3 (0.250), INT2 (0.188)` | `(q + 32/32) / 16` (fp16 scale + zero per group; aligns with `C=32` flush!) |
| **2. Quant** | `quant_turboquant` | Random orth $\Pi$ + Beta Lloyd-Max + 1b QJL on K | `TQ-4 (0.262), TQ-3 (0.199), TQ-2 (0.137)` + `TQ-4/3-mse` | K: `(q+0.25)/16`, V: `(q+0.125)/16` (fp16 norms + 1b QJL; uniform bits) |
| **3. Low-Rank** | `lowrank_palu` | Pre-RoPE activation-aware **G-LRD** (cross-KV-head SVD) | `0.500, 0.375, 0.250, 0.1875` | `m_comp = R / (N_kv · d_h)`, zero per-token metadata |
| **3. Low-Rank** | `lowrank_perhead` | Pre-RoPE activation-aware per-KV-head SVD *(ablation)* | `0.500, 0.250` | Isolates cross-head sharing benefit |
| **3. Low-Rank** | `lowrank_postrope` | Post-RoPE static top-`r` of SWAN $P_{QK}, P_{VO}$ *(ablation)* | `0.500, 0.375, 0.250` | Isolates RoPE rank inflation + static vs. dynamic SWAN |
| **4. Pruning** | `prune_swan` | SWAN post-RoPE SVD rotation + per-token top-`k` | `k/d_h ∈ {0.50, 0.4375, 0.375, 0.3125, 0.25, 0.1875}` | 1-bit bitmap: `k/d_h + 0.0625` → `{0.563, 0.500, 0.438, 0.375, 0.313, 0.250}`; also logs CSR-8b `(3k+2)/(2 d_h)` |
| **4. Pruning** | `prune_unrotated` | Raw unrotated per-token top-`k` *(ablation)* | `k/d_h ∈ {0.4375 (0.500), 0.3125 (0.375)}` | Isolates value of SWAN's orthogonal SVD rotation |

*(Core sweep = **24 configs**; full sweep with all ablations = **36 configs**.)*

---

## 3. Complete Evaluation Parameters (The 6-Group Judgment Rubric)

### Group A — Task Accuracy & Structural Health (Mode 1: Sampled + Greedy)
1. `avg@G` + **95% paired bootstrap CI** and paired `p`-value vs `dense_bf16`.
2. `pass@G` (exploration / reasoning diversity retention).
3. `greedy@1` accuracy.
4. **Paired Transition Rates vs. Dense (`C→C`, `C→W`, `W→C`, `W→W`)** — specifically **`C→W` Regression Rate** = `P(comp wrong | dense right)`.
5. **Difficulty-stratified accuracy** (MATH Levels 1–5) & **Depth-stratified accuracy** (4K Recall needle position bins `0–25%, 25–50%, 50–75%, 75–100%`).
6. **Degeneration / Structural Health:**
   - `boxed_rate` (parseable final answer rate)
   - `think_close_rate` (fraction closing `</think>` cleanly on `Qwen3`)
   - `truncation_rate` (hit `max_new_tokens` without EOS)
   - `repetition_loop_rate` (any 16-gram repeated ≥ 3 times)
   - `mean_gen_len`, `median_gen_len`, `len_ratio_vs_dense`

### Group B — Off-Policy / RLVR Token-Level Drift (Mode 1: On-Policy Rollouts)
Let $\log \rho_t = \log \pi_{\text{dense}}(y_t \mid x, y_{<t}) - \log \pi_{\text{comp}}(y_t \mid x, y_{<t})$ and $\rho_t = \exp(\log \rho_t)$:
7. **Bulk drift:** `mean_abs_log_rho`, `median_abs_log_rho`, `rmse_log_rho`, signed `mean_log_rho` (systematic bias), Schulman `k3_kl = E[(ρ - 1) - log ρ]`.
8. **Tail risk & spikiness:** `p95_abs_log_rho`, `p99_abs_log_rho`, `p999_abs_log_rho`, `max_abs_log_rho`, `max_rho`, `min_rho`, **`tail_spikiness = p99 / median`** (separates uniform noise from sparse landmines!).
9. **RLVR / Importance Sampling Health:**
   - PPO/GRPO clip fractions: `clip_0.1`, `clip_0.2`, `clip_0.28` (DAPO upper bound).
   - IcePop survival fractions: `icepop_0.5_2.0` (`ρ ∈ [0.5, 2.0]`), `icepop_0.8_1.25`.
   - Token-level & sequence-level **Effective Sample Size (`ESS_ratio`)**: $(\sum w_i)^2 / (N \sum w_i^2)$ (both raw and TIS-clamped).
   - Sequence-level MIS survival: fraction of full trajectories with `seq_mean_abs_log_rho < 0.1` / `< 0.2` and `seq_max_abs_log_rho < 1.0`.
10. **Distribution Shape Shift (Zero Extra Forward Passes):**
    - `top1_flip_rate`: fraction of tokens where `argmax π_comp ≠ argmax π_dense`.
    - `entropy_shift_mean`: `mean(H_comp - H_dense)` — distinguishes **entropy collapse** (false certainty) from **entropy inflation** (distribution smearing)!
    - `entropy_abs_shift`: `mean(|H_comp - H_dense|)`.

### Group C — Stratification & Failure Diagnostics (WHERE Does Each Method Break?)
11. **Entropy-Stratified Drift** (binned by `H_dense`):
    - Low-H (`< 0.2`), Mid-H (`[0.2, 1.0)`), High-H (`≥ 1.0`).
    - **`fork_vulnerability_multiplier`** = `(high-H clip_0.2) / (low-H clip_0.2)` and `(high-H mean|log ρ|) / (low-H mean|log ρ|)`.
12. **Position-Stratified Drift:**
    - Short CoT: `[0, 64), [64, 150), [150, 300), [300+)`.
    - Long CoT: `[0, 64), [64, 256), [256, 512), [512, 1024), [1024, 2048), [2048+)`.
    - `drift_growth_slope`: linear slope of `mean |log ρ|` per 1K tokens past `b=64`.
13. **Reasoning-Phase & Reflection-Pivot Stratification (`Qwen3` `<think>`):**
    - Inside `<think>` vs. post-`</think>` final answer.
    - Self-correction pivot tokens (`"Wait"`, `"Actually"`, `"However"`, `"Check"`, `"Let me"`, `"Alternatively"`) vs. non-pivot tokens.
14. **Failure Predictiveness (`KVDiagnosis`-style AUROC):**
    - AUROC of rollout `seq_mean_abs_log_rho` and `seq_max_abs_log_rho` predicting `C→W` accuracy failure.

### Group D — Teacher-Forced Matched-Trajectory Audit (Mode 2: Zero Trajectory Confounding)
Replayed step-by-step on **50 fixed dense greedy trajectories** (dense cache & compressed cache stepped in lockstep on identical prefix `y_dense_<t`):
15. **Exact Full-Vocabulary Divergences:** `exact_forward_kl = KL(π_dense || π_comp)`, `exact_reverse_kl = KL(π_comp || π_dense)`, `exact_jsd`, `exact_tv_distance`.
16. **Matched-Prefix Top-1 Flip Rate & Top-5 Overlap.**
17. **Greedy `first_divergence_step`** (exact first token `t` where `argmax π_comp ≠ argmax π_dense` on dense prefix — median & CDF across prompts) + **`post_flip_recovery_rate`** (`P(free-running compressed greedy still right | flipped before end)`).

### Group E — Mechanistic Layer-Wise Probe (16 Fixed Prompts, Teacher-Forced)
18. Per-layer (`l = 0 .. L-1`) **relative attention output L2 error**: `||O_comp^(l) - O_dense^(l)||_2 / ||O_dense^(l)||_2`.
19. Per-layer **attention-weight Total Variation error**: `0.5 * ||A_comp^(l) - A_dense^(l)||_1`.
20. Produces the **Layer × Paradigm sensitivity heatmap** (revealing early syntactic vs. middle/late reasoning layer vulnerability per method).

### Group F — Raw Persisted Artifacts (Zero-Regret Offline Re-Analysis)
Every `(workload, method, budget)` writes to disk & Modal volume (resumable per config):
- `summary.json`: all Group A–E metrics.
- `rollouts.jsonl`: prompt_id, rollout_idx, is_greedy, completion_text, pred_answer, gold_answer, is_correct, has_boxed, closed_think, gen_len, hit_max_len, has_loop, `M_eff`, rollout-level drift stats.
- `tokens.npz` (compressed `float16`/`uint16`, ~5–15 MB/run):
  - `log_rho` (`float16`), `dense_entropy` (`float16`), `comp_entropy` (`float16`), `token_pos` (`uint16`), `top1_flipped` (`bool`), `is_think` (`bool`), `rollout_id` (`uint16`), `token_id` (`int32`).

---

## 4. Workload Matrix & Execution Plan

| Stage | Workload / Model | Prompts × Rollouts | Context / Decode | Purpose | Est. Modal Time & Cost (`A100-80GB`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Step 0** | Local exactness gates (`Qwen2.5-0.5B` + `Qwen3-1.7B` dry-run, RTX 3050 / CPU) | 4 prompts | `max_new=64` | Prove ALL 4 methods match dense `fp32` logits `< 1e-4` at full budget; prove permanent `-inf` eviction == physical tensor drop; prove `un_rope(rope(k)) == k`; test `math-verify` on 50 MATH-500 golds | `$0` (local) |
| **W1** | **Short-CoT Math** (`Qwen2.5-1.5B-Instruct`, GSM8K, tight GQA `N_kv=2`) | `200` × (`G=4` + `1` greedy) | `max_new=512` (~350 tok) | Direct continuity with `SWAN-here-and-there`; full 36-config grid + Mode 2 exact KL | ~1.3 GPU-hrs (`~$3–$4`) |
| **W2** | **Long-CoT `<think>`** (`Qwen3-1.7B`, MATH-500 stratified L1–5, wide GQA `N_kv=8` + QK-Norm) | `100` × (`G=4` + `1` greedy) | `max_new=3072` (~1.5K–3K tok) | **Main Event:** 24 core configs (+ targeted ablations & OOD cal check) + Mode 2 exact KL + Layer probe | ~3.5–4.5 GPU-hrs (`~$9–$12`) |
| **W3** | **Prefill-Heavy 4K Recall** (`Qwen3-1.7B`, synthetic Multi-Key/Multi-Value Needle + Variable Tracking) | `100` prompts (greedy + answer KL) | `4096` ctx + `32` gen | Opposite regime (prefill-heavy exact retrieval) exposing paradigm × workload crossover; full 36 configs | ~0.4 GPU-hrs (`~$1`) |
| **W4** | **Scale Verification Slice** (`Qwen3-8B`, MATH-500 `N=100` `G=2`+greedy + 4K Recall) | 6 configs at matched `~0.28–0.38×` | `max_new=2048` / `4096` | Verify paradigm ranking holds from 1.7B → 8B | ~1.0 GPU-hr (`~$2.50`) |
| **Phase 2 (Gated)** | **Online GRPO Validation** (`Qwen2.5-1.5B` or `Qwen3-1.7B`) | 3 contrasting methods + dense (naive vs IcePop-TIS), 150 steps | Matched `~0.28–0.38×` | Only triggered AFTER Phase 1 reveals the sharpest divergence: directly prove drift metrics predict GRPO collapse & TIS recovery | ~6–8 GPU-hrs (`~$15–$20`, optional) |

**Total Phase 1 Estimated Cost:** **`~$16–$20`** across parallel Modal A100-80GB containers (wall-clock `< 1.5 hours` when fanned out across 4–6 parallel workers, with per-config checkpointing to Modal Volume!).

---

## 5. Planned Marquee Figures (Designed Around the Metrics Above)

1. **Fig 1 — The Dual Pareto Frontier (2×3 Grid):** Accuracy (`avg@4` / Recall) AND Off-Policy Drift (`clip_0.2%`, `k3_kl`, `exact_KL`) vs. honest Effective KV Bytes (`m_comp`) across all 4 paradigms + `dense` noise floor + `sliding_window` floor — side-by-side for Short CoT (GSM8K), Long `<think>` CoT (MATH-500), and 4K Multi-Needle Recall.
2. **Fig 2 — Damage Fingerprints (2×2 Diagnostic Panel):**
   - (a) High-Entropy Fork Vulnerability Multiplier (`H ≥ 1.0` vs `H < 0.2` clip%) by paradigm.
   - (b) Tail Spikiness (`p99 |log ρ|` vs `median |log ρ|`) — exposes uniform noise vs. landmine spikes.
   - (c) Entropy Shift (`H_comp - H_dense`) — collapse vs. inflation.
   - (d) Position Drift Growth curve (`pos 0 → 2048+`).
3. **Fig 3 — Matched-Prefix Trajectory Anatomy (Mode 2):** Greedy `first_divergence_step` survival curves + `post_flip_recovery_rate` + `C→W` vs `W→C` transition breakdown.
4. **Fig 4 — Layer-Wise Mechanistic Heatmap:** `L × 4` paradigms showing relative attention output error across depth (early vs. middle vs. late layers).
5. **Fig 5 — The Clean Ablation Strip:** (a) H2O vs R-KV, (b) KIVI vs TurboQuant vs TQ-MSE vs FP8, (c) Palu Pre-RoPE G-LRD vs Per-Head vs Post-RoPE SVD, (d) SWAN vs Unrotated Top-k (and bitmap vs CSR-8b bytes), (e) In-Domain vs WikiText-2 OOD calibration, (f) `Qwen3-1.7B` vs `Qwen3-8B` ranking stability.
