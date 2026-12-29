# 01 — Literature Landscape & Whitespace Audit (2024–2026)

*Scratchpad and literature grounding for the 4-way KV-cache compression benchmark (Eviction vs. Quantization vs. Low-Rank vs. Coordinate Pruning — Accuracy × Off-Policy Drift).*

---

## 1. The 4 KV-Cache Compression Paradigms (Current SOTA as of Dec 2026)

| Paradigm | Core Operation | Classical Anchor | 2025–2026 Reasoning-Era SOTA | Primary Failure Mode Reported in Literature |
| :--- | :--- | :--- | :--- | :--- |
| **1. Eviction** | Drop whole tokens irreversibly from history | **H2O** (NeurIPS 2023), **SnapKV** (NeurIPS 2024), **StreamingLLM** | **R-KV** (NeurIPS 2025: attention importance minus `λ=0.1` key cosine redundancy); **ER-KV** / **CapKV** (ICML 2026); **VaSE** | Irreversible context loss; classical H2O hoards repetitive CoT steps and breaks long reasoning / multi-needle recall; induces repetition loops when high-norm value tokens get dropped. |
| **2. Quantization** | Reduce numerical bitwidth of stored K and V | **FP8 E4M3** (prod default), **KIVI** (ICML 2024: per-channel K + per-token V + residual buffer) | **TurboQuant** (Google Research, `arXiv:2504.19874`, ICLR 2026: random orthogonal rotation + Beta Lloyd-Max + 1-bit QJL inner-product residual fix); **PolarQuant** | Heavy-tailed key channel outliers stretch scalar quant bins (KIVI collapses at 2-bit); block-by-block error accumulation over long CoT decodes (`PM-KVQ` / `KVarN`). |
| **3. Low-Rank** | Project hidden/head dims into a static offline subspace | Naive weight SVD / **EigenAttention** (post-RoPE spectral) | **Palu** (ICLR 2025: activation-aware pre-RoPE SVD + Group-Head Low-Rank Decomposition `G-LRD`); **RAP** (RoPE-Aligned Pruning, 2026) | RoPE entangles position into keys and raises post-RoPE effective rank; post-RoPE SVD degrades badly unless projection happens **pre-RoPE** with activation awareness. |
| **4. Coordinate Pruning** | Keep all tokens, zero out per-token low-magnitude coordinates | Raw unrotated top-`k` magnitude pruning / **SparQ** | **SWAN** (`arXiv:2511.18936`, Nov 2025, IITM Ravindran lab: offline post-RoPE SVD orthogonal rotations $P_{QK}, P_{VO}$ + dense trailing buffer `b` + per-token top-`k` pruning) | Index/bitmap metadata tax (`+6.25%` 1-bit bitmap or `1.5×` CSR-8b); sharp accuracy cliff below `k/d_h ≈ 0.375`; **15× worse clipping on high-entropy reasoning fork tokens** (`SWAN-here-and-there`). |

---

## 2. Existing KV Benchmarks & RLVR-Drift Papers (Why We Are NOT Re-Doing Them)

### A. Inference-Only KV Benchmarks
1. **NVIDIA `kvpress` (`NVIDIA/kvpress` + `kvpress-leaderboard`):**
   - Modular HF hook ecosystem ("presses"), mostly **prefill eviction** benchmarks on RULER / LongBench.
   - Reports task accuracy at fixed compression ratio. Does **not** measure rollout-to-trainer importance-ratio drift (`ρ_t`), entropy-stratified reasoning forks, or coordinate pruning (SWAN).
2. **`KVCache-Factory` / `SCBench` (SharedContextBench):**
   - Evaluates multi-turn / shared-context lifecycle accuracy (RULER, LongBench, 12 SCBench tasks), mostly eviction & merging. No RLVR off-policy ratio / logprob drift telemetry.
3. **`KVDiagnosis` (`arXiv:2608.09412`, Aug 2026, `ChosenQC/KVDiagnosis`):**
   - Closest prior diagnostic paper! Surveys 25 methods across 5 families (Quantization, Eviction, Low-Rank, Merging, Cross-Layer) on **prefill long-context QA** (RULER, Qasper, HotpotQA on `Qwen3-8B`).
   - Introduces **`FullCache-correct → Compressed-wrong (C→W)`** failure isolation and likelihood/attention-retention diagnostics (AUROC predicting failure).
   - **What `KVDiagnosis` does NOT cover:**
     - Decode-heavy **long-CoT `<think>` reasoning rollouts** (where KV grows during generation, not prompt prefill).
     - **Coordinate pruning (SWAN)** or **TurboQuant (ICLR 2026)**.
     - **RLVR off-policy mismatch metrics**: `ρ_t = π_dense / π_comp`, Schulman `k3 KL`, PPO/GRPO clip rate, IcePop/TIS survival, Effective Sample Size (`ESS`), and **entropy-stratified fork-token vulnerability**.

### B. KV Cache + RLVR / Train-Inference Mismatch Papers (2025–2026)
1. **Shadow Mask Distillation (`arXiv:2605.06850`, May 2026):**
   - Only prior paper explicitly targeting KV compression inside RLVR (PPO/GRPO).
   - Focuses exclusively on **token eviction** + shadow-masking the learner. Never benchmarks eviction vs. quantization vs. low-rank vs. coordinate pruning.
2. **Train-Inference Mismatch / TIS / IcePop / MIS / CTPO (2025–2026):**
   - Shows that tiny numerical/kernel mismatches between rollout engine ($\mu$) and dense learner ($\pi_\theta$) create exploding importance ratios $\rho_t = \pi_\theta / \mu$ and silent RL collapse.
   - Standard mitigation/diagnostic toolkit: **TIS** (clamped IS ratios), **IcePop** (two-sided token masking outside `[a, b]`, e.g. `[0.5, 2.0]`), **MIS** (sequence-level masked IS), **CTPO** (position-scaled cumulative ratios).
3. **`SWAN-here-and-there` (Jay's Dec 2026 verified baseline):**
   - First measurement of coordinate-pruning off-policy drift in online GRPO (`Qwen2.5-1.5B-Instruct`, GSM8K).
   - Established key verified facts:
     - `bf16` dense numerical noise floor is already `3.18%` clip (`|ρ - 1| > 0.2`) and `0.0124` k3 KL.
     - At `keep_r = 0.375`, high-entropy fork tokens (`H ≥ 1.0`) clip **15× worse** than low-entropy tokens (`48.68%` vs `3.27%`).
     - Drift grows with sequence position (`15.9%` at `pos 0–64` → `26.3%` at `pos 300+`).
     - Naive GRPO under SWAN loses `4.5 pts` (`74.5% → 70.0%`) with `4×` grad norm spikes, while IcePop-TIS (`[0.5, 2.0]`) completely restores `74.5%` and cuts LoRA basis drift `~3×`.

---

## 3. Exact Whitespace (Why This Benchmark Will Land Hard)

Nobody has run a **single controlled, byte-matched benchmark** across all four orthogonal KV-compression families — **Eviction (H2O + R-KV)**, **Quantization (FP8 + KIVI + TurboQuant)**, **Low-Rank (Palu pre-RoPE G-LRD SVD)**, and **Coordinate Pruning (SWAN)** — comparing:
1. **Both accuracy AND token-level distribution / RLVR off-policy drift** (on-policy rollout drift *and* trajectory-aligned teacher-forced exact KL).
2. **Both decode-heavy reasoning (`Qwen3` `<think>` MATH-500 + `Qwen2.5` GSM8K) AND prefill-heavy exact recall (4K Multi-Needle + Variable Tracking)** — exposing task-regime crossovers.
3. **Mechanistic failure signatures per paradigm:** tail spikiness (`p99 / median`), high-entropy reasoning-fork penalty multiplier, entropy shift (`H_comp - H_dense`: collapse vs inflation), reflection-pivot drift, greedy first-divergence vs post-flip recovery, and layer-wise attention error.
4. **Honest metadata-inclusive byte accounting** (so dynamic sparse coordinate pruning pays its real 1-bit bitmap / CSR tax, KIVI pays scale+zero bits, TurboQuant pays norm+QJL bits, and every method shares identical `s=4` sinks + `b=64` dense trailing buffer).
