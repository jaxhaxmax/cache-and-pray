# cache-and-pray

apples-to-apples benchmark of all **4 KV-cache compression paradigms** on both **task accuracy** and **token-level off-policy / RLVR distribution drift** ($\rho_t = \pi_{\text{dense}}(y_t) / \pi_{\text{comp}}(y_t)$).

**full writeup:** [jayshukla.bearblog.dev/cache-and-pray-kv-compression-benchmark](https://jayshukla.bearblog.dev/cache-and-pray-kv-compression-benchmark/) · **sparked by:** [@KyrieBlunders on X](https://x.com/KyrieBlunders/status/2136361706276466840)

1. **Eviction** — H2O (clean pre-softmax) & R-KV (NeurIPS 2025, both uniform `s=4` and prompt-protected)
2. **Quantization** — FP8 E4M3, KIVI (`G=32`, INT8/4/3/2), & uniform-channel TurboQuant (ICLR 2026: Haar rotation + Beta Lloyd-Max + 1-bit QJL, plus MSE-only ablation)
3. **Low-Rank** — Palu pre-RoPE activation-aware G-LRD SVD (+ per-head & post-RoPE SVD ablations)
4. **Coordinate Pruning** — SWAN post-RoPE SVD rotation + per-token top-`k` pruning (+ unrotated ablation)

**scale:** `113` configs (`39` W1 GSM8K + `33` W2 MATH-500 `<think>` + `41` W3 4K Recall), `67,850` rollouts, `65.14M` scored tokens (`62.86M` Mode-1 on-policy + `2.28M` Mode-2 exact 152K-vocab teacher-forced). **total compute:** `$133.28` metered on Modal `A100-80GB`.

---

## the punchline

accuracy alone lies about how KV compressors behave inside reasoning rollouts and RLVR.

at `~0.31–0.38×` KV bytes on 3K-token `<think>` MATH-500 (`Qwen3-1.7B`, `N=150`, `max_new=3072`), **all four paradigms tie statistically on accuracy (`50.3%–54.0%` vs `53.17%` dense)** — yet their off-policy drift spans **`46×` in exact full-vocab KL (`0.0017 → 0.0806`), `50×` in `k3 KL`, `11×` in `p99 |log ρ|`, and `11×` in ESS**:

![4-Way Summary](docs/plots/fig0_4way_summary.png)

| Method | `m_comp` | `M_eff` | `avg@4` | `Δ (p)` | `C→W` | `clip(±0.2)` | `k3 KL` | `p99 \|log ρ\|` | `Exact KL` | `ESS` | `MIS <0.2` | `Rec` | `32g Loop` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_bf16` | `1.000` | `1.000` | `53.17%` | `—` | `—` | `2.11%` | `0.0014` | `0.30` | `—` | `0.997` | `100.0%` | `—` | `13.0%` |
| **`quant_kivi_int4`** | **`0.312`** | **`0.333`** | **`54.00%`** | **`+0.83 (0.593)`** | `16.5%` | **`3.17%`** | **`0.0029`** | **`0.36`** | **`0.0017`** | **`0.993`** | **`100.0%`** | **`100.0%`** | **`12.5%`** |
| `quant_kivi_int3` | `0.250` | `0.272` | `55.33%` | `+2.17 (0.161)` | `13.9%` | `5.15%` | `0.0084` | `0.62` | `0.0053` | `0.977` | `100.0%` | `100.0%` | `14.8%` |
| `lowrank_palu_r0p375` | `0.375` | `0.394` | `50.33%` | `-2.83 (0.055)` | `21.5%` | `9.24%` | `0.0417` | `1.60` | `0.0275` | `0.485` | `100.0%` | `90.9%` | `16.7%` |
| `quant_tq_4b_mse` | `0.258` | `0.280` | `52.83%` | `-0.33 (0.880)` | `16.5%` | `11.02%` | `0.0971` | `2.40` | `0.0397` | `0.084` | `87.5%` | `90.9%` | `14.3%` |
| `evict_rkv_pprot_r0p375` | `0.375` | `0.415` | `50.67%` | `-2.50 (0.245)` | `20.3%` | `11.81%` | `0.1450` | `4.04` | `0.0791` | `0.184` | `66.3%` | `72.7%` | `24.3%` |
| `prune_swan_k0p3125` | `0.375` | `0.394` | `50.50%` | `-2.67 (0.098)` | `11.4%` | `12.52%` | `0.1269` | `3.54` | `0.0806` | `0.091` | `72.0%` | `90.9%` | `25.8%` |
| `evict_rkv_r0p375` *(unif)* | `0.375` | `0.394` | `26.83%` | `-26.33 (<1e-3)` | `63.3%` | `15.89%` | `0.3868` | `10.51` | `0.1305` | `0.039` | `8.3%` | `54.5%` | `46.2%` |
| `lowrank_palu_ood_r0p375` | `0.375` | `0.392` | `23.17%` | `-30.00 (<1e-3)` | `57.0%` | `20.54%` | `0.3480` | `7.53` | `0.1466` | `0.104` | `0.8%` | `45.5%` | `30.0%` |
| `quant_tq_4b` *(+1b QJL)* | `0.262` | `0.281` | `0.00%` | `-53.17 (<1e-3)` | `100.0%` | `11.67%` | `0.8001` | `22.69` | `3.4224` | `0.001` | `0.3%` | `0.0%` | `99.8%` |

![Dual Pareto Frontier](docs/plots/fig1_dual_pareto.png)

<details>
<summary><strong>W1 GSM8K (Qwen2.5-1.5B, N=200) & W3 4K Recall (Qwen3-1.7B, N=100) summary tables</strong></summary>

### W1: short-CoT GSM8K (`Qwen2.5-1.5B-Instruct`, `N=200`)

| Method | `m_comp` | `M_eff` | `avg@4` | `greedy` | `clip(±0.2)` | `p99 \|log ρ\|` | `Exact KL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_bf16` | `1.000` | `1.000` | `46.75%` | `66.5%` | `0.23%` | `0.14` | `—` |
| **`quant_kivi_int4`** | **`0.312`** | **`0.475`** | **`44.88%`** | **`65.0%`** | **`1.03%`** | **`0.21`** | **`0.0007`** |
| `quant_kivi_int3` | `0.250` | `0.424` | `49.38%` | `67.0%` | `2.70%` | `0.38` | `0.0026` |
| `quant_kivi_int2` | `0.188` | `0.375` | `45.50%` | `65.5%` | `8.18%` | `1.20` | `0.0171` |
| `evict_rkv_pprot_r0p500` | `0.500` | `0.778` | `45.88%` | `60.0%` | `3.08%` | `0.59` | `0.0108` |
| `evict_rkv_pprot_r0p375` | `0.375` | `0.725` | `43.12%` | `55.5%` | `4.25%` | `0.91` | `0.0168` |
| `lowrank_palu_r0p375` | `0.375` | `0.525` | `39.50%` | `64.0%` | `9.01%` | `1.81` | `0.0331` |
| `prune_swan_k0p3125` | `0.375` | `0.525` | `35.75%` | `60.5%` | `9.08%` | `1.48` | `0.0247` |
| `evict_rkv_r0p375` *(unif)* | `0.375` | `0.513` | `10.12%` | `13.0%` | `10.78%` | `5.62` | `0.1244` |
| `quant_fp8` | `0.500` | `0.630` | `3.62%` | `4.5%` | `36.02%` | `15.19` | `0.4312` |
| `quant_tq_4b_mse` | `0.258` | `0.442` | `0.88%` | `0.5%` | `55.68%` | `15.88` | `2.1745` |

### W3: 4K prefill recall (`Qwen3-1.7B`, `N=100`)

| Method | `m_comp` | `overall` | `NIAH` | `3-hop VT` | `clip(±0.2)` | `k3 KL` | `p99 \|log ρ\|` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_bf16` | `1.000` | `66.0%` | `100.0%` | `32.0%` | `0.09%` | `0.0004` | `0.12` |
| `quant_fp8` | `0.500` | `67.0%` | `100.0%` | `34.0%` | `0.69%` | `0.0007` | `0.18` |
| **`quant_kivi_int4`** | **`0.312`** | **`62.0%`** | **`100.0%`** | **`24.0%`** | **`1.12%`** | **`0.0014`** | **`0.21`** |
| `quant_kivi_int3` | `0.250` | `68.0%` | `100.0%` | `36.0%` | `3.25%` | `0.0078` | `0.42` |
| `quant_kivi_int2` | `0.188` | `63.0%` | `94.0%` | `32.0%` | `13.22%` | `0.0936` | `2.97` |
| `lowrank_palu_r0p250` | `0.250` | `67.0%` | `100.0%` | `34.0%` | `14.41%` | `0.0481` | `1.83` |
| `prune_swan_k0p3125` | `0.375` | `64.0%` | `98.0%` | `30.0%` | `11.97%` | `0.0286` | `1.15` |
| `quant_tq_4b_mse` | `0.258` | `61.0%` | `94.0%` | `28.0%` | `17.44%` | `0.1121` | `3.52` |
| `quant_tq_4b` *(+1b QJL)* | `0.262` | `0.0%` | `0.0%` | `0.0%` | `65.81%` | `1.9137` | `15.92` |
| `evict_rkv_r0p250` *(fair)* | `0.250` | `5.0%` | `6.0%` | `4.0%` | `34.34%` | `0.4160` | `9.71` |
| `evict_rkv_qaware_r0p250` | `0.250` | `63.0%` | `100.0%` | `26.0%` | `5.44%` | `0.0270` | `0.56` |

</details>

---

## headline findings across all 3 workloads

- **`KIVI` (`G=32`, asymmetric per-channel K / per-token V) sweeps every regime on both accuracy and drift.** holds full dense accuracy down to `INT3` (`0.250×`) on W1 GSM8K (`49.38%` vs `46.75%`, `p=0.228`), W2 `<think>` MATH-500 (`55.33%` vs `53.17%`, `p=0.161`), and W3 4K Recall (`68.0%` vs `66.0%`, `100%` NIAH), with flat `~3%` clipping across `3,072` tokens.
- **Mode-1 on-policy drift can get fooled by repetition loops.** on W2, broken `quant_tq_4b` (`0.00%` acc, `99.8%` 32-gram loops) shows `11.67%` Mode-1 clip — nearly identical to healthy `quant_tq_4b_mse` (`52.83%` acc, `11.02%` clip) because it spikes to `45.1%` at `pos 64–256` then drops to `3.3%` once trapped in deterministic loops. Mode-2 teacher-forced exact KL catches it instantly (`3.4224` vs `0.0397`, `86×`).
- **prompt protection rescues `R-KV` accuracy (`+17` to `+34 pts`), but not RLVR drift.** protecting prompts jumps W1 `R-KV 0.500` from `12.25% → 45.88%` (though leaving `56%` of short GSM8K caches uncompressed, `M_eff=0.778`) and W2 `R-KV 0.375` from `26.83% → 50.67%` (`0.500`: `35.33% → 52.50%`, `M_eff=0.532`). even with prompt protection, W2 `R-KV 0.500` has `28×` higher exact KL than `FP8` at the same `0.50×` budget, and `R-KV 0.375` has `45×` higher exact KL and `5.4×` lower ESS than `KIVI INT4`.
- **uniform `TurboQuant` QJL & `Qwen2.5` DC-bias cliffs.** spending 1 of 4 bits on QJL drops Stage-1 MSE from 4-bit to 3-bit plus QJL projection variance, raising Key rel L2 error `2.4×` (`9.3% → 22.7%` on `Qwen3-1.7B`) and crashing uniform `TQ-4` to `0.0%` on W2 & W3 while `TQ-4-mse` holds `52.8%` / `61.0%`. on `Qwen2.5-1.5B` (giant `k_proj.bias`), both uniform `TurboQuant` and uncalibrated `FP8` (`3.62%` W1 vs `53.67%` W2 / `67.0%` W3) collapse without per-channel min subtraction.
- **OOD calibration split (`Palu` vs `SWAN`) & Pre-RoPE SVD.** WikiText-2 OOD calibration drops static `Palu 0.375` by `-27.2 pts` on W2 (`50.33% → 23.17%`, `MIS 100% → 0.8%`), while dynamic `SWAN` keeps accuracy (`50.50% → 55.17%`) and its rotation cuts drift `1.3×–1.6×` over unrotated top-`k`. Pre-RoPE G-LRD beats Post-RoPE SVD by `+41.3 pts` (W2) and `+61.0 pts` (W3).
- **reasoning forks & self-correction pivots take extreme drift.** reflection pivots (`"Wait"`, `"Actually"`, `"Check"`, etc.) clip `2.4×–3.1×` worse than non-pivots across every paradigm, and rollout drift predicts `C→W` breakage up to `0.940` AUROC (`SWAN 0.375`).
- **4K recall query-peeking illusion.** compressing context *before* seeing the question drops W3 `R-KV 0.250` to `5.0%` vs `63.0%` (`+58 pts`) when allowed to peek at the question.

![Damage Fingerprints W2](docs/plots/fig2_fingerprints_w2_math500.png)
![Mode 2 Matched-Prefix Drift W2](docs/plots/fig3_mode2_w2_math500.png)
![Layer Heatmap W2](docs/plots/fig4_layers_w2_math500.png)
![Key Ablations](docs/plots/fig5_ablations.png)

---

## what this actually does to RLVR post-training

mining all raw per-token `log_rho`, entropy, `<think>`, and pivot logs across W2 (`3K <think>`) and W1 (`GSM8K`) (`scripts/analyze_rlvr.py`, persisted in `results/rlvr_posttraining_metrics.json`) connects that `46×` drift gap directly to modern 2025–2026 RLVR post-training algorithms:

- **net effective RL samples per GB of KV VRAM (`(1 / M_eff) × ESS`) flips the memory math:** `KIVI INT3` (`3.59×`), `KIVI INT4` (`2.98×`), and `FP8` (`1.93×`) turn KV savings into real usable RL batch, while `Palu 0.375` drops to `1.23×`, `R-KV pprot 0.375` drops to `0.44×` (`2.3×` *worse* than dense `bf16`), and `SWAN 0.375` drops to `0.23×` (`4.3×` *worse* than dense `bf16`).
- **the 80/20 rule lobotomy:** Wang et al. (NeurIPS 2025) showed the top-20% highest-entropy forking tokens drive RLVR reasoning gains. under `Palu`/`R-KV`/`SWAN`, `43%–54%` of top-20% tokens hit PPO clipping — and turning on IcePop `[0.5, 2.0]` (Ring-1T / Prime Intellect's `prime-rl` & `INTELLECT-3`) to stabilize training masks out **`27.5%` (`Palu`), `41.2%` (`R-KV pprot`), and `43.8%` (`SWAN`) of high-entropy forks (`H ≥ 1.0`)** and `19%–21%` of self-correction pivots, vs **`0.89%` forks / `0.48%` pivots** under `KIVI INT4` (also aligns with why `prime-rl` moved toward probability-difference masking `IPO` on rare tokens).
- **sequence-level trust regions (`Geo-RS`, `Seq-MIS`, `Qwen3 GSPO`) reject 99–100% of non-KIVI rollouts:** on W2, `verl`'s `Geo-RS (±1%)` keeps **`99.8%` of `KIVI INT4`** and `74.0%` of `KIVI INT3`, vs **`0.2%` (`Palu 0.375`), `0.0%` (`R-KV pprot`), and `0.0%` (`SWAN`)** (and all three start `138×–495×` outside Qwen3 GSPO's `[-3e-4, +4e-4]` sequence clip bound at step 0).
- **98%+ of extreme drift is one-sided left-tail "ghost tokens" ($\rho_t < 0.05$):** by Gibbs' inequality, extreme `|log ρ| > 3` outliers are **`44×–84×` skewed negative** (`~37` ghost tokens/rollout on `R-KV pprot`, `~33` on `SWAN`, `~7` on `Palu`, vs `0.0` on `KIVI INT4`). upper-tail fixes like DAPO Clip-Higher (`1.28`) or one-sided upper TIS miss the real tail, and on active GRPO groups wrong rollouts (`A < 0`) carry even higher ghost-token rates (`1.79%` vs `1.56%` on `R-KV pprot`).
- **`<think>` absorbs `1.6×–2.4×` higher drift than the final answer**, and under domain shift `Palu OOD` collapses to `1.7%` (`2/30` active GRPO groups) on MATH Level 5 — warning of mid-RL calibration rot for static SVD bases.

![RLVR Post-Training Impact](docs/plots/fig6_rlvr_posttraining.png)

full tables: [W1 GSM8K](docs/plots/table_w1_gsm8k.md) · [W2 MATH-500](docs/plots/table_w2_math500.md) · [W3 4K Recall](docs/plots/table_w3_recall4k.md) · [RLVR Post-Training Metrics](docs/plots/table_rlvr_posttraining.md)

---

## workloads & fairness setup

| Workload | Model & Architecture | Task & Sample Size | Generation & Mode 2 |
| :--- | :--- | :--- | :--- |
| **W1 (`w1_gsm8k`)** | `Qwen2.5-1.5B-Instruct` (`6:1` GQA, `N_kv=2`, `k_proj.bias`) | GSM8K test, `N=200` (`G=4` + greedy, `39` cfgs) | `T=0.8`, `max_new=512`, Mode-2 `50` dense greedy trajs |
| **W2 (`w2_math500`)** | `Qwen3-1.7B` (`2:1` GQA, `N_kv=8`, QK-Norm, `<think>`) | MATH-500 stratified L1–5, `N=150` (`G=4` + greedy, `33` cfgs) | `T=0.6`, `max_new=3072`, Mode-2 `20` stratified trajs + 28-layer probe |
| **W3 (`w3_recall4k`)** | `Qwen3-1.7B` | `N=100` (`50` 4-key MK-NIAH Q0–Q3 + `50` 3-hop VT, `41` cfgs) | `4096` ctx + `32` greedy gen, two-stage query-agnostic prefill |

**fairness & scope caveats:**
- **identical chunked schedule:** `s = 4` left-pad-safe sinks + `b_min = 64` dense recent window flushed in identical `C = 32` chunks across every paradigm (eliminates KIVI group-buffer bias).
- **honest byte accounting:** `m_comp` includes every scale, zero-point, L2 norm, QJL sign, and sparse 1-bit occupancy bitmap (SWAN CSR-8b `(3k+2)/(2 d_h)` reported alongside in tables). eviction `M_eff` reports exact single-sequence realized memory.
- **uniform per-layer budgets:** isolates pure compression mechanisms from orthogonal layer-allocation or mixed-precision tricks. in particular, the TurboQuant paper reaches 3.5b/2.5b neutrality by splitting outlier channels to higher precision; here we test uniform-channel TurboQuant under the uniform-budget rule.
- **W3 calibration note:** standalone W3 calibration used WikiText-2 for both `in_domain` and `ood_wikitext`; W2 (`MATH-train <think>` vs WikiText-2) is the true OOD calibration split.
- **simulation scope:** exact algorithmic PyTorch simulation (`bf16` compute, `fp32` telemetry) measuring mathematical accuracy and distribution drift — not custom CUDA/Triton latency kernels.

---

## reproduce

all `113` `summary.json` files are included in `results/` (`~3 MB`), so you can verify zero NaNs and regenerate every figure and table locally in 2 seconds with `$0`:

```bash
uv sync

# verify all 113 summary.json files + rlvr_posttraining_metrics.json ($0, ~1s)
uv run python scripts/verify_results.py --results-root results

# regenerate fig0-fig6 & markdown tables from results/ ($0, ~3s)
uv run python scripts/make_plots.py --outputs-root results --plots-dir docs/plots

# (optional, requires raw outputs/all/ tokens.npz) recompute rlvr_posttraining_metrics.json ($0, ~10s)
uv run python scripts/analyze_rlvr.py --raw-root outputs/all --out-json results/rlvr_posttraining_metrics.json --out-md docs/plots/table_rlvr_posttraining.md

# run the local sanity/exactness checks ($0, ~2 min)
uv run python scripts/step0_verify.py --model Qwen/Qwen2.5-0.5B-Instruct --check-qwen3 Qwen/Qwen3-1.7B

# re-run on Modal A100-80GB (detached, resumable per config)
uv run modal run --detach modal_app.py --mode prep --workload w2_math500 --spawn
uv run modal run --detach modal_app.py --mode single --workload w2_math500 --families-csv quantization --spawn
```

## layout

```text
kvbench/          core library (config, quant_utils, calibration, cache, attention, rollout, workloads, metrics)
scripts/          step0_verify.py, run_benchmark.py, postprocess_results.py, analyze_rlvr.py, make_plots.py, verify_results.py
modal_app.py      parallel detached Modal A100-80GB runner
results/          all 113 final summary.json artifacts (W1: 39, W2: 33, W3: 41) + rlvr_posttraining_metrics.json
docs/design/      literature notes, design decisions, and benchmark spec
docs/plots/       fig0_4way_summary, fig1-fig6, and full markdown tables (w1, w2, w3, rlvr_posttraining)
docs/assets/      origin tweet screenshot for the blog post
LICENSE           MIT License
```
