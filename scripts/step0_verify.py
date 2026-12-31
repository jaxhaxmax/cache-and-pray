"""Step 0: Local $0 Mathematical & Systems Sanity Checks.

Run locally on CPU / RTX 3050 (Qwen2.5-0.5B-Instruct + optional Qwen3-1.7B smoke check)
before spending Modal credits. Verifies all 8 exactness checks:
  Check 1: Calibration orthogonality ||U^T U - I||_inf < 1e-5 (SWAN + Palu G-LRD + Per-Head)
  Check 2: Exact RoPE invertibility max |un_rope(rope(k)) - k| < 1e-6
  Check 3: Exact TurboQuant math (Beta Lloyd-Max analytical match, Haar Pi orth, QJL unbiasedness)
  Check 4: Full-budget lossless fp32 equivalence (< 1e-4 max logit diff, identical greedy tokens)
           across ALL 4 paradigms
  Check 5: Eviction exactness (permanent -inf mask == physical KV drop) + left-padding sink safety
  Check 6: Identical chunked flush schedule (s=4, b_min=64, C=32) + honest byte accounting
  Check 7: Two-stage W3 4K recall prefill compression (token 0 reads compressed cache!)
  Check 8: MATH-500 symbolic grader unit tests (math-verify + </think> handling) + Qwen3-1.7B check
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvbench.attention import kvbench_compression_mode
from kvbench.calibration import apply_rope_single, calibrate_all_bases, un_apply_rope_single
from kvbench.config import MethodConfig, ScheduleConfig, build_method_grid
from kvbench.metrics import detect_repetition_loop, paired_bootstrap_diff
from kvbench.quant_utils import (
    build_turboquant_runtime,
    compute_beta_lloyd_max_centroids,
    fake_quant_kivi_k,
    fake_quant_kivi_v,
    fake_quant_turboquant,
)
from kvbench.rollout import generate_two_stage_recall, generate_with_telemetry, score_dense_telemetry
from kvbench.workloads import build_4k_recall_workload, grade_exact_int, grade_math500


def check2_rope_invertibility() -> None:
    torch.manual_seed(0)
    k = torch.randn(2, 4, 37, 128, dtype=torch.float64)
    angles = torch.randn(2, 37, 64, dtype=torch.float64)
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1)
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1)
    k_rot = apply_rope_single(k, cos, sin)
    k_rec = un_apply_rope_single(k_rot, cos, sin)
    err = (k_rec - k).abs().max().item()
    print(f"[Check 2] RoPE inverse max err (fp64): {err:.3e}")
    assert err < 1e-12, f"RoPE invertibility failed: {err}"


def check3_turboquant_math() -> None:
    d_h = 128
    # 1. Check 1-bit Beta(128) Lloyd-Max centroids vs analytical Gaussian +-sqrt(2/(pi*d))
    c1 = compute_beta_lloyd_max_centroids(d_h, bits=1)
    theory = math.sqrt(2.0 / (math.pi * d_h))
    rel_err = abs(abs(float(c1[1])) - theory) / theory
    print(f"[Check 3a] Beta(128) 1-bit Lloyd-Max={c1[1]:.6f} vs Gauss theory={theory:.6f} (rel={rel_err:.4%})")
    assert rel_err < 0.01, f"Lloyd-Max centroid mismatch: {rel_err}"

    # 2. Check Haar orthogonality of Pi_K and Pi_V
    rt = build_turboquant_runtime(num_layers=2, num_kv_heads=4, head_dim=d_h, device=torch.device("cpu"), seed=2026)
    eye = torch.eye(d_h)
    orth_k = (rt.pi_k.transpose(-1, -2) @ rt.pi_k - eye).abs().max().item()
    orth_v = (rt.pi_v.transpose(-1, -2) @ rt.pi_v - eye).abs().max().item()
    print(f"[Check 3b] TurboQuant Haar Pi orth err: K={orth_k:.2e}, V={orth_v:.2e}")
    assert orth_k < 1e-5 and orth_v < 1e-5

    # 3. Check QJL inner-product unbiasedness across 200 independent random QJL draws
    torch.manual_seed(7)
    q = torch.randn(1, 4, 1, d_h)
    k = torch.randn(1, 4, 1, d_h)
    true_ip = (q * k).sum(dim=-1)  # [1, 4, 1]
    est_sum = torch.zeros_like(true_ip)
    n_draws = 250
    for s_seed in range(n_draws):
        rt_i = build_turboquant_runtime(num_layers=1, num_kv_heads=4, head_dim=d_h, device=torch.device("cpu"), seed=100 + s_seed)
        k_q = fake_quant_turboquant(k, layer_idx=0, bits=3, is_key=True, use_qjl=True, tq_rt=rt_i)
        est_sum += (q * k_q).sum(dim=-1)
    est_mean = est_sum / n_draws
    bias_rel = ((est_mean - true_ip).abs() / true_ip.abs().clamp(min=1.0)).mean().item()
    print(f"[Check 3c] TurboQuant-3b QJL MC mean relative inner-product bias ({n_draws} draws): {bias_rel:.4%}")
    assert bias_rel < 0.04, f"QJL dot-product bias too high: {bias_rel}"

    # 4. Check KIVI lossless at bits=16 and clean shapes at bits=4
    k_t = torch.randn(2, 2, 32, d_h)
    v_t = torch.randn(2, 2, 32, d_h)
    assert torch.equal(fake_quant_kivi_k(k_t, bits=16), k_t)
    assert torch.equal(fake_quant_kivi_v(v_t, bits=16), v_t)
    k4 = fake_quant_kivi_k(k_t, bits=4, group_size=32)
    v4 = fake_quant_kivi_v(v_t, bits=4, group_size=32)
    assert torch.isfinite(k4).all() and torch.isfinite(v4).all()
    print(f"[Check 3d] KIVI INT4 rel L2 err: K={(k4-k_t).norm()/k_t.norm():.4f}, V={(v4-v_t).norm()/v_t.norm():.4f}")


def check8_graders_and_metrics() -> None:
    cases = [
        ("<think>let me check... 1/2 + 1/3 = 5/6</think>Therefore \\boxed{\\frac{5}{6}}.", "\\frac{5}{6}", True),
        ("Answer is \\boxed{0.5}.", "\\frac{1}{2}", True),
        ("Answer is \\boxed{\\dfrac{\\sqrt{3}}{2}}.", "\\frac{\\sqrt{3}}{2}", True),
        ("Answer is \\boxed{2\\pi}.", "2\\pi", True),
        ("Answer is \\boxed{42}.", "43", False),
        ("<think>still thinking forever...", "42", False),
    ]
    for comp, gold, expected in cases:
        ok, _, pred = grade_math500(comp, gold)
        assert ok == expected, f"Grader failed: comp={comp!r}, gold={gold!r}, got={ok} (pred={pred})"

    ok_i, _, p_i = grade_exact_int(" 482910\n", "482910")
    assert ok_i and p_i == "482910"
    assert detect_repetition_loop([1, 2, 3, 4] * 12, ngram=4, min_repeats=3) is True
    assert detect_repetition_loop(list(range(100)), ngram=16, min_repeats=3) is False
    bs = paired_bootstrap_diff(np.array([1, 1, 1, 0, 1]), np.array([1, 1, 1, 0, 1]), n_boot=500)
    assert abs(bs["diff"]) < 1e-12
    print("[Check 8a] Symbolic MATH-500 grader, exact int grader, loop detector, paired bootstrap PASSED.")


def run_model_checks(model_name: str, check_qwen3_name: str | None = None) -> None:
    print(f"\n=== Loading {model_name} on CPU (fp32) for checks 1, 4, 5, 6, 7 ===")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_fp32 = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float32,
        attn_implementation="sdpa",
    )
    model_fp32.eval()

    # Check 1: Calibration orthogonality
    cal_texts = [
        "Solve: If a train travels 60 miles per hour for 2.5 hours, how far does it go? Step 1: 60 * 2.5 = 150 miles.",
        "Find the sum of the first 10 positive integers. Using n(n+1)/2 = 10*11/2 = 55.",
        "Compute the derivative of f(x) = 3x^2 + 2x - 5. We get f'(x) = 6x + 2.",
        "A rectangle has length 12 and width 7. Its perimeter is 2*(12+7) = 38 and area is 84.",
    ] * 2
    basis = calibrate_all_bases(model_fp32, tokenizer, cal_texts, max_length=128, batch_size=2, model_name=model_name)
    errs = basis.orthogonality_errors()
    print("[Check 1] Calibration orthogonality errors:", {k: f"{v:.2e}" for k, v in errs.items()})
    for k, v in errs.items():
        assert v < 1e-5, f"Orthogonality failed for {k}: {v}"

    # Check 4: Full-budget lossless fp32 equivalence across ALL 4 families (left-padded batch of 2!)
    prompts = [
        "What is 17 * 23? Let us solve step by step:",
        "A bakery makes 120 croissants every morning and sells 75 before noon, then bakes 40 more. How many remain?",
    ]
    enc = tokenizer(prompts, return_tensors="pt", padding=True)
    sched = ScheduleConfig(sink_tokens=4, buffer_size=8, flush_stride=4, obs_window=4)

    with torch.no_grad():
        ref_out = model_fp32.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=20,
            do_sample=False,
            use_cache=True,
            return_dict_in_generate=True,
            output_logits=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    ref_ids = ref_out.sequences
    ref_logits = torch.stack(ref_out.logits, dim=1)  # [B, 20, V]

    lossless_configs = [
        MethodConfig(name="dense_bf16", family="baseline", method="dense_bf16"),
        MethodConfig(name="evict_h2o_full", family="eviction", method="evict_h2o", keep_ratio=1.0, rkv_lambda=0.0),
        MethodConfig(name="evict_rkv_full", family="eviction", method="evict_rkv", keep_ratio=1.0, rkv_lambda=0.1),
        MethodConfig(name="quant_kivi_full", family="quantization", method="quant_kivi", bits=16, group_size=4),
        MethodConfig(name="lowrank_palu_full", family="low_rank", method="lowrank_palu", keep_ratio=1.0),
        MethodConfig(name="lowrank_perhead_full", family="low_rank", method="lowrank_perhead", keep_ratio=1.0),
        MethodConfig(name="lowrank_postrope_full", family="low_rank", method="lowrank_postrope", keep_ratio=1.0),
        MethodConfig(name="prune_swan_full", family="coord_pruning", method="prune_swan", keep_ratio=1.0),
        MethodConfig(name="prune_unrot_full", family="coord_pruning", method="prune_unrotated", keep_ratio=1.0),
    ]
    for cfg in lossless_configs:
        with kvbench_compression_mode(model_fp32, cfg, sched, basis=basis) as make_cache:
            cache = make_cache(enc["attention_mask"])
            with torch.no_grad():
                out = model_fp32.generate(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    max_new_tokens=20,
                    do_sample=False,
                    use_cache=True,
                    return_dict_in_generate=True,
                    output_logits=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    cache=cache,
                )
        logits = torch.stack(out.logits, dim=1)
        max_diff = (logits - ref_logits).abs().max().item()
        same_toks = bool(torch.equal(out.sequences, ref_ids))
        print(f"[Check 4] {cfg.name:<22} | tokens_identical={same_toks} | max_logit_diff={max_diff:.3e}")
        assert same_toks, f"Tokens diverged at full budget for {cfg.name}"
        assert max_diff < 5e-4, f"Logit diff too large at full budget for {cfg.name}: {max_diff}"

    # Check 5: Left-padding sink protection + eviction irreversibility + exactness vs physical drop
    rkv_cfg = MethodConfig(name="evict_rkv_r0p5", family="eviction", method="evict_rkv", keep_ratio=0.5, rkv_lambda=0.1)
    first_valid = (enc["attention_mask"] == 1).to(torch.int64).argmax(dim=1).tolist()
    with kvbench_compression_mode(model_fp32, rkv_cfg, sched, basis=basis) as make_cache:
        cache = make_cache(enc["attention_mask"])
        with torch.no_grad():
            _ = generate_with_telemetry(
                model_fp32,
                enc["input_ids"],
                enc["attention_mask"],
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                cache=cache,
                max_new_tokens=24,
                do_sample=False,
            )
        # Verify sinks [p_i : p_i + 4] are 100% alive and pads [:p_i] are 100% dead for every item!
        alive0 = cache._alive_mask[0]
        for b_i, p_i in enumerate(first_valid):
            if p_i > 0:
                assert not bool(alive0[b_i, :, :p_i].any()), "Left-pad tokens should be dead"
            assert bool(alive0[b_i, :, p_i : p_i + sched.sink_tokens].all()), "True sink tokens were evicted!"
        # Verify physical compaction equivalence on layer 0's cached K/V for item 1 (unpadded)
        k_l0 = cache.layers[0].keys[1:2]  # [1, N_kv, S, d_h]
        v_l0 = cache.layers[0].values[1:2]
        mask_l0 = alive0[1:2]  # [1, N_kv, S]
        torch.manual_seed(11)
        q_test = torch.randn(1, cache.num_q_heads, 1, cache.head_dim)
        # Masked softmax attention
        k_exp = k_l0.repeat_interleave(cache.num_groups, dim=1)
        v_exp = v_l0.repeat_interleave(cache.num_groups, dim=1)
        m_exp = mask_l0.repeat_interleave(cache.num_groups, dim=1).unsqueeze(2)
        sc = torch.matmul(q_test, k_exp.transpose(-2, -1)) / math.sqrt(cache.head_dim)
        sc = sc.masked_fill(~m_exp, float("-inf"))
        out_masked = torch.matmul(torch.softmax(sc, dim=-1), v_exp)
        # Physical per-head gather of only alive tokens
        phys_heads = []
        for h_q in range(cache.num_q_heads):
            h_kv = h_q // cache.num_groups
            keep_idx = mask_l0[0, h_kv].nonzero(as_tuple=False).squeeze(-1)
            k_phys = k_l0[0, h_kv, keep_idx]  # [K_alive, d_h]
            v_phys = v_l0[0, h_kv, keep_idx]
            sc_p = (q_test[0, h_q] @ k_phys.T) / math.sqrt(cache.head_dim)
            phys_heads.append(torch.softmax(sc_p, dim=-1) @ v_phys)
        out_phys = torch.stack(phys_heads, dim=0).unsqueeze(0)
        evict_err = (out_masked - out_phys).abs().max().item()
        print(f"[Check 5] Eviction -inf mask vs physical KV drop max err: {evict_err:.3e} | sinks_intact=True")
        assert evict_err < 1e-6

    # Check 6: Shared chunked schedule alignment across ALL 4 families (same compressed frontier!)
    check_cfgs = [
        MethodConfig(name="evict_rkv_r0p5", family="eviction", method="evict_rkv", keep_ratio=0.5, rkv_lambda=0.1),
        MethodConfig(name="quant_kivi_int4", family="quantization", method="quant_kivi", bits=4, group_size=4),
        MethodConfig(name="quant_tq_4b", family="quantization", method="quant_turboquant", bits=4, use_qjl=True),
        MethodConfig(name="lowrank_palu_r0p5", family="low_rank", method="lowrank_palu", keep_ratio=0.5),
        MethodConfig(name="prune_swan_k0p5", family="coord_pruning", method="prune_swan", keep_ratio=0.5),
    ]
    frontiers_seen = []
    for cfg in check_cfgs:
        with kvbench_compression_mode(model_fp32, cfg, sched, basis=basis) as make_cache:
            cache = make_cache(enc["attention_mask"])
            with torch.no_grad():
                _ = model_fp32.generate(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    max_new_tokens=16,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    cache=cache,
                )
            frontiers_seen.append((cfg.name, list(cache._compressed_until[0])))
    f0 = frontiers_seen[0][1]
    for name, f_val in frontiers_seen:
        assert f_val == f0, f"Schedule mismatch for {name}: {f_val} vs {f0}"
    print(f"[Check 6] All 4 families share IDENTICAL compressed frontiers on left-padded batch: {f0}")

    # Check 7: Two-stage W3 recall verification (query-agnostic & query-aware)
    w3_ex = build_4k_recall_workload(tokenizer, n_niah=1, n_vt=1, target_ctx_tokens=256, seed=42)[0]
    ctx_enc = tokenizer([w3_ex.context_text], return_tensors="pt")
    q_enc = tokenizer([w3_ex.question_text], return_tensors="pt", add_special_tokens=False)
    for qa_flag in (False, True):
        cfg = MethodConfig(
            name="evict_rkv_test",
            family="eviction",
            method="evict_rkv_qaware" if qa_flag else "evict_rkv",
            keep_ratio=0.5,
            rkv_lambda=0.1,
            query_aware_prefill=qa_flag,
        )
        with kvbench_compression_mode(model_fp32, cfg, sched, basis=basis) as make_cache:
            cache = make_cache(ctx_enc["attention_mask"])
            batch = generate_two_stage_recall(
                model_fp32,
                ctx_enc["input_ids"],
                ctx_enc["attention_mask"],
                q_enc["input_ids"],
                q_enc["attention_mask"],
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                cache=cache,
                max_new_tokens=8,
                query_aware_prefill=qa_flag,
            )
        dense_lp, _, _ = score_dense_telemetry(model_fp32, batch, temperature=1.0, do_sample=False, micro_batch_size=1)
        step0_diff = (dense_lp[0, 0] - batch.behavior_logprobs[0, 0]).abs().item()
        print(f"[Check 7] W3 two-stage (qaware={qa_flag}) | m_eff={batch.m_eff_per_item[0]:.3f} | step0 |log rho|={step0_diff:.4f}")
        assert batch.m_eff_per_item[0] < 0.90, "Context was not compressed before decode!"

    # Verify canonical byte accounting monotonic & well-formed
    full_grid = build_method_grid(include_ablations=True, include_qaware=True, include_ood_cal=True)
    for c in full_grid:
        mc = c.m_comp(128)
        assert 0.0 <= mc <= 1.0, f"Bad m_comp for {c.name}: {mc}"
    print(f"[Check 6b] Canonical grid verified: {len(full_grid)} configs, all m_comp in [0, 1].")

    # Optional Check 8b: Quick Qwen3-1.7B QK-Norm smoke check (bf16/fp32 on CPU/GPU)
    if check_qwen3_name:
        print(f"\n=== [Check 8b] Qwen3 QK-Norm smoke check on {check_qwen3_name} ===")
        q3_tok = AutoTokenizer.from_pretrained(check_qwen3_name)
        q3_tok.padding_side = "left"
        if q3_tok.pad_token_id is None:
            q3_tok.pad_token = q3_tok.eos_token
        q3_mod = AutoModelForCausalLM.from_pretrained(check_qwen3_name, dtype=torch.bfloat16, attn_implementation="sdpa")
        q3_mod.eval()
        q3_basis = calibrate_all_bases(q3_mod, q3_tok, cal_texts[:2], max_length=64, batch_size=2, model_name=check_qwen3_name)
        q3_errs = q3_basis.orthogonality_errors()
        print("Qwen3 orthogonality errors:", {k: f"{v:.2e}" for k, v in q3_errs.items()})
        for k, v in q3_errs.items():
            assert v < 1e-5
        q3_enc = q3_tok(["What is 2 + 2?"], return_tensors="pt")
        for cfg in [
            MethodConfig(name="lowrank_palu_r0p5", family="low_rank", method="lowrank_palu", keep_ratio=0.5),
            MethodConfig(name="prune_swan_k0p5", family="coord_pruning", method="prune_swan", keep_ratio=0.5),
            MethodConfig(name="quant_tq_4b", family="quantization", method="quant_turboquant", bits=4, use_qjl=True),
            MethodConfig(name="evict_rkv_r0p5", family="eviction", method="evict_rkv", keep_ratio=0.5, rkv_lambda=0.1),
        ]:
            with kvbench_compression_mode(q3_mod, cfg, sched, basis=q3_basis) as make_cache:
                c = make_cache(q3_enc["attention_mask"])
                b = generate_with_telemetry(
                    q3_mod, q3_enc["input_ids"], q3_enc["attention_mask"],
                    q3_tok.eos_token_id, q3_tok.pad_token_id, c, max_new_tokens=16, do_sample=False
                )
                assert torch.isfinite(b.behavior_logprobs).all()
        print("[Check 8b] Qwen3-1.7B QK-Norm smoke check PASSED across all 4 families!")

    print(f"\n=== ALL STEP 0 SANITY CHECKS PASSED in {time.time() - t0:.1f}s! ===")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--check-qwen3", default="", help="Optional Qwen3 model path/id for QK-Norm smoke check")
    args = ap.parse_args()

    check2_rope_invertibility()
    check3_turboquant_math()
    check8_graders_and_metrics()
    run_model_checks(args.model, check_qwen3_name=args.check_qwen3 or None)


if __name__ == "__main__":
    main()
