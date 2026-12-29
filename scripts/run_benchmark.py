"""Main unified benchmark runner for W1 (GSM8K), W2 (MATH-500 <think>), W3 (4K Recall), and W4 (8B Scale Check).

Features:
  - Per-config resumable checkpointing (summary.json + rollouts.jsonl + tokens.npz)
  - Automatic dense_bf16 anchor run first (caches dense greedy trajectories + prompt scores for paired CI & Mode 2)
  - Mode 1 (on-policy rollout accuracy & off-policy drift) + Mode 2 (teacher-forced exact full-vocab KL & first-div)
    + Group E (16-prompt mechanistic layer-wise attention probe)
  - Sharded execution via `--configs` or `--families` for clean parallel Modal A100 fan-out
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvbench.attention import kvbench_compression_mode
from kvbench.calibration import UnifiedBasis, calibrate_all_bases
from kvbench.config import (
    MethodConfig,
    ScheduleConfig,
    build_method_grid,
    build_scale_check_grid,
    get_method_config,
)
from kvbench.metrics import (
    compute_auroc,
    compute_paired_transitions,
    compute_stratified_drift,
    detect_repetition_loop,
    paired_bootstrap_diff,
    save_tokens_npz,
    summarize_drift_bucket,
    tag_think_and_pivot_tokens,
)
from kvbench.quant_utils import TurboQuantRuntime, build_turboquant_runtime
from kvbench.rollout import (
    generate_two_stage_recall,
    generate_with_telemetry,
    run_layer_probe,
    run_teacher_forced_audit,
    score_dense_telemetry,
)
from kvbench.workloads import (
    EvalExample,
    build_4k_recall_workload,
    grade_exact_int,
    grade_gsm8k,
    grade_math500,
    load_gsm8k_workload,
    load_math500_workload,
    load_wikitext2_cal_texts,
)


def _generate_think_cal_texts(
    model,
    tokenizer,
    cal_prompts: list[str],
    cache_path: Path,
    max_new_tokens: int = 1024,
    batch_size: int = 8,
    temperature: float = 0.6,
) -> list[str]:
    """Generate and cache 64 in-domain dense <think> rollouts on MATH-train for SWAN/Palu calibration."""
    if cache_path.exists():
        return json.loads(cache_path.read_text())

    device = next(model.parameters()).device
    cal_texts: list[str] = []
    torch.manual_seed(1234)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(1234)

    for start in range(0, len(cal_prompts), batch_size):
        chunk = cal_prompts[start : start + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=1.0,
                top_k=0,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
        decoded = tokenizer.batch_decode(out, skip_special_tokens=False)
        cal_texts.extend(decoded)
        del out, enc

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cal_texts))
    return cal_texts


def _load_or_build_basis(
    model,
    tokenizer,
    out_dir: Path,
    cal_source: str,
    cal_texts: list[str] | None,
    cal_prompts_for_think: list[str] | None,
    model_name: str,
    max_length: int = 1024,
    batch_size: int = 2,
    on_save: Callable[[], None] | None = None,
) -> UnifiedBasis:
    basis_path = out_dir / f"basis_{cal_source}.pt"
    if basis_path.exists():
        print(f"[BASIS] Reloading {basis_path}", flush=True)
        return UnifiedBasis.load(basis_path)

    t0 = time.time()
    if cal_source == "ood_wikitext":
        texts = load_wikitext2_cal_texts(n_cal=64)
    elif cal_prompts_for_think is not None:
        texts = _generate_think_cal_texts(
            model,
            tokenizer,
            cal_prompts_for_think,
            cache_path=out_dir / "cal_think_rollouts.json",
            max_new_tokens=1024,
            batch_size=8,
        )
    else:
        assert cal_texts is not None
        texts = cal_texts

    basis = calibrate_all_bases(
        model=model,
        tokenizer=tokenizer,
        texts=texts,
        max_length=max_length,
        batch_size=batch_size,
        model_name=model_name,
        cal_source=cal_source,
    )
    errs = basis.orthogonality_errors()
    print(
        f"[BASIS:{cal_source}] Calibrated in {time.time() - t0:.1f}s ({basis.calibration_tokens} tok) | "
        + ", ".join(f"{k}={v:.2e}" for k, v in errs.items()),
        flush=True,
    )
    for k, v in errs.items():
        assert v < 1e-4, f"Basis orthogonality check failed for {k}: {v}"
    basis.save(basis_path)
    if on_save:
        on_save()
    return basis


def _grade_for_workload(workload: str, completion: str, gold: str) -> tuple[bool, bool, str | None]:
    if workload == "w1_gsm8k":
        return grade_gsm8k(completion, gold)
    if workload in ("w2_math500", "w4_scale8b_math500"):
        return grade_math500(completion, gold)
    if workload in ("w3_recall4k", "w4_scale8b_recall4k"):
        return grade_exact_int(completion, gold)
    raise ValueError(f"Unknown workload: {workload}")


def evaluate_single_config(
    model,
    tokenizer,
    workload: str,
    examples: list[EvalExample],
    cfg: MethodConfig,
    schedule: ScheduleConfig,
    out_dir: Path,
    basis_in_domain: UnifiedBasis | None,
    basis_ood: UnifiedBasis | None,
    tq_rt: TurboQuantRuntime | None,
    group_size: int,
    prompts_per_batch: int,
    greedy_batch_size: int,
    max_new_tokens: int,
    temperature: float,
    score_micro_batch: int,
    run_mode2: bool,
    run_layer_probe_flag: bool,
    dense_ref: dict | None,
    dense_greedy_trajs: list[dict] | None,
    seed: int = 42,
    on_save: Callable[[], None] | None = None,
) -> dict:
    """Run complete Mode 1 + Mode 2 + Group E evaluation for one MethodConfig and persist artifacts."""
    cfg_dir = out_dir / "configs" / cfg.name
    summary_path = cfg_dir / "summary.json"
    if summary_path.exists():
        print(f"[RESUME] Skipping completed config {cfg.name}", flush=True)
        return json.loads(summary_path.read_text())

    cfg_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)
    is_w3 = workload in ("w3_recall4k", "w4_scale8b_recall4k")
    is_long_cot = workload in ("w2_math500", "w4_scale8b_math500")
    active_basis = basis_ood if cfg.cal_source == "ood_wikitext" else basis_in_domain

    t0 = time.time()
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    rollout_records: list[dict] = []
    # Token-level flat accumulators for Mode 1 (sampled for W1/W2, greedy for W3)
    tok_log_rho, tok_d_ent, tok_c_ent, tok_pos, tok_flip = [], [], [], [], []
    tok_think, tok_pivot, tok_rid, tok_id = [], [], [], []

    # Per-prompt aggregates
    n_prompts = len(examples)
    prompt_sampled_correct = np.zeros(n_prompts, dtype=np.float64)
    prompt_sampled_any = np.zeros(n_prompts, dtype=bool)
    prompt_greedy_correct = [False] * n_prompts
    greedy_trajs_out: list[dict] = []

    rollout_counter = 0

    def _process_batch_results(
        batch,
        dense_lp: torch.Tensor,
        dense_ent: torch.Tensor,
        dense_top1: torch.Tensor,
        batch_examples: list[EvalExample],
        batch_prompt_indices: list[int],
        repeat_g: int,
        is_greedy: bool,
        collect_tokens: bool,
    ) -> None:
        nonlocal rollout_counter
        gen_tokens_cpu = batch.full_ids[:, batch.prompt_len :].cpu()
        prompt_tokens_cpu = batch.full_ids[:, : batch.prompt_len].cpu()
        prompt_mask_cpu = batch.attention_mask[:, : batch.prompt_len].cpu()
        comp_mask_cpu = batch.completion_mask.cpu().numpy()
        gen_lens_cpu = batch.gen_lengths.cpu().tolist()
        log_rho_cpu = (dense_lp - batch.behavior_logprobs).float().cpu().numpy()
        d_ent_cpu = dense_ent.float().cpu().numpy()
        c_ent_cpu = batch.comp_entropy.float().cpu().numpy()
        flip_cpu = (batch.comp_top1 != dense_top1).cpu().numpy()

        for row_i in range(gen_tokens_cpu.shape[0]):
            p_local = row_i // repeat_g
            g_i = row_i % repeat_g
            p_idx = batch_prompt_indices[p_local]
            ex = batch_examples[p_local]

            g_len = int(gen_lens_cpu[row_i])
            valid_toks = gen_tokens_cpu[row_i, :g_len].tolist()
            comp_text = tokenizer.decode(valid_toks, skip_special_tokens=True)
            is_ok, has_box, pred_ans = _grade_for_workload(workload, comp_text, ex.gold)
            has_loop = detect_repetition_loop(valid_toks, ngram=16, min_repeats=3)
            hit_max = g_len >= max_new_tokens
            is_think_arr, is_pivot_arr, closed_think = tag_think_and_pivot_tokens(valid_toks, tokenizer)

            # Sequence-level drift stats
            lr_seq = log_rho_cpu[row_i, :g_len]
            de_seq = d_ent_cpu[row_i, :g_len]
            ce_seq = c_ent_cpu[row_i, :g_len]
            fl_seq = flip_cpu[row_i, :g_len]
            seq_stats = summarize_drift_bucket(lr_seq, de_seq, ce_seq, fl_seq)

            if is_greedy:
                prompt_greedy_correct[p_idx] = is_ok
                if cfg.name == "dense_bf16":
                    p_valid = prompt_tokens_cpu[row_i][prompt_mask_cpu[row_i].bool()].tolist()
                    greedy_trajs_out.append(
                        {
                            "prompt_idx": p_idx,
                            "prompt_id": ex.prompt_id,
                            "prompt_ids": p_valid,
                            "gen_ids": valid_toks,
                            "is_correct": is_ok,
                        }
                    )
            else:
                if is_ok:
                    prompt_sampled_correct[p_idx] += 1.0 / float(repeat_g)
                    prompt_sampled_any[p_idx] = True

            rollout_records.append(
                {
                    "rollout_id": rollout_counter,
                    "prompt_idx": p_idx,
                    "prompt_id": ex.prompt_id,
                    "rollout_idx": g_i,
                    "is_greedy": is_greedy,
                    "metadata": ex.metadata,
                    "gold": ex.gold,
                    "pred": pred_ans,
                    "is_correct": is_ok,
                    "has_boxed": has_box,
                    "closed_think": closed_think,
                    "gen_len": g_len,
                    "hit_max_len": hit_max,
                    "has_loop": has_loop,
                    "m_eff": float(batch.m_eff_per_item[row_i]),
                    "seq_mean_abs_log_rho": seq_stats["mean_abs_log_rho"],
                    "seq_p99_abs_log_rho": seq_stats["p99_abs_log_rho"],
                    "seq_max_abs_log_rho": seq_stats["max_abs_log_rho"],
                    "seq_max_rho": seq_stats["max_rho"],
                    "seq_k3_kl": seq_stats["k3_kl"],
                    "seq_clip_0.2": seq_stats["clip_0.2"],
                    "seq_icepop_0.5_2.0": seq_stats["icepop_0.5_2.0"],
                    "seq_top1_flip_rate": seq_stats["top1_flip_rate"],
                    "seq_entropy_shift": seq_stats["entropy_shift_mean"],
                    "completion_preview": comp_text[:400],
                }
            )

            if collect_tokens and g_len > 0:
                tok_log_rho.append(lr_seq)
                tok_d_ent.append(de_seq)
                tok_c_ent.append(ce_seq)
                tok_pos.append(np.arange(g_len, dtype=np.int32))
                tok_flip.append(fl_seq)
                tok_think.append(is_think_arr)
                tok_pivot.append(is_pivot_arr)
                tok_rid.append(np.full(g_len, rollout_counter, dtype=np.int32))
                tok_id.append(np.array(valid_toks, dtype=np.int32))

            rollout_counter += 1

    # ------------------------------------------------------------------
    # Mode 1A: Sampled rollouts (W1 & W2) OR Two-Stage Greedy Recall (W3)
    # ------------------------------------------------------------------
    if is_w3:
        # Workload 3: strict two-stage prefill -> compress -> question+decode (B=1 or small batch)
        for p_idx, ex in enumerate(examples):
            assert ex.context_text is not None and ex.question_text is not None
            ctx_enc = tokenizer([ex.context_text], return_tensors="pt").to(device)
            q_enc = tokenizer([ex.question_text], return_tensors="pt", add_special_tokens=False).to(device)
            with kvbench_compression_mode(model, cfg, schedule, basis=active_basis, tq_rt=tq_rt) as make_cache:
                cache = make_cache(ctx_enc["attention_mask"])
                batch = generate_two_stage_recall(
                    model=model,
                    context_ids=ctx_enc["input_ids"],
                    context_mask=ctx_enc["attention_mask"],
                    question_ids=q_enc["input_ids"],
                    question_mask=q_enc["attention_mask"],
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                    cache=cache,
                    max_new_tokens=max_new_tokens,
                    query_aware_prefill=cfg.query_aware_prefill,
                )
                del cache

            dense_lp, dense_ent, dense_top1 = score_dense_telemetry(
                model, batch, temperature=1.0, do_sample=False, micro_batch_size=1
            )
            _process_batch_results(
                batch, dense_lp, dense_ent, dense_top1, [ex], [p_idx], repeat_g=1, is_greedy=True, collect_tokens=True
            )
            del batch, dense_lp, dense_ent, dense_top1, ctx_enc, q_enc
            if (p_idx + 1) % 25 == 0 or (p_idx + 1) == n_prompts:
                cur_acc = sum(prompt_greedy_correct[: p_idx + 1]) / (p_idx + 1)
                print(
                    f"  [{cfg.name}] W3 {p_idx + 1}/{n_prompts} | acc={100*cur_acc:.1f}% | {time.time() - t0:.1f}s",
                    flush=True,
                )
    else:
        # Mode 1A: Sampled rollouts (N x G)
        n_batches = (n_prompts + prompts_per_batch - 1) // prompts_per_batch
        for b_i in range(n_batches):
            s_i = b_i * prompts_per_batch
            e_i = min(s_i + prompts_per_batch, n_prompts)
            b_ex = examples[s_i:e_i]
            b_idxs = list(range(s_i, e_i))
            expanded = [ex.prompt_text for ex in b_ex for _ in range(group_size)]
            enc = tokenizer(expanded, return_tensors="pt", padding=True).to(device)

            with kvbench_compression_mode(model, cfg, schedule, basis=active_basis, tq_rt=tq_rt) as make_cache:
                cache = make_cache(enc["attention_mask"])
                batch = generate_with_telemetry(
                    model=model,
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                    cache=cache,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=True,
                )
                del cache
            if device.type == "cuda":
                torch.cuda.empty_cache()

            dense_lp, dense_ent, dense_top1 = score_dense_telemetry(
                model, batch, temperature=temperature, do_sample=True, micro_batch_size=score_micro_batch
            )
            _process_batch_results(
                batch, dense_lp, dense_ent, dense_top1, b_ex, b_idxs, repeat_g=group_size, is_greedy=False, collect_tokens=True
            )
            del batch, dense_lp, dense_ent, dense_top1, enc
            if (b_i + 1) % max(1, n_batches // 4) == 0 or (b_i + 1) == n_batches:
                cur_avg = float(prompt_sampled_correct[:e_i].mean())
                print(
                    f"  [{cfg.name}] sampled {e_i}/{n_prompts} | avg@{group_size}={100*cur_avg:.1f}% | {time.time() - t0:.1f}s",
                    flush=True,
                )

        # Mode 1B: Deterministic greedy rollouts (N x 1) for C->W & post-flip recovery
        n_gb = (n_prompts + greedy_batch_size - 1) // greedy_batch_size
        for b_i in range(n_gb):
            s_i = b_i * greedy_batch_size
            e_i = min(s_i + greedy_batch_size, n_prompts)
            b_ex = examples[s_i:e_i]
            b_idxs = list(range(s_i, e_i))
            enc = tokenizer([ex.prompt_text for ex in b_ex], return_tensors="pt", padding=True).to(device)

            with kvbench_compression_mode(model, cfg, schedule, basis=active_basis, tq_rt=tq_rt) as make_cache:
                cache = make_cache(enc["attention_mask"])
                batch = generate_with_telemetry(
                    model=model,
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                    cache=cache,
                    max_new_tokens=max_new_tokens,
                    temperature=1.0,
                    do_sample=False,
                )
                del cache
            if device.type == "cuda":
                torch.cuda.empty_cache()

            dense_lp, dense_ent, dense_top1 = score_dense_telemetry(
                model, batch, temperature=1.0, do_sample=False, micro_batch_size=score_micro_batch
            )
            _process_batch_results(
                batch, dense_lp, dense_ent, dense_top1, b_ex, b_idxs, repeat_g=1, is_greedy=True, collect_tokens=False
            )
            del batch, dense_lp, dense_ent, dense_top1, enc

    # Persist dense greedy trajectories for Mode 2 & Group E
    if cfg.name == "dense_bf16" and not is_w3:
        (out_dir / "dense_greedy_trajectories.json").write_text(json.dumps(greedy_trajs_out))

    # ------------------------------------------------------------------
    # Aggregate Group A, B, C Metrics + Persist tokens.npz & rollouts.jsonl
    # ------------------------------------------------------------------
    lr_all = np.concatenate(tok_log_rho) if tok_log_rho else np.array([], dtype=np.float32)
    de_all = np.concatenate(tok_d_ent) if tok_d_ent else np.array([], dtype=np.float32)
    ce_all = np.concatenate(tok_c_ent) if tok_c_ent else np.array([], dtype=np.float32)
    pos_all = np.concatenate(tok_pos) if tok_pos else np.array([], dtype=np.int32)
    fl_all = np.concatenate(tok_flip) if tok_flip else np.array([], dtype=bool)
    th_all = np.concatenate(tok_think) if tok_think else np.array([], dtype=bool)
    pv_all = np.concatenate(tok_pivot) if tok_pivot else np.array([], dtype=bool)
    rid_all = np.concatenate(tok_rid) if tok_rid else np.array([], dtype=np.int32)
    tid_all = np.concatenate(tok_id) if tok_id else np.array([], dtype=np.int32)

    save_tokens_npz(
        cfg_dir / "tokens.npz",
        log_rho=lr_all,
        dense_entropy=de_all,
        comp_entropy=ce_all,
        token_pos=pos_all,
        top1_flipped=fl_all,
        is_think=th_all,
        is_pivot=pv_all,
        rollout_id=rid_all,
        token_id=tid_all,
    )

    with (cfg_dir / "rollouts.jsonl").open("w") as f:
        for r in rollout_records:
            f.write(json.dumps(r) + "\n")

    primary_recs = [r for r in rollout_records if (r["is_greedy"] if is_w3 else not r["is_greedy"])]
    greedy_recs = [r for r in rollout_records if r["is_greedy"]]

    overall_drift = summarize_drift_bucket(lr_all, de_all, ce_all, fl_all)
    stratified_drift = compute_stratified_drift(
        lr_all, de_all, ce_all, pos_all, fl_all, th_all, pv_all, long_cot=is_long_cot
    )

    # Sequence-level MIS & ESS health
    seq_mean_lr = np.array([r["seq_mean_abs_log_rho"] for r in primary_recs], dtype=np.float64)
    seq_max_lr = np.array([r["seq_max_abs_log_rho"] for r in primary_recs], dtype=np.float64)
    seq_health = {
        "mis_mean_lr_lt_0.1": float(np.mean(seq_mean_lr < 0.1)) if seq_mean_lr.size else 1.0,
        "mis_mean_lr_lt_0.2": float(np.mean(seq_mean_lr < 0.2)) if seq_mean_lr.size else 1.0,
        "mis_max_lr_lt_1.0": float(np.mean(seq_max_lr < 1.0)) if seq_max_lr.size else 1.0,
        "seq_mean_abs_lr_median": float(np.median(seq_mean_lr)) if seq_mean_lr.size else 0.0,
        "seq_max_abs_lr_p95": float(np.quantile(seq_max_lr, 0.95)) if seq_max_lr.size else 0.0,
    }

    # Group A Accuracy & Structural Health
    avg_g = float(np.mean(prompt_greedy_correct)) if is_w3 else float(np.mean(prompt_sampled_correct))
    pass_g = float(np.mean(prompt_greedy_correct)) if is_w3 else float(np.mean(prompt_sampled_any))
    greedy_acc = float(np.mean(prompt_greedy_correct))
    gen_lens = [r["gen_len"] for r in primary_recs]
    m_effs = [r["m_eff"] for r in primary_recs]

    # Subgroup accuracy (MATH levels or W3 tasks/depth quartiles)
    subgroup_acc: dict[str, float] = {}
    if is_long_cot:
        for lvl in range(1, 6):
            idxs = [i for i, ex in enumerate(examples) if ex.metadata.get("level") == lvl]
            if idxs:
                subgroup_acc[f"level_{lvl}"] = float(np.mean(prompt_sampled_correct[idxs]))
    elif is_w3:
        for tname in ("mk_niah_4k", "var_track_4k"):
            idxs = [i for i, ex in enumerate(examples) if ex.metadata.get("task") == tname]
            if idxs:
                subgroup_acc[tname] = float(np.mean([prompt_greedy_correct[i] for i in idxs]))
        for q_i in range(4):
            idxs = [i for i, ex in enumerate(examples) if ex.metadata.get("target_quartile") == q_i]
            if idxs:
                subgroup_acc[f"niah_quartile_{q_i}"] = float(np.mean([prompt_greedy_correct[i] for i in idxs]))

    accuracy_block: dict = {
        "avg_at_g": avg_g,
        "pass_at_g": pass_g,
        "greedy_at_1": greedy_acc,
        "boxed_rate": float(np.mean([r["has_boxed"] for r in primary_recs])),
        "think_close_rate": float(np.mean([r["closed_think"] for r in primary_recs])),
        "truncation_rate": float(np.mean([r["hit_max_len"] for r in primary_recs])),
        "repetition_loop_rate": float(np.mean([r["has_loop"] for r in primary_recs])),
        "mean_gen_len": float(np.mean(gen_lens)),
        "median_gen_len": float(np.median(gen_lens)),
        "subgroup_acc": subgroup_acc,
        "prompt_sampled_scores": [float(x) for x in prompt_sampled_correct],
        "prompt_greedy_correct": [bool(x) for x in prompt_greedy_correct],
    }

    # Paired bootstrap CI, C->W transitions, len ratio, and AUROC vs Dense baseline
    paired_vs_dense: dict = {}
    if dense_ref is not None:
        dense_scores = np.array(
            dense_ref["accuracy"]["prompt_greedy_correct"] if is_w3 else dense_ref["accuracy"]["prompt_sampled_scores"],
            dtype=np.float64,
        )
        comp_scores = np.array(prompt_greedy_correct if is_w3 else prompt_sampled_correct, dtype=np.float64)
        paired_vs_dense["bootstrap_avg_at_g"] = paired_bootstrap_diff(dense_scores, comp_scores)
        paired_vs_dense["greedy_transitions"] = compute_paired_transitions(
            dense_ref["accuracy"]["prompt_greedy_correct"], prompt_greedy_correct
        )
        accuracy_block["len_ratio_vs_dense"] = float(
            accuracy_block["mean_gen_len"] / max(dense_ref["accuracy"]["mean_gen_len"], 1.0)
        )
        # AUROC of greedy rollout drift predicting C->W failure among prompts dense got right!
        dense_g_ok = dense_ref["accuracy"]["prompt_greedy_correct"]
        cw_scores_mean, cw_scores_max, cw_labels = [], [], []
        for p_idx, d_ok in enumerate(dense_g_ok):
            if d_ok:
                cw_scores_mean.append(greedy_recs[p_idx]["seq_mean_abs_log_rho"])
                cw_scores_max.append(greedy_recs[p_idx]["seq_max_abs_log_rho"])
                cw_labels.append(not prompt_greedy_correct[p_idx])  # True = C->W failure
        paired_vs_dense["auroc_mean_lr_predicts_cw"] = compute_auroc(np.array(cw_scores_mean), np.array(cw_labels))
        paired_vs_dense["auroc_max_lr_predicts_cw"] = compute_auroc(np.array(cw_scores_max), np.array(cw_labels))

    # ------------------------------------------------------------------
    # Mode 2: Teacher-Forced Matched-Trajectory Exact KL & First-Divergence
    # ------------------------------------------------------------------
    mode2_block: dict = {}
    if run_mode2 and not is_w3 and dense_greedy_trajs:
        # Stratified stride across all prompt indices (covers all MATH Levels 1-5 evenly!)
        n_m2 = min(len(dense_greedy_trajs), 20 if is_long_cot else 50)
        m2_idxs = np.linspace(0, len(dense_greedy_trajs) - 1, n_m2, dtype=int).tolist()
        tf_trajs = [dense_greedy_trajs[i] for i in m2_idxs]
        mode2_block = run_teacher_forced_audit(
            model=model,
            trajectories=tf_trajs,
            method_cfg=cfg,
            schedule=schedule,
            pad_token_id=tokenizer.pad_token_id,
            basis=active_basis,
            tq_rt=tq_rt,
            batch_size=min(16, greedy_batch_size),
            temperature=1.0,
        )
        # Compute post-flip recovery rate: P(comp greedy still right | dense right AND diverged)
        if "ever_diverged_list" in mode2_block:
            n_div_c, n_rec = 0, 0
            for item, did_div in zip(tf_trajs, mode2_block["ever_diverged_list"]):
                if item["is_correct"] and did_div:
                    n_div_c += 1
                    if prompt_greedy_correct[item["prompt_idx"]]:
                        n_rec += 1
            mode2_block["post_flip_recovery_n"] = n_div_c
            mode2_block["post_flip_recovery_rate"] = float(n_rec / n_div_c) if n_div_c > 0 else 1.0

    # ------------------------------------------------------------------
    # Group E: Mechanistic Layer-Wise Probe (16 prompts)
    # ------------------------------------------------------------------
    layer_probe_block: dict = {}
    if run_layer_probe_flag and not is_w3 and dense_greedy_trajs and cfg.name != "dense_bf16":
        layer_probe_block = run_layer_probe(
            model=model,
            trajectories=dense_greedy_trajs,
            method_cfg=cfg,
            schedule=schedule,
            pad_token_id=tokenizer.pad_token_id,
            basis=active_basis,
            tq_rt=tq_rt,
            max_trajectories=16,
        )

    summary = {
        "workload": workload,
        "model_name": model.config._name_or_path,
        "config": cfg.to_dict(head_dim=head_dim),
        "schedule": {
            "sink_tokens": schedule.sink_tokens,
            "buffer_size": schedule.buffer_size,
            "flush_stride": schedule.flush_stride,
            "obs_window": schedule.obs_window,
        },
        "memory": {
            "m_comp": cfg.m_comp(head_dim),
            "m_comp_csr8": cfg.m_comp_csr8(head_dim),
            "m_eff_mean": float(np.mean(m_effs)),
            "m_eff_median": float(np.median(m_effs)),
        },
        "accuracy": accuracy_block,
        "paired_vs_dense": paired_vs_dense,
        "drift_overall": overall_drift,
        "drift_seq_health": seq_health,
        "drift_stratified": stratified_drift,
        "mode2_teacher_forced": mode2_block,
        "layer_probe": layer_probe_block,
        "elapsed_sec": float(time.time() - t0),
    }

    summary_path.write_text(json.dumps(summary, indent=2))
    if on_save:
        on_save()

    print(
        f"--> DONE [{workload} | {cfg.name}] m_comp={cfg.m_comp(head_dim):.3f} m_eff={summary['memory']['m_eff_mean']:.3f} | "
        f"avg@G={100*avg_g:.2f}% greedy={100*greedy_acc:.2f}% | "
        f"k3_kl={overall_drift['k3_kl']:.5f} clip(.2)={100*overall_drift['clip_0.2']:.2f}% "
        f"p99={overall_drift['p99_abs_log_rho']:.3f} fork_x={stratified_drift['fork_vulnerability']['clip_0.2_multiplier']:.1f}x | "
        f"{summary['elapsed_sec']:.1f}s",
        flush=True,
    )
    return summary


def run_workload(
    workload: str,
    model_name: str,
    output_dir: str,
    config_names: list[str] | None = None,
    families: list[str] | None = None,
    include_ablations: bool = True,
    prep_only: bool = False,
    basis_dir: str | None = None,
    n_eval: int | None = None,
    group_size: int | None = None,
    prompts_per_batch: int | None = None,
    greedy_batch_size: int | None = None,
    max_new_tokens: int | None = None,
    temperature: float | None = None,
    score_micro_batch: int = 8,
    run_mode2: bool = True,
    run_layer_probe_flag: bool = False,
    seed: int = 42,
    on_save: Callable[[], None] | None = None,
) -> dict:
    """Entry point for running any workload (W1, W2, W3, W4) locally or on Modal."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Workload-specific defaults matching 03_benchmark_spec_and_schema.md
    defaults = {
        "w1_gsm8k": dict(n_eval=200, group_size=4, ppb=16, gbs=50, max_new=512, temp=0.8),
        "w2_math500": dict(n_eval=150, group_size=4, ppb=16, gbs=50, max_new=3072, temp=0.6),
        "w3_recall4k": dict(n_eval=100, group_size=1, ppb=1, gbs=1, max_new=32, temp=1.0),
        "w4_scale8b_math500": dict(n_eval=100, group_size=2, ppb=8, gbs=16, max_new=2048, temp=0.6),
        "w4_scale8b_recall4k": dict(n_eval=100, group_size=1, ppb=1, gbs=1, max_new=32, temp=1.0),
    }
    d = defaults[workload]
    n_eval = n_eval or d["n_eval"]
    group_size = group_size or d["group_size"]
    prompts_per_batch = prompts_per_batch or d["ppb"]
    greedy_batch_size = greedy_batch_size or d["gbs"]
    max_new_tokens = max_new_tokens or d["max_new"]
    temperature = temperature if temperature is not None else d["temp"]

    schedule = ScheduleConfig(sink_tokens=4, buffer_size=64, flush_stride=32, obs_window=32)

    print(f"=== KV-Compress-Bench | workload={workload} | model={model_name} | device={device} ===", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | Free VRAM: {torch.cuda.mem_get_info()[0] / 1e9:.2f} GB", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()

    # Load workload data
    cal_texts: list[str] | None = None
    cal_think_prompts: list[str] | None = None
    if workload == "w1_gsm8k":
        cal_texts, examples = load_gsm8k_workload(tokenizer, n_cal=64, n_eval=n_eval)
    elif workload in ("w2_math500", "w4_scale8b_math500"):
        n_per_lvl = max(1, n_eval // 5)
        cal_think_prompts, examples = load_math500_workload(tokenizer, n_per_level=n_per_lvl, n_cal=64, seed=seed)
    elif workload in ("w3_recall4k", "w4_scale8b_recall4k"):
        n_half = max(1, n_eval // 2)
        examples = build_4k_recall_workload(tokenizer, n_niah=n_half, n_vt=n_eval - n_half, target_ctx_tokens=4096, seed=seed)
        cal_texts = load_wikitext2_cal_texts(n_cal=64)  # fallback if standalone W3 run without shared W2 basis
    else:
        raise ValueError(f"Unknown workload: {workload}")

    # Select target method grid
    if prep_only:
        grid = [get_method_config("dense_bf16"), get_method_config("sliding_window")]
    elif config_names:
        grid = [get_method_config(n) for n in config_names]
    elif workload.startswith("w4_scale8b"):
        grid = build_scale_check_grid()
    else:
        grid = build_method_grid(
            include_ablations=include_ablations,
            include_qaware=(workload == "w3_recall4k"),
            include_ood_cal=(workload in ("w2_math500", "w3_recall4k")),
        )
        if families:
            fam_set = set(families)
            grid = [c for c in grid if c.family in fam_set]

    # Ensure dense_bf16 reference exists first for paired CI, C->W, and Mode 2 trajectories
    dense_summary_path = out_dir / "configs" / "dense_bf16" / "summary.json"
    if not dense_summary_path.exists() and all(c.name != "dense_bf16" for c in grid):
        grid = [get_method_config("dense_bf16")] + grid
    else:
        grid = sorted(grid, key=lambda c: 0 if c.name == "dense_bf16" else 1)

    # Calibrate bases (always calibrate during prep_only, or when any requested config needs them)
    b_root = Path(basis_dir) if basis_dir else out_dir
    basis_in_domain = None
    basis_ood = None
    need_in_dom = prep_only or any(c.needs_basis and c.cal_source == "in_domain" for c in grid)
    need_ood = (prep_only and workload in ("w2_math500", "w3_recall4k")) or any(
        c.needs_basis and c.cal_source == "ood_wikitext" for c in grid
    )
    if need_in_dom:
        basis_in_domain = _load_or_build_basis(
            model, tokenizer, b_root, "in_domain", cal_texts, cal_think_prompts, model_name, on_save=on_save
        )
    if need_ood:
        basis_ood = _load_or_build_basis(
            model, tokenizer, b_root, "ood_wikitext", None, None, model_name, on_save=on_save
        )

    # Build shared TurboQuant runtime once if any TurboQuant config is in grid
    tq_rt = None
    if any(c.method == "quant_turboquant" for c in grid):
        head_dim = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)
        tq_rt = build_turboquant_runtime(
            num_layers=model.config.num_hidden_layers,
            num_kv_heads=model.config.num_key_value_heads,
            head_dim=head_dim,
            device=device,
            seed=2026,
        )

    dense_ref = json.loads(dense_summary_path.read_text()) if dense_summary_path.exists() else None
    traj_path = out_dir / "dense_greedy_trajectories.json"
    dense_trajs = json.loads(traj_path.read_text()) if traj_path.exists() else None

    results = []
    for cfg in grid:
        # Run mechanistic layer probe automatically on core mid-budget points (or when explicitly enabled)
        probe_this = run_layer_probe_flag or (
            workload == "w2_math500"
            and cfg.name
            in (
                "evict_rkv_r0p375",
                "quant_kivi_int4",
                "quant_tq_4b",
                "quant_tq_4b_mse",
                "lowrank_palu_r0p375",
                "prune_swan_k0p3125",
            )
        )
        summary = evaluate_single_config(
            model=model,
            tokenizer=tokenizer,
            workload=workload,
            examples=examples,
            cfg=cfg,
            schedule=schedule,
            out_dir=out_dir,
            basis_in_domain=basis_in_domain,
            basis_ood=basis_ood,
            tq_rt=tq_rt,
            group_size=group_size,
            prompts_per_batch=prompts_per_batch,
            greedy_batch_size=greedy_batch_size,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            score_micro_batch=score_micro_batch,
            run_mode2=run_mode2,
            run_layer_probe_flag=probe_this,
            dense_ref=dense_ref if cfg.name != "dense_bf16" else None,
            dense_greedy_trajs=dense_trajs,
            seed=seed,
            on_save=on_save,
        )
        results.append(summary)
        if cfg.name == "dense_bf16":
            dense_ref = summary
            if traj_path.exists():
                dense_trajs = json.loads(traj_path.read_text())

    # Aggregate summary only for non-sharded runs (avoids parallel volume write races on Modal)
    all_summaries = []
    cfg_root = out_dir / "configs"
    if cfg_root.exists():
        for sp in sorted(cfg_root.glob("*/summary.json")):
            all_summaries.append(json.loads(sp.read_text()))

    agg = {
        "workload": workload,
        "model_name": model_name,
        "n_completed_configs": len(all_summaries),
        "configs": all_summaries,
    }
    if not config_names and not families:
        (out_dir / "workload_summary.json").write_text(json.dumps(agg, indent=2))
    if on_save:
        on_save()
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", required=True, choices=["w1_gsm8k", "w2_math500", "w3_recall4k", "w4_scale8b_math500", "w4_scale8b_recall4k"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--configs", default="", help="Comma-separated config names")
    ap.add_argument("--families", default="", help="Comma-separated families: baseline,eviction,quantization,low_rank,coord_pruning")
    ap.add_argument("--core-only", action="store_true")
    ap.add_argument("--prep-only", action="store_true", help="Run dense_bf16 + sliding_window + basis calibration only")
    ap.add_argument("--basis-dir", default="", help="Optional directory containing precomputed basis_*.pt")
    ap.add_argument("--n-eval", type=int, default=None)
    ap.add_argument("--group-size", type=int, default=None)
    ap.add_argument("--prompts-per-batch", type=int, default=None)
    ap.add_argument("--greedy-batch-size", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--score-micro-batch", type=int, default=8)
    ap.add_argument("--no-mode2", action="store_true")
    ap.add_argument("--layer-probe", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    run_workload(
        workload=args.workload,
        model_name=args.model,
        output_dir=args.output_dir,
        config_names=[x.strip() for x in args.configs.split(",") if x.strip()] or None,
        families=[x.strip() for x in args.families.split(",") if x.strip()] or None,
        include_ablations=not args.core_only,
        prep_only=args.prep_only,
        basis_dir=args.basis_dir or None,
        n_eval=args.n_eval,
        group_size=args.group_size,
        prompts_per_batch=args.prompts_per_batch,
        greedy_batch_size=args.greedy_batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        score_micro_batch=args.score_micro_batch,
        run_mode2=not args.no_mode2,
        run_layer_probe_flag=args.layer_probe,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
