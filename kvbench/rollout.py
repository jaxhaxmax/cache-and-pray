"""Rollout generation, dense rescoring, two-stage 4K recall, Mode 2 teacher-forced check, and layer probe."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

from .attention import kvbench_compression_mode
from .cache import UnifiedKVCache
from .calibration import UnifiedBasis
from .config import MethodConfig, ScheduleConfig
from .quant_utils import TurboQuantRuntime


@dataclass
class RolloutBatch:
    full_ids: torch.Tensor            # [B, L_prompt + L_gen]
    attention_mask: torch.Tensor      # [B, L_prompt + L_gen]
    prompt_len: int
    completion_mask: torch.Tensor     # [B, L_gen] bool (True up to and including first EOS)
    behavior_logprobs: torch.Tensor   # [B, L_gen] float32 log pi_comp(y_t | x, y_<t)
    comp_entropy: torch.Tensor        # [B, L_gen] float32 H(pi_comp(. | x, y_<t))
    comp_top1: torch.Tensor           # [B, L_gen] int64 argmax pi_comp
    gen_lengths: torch.Tensor         # [B] int64
    m_eff_per_item: list[float]       # realized per-sequence effective KV memory ratio


def _step_logits_telemetry(
    logits: torch.Tensor, target_ids: torch.Tensor, temperature: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """From raw logits [..., V] and target token IDs [...], return (log_prob, entropy, top1_id) in fp32."""
    scaled = logits.float() / temperature
    log_probs = torch.log_softmax(scaled, dim=-1)
    selected = torch.gather(log_probs, dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    probs = torch.exp(log_probs)
    entropy = -(probs * log_probs).sum(dim=-1)
    top1 = scaled.argmax(dim=-1)
    return selected, entropy, top1


@torch.no_grad()
def generate_with_telemetry(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    eos_token_id: int,
    pad_token_id: int,
    cache: UnifiedKVCache,
    max_new_tokens: int = 512,
    temperature: float = 0.8,
    do_sample: bool = True,
) -> RolloutBatch:
    """Streaming Mode 1 rollout generation recording exact unwarped logprobs, entropy, and top-1.

    Computes telemetry step-by-step and immediately discards [B, V] logits so peak VRAM stays
    tiny (~25 GB even at B=64, max_new_tokens=3072) instead of storing ~60 GB of raw logits.
    """
    device = input_ids.device
    bsz, prompt_len = input_ids.shape
    eff_temp = temperature if do_sample else 1.0

    # Prefill step
    out = model(input_ids=input_ids, attention_mask=attention_mask, cache=cache, use_cache=True)
    next_logits = out.logits[:, -1, :]
    del out

    cur_mask = attention_mask
    finished = torch.zeros(bsz, dtype=torch.bool, device=device)
    gen_ids_list, lp_list, ent_list, top1_list = [], [], [], []

    for step in range(max_new_tokens):
        scaled = next_logits.float() / eff_temp
        log_probs = torch.log_softmax(scaled, dim=-1)
        probs = torch.exp(log_probs)
        ent = -(probs * log_probs).sum(dim=-1)
        top1 = scaled.argmax(dim=-1)

        if do_sample:
            next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
        else:
            next_tok = top1
        next_tok = torch.where(finished, torch.full_like(next_tok, pad_token_id), next_tok)
        lp = torch.gather(log_probs, dim=-1, index=next_tok.unsqueeze(-1)).squeeze(-1)

        gen_ids_list.append(next_tok)
        lp_list.append(lp)
        ent_list.append(ent)
        top1_list.append(top1)
        del scaled, log_probs, probs, next_logits

        finished = finished | (next_tok == eos_token_id)
        if bool(finished.all()) or step == max_new_tokens - 1:
            break

        cur_mask = torch.cat([cur_mask, (~finished).to(cur_mask.dtype).unsqueeze(1)], dim=1)
        step_out = model(
            input_ids=next_tok.unsqueeze(1),
            attention_mask=cur_mask,
            cache=cache,
            use_cache=True,
        )
        next_logits = step_out.logits[:, -1, :]
        del step_out

    gen_ids = torch.stack(gen_ids_list, dim=1)  # [B, L_gen]
    behavior_logprobs = torch.stack(lp_list, dim=1)
    comp_entropy = torch.stack(ent_list, dim=1)
    comp_top1 = torch.stack(top1_list, dim=1)
    full_ids = torch.cat([input_ids, gen_ids], dim=1)

    is_eos = gen_ids == eos_token_id
    eos_cumsum = is_eos.long().cumsum(dim=1)
    completion_mask = (eos_cumsum == 0) | ((eos_cumsum == 1) & is_eos)
    gen_lengths = completion_mask.sum(dim=1)

    valid_prompt_lens = attention_mask.sum(dim=1).cpu().tolist()
    valid_total_lens = [int(vp + gl) for vp, gl in zip(valid_prompt_lens, gen_lengths.cpu().tolist())]
    mem_stats = cache.realized_memory_stats(valid_total_lens=valid_total_lens)

    full_attn_mask = torch.cat([attention_mask, completion_mask.to(attention_mask.dtype)], dim=1)
    return RolloutBatch(
        full_ids=full_ids,
        attention_mask=full_attn_mask,
        prompt_len=prompt_len,
        completion_mask=completion_mask,
        behavior_logprobs=behavior_logprobs,
        comp_entropy=comp_entropy,
        comp_top1=comp_top1,
        gen_lengths=gen_lengths,
        m_eff_per_item=mem_stats["m_eff_per_item"],
    )


@torch.no_grad()
def generate_two_stage_recall(
    model: torch.nn.Module,
    context_ids: torch.Tensor,      # [B, L_ctx] (left-padded if B > 1)
    context_mask: torch.Tensor,     # [B, L_ctx]
    question_ids: torch.Tensor,     # [B, L_q] (same L_q across batch or B=1)
    question_mask: torch.Tensor,    # [B, L_q]
    eos_token_id: int,
    pad_token_id: int,
    cache: UnifiedKVCache,
    max_new_tokens: int = 32,
    query_aware_prefill: bool = False,
) -> RolloutBatch:
    """Two-stage prefill -> compress -> question+decode for Workload 3 (4K Recall).

    - Query-agnostic (default, fair across all 4 paradigms):
        1) Prefill 4K context_ids
        2) Immediately compress [first_valid + s, L_ctx - b_min) BEFORE seeing question_ids
        3) Prefill question_ids against compressed cache, then greedy-decode answer
    - Query-aware ablation (`evict_rkv_qaware`):
        1) Prefill context_ids + question_ids[:, :-1] (putting question queries into obs_q!)
        2) Compress [first_valid + s, L_ctx - b_min) using question as observation window
        3) Feed question_ids[:, -1:] against compressed cache, then greedy-decode answer
    In BOTH modes, even token 0 of the generated answer attends strictly over compressed context!
    """
    device = context_ids.device
    bsz = context_ids.shape[0]
    l_ctx = context_ids.shape[1]
    l_q = question_ids.shape[1]
    assert l_q >= 2, "question_ids must have at least 2 tokens"

    if not query_aware_prefill:
        # Stage 1: Context prefill
        model(input_ids=context_ids, attention_mask=context_mask, cache=cache, use_cache=True)
        # Stage 2: Strict query-agnostic compression of [s, L_ctx - b_min)
        cache.force_flush_context()
        # Stage 3: Question prefill against compressed context cache
        full_prompt_mask = torch.cat([context_mask, question_mask], dim=1)
        out_q = model(
            input_ids=question_ids,
            attention_mask=full_prompt_mask,
            cache=cache,
            use_cache=True,
        )
        next_logits = out_q.logits[:, -1, :]  # predicts answer token 0!
        del out_q
    else:
        # Query-aware ablation: prefill context + question[:-1] so obs_q sees the question
        pre_ids = torch.cat([context_ids, question_ids[:, :-1]], dim=1)
        pre_mask = torch.cat([context_mask, question_mask[:, :-1]], dim=1)
        model(input_ids=pre_ids, attention_mask=pre_mask, cache=cache, use_cache=True)
        # Protect trailing b_min context tokens + the (l_q - 1) question tokens
        cache.force_flush_context(custom_recent_protect=cache.schedule.buffer_size + (l_q - 1))
        full_prompt_mask = torch.cat([context_mask, question_mask], dim=1)
        out_last = model(
            input_ids=question_ids[:, -1:],
            attention_mask=full_prompt_mask,
            cache=cache,
            use_cache=True,
        )
        next_logits = out_last.logits[:, -1, :]
        del out_last

    # Autoregressive greedy decode recording exact telemetry on every answer token
    prompt_ids = torch.cat([context_ids, question_ids], dim=1)
    prompt_len = l_ctx + l_q
    cur_mask = full_prompt_mask

    gen_ids_list, lp_list, ent_list, top1_list = [], [], [], []
    finished = torch.zeros(bsz, dtype=torch.bool, device=device)

    for step in range(max_new_tokens):
        next_tok = next_logits.argmax(dim=-1)  # greedy
        next_tok = torch.where(finished, torch.full_like(next_tok, pad_token_id), next_tok)
        lp, ent, top1 = _step_logits_telemetry(next_logits, next_tok, temperature=1.0)
        gen_ids_list.append(next_tok)
        lp_list.append(lp)
        ent_list.append(ent)
        top1_list.append(top1)

        finished = finished | (next_tok == eos_token_id)
        if bool(finished.all()) or step == max_new_tokens - 1:
            break

        cur_mask = torch.cat([cur_mask, (~finished).to(cur_mask.dtype).unsqueeze(1)], dim=1)
        step_out = model(
            input_ids=next_tok.unsqueeze(1),
            attention_mask=cur_mask,
            cache=cache,
            use_cache=True,
        )
        next_logits = step_out.logits[:, -1, :]
        del step_out

    gen_ids = torch.stack(gen_ids_list, dim=1)
    behavior_logprobs = torch.stack(lp_list, dim=1)
    comp_entropy = torch.stack(ent_list, dim=1)
    comp_top1 = torch.stack(top1_list, dim=1)

    is_eos = gen_ids == eos_token_id
    eos_cumsum = is_eos.long().cumsum(dim=1)
    completion_mask = (eos_cumsum == 0) | ((eos_cumsum == 1) & is_eos)
    gen_lengths = completion_mask.sum(dim=1)

    valid_prompt_lens = full_prompt_mask.sum(dim=1).cpu().tolist()
    valid_total_lens = [int(vp + gl) for vp, gl in zip(valid_prompt_lens, gen_lengths.cpu().tolist())]
    mem_stats = cache.realized_memory_stats(valid_total_lens=valid_total_lens)

    full_ids = torch.cat([prompt_ids, gen_ids], dim=1)
    full_attn_mask = torch.cat([full_prompt_mask, completion_mask.to(full_prompt_mask.dtype)], dim=1)
    return RolloutBatch(
        full_ids=full_ids,
        attention_mask=full_attn_mask,
        prompt_len=prompt_len,
        completion_mask=completion_mask,
        behavior_logprobs=behavior_logprobs,
        comp_entropy=comp_entropy,
        comp_top1=comp_top1,
        gen_lengths=gen_lengths,
        m_eff_per_item=mem_stats["m_eff_per_item"],
    )


@torch.no_grad()
def score_dense_telemetry(
    model: torch.nn.Module,
    batch: RolloutBatch,
    temperature: float = 0.8,
    do_sample: bool = True,
    micro_batch_size: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Micro-batched stock dense forward pass computing (dense_logprobs, dense_entropy, dense_top1).

    Automatically caps micro-batch size for long sequences and slices time steps into chunks of 256
    when computing fp32 log_softmax/entropy so peak VRAM stays < 4 GB even at 3072+ tokens.
    """
    eff_temp = temperature if do_sample else 1.0
    bsz = batch.full_ids.shape[0]
    gen_len = batch.full_ids.shape[1] - batch.prompt_len
    eff_mb = min(micro_batch_size, 2 if gen_len > 1024 else micro_batch_size)
    lp_chunks, ent_chunks, top1_chunks = [], [], []

    for start in range(0, bsz, eff_mb):
        end = min(start + eff_mb, bsz)
        mb_ids = batch.full_ids[start:end]
        mb_mask = batch.attention_mask[start:end]
        mb_gen_ids = mb_ids[:, batch.prompt_len :]

        outputs = model(
            input_ids=mb_ids,
            attention_mask=mb_mask,
            use_cache=False,
            logits_to_keep=gen_len + 1,
        )
        pred_logits = outputs.logits[:, :-1, :]  # [mb, L_gen, V]
        del outputs

        # Chunk along sequence dim so fp32 log_softmax + probs never spike VRAM on 3K+ rollouts
        t_lps, t_ents, t_t1s = [], [], []
        t_step = 256
        for t0 in range(0, gen_len, t_step):
            t1 = min(t0 + t_step, gen_len)
            lp, ent, top1 = _step_logits_telemetry(pred_logits[:, t0:t1, :], mb_gen_ids[:, t0:t1], eff_temp)
            t_lps.append(lp)
            t_ents.append(ent)
            t_t1s.append(top1)
        del pred_logits

        lp_chunks.append(torch.cat(t_lps, dim=1))
        ent_chunks.append(torch.cat(t_ents, dim=1))
        top1_chunks.append(torch.cat(t_t1s, dim=1))

    return torch.cat(lp_chunks, dim=0), torch.cat(ent_chunks, dim=0), torch.cat(top1_chunks, dim=0)


@torch.no_grad()
def run_teacher_forced_audit(
    model: torch.nn.Module,
    trajectories: list[dict],  # each has {"prompt_ids": list[int], "gen_ids": list[int]}
    method_cfg: MethodConfig,
    schedule: ScheduleConfig,
    pad_token_id: int,
    basis: UnifiedBasis | None = None,
    tq_rt: TurboQuantRuntime | None = None,
    batch_size: int = 16,
    temperature: float = 1.0,
) -> dict:
    """Mode 2: Teacher-forced matched-trajectory check on identical dense greedy prefixes.

    Steps a stock dense DynamicCache and a compressed UnifiedKVCache in lockstep token-by-token,
    computing exact full-vocabulary (152K) Forward KL, Reverse KL, JSD, TV, Top-1 flip rate,
    Top-5 overlap, and exact greedy `first_divergence_step` with zero trajectory confounding.
    """
    device = next(model.parameters()).device
    all_fkl, all_rkl, all_jsd, all_tv, all_flip, all_top5 = [], [], [], [], [], []
    first_div_steps = []
    ever_diverged = []
    traj_lens = []

    for start in range(0, len(trajectories), batch_size):
        chunk = trajectories[start : start + batch_size]
        bsz = len(chunk)
        max_p = max(len(x["prompt_ids"]) for x in chunk)
        max_g = max(len(x["gen_ids"]) for x in chunk)
        if max_g == 0:
            continue

        # Left-pad prompts, right-pad gen_ids
        prompt_ids = torch.full((bsz, max_p), pad_token_id, dtype=torch.long, device=device)
        prompt_mask = torch.zeros((bsz, max_p), dtype=torch.long, device=device)
        gen_ids = torch.full((bsz, max_g), pad_token_id, dtype=torch.long, device=device)
        gen_mask = torch.zeros((bsz, max_g), dtype=torch.bool, device=device)
        g_lens = []
        for i, item in enumerate(chunk):
            p_len = len(item["prompt_ids"])
            g_len = len(item["gen_ids"])
            prompt_ids[i, max_p - p_len :] = torch.tensor(item["prompt_ids"], dtype=torch.long, device=device)
            prompt_mask[i, max_p - p_len :] = 1
            gen_ids[i, :g_len] = torch.tensor(item["gen_ids"], dtype=torch.long, device=device)
            gen_mask[i, :g_len] = True
            g_lens.append(g_len)

        # Prefill dense cache (stock SDPA outside compression context)
        dense_cache = DynamicCache(config=model.config)
        out_d = model(input_ids=prompt_ids, attention_mask=prompt_mask, cache=dense_cache, use_cache=True)
        logits_d = out_d.logits[:, -1, :].float() / temperature
        del out_d

        # Prefill compressed cache inside compression mode
        first_div = [g_lens[i] for i in range(bsz)]
        diverged = [False] * bsz
        cur_mask = prompt_mask

        with kvbench_compression_mode(model, method_cfg, schedule, basis=basis, tq_rt=tq_rt) as make_cache:
            comp_cache = make_cache(prompt_mask)
            out_c = model(input_ids=prompt_ids, attention_mask=prompt_mask, cache=comp_cache, use_cache=True)
            logits_c = out_c.logits[:, -1, :].float() / temperature
            del out_c

            for t in range(max_g):
                valid_t = gen_mask[:, t]  # [B] bool
                if bool(valid_t.any()):
                    log_pd = torch.log_softmax(logits_d[valid_t], dim=-1)
                    log_pc = torch.log_softmax(logits_c[valid_t], dim=-1)
                    pd = torch.exp(log_pd)
                    pc = torch.exp(log_pc)

                    fkl = (pd * (log_pd - log_pc)).sum(dim=-1).clamp(min=0.0)
                    rkl = (pc * (log_pc - log_pd)).sum(dim=-1).clamp(min=0.0)
                    m = 0.5 * (pd + pc)
                    log_m = torch.log(m.clamp(min=1e-30))
                    jsd = (0.5 * (pd * (log_pd - log_m)).sum(dim=-1) + 0.5 * (pc * (log_pc - log_m)).sum(dim=-1)).clamp(min=0.0)
                    tv = 0.5 * (pd - pc).abs().sum(dim=-1)

                    top1_d = logits_d.argmax(dim=-1)
                    top1_c = logits_c.argmax(dim=-1)
                    flipped_all = top1_d != top1_c

                    # Top-5 overlap on valid rows
                    t5_d = torch.topk(logits_d[valid_t], k=5, dim=-1).indices  # [n_v, 5]
                    t5_c = torch.topk(logits_c[valid_t], k=5, dim=-1).indices  # [n_v, 5]
                    overlap = (t5_d.unsqueeze(-1) == t5_c.unsqueeze(-2)).any(dim=-1).float().mean(dim=-1)

                    all_fkl.append(fkl.cpu().numpy())
                    all_rkl.append(rkl.cpu().numpy())
                    all_jsd.append(jsd.cpu().numpy())
                    all_tv.append(tv.cpu().numpy())
                    all_flip.append(flipped_all[valid_t].float().cpu().numpy())
                    all_top5.append(overlap.cpu().numpy())

                    for i in range(bsz):
                        if valid_t[i] and not diverged[i] and bool(flipped_all[i]):
                            first_div[i] = t
                            diverged[i] = True

                if t == max_g - 1:
                    break

                # Step both caches forward with the exact dense token gen_ids[:, t:t+1]
                cur_mask = torch.cat([cur_mask, valid_t.to(cur_mask.dtype).unsqueeze(1)], dim=1)
                tok_step = gen_ids[:, t : t + 1]

                out_c = model(input_ids=tok_step, attention_mask=cur_mask, cache=comp_cache, use_cache=True)
                logits_c = out_c.logits[:, -1, :].float() / temperature
                del out_c

                # Step dense cache cleanly outside compression mode via temporary stock SDPA toggle
                # (we switch _ACTIVE_CTX off for 1 call without tearing down hooks)
                from . import attention as attn_mod

                saved_ctx = attn_mod._ACTIVE_CTX
                attn_mod._ACTIVE_CTX = None
                prev_impl = attn_mod.set_attn_impl(model, "sdpa")
                try:
                    out_d = model(input_ids=tok_step, attention_mask=cur_mask, cache=dense_cache, use_cache=True)
                    logits_d = out_d.logits[:, -1, :].float() / temperature
                    del out_d
                finally:
                    attn_mod.set_attn_impl(model, prev_impl)
                    attn_mod._ACTIVE_CTX = saved_ctx

            del comp_cache, dense_cache

        first_div_steps.extend(first_div)
        ever_diverged.extend(diverged)
        traj_lens.extend(g_lens)

    if not all_fkl:
        return {"n_tokens": 0}

    fkl_arr = np.concatenate(all_fkl)
    rkl_arr = np.concatenate(all_rkl)
    jsd_arr = np.concatenate(all_jsd)
    tv_arr = np.concatenate(all_tv)
    flip_arr = np.concatenate(all_flip)
    top5_arr = np.concatenate(all_top5)
    fdiv_arr = np.array(first_div_steps, dtype=np.float64)
    tlen_arr = np.array(traj_lens, dtype=np.float64)

    return {
        "n_trajectories": len(traj_lens),
        "n_tokens": int(fkl_arr.size),
        "exact_forward_kl_mean": float(np.mean(fkl_arr)),
        "exact_forward_kl_p95": float(np.quantile(fkl_arr, 0.95)),
        "exact_forward_kl_p99": float(np.quantile(fkl_arr, 0.99)),
        "exact_reverse_kl_mean": float(np.mean(rkl_arr)),
        "exact_jsd_mean": float(np.mean(jsd_arr)),
        "exact_tv_mean": float(np.mean(tv_arr)),
        "matched_top1_flip_rate": float(np.mean(flip_arr)),
        "matched_top5_overlap": float(np.mean(top5_arr)),
        "ever_diverged_frac": float(np.mean(ever_diverged)),
        "first_div_step_median": float(np.median(fdiv_arr)),
        "first_div_step_mean": float(np.mean(fdiv_arr)),
        "first_div_frac_mean": float(np.mean(fdiv_arr / np.maximum(tlen_arr, 1.0))),
        "first_div_steps": [int(x) for x in first_div_steps],
        "ever_diverged_list": [bool(x) for x in ever_diverged],
    }


@torch.no_grad()
def run_layer_probe(
    model: torch.nn.Module,
    trajectories: list[dict],
    method_cfg: MethodConfig,
    schedule: ScheduleConfig,
    pad_token_id: int,
    basis: UnifiedBasis | None = None,
    tq_rt: TurboQuantRuntime | None = None,
    max_trajectories: int = 16,
) -> dict:
    """Group E: Mechanistic per-layer attention output relative L2 error and attention-weight TV error."""
    from . import attention as attn_mod

    device = next(model.parameters()).device
    num_layers = model.config.num_hidden_layers
    subset = [t for t in trajectories if len(t["gen_ids"]) >= schedule.buffer_size + schedule.flush_stride + 8][
        :max_trajectories
    ]
    if not subset:
        subset = trajectories[:max_trajectories]
    if not subset:
        return {"num_layers": num_layers, "n_probes": 0}

    rel_l2_accum = np.zeros(num_layers, dtype=np.float64)
    tv_accum = np.zeros(num_layers, dtype=np.float64)
    n_probes = 0

    dense_cfg = MethodConfig(name="dense_bf16", family="baseline", method="dense_bf16")

    for item in subset:
        p_ids = torch.tensor([item["prompt_ids"]], dtype=torch.long, device=device)
        g_ids = item["gen_ids"]
        g_len = len(g_ids)
        if g_len < 4:
            continue
        # Probe at up to 3 positions across the rollout (after compression has triggered)
        min_probe = min(g_len - 1, max(1, schedule.buffer_size + schedule.flush_stride - len(item["prompt_ids"]) + 8))
        probe_steps = sorted({min_probe, max(min_probe, int(0.6 * (g_len - 1))), g_len - 1})
        probe_set = set(probe_steps)

        # Replay compressed and dense sequentially on the single trajectory (tiny VRAM!)
        def _collect(cfg_to_run: MethodConfig) -> dict[int, tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]]:
            probe_box = {"record_now": False, "outputs": {}, "weights": {}}
            results = {}
            p_mask = torch.ones_like(p_ids)
            with kvbench_compression_mode(
                model, cfg_to_run, schedule, basis=basis, tq_rt=tq_rt, layer_probe=probe_box
            ) as make_cache:
                cache = make_cache(p_mask)
                model(input_ids=p_ids, attention_mask=p_mask, cache=cache, use_cache=True)
                cur_mask = p_mask
                for t in range(g_len):
                    tok = torch.tensor([[g_ids[t]]], dtype=torch.long, device=device)
                    cur_mask = torch.cat([cur_mask, torch.ones((1, 1), dtype=torch.long, device=device)], dim=1)
                    if t in probe_set:
                        probe_box["outputs"] = {}
                        probe_box["weights"] = {}
                        probe_box["record_now"] = True
                    else:
                        probe_box["record_now"] = False
                    model(input_ids=tok, attention_mask=cur_mask, cache=cache, use_cache=True)
                    if t in probe_set:
                        results[t] = (dict(probe_box["outputs"]), dict(probe_box["weights"]))
                        probe_box["record_now"] = False
            return results

        dense_res = _collect(dense_cfg)
        comp_res = _collect(method_cfg)

        for t in probe_steps:
            d_outs, d_ws = dense_res[t]
            c_outs, c_ws = comp_res[t]
            for l_idx in range(num_layers):
                do = d_outs[l_idx]  # [1, N_q, d_h]
                co = c_outs[l_idx]
                rel_l2 = (co - do).norm() / do.norm().clamp(min=1e-8)
                dw = d_ws[l_idx]  # [1, N_q, S_kv]
                cw = c_ws[l_idx]
                tv = 0.5 * (cw - dw).abs().sum(dim=-1).mean()
                rel_l2_accum[l_idx] += float(rel_l2.item())
                tv_accum[l_idx] += float(tv.item())
            n_probes += 1

    if n_probes == 0:
        return {"num_layers": num_layers, "n_probes": 0}

    return {
        "num_layers": num_layers,
        "n_probes": n_probes,
        "layer_attn_out_rel_l2": (rel_l2_accum / n_probes).tolist(),
        "layer_attn_weight_tv": (tv_accum / n_probes).tolist(),
        "mean_attn_out_rel_l2": float(np.mean(rel_l2_accum / n_probes)),
        "mean_attn_weight_tv": float(np.mean(tv_accum / n_probes)),
    }
