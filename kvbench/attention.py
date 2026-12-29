"""Unified attention runtime for all 4 KV compression families + mechanistic layer probes.

Registers BOTH ALL_ATTENTION_FUNCTIONS and ALL_MASK_ATTENTION_FUNCTIONS (transformers 5.27+ rule!).
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any

import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .cache import UnifiedKVCache
from .calibration import UnifiedBasis, find_rotary_emb
from .config import MethodConfig, ScheduleConfig
from .quant_utils import TurboQuantRuntime, build_turboquant_runtime

_ACTIVE_CTX: dict[str, Any] | None = None


def set_attn_impl(model: torch.nn.Module, impl: str) -> str:
    """Set _attn_implementation across plain HF and PEFT-wrapped model configs."""
    prev = model.config._attn_implementation
    seen = set()
    cur = model
    for _ in range(4):
        if cur is None:
            break
        cfg = getattr(cur, "config", None)
        if cfg is not None and id(cfg) not in seen:
            cfg._attn_implementation = impl
            seen.add(id(cfg))
        if hasattr(cur, "base_model"):
            cur = cur.base_model
        elif hasattr(cur, "model"):
            cur = cur.model
        else:
            break
    return prev


def _combine_eviction_mask(
    attention_mask: torch.Tensor | None,
    alive_mask: torch.Tensor,  # [B, N_kv, S_kv] bool
    num_groups: int,
    q_len: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Merge per-KV-head irreversible eviction mask with causal/padding attention_mask.

    Handles both decode (q_len == 1) and multi-token question prefill (q_len > 1) safely.
    """
    bsz, n_kv, s_kv = alive_mask.shape
    device = alive_mask.device
    neg_inf = torch.finfo(dtype).min

    # Expand per-KV-head boolean mask to [B, N_q, 1, S_kv] additive float mask
    evict_q = alive_mask.repeat_interleave(num_groups, dim=1).unsqueeze(2)  # [B, N_q, 1, S_kv]
    evict_add = torch.zeros((bsz, n_kv * num_groups, 1, s_kv), dtype=dtype, device=device)
    evict_add.masked_fill_(~evict_q, neg_inf)

    if attention_mask is None:
        if q_len == 1:
            return evict_add
        # Build explicit causal mask for multi-token prefill when transformers passed None
        past_len = s_kv - q_len
        q_pos = torch.arange(past_len, s_kv, device=device).unsqueeze(1)
        k_pos = torch.arange(s_kv, device=device).unsqueeze(0)
        causal_block = k_pos > q_pos  # [q_len, s_kv]
        causal_add = torch.zeros((1, 1, q_len, s_kv), dtype=dtype, device=device)
        causal_add.masked_fill_(causal_block.unsqueeze(0).unsqueeze(0), neg_inf)
        return causal_add + evict_add

    # attention_mask may be boolean or float additive [B, 1, q_len, >=s_kv]
    am = attention_mask[:, :, :, :s_kv]
    if am.dtype == torch.bool:
        am_float = torch.zeros(am.shape, dtype=dtype, device=device)
        am_float.masked_fill_(~am, neg_inf)
    else:
        am_float = am.to(dtype)

    # Use minimum so -inf + -inf never overflows to NaN
    return torch.minimum(am_float, evict_add)


def _kvbench_sdpa_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    **kwargs,
):
    """Unified SDPA runtime supporting SWAN rotations, permanent eviction masks, and layer probes."""
    ctx = _ACTIVE_CTX
    if ctx is None:
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)

    layer_idx = module.layer_idx
    method_cfg: MethodConfig = ctx["method_cfg"]
    cache: UnifiedKVCache | None = ctx.get("active_cache")

    # Record post-RoPE queries for H2O / R-KV observation-window scoring
    if cache is not None and method_cfg.uses_eviction:
        cache.record_obs_queries(layer_idx, query)

    # Combine permanent eviction mask if any tokens have been evicted in this layer
    eff_mask = attention_mask
    if cache is not None and method_cfg.uses_eviction:
        alive_mask = cache.get_alive_mask(layer_idx)
        if alive_mask is not None:
            eff_mask = _combine_eviction_mask(
                attention_mask=attention_mask,
                alive_mask=alive_mask,
                num_groups=cache.num_groups,
                q_len=query.shape[-2],
                dtype=query.dtype,
            )

    # Rotate query by P_QK if using SWAN or Post-RoPE SVD
    q_in = query
    if method_cfg.uses_swan_rotation:
        p_qk_q = ctx["runtime_mats"]["p_qk_q"][layer_idx]
        q_in = torch.einsum("bhsd,hde->bhse", query, p_qk_q)

    # Run fused SDPA (or record exact attention weights if mechanistic layer probe is active)
    probe = ctx.get("layer_probe")
    if probe is not None and probe.get("record_now", False):
        # Compute exact attention output & attention weights for Group E mechanistic probe
        bsz, n_q, s_q, d_h = q_in.shape
        n_kv = key.shape[1]
        g = n_q // n_kv
        k_exp = key.repeat_interleave(g, dim=1)
        v_exp = value.repeat_interleave(g, dim=1)
        scale = kwargs.get("scaling", 1.0 / math.sqrt(float(d_h)))
        scores = torch.matmul(q_in.float(), k_exp.float().transpose(-2, -1)) * scale
        if eff_mask is not None:
            m_slice = eff_mask[:, :, :, : scores.shape[-1]]
            if m_slice.dtype == torch.bool:
                scores = scores.masked_fill(~m_slice, float("-inf"))
            else:
                scores = scores + m_slice.float()
        elif s_q > 1:
            past_len = scores.shape[-1] - s_q
            q_pos = torch.arange(past_len, scores.shape[-1], device=scores.device).unsqueeze(1)
            k_pos = torch.arange(scores.shape[-1], device=scores.device).unsqueeze(0)
            scores = scores.masked_fill((k_pos > q_pos)[None, None, :, :], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        out_f = torch.matmul(weights, v_exp.float()).transpose(1, 2).contiguous()  # [B, S_q, N_q, d_h]
        attn_output = out_f.to(query.dtype)
        attn_weights = None

        if method_cfg.uses_swan_rotation:
            p_vo_q = ctx["runtime_mats"]["p_vo_q"][layer_idx]
            attn_output = torch.einsum("bshe,hde->bshd", attn_output, p_vo_q)

        # Save last query position's output and attention distribution
        probe["outputs"][layer_idx] = attn_output[:, -1, :, :].detach().float().cpu()
        probe["weights"][layer_idx] = weights[:, :, -1, :].detach().float().cpu()
        return attn_output, attn_weights

    attn_output, attn_weights = sdpa_attention_forward(
        module, q_in, key, value, eff_mask, **kwargs
    )

    if method_cfg.uses_swan_rotation:
        p_vo_q = ctx["runtime_mats"]["p_vo_q"][layer_idx]
        attn_output = torch.einsum("bshe,hde->bshd", attn_output, p_vo_q)

    return attn_output, attn_weights


ALL_ATTENTION_FUNCTIONS.register("kvbench_sdpa", _kvbench_sdpa_attention)
ALL_MASK_ATTENTION_FUNCTIONS.register("kvbench_sdpa", sdpa_mask)


@contextmanager
def kvbench_compression_mode(
    model: torch.nn.Module,
    method_cfg: MethodConfig,
    schedule: ScheduleConfig,
    basis: UnifiedBasis | None = None,
    tq_rt: TurboQuantRuntime | None = None,
    tq_seed: int = 2026,
    layer_probe: dict[str, Any] | None = None,
):
    """Context manager enabling any KV compression paradigm cleanly without mutating model weights.

    Yields `make_cache(attention_mask)` which builds a fresh left-pad-aware UnifiedKVCache and
    binds it to the active attention runtime. Restores stock dense SDPA on exit.
    """
    global _ACTIVE_CTX
    param = next(model.parameters())
    device, dtype = param.device, param.dtype

    runtime_mats: dict[str, torch.Tensor] = {}
    if method_cfg.needs_basis:
        assert basis is not None, f"Method '{method_cfg.name}' requires calibrated UnifiedBasis"
        runtime_mats = basis.prepare_runtime(device=device, dtype=dtype, method=method_cfg.method)

    if method_cfg.method == "quant_turboquant" and tq_rt is None:
        cfg = model.config
        head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        tq_rt = build_turboquant_runtime(
            num_layers=cfg.num_hidden_layers,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=head_dim,
            device=device,
            seed=tq_seed,
        )

    rotary_ref: dict[str, torch.Tensor] = {}
    rotary_handle = None
    if method_cfg.uses_pre_rope_svd:
        def _rotary_hook(_mod, _inp, output):
            cos, sin = output
            rotary_ref["cos"] = cos
            rotary_ref["sin"] = sin

        rotary_handle = find_rotary_emb(model).register_forward_hook(_rotary_hook)

    prev_impl = set_attn_impl(model, "kvbench_sdpa")
    prev_ctx = _ACTIVE_CTX
    ctx: dict[str, Any] = {
        "method_cfg": method_cfg,
        "schedule": schedule,
        "runtime_mats": runtime_mats,
        "active_cache": None,
        "layer_probe": layer_probe,
    }
    _ACTIVE_CTX = ctx

    def make_cache(attention_mask: torch.Tensor) -> UnifiedKVCache:
        # Locate exact first non-pad token index per sequence (left-padding safe!)
        first_valid = (attention_mask == 1).to(torch.int64).argmax(dim=1)
        cache = UnifiedKVCache(
            method_cfg=method_cfg,
            schedule=schedule,
            model_config=model.config,
            first_valid_idx=first_valid,
            runtime_mats=runtime_mats,
            tq_rt=tq_rt,
            rotary_ref=rotary_ref,
        )
        ctx["active_cache"] = cache
        return cache

    try:
        yield make_cache
    finally:
        if rotary_handle is not None:
            rotary_handle.remove()
        _ACTIVE_CTX = prev_ctx
        set_attn_impl(model, prev_impl)
