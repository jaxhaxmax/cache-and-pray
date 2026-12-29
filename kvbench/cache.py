"""Unified chunked KV-cache implementing all 4 compression paradigms on one exact schedule.

Fairness invariants enforced in code:
  1. Left-padding safe per-sequence sink protection: [first_valid[b], first_valid[b] + s) stays dense bf16.
  2. Identical trailing dense buffer & chunked flush schedule across ALL 4 paradigms:
     b_min = 64, flush_stride C = 32 -> every method compresses the exact same token indices on
     the exact same decode steps (eliminating KIVI group-buffer bias & accelerating R-KV 32x).
  3. Eviction (H2O, R-KV, sliding_window) is strictly irreversible per KV-head via a permanent
     boolean alive_mask applied as -inf additive attention mask (exact match to physical drop).
  4. R-KV implements NeurIPS 2025 pre-softmax observation-window slicing + diagonal/-beta masked
     key cosine redundancy penalty.
  5. Supports `force_flush_context()` for strict query-agnostic prefill compression on W3 (4K Recall).
"""

from __future__ import annotations

import math

import torch
from transformers.cache_utils import DynamicCache

from .calibration import apply_rope_single, un_apply_rope_single
from .config import MethodConfig, ScheduleConfig
from .quant_utils import (
    TurboQuantRuntime,
    fake_quant_fp8_e4m3,
    fake_quant_kivi_k,
    fake_quant_kivi_v,
    fake_quant_turboquant,
)


def magnitude_prune_topk(x: torch.Tensor, k_active: int) -> torch.Tensor:
    """Keep top-k largest-magnitude entries along head_dim (-1), zeroing the rest."""
    head_dim = x.shape[-1]
    if k_active >= head_dim or x.shape[-2] == 0:
        return x
    _, topk_idx = torch.topk(x.abs(), k=k_active, dim=-1, sorted=False)
    pruned = torch.zeros_like(x)
    pruned.scatter_(-1, topk_idx, x.gather(-1, topk_idx))
    return pruned


class UnifiedKVCache(DynamicCache):
    """Drop-in HuggingFace DynamicCache supporting all 4 KV compression families identically."""

    def __init__(
        self,
        method_cfg: MethodConfig,
        schedule: ScheduleConfig,
        model_config,
        first_valid_idx: torch.Tensor,  # [B] int64 index of first non-pad token
        runtime_mats: dict[str, torch.Tensor] | None = None,
        tq_rt: TurboQuantRuntime | None = None,
        rotary_ref: dict[str, torch.Tensor] | None = None,
    ):
        super().__init__(config=model_config)
        self.method_cfg = method_cfg
        self.schedule = schedule
        self.model_config = model_config
        self.first_valid_idx = first_valid_idx.detach().cpu().tolist()
        self._bsz = len(self.first_valid_idx)
        self.num_layers = model_config.num_hidden_layers
        self.num_q_heads = model_config.num_attention_heads
        self.num_kv_heads = model_config.num_key_value_heads
        self.head_dim = getattr(model_config, "head_dim", model_config.hidden_size // self.num_q_heads)
        self.num_groups = self.num_q_heads // self.num_kv_heads

        self.runtime_mats = runtime_mats or {}
        self.tq_rt = tq_rt
        self.rotary_ref = rotary_ref  # shared dict populated by rotary_emb hook

        # Per-layer, per-batch-item frontier up to which history (after sinks/prompt) is compressed
        self._compressed_until: dict[int, list[int]] = {}
        # Per-batch-item protected prefix end index (sinks, or full prompt if protect_prompt=True)
        self._protect_end: list[int] | None = None
        # RoPE cos/sin history for pre-RoPE Palu SVD: [B, S_total, d_h]
        self._cos_hist: torch.Tensor | None = None
        self._sin_hist: torch.Tensor | None = None
        # Eviction state: alive_mask[l] is [B, N_kv, S_total] bool; obs_q[l] is [B, N_q, <=W_obs, d_h]
        self._alive_mask: dict[int, torch.Tensor] = {}
        self._obs_q: dict[int, torch.Tensor] = {}

    def record_obs_queries(self, layer_idx: int, query_states: torch.Tensor) -> None:
        """Store trailing W_obs post-RoPE query states for pre-softmax H2O / R-KV scoring."""
        if not self.method_cfg.uses_eviction or self.method_cfg.method == "sliding_window":
            return
        w_obs = self.schedule.obs_window
        q_new = query_states.detach()
        if q_new.shape[-2] > w_obs:
            q_new = q_new[:, :, -w_obs:, :]
        prev = self._obs_q.get(layer_idx)
        if prev is None:
            self._obs_q[layer_idx] = q_new.contiguous()
        else:
            combined = torch.cat([prev, q_new], dim=-2)
            if combined.shape[-2] > w_obs:
                combined = combined[:, :, -w_obs:, :]
            self._obs_q[layer_idx] = combined.contiguous()

    def get_alive_mask(self, layer_idx: int) -> torch.Tensor | None:
        """Return [B, N_kv, S_kv] boolean alive mask if any token has been evicted in this layer."""
        mask = self._alive_mask.get(layer_idx)
        if mask is None or bool(mask.all()):
            return None
        return mask

    def _init_layer_tracking(self, layer_idx: int, total_len: int, device: torch.device) -> None:
        if self._protect_end is None:
            if self.method_cfg.protect_prompt:
                # Protect the entire prefill prompt (plus any left-padding); only generated tokens compress/evict
                self._protect_end = [total_len] * self._bsz
            else:
                s = self.schedule.sink_tokens
                self._protect_end = [p + s for p in self.first_valid_idx]
        if layer_idx not in self._compressed_until:
            self._compressed_until[layer_idx] = list(self._protect_end)
        if self.method_cfg.uses_eviction:
            new_alive = torch.ones((self._bsz, self.num_kv_heads, total_len), dtype=torch.bool, device=device)
            for b_i, p_i in enumerate(self.first_valid_idx):
                if p_i > 0:
                    new_alive[b_i, :, :p_i] = False
            self._alive_mask[layer_idx] = new_alive

    def _extend_alive_mask(self, layer_idx: int, s_new: int, device: torch.device) -> None:
        if not self.method_cfg.uses_eviction:
            return
        prev = self._alive_mask.get(layer_idx)
        if prev is None:
            self._init_layer_tracking(layer_idx, s_new, device)
        else:
            ext = torch.ones((self._bsz, self.num_kv_heads, s_new), dtype=torch.bool, device=device)
            self._alive_mask[layer_idx] = torch.cat([prev, ext], dim=-1)

    def _append_rotary(self, layer_idx: int, bsz: int, s_new: int) -> None:
        """Append step (cos, sin) once per forward pass (at layer 0) for pre-RoPE Palu SVD."""
        if not self.method_cfg.uses_pre_rope_svd or layer_idx != 0:
            return
        assert self.rotary_ref is not None and "cos" in self.rotary_ref, "rotary_emb hook did not capture (cos, sin)"
        cos = self.rotary_ref["cos"].detach()
        sin = self.rotary_ref["sin"].detach()
        if cos.shape[0] == 1 and bsz > 1:
            cos = cos.expand(bsz, -1, -1).contiguous()
            sin = sin.expand(bsz, -1, -1).contiguous()
        assert cos.shape[1] == s_new, f"RoPE seq mismatch: cos={cos.shape}, s_new={s_new}"
        if self._cos_hist is None:
            self._cos_hist = cos
            self._sin_hist = sin
        else:
            self._cos_hist = torch.cat([self._cos_hist, cos], dim=1)
            self._sin_hist = torch.cat([self._sin_hist, sin], dim=1)

    def _compress_chunk_in_place(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        layer_idx: int,
        b_idx: int,
        c_start: int,
        c_end: int,
    ) -> None:
        """Apply non-eviction compression to k_cache/v_cache[b_idx:b_idx+1, :, c_start:c_end, :]."""
        if c_end <= c_start:
            return
        m = self.method_cfg.method
        k_seg = k_cache[b_idx : b_idx + 1, :, c_start:c_end, :]
        v_seg = v_cache[b_idx : b_idx + 1, :, c_start:c_end, :]

        if m == "quant_fp8":
            k_cache[b_idx : b_idx + 1, :, c_start:c_end, :] = fake_quant_fp8_e4m3(k_seg)
            v_cache[b_idx : b_idx + 1, :, c_start:c_end, :] = fake_quant_fp8_e4m3(v_seg)

        elif m == "quant_kivi":
            k_cache[b_idx : b_idx + 1, :, c_start:c_end, :] = fake_quant_kivi_k(
                k_seg, bits=self.method_cfg.bits, group_size=self.method_cfg.group_size
            )
            v_cache[b_idx : b_idx + 1, :, c_start:c_end, :] = fake_quant_kivi_v(
                v_seg, bits=self.method_cfg.bits, group_size=self.method_cfg.group_size
            )

        elif m == "quant_turboquant":
            assert self.tq_rt is not None
            k_cache[b_idx : b_idx + 1, :, c_start:c_end, :] = fake_quant_turboquant(
                k_seg,
                layer_idx=layer_idx,
                bits=self.method_cfg.bits,
                is_key=True,
                use_qjl=self.method_cfg.use_qjl,
                tq_rt=self.tq_rt,
            )
            v_cache[b_idx : b_idx + 1, :, c_start:c_end, :] = fake_quant_turboquant(
                v_seg,
                layer_idx=layer_idx,
                bits=self.method_cfg.bits,
                is_key=False,
                use_qjl=False,
                tq_rt=self.tq_rt,
            )

        elif m == "lowrank_palu":
            # Pre-RoPE activation-aware G-LRD (cross-KV-head joint SVD)
            d_kv = self.num_kv_heads * self.head_dim
            rank = self.method_cfg.rank_dim(d_kv)
            cos_c = self._cos_hist[b_idx : b_idx + 1, c_start:c_end, :]
            sin_c = self._sin_hist[b_idx : b_idx + 1, c_start:c_end, :]
            u_k = self.runtime_mats["u_k"][layer_idx, :, :rank]  # [D_kv, R]
            u_v = self.runtime_mats["u_v"][layer_idx, :, :rank]  # [D_kv, R]
            orig_dtype = k_seg.dtype

            # Un-apply RoPE in fp32 -> project -> re-apply RoPE (exercised even at rank==d_kv for Step 0!)
            k_pre = un_apply_rope_single(k_seg.float(), cos_c.float(), sin_c.float())
            c_len = c_end - c_start
            kp_flat = k_pre.squeeze(0).permute(1, 0, 2).reshape(c_len, d_kv).to(u_k.dtype)
            kp_hat = (kp_flat @ u_k) @ u_k.T
            kp_hat = kp_hat.reshape(c_len, self.num_kv_heads, self.head_dim).permute(1, 0, 2).unsqueeze(0)
            k_re = apply_rope_single(kp_hat.float(), cos_c.float(), sin_c.float()).to(orig_dtype)
            k_cache[b_idx : b_idx + 1, :, c_start:c_end, :] = k_re

            v_flat = v_seg.squeeze(0).permute(1, 0, 2).reshape(c_len, d_kv).to(u_v.dtype)
            v_hat = (v_flat @ u_v) @ u_v.T
            v_hat = v_hat.reshape(c_len, self.num_kv_heads, self.head_dim).permute(1, 0, 2).unsqueeze(0).to(orig_dtype)
            v_cache[b_idx : b_idx + 1, :, c_start:c_end, :] = v_hat

        elif m == "lowrank_perhead":
            rank = self.method_cfg.rank_dim(self.head_dim)
            cos_c = self._cos_hist[b_idx : b_idx + 1, c_start:c_end, :]
            sin_c = self._sin_hist[b_idx : b_idx + 1, c_start:c_end, :]
            u_k = self.runtime_mats["u_k"][layer_idx, :, :, :rank]  # [N_kv, d_h, r]
            u_v = self.runtime_mats["u_v"][layer_idx, :, :, :rank]  # [N_kv, d_h, r]
            orig_dtype = k_seg.dtype

            k_pre = un_apply_rope_single(k_seg.float(), cos_c.float(), sin_c.float()).to(u_k.dtype)
            k_lat = torch.einsum("bhcd,hdr->bhcr", k_pre, u_k)
            k_hat = torch.einsum("bhcr,hdr->bhcd", k_lat, u_k)
            k_cache[b_idx : b_idx + 1, :, c_start:c_end, :] = apply_rope_single(
                k_hat.float(), cos_c.float(), sin_c.float()
            ).to(orig_dtype)

            v_lat = torch.einsum("bhcd,hdr->bhcr", v_seg.to(u_v.dtype), u_v)
            v_hat = torch.einsum("bhcr,hdr->bhcd", v_lat, u_v).to(orig_dtype)
            v_cache[b_idx : b_idx + 1, :, c_start:c_end, :] = v_hat

        elif m == "lowrank_postrope":
            # Static top-r columns of SWAN rotated space (zero out dims r:)
            rank = self.method_cfg.rank_dim(self.head_dim)
            if rank < self.head_dim:
                k_cache[b_idx : b_idx + 1, :, c_start:c_end, rank:] = 0
                v_cache[b_idx : b_idx + 1, :, c_start:c_end, rank:] = 0

        elif m in ("prune_swan", "prune_unrotated"):
            k_act = self.method_cfg.k_active(self.head_dim)
            if k_act < self.head_dim:
                k_cache[b_idx : b_idx + 1, :, c_start:c_end, :] = magnitude_prune_topk(k_seg, k_act)
                v_cache[b_idx : b_idx + 1, :, c_start:c_end, :] = magnitude_prune_topk(v_seg, k_act)

    def _evict_history_for_item(
        self,
        k_cache: torch.Tensor,
        layer_idx: int,
        b_idx: int,
        c_end: int,
    ) -> None:
        """Irreversibly evict middle history tokens in [sink_end, c_end) down to target keep_ratio.

        Implements:
          - sliding_window: keep 0 middle tokens
          - evict_h2o: exact pre-softmax observation-window importance (lambda=0)
          - evict_rkv / evict_rkv_qaware: exact NeurIPS 2025 R-KV (importance - lambda * key_redundancy)
        """
        sink_end = (
            self._protect_end[b_idx]
            if self._protect_end is not None
            else (self.first_valid_idx[b_idx] + self.schedule.sink_tokens)
        )
        if c_end <= sink_end:
            return
        hist_total = c_end - sink_end
        alive = self._alive_mask[layer_idx]  # [B, N_kv, S_total]

        if self.method_cfg.method == "sliding_window" or self.method_cfg.keep_ratio <= 0.0:
            alive[b_idx, :, sink_end:c_end] = False
            return

        if self.method_cfg.keep_ratio >= 1.0:
            return

        k_keep = max(1, min(hist_total, int(round(self.method_cfg.keep_ratio * hist_total))))
        hist_alive = alive[b_idx, :, sink_end:c_end]  # [N_kv, H]

        # Fast path: if every KV head already has <= k_keep alive tokens, nothing to evict
        if int(hist_alive.sum(dim=-1).max().item()) <= k_keep:
            return

        obs_q = self._obs_q.get(layer_idx)
        assert obs_q is not None, f"Observation queries missing for eviction at layer {layer_idx}"
        # q_b: [N_kv, G, W_obs, d_h]
        q_b = obs_q[b_idx].reshape(self.num_kv_heads, self.num_groups, -1, self.head_dim).float()
        k_h = k_cache[b_idx, :, sink_end:c_end, :].float()  # [N_kv, H, d_h]

        # Pre-softmax attention logits strictly over historical region (exact R-KV fix!)
        # logits: [N_kv, G, W_obs, H]
        scale = 1.0 / math.sqrt(float(self.head_dim))
        logits = torch.einsum("hgwd,hkd->hgwk", q_b, k_h) * scale
        logits = logits.masked_fill(~hist_alive[:, None, None, :], float("-inf"))

        # Softmax over alive history tokens, averaged across G query heads and W_obs steps
        attn_probs = torch.softmax(logits, dim=-1)
        attn_probs = torch.nan_to_num(attn_probs, nan=0.0)
        importance = attn_probs.mean(dim=(1, 2))  # [N_kv, H], sums to ~1 per head

        if self.method_cfg.rkv_lambda > 0.0 and hist_total > 1:
            # R-KV cosine similarity redundancy among alive historical keys
            k_norm = torch.nn.functional.normalize(k_h, p=2, dim=-1, eps=1e-8)  # [N_kv, H, d_h]
            sim = torch.bmm(k_norm, k_norm.transpose(-1, -2))  # [N_kv, H, H]
            # Mask out dead keys, diagonal self-similarity, and recent -beta entries
            alive_2d = hist_alive.unsqueeze(-1) & hist_alive.unsqueeze(-2)  # [N_kv, H, H]
            eye = torch.eye(hist_total, dtype=torch.bool, device=sim.device).unsqueeze(0)
            sim = sim.masked_fill((~alive_2d) | eye, 0.0)
            beta = min(self.method_cfg.rkv_beta, hist_total)
            if beta > 0:
                sim[:, :, -beta:] = 0.0

            # Average similarity to other alive tokens, softmax-normalized onto the same simplex as I
            denom = (hist_alive.sum(dim=-1, keepdim=True) - 1).clamp(min=1).float().unsqueeze(-1)
            raw_red = sim.sum(dim=-1) / denom.squeeze(-1)  # [N_kv, H]
            raw_red = raw_red.masked_fill(~hist_alive, float("-inf"))
            redundancy = torch.softmax(raw_red, dim=-1)
            redundancy = torch.nan_to_num(redundancy, nan=0.0)

            lam = self.method_cfg.rkv_lambda
            score = (1.0 - lam) * importance - lam * redundancy
        else:
            score = importance

        # Permanently dead tokens get -inf so they can never be revived
        score = score.masked_fill(~hist_alive, float("-inf"))

        # Keep exact top-k_keep per KV head
        _, topk_idx = torch.topk(score, k=k_keep, dim=-1, sorted=False)
        new_hist_alive = torch.zeros_like(hist_alive)
        new_hist_alive.scatter_(-1, topk_idx, True)
        # Intersect with previous hist_alive to guarantee strict irreversibility
        alive[b_idx, :, sink_end:c_end] = new_hist_alive & hist_alive

    def _run_flush_step(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        layer_idx: int,
        force_exact_to_buffer: bool = False,
        custom_recent_protect: int | None = None,
    ) -> None:
        """Flush eligible historical chunks for all batch items according to the shared schedule."""
        total_len = k_cache.shape[-2]
        protect_tail = self.schedule.buffer_size if custom_recent_protect is None else custom_recent_protect
        recent_start = total_len - protect_tail
        stride = self.schedule.flush_stride
        frontiers = self._compressed_until[layer_idx]

        for b_i in range(self._bsz):
            c_start = frontiers[b_i]
            eligible = recent_start - c_start
            if eligible <= 0:
                continue
            if force_exact_to_buffer:
                c_end = recent_start
            else:
                if eligible < stride:
                    continue
                n_chunks = eligible // stride
                c_end = c_start + n_chunks * stride

            if self.method_cfg.uses_eviction:
                self._evict_history_for_item(k_cache, layer_idx, b_i, c_end)
            else:
                self._compress_chunk_in_place(k_cache, v_cache, layer_idx, b_i, c_start, c_end)
            frontiers[b_i] = c_end

    def force_flush_context(self, custom_recent_protect: int | None = None) -> None:
        """Compress [first_valid + s, total_len - b_min) immediately across all layers.

        Used on Workload 3 (4K Recall) right after context prefill and BEFORE the question arrives
        for strict query-agnostic prefill compression (or after question prefill for qaware ablation).
        """
        if self.method_cfg.method == "dense_bf16":
            return
        for l_idx, layer in enumerate(self.layers):
            if not getattr(layer, "is_initialized", False) or layer.keys is None:
                continue
            self._run_flush_step(
                layer.keys,
                layer.values,
                l_idx,
                force_exact_to_buffer=True,
                custom_recent_protect=custom_recent_protect,
            )

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, _, s_new, _ = key_states.shape
        self._append_rotary(layer_idx, bsz, s_new)

        # Rotate incoming K, V into SWAN basis if using SWAN or Post-RoPE SVD
        if self.method_cfg.uses_swan_rotation:
            p_qk = self.runtime_mats["p_qk_kv"][layer_idx]
            p_vo = self.runtime_mats["p_vo_kv"][layer_idx]
            key_in = torch.einsum("bhsd,hde->bhse", key_states, p_qk)
            val_in = torch.einsum("bhsd,hde->bhse", value_states, p_vo)
        else:
            key_in = key_states
            val_in = value_states

        k_cache, v_cache = super().update(key_in, val_in, layer_idx, *args, **kwargs)
        total_len = k_cache.shape[-2]

        if layer_idx not in self._compressed_until:
            self._init_layer_tracking(layer_idx, total_len, k_cache.device)
        else:
            self._extend_alive_mask(layer_idx, s_new, k_cache.device)

        # During autoregressive decode (s_new == 1), flush chunks on the exact shared schedule
        if s_new == 1 and self.method_cfg.method != "dense_bf16":
            self._run_flush_step(k_cache, v_cache, layer_idx, force_exact_to_buffer=False)

        return k_cache, v_cache

    def realized_memory_stats(self, valid_total_lens: list[int] | None = None) -> dict[str, float]:
        """Compute exact realized sequence-averaged effective memory ratio M_eff(L) across batch."""
        m_comp = self.method_cfg.m_comp(self.head_dim)
        if not self.layers or not getattr(self.layers[0], "is_initialized", False):
            return {"m_comp": m_comp, "m_eff_mean": 1.0, "compressed_frac": 0.0, "alive_hist_frac": 1.0}

        total_cache_len = self.layers[0].keys.shape[-2]
        frontiers = self._compressed_until.get(0, [p + self.schedule.sink_tokens for p in self.first_valid_idx])

        m_effs = []
        comp_fracs = []
        alive_hist_fracs = []

        for b_i, p_i in enumerate(self.first_valid_idx):
            valid_len = valid_total_lens[b_i] if valid_total_lens is not None else (total_cache_len - p_i)
            valid_len = max(1, valid_len)
            sink_end = (
                self._protect_end[b_i]
                if self._protect_end is not None
                else (p_i + self.schedule.sink_tokens)
            )
            max_comp_end = max(sink_end, p_i + valid_len - self.schedule.buffer_size)
            c_end = min(frontiers[b_i], max_comp_end)
            n_hist_comp = max(0, c_end - sink_end)
            n_uncomp = valid_len - n_hist_comp

            if self.method_cfg.uses_eviction and 0 in self._alive_mask and n_hist_comp > 0:
                alive_hist = self._alive_mask[0][b_i, :, sink_end:c_end].float().mean().item()
                m_eff = (n_uncomp * 1.0 + n_hist_comp * alive_hist) / float(valid_len)
                alive_hist_fracs.append(alive_hist)
            else:
                m_eff = (n_uncomp * 1.0 + n_hist_comp * m_comp) / float(valid_len)
                alive_hist_fracs.append(1.0)

            m_effs.append(m_eff)
            comp_fracs.append(n_hist_comp / float(valid_len))

        return {
            "m_comp": float(m_comp),
            "m_eff_mean": float(sum(m_effs) / len(m_effs)),
            "compressed_frac": float(sum(comp_fracs) / len(comp_fracs)),
            "alive_hist_frac": float(sum(alive_hist_fracs) / len(alive_hist_fracs)),
            "m_eff_per_item": m_effs,
        }
