"""Unified streaming float64 calibration for SWAN (post-RoPE) and Palu (pre-RoPE G-LRD & per-head SVD)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Exact HuggingFace rotate_half used in Qwen2/Qwen3 RoPE."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to a single tensor x [B, H, S, d_h] given cos, sin [B, S, d_h] (or [B, 1, S, d_h])."""
    if cos.ndim == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    return (x * cos) + (rotate_half(x) * sin)


def un_apply_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Exact inverse of RoPE: rotate by -theta via (cos, -sin). Exact to machine precision."""
    return apply_rope_single(x, cos, -sin)


def find_decoder_layers(model: torch.nn.Module) -> list[torch.nn.Module]:
    """Locate transformer decoder layers across plain HF and PEFT-wrapped causal LMs."""
    cur = model
    for attr in ("base_model", "model"):
        if hasattr(cur, attr):
            nxt = getattr(cur, attr)
            if hasattr(nxt, "model") and hasattr(nxt.model, "layers"):
                return list(nxt.model.layers)
            if hasattr(nxt, "layers"):
                return list(nxt.layers)
            cur = nxt
    if hasattr(cur, "layers"):
        return list(cur.layers)
    raise ValueError(f"Could not locate decoder layers on {type(model).__name__}")


def find_rotary_emb(model: torch.nn.Module) -> torch.nn.Module:
    """Locate shared rotary_emb module on Qwen2/Qwen3/Llama causal LMs."""
    cur = model
    for attr in ("base_model", "model"):
        if hasattr(cur, attr):
            nxt = getattr(cur, attr)
            if hasattr(nxt, "model") and hasattr(nxt.model, "rotary_emb"):
                return nxt.model.rotary_emb
            if hasattr(nxt, "rotary_emb"):
                return nxt.rotary_emb
            cur = nxt
    if hasattr(cur, "rotary_emb"):
        return cur.rotary_emb
    raise ValueError(f"Could not locate rotary_emb on {type(model).__name__}")


def _set_attn_impl_all(model: torch.nn.Module, impl: str) -> str:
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


@dataclass
class UnifiedBasis:
    """Offline orthogonal bases calibrated on ONE shared calibration set (float64 Gram -> eigh).

    - `swan_p_qk`, `swan_p_vo`: [L, N_kv, d_h, d_h] — exact SWAN post-RoPE SVD bases (arXiv:2511.18936)
    - `palu_glrd_k`, `palu_glrd_v`: [L, D_kv, D_kv] — exact Palu pre-RoPE activation-aware G-LRD SVD
    - `palu_head_k`, `palu_head_v`: [L, N_kv, d_h, d_h] — pre-RoPE activation-aware per-KV-head SVD
    Columns of every matrix are ordered by descending singular value.
    """

    swan_p_qk: torch.Tensor
    swan_p_vo: torch.Tensor
    palu_glrd_k: torch.Tensor
    palu_glrd_v: torch.Tensor
    palu_head_k: torch.Tensor
    palu_head_v: torch.Tensor
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    model_name: str = ""
    cal_source: str = "in_domain"
    calibration_tokens: int = 0

    @property
    def num_layers(self) -> int:
        return self.swan_p_qk.shape[0]

    @property
    def num_key_value_groups(self) -> int:
        return self.num_q_heads // self.num_kv_heads

    def orthogonality_errors(self) -> dict[str, float]:
        """Verify ||U^T U - I||_inf in float64 across all calibrated bases."""
        eye_h = torch.eye(self.head_dim, dtype=torch.float64)
        eye_g = torch.eye(self.num_kv_heads * self.head_dim, dtype=torch.float64)

        def _err(mat: torch.Tensor, eye: torch.Tensor) -> float:
            m64 = mat.to(torch.float64)
            return (torch.matmul(m64.transpose(-1, -2), m64) - eye).abs().max().item()

        return {
            "swan_p_qk": _err(self.swan_p_qk, eye_h),
            "swan_p_vo": _err(self.swan_p_vo, eye_h),
            "palu_glrd_k": _err(self.palu_glrd_k, eye_g),
            "palu_glrd_v": _err(self.palu_glrd_v, eye_g),
            "palu_head_k": _err(self.palu_head_k, eye_h),
            "palu_head_v": _err(self.palu_head_v, eye_h),
        }

    def prepare_runtime(self, device: torch.device, dtype: torch.dtype, method: str) -> dict[str, torch.Tensor]:
        """Transfer only the matrices required for `method` onto target device/dtype."""
        g = self.num_key_value_groups
        if method in ("prune_swan", "lowrank_postrope"):
            p_qk_kv = self.swan_p_qk.to(device=device, dtype=dtype).contiguous()
            p_vo_kv = self.swan_p_vo.to(device=device, dtype=dtype).contiguous()
            return {
                "p_qk_kv": p_qk_kv,
                "p_vo_kv": p_vo_kv,
                "p_qk_q": p_qk_kv.repeat_interleave(g, dim=1).contiguous(),
                "p_vo_q": p_vo_kv.repeat_interleave(g, dim=1).contiguous(),
            }
        if method == "lowrank_palu":
            return {
                "u_k": self.palu_glrd_k.to(device=device, dtype=dtype).contiguous(),
                "u_v": self.palu_glrd_v.to(device=device, dtype=dtype).contiguous(),
            }
        if method == "lowrank_perhead":
            return {
                "u_k": self.palu_head_k.to(device=device, dtype=dtype).contiguous(),
                "u_v": self.palu_head_v.to(device=device, dtype=dtype).contiguous(),
            }
        return {}

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "swan_p_qk": self.swan_p_qk.cpu(),
                "swan_p_vo": self.swan_p_vo.cpu(),
                "palu_glrd_k": self.palu_glrd_k.cpu(),
                "palu_glrd_v": self.palu_glrd_v.cpu(),
                "palu_head_k": self.palu_head_k.cpu(),
                "palu_head_v": self.palu_head_v.cpu(),
                "num_q_heads": self.num_q_heads,
                "num_kv_heads": self.num_kv_heads,
                "head_dim": self.head_dim,
                "model_name": self.model_name,
                "cal_source": self.cal_source,
                "calibration_tokens": self.calibration_tokens,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "UnifiedBasis":
        data = torch.load(path, map_location="cpu", weights_only=True)
        return cls(**data)


_CAL_STATE: dict[str, object] = {}


def _unified_calibrate_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    **kwargs,
):
    """Transparent attention hook accumulating SWAN + Palu (pre-RoPE) float64 Gram matrices."""
    st = _CAL_STATE
    if st.get("active", False):
        l_idx = module.layer_idx
        valid_mask: torch.Tensor = st["valid_mask"]  # [B, S] bool
        cos: torch.Tensor = st["cos"]  # [B, S, d_h]
        sin: torch.Tensor = st["sin"]  # [B, S, d_h]
        n_kv: int = st["num_kv_heads"]
        g: int = st["num_groups"]
        d_h: int = st["head_dim"]

        bsz, _, seq_len, _ = key.shape
        mask_flat = valid_mask.reshape(-1)  # [B * S]

        # 1. Exact pre-RoPE keys via inverse rotation (post-k_norm on Qwen3!)
        if cos.shape[0] == 1 and bsz > 1:
            cos_b = cos.expand(bsz, -1, -1)
            sin_b = sin.expand(bsz, -1, -1)
        else:
            cos_b, sin_b = cos, sin
        k_pre = un_apply_rope_single(key.float(), cos_b.float(), sin_b.float())

        # Flatten valid non-pad tokens: [N_tok, N_kv, d_h]
        k_post_flat = key.permute(0, 2, 1, 3).reshape(bsz * seq_len, n_kv, d_h)[mask_flat].to(torch.float64)
        k_pre_flat = k_pre.permute(0, 2, 1, 3).reshape(bsz * seq_len, n_kv, d_h)[mask_flat].to(torch.float64)
        v_flat = value.permute(0, 2, 1, 3).reshape(bsz * seq_len, n_kv, d_h)[mask_flat].to(torch.float64)
        q_flat = (
            query.reshape(bsz, n_kv, g, seq_len, d_h)
            .permute(0, 3, 2, 1, 4)
            .reshape(bsz * seq_len, g, n_kv, d_h)[mask_flat]
            .reshape(-1, n_kv, d_h)
            .to(torch.float64)
        )

        # SWAN post-RoPE Gram matrices: [N_kv, d_h, d_h]
        st["c_swan_qk"][l_idx] += (
            torch.einsum("nhd,nhe->hde", q_flat, q_flat) + torch.einsum("nhd,nhe->hde", k_post_flat, k_post_flat)
        ).cpu()
        st["c_swan_vo"][l_idx] += torch.einsum("nhd,nhe->hde", v_flat, v_flat).cpu()

        # Palu pre-RoPE G-LRD (cross-KV-head joint) Gram matrices: [D_kv, D_kv]
        d_kv = n_kv * d_h
        kp_joint = k_pre_flat.reshape(-1, d_kv)
        v_joint = v_flat.reshape(-1, d_kv)
        st["c_palu_k"][l_idx] += (kp_joint.T @ kp_joint).cpu()
        st["c_palu_v"][l_idx] += (v_joint.T @ v_joint).cpu()

        if l_idx == 0:
            st["tokens"] += int(mask_flat.sum().item())

    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


ALL_ATTENTION_FUNCTIONS.register("kvbench_calibrate", _unified_calibrate_attention)
ALL_MASK_ATTENTION_FUNCTIONS.register("kvbench_calibrate", sdpa_mask)


@torch.no_grad()
def calibrate_all_bases(
    model: torch.nn.Module,
    tokenizer,
    texts: list[str],
    max_length: int = 1024,
    batch_size: int = 2,
    model_name: str = "",
    cal_source: str = "in_domain",
) -> UnifiedBasis:
    """Single-pass streaming float64 calibration producing both SWAN and Palu bases identically."""
    cfg = model.config
    num_layers = cfg.num_hidden_layers
    num_q_heads = cfg.num_attention_heads
    num_kv_heads = cfg.num_key_value_heads
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // num_q_heads)
    num_groups = num_q_heads // num_kv_heads
    d_kv = num_kv_heads * head_dim

    c_swan_qk = [torch.zeros((num_kv_heads, head_dim, head_dim), dtype=torch.float64) for _ in range(num_layers)]
    c_swan_vo = [torch.zeros((num_kv_heads, head_dim, head_dim), dtype=torch.float64) for _ in range(num_layers)]
    c_palu_k = [torch.zeros((d_kv, d_kv), dtype=torch.float64) for _ in range(num_layers)]
    c_palu_v = [torch.zeros((d_kv, d_kv), dtype=torch.float64) for _ in range(num_layers)]

    was_training = model.training
    model.eval()
    prev_impl = _set_attn_impl_all(model, "kvbench_calibrate")
    device = next(model.parameters()).device

    def _rotary_hook(_mod, _inp, output):
        cos, sin = output
        _CAL_STATE["cos"] = cos
        _CAL_STATE["sin"] = sin

    rotary_handle = find_rotary_emb(model).register_forward_hook(_rotary_hook)

    _CAL_STATE.clear()
    _CAL_STATE.update(
        {
            "active": True,
            "c_swan_qk": c_swan_qk,
            "c_swan_vo": c_swan_vo,
            "c_palu_k": c_palu_k,
            "c_palu_v": c_palu_v,
            "num_kv_heads": num_kv_heads,
            "num_groups": num_groups,
            "head_dim": head_dim,
            "tokens": 0,
        }
    )

    try:
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            enc = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            _CAL_STATE["valid_mask"] = attention_mask.bool()
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        rotary_handle.remove()
        _CAL_STATE["active"] = False
        _set_attn_impl_all(model, prev_impl)
        if was_training:
            model.train()

    # Add W_{O,grouped}^T contribution to SWAN C_VO (SWAN Sec. 4.1.1 & 4.1.2)
    layers = find_decoder_layers(model)
    for l_idx, layer in enumerate(layers):
        w_o = layer.self_attn.o_proj.weight.detach().to(torch.float64).cpu()  # [d_model, N_q * d_h]
        d_model = w_o.shape[0]
        w_o_rows = (
            w_o.reshape(d_model, num_kv_heads, num_groups, head_dim)
            .permute(1, 2, 0, 3)
            .reshape(num_kv_heads, num_groups * d_model, head_dim)
        )
        c_swan_vo[l_idx] += torch.einsum("hnd,hne->hde", w_o_rows, w_o_rows)

    # Eigendecompose symmetric PSD Gram matrices -> exact right singular vectors sorted descending
    swan_qk_list, swan_vo_list = [], []
    palu_glrd_k_list, palu_glrd_v_list = [], []
    palu_head_k_list, palu_head_v_list = [], []

    for l_idx in range(num_layers):
        _, e_sqk = torch.linalg.eigh(c_swan_qk[l_idx])
        _, e_svo = torch.linalg.eigh(c_swan_vo[l_idx])
        swan_qk_list.append(e_sqk.flip(-1).to(torch.float32))
        swan_vo_list.append(e_svo.flip(-1).to(torch.float32))

        _, e_pk = torch.linalg.eigh(c_palu_k[l_idx])
        _, e_pv = torch.linalg.eigh(c_palu_v[l_idx])
        palu_glrd_k_list.append(e_pk.flip(-1).to(torch.float32))
        palu_glrd_v_list.append(e_pv.flip(-1).to(torch.float32))

        # Per-KV-head diagonal blocks of c_palu_k / c_palu_v
        hk_blocks = torch.stack(
            [c_palu_k[l_idx][h * head_dim : (h + 1) * head_dim, h * head_dim : (h + 1) * head_dim] for h in range(num_kv_heads)],
            dim=0,
        )
        hv_blocks = torch.stack(
            [c_palu_v[l_idx][h * head_dim : (h + 1) * head_dim, h * head_dim : (h + 1) * head_dim] for h in range(num_kv_heads)],
            dim=0,
        )
        _, e_hk = torch.linalg.eigh(hk_blocks)
        _, e_hv = torch.linalg.eigh(hv_blocks)
        palu_head_k_list.append(e_hk.flip(-1).to(torch.float32))
        palu_head_v_list.append(e_hv.flip(-1).to(torch.float32))

    return UnifiedBasis(
        swan_p_qk=torch.stack(swan_qk_list, dim=0),
        swan_p_vo=torch.stack(swan_vo_list, dim=0),
        palu_glrd_k=torch.stack(palu_glrd_k_list, dim=0),
        palu_glrd_v=torch.stack(palu_glrd_v_list, dim=0),
        palu_head_k=torch.stack(palu_head_k_list, dim=0),
        palu_head_v=torch.stack(palu_head_v_list, dim=0),
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        model_name=model_name or getattr(cfg, "_name_or_path", ""),
        cal_source=cal_source,
        calibration_tokens=int(_CAL_STATE["tokens"]),
    )
