"""Exact algorithmic quantization primitives: FP8 E4M3, KIVI, and TurboQuant (ICLR 2026)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


# ---------------------------------------------------------------------------
# 1. FP8 E4M3 (Production vLLM / SGLang baseline)
# ---------------------------------------------------------------------------


def fake_quant_fp8_e4m3(x: torch.Tensor) -> torch.Tensor:
    """Dynamic per-(batch, kv_head) chunk absmax FP8 E4M3 quantization.

    Input shape: [B, N_kv, C, d_h] (or [1, N_kv, C, d_h] for a single sequence chunk).
    Scale overhead is 1 fp16 scalar per (head, C*d_h) chunk (< 0.004 bits/elem).
    """
    orig_dtype = x.dtype
    xf = x.float()
    amax = xf.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
    scale = (amax / 448.0).to(torch.float16).float().clamp(min=1e-12)
    q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * scale).to(orig_dtype)


# ---------------------------------------------------------------------------
# 2. KIVI (ICML 2024): Per-Channel K (along seq groups of G) + Per-Token V (along dim groups of G)
# ---------------------------------------------------------------------------


def fake_quant_kivi_k(k_chunk: torch.Tensor, bits: int, group_size: int = 32) -> torch.Tensor:
    """Asymmetric per-channel Key quantization along sequence dim (-2) in groups of `group_size`.

    Input: [..., seq_len, head_dim]. Processes full groups of `group_size` tokens along dim -2,
    plus any trailing partial group (e.g., on forced context flush).
    """
    if bits >= 16:
        return k_chunk
    orig_dtype = k_chunk.dtype
    seq_len = k_chunk.shape[-2]
    if seq_len == 0:
        return k_chunk

    qmax = float((1 << bits) - 1)
    xf = k_chunk.float()
    out_parts = []
    for start in range(0, seq_len, group_size):
        grp = xf[..., start : start + group_size, :]  # [..., g, d_h]
        g_min = grp.amin(dim=-2, keepdim=True).to(torch.float16).float()
        g_max = grp.amax(dim=-2, keepdim=True).to(torch.float16).float()
        scale = ((g_max - g_min) / qmax).to(torch.float16).float()
        safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        q = torch.round((grp - g_min) / safe_scale).clamp(0.0, qmax)
        deq = torch.where(scale > 0, q * scale + g_min, g_min)
        out_parts.append(deq)
    return torch.cat(out_parts, dim=-2).to(orig_dtype)


def fake_quant_kivi_v(v_chunk: torch.Tensor, bits: int, group_size: int = 32) -> torch.Tensor:
    """Asymmetric per-token Value quantization along head dim (-1) in groups of `group_size`.

    Input: [..., seq_len, head_dim]. Requires head_dim % group_size == 0.
    """
    if bits >= 16:
        return v_chunk
    orig_dtype = v_chunk.dtype
    head_dim = v_chunk.shape[-1]
    if v_chunk.shape[-2] == 0:
        return v_chunk
    assert head_dim % group_size == 0, f"head_dim={head_dim} must be divisible by group_size={group_size}"

    qmax = float((1 << bits) - 1)
    xf = v_chunk.float()
    n_groups = head_dim // group_size
    grp = xf.reshape(*xf.shape[:-1], n_groups, group_size)  # [..., seq_len, n_groups, G]
    g_min = grp.amin(dim=-1, keepdim=True).to(torch.float16).float()
    g_max = grp.amax(dim=-1, keepdim=True).to(torch.float16).float()
    scale = ((g_max - g_min) / qmax).to(torch.float16).float()
    safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.round((grp - g_min) / safe_scale).clamp(0.0, qmax)
    deq = torch.where(scale > 0, q * scale + g_min, g_min)
    return deq.reshape_as(xf).to(orig_dtype)


# ---------------------------------------------------------------------------
# 3. TurboQuant (Google Research, arXiv:2504.19874, ICLR 2026)
#    Random orthogonal rotation Pi + exact Beta(d) Lloyd-Max + 1-bit QJL on K
# ---------------------------------------------------------------------------

_LLOYD_MAX_CACHE: dict[tuple[int, int], np.ndarray] = {}


def compute_beta_lloyd_max_centroids(head_dim: int, bits: int, n_grid: int = 40001, n_iter: int = 300) -> np.ndarray:
    """Compute exact 1D Lloyd-Max scalar codebook for coordinate of a uniform unit vector on S^{d-1}.

    Marginal density: f(u) proportional to (1 - u^2)^((d - 3) / 2) on [-1, 1].
    Cached per (head_dim, bits). For b=1 and large d, converges to +-sqrt(2 / (pi * d)).
    """
    key = (head_dim, bits)
    if key in _LLOYD_MAX_CACHE:
        return _LLOYD_MAX_CACHE[key]

    k_levels = 1 << bits
    # Grid covers essentially 100% of Beta mass (beyond +-8/sqrt(d), density < 1e-14)
    bound = min(0.999999, 9.0 / math.sqrt(float(head_dim)))
    u = np.linspace(-bound, bound, n_grid, dtype=np.float64)
    log_p = 0.5 * (head_dim - 3.0) * np.log1p(-(u * u))
    log_p -= log_p.max()
    w = np.exp(log_p)
    w /= w.sum()

    # Initialize centroids at symmetric quantiles of the CDF
    cdf = np.cumsum(w)
    quantiles = (np.arange(k_levels, dtype=np.float64) + 0.5) / k_levels
    centroids = np.interp(quantiles, cdf, u)

    for _ in range(n_iter):
        # Midpoints partition u into k_levels intervals
        mids = 0.5 * (centroids[:-1] + centroids[1:])
        idx = np.searchsorted(mids, u)
        new_c = np.empty_like(centroids)
        for j in range(k_levels):
            mask = idx == j
            wj = w[mask].sum()
            if wj > 0.0:
                new_c[j] = (u[mask] * w[mask]).sum() / wj
            else:
                new_c[j] = centroids[j]
        # Enforce exact symmetry around 0
        new_c = 0.5 * (new_c - new_c[::-1])
        if np.max(np.abs(new_c - centroids)) < 1e-13:
            centroids = new_c
            break
        centroids = new_c

    _LLOYD_MAX_CACHE[key] = centroids.astype(np.float32)
    return _LLOYD_MAX_CACHE[key]


@dataclass
class TurboQuantRuntime:
    """Data-oblivious per-(layer, kv_head) random orthogonal rotations & QJL projections."""

    pi_k: torch.Tensor  # [L, N_kv, d_h, d_h] float32 orthogonal
    pi_v: torch.Tensor  # [L, N_kv, d_h, d_h] float32 orthogonal
    qjl_s: torch.Tensor  # [L, N_kv, d_h, d_h] float32 standard normal N(0, 1)
    codebooks: dict[int, torch.Tensor]  # bits -> [2^bits] sorted float32 centroids
    midpoints: dict[int, torch.Tensor]  # bits -> [2^bits - 1] sorted float32 decision boundaries
    head_dim: int


def _sample_haar_orthogonal(shape_prefix: tuple[int, ...], d: int, gen: torch.Generator) -> torch.Tensor:
    """Sample exact Haar-uniform orthogonal matrices [..., d, d] in float32 via QR with sign fix."""
    g = torch.randn(*shape_prefix, d, d, generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(g)
    diag = torch.diagonal(r, dim1=-2, dim2=-1)
    signs = torch.where(diag >= 0, 1.0, -1.0)
    q = q * signs.unsqueeze(-2)
    return q.to(torch.float32)


def build_turboquant_runtime(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    device: torch.device,
    seed: int = 2026,
) -> TurboQuantRuntime:
    """Build deterministic, data-oblivious TurboQuant projection matrices and Lloyd-Max codebooks."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    pi_k = _sample_haar_orthogonal((num_layers, num_kv_heads), head_dim, gen).to(device).contiguous()
    pi_v = _sample_haar_orthogonal((num_layers, num_kv_heads), head_dim, gen).to(device).contiguous()
    qjl_s = torch.randn(num_layers, num_kv_heads, head_dim, head_dim, generator=gen, dtype=torch.float32).to(device).contiguous()

    codebooks: dict[int, torch.Tensor] = {}
    midpoints: dict[int, torch.Tensor] = {}
    for b in (1, 2, 3, 4):
        c_np = compute_beta_lloyd_max_centroids(head_dim, b)
        c_t = torch.from_numpy(c_np).to(device)
        codebooks[b] = c_t
        midpoints[b] = (0.5 * (c_t[:-1] + c_t[1:])).contiguous()

    return TurboQuantRuntime(
        pi_k=pi_k,
        pi_v=pi_v,
        qjl_s=qjl_s,
        codebooks=codebooks,
        midpoints=midpoints,
        head_dim=head_dim,
    )


def fake_quant_turboquant(
    x_chunk: torch.Tensor,
    layer_idx: int,
    bits: int,
    is_key: bool,
    use_qjl: bool,
    tq_rt: TurboQuantRuntime,
) -> torch.Tensor:
    """Apply exact TurboQuant (arXiv:2504.19874) to a K or V chunk [..., N_kv, C, d_h].

    - Values (or Keys with use_qjl=False): b-bit rotated Beta Lloyd-Max MSE quantizer.
    - Keys with use_qjl=True: (b-1)-bit rotated Lloyd-Max MSE + 1-bit QJL unbiased inner-product residual.
    """
    if bits >= 16 or x_chunk.shape[-2] == 0:
        return x_chunk

    orig_dtype = x_chunk.dtype
    xf = x_chunk.float()
    d_h = tq_rt.head_dim
    pi = tq_rt.pi_k[layer_idx] if is_key else tq_rt.pi_v[layer_idx]  # [N_kv, d_h, d_h]

    # Factor out L2 norm (stored in fp16)
    norm_exact = xf.norm(dim=-1, keepdim=True)
    is_zero = norm_exact < 1e-12
    safe_norm = torch.where(is_zero, torch.ones_like(norm_exact), norm_exact)
    norm_fp16 = norm_exact.to(torch.float16).float()
    x_unit = xf / safe_norm

    # Stage 1: Random orthogonal rotation + exact Beta Lloyd-Max scalar quantization
    mse_bits = (bits - 1) if (is_key and use_qjl) else bits
    assert mse_bits in tq_rt.codebooks, f"Unsupported TurboQuant mse_bits={mse_bits} (bits={bits}, use_qjl={use_qjl})"
    y = torch.einsum("...hcd,hde->...hce", x_unit, pi)
    idx = torch.bucketize(y, tq_rt.midpoints[mse_bits])
    y_q = tq_rt.codebooks[mse_bits][idx]
    x_mse = norm_fp16 * torch.einsum("...hce,hde->...hcd", y_q, pi)
    x_mse = torch.where(is_zero, torch.zeros_like(x_mse), x_mse)

    # Stage 2: 1-bit QJL residual sketch for unbiased inner products on Keys
    if is_key and use_qjl:
        s_mat = tq_rt.qjl_s[layer_idx]  # [N_kv, d_h, d_h]
        resid = xf - x_mse
        gamma = resid.norm(dim=-1, keepdim=True).to(torch.float16).float()
        # z = sign(S @ resid) in {-1, +1}
        proj = torch.einsum("...hcd,hmd->...hcm", resid, s_mat)
        z = torch.where(proj >= 0.0, 1.0, -1.0)
        # Unbiased estimator: (sqrt(pi/2) / d) * ||r||_2 * S^T z
        c_qjl = math.sqrt(math.pi / 2.0) / float(d_h)
        qjl_corr = (gamma * c_qjl) * torch.einsum("...hcm,hmd->...hcd", z, s_mat)
        x_out = x_mse + qjl_corr
    else:
        x_out = x_mse

    return x_out.to(orig_dtype)
