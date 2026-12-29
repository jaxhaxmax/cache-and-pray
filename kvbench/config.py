"""Method specifications, shared chunked schedule, and honest byte accounting."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ScheduleConfig:
    """Identical uncompressed anchor & flush schedule shared across ALL 4 paradigms.

    - `sink_tokens` (s=4): first s non-pad tokens per sequence stay dense bf16.
    - `buffer_size` (b_min=64): minimum trailing dense bf16 window.
    - `flush_stride` (C=32): chunk size flushed whenever uncompressed recent hits b_min + C.
      Aligns KIVI per-channel key groups (G=32), chunked R-KV/H2O eviction, Palu, and SWAN
      onto the exact same uncompressed token counts on every single decode step.
    """

    sink_tokens: int = 4
    buffer_size: int = 64
    flush_stride: int = 32
    obs_window: int = 32


@dataclass(frozen=True)
class MethodConfig:
    """Configuration for one KV-cache compression point."""

    name: str
    family: str  # baseline | eviction | quantization | low_rank | coord_pruning
    method: str  # dense_bf16 | sliding_window | evict_h2o | evict_rkv | evict_rkv_qaware |
    #              quant_fp8 | quant_kivi | quant_turboquant |
    #              lowrank_palu | lowrank_perhead | lowrank_postrope |
    #              prune_swan | prune_unrotated
    is_core: bool = True
    # Eviction / Low-Rank / Pruning ratio parameter
    keep_ratio: float = 1.0
    # Eviction specific (R-KV)
    rkv_lambda: float = 0.0
    rkv_beta: int = 8
    query_aware_prefill: bool = False
    protect_prompt: bool = False
    # Quantization specific
    bits: int = 16
    group_size: int = 32
    use_qjl: bool = True
    # Calibration tag ("in_domain" or "ood_wikitext")
    cal_source: str = "in_domain"

    @property
    def needs_basis(self) -> bool:
        return self.method in ("lowrank_palu", "lowrank_perhead", "lowrank_postrope", "prune_swan")

    @property
    def uses_swan_rotation(self) -> bool:
        return self.method in ("prune_swan", "lowrank_postrope")

    @property
    def uses_eviction(self) -> bool:
        return self.method in ("sliding_window", "evict_h2o", "evict_rkv", "evict_rkv_qaware")

    @property
    def uses_pre_rope_svd(self) -> bool:
        return self.method in ("lowrank_palu", "lowrank_perhead")

    def k_active(self, head_dim: int) -> int:
        if self.keep_ratio >= 1.0:
            return head_dim
        return max(1, min(head_dim, int(round(self.keep_ratio * head_dim))))

    def rank_dim(self, full_dim: int) -> int:
        if self.keep_ratio >= 1.0:
            return full_dim
        return max(1, min(full_dim, int(round(self.keep_ratio * full_dim))))

    def m_comp(self, head_dim: int = 128) -> float:
        """Asymptotic per-compressed-token KV byte ratio vs dense bf16 (16 bits/elem).

        Includes every per-group scale/zero-point, L2 norm, QJL sign bit, and 1-bit sparse bitmap.
        """
        if self.method == "dense_bf16":
            return 1.0
        if self.method == "sliding_window":
            return 0.0
        if self.method in ("evict_h2o", "evict_rkv", "evict_rkv_qaware"):
            return float(self.keep_ratio)
        if self.method == "quant_fp8":
            return 0.5
        if self.method == "quant_kivi":
            if self.bits >= 16:
                return 1.0
            # fp16 scale + fp16 zero = 32 bits per group_size elements
            meta_bits = 32.0 / float(self.group_size)
            return (float(self.bits) + meta_bits) / 16.0
        if self.method == "quant_turboquant":
            if self.bits >= 16:
                return 1.0
            # V: q bits MSE + 1 fp16 norm per head_dim
            v_bits = float(self.bits) + 16.0 / float(head_dim)
            # K: (q-1) bits MSE + 1 bit QJL + 2 fp16 norms if use_qjl, else same as V
            k_bits = float(self.bits) + (32.0 if self.use_qjl else 16.0) / float(head_dim)
            return 0.5 * (k_bits + v_bits) / 16.0
        if self.method in ("lowrank_palu", "lowrank_perhead", "lowrank_postrope"):
            return float(self.keep_ratio)
        if self.method in ("prune_swan", "prune_unrotated"):
            k = self.k_active(head_dim)
            if k >= head_dim:
                return 1.0
            # Tightest lossless sparse format: k bf16 values (2k bytes) + 1-bit bitmap (d_h/8 bytes)
            return (2.0 * k + head_dim / 8.0) / (2.0 * head_dim)
        raise ValueError(f"Unknown method: {self.method}")

    def m_comp_csr8(self, head_dim: int = 128) -> float | None:
        """SWAN paper Eq. 1 CSR-8b byte ratio: (3*k + 2) / (2*d_h), reported alongside 1-bit bitmap."""
        if self.method not in ("prune_swan", "prune_unrotated"):
            return None
        k = self.k_active(head_dim)
        if k >= head_dim:
            return 1.0
        return (3.0 * k + 2.0) / (2.0 * head_dim)

    def m_comp_with_evict_idx(self, head_dim: int = 128) -> float:
        """Exact byte ratio including 4-byte position index overhead for eviction methods."""
        base = self.m_comp(head_dim)
        if self.method in ("evict_h2o", "evict_rkv", "evict_rkv_qaware"):
            # 4-byte token position index over 4*head_dim bytes (K+V in bf16)
            return base * (1.0 + 4.0 / (4.0 * head_dim))
        return base

    def to_dict(self, head_dim: int = 128) -> dict:
        d = asdict(self)
        d["m_comp"] = self.m_comp(head_dim)
        d["m_comp_csr8"] = self.m_comp_csr8(head_dim)
        d["m_comp_with_evict_idx"] = self.m_comp_with_evict_idx(head_dim)
        return d


def build_method_grid(
    include_ablations: bool = True,
    include_qaware: bool = False,
    include_ood_cal: bool = False,
    include_pprot: bool = False,
) -> list[MethodConfig]:
    """Build the canonical 4-paradigm benchmark sweep grid from 03_benchmark_spec_and_schema.md."""
    grid: list[MethodConfig] = [
        # --- Baselines (2 core) ---
        MethodConfig(name="dense_bf16", family="baseline", method="dense_bf16", is_core=True, keep_ratio=1.0),
        MethodConfig(name="sliding_window", family="baseline", method="sliding_window", is_core=True, keep_ratio=0.0),
        # --- 1. Eviction: H2O (clean pre-softmax) & R-KV (NeurIPS 2025) ---
        MethodConfig(name="evict_h2o_r0p500", family="eviction", method="evict_h2o", is_core=False, keep_ratio=0.500, rkv_lambda=0.0),
        MethodConfig(name="evict_h2o_r0p375", family="eviction", method="evict_h2o", is_core=False, keep_ratio=0.375, rkv_lambda=0.0),
        MethodConfig(name="evict_h2o_r0p250", family="eviction", method="evict_h2o", is_core=False, keep_ratio=0.250, rkv_lambda=0.0),
        MethodConfig(name="evict_h2o_r0p125", family="eviction", method="evict_h2o", is_core=False, keep_ratio=0.125, rkv_lambda=0.0),
        MethodConfig(name="evict_rkv_r0p500", family="eviction", method="evict_rkv", is_core=True, keep_ratio=0.500, rkv_lambda=0.1),
        MethodConfig(name="evict_rkv_r0p375", family="eviction", method="evict_rkv", is_core=True, keep_ratio=0.375, rkv_lambda=0.1),
        MethodConfig(name="evict_rkv_r0p250", family="eviction", method="evict_rkv", is_core=True, keep_ratio=0.250, rkv_lambda=0.1),
        MethodConfig(name="evict_rkv_r0p125", family="eviction", method="evict_rkv", is_core=True, keep_ratio=0.125, rkv_lambda=0.1),
        # --- 2. Quantization: FP8 E4M3, KIVI (G=32), TurboQuant (ICLR 2026) ---
        MethodConfig(name="quant_fp8", family="quantization", method="quant_fp8", is_core=True, bits=8),
        MethodConfig(name="quant_kivi_int8", family="quantization", method="quant_kivi", is_core=True, bits=8, group_size=32),
        MethodConfig(name="quant_kivi_int4", family="quantization", method="quant_kivi", is_core=True, bits=4, group_size=32),
        MethodConfig(name="quant_kivi_int3", family="quantization", method="quant_kivi", is_core=True, bits=3, group_size=32),
        MethodConfig(name="quant_kivi_int2", family="quantization", method="quant_kivi", is_core=True, bits=2, group_size=32),
        MethodConfig(name="quant_tq_4b", family="quantization", method="quant_turboquant", is_core=True, bits=4, use_qjl=True),
        MethodConfig(name="quant_tq_3b", family="quantization", method="quant_turboquant", is_core=True, bits=3, use_qjl=True),
        MethodConfig(name="quant_tq_2b", family="quantization", method="quant_turboquant", is_core=True, bits=2, use_qjl=True),
        MethodConfig(name="quant_tq_4b_mse", family="quantization", method="quant_turboquant", is_core=False, bits=4, use_qjl=False),
        MethodConfig(name="quant_tq_3b_mse", family="quantization", method="quant_turboquant", is_core=False, bits=3, use_qjl=False),
        # --- 3. Low-Rank: Palu Pre-RoPE G-LRD + Per-Head & Post-RoPE ablations ---
        MethodConfig(name="lowrank_palu_r0p500", family="low_rank", method="lowrank_palu", is_core=True, keep_ratio=0.500),
        MethodConfig(name="lowrank_palu_r0p375", family="low_rank", method="lowrank_palu", is_core=True, keep_ratio=0.375),
        MethodConfig(name="lowrank_palu_r0p250", family="low_rank", method="lowrank_palu", is_core=True, keep_ratio=0.250),
        MethodConfig(name="lowrank_palu_r0p1875", family="low_rank", method="lowrank_palu", is_core=True, keep_ratio=0.1875),
        MethodConfig(name="lowrank_perhead_r0p500", family="low_rank", method="lowrank_perhead", is_core=False, keep_ratio=0.500),
        MethodConfig(name="lowrank_perhead_r0p250", family="low_rank", method="lowrank_perhead", is_core=False, keep_ratio=0.250),
        MethodConfig(name="lowrank_postrope_r0p500", family="low_rank", method="lowrank_postrope", is_core=False, keep_ratio=0.500),
        MethodConfig(name="lowrank_postrope_r0p375", family="low_rank", method="lowrank_postrope", is_core=False, keep_ratio=0.375),
        MethodConfig(name="lowrank_postrope_r0p250", family="low_rank", method="lowrank_postrope", is_core=False, keep_ratio=0.250),
        # --- 4. Coordinate Pruning: SWAN + Unrotated ablation ---
        # With 1-bit bitmap (+0.0625): k/d_h = 0.4375 -> 0.500, 0.3125 -> 0.375, 0.1875 -> 0.250
        MethodConfig(name="prune_swan_k0p500", family="coord_pruning", method="prune_swan", is_core=True, keep_ratio=0.500),
        MethodConfig(name="prune_swan_k0p4375", family="coord_pruning", method="prune_swan", is_core=True, keep_ratio=0.4375),
        MethodConfig(name="prune_swan_k0p375", family="coord_pruning", method="prune_swan", is_core=True, keep_ratio=0.375),
        MethodConfig(name="prune_swan_k0p3125", family="coord_pruning", method="prune_swan", is_core=True, keep_ratio=0.3125),
        MethodConfig(name="prune_swan_k0p250", family="coord_pruning", method="prune_swan", is_core=True, keep_ratio=0.250),
        MethodConfig(name="prune_swan_k0p1875", family="coord_pruning", method="prune_swan", is_core=True, keep_ratio=0.1875),
        MethodConfig(name="prune_unrot_k0p4375", family="coord_pruning", method="prune_unrotated", is_core=False, keep_ratio=0.4375),
        MethodConfig(name="prune_unrot_k0p3125", family="coord_pruning", method="prune_unrotated", is_core=False, keep_ratio=0.3125),
    ]

    if include_qaware:
        grid.extend(
            [
                MethodConfig(
                    name="evict_rkv_qaware_r0p375",
                    family="eviction",
                    method="evict_rkv_qaware",
                    is_core=False,
                    keep_ratio=0.375,
                    rkv_lambda=0.1,
                    query_aware_prefill=True,
                ),
                MethodConfig(
                    name="evict_rkv_qaware_r0p250",
                    family="eviction",
                    method="evict_rkv_qaware",
                    is_core=False,
                    keep_ratio=0.250,
                    rkv_lambda=0.1,
                    query_aware_prefill=True,
                ),
            ]
        )

    if include_ood_cal:
        grid.extend(
            [
                MethodConfig(
                    name="lowrank_palu_ood_r0p375",
                    family="low_rank",
                    method="lowrank_palu",
                    is_core=False,
                    keep_ratio=0.375,
                    cal_source="ood_wikitext",
                ),
                MethodConfig(
                    name="prune_swan_ood_k0p3125",
                    family="coord_pruning",
                    method="prune_swan",
                    is_core=False,
                    keep_ratio=0.3125,
                    cal_source="ood_wikitext",
                ),
            ]
        )

    if include_pprot:
        grid.extend(
            [
                MethodConfig(
                    name="evict_rkv_pprot_r0p500",
                    family="eviction",
                    method="evict_rkv",
                    is_core=False,
                    keep_ratio=0.500,
                    rkv_lambda=0.1,
                    protect_prompt=True,
                ),
                MethodConfig(
                    name="evict_rkv_pprot_r0p375",
                    family="eviction",
                    method="evict_rkv",
                    is_core=False,
                    keep_ratio=0.375,
                    rkv_lambda=0.1,
                    protect_prompt=True,
                ),
            ]
        )

    if not include_ablations:
        return [c for c in grid if c.is_core]
    return grid


def build_scale_check_grid() -> list[MethodConfig]:
    """Focused 7-config matched mid-budget (~0.26x-0.38x) verification grid for Qwen3-8B."""
    return [
        MethodConfig(name="dense_bf16", family="baseline", method="dense_bf16", is_core=True, keep_ratio=1.0),
        MethodConfig(name="sliding_window", family="baseline", method="sliding_window", is_core=True, keep_ratio=0.0),
        MethodConfig(name="evict_rkv_r0p375", family="eviction", method="evict_rkv", is_core=True, keep_ratio=0.375, rkv_lambda=0.1),
        MethodConfig(name="quant_kivi_int4", family="quantization", method="quant_kivi", is_core=True, bits=4, group_size=32),
        MethodConfig(name="quant_tq_4b", family="quantization", method="quant_turboquant", is_core=True, bits=4, use_qjl=True),
        MethodConfig(name="lowrank_palu_r0p375", family="low_rank", method="lowrank_palu", is_core=True, keep_ratio=0.375),
        MethodConfig(name="prune_swan_k0p3125", family="coord_pruning", method="prune_swan", is_core=True, keep_ratio=0.3125),
    ]


def get_method_config(name: str) -> MethodConfig:
    full = build_method_grid(
        include_ablations=True,
        include_qaware=True,
        include_ood_cal=True,
        include_pprot=True,
    )
    by_name = {c.name: c for c in full}
    if name not in by_name:
        raise KeyError(f"Unknown method config '{name}'. Available: {sorted(by_name.keys())}")
    return by_name[name]
