"""Complete Groups A-F evaluation metrics, statistical tests, detectors, and tokens.npz I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Degeneration & Reasoning-Phase Detectors
# ---------------------------------------------------------------------------


def detect_repetition_loop(token_ids: list[int], ngram: int = 16, min_repeats: int = 3) -> bool:
    """Detect degenerate repetition loops (any n-gram appearing >= min_repeats times)."""
    if len(token_ids) < ngram * min_repeats:
        return False
    counts: dict[tuple[int, ...], int] = {}
    for i in range(0, len(token_ids) - ngram + 1):
        g = tuple(token_ids[i : i + ngram])
        c = counts.get(g, 0) + 1
        if c >= min_repeats:
            return True
        counts[g] = c
    return False


_PIVOT_WORDS = (
    "wait",
    "actually",
    "however",
    "alternatively",
    "check",
    "verify",
    "hmm",
    "oops",
    "mistake",
    "recheck",
    "instead",
    "hold",
)


def tag_think_and_pivot_tokens(token_ids: list[int], tokenizer) -> tuple[np.ndarray, np.ndarray, bool]:
    """Tag per-token `is_think` and `is_pivot` masks plus `closed_think` flag."""
    n = len(token_ids)
    is_think = np.zeros(n, dtype=bool)
    is_pivot = np.zeros(n, dtype=bool)
    if n == 0:
        return is_think, is_pivot, False

    tok_strs = tokenizer.convert_ids_to_tokens(token_ids)
    in_think = False
    saw_open = False
    closed_think = False

    # Detect whether generation begins inside <think> (Qwen3 enable_thinking prompt ends with <think>\n)
    decoded_prefix = tokenizer.decode(token_ids[:8], skip_special_tokens=False)
    full_decoded = tokenizer.decode(token_ids, skip_special_tokens=False)
    if "</think>" in full_decoded and "<think>" not in decoded_prefix:
        in_think = True
        saw_open = True

    for i, raw_tok in enumerate(tok_strs):
        s = (raw_tok or "").replace("Ġ", " ").replace("▁", " ").strip().lower()
        if "<think>" in s:
            in_think = True
            saw_open = True
            is_think[i] = True
            continue
        if "</think>" in s:
            is_think[i] = False
            in_think = False
            closed_think = True
            continue
        is_think[i] = in_think
        clean_word = s.strip(".,!?:;\"'()-[]")
        if clean_word in _PIVOT_WORDS:
            is_pivot[i] = True

    if not saw_open and not closed_think:
        # Non-thinking model (e.g. Qwen2.5 GSM8K)
        closed_think = False

    return is_think, is_pivot, closed_think


# ---------------------------------------------------------------------------
# Token-Level Drift & RLVR Importance-Sampling Metrics (Groups B & C)
# ---------------------------------------------------------------------------


def summarize_drift_bucket(
    log_rho: np.ndarray,
    dense_ent: np.ndarray | None = None,
    comp_ent: np.ndarray | None = None,
    top1_flipped: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute complete Group B off-policy drift & RLVR importance-sampling metrics on a token slice."""
    n = int(log_rho.size)
    if n == 0:
        return {
            "n_tokens": 0,
            "mean_abs_log_rho": 0.0,
            "median_abs_log_rho": 0.0,
            "rmse_log_rho": 0.0,
            "mean_log_rho": 0.0,
            "p95_abs_log_rho": 0.0,
            "p99_abs_log_rho": 0.0,
            "p999_abs_log_rho": 0.0,
            "max_abs_log_rho": 0.0,
            "tail_spikiness_p99_over_med": 0.0,
            "max_rho": 1.0,
            "min_rho": 1.0,
            "k3_kl": 0.0,
            "clip_0.1": 0.0,
            "clip_0.2": 0.0,
            "clip_0.28": 0.0,
            "icepop_0.5_2.0": 1.0,
            "icepop_0.8_1.25": 1.0,
            "ess_ratio_raw": 1.0,
            "ess_ratio_tis2": 1.0,
            "top1_flip_rate": 0.0,
            "entropy_shift_mean": 0.0,
            "entropy_abs_shift_mean": 0.0,
        }

    lr = log_rho.astype(np.float64)
    abs_lr = np.abs(lr)
    lr_clamped = np.clip(lr, -20.0, 20.0)
    rho = np.exp(lr_clamped)

    med = float(np.median(abs_lr))
    p99 = float(np.quantile(abs_lr, 0.99))
    spikiness = p99 / max(med, 1e-6)

    # Kish Effective Sample Size ratio: (sum w)^2 / (N * sum w^2)
    w_raw = rho
    ess_raw = float((np.mean(w_raw) ** 2) / max(np.mean(w_raw ** 2), 1e-30))
    w_tis = np.clip(rho, 0.0, 2.0)
    ess_tis = float((np.mean(w_tis) ** 2) / max(np.mean(w_tis ** 2), 1e-30))

    res: dict[str, float] = {
        "n_tokens": n,
        "mean_abs_log_rho": float(np.mean(abs_lr)),
        "median_abs_log_rho": med,
        "rmse_log_rho": float(np.sqrt(np.mean(lr ** 2))),
        "mean_log_rho": float(np.mean(lr)),
        "p95_abs_log_rho": float(np.quantile(abs_lr, 0.95)),
        "p99_abs_log_rho": p99,
        "p999_abs_log_rho": float(np.quantile(abs_lr, 0.999)),
        "max_abs_log_rho": float(np.max(abs_lr)),
        "tail_spikiness_p99_over_med": float(spikiness),
        "max_rho": float(np.max(rho)),
        "min_rho": float(np.min(rho)),
        "k3_kl": float(np.mean(rho - 1.0 - lr)),
        "clip_0.1": float(np.mean(np.abs(rho - 1.0) > 0.1)),
        "clip_0.2": float(np.mean(np.abs(rho - 1.0) > 0.2)),
        "clip_0.28": float(np.mean((rho < 0.8) | (rho > 1.28))),
        "icepop_0.5_2.0": float(np.mean((rho >= 0.5) & (rho <= 2.0))),
        "icepop_0.8_1.25": float(np.mean((rho >= 0.8) & (rho <= 1.25))),
        "ess_ratio_raw": ess_raw,
        "ess_ratio_tis2": ess_tis,
    }

    if top1_flipped is not None and top1_flipped.size == n:
        res["top1_flip_rate"] = float(np.mean(top1_flipped))
    else:
        res["top1_flip_rate"] = 0.0

    if dense_ent is not None and comp_ent is not None and dense_ent.size == n:
        diff_h = comp_ent.astype(np.float64) - dense_ent.astype(np.float64)
        res["entropy_shift_mean"] = float(np.mean(diff_h))
        res["entropy_abs_shift_mean"] = float(np.mean(np.abs(diff_h)))
        res["dense_entropy_mean"] = float(np.mean(dense_ent))
        res["comp_entropy_mean"] = float(np.mean(comp_ent))
    else:
        res["entropy_shift_mean"] = 0.0
        res["entropy_abs_shift_mean"] = 0.0

    return res


def compute_stratified_drift(
    log_rho: np.ndarray,
    dense_ent: np.ndarray,
    comp_ent: np.ndarray,
    token_pos: np.ndarray,
    top1_flipped: np.ndarray,
    is_think: np.ndarray,
    is_pivot: np.ndarray,
    long_cot: bool = False,
) -> dict[str, Any]:
    """Compute Group C stratifications: entropy, position, reasoning phase, and reflection pivots."""
    # 1. Entropy stratification (binned by dense policy entropy H_dense)
    low_m = dense_ent < 0.2
    mid_m = (dense_ent >= 0.2) & (dense_ent < 1.0)
    high_m = dense_ent >= 1.0

    by_entropy = {
        "low_H_lt_0.2": summarize_drift_bucket(log_rho[low_m], dense_ent[low_m], comp_ent[low_m], top1_flipped[low_m]),
        "mid_H_0.2_1.0": summarize_drift_bucket(log_rho[mid_m], dense_ent[mid_m], comp_ent[mid_m], top1_flipped[mid_m]),
        "high_H_ge_1.0": summarize_drift_bucket(log_rho[high_m], dense_ent[high_m], comp_ent[high_m], top1_flipped[high_m]),
    }

    low_clip = by_entropy["low_H_lt_0.2"]["clip_0.2"]
    high_clip = by_entropy["high_H_ge_1.0"]["clip_0.2"]
    low_lr = by_entropy["low_H_lt_0.2"]["mean_abs_log_rho"]
    high_lr = by_entropy["high_H_ge_1.0"]["mean_abs_log_rho"]
    fork_mult = {
        "clip_0.2_multiplier": float(high_clip / max(low_clip, 1e-6)),
        "mean_abs_lr_multiplier": float(high_lr / max(low_lr, 1e-6)),
    }

    # 2. Position stratification
    if long_cot:
        bins = [
            ("pos_0_64", 0, 64),
            ("pos_64_256", 64, 256),
            ("pos_256_512", 256, 512),
            ("pos_512_1024", 512, 1024),
            ("pos_1024_2048", 1024, 2048),
            ("pos_2048_plus", 2048, 10**9),
        ]
    else:
        bins = [
            ("pos_0_64", 0, 64),
            ("pos_64_150", 64, 150),
            ("pos_150_300", 150, 300),
            ("pos_300_plus", 300, 10**9),
        ]
    by_position = {}
    for label, lo, hi in bins:
        m = (token_pos >= lo) & (token_pos < hi)
        by_position[label] = summarize_drift_bucket(log_rho[m], dense_ent[m], comp_ent[m], top1_flipped[m])

    # Linear growth slope of |log rho| per 1K tokens past buffer b=64
    past_b = token_pos >= 64
    if int(past_b.sum()) >= 100 and np.std(token_pos[past_b]) > 1.0:
        x_k = token_pos[past_b].astype(np.float64) / 1000.0
        y_lr = np.abs(log_rho[past_b].astype(np.float64))
        x_c = x_k - x_k.mean()
        slope_per_1k = float(np.dot(x_c, y_lr - y_lr.mean()) / max(np.dot(x_c, x_c), 1e-12))
    else:
        slope_per_1k = 0.0

    # 3. Reasoning phase (<think> vs post-</think>) and reflection pivots
    by_phase = {
        "think_tokens": summarize_drift_bucket(log_rho[is_think], dense_ent[is_think], comp_ent[is_think], top1_flipped[is_think]),
        "answer_tokens": summarize_drift_bucket(log_rho[~is_think], dense_ent[~is_think], comp_ent[~is_think], top1_flipped[~is_think]),
        "pivot_tokens": summarize_drift_bucket(log_rho[is_pivot], dense_ent[is_pivot], comp_ent[is_pivot], top1_flipped[is_pivot]),
        "non_pivot_tokens": summarize_drift_bucket(log_rho[~is_pivot], dense_ent[~is_pivot], comp_ent[~is_pivot], top1_flipped[~is_pivot]),
    }

    return {
        "by_entropy": by_entropy,
        "fork_vulnerability": fork_mult,
        "by_position": by_position,
        "drift_growth_slope_per_1k": slope_per_1k,
        "by_phase": by_phase,
    }


# ---------------------------------------------------------------------------
# Statistical Tests: Paired Bootstrap, C->W Transitions, AUROC
# ---------------------------------------------------------------------------


def paired_bootstrap_diff(
    dense_prompt_scores: np.ndarray,
    comp_prompt_scores: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap CI and two-sided p-value for (comp - dense) across matched prompts."""
    d = np.asarray(dense_prompt_scores, dtype=np.float64)
    c = np.asarray(comp_prompt_scores, dtype=np.float64)
    assert d.shape == c.shape and d.size > 0
    deltas = c - d
    obs = float(np.mean(deltas))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, deltas.size, size=(n_boot, deltas.size))
    boot_means = deltas[idx].mean(axis=1)
    ci_lo, ci_hi = np.quantile(boot_means, [0.025, 0.975])
    # Two-sided bootstrap p-value against null delta == 0
    p_pos = float(np.mean(boot_means >= 0.0))
    p_neg = float(np.mean(boot_means <= 0.0))
    p_val = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "diff": obs,
        "ci_low": float(ci_lo),
        "ci_high": float(ci_hi),
        "p_value": float(p_val),
    }


def compute_paired_transitions(dense_ok: list[bool], comp_ok: list[bool]) -> dict[str, float]:
    """Compute KVDiagnosis-style paired transition matrix vs dense (C->C, C->W, W->C, W->W)."""
    assert len(dense_ok) == len(comp_ok)
    n = max(1, len(dense_ok))
    cc = sum(1 for d, c in zip(dense_ok, comp_ok) if d and c)
    cw = sum(1 for d, c in zip(dense_ok, comp_ok) if d and not c)
    wc = sum(1 for d, c in zip(dense_ok, comp_ok) if not d and c)
    ww = sum(1 for d, c in zip(dense_ok, comp_ok) if not d and not c)
    n_dense_c = cc + cw
    return {
        "n_prompts": len(dense_ok),
        "c_to_c": cc,
        "c_to_w": cw,
        "w_to_c": wc,
        "w_to_w": ww,
        "c_to_w_rate": float(cw / n_dense_c) if n_dense_c > 0 else 0.0,
        "w_to_c_rate": float(wc / max(1, wc + ww)),
        "net_flip_rate": float((wc - cw) / n),
    }


def compute_auroc(scores: np.ndarray, binary_labels: np.ndarray) -> float | None:
    """Exact AUROC via rank-sum (Mann-Whitney U); returns None if only one class is present."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(binary_labels, dtype=bool)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    # Handle ties with average ranks
    s_sorted = s[order]
    i = 0
    n = s.size
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    rank_sum_pos = float(ranks[y].sum())
    u = rank_sum_pos - 0.5 * n_pos * (n_pos + 1)
    return float(u / (n_pos * n_neg))


# ---------------------------------------------------------------------------
# Group F: Zero-Regret Token-Level Persistence (tokens.npz)
# ---------------------------------------------------------------------------


def save_tokens_npz(
    path: Path,
    log_rho: np.ndarray,
    dense_entropy: np.ndarray,
    comp_entropy: np.ndarray,
    token_pos: np.ndarray,
    top1_flipped: np.ndarray,
    is_think: np.ndarray,
    is_pivot: np.ndarray,
    rollout_id: np.ndarray,
    token_id: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        log_rho=log_rho.astype(np.float16),
        dense_entropy=dense_entropy.astype(np.float16),
        comp_entropy=comp_entropy.astype(np.float16),
        token_pos=np.clip(token_pos, 0, 65535).astype(np.uint16),
        top1_flipped=top1_flipped.astype(bool),
        is_think=is_think.astype(bool),
        is_pivot=is_pivot.astype(bool),
        rollout_id=np.clip(rollout_id, 0, 65535).astype(np.uint16),
        token_id=token_id.astype(np.int32),
    )


def load_tokens_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {k: data[k] for k in data.files}
