"""Generate the flagship 4-way hero figure + all 6 publication-grade figures & Markdown tables from benchmark outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.ticker import FuncFormatter
import numpy as np

# Crisp global styling
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "axes.titlepad": 9,
        "grid.color": "#d4d4d8",
        "grid.linewidth": 0.7,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

# Consistent color & marker palette across all figures
METHOD_STYLE = {
    "evict_rkv": dict(label="Eviction: R-KV (uniform s=4)", color="#dc2626", marker="o", ls="-", mfc="#dc2626"),
    "evict_rkv_pprot": dict(label="Eviction: R-KV (prompt-protected)", color="#991b1b", marker="o", ls="--", mfc="white"),
    "evict_h2o": dict(label="Eviction: H2O (clean)", color="#fca5a5", marker="o", ls=":", mfc="#fca5a5"),
    "quant_kivi": dict(label="Quant: KIVI (G=32)", color="#1d4ed8", marker="s", ls="-", mfc="#1d4ed8"),
    "quant_turboquant": dict(label="Quant: TurboQuant (+1b QJL)", color="#06b6d4", marker="D", ls="-", mfc="#06b6d4"),
    "quant_turboquant_mse": dict(label="Quant: TurboQuant (MSE only)", color="#0e7490", marker="D", ls="--", mfc="white"),
    "quant_fp8": dict(label="Quant: FP8 E4M3", color="#0f172a", marker="*", ls="None", mfc="#0f172a"),
    "lowrank_palu": dict(label="Low-Rank: Palu G-LRD (pre-RoPE)", color="#7c3aed", marker="^", ls="-", mfc="#7c3aed"),
    "lowrank_perhead": dict(label="Low-Rank: Per-Head (pre-RoPE)", color="#c4b5fd", marker="^", ls="--", mfc="#c4b5fd"),
    "lowrank_postrope": dict(label="Low-Rank: Post-RoPE SVD", color="#92400e", marker="v", ls=":", mfc="#92400e"),
    "prune_swan": dict(label="Coord Pruning: SWAN (1b bitmap)", color="#16a34a", marker="P", ls="-", mfc="#16a34a"),
    "prune_unrotated": dict(label="Coord Pruning: Unrotated", color="#86efac", marker="P", ls="--", mfc="#86efac"),
}

WORKLOAD_PRETTY = {
    "w1_gsm8k": "GSM8K (Qwen2.5-1.5B)",
    "w2_math500": "MATH-500 <think> (Qwen3-1.7B)",
    "w3_recall4k": "4K Recall (Qwen3-1.7B)",
}

LAYER_PRETTY = {
    "quant_kivi_int4": "Quant: KIVI INT4 (0.31×)",
    "lowrank_palu_r0p375": "Low-Rank: Palu Pre-RoPE (0.38×)",
    "prune_swan_k0p3125": "Coord Pruning: SWAN 1b-bitmap (0.38×)",
    "evict_rkv_r0p375": "Eviction: R-KV uniform (0.38×)",
    "quant_tq_4b_mse": "Quant: TurboQuant 4b MSE (0.26×)",
    "quant_tq_4b": "Quant: TurboQuant 4b +QJL (0.26×)",
}

POS_PRETTY = {
    "pos_0_64": "0–64",
    "pos_64_256": "64–256",
    "pos_256_512": "256–512",
    "pos_512_1024": "512–1K",
    "pos_1024_2048": "1K–2K",
    "pos_2048_plus": "2K+",
    "pos_0_32": "0–32",
    "pos_32_128": "32–128",
    "pos_128_256": "128–256",
    "pos_256_plus": "256+",
}


def _clean_spines(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _load_workload_configs(wl_dir: Path) -> list[dict]:
    cfg_root = wl_dir / "configs"
    if not cfg_root.exists():
        return []
    return [json.loads(p.read_text()) for p in sorted(cfg_root.glob("*/summary.json"))]


def _series_key(cfg: dict) -> str | None:
    if cfg.get("cal_source", "in_domain") != "in_domain":
        return None
    m = cfg["method"]
    if m == "evict_rkv":
        return "evict_rkv_pprot" if cfg.get("protect_prompt", False) else "evict_rkv"
    if m == "quant_turboquant":
        return "quant_turboquant" if cfg.get("use_qjl", True) else "quant_turboquant_mse"
    if m in ("quant_kivi", "quant_fp8", "lowrank_palu", "prune_swan"):
        return m
    return None


def _group_by_series(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        key = _series_key(r["config"])
        if key is None:
            continue
        out.setdefault(key, []).append(r)
    for k in out:
        out[k].sort(key=lambda x: x["memory"]["m_comp"])
    return out


def plot_fig0_flagship_4way(root: Path, out_path: Path) -> None:
    """Fig 0 (Flagship Hero): 4-Way Showdown on W2 MATH-500 <think> — Same Accuracy, 47x Different Drift."""
    w2 = {r["config"]["name"]: r for r in _load_workload_configs(root / "w2_math500")}
    if not w2:
        return

    dense = w2["dense_bf16"]
    dense_acc = 100.0 * dense["accuracy"]["avg_at_g"]

    specs = [
        ("quant_kivi_int4", "Quantization\nKIVI INT4\n(0.31× bytes)", "#1d4ed8"),
        ("lowrank_palu_r0p375", "Low-Rank\nPalu Pre-RoPE\n(0.38× bytes)", "#7c3aed"),
        ("evict_rkv_pprot_r0p375", "Eviction\nR-KV (pprot)\n(0.38× bytes)", "#dc2626"),
        ("prune_swan_k0p3125", "Coord Pruning\nSWAN (1b-map)\n(0.38× bytes)", "#16a34a"),
    ]
    rows = [w2[k] for k, _, _ in specs]
    labels = [lbl for _, lbl, _ in specs]
    colors = [c for _, _, c in specs]

    accs = [100.0 * r["accuracy"]["avg_at_g"] for r in rows]
    pvals = [r["paired_vs_dense"]["bootstrap_avg_at_g"]["p_value"] for r in rows]
    ekls = [r["mode2_teacher_forced"]["exact_forward_kl_mean"] for r in rows]
    esss = [r["drift_overall"]["ess_ratio_raw"] for r in rows]
    clips = [100.0 * r["drift_overall"]["clip_0.2"] for r in rows]
    base_kl = ekls[0]

    fig, (ax_acc, ax_kl) = plt.subplots(1, 2, figsize=(14.4, 6.7))
    x = np.arange(len(specs))
    bar_w = 0.56

    # --- Left panel: Task Accuracy (all 4 tie dense!) ---
    bars_l = ax_acc.bar(x, accs, width=bar_w, color=colors, edgecolor="#111827", linewidth=0.9, zorder=3)
    ax_acc.axhline(dense_acc, color="#111827", ls="--", lw=1.7, zorder=5)
    ax_acc.axhspan(dense_acc - 3.0, dense_acc + 3.0, color="#e5e7eb", alpha=0.45, zorder=1)
    ax_acc.text(
        3.48,
        dense_acc + 1.8,
        f"Dense bf16 ceiling: {dense_acc:.1f}%",
        ha="right",
        va="bottom",
        fontsize=9.4,
        fontweight="bold",
        color="#111827",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#d4d4d8", alpha=0.92),
        zorder=6,
    )
    for bar, acc, p in zip(bars_l, accs, pvals):
        ax_acc.text(
            bar.get_x() + bar.get_width() / 2,
            acc - 3.2,
            f"{acc:.1f}%",
            ha="center",
            va="top",
            fontsize=12.0,
            fontweight="bold",
            color="white",
            zorder=4,
        )
        ax_acc.text(
            bar.get_x() + bar.get_width() / 2,
            acc - 9.4,
            f"p = {p:.3f}\n(n.s.)",
            ha="center",
            va="top",
            fontsize=8.4,
            color="#f3f4f6",
            zorder=4,
        )
    ax_acc.set_xticks(x)
    ax_acc.set_xticklabels(labels, fontsize=9.6, fontweight="bold")
    ax_acc.set_ylim(0, 66)
    ax_acc.set_xlim(-0.55, 3.55)
    ax_acc.set_ylabel("MATH-500 Accuracy avg@4 (%)", fontsize=10.8, fontweight="bold")
    ax_acc.set_title("1. Look at Accuracy Alone: All 4 Tie Dense", fontsize=12, fontweight="bold", color="#111827")
    ax_acc.grid(axis="y", alpha=0.4, zorder=0)
    _clean_spines(ax_acc)

    # --- Right panel: Exact Full-Vocab KL (46x explosion!) ---
    max_mult = max(ekls) / base_kl
    bars_r = ax_kl.bar(x, ekls, width=bar_w, color=colors, edgecolor="#111827", linewidth=0.9, zorder=3)
    for i, (bar, kl, ess, cl) in enumerate(zip(bars_r, ekls, esss, clips)):
        mult = kl / base_kl
        mult_str = "1×" if i == 0 else f"{mult:.0f}×"
        ax_kl.text(
            bar.get_x() + bar.get_width() / 2,
            kl + 0.0026,
            f"{kl:.4f} ({mult_str})",
            ha="center",
            va="bottom",
            fontsize=11.0,
            fontweight="bold",
            color="#111827" if i < 2 else "#991b1b" if i == 2 else "#14532d",
        )
        ax_kl.text(
            bar.get_x() + bar.get_width() / 2,
            kl + 0.0090,
            f"ESS {ess:.2f} · clip {cl:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.3,
            color="#4b5563",
        )
    ax_kl.set_xticks(x)
    ax_kl.set_xticklabels(labels, fontsize=9.6, fontweight="bold")
    ax_kl.set_ylim(0, 0.101)
    ax_kl.set_xlim(-0.55, 3.55)
    ax_kl.set_ylabel("Matched-Prefix Exact 152K-Vocab KL (lower = better)", fontsize=10.5, fontweight="bold")
    ax_kl.set_title(
        f"2. Look at Off-Policy Drift: {max_mult:.0f}× Gap Hidden Underneath",
        fontsize=12,
        fontweight="bold",
        color="#111827",
    )
    ax_kl.grid(axis="y", alpha=0.4, zorder=0)
    _clean_spines(ax_kl)

    fig.suptitle(
        f"4 Ways to Shrink a KV Cache: Same Accuracy, {max_mult:.0f}× Different Drift",
        fontsize=15.5,
        fontweight="bold",
        color="#000000",
        y=0.975,
    )
    fig.text(
        0.5,
        0.912,
        "MATH-500 3K <think> rollouts (Qwen3-1.7B, N=150, 600 sampled rollouts/method) at matched ~31–38% KV bytes",
        ha="center",
        fontsize=10.2,
        color="#4b5563",
    )
    fig.text(
        0.5,
        0.018,
        "cache-and-pray  |  All 4 paradigms are statistically indistinguishable from dense bf16 on accuracy (paired bootstrap p > 0.05), "
        "yet Kish ESS collapses 11× (0.99 → 0.09) and p99 |log ρ| jumps 11× (0.36 → 4.04).",
        ha="center",
        fontsize=8.7,
        color="#52525b",
        style="italic",
    )
    plt.tight_layout(rect=[0.01, 0.045, 0.99, 0.885])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig1_dual_pareto(workload_dirs: dict[str, Path], out_path: Path) -> None:
    """Fig 1: 2 x N Dual Pareto Frontier (Accuracy & Log-Scale Off-Policy Drift vs Effective KV Bytes m_comp)."""
    available = [(k, _load_workload_configs(v)) for k, v in workload_dirs.items()]
    available = [(k, rows) for k, rows in available if rows]
    if not available:
        return

    n_cols = len(available)
    fig, axes = plt.subplots(2, n_cols, figsize=(5.8 * n_cols, 9.0), squeeze=False)
    order = [
        "quant_kivi",
        "quant_fp8",
        "quant_turboquant_mse",
        "quant_turboquant",
        "lowrank_palu",
        "prune_swan",
        "evict_rkv_pprot",
        "evict_rkv",
    ]

    for col, (title, rows) in enumerate(available):
        dense = next((r for r in rows if r["config"]["name"] == "dense_bf16"), None)
        slide = next((r for r in rows if r["config"]["name"] == "sliding_window"), None)
        grouped = _group_by_series(rows)

        # Top row: Accuracy vs m_comp
        ax_acc = axes[0, col]
        if dense:
            ax_acc.axhline(100 * dense["accuracy"]["avg_at_g"], color="#111827", ls="--", lw=1.4, label="Dense bf16 ceiling")
        if slide:
            ax_acc.axhline(100 * slide["accuracy"]["avg_at_g"], color="#71717a", ls=":", lw=1.4, label="Sliding window floor (m=0)")
        for key in order:
            items = grouped.get(key)
            if not items:
                continue
            st = METHOD_STYLE[key]
            xs = [x["memory"]["m_comp"] for x in items]
            ys = [100 * x["accuracy"]["avg_at_g"] for x in items]
            ms = 11.5 if key == "quant_fp8" else 6.8
            ax_acc.plot(
                xs, ys, label=st["label"], color=st["color"], marker=st["marker"],
                mfc=st["mfc"], mew=1.6, ls=st["ls"], lw=2.0, ms=ms,
            )
        ax_acc.set_title(f"{title}\nAccuracy vs Effective KV Bytes", fontsize=11, fontweight="bold")
        ax_acc.set_xlabel("Effective KV Bytes Ratio (m_comp vs dense bf16)")
        ax_acc.set_ylabel("Accuracy (%)")
        ax_acc.set_xlim(0.08, 0.62)
        ax_acc.set_ylim(-3, 76)
        ax_acc.grid(alpha=0.35)
        _clean_spines(ax_acc)

        # Bottom row: Off-Policy Clip Rate (|rho - 1| > 0.2) on LOG scale so TQ+QJL doesn't squash healthy curves!
        ax_dr = axes[1, col]
        if dense:
            ax_dr.axhline(
                max(0.15, 100 * dense["drift_overall"]["clip_0.2"]),
                color="#111827",
                ls="--",
                lw=1.4,
                label="bf16 numerical noise floor",
            )
        for key in order:
            items = grouped.get(key)
            if not items:
                continue
            st = METHOD_STYLE[key]
            xs = [x["memory"]["m_comp"] for x in items]
            ys = [max(0.15, 100 * x["drift_overall"]["clip_0.2"]) for x in items]
            ms = 11.5 if key == "quant_fp8" else 6.8
            ax_dr.plot(
                xs, ys, label=st["label"], color=st["color"], marker=st["marker"],
                mfc=st["mfc"], mew=1.6, ls=st["ls"], lw=2.0, ms=ms,
            )
        ax_dr.set_yscale("log")
        ymin = 0.15 if col == 0 else (1.0 if col == 1 else 0.4)
        ax_dr.set_ylim(ymin, 120)
        ticks = [t for t in [0.2, 0.5, 1, 2, 5, 10, 20, 50, 100] if t >= ymin]
        ax_dr.set_yticks(ticks)
        ax_dr.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
        ax_dr.set_title("Off-Policy Drift (PPO Clip ±0.2 %, log scale) vs KV Bytes", fontsize=10.5)
        ax_dr.set_xlabel("Effective KV Bytes Ratio (m_comp vs dense bf16)")
        ax_dr.set_ylabel("Tokens Out-of-Clip |ρ - 1| > 0.2 (%)")
        ax_dr.set_xlim(0.08, 0.62)
        ax_dr.grid(True, which="both", alpha=0.25)
        _clean_spines(ax_dr)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, 0.993))
    plt.tight_layout(rect=[0, 0, 1, 0.915])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig2_damage_fingerprints(rows: list[dict], title: str, out_path: Path) -> None:
    """Fig 2: 2x2 Damage Fingerprints (Fork Penalty, Tail Spikiness log-log, Entropy Shift, Position Growth)."""
    if not rows:
        return
    pretty_title = WORKLOAD_PRETTY.get(title, title)
    grouped = _group_by_series(rows)
    by_name = {r["config"]["name"]: r for r in rows}

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.4))

    # (a) High-H vs Low-H Clip Rate at matched mid-budget (~0.26x-0.38x)
    ax = axes[0, 0]
    target_names = [
        "quant_kivi_int4",
        "quant_tq_4b_mse",
        "quant_tq_4b",
        "lowrank_palu_r0p375",
        "prune_swan_k0p3125",
        "evict_rkv_pprot_r0p375",
        "evict_rkv_r0p375",
    ]
    present = [n for n in target_names if n in by_name]
    short_lbl = {
        "quant_kivi_int4": "KIVI\nINT4",
        "quant_tq_4b_mse": "TQ-4\nMSE",
        "quant_tq_4b": "TQ-4\n+QJL",
        "lowrank_palu_r0p375": "Palu\n0.375",
        "prune_swan_k0p3125": "SWAN\n0.375",
        "evict_rkv_pprot_r0p375": "R-KV\npprot",
        "evict_rkv_r0p375": "R-KV\nunif",
    }
    if present:
        x = np.arange(len(present))
        w = 0.36
        low_vals = [100 * by_name[n]["drift_stratified"]["by_entropy"]["low_H_lt_0.2"]["clip_0.2"] for n in present]
        high_vals = [100 * by_name[n]["drift_stratified"]["by_entropy"]["high_H_ge_1.0"]["clip_0.2"] for n in present]
        ax.bar(x - w / 2, low_vals, w, label="Low-H (<0.2, rote)", color="#16a34a")
        ax.bar(x + w / 2, high_vals, w, label="High-H (≥1.0, reasoning forks)", color="#dc2626")
        ax.set_xticks(x)
        ax.set_xticklabels([short_lbl.get(n, n) for n in present], fontsize=8.8)
        ax.set_ylabel("Out-of-Clip Tokens (%)")
        ax.set_title("(a) High-Entropy Reasoning Fork Penalty (~0.26–0.38× KV)", fontweight="bold")
        ax.legend(fontsize=8.2)
        ax.grid(axis="y", alpha=0.35)
        _clean_spines(ax)

    # (b) Tail Spikiness: p99 |log rho| vs mean |log rho| (log-log spreads all families cleanly!)
    ax = axes[0, 1]
    all_xs, all_ys = [], []
    for key in ["quant_kivi", "quant_turboquant_mse", "quant_turboquant", "lowrank_palu", "prune_swan", "evict_rkv_pprot", "evict_rkv"]:
        items = grouped.get(key)
        if not items:
            continue
        st = METHOD_STYLE[key]
        xs = [max(1e-3, x["drift_overall"]["mean_abs_log_rho"]) for x in items]
        ys = [max(1e-2, x["drift_overall"]["p99_abs_log_rho"]) for x in items]
        all_xs.extend(xs)
        all_ys.extend(ys)
        ax.plot(xs, ys, label=st["label"], color=st["color"], marker=st["marker"], mfc=st["mfc"], mew=1.5, ls=st["ls"], lw=2.0)
    if all_xs:
        gx = np.logspace(np.log10(min(all_xs) * 0.8), np.log10(max(all_xs) * 1.2), 50)
        ax.plot(gx, 20.0 * gx, color="#9ca3af", ls=":", lw=1.2, label="p99 = 20 × mean ref")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Mean |log ρ| (average token drift, log)")
    ax.set_ylabel("p99 |log ρ| (worst 1% tail spike, log)")
    ax.set_title("(b) Average Drift vs Extreme Tail Spikes (log-log)", fontweight="bold")
    ax.legend(fontsize=7.3, loc="lower right")
    ax.grid(True, which="both", alpha=0.22)
    _clean_spines(ax)

    # (c) Entropy Shift (H_comp - H_dense) vs m_comp
    ax = axes[1, 0]
    ax.axhline(0.0, color="#111827", ls="--", lw=1.2)
    for key in ["quant_kivi", "quant_turboquant_mse", "quant_turboquant", "lowrank_palu", "prune_swan", "evict_rkv_pprot", "evict_rkv"]:
        items = grouped.get(key)
        if not items:
            continue
        st = METHOD_STYLE[key]
        xs = [x["memory"]["m_comp"] for x in items]
        ys = [x["drift_overall"]["entropy_shift_mean"] for x in items]
        ax.plot(xs, ys, label=st["label"], color=st["color"], marker=st["marker"], mfc=st["mfc"], mew=1.5, ls=st["ls"], lw=2.0)
    ax.set_xlabel("Effective KV Bytes Ratio (m_comp)")
    ax.set_ylabel("Mean (H_comp - H_dense) [nats]")
    ax.set_title("(c) Entropy Shift (>0 Smearing / <0 Collapse)", fontweight="bold")
    ax.grid(alpha=0.35)
    _clean_spines(ax)

    # (d) Position-Stratified Drift across matched mid-budget points
    ax = axes[1, 1]
    for n in present:
        r = by_name[n]
        pos_dict = r["drift_stratified"]["by_position"]
        labels = list(pos_dict.keys())
        vals = [100 * pos_dict[k]["clip_0.2"] for k in labels]
        skey = _series_key(r["config"])
        st = METHOD_STYLE[skey]
        ax.plot(
            range(len(labels)), vals, label=st["label"], color=st["color"],
            marker=st["marker"], mfc=st["mfc"], mew=1.5, ls=st["ls"], lw=2.0,
        )
    if present:
        labels = list(by_name[present[0]]["drift_stratified"]["by_position"].keys())
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels([POS_PRETTY.get(l, l.replace("pos_", "")) for l in labels], fontsize=8.8)
    ax.set_xlabel("Generated Token Position Bin")
    ax.set_ylabel("Out-of-Clip Tokens (%)")
    ax.set_title("(d) Drift Accumulation vs Reasoning Depth", fontweight="bold")
    ax.legend(fontsize=7.3)
    ax.grid(alpha=0.35)
    _clean_spines(ax)

    fig.suptitle(f"KV Compression Damage Fingerprints — {pretty_title}", fontsize=13.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig3_mode2_trajectory(rows: list[dict], title: str, out_path: Path) -> None:
    """Fig 3: Mode 2 Matched-Prefix Exact KL (log-scale) + First-Divergence + C->W Regression."""
    valid = [r for r in rows if r.get("mode2_teacher_forced", {}).get("n_tokens", 0) > 0]
    if not valid:
        return
    pretty_title = WORKLOAD_PRETTY.get(title, title)
    grouped = _group_by_series(valid)
    order = [
        "quant_kivi",
        "quant_fp8",
        "quant_turboquant_mse",
        "quant_turboquant",
        "lowrank_palu",
        "prune_swan",
        "evict_rkv_pprot",
        "evict_rkv",
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.4))

    # Panel 0: Exact Full-Vocab Forward KL (log scale)
    ax = axes[0]
    for key in order:
        items = grouped.get(key)
        if not items:
            continue
        st = METHOD_STYLE[key]
        xs = [x["memory"]["m_comp"] for x in items]
        ys = [max(1e-5, x["mode2_teacher_forced"]["exact_forward_kl_mean"]) for x in items]
        ms = 11.5 if key == "quant_fp8" else 6.8
        ax.plot(xs, ys, label=st["label"], color=st["color"], marker=st["marker"], mfc=st["mfc"], mew=1.5, ls=st["ls"], lw=2.0, ms=ms)
    ax.set_yscale("log")
    ax.set_xlabel("Effective KV Bytes Ratio (m_comp)")
    ax.set_ylabel("Exact 152K-Vocab KL(π_dense || π_comp) [log]")
    ax.set_title("Matched-Prefix Exact KL\n(Zero Trajectory Confounding)", fontsize=10.5, fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)
    _clean_spines(ax)

    # Panel 1: Median First-Divergence Step vs m_comp
    ax = axes[1]
    for key in order:
        items = grouped.get(key)
        if not items:
            continue
        st = METHOD_STYLE[key]
        xs = [x["memory"]["m_comp"] for x in items]
        ys = [x["mode2_teacher_forced"]["first_div_step_median"] for x in items]
        ms = 11.5 if key == "quant_fp8" else 6.8
        ax.plot(xs, ys, label=st["label"], color=st["color"], marker=st["marker"], mfc=st["mfc"], mew=1.5, ls=st["ls"], lw=2.0, ms=ms)
    ax.set_xlabel("Effective KV Bytes Ratio (m_comp)")
    ax.set_ylabel("Median First-Divergence Token Step")
    ax.set_title("Steps Until Greedy Argmax First Flips\n(Higher = More Faithful)", fontsize=10.5, fontweight="bold")
    ax.grid(alpha=0.35)
    _clean_spines(ax)

    # Panel 2: C->W Catastrophic Regression Rate vs m_comp
    ax = axes[2]
    for key in order:
        items = grouped.get(key)
        if not items:
            continue
        st = METHOD_STYLE[key]
        xs = [x["memory"]["m_comp"] for x in items if "greedy_transitions" in x.get("paired_vs_dense", {})]
        ys = [100 * x["paired_vs_dense"]["greedy_transitions"]["c_to_w_rate"] for x in items if "greedy_transitions" in x.get("paired_vs_dense", {})]
        if xs:
            ms = 11.5 if key == "quant_fp8" else 6.8
            ax.plot(xs, ys, label=st["label"], color=st["color"], marker=st["marker"], mfc=st["mfc"], mew=1.5, ls=st["ls"], lw=2.0, ms=ms)
    ax.set_xlabel("Effective KV Bytes Ratio (m_comp)")
    ax.set_ylabel("C→W Regression Rate (%)")
    ax.set_title("C→W Breakage Rate on\nDense-Correct Prompts", fontsize=10.5, fontweight="bold")
    ax.grid(alpha=0.35)
    _clean_spines(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, 0.935))
    fig.suptitle(f"Matched-Prefix Trajectory Audit (Mode 2) — {pretty_title}", fontsize=13.0, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.83])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig4_layer_heatmap(rows: list[dict], title: str, out_path: Path) -> None:
    """Fig 4: Layer x Paradigm Relative Attention-Output L2 Error Heatmap."""
    probed = [r for r in rows if r.get("layer_probe", {}).get("n_probes", 0) > 0]
    if not probed:
        return
    pretty_title = WORKLOAD_PRETTY.get(title, title)

    # Order from cleanest to most distorted
    probed.sort(key=lambda r: r["layer_probe"]["mean_attn_out_rel_l2"])
    names = [
        f"{LAYER_PRETTY.get(r['config']['name'], r['config']['name'])}  [mean={r['layer_probe']['mean_attn_out_rel_l2']:.3f}]"
        for r in probed
    ]
    mat = np.array([r["layer_probe"]["layer_attn_out_rel_l2"] for r in probed], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(13.0, max(4.0, 0.80 * len(names) + 1.5)))
    im = ax.imshow(mat, aspect="auto", cmap="magma", norm=PowerNorm(gamma=0.5, vmin=0.0, vmax=float(mat.max())))
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9.2)
    ax.set_xticks(range(0, mat.shape[1], 2))
    ax.set_xlabel("Transformer Layer Index (Qwen3-1.7B, 28 Layers)", fontsize=10)
    ax.set_title(f"Per-Layer Attention Output Relative L2 Error — {pretty_title}", fontsize=12.5, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("||O_comp - O_dense||_2 / ||O_dense||_2")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig5_ablations(root: Path, out_path: Path) -> None:
    """Fig 5: 4-Panel Ablation Strip (Prompt-Protection, QJL/FP8, OOD/RoPE, Query-Peeking)."""
    w1 = {r["config"]["name"]: r for r in _load_workload_configs(root / "w1_gsm8k")}
    w2 = {r["config"]["name"]: r for r in _load_workload_configs(root / "w2_math500")}
    w3 = {r["config"]["name"]: r for r in _load_workload_configs(root / "w3_recall4k")}

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.5))

    # (a) Prompt-Protected vs Uniform R-KV on W1 & W2
    ax = axes[0, 0]
    cats = ["W1 r=0.50", "W1 r=0.375", "W2 r=0.50", "W2 r=0.375"]
    unif = [
        100 * w1["evict_rkv_r0p500"]["accuracy"]["avg_at_g"],
        100 * w1["evict_rkv_r0p375"]["accuracy"]["avg_at_g"],
        100 * w2["evict_rkv_r0p500"]["accuracy"]["avg_at_g"],
        100 * w2["evict_rkv_r0p375"]["accuracy"]["avg_at_g"],
    ]
    pprot = [
        100 * w1["evict_rkv_pprot_r0p500"]["accuracy"]["avg_at_g"],
        100 * w1["evict_rkv_pprot_r0p375"]["accuracy"]["avg_at_g"],
        100 * w2["evict_rkv_pprot_r0p500"]["accuracy"]["avg_at_g"],
        100 * w2["evict_rkv_pprot_r0p375"]["accuracy"]["avg_at_g"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(x - w / 2, unif, w, label="Uniform (s=4 sinks only)", color="#ef4444", alpha=0.88)
    b2 = ax.bar(x + w / 2, pprot, w, label="Prompt-protected (R-KV paper)", color="#991b1b")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9.2)
    ax.set_ylim(0, 65)
    ax.set_ylabel("Accuracy avg@4 (%)")
    ax.set_title("(a) Eviction Prompt-Protection Gap (+17 to +34 pts)", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=8.2)
    ax.grid(axis="y", alpha=0.35)
    _clean_spines(ax)

    # (b) TurboQuant QJL Crash & Qwen2.5 DC-Bias FP8 Crash
    ax = axes[0, 1]
    lbls = ["W2 TQ-4\n+QJL", "W2 TQ-4\nMSE-only", "W3 TQ-4\n+QJL", "W3 TQ-4\nMSE-only", "W1 FP8\n(Qwen2.5)", "W2 FP8\n(Qwen3)", "W3 FP8\n(Qwen3)"]
    vals = [
        100 * w2["quant_tq_4b"]["accuracy"]["avg_at_g"],
        100 * w2["quant_tq_4b_mse"]["accuracy"]["avg_at_g"],
        100 * w3["quant_tq_4b"]["accuracy"]["avg_at_g"],
        100 * w3["quant_tq_4b_mse"]["accuracy"]["avg_at_g"],
        100 * w1["quant_fp8"]["accuracy"]["avg_at_g"],
        100 * w2["quant_fp8"]["accuracy"]["avg_at_g"],
        100 * w3["quant_fp8"]["accuracy"]["avg_at_g"],
    ]
    colors = ["#06b6d4", "#0e7490", "#06b6d4", "#0e7490", "#f97316", "#0f172a", "#0f172a"]
    x = np.arange(len(lbls))
    bars = ax.bar(x, vals, width=0.62, color=colors)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.3)
    ax.set_ylim(0, 78)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(b) Uniform TurboQuant QJL Crash & Qwen2.5 FP8 Bias Cliff", fontsize=10.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.35)
    _clean_spines(ax)

    # (c) W2 OOD Calibration & Pre-RoPE vs Post-RoPE SVD (m=0.375)
    ax = axes[1, 0]
    lbls_c = ["Palu\nIn-Dom", "Palu\nWikiText\nOOD", "Post-RoPE\nSVD", "SWAN\nIn-Dom", "SWAN\nWikiText\nOOD", "Unrot\nTop-k"]
    cfgs_c = [
        w2["lowrank_palu_r0p375"],
        w2["lowrank_palu_ood_r0p375"],
        w2["lowrank_postrope_r0p375"],
        w2["prune_swan_k0p3125"],
        w2["prune_swan_ood_k0p3125"],
        w2["prune_unrot_k0p3125"],
    ]
    vals_c = [100 * r["accuracy"]["avg_at_g"] for r in cfgs_c]
    mis_c = [100 * r["drift_seq_health"]["mis_mean_lr_lt_0.2"] for r in cfgs_c]
    cols_c = ["#7c3aed", "#c4b5fd", "#92400e", "#16a34a", "#4ade80", "#86efac"]
    x = np.arange(len(lbls_c))
    bars = ax.bar(x, vals_c, width=0.6, color=cols_c)
    for bar, v, m in zip(bars, vals_c, mis_c):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.3, f"{v:.1f}%\n(MIS {m:.0f}%)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls_c, fontsize=8.6)
    ax.set_ylim(0, 72)
    ax.set_ylabel("W2 MATH-500 avg@4 (%)")
    ax.set_title("(c) OOD Calibration & Pre-RoPE Ablation (W2, m=0.375)", fontsize=10.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.35)
    _clean_spines(ax)

    # (d) W3 4K Recall Query-Peeking Illusion (+46 to +58 pts!)
    ax = axes[1, 1]
    cats_d = ["R-KV r=0.375", "R-KV r=0.250"]
    q_ag = [100 * w3["evict_rkv_r0p375"]["accuracy"]["avg_at_g"], 100 * w3["evict_rkv_r0p250"]["accuracy"]["avg_at_g"]]
    q_aw = [100 * w3["evict_rkv_qaware_r0p375"]["accuracy"]["avg_at_g"], 100 * w3["evict_rkv_qaware_r0p250"]["accuracy"]["avg_at_g"]]
    x = np.arange(len(cats_d))
    w = 0.34
    b1 = ax.bar(x - w / 2, q_ag, w, label="Query-Agnostic (fair prefill)", color="#dc2626")
    b2 = ax.bar(x + w / 2, q_aw, w, label="Query-Aware (peeks at question)", color="#fecaca", edgecolor="#991b1b", lw=1.4)
    dense_w3 = 100 * w3["dense_bf16"]["accuracy"]["avg_at_g"]
    ax.axhline(dense_w3, color="#111827", ls="--", lw=1.4, label=f"Dense bf16 ({dense_w3:.1f}%)")
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#991b1b")
    for bar in b2:
        h = bar.get_height()
        # Place cleanly INSIDE top of bar so it never collides with the 66.0% dashed dense line!
        ax.text(bar.get_x() + bar.get_width() / 2, h - 2.4, f"{h:.1f}%", ha="center", va="top", fontsize=9.5, fontweight="bold", color="#7f1d1d")
    ax.set_xticks(x)
    ax.set_xticklabels(cats_d, fontsize=9.5)
    ax.set_ylim(0, 88)
    ax.set_ylabel("W3 4K Recall Overall Accuracy (%)")
    ax.set_title("(d) W3 4K Recall Query-Peeking Illusion (+46 to +58 pts)", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper center", ncol=2)
    ax.grid(axis="y", alpha=0.35)
    _clean_spines(ax)

    fig.suptitle("cache-and-pray — Key Mechanistic & Methodological Ablations", fontsize=14.0, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fig6_rlvr_posttraining(root: Path, out_path: Path) -> None:
    """Fig 6: 2x2 RLVR & Post-Training Impact Audit (Eff/GB, 80/20 IcePop Lobotomy, Geo-RS, Ghost Tokens)."""
    audit_path = root / "rlvr_posttraining_audit.json"
    if not audit_path.exists():
        return
    audit = json.loads(audit_path.read_text())
    w2 = audit["w2_math500"]
    w1 = audit["w1_gsm8k"]

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.8))

    # --- (a) Effective On-Policy RL Samples per GB of KV Cache: (1 / M_eff) * Token_ESS ---
    ax = axes[0, 0]
    eff_specs = [
        ("quant_kivi_int3", "KIVI\nINT3\n(0.27×)", "#1d4ed8"),
        ("quant_kivi_int4", "KIVI\nINT4\n(0.33×)", "#2563eb"),
        ("quant_fp8", "FP8\nE4M3\n(0.52×)", "#0f172a"),
        ("lowrank_palu_r0p375", "Palu\n0.375\n(0.39×)", "#7c3aed"),
        ("evict_rkv_pprot_r0p500", "R-KV\npprot .50\n(0.53×)", "#b91c1c"),
        ("evict_rkv_pprot_r0p375", "R-KV\npprot .38\n(0.42×)", "#dc2626"),
        ("quant_tq_4b_mse", "TQ-4\nMSE\n(0.28×)", "#0e7490"),
        ("prune_swan_k0p3125", "SWAN\n0.375\n(0.39×)", "#16a34a"),
    ]
    x = np.arange(len(eff_specs))
    eff_vals = [w2[k]["eff_samples_per_gb"] for k, _, _ in eff_specs]
    eff_cols = [c for _, _, c in eff_specs]
    ax.axhspan(0.0, 1.0, color="#fee2e2", alpha=0.45, zorder=0)
    ax.axhline(1.0, color="#111827", ls="--", lw=1.5, zorder=4)
    bars = ax.bar(x, eff_vals, width=0.62, color=eff_cols, edgecolor="#111827", lw=0.7, zorder=3)
    for bar, v in zip(bars, eff_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.08,
            f"{v:.2f}×",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#111827" if v >= 1.0 else "#991b1b",
        )
    ax.annotate(
        "Dense bf16 = 1.00×  (red zone = worse than dense)",
        xy=(5.5, 1.0),
        xytext=(7.42, 1.62),
        ha="right",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#fecaca", alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.1, connectionstyle="arc3,rad=-0.12"),
        zorder=5,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in eff_specs], fontsize=7.8)
    ax.set_ylim(0, 4.25)
    ax.set_ylabel("Effective RL Samples / GB  [(1 / M_eff) × ESS]", fontsize=9.5, fontweight="bold")
    ax.set_title("(a) Net Effective RL Samples per GB of KV VRAM (W2)", fontsize=10.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.35, zorder=1)
    _clean_spines(ax)

    # --- (b) 80/20 Rule Lobotomy: IcePop [0.5, 2.0] Drop Rate on Learning Tokens (W2) ---
    ax = axes[0, 1]
    b_specs = [
        ("quant_kivi_int4", "Quant:\nKIVI INT4\n(0.31×)"),
        ("lowrank_palu_r0p375", "Low-Rank:\nPalu 0.375\n(0.38×)"),
        ("evict_rkv_pprot_r0p375", "Eviction:\nR-KV pprot\n(0.38×)"),
        ("prune_swan_k0p3125", "Pruning:\nSWAN 0.375\n(0.38×)"),
    ]
    xb = np.arange(len(b_specs))
    wb = 0.25
    t20_ip = [100 * w2[k]["top20_h_icepop_drop"] for k, _ in b_specs]
    h1_ip = [100 * w2[k]["high_h_ge_1_icepop_drop"] for k, _ in b_specs]
    piv_ip = [100 * w2[k]["pivot_icepop_drop"] for k, _ in b_specs]
    b1 = ax.bar(xb - wb, t20_ip, wb, label="Top-20% entropy (80/20 rule)", color="#475569", zorder=3)
    b2 = ax.bar(xb, h1_ip, wb, label="High-H reasoning forks (H ≥ 1.0)", color="#dc2626", zorder=3)
    b3 = ax.bar(xb + wb, piv_ip, wb, label="Self-correction pivots (Wait/Check)", color="#d97706", zorder=3)
    for bars_g in (b1, b2, b3):
        for bar in bars_g:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in b_specs], fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, 54)
    ax.set_ylabel("Tokens Masked Out by IcePop [0.5, 2.0] (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("(b) 80/20 Rule Lobotomy: Learning Tokens Killed by IcePop (W2)", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.35, zorder=0)
    _clean_spines(ax)

    # --- (c) Sequence-Level Trust-Region Survival (verl Geo-RS +-1%) across W2 & W1 ---
    ax = axes[1, 0]
    c_specs = [
        ("dense_bf16", "Dense\nbf16"),
        ("quant_fp8", "FP8\nE4M3"),
        ("quant_kivi_int4", "KIVI\nINT4"),
        ("quant_kivi_int3", "KIVI\nINT3"),
        ("lowrank_palu_r0p375", "Palu\n0.375"),
        ("evict_rkv_pprot_r0p375", "R-KV\npprot"),
        ("prune_swan_k0p3125", "SWAN\n0.375"),
    ]
    xc = np.arange(len(c_specs))
    wc = 0.36
    g_w2 = [100 * w2[k]["geors_1pct_survival"] for k, _ in c_specs]
    g_w1 = [100 * w1[k]["geors_1pct_survival"] for k, _ in c_specs]
    bc1 = ax.bar(xc - wc / 2, g_w2, wc, label="W2: 3K <think> MATH-500 (Qwen3-1.7B)", color="#1e3a8a", zorder=3)
    bc2 = ax.bar(xc + wc / 2, g_w1, wc, label="W1: Short-CoT GSM8K (Qwen2.5-1.5B)", color="#93c5fd", edgecolor="#1e3a8a", lw=0.8, zorder=3)
    for bars_g in (bc1, bc2):
        for bar in bars_g:
            h = bar.get_height()
            lbl_s = f"{h:.0f}%" if (h == 0 or h >= 99.95 or (10 <= h < 99.5)) else f"{h:.1f}%"
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, lbl_s, ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in c_specs], fontsize=8.6, fontweight="bold")
    ax.set_ylim(0, 122)
    ax.set_ylabel("Rollouts Surviving Geo-RS |mean log ρ| ≤ 0.01 (%)", fontsize=9.3, fontweight="bold")
    ax.set_title("(c) Sequence-Level Trust Region Survival (verl Geo-RS ±1%)", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.35, zorder=0)
    _clean_spines(ax)

    # --- (d) One-Sided Left-Tail "Ghost Tokens" (rho < 0.05) vs Right Tail (rho > 20) on W2 ---
    ax = axes[1, 1]
    d_specs = [
        ("quant_kivi_int4", "KIVI\nINT4"),
        ("quant_kivi_int3", "KIVI\nINT3"),
        ("lowrank_palu_r0p375", "Palu\n0.375"),
        ("prune_swan_k0p3125", "SWAN\n0.375"),
        ("evict_rkv_pprot_r0p375", "R-KV\npprot"),
    ]
    xd = np.arange(len(d_specs))
    wd = 0.36
    g_neg = [100 * w2[k]["ghost_neg_lt_m3"] for k, _ in d_specs]
    g_pos = [100 * w2[k]["ghost_pos_gt_p3"] for k, _ in d_specs]
    g_per = [w2[k]["ghost_neg_per_rollout"] for k, _ in d_specs]
    bd1 = ax.bar(xd - wd / 2, g_neg, wd, label="Left tail: log ρ < -3  (ρ < 0.05, ghost tokens)", color="#b91c1c", zorder=3)
    bd2 = ax.bar(xd + wd / 2, g_pos, wd, label="Right tail: log ρ > +3  (ρ > 20)", color="#0284c7", zorder=3)
    for bar, v, per_r in zip(bd1, g_neg, g_per):
        top_s = f"{v:.3f}%" if v < 0.05 else f"{v:.2f}%"
        sub_s = f"(~{per_r:.1f}/seq)" if per_r >= 0.1 else "(~0/seq)"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.035,
            f"{top_s}\n{sub_s}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#7f1d1d",
        )
    for bar, v in zip(bd2, g_pos):
        if v >= 0.005:
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.3f}%", ha="center", va="bottom", fontsize=7.2, color="#0369a1")
    ax.text(
        0.04,
        1.12,
        "44×–84× skewed to the lower tail\n(DAPO Clip-Higher & upper TIS miss this)",
        ha="left",
        va="top",
        fontsize=8.3,
        style="italic",
        color="#374151",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f9fafb", edgecolor="#d1d5db"),
        zorder=5,
    )
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl in d_specs], fontsize=9.0, fontweight="bold")
    ax.set_ylim(0, 1.85)
    ax.set_ylabel("Share of All Generated Tokens (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("(d) Extreme Drift is One-Sided Left-Tail Ghost Tokens (W2)", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.35, zorder=0)
    _clean_spines(ax)

    fig.suptitle(
        "What KV Compression Actually Does to RLVR Post-Training",
        fontsize=14.8,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.938,
        "Derived from raw per-token logs across W2 MATH-500 (3K <think>, Qwen3-1.7B) & W1 GSM8K (Qwen2.5-1.5B)",
        ha="center",
        fontsize=10.0,
        color="#4b5563",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def write_markdown_table(rows: list[dict], out_path: Path) -> None:
    """Write clean left-aligned Markdown results summary table with CSR-8b, exact M_eff, and 32g loops."""
    lines = [
        "| Config | Family | `m_comp` | `CSR-8b` | `M_eff` | `avg@G` | `Δ (p)` | `pass@G` | `greedy` | `C→W` | `k3 KL` | `clip(±0.2)` | `p99 |log ρ|` | `IcePop` | `Fork ×` | `Exact KL` | `32g Loop` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    rows_sorted = sorted(rows, key=lambda r: (r["config"]["family"], -r["memory"]["m_comp"], r["config"]["name"]))
    for r in rows_sorted:
        c = r["config"]
        mem = r["memory"]
        acc = r["accuracy"]
        dr = r["drift_overall"]
        fk = r["drift_stratified"]["fork_vulnerability"]["clip_0.2_multiplier"]
        pv = r.get("paired_vs_dense", {})
        bs = pv.get("bootstrap_avg_at_g")
        cw = pv.get("greedy_transitions", {}).get("c_to_w_rate")
        ekl = r.get("mode2_teacher_forced", {}).get("exact_forward_kl_mean")
        csr = f"{mem['m_comp_csr8']:.3f}" if mem.get("m_comp_csr8") is not None else "—"
        if bs:
            pstr = f"{bs['p_value']:.3f}" if bs["p_value"] >= 0.001 else "<1e-3"
            dp_s = f"{100*bs['diff']:+.2f} ({pstr})"
        else:
            dp_s = "—"
        cw_s = f"{100*cw:.1f}%" if cw is not None else "—"
        ekl_s = f"{ekl:.4f}" if ekl is not None else "—"
        l32 = acc.get("repetition_loop_32g_rate")
        l32_s = f"{100*l32:.1f}%" if l32 is not None else f"{100*acc['repetition_loop_rate']:.1f}%"
        lines.append(
            f"| `{c['name']}` | {c['family']} | `{mem['m_comp']:.3f}` | `{csr}` | `{mem['m_eff_mean']:.3f}` | "
            f"`{100*acc['avg_at_g']:.2f}%` | `{dp_s}` | `{100*acc['pass_at_g']:.1f}%` | `{100*acc['greedy_at_1']:.1f}%` | "
            f"`{cw_s}` | `{dr['k3_kl']:.4f}` | `{100*dr['clip_0.2']:.2f}%` | `{dr['p99_abs_log_rho']:.3f}` | "
            f"`{100*dr['icepop_0.5_2.0']:.1f}%` | `{fk:.1f}×` | `{ekl_s}` | `{l32_s}` |"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs-root", required=True, help="Root folder containing w1_gsm8k/, w2_math500/, w3_recall4k/")
    ap.add_argument("--plots-dir", required=True)
    args = ap.parse_args()

    root = Path(args.outputs_root)
    pdir = Path(args.plots_dir)
    pdir.mkdir(parents=True, exist_ok=True)

    wl_dirs = {
        "W1: GSM8K (Qwen2.5-1.5B)": root / "w1_gsm8k",
        "W2: MATH-500 <think> (Qwen3-1.7B)": root / "w2_math500",
        "W3: 4K Recall (Qwen3-1.7B)": root / "w3_recall4k",
    }
    plot_fig0_flagship_4way(root, pdir / "fig0_flagship_4way.png")
    plot_fig1_dual_pareto(wl_dirs, pdir / "fig1_dual_pareto.png")
    plot_fig5_ablations(root, pdir / "fig5_ablations.png")
    plot_fig6_rlvr_posttraining(root, pdir / "fig6_rlvr_posttraining.png")

    for tag, wl_dir in [("w1_gsm8k", root / "w1_gsm8k"), ("w2_math500", root / "w2_math500"), ("w3_recall4k", root / "w3_recall4k")]:
        rows = _load_workload_configs(wl_dir)
        if not rows:
            continue
        write_markdown_table(rows, pdir / f"table_{tag}.md")
        plot_fig2_damage_fingerprints(rows, tag, pdir / f"fig2_fingerprints_{tag}.png")
        plot_fig3_mode2_trajectory(rows, tag, pdir / f"fig3_mode2_{tag}.png")
        plot_fig4_layer_heatmap(rows, tag, pdir / f"fig4_layers_{tag}.png")

    print(f"Saved flagship fig0 + all 6 figures and Markdown tables to {pdir}")


if __name__ == "__main__":
    main()
