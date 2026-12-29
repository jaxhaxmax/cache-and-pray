"""Generate all 5 marquee publication-grade figures + Markdown summary tables from benchmark outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Consistent color & marker palette across all figures
METHOD_STYLE = {
    "evict_rkv": dict(label="Eviction: R-KV (uniform s=4)", color="#d62728", marker="o", ls="-", mfc="#d62728"),
    "evict_rkv_pprot": dict(label="Eviction: R-KV (prompt-protected)", color="#8b0000", marker="o", ls="--", mfc="white"),
    "evict_h2o": dict(label="Eviction: H2O (clean)", color="#ff9896", marker="o", ls=":", mfc="#ff9896"),
    "quant_kivi": dict(label="Quant: KIVI (G=32)", color="#1f77b4", marker="s", ls="-", mfc="#1f77b4"),
    "quant_turboquant": dict(label="Quant: TurboQuant (+1b QJL)", color="#17becf", marker="D", ls="-", mfc="#17becf"),
    "quant_turboquant_mse": dict(label="Quant: TurboQuant (MSE only)", color="#0b7285", marker="D", ls="--", mfc="white"),
    "quant_fp8": dict(label="Quant: FP8 E4M3", color="#003f5c", marker="*", ls="None", mfc="#003f5c"),
    "lowrank_palu": dict(label="Low-Rank: Palu G-LRD (pre-RoPE)", color="#9467bd", marker="^", ls="-", mfc="#9467bd"),
    "lowrank_perhead": dict(label="Low-Rank: Per-Head (pre-RoPE)", color="#c5b0d5", marker="^", ls="--", mfc="#c5b0d5"),
    "lowrank_postrope": dict(label="Low-Rank: Post-RoPE SVD", color="#8c564b", marker="v", ls=":", mfc="#8c564b"),
    "prune_swan": dict(label="Coord Pruning: SWAN (1b bitmap)", color="#2ca02c", marker="P", ls="-", mfc="#2ca02c"),
    "prune_unrotated": dict(label="Coord Pruning: Unrotated", color="#98df8a", marker="P", ls="--", mfc="#98df8a"),
}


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


def plot_fig1_dual_pareto(workload_dirs: dict[str, Path], out_path: Path) -> None:
    """Fig 1: 2 x N Dual Pareto Frontier (Accuracy & Drift vs Effective KV Bytes m_comp)."""
    available = [(k, _load_workload_configs(v)) for k, v in workload_dirs.items()]
    available = [(k, rows) for k, rows in available if rows]
    if not available:
        return

    n_cols = len(available)
    fig, axes = plt.subplots(2, n_cols, figsize=(5.8 * n_cols, 8.8), squeeze=False)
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
            ax_acc.axhline(100 * dense["accuracy"]["avg_at_g"], color="black", ls="--", lw=1.4, label="Dense bf16 ceiling")
        if slide:
            ax_acc.axhline(100 * slide["accuracy"]["avg_at_g"], color="gray", ls=":", lw=1.4, label="Sliding window floor (m=0)")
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
        ax_acc.grid(alpha=0.25)

        # Bottom row: Off-Policy Clip Rate (|rho - 1| > 0.2) vs m_comp
        ax_dr = axes[1, col]
        if dense:
            ax_dr.axhline(
                100 * dense["drift_overall"]["clip_0.2"], color="black", ls="--", lw=1.4, label="bf16 numerical noise floor"
            )
        for key in order:
            items = grouped.get(key)
            if not items:
                continue
            st = METHOD_STYLE[key]
            xs = [x["memory"]["m_comp"] for x in items]
            ys = [100 * x["drift_overall"]["clip_0.2"] for x in items]
            ms = 11.5 if key == "quant_fp8" else 6.8
            ax_dr.plot(
                xs, ys, label=st["label"], color=st["color"], marker=st["marker"],
                mfc=st["mfc"], mew=1.6, ls=st["ls"], lw=2.0, ms=ms,
            )
        ax_dr.set_title("Off-Policy Drift (PPO Clip ±0.2 %) vs KV Bytes", fontsize=11)
        ax_dr.set_xlabel("Effective KV Bytes Ratio (m_comp vs dense bf16)")
        ax_dr.set_ylabel("Tokens Out-of-Clip |ρ - 1| > 0.2 (%)")
        ax_dr.set_xlim(0.08, 0.62)
        ax_dr.grid(alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, 0.995))
    plt.tight_layout(rect=[0, 0, 1, 0.915])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_fig2_damage_fingerprints(rows: list[dict], title: str, out_path: Path) -> None:
    """Fig 2: 2x2 Damage Fingerprints (Fork Penalty, Spikiness, Entropy Shift, Position Growth)."""
    if not rows:
        return
    grouped = _group_by_series(rows)
    by_name = {r["config"]["name"]: r for r in rows}

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))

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
        ax.bar(x - w / 2, low_vals, w, label="Low-H (<0.2, rote)", color="#2ca02c")
        ax.bar(x + w / 2, high_vals, w, label="High-H (≥1.0, reasoning forks)", color="#d62728")
        ax.set_xticks(x)
        ax.set_xticklabels([short_lbl.get(n, n) for n in present], fontsize=8.5)
        ax.set_ylabel("Out-of-Clip Tokens (%)")
        ax.set_title("(a) High-Entropy Reasoning Fork Penalty (~0.26–0.38× KV)")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)

    # (b) Tail Spikiness: p99 |log rho| vs median |log rho|
    ax = axes[0, 1]
    for key in ["quant_kivi", "quant_turboquant_mse", "quant_turboquant", "lowrank_palu", "prune_swan", "evict_rkv_pprot", "evict_rkv"]:
        items = grouped.get(key)
        if not items:
            continue
        st = METHOD_STYLE[key]
        xs = [x["drift_overall"]["median_abs_log_rho"] for x in items]
        ys = [x["drift_overall"]["p99_abs_log_rho"] for x in items]
        ax.plot(xs, ys, label=st["label"], color=st["color"], marker=st["marker"], mfc=st["mfc"], mew=1.5, ls=st["ls"], lw=2.0)
    ax.set_xlabel("Median |log ρ| (typical token error)")
    ax.set_ylabel("p99 |log ρ| (tail spike severity)")
    ax.set_title("(b) Uniform Noise vs Landmine Spikes")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)

    # (c) Entropy Shift (H_comp - H_dense) vs m_comp
    ax = axes[1, 0]
    ax.axhline(0.0, color="black", ls="--", lw=1.2)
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
    ax.set_title("(c) Entropy Shift (>0 Smearing / <0 Collapse)")
    ax.grid(alpha=0.25)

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
        ax.set_xticklabels([l.replace("pos_", "") for l in labels], fontsize=8.5)
    ax.set_xlabel("Generated Token Position Bin")
    ax.set_ylabel("Out-of-Clip Tokens (%)")
    ax.set_title("(d) Drift Accumulation vs Reasoning Depth")
    ax.legend(fontsize=7.2)
    ax.grid(alpha=0.25)

    fig.suptitle(f"KV Compression Damage Fingerprints — {title}", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_fig3_mode2_trajectory(rows: list[dict], title: str, out_path: Path) -> None:
    """Fig 3: Mode 2 Matched-Prefix Exact KL (log-scale) + First-Divergence + C->W Regression."""
    valid = [r for r in rows if r.get("mode2_teacher_forced", {}).get("n_tokens", 0) > 0]
    if not valid:
        return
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

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2))

    # Panel 0: Exact Full-Vocab Forward KL (log scale exposes 47x-86x separation!)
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
    ax.set_title("Matched-Prefix Exact KL\n(Zero Trajectory Confounding)", fontsize=10.5)
    ax.grid(True, which="both", alpha=0.22)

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
    ax.set_title("Steps Until Greedy Argmax First Flips\n(Higher = More Faithful)", fontsize=10.5)
    ax.grid(alpha=0.25)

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
    ax.set_title("C→W Breakage Rate on\nDense-Correct Prompts", fontsize=10.5)
    ax.grid(alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, 0.935))
    fig.suptitle(f"Matched-Prefix Trajectory Audit (Mode 2) — {title}", fontsize=12.5, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.83])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_fig4_layer_heatmap(rows: list[dict], title: str, out_path: Path) -> None:
    """Fig 4: Layer x Paradigm Relative Attention-Output L2 Error Heatmap."""
    probed = [r for r in rows if r.get("layer_probe", {}).get("n_probes", 0) > 0]
    if not probed:
        return

    # Order from cleanest to most distorted
    probed.sort(key=lambda r: r["layer_probe"]["mean_attn_out_rel_l2"])
    names = [f"{r['config']['name']}  (mean={r['layer_probe']['mean_attn_out_rel_l2']:.3f})" for r in probed]
    mat = np.array([r["layer_probe"]["layer_attn_out_rel_l2"] for r in probed], dtype=np.float64)

    from matplotlib.colors import PowerNorm

    fig, ax = plt.subplots(figsize=(12.5, max(3.8, 0.78 * len(names) + 1.5)))
    im = ax.imshow(mat, aspect="auto", cmap="magma", norm=PowerNorm(gamma=0.5, vmin=0.0, vmax=float(mat.max())))
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xticks(range(0, mat.shape[1], 2))
    ax.set_xlabel("Transformer Layer Index (Qwen3-1.7B, 28 Layers)")
    ax.set_title(f"Per-Layer Attention Output Relative L2 Error — {title}", fontsize=12, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("||O_comp - O_dense||_2 / ||O_dense||_2")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_fig5_ablations(root: Path, out_path: Path) -> None:
    """Fig 5: 4-Panel Bombshell Ablation Strip (Prompt-Protection, QJL/FP8, OOD/RoPE, Query-Peeking)."""
    w1 = {r["config"]["name"]: r for r in _load_workload_configs(root / "w1_gsm8k")}
    w2 = {r["config"]["name"]: r for r in _load_workload_configs(root / "w2_math500")}
    w3 = {r["config"]["name"]: r for r in _load_workload_configs(root / "w3_recall4k")}

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4))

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
    b1 = ax.bar(x - w / 2, unif, w, label="Uniform (s=4 sinks only)", color="#d62728", alpha=0.85)
    b2 = ax.bar(x + w / 2, pprot, w, label="Prompt-protected (R-KV paper)", color="#8b0000")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylim(0, 64)
    ax.set_ylabel("Accuracy avg@4 (%)")
    ax.set_title("(a) Eviction Prompt-Protection Gap (+17 to +34 pts)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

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
    colors = ["#17becf", "#0b7285", "#17becf", "#0b7285", "#ff7f0e", "#003f5c", "#003f5c"]
    x = np.arange(len(lbls))
    bars = ax.bar(x, vals, width=0.62, color=colors)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8)
    ax.set_ylim(0, 78)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(b) Uniform TurboQuant QJL Crash & Qwen2.5 FP8 Bias Cliff", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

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
    cols_c = ["#9467bd", "#c5b0d5", "#8c564b", "#2ca02c", "#74c476", "#a1d99b"]
    x = np.arange(len(lbls_c))
    bars = ax.bar(x, vals_c, width=0.6, color=cols_c)
    for bar, v, m in zip(bars, vals_c, mis_c):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%\n(MIS {m:.0f}%)", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls_c, fontsize=8.5)
    ax.set_ylim(0, 72)
    ax.set_ylabel("W2 MATH-500 avg@4 (%)")
    ax.set_title("(c) OOD Calibration & Pre-RoPE Ablation (W2, m=0.375)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # (d) W3 4K Recall Query-Peeking Illusion (+58 pts!)
    ax = axes[1, 1]
    cats_d = ["R-KV r=0.375", "R-KV r=0.250"]
    q_ag = [100 * w3["evict_rkv_r0p375"]["accuracy"]["avg_at_g"], 100 * w3["evict_rkv_r0p250"]["accuracy"]["avg_at_g"]]
    q_aw = [100 * w3["evict_rkv_qaware_r0p375"]["accuracy"]["avg_at_g"], 100 * w3["evict_rkv_qaware_r0p250"]["accuracy"]["avg_at_g"]]
    x = np.arange(len(cats_d))
    w = 0.34
    b1 = ax.bar(x - w / 2, q_ag, w, label="Query-Agnostic (fair prefill)", color="#d62728")
    b2 = ax.bar(x + w / 2, q_aw, w, label="Query-Aware (peeks at question)", color="#ff9896", edgecolor="#8b0000", lw=1.4)
    ax.axhline(100 * w3["dense_bf16"]["accuracy"]["avg_at_g"], color="black", ls="--", lw=1.2, label="Dense bf16 (66.0%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(cats_d, fontsize=9.5)
    ax.set_ylim(0, 88)
    ax.set_ylabel("W3 4K Recall Overall Accuracy (%)")
    ax.set_title("(d) W3 4K Recall Query-Peeking Illusion (+46 to +58 pts)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8, loc="upper center", ncol=2)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("KV-Compress-Bench — Key Mechanistic & Methodological Ablations", fontsize=13.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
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
    plot_fig1_dual_pareto(wl_dirs, pdir / "fig1_dual_pareto.png")
    plot_fig5_ablations(root, pdir / "fig5_ablations.png")

    for tag, wl_dir in [("w1_gsm8k", root / "w1_gsm8k"), ("w2_math500", root / "w2_math500"), ("w3_recall4k", root / "w3_recall4k")]:
        rows = _load_workload_configs(wl_dir)
        if not rows:
            continue
        write_markdown_table(rows, pdir / f"table_{tag}.md")
        plot_fig2_damage_fingerprints(rows, tag, pdir / f"fig2_fingerprints_{tag}.png")
        plot_fig3_mode2_trajectory(rows, tag, pdir / f"fig3_mode2_{tag}.png")
        plot_fig4_layer_heatmap(rows, tag, pdir / f"fig4_layers_{tag}.png")

    print(f"Saved all 5 figures and Markdown tables to {pdir}")


if __name__ == "__main__":
    main()
