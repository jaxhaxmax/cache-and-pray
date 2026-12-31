"""Compute RLVR & post-training metrics from raw per-token logs (tokens.npz + rollouts.jsonl).

Outputs:
  - results/rlvr_posttraining_metrics.json (compact summary committed to repo for $0 plot reproduction)
  - docs/plots/table_rlvr_posttraining.md  (clean Markdown summary table)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

W2_FOCUS = [
    "dense_bf16",
    "quant_fp8",
    "quant_kivi_int8",
    "quant_kivi_int4",
    "quant_kivi_int3",
    "quant_kivi_int2",
    "quant_tq_4b_mse",
    "quant_tq_4b",
    "lowrank_palu_r0p500",
    "lowrank_palu_r0p375",
    "lowrank_palu_ood_r0p375",
    "evict_rkv_pprot_r0p500",
    "evict_rkv_pprot_r0p375",
    "evict_rkv_r0p375",
    "prune_swan_k0p500",
    "prune_swan_k0p3125",
    "prune_swan_ood_k0p3125",
]

W1_FOCUS = [
    "dense_bf16",
    "quant_fp8",
    "quant_kivi_int4",
    "quant_kivi_int3",
    "quant_kivi_int2",
    "lowrank_palu_r0p500",
    "lowrank_palu_r0p375",
    "evict_rkv_pprot_r0p500",
    "evict_rkv_pprot_r0p375",
    "evict_rkv_r0p375",
    "prune_swan_k0p500",
    "prune_swan_k0p3125",
]


def _analyze_config(cdir: Path, include_levels: bool = False) -> dict:
    summ = json.loads((cdir / "summary.json").read_text())
    rows = [json.loads(l) for l in (cdir / "rollouts.jsonl").read_text().splitlines() if l.strip()]
    z = np.load(cdir / "tokens.npz")

    lr_all = z["log_rho"].astype(np.float64)
    rid_all = z["rollout_id"].astype(np.int64)
    dh_all = z["dense_entropy"].astype(np.float64)
    is_think_all = z["is_think"].astype(bool)
    is_pivot_all = z["is_pivot"].astype(bool)

    sampled_rows = [r for r in rows if not r["is_greedy"]]
    sids = sorted(r["rollout_id"] for r in sampled_rows)
    sm = np.isin(rid_all, sids)

    lr = lr_all[sm]
    rid = rid_all[sm]
    dh = dh_all[sm]
    is_think = is_think_all[sm]
    is_pivot = is_pivot_all[sm]
    rho = np.exp(np.clip(lr, -20.0, 20.0))

    # Per-sequence sum & length-normalized geometric mean log-ratio
    max_rid = max(sids) + 1
    seq_sum = np.bincount(rid, weights=lr, minlength=max_rid)[sids]
    seq_cnt = np.maximum(1, np.bincount(rid, minlength=max_rid)[sids])
    seq_mean = seq_sum / seq_cnt
    s_gspo = np.exp(np.clip(seq_mean, -20.0, 20.0))

    # Stabilized sequence-level Kish ESS of prod_t rho_t = exp(sum log rho)
    m_max = float(np.max(seq_sum))
    w_seq = np.exp(seq_sum - m_max)
    seq_ess = float((np.sum(w_seq) ** 2) / max(1e-12, len(w_seq) * np.sum(w_seq ** 2)))

    # 80/20 rule (Wang et al., NeurIPS 2025): top 20% highest-entropy tokens vs bottom 80%
    h80 = float(np.percentile(dh, 80))
    top20 = dh >= h80
    bot80 = ~top20
    h1 = dh >= 1.0

    # Lower vs upper PPO clip and one-sided left/right extreme ghost tokens (|log rho| > 3 -> >20x mismatch)
    clip_lo = float(np.mean(rho < 0.8))
    clip_hi = float(np.mean(rho > 1.2))
    ghost_neg = float(np.mean(lr < -3.0))
    ghost_pos = float(np.mean(lr > 3.0))
    mean_gen_len = float(np.mean([r["gen_len"] for r in sampled_rows]))

    # Active GRPO groups (G=4, 0 < correct < G)
    by_prompt: dict[int, list[dict]] = {}
    for r in sampled_rows:
        by_prompt.setdefault(r["prompt_idx"], []).append(r)

    active_groups, all_wrong, all_right = 0, 0, 0
    pos_rids, neg_rids = [], []
    pos_lens, neg_lens = [], []
    for grp in by_prompt.values():
        c = sum(1 for r in grp if r["is_correct"])
        if c == 0:
            all_wrong += 1
        elif c == len(grp):
            all_right += 1
        else:
            active_groups += 1
            for r in grp:
                if r["is_correct"]:
                    pos_rids.append(r["rollout_id"])
                    pos_lens.append(r["gen_len"])
                else:
                    neg_rids.append(r["rollout_id"])
                    neg_lens.append(r["gen_len"])

    if pos_rids and neg_rids:
        pm = np.isin(rid_all, pos_rids)
        nm = np.isin(rid_all, neg_rids)
        plr, nlr = lr_all[pm], lr_all[nm]
        prho, nrho = np.exp(np.clip(plr, -20.0, 20.0)), np.exp(np.clip(nlr, -20.0, 20.0))
        grpo_active = {
            "active_groups": active_groups,
            "all_wrong_groups": all_wrong,
            "all_right_groups": all_right,
            "pos_clip_0.2": float(np.mean(np.abs(prho - 1.0) > 0.2)),
            "neg_clip_0.2": float(np.mean(np.abs(nrho - 1.0) > 0.2)),
            "pos_mean_log_rho": float(np.mean(plr)),
            "neg_mean_log_rho": float(np.mean(nlr)),
            "pos_ghost_neg_rate": float(np.mean(plr < -3.0)),
            "neg_ghost_neg_rate": float(np.mean(nlr < -3.0)),
            "pos_mean_len": float(np.mean(pos_lens)),
            "neg_mean_len": float(np.mean(neg_lens)),
        }
    else:
        grpo_active = {
            "active_groups": active_groups,
            "all_wrong_groups": all_wrong,
            "all_right_groups": all_right,
        }

    m_eff = float(summ["memory"]["m_eff_mean"])
    ess = float(summ["drift_overall"]["ess_ratio_raw"])

    out = {
        "name": summ["config"]["name"],
        "family": summ["config"]["family"],
        "m_comp": float(summ["memory"]["m_comp"]),
        "m_eff": m_eff,
        "avg_at_g": float(summ["accuracy"]["avg_at_g"]),
        "exact_kl": summ.get("mode2_teacher_forced", {}).get("exact_forward_kl_mean"),
        "mean_log_rho": float(np.mean(lr)),
        "mean_gen_len": mean_gen_len,
        "clip_0.2_total": float(np.mean(np.abs(rho - 1.0) > 0.2)),
        "clip_lower_lt_0.8": clip_lo,
        "clip_upper_gt_1.2": clip_hi,
        "clip_lower_over_upper": float(clip_lo / max(1e-9, clip_hi)),
        "ghost_neg_lt_m3": ghost_neg,
        "ghost_pos_gt_p3": ghost_pos,
        "ghost_neg_per_rollout": float(ghost_neg * mean_gen_len),
        "ghost_neg_over_pos": float(ghost_neg / max(1e-9, ghost_pos)),
        "top20_h_clip_0.2": float(np.mean(np.abs(rho[top20] - 1.0) > 0.2)),
        "bot80_h_clip_0.2": float(np.mean(np.abs(rho[bot80] - 1.0) > 0.2)),
        "top20_h_icepop_drop": float(np.mean((rho[top20] < 0.5) | (rho[top20] > 2.0))),
        "high_h_ge_1_clip_0.2": float(np.mean(np.abs(rho[h1] - 1.0) > 0.2)) if np.any(h1) else 0.0,
        "high_h_ge_1_icepop_drop": float(np.mean((rho[h1] < 0.5) | (rho[h1] > 2.0))) if np.any(h1) else 0.0,
        "pivot_clip_0.2": float(np.mean(np.abs(rho[is_pivot] - 1.0) > 0.2)) if np.any(is_pivot) else 0.0,
        "pivot_icepop_drop": float(np.mean((rho[is_pivot] < 0.5) | (rho[is_pivot] > 2.0))) if np.any(is_pivot) else 0.0,
        "think_clip_0.2": float(np.mean(np.abs(rho[is_think] - 1.0) > 0.2)) if np.any(is_think) else 0.0,
        "answer_clip_0.2": float(np.mean(np.abs(rho[~is_think] - 1.0) > 0.2)) if np.any(~is_think) else 0.0,
        "seq_abs_sum_p50": float(np.median(np.abs(seq_sum))),
        "seq_abs_sum_p90": float(np.percentile(np.abs(seq_sum), 90)),
        "seq_mis_c2_survival": float(np.mean(np.abs(seq_sum) <= np.log(2.0))),
        "seq_mis_c8_survival": float(np.mean(np.abs(seq_sum) <= np.log(8.0))),
        "gspo_3e4_4e4_unclipped": float(np.mean((s_gspo >= 1.0 - 3e-4) & (s_gspo <= 1.0 + 4e-4))),
        "geors_1pct_survival": float(np.mean(np.abs(seq_mean) <= 0.01)),
        "token_ess": ess,
        "seq_ess": seq_ess,
        "eff_samples_per_gb": float((1.0 / m_eff) * ess),
        "grpo_active": grpo_active,
    }

    if include_levels:
        by_level = {}
        for lvl in (1, 2, 3, 4, 5):
            lrows = [r for r in sampled_rows if r.get("metadata", {}).get("level") == lvl]
            if not lrows:
                continue
            lrids = [r["rollout_id"] for r in lrows]
            lm = np.isin(rid_all, lrids)
            llr = lr_all[lm]
            lrho = np.exp(np.clip(llr, -20.0, 20.0))
            w = np.clip(lrho, 0.0, 1e4)
            less = float((np.mean(w) ** 2) / max(1e-12, np.mean(w ** 2)))
            bp: dict[int, list[bool]] = {}
            for r in lrows:
                bp.setdefault(r["prompt_idx"], []).append(bool(r["is_correct"]))
            l_act = sum(1 for v in bp.values() if 0 < sum(v) < len(v))
            by_level[f"L{lvl}"] = {
                "acc": float(np.mean([r["is_correct"] for r in lrows])),
                "mean_len": float(np.mean([r["gen_len"] for r in lrows])),
                "clip_0.2": float(np.mean(np.abs(lrho - 1.0) > 0.2)),
                "ghost_neg_lt_m3": float(np.mean(llr < -3.0)),
                "token_ess": less,
                "active_groups": l_act,
            }
        out["by_level"] = by_level

    return out


def _write_markdown(metrics: dict, out_path: Path) -> None:
    lines = [
        "# RLVR & Post-Training Metrics (W2 MATH-500 `<think>` & W1 GSM8K)",
        "",
        "Derived directly from raw per-token `tokens.npz` and `rollouts.jsonl` logs (`$0` local post-processing).",
        "",
        "## W2 MATH-500 (`Qwen3-1.7B`, 3K `<think>`, 600 sampled rollouts / config)",
        "",
        "| Config | `M_eff` | `Eff / GB` | `Geo-RS (±1%)` | `GSPO unclip` | `Top-20% H clip` | `Top-20% IcePop drop` | `H≥1 Fork IcePop drop` | `Pivot IcePop drop` | `Ghost (ρ<0.05)` | `Ghost / rollout` | `<think> / Ans clip` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name in W2_FOCUS:
        r = metrics["w2_math500"].get(name)
        if not r:
            continue
        lines.append(
            f"| `{name}` | `{r['m_eff']:.3f}` | `{r['eff_samples_per_gb']:.2f}×` | "
            f"`{100*r['geors_1pct_survival']:.1f}%` | `{100*r['gspo_3e4_4e4_unclipped']:.1f}%` | "
            f"`{100*r['top20_h_clip_0.2']:.1f}%` | `{100*r['top20_h_icepop_drop']:.2f}%` | "
            f"`{100*r['high_h_ge_1_icepop_drop']:.2f}%` | `{100*r['pivot_icepop_drop']:.2f}%` | "
            f"`{100*r['ghost_neg_lt_m3']:.3f}%` | `{r['ghost_neg_per_rollout']:.1f}` | "
            f"`{100*r['think_clip_0.2']:.1f}% / {100*r['answer_clip_0.2']:.1f}%` |"
        )

    lines += [
        "",
        "## W1 GSM8K (`Qwen2.5-1.5B-Instruct`, short-CoT, 800 sampled rollouts / config)",
        "",
        "| Config | `M_eff` | `Eff / GB` | `Geo-RS (±1%)` | `Seq-MIS(2)` | `Top-20% H clip` | `Top-20% IcePop drop` | `Ghost (ρ<0.05)` | `clip<0.8 / >1.2` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name in W1_FOCUS:
        r = metrics["w1_gsm8k"].get(name)
        if not r:
            continue
        lines.append(
            f"| `{name}` | `{r['m_eff']:.3f}` | `{r['eff_samples_per_gb']:.2f}×` | "
            f"`{100*r['geors_1pct_survival']:.1f}%` | `{100*r['seq_mis_c2_survival']:.1f}%` | "
            f"`{100*r['top20_h_clip_0.2']:.1f}%` | `{100*r['top20_h_icepop_drop']:.2f}%` | "
            f"`{100*r['ghost_neg_lt_m3']:.3f}%` | `{100*r['clip_lower_lt_0.8']:.2f}% / {100*r['clip_upper_gt_1.2']:.2f}%` |"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", default="outputs/all", help="Directory containing raw w1_gsm8k/ and w2_math500/ outputs")
    ap.add_argument("--out-json", default="results/rlvr_posttraining_metrics.json")
    ap.add_argument("--out-md", default="docs/plots/table_rlvr_posttraining.md")
    args = ap.parse_args()

    raw = Path(args.raw_root)
    metrics = {"w2_math500": {}, "w1_gsm8k": {}}

    for name in W2_FOCUS:
        cdir = raw / "w2_math500" / "configs" / name
        if (cdir / "tokens.npz").exists():
            metrics["w2_math500"][name] = _analyze_config(cdir, include_levels=True)

    for name in W1_FOCUS:
        cdir = raw / "w1_gsm8k" / "configs" / name
        if (cdir / "tokens.npz").exists():
            metrics["w1_gsm8k"][name] = _analyze_config(cdir, include_levels=False)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(metrics, indent=2) + "\n")
    _write_markdown(metrics, Path(args.out_md))
    print(f"Wrote RLVR metrics JSON ({len(metrics['w2_math500'])} W2 + {len(metrics['w1_gsm8k'])} W1 configs) to {out_json}")
    print(f"Wrote RLVR Markdown table to {args.out_md}")


if __name__ == "__main__":
    main()
