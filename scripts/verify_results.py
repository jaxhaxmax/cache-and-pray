"""Zero-dollar verifier that checks all 113 persisted summary.json files and prints headline tables.

Usage:
    uv run python scripts/verify_results.py --results-root results
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _check_finite(obj, path: str, issues: list[str]) -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            issues.append(f"{path} = {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{path}.{k}", issues)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_finite(v, f"{path}[{i}]", issues)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default="results", help="Directory containing w1_gsm8k/, w2_math500/, w3_recall4k/")
    args = ap.parse_args()

    root = Path(args.results_root)
    expected = {"w1_gsm8k": 39, "w2_math500": 33, "w3_recall4k": 41}
    total_cfgs = 0
    total_rollouts = 0
    total_m1 = 0
    total_m2 = 0
    all_issues: list[str] = []

    for wl, exp_n in expected.items():
        cfgs = sorted((root / wl / "configs").glob("*/summary.json"))
        assert len(cfgs) == exp_n, f"{wl}: expected {exp_n} configs, found {len(cfgs)}"
        total_cfgs += len(cfgs)
        wl_m1 = wl_m2 = 0
        for p in cfgs:
            s = json.loads(p.read_text())
            _check_finite(s, f"{wl}/{p.parent.name}", all_issues)
            wl_m1 += int(s["drift_overall"]["n_tokens"])
            wl_m2 += int(s.get("mode2_teacher_forced", {}).get("n_tokens", 0))
            total_rollouts += 1000 if wl == "w1_gsm8k" else (750 if wl == "w2_math500" else 100)
        total_m1 += wl_m1
        total_m2 += wl_m2
        print(f"[OK] {wl:12s} | {len(cfgs):2d} configs | Mode1={wl_m1:>10,} tok | Mode2={wl_m2:>9,} tok")

    assert not all_issues, f"Found {len(all_issues)} NaN/Inf issues: {all_issues[:10]}"
    print(
        f"\nALL {total_cfgs} CONFIGS VERIFIED (0 NaN/Inf) | "
        f"rollouts={total_rollouts:,} | Mode1={total_m1:,} | Mode2={total_m2:,} | "
        f"TOTAL={total_m1 + total_m2:,} scored tokens"
    )

    # Print W2 matched mid-budget 4-way showdown
    w2 = {p.parent.name: json.loads(p.read_text()) for p in (root / "w2_math500" / "configs").glob("*/summary.json")}
    print("\n=== W2 <think> MATH-500 Matched Mid-Budget (~0.31-0.38x) ===")
    for name in (
        "dense_bf16",
        "quant_kivi_int4",
        "quant_kivi_int3",
        "lowrank_palu_r0p375",
        "quant_tq_4b_mse",
        "evict_rkv_pprot_r0p375",
        "prune_swan_k0p3125",
        "evict_rkv_r0p375",
        "lowrank_palu_ood_r0p375",
        "quant_tq_4b",
    ):
        s = w2[name]
        m2_kl = s.get("mode2_teacher_forced", {}).get("exact_forward_kl_mean")
        kl_s = f"{m2_kl:.4f}" if m2_kl is not None else "   —  "
        print(
            f"  {name:24s} | m={s['memory']['m_comp']:.3f} M_eff={s['memory']['m_eff_mean']:.3f} | "
            f"avg@4={100*s['accuracy']['avg_at_g']:5.2f}% | clip={100*s['drift_overall']['clip_0.2']:5.2f}% | "
            f"k3={s['drift_overall']['k3_kl']:.4f} | p99={s['drift_overall']['p99_abs_log_rho']:5.2f} | "
            f"eKL={kl_s} | MIS={100*s['drift_seq_health']['mis_mean_lr_lt_0.2']:5.1f}% | "
            f"32g={100*s['accuracy']['repetition_loop_32g_rate']:4.1f}%"
        )

    rlvr_path = root / "rlvr_posttraining_metrics.json"
    if rlvr_path.exists():
        rlvr = json.loads(rlvr_path.read_text())
        rlvr_issues: list[str] = []
        _check_finite(rlvr, "rlvr_posttraining_metrics", rlvr_issues)
        assert not rlvr_issues, f"RLVR metrics NaN/Inf issues: {rlvr_issues[:10]}"
        print(
            f"\n[OK] rlvr_posttraining_metrics.json verified (0 NaN/Inf) | "
            f"W2={len(rlvr.get('w2_math500', {}))} cfgs | W1={len(rlvr.get('w1_gsm8k', {}))} cfgs"
        )
        print("=== W2 RLVR Post-Training Diagnostics (Eff/GB, Geo-RS, 80/20 IcePop Fork Drop, Ghost Tokens) ===")
        for name in (
            "dense_bf16",
            "quant_fp8",
            "quant_kivi_int4",
            "quant_kivi_int3",
            "lowrank_palu_r0p375",
            "evict_rkv_pprot_r0p375",
            "prune_swan_k0p3125",
        ):
            r = rlvr["w2_math500"][name]
            print(
                f"  {name:24s} | Eff/GB={r['eff_samples_per_gb']:4.2f}x | "
                f"GeoRS={100*r['geors_1pct_survival']:5.1f}% | "
                f"Top20_IP={100*r['top20_h_icepop_drop']:5.2f}% | "
                f"Fork_IP={100*r['high_h_ge_1_icepop_drop']:5.2f}% | "
                f"Ghost(<.05)={100*r['ghost_neg_lt_m3']:5.3f}% ({r['ghost_neg_per_rollout']:4.1f}/seq)"
            )


if __name__ == "__main__":
    main()
