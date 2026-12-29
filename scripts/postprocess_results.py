"""Zero-dollar local post-processing across all 113 completed benchmark configs.

Performs three verified cleanups deterministically from persisted rollouts.jsonl & tokens.npz:
  1. Replaces buggy W1 pre-patch baselines (repetition_penalty=1.1) with fixed rep_pen=1.0 baselines
     from outputs/all/w1_gsm8k_fixed (backing up old files first) and recomputes paired bootstrap CIs,
     greedy C->W transitions, len_ratio_vs_dense, and AUROC for all 38 W1 configs.
  2. Fixes the early-EOS batch-padding M_eff skew on W1/W2 eviction configs by computing exact
     single-sequence realized M_eff(prompt_len, gen_len) under the true schedule (s=4 or protect_prompt,
     b_min=64, C=32). Saves the raw batch figure as `m_eff_mean_raw_batch`.
  3. Computes strict `repetition_loop_32g_rate` (32-gram >= 3) and `repetition_loop_tail3x_rate`
     (consecutive 3x repeat in trailing 256 tokens) from tokens.npz across all W1 & W2 configs.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvbench.metrics import compute_auroc, compute_paired_transitions, paired_bootstrap_diff
from kvbench.workloads import load_gsm8k_workload, load_math500_workload


def compute_strict_loops(npz_path: Path) -> tuple[float, float]:
    with np.load(npz_path) as d:
        rids = d["rollout_id"]
        tids = d["token_id"]
    uniq = np.unique(rids)
    l32 = 0
    ltail = 0
    for rid in uniq:
        seq = tids[rids == rid].tolist()
        if len(seq) >= 96:
            c32: dict[tuple[int, ...], int] = {}
            for i in range(len(seq) - 31):
                g = tuple(seq[i : i + 32])
                c = c32.get(g, 0) + 1
                if c >= 3:
                    l32 += 1
                    break
                c32[g] = c
        tail = seq[-256:]
        found = False
        for k in (4, 8, 16, 32):
            if len(tail) >= 3 * k:
                for i in range(len(tail) - 3 * k + 1):
                    if tail[i : i + k] == tail[i + k : i + 2 * k] == tail[i + 2 * k : i + 3 * k]:
                        found = True
                        break
            if found:
                break
        if found:
            ltail += 1
    n = max(1, len(uniq))
    return float(l32 / n), float(ltail / n)


def merge_w1_fixed_baselines(out_root: Path) -> None:
    w1_dir = out_root / "w1_gsm8k" / "configs"
    fixed_dir = out_root / "w1_gsm8k_fixed" / "configs"
    backup_dir = out_root / "w1_gsm8k_old_reppen1p1" / "configs"

    assert fixed_dir.exists(), f"Missing {fixed_dir}"
    for name in ("dense_bf16", "sliding_window"):
        src = fixed_dir / name
        dst = w1_dir / name
        bak = backup_dir / name
        if not bak.exists() and dst.exists():
            bak.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(dst, bak)
            print(f"[BACKUP] Saved old W1 {name} -> {bak}")
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        print(f"[MERGE] Installed fixed W1 {name} (rep_pen=1.0) -> {dst}")

    # Recompute paired_vs_dense & len_ratio_vs_dense for ALL non-dense W1 configs
    dense_ref = json.loads((w1_dir / "dense_bf16" / "summary.json").read_text())
    d_samp = np.array(dense_ref["accuracy"]["prompt_sampled_scores"], dtype=np.float64)
    d_gr = dense_ref["accuracy"]["prompt_greedy_correct"]
    d_len = max(float(dense_ref["accuracy"]["mean_gen_len"]), 1.0)

    n_updated = 0
    for sp in sorted(w1_dir.glob("*/summary.json")):
        cid = sp.parent.name
        if cid == "dense_bf16":
            continue
        s = json.loads(sp.read_text())
        c_samp = np.array(s["accuracy"]["prompt_sampled_scores"], dtype=np.float64)
        c_gr = s["accuracy"]["prompt_greedy_correct"]

        bs = paired_bootstrap_diff(d_samp, c_samp)
        tr = compute_paired_transitions(d_gr, c_gr)
        greedy_recs = [json.loads(l) for l in (sp.parent / "rollouts.jsonl").read_text().splitlines() if json.loads(l)["is_greedy"]]

        cw_m, cw_x, cw_y = [], [], []
        for p_idx, dok in enumerate(d_gr):
            if dok:
                cw_m.append(greedy_recs[p_idx]["seq_mean_abs_log_rho"])
                cw_x.append(greedy_recs[p_idx]["seq_max_abs_log_rho"])
                cw_y.append(not c_gr[p_idx])

        s["paired_vs_dense"] = {
            "bootstrap_avg_at_g": bs,
            "greedy_transitions": tr,
            "auroc_mean_lr_predicts_cw": compute_auroc(np.array(cw_m), np.array(cw_y)),
            "auroc_max_lr_predicts_cw": compute_auroc(np.array(cw_x), np.array(cw_y)),
        }
        s["accuracy"]["len_ratio_vs_dense"] = float(s["accuracy"]["mean_gen_len"] / d_len)
        sp.write_text(json.dumps(s, indent=2))
        n_updated += 1
    print(f"[W1 RECOMPUTE] Updated paired_vs_dense for {n_updated} configs vs fixed dense (46.75% avg@4 / 66.5% greedy).")


def fix_eviction_meff_and_strict_loops(out_root: Path) -> None:
    print("[TOKENIZERS] Computing exact prompt token lengths for W1 (N=200) and W2 (N=150)...")
    tok_w1 = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    _, ex_w1 = load_gsm8k_workload(tok_w1, n_cal=4, n_eval=200)
    plens_w1 = [len(tok_w1.encode(e.prompt_text)) for e in ex_w1]

    tok_w2 = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    _, ex_w2 = load_math500_workload(tok_w2, n_per_level=30, n_cal=4, seed=42)
    plens_w2 = [len(tok_w2.encode(e.prompt_text)) for e in ex_w2]
    print(f"  W1 prompt_len: mean={np.mean(plens_w1):.1f} | W2 prompt_len: mean={np.mean(plens_w2):.1f}")

    for wl, plens in [("w1_gsm8k", plens_w1), ("w2_math500", plens_w2)]:
        cfg_root = out_root / wl / "configs"
        n_evict_fixed = 0
        n_loops = 0
        for sp in sorted(cfg_root.glob("*/summary.json")):
            s = json.loads(sp.read_text())
            c = s["config"]
            # 1. Strict loops from tokens.npz
            npz = sp.parent / "tokens.npz"
            if npz.exists():
                l32, ltail = compute_strict_loops(npz)
                s["accuracy"]["repetition_loop_32g_rate"] = l32
                s["accuracy"]["repetition_loop_tail3x_rate"] = ltail
                n_loops += 1

            # 2. Exact single-sequence M_eff for eviction configs (eliminates early-EOS batch pad skew)
            if c["family"] == "eviction" or c["method"] == "sliding_window":
                recs = [
                    json.loads(l)
                    for l in (sp.parent / "rollouts.jsonl").read_text().splitlines()
                    if not json.loads(l)["is_greedy"]
                ]
                r = 0.0 if c["method"] == "sliding_window" else float(c["keep_ratio"])
                pprot = bool(c.get("protect_prompt", False))
                meffs = []
                for rec in recs:
                    p_len = plens[rec["prompt_idx"]]
                    g_len = int(rec["gen_len"])
                    tot_len = max(1, p_len + g_len)
                    elig = max(0, g_len - 64) if pprot else max(0, tot_len - 4 - 64)
                    n_comp = (elig // 32) * 32
                    meffs.append(((tot_len - n_comp) * 1.0 + n_comp * r) / float(tot_len))
                if "m_eff_mean_raw_batch" not in s["memory"]:
                    s["memory"]["m_eff_mean_raw_batch"] = s["memory"]["m_eff_mean"]
                s["memory"]["m_eff_mean"] = float(np.mean(meffs))
                s["memory"]["m_eff_median"] = float(np.median(meffs))
                n_evict_fixed += 1

            sp.write_text(json.dumps(s, indent=2))
        print(f"[{wl}] Computed 32g/tail3x loops on {n_loops} configs; exact single-seq M_eff on {n_evict_fixed} eviction configs.")


def main() -> None:
    out_root = ROOT / "outputs" / "all"
    merge_w1_fixed_baselines(out_root)
    fix_eviction_meff_and_strict_loops(out_root)

    # Final count check
    for wl in ("w1_gsm8k", "w2_math500", "w3_recall4k"):
        n = len(list((out_root / wl / "configs").glob("*/summary.json")))
        print(f"FINAL COUNT {wl}: {n} configs")


if __name__ == "__main__":
    main()
