"""Modal app for parallel A100-80GB execution of KV-Compress-Bench.

Recommended workflow (zero file races on shared Modal Volume):
  1. Run prep first (dense_bf16 + sliding_window + basis calibration):
     modal run --detach modal_app.py --mode prep --workload w2_math500 --spawn
  2. Once prep finishes, fan out all 4 paradigm workers in parallel:
     modal run --detach modal_app.py --mode fanout --workload w2_math500 --spawn
"""

from __future__ import annotations

import modal

app = modal.App("kv-compress-bench")

vol = modal.Volume.from_name("kv-compress-bench-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers>=5.27.0",
        "datasets>=3.0.0",
        "accelerate>=1.10.0",
        "math-verify>=0.7.0",
        "sympy>=1.13.0",
        "scipy>=1.14.0",
        "numpy>=2.0.0",
        "matplotlib>=3.9.0",
    )
    .env(
        {
            "HF_HOME": "/vol/hf_cache",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir("kvbench", remote_path="/root/kvbench")
    .add_local_dir("scripts", remote_path="/root/scripts")
)

WORKLOAD_DEFAULTS = {
    "w1_gsm8k": dict(model="Qwen/Qwen2.5-1.5B-Instruct", out="/vol/results/w1_gsm8k"),
    "w2_math500": dict(model="Qwen/Qwen3-1.7B", out="/vol/results/w2_math500"),
    "w3_recall4k": dict(model="Qwen/Qwen3-1.7B", out="/vol/results/w3_recall4k"),
    "w4_scale8b_math500": dict(model="Qwen/Qwen3-8B", out="/vol/results/w4_scale8b_math500"),
    "w4_scale8b_recall4k": dict(model="Qwen/Qwen3-8B", out="/vol/results/w4_scale8b_recall4k"),
}


@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=6 * 3600,
    single_use_containers=True,
)
def run_worker(
    workload: str,
    model_name: str,
    output_dir: str,
    families_csv: str = "",
    configs_csv: str = "",
    include_ablations: bool = True,
    prep_only: bool = False,
    basis_dir: str = "",
    n_eval: int = 0,
    group_size: int = 0,
    prompts_per_batch: int = 0,
    greedy_batch_size: int = 0,
    max_new_tokens: int = 0,
    score_micro_batch: int = 8,
    run_mode2: bool = True,
    layer_probe: bool = False,
    seed: int = 42,
):
    import sys

    sys.path.insert(0, "/root")
    vol.reload()
    from scripts.run_benchmark import run_workload

    families = [x.strip() for x in families_csv.split(",") if x.strip()] or None
    configs = [x.strip() for x in configs_csv.split(",") if x.strip()] or None

    summary = run_workload(
        workload=workload,
        model_name=model_name,
        output_dir=output_dir,
        config_names=configs,
        families=families,
        include_ablations=include_ablations,
        prep_only=prep_only,
        basis_dir=basis_dir or None,
        n_eval=n_eval or None,
        group_size=group_size or None,
        prompts_per_batch=prompts_per_batch or None,
        greedy_batch_size=greedy_batch_size or None,
        max_new_tokens=max_new_tokens or None,
        score_micro_batch=score_micro_batch,
        run_mode2=run_mode2,
        run_layer_probe_flag=layer_probe,
        seed=seed,
        on_save=vol.commit,
    )
    vol.commit()
    return {
        "workload": workload,
        "families": families,
        "configs": configs,
        "prep_only": prep_only,
        "n_completed_configs": summary["n_completed_configs"],
    }


@app.local_entrypoint()
def main(
    mode: str = "prep",  # prep | fanout | single
    workload: str = "w1_gsm8k",
    model_name: str = "",
    output_dir: str = "",
    families_csv: str = "",
    configs_csv: str = "",
    basis_dir: str = "",
    core_only: bool = False,
    n_eval: int = 0,
    group_size: int = 0,
    spawn: bool = False,
):
    assert workload in WORKLOAD_DEFAULTS, f"Unknown workload={workload}. Choose from {list(WORKLOAD_DEFAULTS)}"
    defaults = WORKLOAD_DEFAULTS[workload]
    m_name = model_name or defaults["model"]
    out = output_dir or defaults["out"]

    base_kwargs = dict(
        workload=workload,
        model_name=m_name,
        output_dir=out,
        include_ablations=not core_only,
        basis_dir=basis_dir,
        n_eval=n_eval,
        group_size=group_size,
    )

    if mode == "prep":
        kw = {**base_kwargs, "prep_only": True}
        if spawn:
            c = run_worker.spawn(**kw)
            print(f"Spawned prep[{workload}] (call_id={c.object_id})")
        else:
            print(run_worker.remote(**kw))

    elif mode == "fanout":
        # Parallelize cleanly across the 4 disjoint paradigm families (zero volume race!)
        if workload.startswith("w4_scale8b"):
            # Scale check is only 7 configs; run in 1 container
            kw = {**base_kwargs, "prep_only": False}
            c = run_worker.spawn(**kw) if spawn else run_worker.remote(**kw)
            print(f"Launched scale check[{workload}]: {c}")
        else:
            fams = ["eviction", "quantization", "low_rank", "coord_pruning"]
            calls = []
            for fam in fams:
                kw = {**base_kwargs, "families_csv": fam, "prep_only": False}
                if spawn:
                    c = run_worker.spawn(**kw)
                    print(f"Spawned {workload}[{fam}] (call_id={c.object_id})")
                    calls.append(c)
                else:
                    calls.append(run_worker.spawn(**kw))
            if not spawn:
                for fam, c in zip(fams, calls):
                    print(f"Finished {workload}[{fam}]:", c.get())

    elif mode == "single":
        kw = {**base_kwargs, "families_csv": families_csv, "configs_csv": configs_csv, "prep_only": False}
        if spawn:
            c = run_worker.spawn(**kw)
            print(f"Spawned single[{workload}] (call_id={c.object_id})")
        else:
            print(run_worker.remote(**kw))
    else:
        raise ValueError(f"Unknown mode={mode}. Use prep | fanout | single")
