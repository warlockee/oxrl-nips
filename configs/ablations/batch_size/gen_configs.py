"""Generate 18 training configs for batch-size ablation at 1.5B-Instruct.

Design decision: keep the baseline (BS=8) identical to the paper, and give
DPO/SFT every advantage at larger BS. Specifically, we keep the number of
optimizer steps constant across BS (150 total updates = 3 "epochs" * 50
updates/epoch). At BS=8 this matches the paper's baseline exactly
(1200 samples seen). At BS=64 it gives DPO 8x more samples per update
(9600 samples seen). At BS=128 it gives 16x more (19200 samples seen ≈ 2.9
full passes through the 6614-sample pref dataset). Gradient variance should
be strictly lower with larger BS. If DPO still fails to overtake SP-RFT at
BS=128, the ranking inversion is NOT a batch-size artifact.
"""
import os
import pathlib
import yaml
import copy

# Emit the 18 configs into this file's own directory so `train.py --table
# ablations` picks them up automatically. Checkpoint outputs use a
# repo-relative path that will resolve against the training CWD.
CONFIG_DIR = str(pathlib.Path(__file__).resolve().parent)
CKPT_DIR_ROOT = "./checkpoints/runs/bs_ablation"

# Base template — mirrors the existing paper config for 1.5B-Instruct
# (dpo_variants_dpo_qwen15b_gsm8k_s42 / core_math_gsm8k_sft_qwen15b_gsm8k_s42)
BASE = {
    "run": {
        "experiment_id": "PLACEHOLDER",
        "training_gpus": 1,
        "rollout_gpus": 1,
        "checkpoint_dir": "PLACEHOLDER",
        "tracking_uri": "",
        "project_name": "oxrl-exp",
        "ray_address": None,
        "ray_master_port": 0,
        "distributed_training_strategy": "deepspeed-zero3",
        "seed": 42,
    },
    "lora": {
        "enabled": False,
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj",
                           "gate_proj", "up_proj", "down_proj"],
        "bias": "none",
        "task_type": "CAUSAL_LM",
    },
    "train": {
        "alg_name": "PLACEHOLDER",
        "optimizer_name": "adamw",
        "lr": 1.0e-06,
        "adam_epsilon": 1.0e-08,
        "betas": [0.9, 0.95],
        "weight_decay": 0.01,
        "warmup_steps_ratio": 0.1,
        "clip_grad_norm": 1.0,
        "lr_scheduler": "WarmupCosineLR",
        "kl_coeff": 0.0,
        "clip_low": 0.2,
        "clip_high": 0.2,
        "entropy_coeff": 0.0,
        "update_after_full_replay": True,
        "total_number_of_epochs": 3,
        "train_steps_per_epoch": None,
        "dynamic_ratio_every_step": True,
        "train_batch_size_per_gpu": 1,
        "gradient_accumulation_steps": 8,
        "val_batch_size_per_gpu": 16,
        "normalize_loss": True,
        "micro_batches_per_epoch": 400,
        "beta": 0.1,
    },
    "model": {
        "name": "Qwen/Qwen2.5-1.5B-Instruct",
        "dtype": "bfloat16",
        "ref_model": "",  # filled in per-alg
        "ref_model_offload_to_cpu": True,
        "trust_remote_code": True,
        "use_cache": False,
        "model_class": "llm",
        "gradient_checkpointing": True,
        "attn_implementation": "eager",
    },
    "data": {
        "train_dnames": ["gsm8k_qwen2.5-1.5b-instruct_wsp_train"],
        "train_ratios": {"gsm8k_qwen2.5-1.5b-instruct_wsp_train": 1.0},
        "train_files_path": "PLACEHOLDER",
        "val_files_path": "PLACEHOLDER",
        "num_workers": 4,
        "max_seq_len": 512,
        "prompt_key": "prompt",
        "answer_key": "answer",
    },
    "reward": {
        "broadcast": False,
        "eps_reward_norm": 1.0e-08,
        "reward_func": "gsm8k_reward_func",
    },
    "rollout": {
        "temperature": 1.0,
        "max_tokens": 512,
        "n_samples": 4,
        "top_p": 1.0,
        "top_k": -1,
        "ignore_eos": False,
        "stop": "",
        "gpu_memory_utilization": 0.3,
        "stop_token_ids": [],
        "prompt_logprobs": False,
        "force_strict_on_policy": True,
        "tensor_parallel_size": 1,
        "rollout_batch_size_per_gpu": 32,
    },
    "deepspeed": {
        "zero_optimization": {
            "stage": 3,
            "stage3_param_persistence_threshold": 100000.0,
            "stage3_prefetch_bucket_size": 50000000.0,
            "offload_optimizer": {"device": "none", "pin_memory": True},
            "offload_param": {"device": "none", "pin_memory": True},
            "contiguous_gradients": True,
            "overlap_comm": True,
            "reduce_scatter": True,
            "reduce_bucket_size": 500000000.0,
            "allgather_bucket_size": 500000000.0,
            "stage3_gather_16bit_weights_on_model_save": True,
        },
        "activation_checkpointing": {
            "partition_activations": True,
            "contiguous_memory_optimization": True,
        },
        "steps_per_print": 100,
        "wall_clock_breakdown": False,
        "flops_profiler": {
            "enabled": False,
            "profile_step": 10,
            "module_depth": -1,
            "top_modules": 1,
            "detailed": True,
            "output_file": None,
        },
    },
    "inference_engine": {"name": "vllm"},
}

# BS -> (train_batch_size_per_gpu, gradient_accumulation_steps,
#        micro_batches_per_epoch)
# Keep 150 optimizer steps total (50/epoch * 3 epochs) so DPO is given
# every advantage: more data and lower gradient variance as BS grows.
BS_GRID = {
    8:   (1, 8,  400),   # 400 mb/epoch, 50 opt steps/epoch, 1 x 8 = BS 8
    64:  (8, 8,  400),   # 400 mb/epoch, 50 opt steps/epoch, 8 x 8 = BS 64
    128: (8, 16, 800),   # 800 mb/epoch, 50 opt steps/epoch, 8 x 16 = BS 128
}

SEEDS = [42, 123, 456]
ALGS = ["dpo", "sft"]

# Port base — use a huge range to avoid any collision with other jobs
PORT_BASE = 45000


def build_config(alg: str, bs: int, seed: int) -> tuple[str, dict]:
    tbg, gas, mbe = BS_GRID[bs]
    exp_id = f"bsabl_{alg}_qwen15bi_gsm8k_bs{bs}_s{seed}"
    cfg = copy.deepcopy(BASE)
    cfg["run"]["experiment_id"] = exp_id
    cfg["run"]["checkpoint_dir"] = os.path.join(CKPT_DIR_ROOT, exp_id)
    cfg["run"]["seed"] = seed
    # unique port per run to avoid collisions if we parallelize
    # use a deterministic hash over (alg, bs, seed)
    cfg["run"]["ray_master_port"] = PORT_BASE + (
        ALGS.index(alg) * 1000
        + {8: 0, 64: 100, 128: 200}[bs]
        + {42: 10, 123: 20, 456: 30}[seed]
    )

    cfg["train"]["alg_name"] = alg
    cfg["train"]["train_batch_size_per_gpu"] = tbg
    cfg["train"]["gradient_accumulation_steps"] = gas
    cfg["train"]["micro_batches_per_epoch"] = mbe
    cfg["train"]["lr"] = 1.0e-06
    cfg["train"]["beta"] = 0.1
    cfg["train"]["total_number_of_epochs"] = 3
    cfg["train"]["warmup_steps_ratio"] = 0.1

    if alg == "dpo":
        cfg["model"]["ref_model"] = "Qwen/Qwen2.5-1.5B-Instruct"
        cfg["data"]["train_files_path"] = (
            "./data/"
            "gsm8k_qwen2.5-1.5b-instruct_prefs_train.parquet"
        )
        cfg["data"]["val_files_path"] = (
            "./data/"
            "gsm8k_qwen2.5-1.5b-instruct_prefs_test.parquet"
        )
    elif alg == "sft":
        cfg["model"]["ref_model"] = ""
        cfg["data"]["train_files_path"] = (
            "./data/"
            "gsm8k_qwen2.5-1.5b-instruct_sft_train.parquet"
        )
        cfg["data"]["val_files_path"] = (
            "./data/"
            "gsm8k_qwen2.5-1.5b-instruct_sft_test.parquet"
        )
    return exp_id, cfg


def main():
    os.makedirs(CONFIG_DIR, exist_ok=True)
    written = []
    for alg in ALGS:
        for bs in [8, 64, 128]:
            for seed in SEEDS:
                exp_id, cfg = build_config(alg, bs, seed)
                exp_dir = os.path.join(CONFIG_DIR, exp_id)
                os.makedirs(exp_dir, exist_ok=True)
                out_path = os.path.join(exp_dir, "config.yaml")
                with open(out_path, "w") as f:
                    yaml.safe_dump(cfg, f, default_flow_style=False,
                                   sort_keys=False)
                written.append(exp_id)
                print(f"wrote {out_path}")
    print(f"\nTotal: {len(written)} configs")


if __name__ == "__main__":
    main()
