#!/usr/bin/env python3
"""
Copy frozen paper configs from the oxRL working tree into this repo's
`configs/` directory, organized by paper section, and rewrite absolute data
paths to repo-relative paths.

This script is one-shot: the output under `configs/` is the permanent,
committed artifact. Re-running it will overwrite. Do not hand-edit the
copied YAMLs — rerun this script instead.

Source: /home/ec2-user/fsx/oxrl_configs/neurips2026/
Destination: <repo>/configs/
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

SRC = Path("/home/ec2-user/fsx/oxrl_configs/neurips2026")
REPO_ROOT = Path(__file__).resolve().parent.parent
DST = REPO_ROOT / "configs"

# (glob pattern relative to SRC, destination subdir under DST)
CATEGORIES: list[tuple[str, str]] = [
    # Finding 1 — main rankings-invert result (Qwen × 9 algs × 4 sizes × seeds)
    ("core_math_gsm8k_*",            "finding1_rankings_invert/qwen_gsm8k"),
    # Reviewer 3 N=5 multiseed at 7B (authoritative headline numbers)
    ("r3_multiseed_*_qwen7b_*",      "finding1_rankings_invert/qwen7b_multiseed"),
    # Seed-fix reruns (authoritative F1 overrides where buggy)
    ("seedfix_*_qwen7b_*",           "finding1_rankings_invert/qwen7b_seedfix"),

    # Finding 3 — same algs evaluated on MATH-hard (separate training on math data)
    ("core_math_hard_*",             "finding3_two_regimes"),

    # Finding 2 — initialization ablation (Base vs Instruct)
    ("ablation_base_*",              "finding2_initialization/qwen1.5b"),
    ("r4_ablation_base_*",           "finding2_initialization/qwen7b"),
    ("r4_ablation_sft_qwen7b_*",     "finding2_initialization/qwen7b_extra"),
    ("r4_ablation_sgrpo_qwen7b_*",   "finding2_initialization/qwen7b_extra"),

    # Cross-architecture: Gemma 3 {1B, 4B, 12B} × {DPO, SFT, SimPO}
    ("reviewer5/dpo_gemma3_*",       "cross_arch_gemma"),
    ("reviewer5/sft_gemma3_*",       "cross_arch_gemma"),
    ("reviewer5/simpo_gemma3_*",     "cross_arch_gemma"),

    # Deployment scale: Qwen 14B
    ("reviewer5/r5_dpo_qwen14b_*",   "deployment_14b"),
    ("reviewer5/r5_sft_qwen14b_*",   "deployment_14b"),
    ("reviewer5/r5_simpo_qwen14b_*", "deployment_14b"),
    # 7B full-FT reviewer 5 comparison runs
    ("reviewer5/r5_fullft_*",        "deployment_14b/qwen7b_fullft_r5"),

    # DPO variants at 1.5B (20 variants × 5 seeds)
    ("dpo_variants_*",               "dpo_variants/qwen1.5b"),
    # Reviewer 3 DPO variants at 7B (stratified 5 variants × 3 seeds)
    ("r3_dpovar_*",                  "dpo_variants/qwen7b"),

    # Controls
    ("fixed_data_control/*",         "controls/fixed_dataset"),
    ("gold_sft/*",                   "controls/gold_sft_metamathqa"),

    # Appendix ablations
    ("ablation_lr_*",                "ablations/lr_sensitivity/qwen1.5b"),
    ("lr_sweep_1p5b/*",              "ablations/lr_sensitivity/qwen1.5b_extra"),
    ("lr_sweep_3b/*",                "ablations/lr_sensitivity/qwen3b"),
    ("reviewer5/r5_lr_*",            "ablations/lr_sensitivity/qwen7b"),
    ("ablation_kl_sgrpo_*",          "ablations/kl_sgrpo"),
]

# Data paths in source configs are absolute /home/ec2-user/fsx/oxrl_data/neurips2026/*;
# rewrite to repo-relative ./data/* so reviewers can `aws s3 sync ... ./data/`
# and run the YAMLs unchanged.
REWRITES: list[tuple[re.Pattern[str], str]] = [
    # Data parquets → relative ./data/
    (re.compile(r"/home/ec2-user/fsx/oxrl_data/neurips2026/"), "./data/"),
    (re.compile(r"/home/ec2-user/fsx/oxrl_data/"),             "./data/"),
    (re.compile(r"/home/ec2-user/fsx/oxRL/data/"),             "./data/"),
    # Checkpoint output dirs → relative ./checkpoints/runs/ so new training
    # runs don't collide with downloaded pre-trained checkpoints at
    # ./checkpoints/<model>/<alg>/seed<N>/.
    (re.compile(r"/home/ec2-user/fsx/oxrl_checkpoints/neurips2026/"), "./checkpoints/runs/"),
    (re.compile(r"/home/ec2-user/fsx/oxrl_checkpoints/"),             "./checkpoints/runs/"),
    # Any other /home/ec2-user/fsx/oxRL/... paths (e.g., model snapshots) →
    # leave HF ids alone but strip absolute prefixes we don't expect.
    (re.compile(r"/home/ec2-user/fsx/oxRL/checkpoints/"),             "./checkpoints/runs/"),
]


def rewrite(text: str) -> str:
    for pat, repl in REWRITES:
        text = pat.sub(repl, text)
    return text


def copy_one(src_config: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_yaml = dst_dir / "config.yaml"
    dst_yaml.write_text(rewrite(src_config.read_text()))


def main() -> int:
    if not SRC.is_dir():
        print(f"error: source not found: {SRC}", file=sys.stderr)
        return 1

    total_copied = 0
    per_category: dict[str, int] = {}

    for glob, subdir in CATEGORIES:
        count = 0
        for src_dir in sorted(SRC.glob(glob)):
            config_yaml = src_dir / "config.yaml"
            if not config_yaml.is_file():
                continue
            dst_dir = DST / subdir / src_dir.name
            copy_one(config_yaml, dst_dir)
            count += 1
            total_copied += 1
        per_category[subdir] = per_category.get(subdir, 0) + count

    print(f"\n{'=' * 60}")
    print(f"Copied {total_copied} configs into {DST.relative_to(REPO_ROOT)}/")
    print(f"{'=' * 60}")
    for subdir, count in sorted(per_category.items()):
        print(f"  {count:4d}  {subdir}")

    # Sanity check — verify no absolute data paths leaked through
    leaks = 0
    for yaml_file in DST.rglob("config.yaml"):
        txt = yaml_file.read_text()
        if "/home/ec2-user/" in txt:
            print(f"LEAK: {yaml_file}", file=sys.stderr)
            leaks += 1
    if leaks:
        print(f"\nFAILED: {leaks} configs still contain absolute /home/ec2-user/ paths", file=sys.stderr)
        return 2
    print(f"\nPath rewrite verified: 0 absolute /home/ec2-user/ paths remain.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
