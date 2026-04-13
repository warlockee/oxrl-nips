#!/usr/bin/env python3
"""
Upload headline checkpoints to per-model-family HuggingFace repos.

Usage:
    HF_TOKEN=hf_... python scripts/upload_checkpoints_to_hf.py [--dry-run]

Repos (already created, private):
    warlockee/oxrl-nips-2026-ckpt-{qwen2.5-0.5b, qwen2.5-1.5b, qwen2.5-3b,
    qwen2.5-7b, qwen2.5-14b, gemma3-1b, gemma3-4b, gemma3-12b}

Each (model × algorithm) is uploaded to the repo's main branch in a subdir
named after the algorithm. When multiple seeds exist, only seed 42 goes to
the main branch (headline). Additional seeds go to branches seed123, seed456.

Source paths (on this node):
    /mnt/efs/oxrl_archive/reviewer5_checkpoints/  → Gemma + 14B + 7B full-FT
    /home/ec2-user/fsx/oxrl_checkpoints/neurips2026/gold_sft/  → gold-SFT 7B
    /home/ec2-user/fsx/oxrl_checkpoints/neurips2026_bs_ablation/  → BS ablation 1.5B
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

TOKEN = os.environ.get("HF_TOKEN")
USER = "warlockee"
DRY = False

# (source_dir_name_pattern, hf_repo_suffix, algorithm, seed) tuples.
# source_dir is under one of the SOURCE_ROOTS below.
UPLOAD_MAP: list[dict] = []

# --- Gemma (from EFS) ---
EFS_R5 = Path("/mnt/efs/oxrl_archive/reviewer5_checkpoints")
for size in ["1b", "4b", "12b"]:
    for algo in ["dpo", "sft", "simpo"]:
        for seed_str, seed_int in [("s42", 42), ("s123", 123), ("s456", 456)]:
            src = EFS_R5 / f"{algo}_gemma3_{size}_gsm8k_{seed_str}"
            if src.is_dir():
                UPLOAD_MAP.append({
                    "src": src,
                    "repo": f"{USER}/oxrl-nips-2026-ckpt-gemma3-{size}",
                    "path_in_repo": f"{algo}/",
                    "branch": "main" if seed_int == 42 else f"seed{seed_int}",
                })

# --- Qwen 14B (from EFS) ---
for algo in ["dpo", "sft", "simpo"]:
    for seed_str, seed_int in [("s42", 42), ("s123", 123), ("s456", 456)]:
        src = EFS_R5 / f"r5_{algo}_qwen14b_gsm8k_{seed_str}"
        if src.is_dir():
            UPLOAD_MAP.append({
                "src": src,
                "repo": f"{USER}/oxrl-nips-2026-ckpt-qwen2.5-14b",
                "path_in_repo": f"{algo}/",
                "branch": "main" if seed_int == 42 else f"seed{seed_int}",
            })

# --- Qwen 7B full-FT (from EFS) ---
for algo in ["dpo", "sft", "simpo"]:
    src = EFS_R5 / f"r5_fullft_{algo}_qwen7b_gsm8k_s42"
    if src.is_dir():
        UPLOAD_MAP.append({
            "src": src,
            "repo": f"{USER}/oxrl-nips-2026-ckpt-qwen2.5-7b",
            "path_in_repo": f"{algo}_fullft/",
            "branch": "main",
        })

# --- Gold-SFT 7B (from FSx primary) ---
GOLD = Path("/home/ec2-user/fsx/oxrl_checkpoints/neurips2026/gold_sft")
for seed_str, seed_int in [("s42", 42), ("s123", 123), ("s456", 456)]:
    src = GOLD / f"goldsft_7b_metamathqa_{seed_str}"
    if src.is_dir():
        UPLOAD_MAP.append({
            "src": src,
            "repo": f"{USER}/oxrl-nips-2026-ckpt-qwen2.5-7b",
            "path_in_repo": "gold_sft/",
            "branch": "main" if seed_int == 42 else f"seed{seed_int}",
        })


def upload_one(api: HfApi, entry: dict) -> None:
    src: Path = entry["src"]
    repo = entry["repo"]
    branch = entry["branch"]
    path_in_repo = entry["path_in_repo"]

    # Create branch if not main
    if branch != "main":
        try:
            api.create_branch(repo_id=repo, branch=branch, exist_ok=True)
        except Exception as e:
            print(f"  branch {branch}: {e}")

    print(f"  Uploading {src.name} → {repo} ({branch}:{path_in_repo})")
    if DRY:
        return

    api.upload_folder(
        folder_path=str(src),
        repo_id=repo,
        path_in_repo=path_in_repo,
        revision=branch,
        commit_message=f"Add {src.name} checkpoint from NeurIPS 2026 paper",
    )


def main() -> None:
    global DRY
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true", help="Print what would be uploaded without uploading.")
    args = p.parse_args()
    DRY = args.dry_run

    if not TOKEN:
        sys.exit("error: set HF_TOKEN env var")

    api = HfApi(token=TOKEN)
    print(f"Authenticated as: {api.whoami()['name']}")
    print(f"Upload plan: {len(UPLOAD_MAP)} entries")
    print()

    for i, entry in enumerate(UPLOAD_MAP, 1):
        print(f"[{i}/{len(UPLOAD_MAP)}] {entry['src'].name}")
        if not entry["src"].is_dir():
            print(f"  SKIP: not found on disk")
            continue
        sz = sum(f.stat().st_size for f in entry["src"].rglob("*") if f.is_file()) / 1e9
        print(f"  Size: {sz:.1f} GB → {entry['repo']} branch={entry['branch']}")
        try:
            upload_one(api, entry)
            print(f"  OK")
        except Exception as e:
            print(f"  FAILED: {e}")

    print(f"\nDone. {'(dry run)' if DRY else ''}")


if __name__ == "__main__":
    main()
