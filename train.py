#!/usr/bin/env python
"""
Unified training entrypoint for the paper's experiments.

Dispatches a frozen YAML config to the right oxrl backend (online RL vs
offline preference/SFT) based on the `algorithm` field of the config.

Usage:
    python train.py --config configs/finding1_rankings_invert/qwen2.5-7b-instruct_dpo.yaml
    python train.py --table finding1
    python train.py --table ablations
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent
CONFIGS_DIR = REPO_ROOT / "configs"

# Every alg_name observed in the paper's 502 frozen configs. Update both
# sets if new variants are added. `python train.py --config X` cross-checks
# against these and errors out on unknown algos — better to fail loud than
# silently dispatch to the wrong backend.
ONLINE_RL_ALGOS = {
    "ppo", "grpo", "sgrpo", "gspo", "cispo", "reinforce", "rloo",
}
OFFLINE_ALGOS = {
    "sft", "spsft", "sp_sft", "self_play_sft",
    "dpo", "simpo", "kto", "ipo", "orpo", "slic", "rrhf",
    # DPO variants
    "dpop", "odpo", "rdpo", "cdpo", "betadpo", "caldpo", "robust_dpo",
    "alphapo", "apo", "cpo", "exo", "focalpo", "gpo", "hinge", "sppo",
}

TABLE_TO_DIR = {
    "finding1": "finding1_rankings_invert",
    "finding2": "finding2_initialization",
    "finding3": "finding3_two_regimes",
    "cross_arch_gemma": "cross_arch_gemma",
    "deployment_14b": "deployment_14b",
    "dpo_variants": "dpo_variants",
    "controls": "controls",
    "ablations": "ablations",
}


def dispatch(config_path: Path) -> int:
    with config_path.open() as f:
        cfg = yaml.safe_load(f)
    # oxrl configs store the algo at `train.alg_name`. Fall back to a top-level
    # `algorithm` field for hand-written configs.
    algo = str(
        (cfg.get("train") or {}).get("alg_name")
        or cfg.get("algorithm")
        or ""
    ).lower()
    if not algo:
        raise SystemExit(
            f"error: {config_path} is missing `train.alg_name` (or top-level `algorithm`)"
        )

    if algo in ONLINE_RL_ALGOS:
        module = "oxrl.main_rl"
    elif algo in OFFLINE_ALGOS:
        module = "oxrl.main_sl"
    else:
        raise SystemExit(
            f"error: unknown algorithm '{algo}' in {config_path}. "
            f"Add it to ONLINE_RL_ALGOS or OFFLINE_ALGOS in train.py."
        )

    cmd = [sys.executable, "-m", module, "--config", str(config_path)]
    print(f"[train.py] → {' '.join(cmd)}", flush=True)
    return subprocess.call(cmd)


def run_table(table_key: str) -> int:
    dir_name = TABLE_TO_DIR.get(table_key)
    if dir_name is None:
        raise SystemExit(
            f"error: unknown table '{table_key}'. "
            f"Valid: {', '.join(TABLE_TO_DIR)}"
        )
    table_dir = CONFIGS_DIR / dir_name
    if not table_dir.is_dir():
        raise SystemExit(f"error: table dir not found: {table_dir}")

    yamls = sorted(table_dir.rglob("*.yaml"))
    if not yamls:
        raise SystemExit(f"error: no YAML configs under {table_dir}")

    rc_total = 0
    for y in yamls:
        rc = dispatch(y)
        if rc != 0:
            print(f"[train.py] FAILED on {y} (rc={rc})", file=sys.stderr)
            rc_total = rc
    return rc_total


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--config", type=Path, help="Path to a single frozen YAML config.")
    g.add_argument(
        "--table",
        choices=list(TABLE_TO_DIR),
        help="Run every config under configs/<table>/ in sequence.",
    )
    args = p.parse_args()

    if args.config:
        if not args.config.exists():
            raise SystemExit(f"error: config not found: {args.config}")
        sys.exit(dispatch(args.config))
    else:
        sys.exit(run_table(args.table))


if __name__ == "__main__":
    main()
