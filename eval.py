#!/usr/bin/env python
"""
Unified evaluation entrypoint for the paper's experiments.

Thin wrapper around `oxrl.eval.run_eval` with the vLLM backend — the same
harness used to produce every number in the paper.

Usage:
    python eval.py --model checkpoints/qwen2.5-7b-instruct/dpo/seed0 --benchmark gsm8k
    python eval.py --model <path> --benchmark math_hard --seeds 0,1,2,3,4
    python eval.py --all --output results/raw/
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_SEEDS = "0,1,2,3,4"

BENCHMARKS = {
    "gsm8k":     "gsm8k",
    "math_hard": "math_hard",
    "arc_c":     "arc_challenge",
    "hellaswag": "hellaswag",
    "winogrande": "winogrande",
}


def eval_one(model: Path, benchmark: str, seeds: str, out_dir: Path) -> int:
    task = BENCHMARKS.get(benchmark, benchmark)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"{model.name}_{benchmark}"
    out_file = out_dir / f"{run_name}.json"

    cmd = [
        sys.executable, "-m", "oxrl.eval.run_eval",
        "--model", str(model),
        "--tasks", task,
        "--backend", "vllm",
        "--seeds", seeds,
        "--output", str(out_file),
    ]
    print(f"[eval.py] → {' '.join(cmd)}", flush=True)
    return subprocess.call(cmd)


def eval_all(out_dir: Path) -> int:
    manifest_path = REPO_ROOT / "checkpoints" / "MANIFEST.json"
    if not manifest_path.exists():
        raise SystemExit(
            f"error: {manifest_path} not found. "
            f"Download checkpoints first: huggingface-cli download warlockee/oxrl-nips-2026-ckpt-<model> --local-dir checkpoints/"
        )
    manifest = json.loads(manifest_path.read_text())
    rc_total = 0
    for entry in manifest["checkpoints"]:
        model = REPO_ROOT / entry["path"]
        for benchmark in entry.get("benchmarks", ["gsm8k"]):
            rc = eval_one(model, benchmark, DEFAULT_SEEDS, out_dir)
            if rc != 0:
                print(f"[eval.py] FAILED on {model} / {benchmark}", file=sys.stderr)
                rc_total = rc
    return rc_total


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, help="Path to a local checkpoint directory.")
    p.add_argument(
        "--benchmark",
        choices=list(BENCHMARKS),
        default="gsm8k",
        help="Benchmark to evaluate on (default: gsm8k).",
    )
    p.add_argument(
        "--seeds",
        default=DEFAULT_SEEDS,
        help="Comma-separated seed list (default: 0,1,2,3,4).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "results" / "raw",
        help="Output directory for raw eval JSONs.",
    )
    p.add_argument(
        "--all",
        action="store_true",
        help="Evaluate every checkpoint listed in checkpoints/MANIFEST.json.",
    )
    args = p.parse_args()

    if args.all:
        sys.exit(eval_all(args.output))
    if args.model is None:
        p.error("--model is required unless --all is given")
    if not args.model.exists():
        raise SystemExit(f"error: model path not found: {args.model}")
    sys.exit(eval_one(args.model, args.benchmark, args.seeds, args.output))


if __name__ == "__main__":
    main()
