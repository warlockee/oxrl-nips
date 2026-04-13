# Data

All preprocessed self-play datasets used in the paper are hosted on
[HuggingFace](https://huggingface.co/datasets/warlockee/oxrl-nips-2026).

## Download

```python
# One-liner via the datasets library
from datasets import load_dataset
ds = load_dataset("warlockee/oxrl-nips-2026", data_files="data/gsm8k_qwen2.5-7b-instruct_prefs_train.parquet")
```

```bash
# Or bulk-download all 78 parquets via huggingface-cli
huggingface-cli download warlockee/oxrl-nips-2026 --repo-type dataset --local-dir .
```

Total size: **91.9 MB** (78 parquet files).

## Contents

Every `*.parquet` file contains rows of the shape:

```python
{
    "prompt": [{"role": "user", "content": "..."}],
    "answer": "...",              # ground-truth GSM8K/MATH answer
    "chosen": "...",              # self-play trajectory graded correct (DPO/preference)
    "rejected": "...",            # self-play trajectory graded incorrect (DPO/preference)
    "chosen_reward": float,       # reward score
    "rejected_reward": float,     # reward score
}
```

See [`oxrl.datasets`](https://github.com/warlockee/oxRL/tree/main/oxrl/datasets)
for the exact schema loaders.

## Regenerating from scratch

If you want to regenerate self-play data (e.g. on a different base model):

```bash
bash ../scripts/generate_selfplay_data.sh \
    --model Qwen/Qwen2.5-7B-Instruct \
    --task gsm8k \
    --n-samples 8 \
    --out data/gsm8k_qwen2.5-7b-instruct_wsp_train.parquet
```

This runs vLLM inference to generate N candidate trajectories per prompt,
grades them against the ground-truth answer, and writes preference pairs
(chosen = correct, rejected = incorrect). Expect ~20 min on 1x H100 for 7.5k
GSM8K prompts.
