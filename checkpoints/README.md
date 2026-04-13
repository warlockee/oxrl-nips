# Pre-trained checkpoints

Trained checkpoints are hosted on HuggingFace, one repo per model family:

| Repo | Models | Algorithms | Seeds |
|---|---|---|---|
| [`oxrl-nips-2026-ckpt-gemma3-1b`](https://huggingface.co/warlockee/oxrl-nips-2026-ckpt-gemma3-1b) | Gemma 3 1B-IT | DPO, SFT, SimPO | 42, 123, 456 |
| [`oxrl-nips-2026-ckpt-gemma3-4b`](https://huggingface.co/warlockee/oxrl-nips-2026-ckpt-gemma3-4b) | Gemma 3 4B-IT | DPO, SFT, SimPO | 42, 123, 456 |
| [`oxrl-nips-2026-ckpt-gemma3-12b`](https://huggingface.co/warlockee/oxrl-nips-2026-ckpt-gemma3-12b) | Gemma 3 12B-IT | DPO, SimPO | 42, 123, 456 |
| [`oxrl-nips-2026-ckpt-qwen2.5-14b`](https://huggingface.co/warlockee/oxrl-nips-2026-ckpt-qwen2.5-14b) | Qwen 2.5 14B | DPO, SFT, SimPO | 42 |
| [`oxrl-nips-2026-ckpt-qwen2.5-7b`](https://huggingface.co/warlockee/oxrl-nips-2026-ckpt-qwen2.5-7b) | Qwen 2.5 7B-Instruct | DPO, SFT, SimPO (full-FT) + Gold-SFT | 42, 123, 456 |

## Layout

Each repo stores algorithms as subdirectories on the `main` branch (seed 42).
Additional seeds are on branches `seed123`, `seed456`:

```
main branch:
├── dpo/          # seed 42
├── sft/          # seed 42
├── simpo/        # seed 42
└── gold_sft/     # seed 42 (qwen2.5-7b only)

seed123 branch:
├── dpo/          # seed 123
├── sft/          # seed 123
└── ...
```

## Download

```python
# Load a specific checkpoint
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained(
    "warlockee/oxrl-nips-2026-ckpt-gemma3-12b",
    subfolder="dpo",            # algorithm
    revision="main",            # seed 42 (or "seed123", "seed456")
)
```

```bash
# Bulk download one repo
huggingface-cli download warlockee/oxrl-nips-2026-ckpt-gemma3-12b --local-dir ./checkpoints/gemma3-12b/

# Specific seed
huggingface-cli download warlockee/oxrl-nips-2026-ckpt-gemma3-12b --revision seed123 --local-dir ./checkpoints/gemma3-12b-seed123/
```

## Qwen 0.5B / 1.5B / 3B checkpoints

The core Qwen 2.5 {0.5B, 1.5B, 3B} checkpoints from Finding 1 are not hosted
because the model weights were cleaned from local storage after evaluation.
The eval results are preserved and reported in the paper. To reproduce these
checkpoints, use the frozen training configs under
[`configs/finding1_rankings_invert/`](../configs/finding1_rankings_invert/):

```bash
python train.py --config configs/finding1_rankings_invert/qwen_gsm8k/core_math_gsm8k_dpo_qwen15b_gsm8k_s42/config.yaml
```

All data, configs, and hyperparameters needed to reproduce are included in
this repo.
