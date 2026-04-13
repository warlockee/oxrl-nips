# Do Post-Training Algorithms Actually Differ on Mathematical Reasoning at Scale?

This repository is the official implementation of
**[Do Post-Training Algorithms Actually Differ on Mathematical Reasoning at Scale?](https://arxiv.org/abs/TODO)**
(NeurIPS 2026 Datasets & Benchmarks Track).

> Practitioners routinely benchmark post-training algorithms — DPO, SimPO, KTO,
> GRPO, and dozens of variants — at small scale, then deploy the winner at large
> scale. We show this practice is *anti-predictive* for mathematical reasoning:
> algorithm rankings invert as models grow. In a controlled study spanning ~350
> training runs across two model families (Qwen 2.5 0.5B–14B, Gemma 3 1B–12B),
> 8 algorithms, 20 DPO variants, and up to N=5 seeds, we find:
> **(1)** rankings invert with scale, **(2)** initialization dominates algorithm
> choice, and **(3)** apparent differences split into two regimes — format
> compliance at small scale, architecture-specific reasoning at large scale.

- 📄 **Paper:** `TODO arxiv/openreview link`
- 🧪 **Framework:** [`warlockee/oxRL`](https://github.com/warlockee/oxRL) — the training/eval framework used for every run, pinned in `requirements.txt`
- 💾 **Data:** [`warlockee/oxrl-nips-2026`](https://huggingface.co/datasets/warlockee/oxrl-nips-2026) on HuggingFace (78 parquets, 92 MB)
- 💾 **Checkpoints:** [`warlockee/oxrl-nips-2026-ckpt-*`](https://huggingface.co/warlockee) on HuggingFace (per-model-family repos, seeds as branches)
- 📊 **Croissant metadata:** [`croissant.json`](croissant.json)
- 📋 **Datasheet:** [`DATASHEET.md`](DATASHEET.md)

## Requirements

To install requirements:

```bash
pip install -r requirements.txt
```

This installs `oxrl` pinned to the exact commit used for the paper, plus all
training/eval dependencies. Tested with Python 3.10 on Linux + CUDA 12.1.

To download data and pre-trained checkpoints:

```bash
# Datasets (92 MB)
pip install datasets
python -c "from datasets import load_dataset; load_dataset('warlockee/oxrl-nips-2026')"

# Or via CLI
huggingface-cli download warlockee/oxrl-nips-2026 --repo-type dataset --local-dir ./data/

# Checkpoints (example: Gemma 3 12B DPO, seed 42)
huggingface-cli download warlockee/oxrl-nips-2026-ckpt-gemma3-12b --local-dir ./checkpoints/gemma3-12b/
```

Hardware used in the paper:
- **Training:** 8× H100 80GB per run (DeepSpeed ZeRO-3, bf16). Configs ≤ 1.5B fit on 4× A100 40GB with reduced micro-batch.
- **Evaluation:** 1× H100 80GB per run (vLLM backend).

## Training

Every experiment in the paper has a frozen YAML config under
[`configs/`](configs/) grouped by paper section. To train a single run:

```bash
python train.py --config configs/finding1_rankings_invert/qwen2.5-7b-instruct_dpo.yaml
```

To reproduce an entire paper table (launches all seeds in parallel on a local
multi-GPU host or SLURM):

```bash
python train.py --table finding1            # Table 1: rankings invert with scale
python train.py --table finding2            # Table 4: initialization ablation
python train.py --table finding3            # Table 5: two regimes
python train.py --table cross_arch_gemma    # Table 3: Gemma cross-architecture
python train.py --table deployment_14b      # Qwen 14B deployment scale
python train.py --table dpo_variants        # Table 2: 20 DPO variants
python train.py --table controls            # Tables 6,7: fixed-dataset & gold-SFT
python train.py --table ablations           # Appendix: batch-size, LR, KL sweeps
```

Training hyperparameters (LR, β, seeds, batch size, optimizer steps) are
**frozen per YAML** and match the exact values reported in the paper appendix.
Do not edit them if you want to reproduce the reported numbers. See
[`configs/README.md`](configs/README.md) for the full paper-table → config
mapping and the file-naming convention.

Under the hood, `train.py` dispatches online RL algorithms (GRPO, SGRPO, PPO)
to `oxrl.main_rl` and offline algorithms (DPO, SimPO, SFT, Self-Play SFT, KTO,
IPO) to `oxrl.main_sl`, using the `algorithm` field of the YAML.

## Evaluation

To evaluate a trained checkpoint on GSM8K (strict-match, N=5 seeds via vLLM):

```bash
python eval.py --model checkpoints/qwen2.5-7b-instruct/dpo/seed0 --benchmark gsm8k
```

To evaluate on MATH (hard subset, used in §4.6 two-regimes analysis):

```bash
python eval.py --model checkpoints/qwen2.5-7b-instruct/dpo/seed0 --benchmark math_hard
```

To reproduce every eval in the paper (~350 runs) and dump raw JSONs to
`results/raw/`:

```bash
python eval.py --all --output results/raw/
```

`eval.py` is a thin wrapper around `python -m oxrl.eval.run_eval --backend vllm`,
which yields ~60 s/run (vs ~55 min on the HF backend).

## Pre-trained Models

Trained checkpoints are hosted on HuggingFace, one repo per model family.
Seed 42 is on the `main` branch; additional seeds on `seed123` / `seed456` branches.

- [**Gemma 3 12B-IT**](https://huggingface.co/warlockee/oxrl-nips-2026-ckpt-gemma3-12b) — DPO (87.4%), SimPO (79.3%) on GSM8K. Cross-architecture validation (§4.2).
- [**Gemma 3 4B-IT**](https://huggingface.co/warlockee/oxrl-nips-2026-ckpt-gemma3-4b) — DPO, SFT, SimPO × 3 seeds. Mid-scale Gemma cross-arch.
- [**Gemma 3 1B-IT**](https://huggingface.co/warlockee/oxrl-nips-2026-ckpt-gemma3-1b) — DPO, SFT, SimPO × 3 seeds. Small-scale Gemma (SFT wins at 1B).
- [**Qwen 2.5 14B**](https://huggingface.co/warlockee/oxrl-nips-2026-ckpt-qwen2.5-14b) — DPO (86.8%), SFT (84.5%), SimPO (86.5%). Deployment scale (§4.3).
- [**Qwen 2.5 7B-Instruct**](https://huggingface.co/warlockee/oxrl-nips-2026-ckpt-qwen2.5-7b) — Full-FT DPO/SFT/SimPO + Gold-SFT MetaMathQA control (§4.8).

```python
# Load a checkpoint directly
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained(
    "warlockee/oxrl-nips-2026-ckpt-gemma3-12b",
    subfolder="dpo",       # algorithm subdirectory
    revision="main",       # seed 42 (or "seed123", "seed456")
)
```

```bash
# Bulk download
huggingface-cli download warlockee/oxrl-nips-2026-ckpt-gemma3-12b --local-dir ./checkpoints/gemma3-12b/
```

**Note:** Qwen 2.5 {0.5B, 1.5B, 3B} checkpoints from Finding 1 are not hosted
(weights cleaned from storage after evaluation). All eval results are preserved
in the tables below, and the runs are fully reproducible from the frozen configs
under [`configs/finding1_rankings_invert/`](configs/finding1_rankings_invert/).
See [`checkpoints/README.md`](checkpoints/README.md) for details.

## Results

Our trained models achieve the following performance:

### Finding 1 — Rankings invert with scale (GSM8K strict-match, N=5 seeds)

Leaderboard: [GSM8K on Paperswithcode](https://paperswithcode.com/sota/arithmetic-reasoning-on-gsm8k)

| Model                   | DPO               | Self-Play SFT      | SGRPO              | SimPO              | Δ (DPO − SP-SFT) |
|-------------------------|-------------------|--------------------|--------------------|--------------------|--------------------|
| Qwen 2.5 1.5B-Instruct  | 49.08 ± 0.61 (N=5) | **54.36 ± 0.59** (N=5) | **58.00 ± 0.57** (N=3) | 38.67 ± 1.78 (N=5) | **−5.3 pp** (SFT wins) |
| Qwen 2.5 7B-Instruct    | **83.50 ± 0.50** (N=3) | 77.38 ± 1.36 (N=3) | —                  | **84.38 ± 2.04** (N=3) | **+6.1 pp** (DPO wins) |
| Qwen 2.5 14B            | **86.78 ± 0.23** (N=3) | 84.53 ± 0.18 (N=3) | —                  | 86.48 ± 0.68 (N=3) | **+2.2 pp** (DPO wins) |
| Gemma 3 1B-IT           | 21.53 ± 2.76 (N=3) | **26.71 ± 0.24** (N=3) | —                  | 4.12 ± 1.80 (N=3) | **−5.2 pp** (SFT wins) |
| Gemma 3 12B-IT          | **87.36 ± 0.29** (N=3) | —                  | —                  | 79.30 (N=1)       | DPO dominates      |

Base model (no post-training): 1.5B=31.2%, 7B=75.8%, 14B=79.5%, Gemma 1B=~15%, Gemma 12B=~82%.

### Finding 2 — Initialization dominates (GSM8K, inter-algorithm spread)

| Model           | Spread from Instruct | Spread from Base | Compression |
|-----------------|----------------------|------------------|-------------|
| Qwen 2.5 1.5B   | 15.7 pp              | 1.07 pp          | **14.7×**   |
| Qwen 2.5 7B     | 6.00 pp              | 1.82 pp          | **3.3×**    |

### Finding 3 — Two regimes (≤1.5B GSM8K spread vs MATH spread)

| Scale         | GSM8K spread | MATH spread | Compression |
|---------------|--------------|-------------|-------------|
| ≤1.5B         | 19.3 pp      | 0.54 pp     | **36×**     |

Full per-table results (including all 20 DPO variants, every ablation, every
seed, Welch t-statistics, and confidence intervals) live under
[`results/tables/`](results/tables/). To regenerate every table from the raw
eval JSONs:

```bash
python -m results.aggregate --input results/raw/ --output results/tables/
```

## Reproducing a single result end-to-end

The fastest path from clone → paper's headline number:

```bash
git clone https://github.com/warlockee/oxrl-nips.git && cd oxrl-nips
pip install -r requirements.txt
huggingface-cli download warlockee/oxrl-nips-2026 --repo-type dataset --local-dir ./
python train.py --config configs/cross_arch_gemma/dpo_gemma3_12b_gsm8k_s42/config.yaml
python eval.py --model checkpoints/runs/dpo_gemma3_12b_gsm8k_s42 --benchmark gsm8k
```

Expected runtime on 8× H100: training ~3h, eval ~1 min. Expected result: the
Finding 1 value in the table above, within 0.3 pp across seeds.

## Citation

```bibtex
@inproceedings{oxrl2026,
  title     = {Do Post-Training Algorithms Actually Differ on Mathematical Reasoning at Scale?},
  author    = {TODO (anonymous submission; will be de-anonymized upon acceptance)},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track},
  year      = {2026},
  url       = {TODO}
}
```

## Contributing

Code is released under the **Apache 2.0 License** (see [LICENSE](LICENSE)).
Issues and pull requests are welcome at
[github.com/warlockee/oxrl-nips/issues](https://github.com/warlockee/oxrl-nips/issues).

**Data derivatives** follow the licenses of their source datasets (GSM8K
— MIT; MATH — MIT; MetaMathQA — MIT). **Model checkpoints** inherit the
licenses of their base models (Qwen 2.5 — Apache 2.0 / Qwen License; Gemma 3
— Gemma Terms of Use).

See [`DATASHEET.md`](DATASHEET.md) for the full datasheet-for-datasets
documentation of every derived dataset released here, and [`croissant.json`](croissant.json)
for machine-readable Croissant metadata (required for the NeurIPS 2026
Datasets & Benchmarks Track).

## Acknowledgements

Built on the [oxRL](https://github.com/warlockee/oxRL) post-training framework.
