# Configs

Frozen YAML training configs, grouped by paper section. Every config file in
this tree was used verbatim for a run reported in the paper — do not edit if
you want to reproduce the exact numbers.

## Layout

```
configs/
├── finding1_rankings_invert/   §4.1  Qwen 1.5B→7B DPO vs Self-Play SFT (Table 1)
├── finding2_initialization/    §4.5  Base vs Instruct ablation (Table 4)
├── finding3_two_regimes/       §4.6  GSM8K→MATH regime shift (Table 5)
├── cross_arch_gemma/           §4.2  Gemma 3 1B–12B cross-architecture validation
├── deployment_14b/             §4.3  Qwen 14B deployment scale
├── dpo_variants/               §4.4  20 DPO variants at 1.5B / 7B
├── controls/
│   ├── fixed_dataset/          §4.7  1.5B trained on 14B-generated data
│   └── gold_sft_metamathqa/    §4.8  Gold-data SFT on MetaMathQA
└── ablations/
    ├── batch_size/             App.  bs∈{8,64,128} at 1.5B
    ├── lr_sensitivity/         App.  LR sweeps at 1.5/3/7B
    └── kl_sgrpo/               App.  KL coefficient for SGRPO
```

## Filename convention

```
{model}_{algorithm}[_seed{N}][_{ablation_key}].yaml
```

Examples:
- `qwen2.5-7b-instruct_dpo.yaml` — main run, uses a per-run seed sweep
- `qwen2.5-1.5b-instruct_dpo_bs128.yaml` — batch-size ablation variant
- `qwen2.5-3b-instruct_dpo_lr3e-7.yaml` — LR sensitivity sweep variant

## Running a config

```bash
# From the repo root
bash scripts/train.sh configs/finding1_rankings_invert/qwen2.5-7b-instruct_dpo.yaml
```

`train.sh` dispatches online RL algos (GRPO/SGRPO/PPO) to `oxrl.main_rl` and
offline methods (DPO/SimPO/SFT/SP-SFT/KTO) to `oxrl.main_sl`.

## Paper table → config mapping

For each paper table, the exact configs used are listed in
[`../results/README.md`](../results/README.md).
