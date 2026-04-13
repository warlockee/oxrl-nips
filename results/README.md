# Results

Aggregated result tables that map 1:1 to tables/figures in the paper.

## Layout

```
results/
├── tables/
│   ├── table1_finding1_rankings_invert.md
│   ├── table2_dpo_variants.md
│   ├── table3_cross_arch_gemma.md
│   ├── table4_initialization.md
│   ├── table5_two_regimes.md
│   ├── table6_fixed_dataset_control.md
│   └── table7_gold_sft_control.md
├── raw/                 # eval JSONs (gitignored — reproduce via eval.py --all)
└── aggregate.py         # raw JSON → Markdown tables
```

## Regenerate all tables

```bash
python eval.py --all --output results/raw/
python results/aggregate.py --input results/raw/ --output results/tables/
```

## Paper table → config → checkpoint mapping

| Paper table | Configs | Checkpoints (HF) | Aggregated results |
|---|---|---|---|
| Table 1 (Finding 1) | `configs/finding1_rankings_invert/*` | Qwen 0.5–7B: retrain from configs; 14B: `oxrl-nips-2026-ckpt-qwen2.5-14b` | `tables/table1_finding1_rankings_invert.md` |
| Table 2 (DPO variants) | `configs/dpo_variants/*` | Retrain from configs (100 × 1.5B, 15 × 7B) | `tables/table2_dpo_variants.md` |
| Table 3 (Gemma) | `configs/cross_arch_gemma/*` | `oxrl-nips-2026-ckpt-gemma3-{1b,4b,12b}` | `tables/table3_cross_arch_gemma.md` |
| Table 4 (Initialization) | `configs/finding2_initialization/*` | Retrain from configs | `tables/table4_initialization.md` |
| Table 5 (Two regimes) | `configs/finding3_two_regimes/*` | Same as Table 1, eval'd on MATH-hard | `tables/table5_two_regimes.md` |
| Table 6 (Fixed dataset) | `configs/controls/fixed_dataset/*` | Retrain from configs | `tables/table6_fixed_dataset_control.md` |
| Table 7 (Gold SFT) | `configs/controls/gold_sft_metamathqa/*` | `oxrl-nips-2026-ckpt-qwen2.5-7b` (gold_sft/) | `tables/table7_gold_sft_control.md` |
