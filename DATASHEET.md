# Datasheet for the oxrl-nips-2026 datasets

Following [Gebru et al., "Datasheets for Datasets"](https://arxiv.org/abs/1803.09010).
Required by the NeurIPS 2026 Datasets & Benchmarks Track.

## Motivation

**For what purpose was the dataset created?**
To support the study "Do Post-Training Algorithms Actually Differ on
Mathematical Reasoning at Scale?" (NeurIPS 2026 D&B). Existing math-reasoning
datasets (GSM8K, MATH, MetaMathQA) lack per-model self-play trajectories needed
to compare DPO-family and SFT-family post-training methods under a controlled,
practitioner-style workflow. The released derived datasets fill that gap.

**Who created the dataset and on behalf of which entity?**
Anonymous authors for a NeurIPS 2026 submission. Will be de-anonymized upon
acceptance.

**Who funded the creation of the dataset?**
TODO funding acknowledgement.

## Composition

**What do the instances represent?**
Each instance is one (prompt, chosen-trajectory, rejected-trajectory,
gold-answer) tuple derived from a source math benchmark (GSM8K or MATH-hard).

**How many instances are there in total?**
- Self-play GSM8K: ~7.5k train / ~1.3k test per model size, × 8 model sizes = ~70k rows total
- Self-play MATH-hard: ~7.5k train / ~1.3k test per Qwen size, × 4 sizes = ~35k rows total
- MetaMathQA gold-SFT: ~40k rows
- Total: **~145k rows** across all derived parquets

**Does the dataset contain all possible instances or is it a sample?**
Sample. We run N=8 trajectories per prompt and keep prompts that yield at least
one correct and one incorrect trajectory (for DPO) or at least one correct
trajectory (for SFT/Self-Play SFT).

**What data does each instance consist of?**
Raw text — chat-formatted prompts, model-generated trajectories, and
ground-truth answer strings.

**Is there a label or target associated with each instance?**
Yes. Chosen/rejected labels are assigned by exact-match grading against the
ground-truth GSM8K / MATH answer.

**Is any information missing from individual instances?**
No.

**Are relationships between individual instances made explicit?**
Yes — all rows derived from the same source prompt share a `prompt` field.

**Are there recommended data splits?**
Yes. Train/test splits follow the original GSM8K and MATH splits; we release
both `_train` and `_test` parquets. The MetaMathQA gold-SFT file is
train-only (evaluated on GSM8K test).

**Are there any errors, sources of noise, or redundancies?**
Chosen/rejected labels are exact-match based and therefore inherit any issues
with exact-match grading of free-form math output (e.g., formatting variance).
The paper's §4.6 two-regimes analysis quantifies this.

**Is the dataset self-contained, or does it link to external resources?**
Self-contained parquets. Prompts derive from GSM8K, MATH, and MetaMathQA
(released under MIT licenses; we redistribute only derived trajectories,
which carry the licenses of the generating model weights).

**Does the dataset contain data that might be considered confidential?**
No.

**Does the dataset contain data that, if viewed directly, might be offensive,
insulting, threatening, or otherwise cause anxiety?**
No — all content is grade-school and competition math word problems.

## Collection process

**How was the data associated with each instance acquired?**
Trajectories generated via vLLM inference from each of {Qwen 2.5 0.5B/1.5B/3B/7B/14B,
Gemma 3 1B/4B/12B} Instruct models on GSM8K and MATH prompts. Sampling
temperature = 1.0, top-p = 1.0, max new tokens = 1024, N = 8 trajectories
per prompt. Correctness graded by exact-match on the final answer after
`\boxed{}` or "The answer is" extraction.

**What mechanisms or procedures were used to collect the data?**
`oxrl.data.selfplay` generation pipeline — see
`scripts/generate_selfplay_data.sh` for the exact command.

**If the dataset is a sample, what was the sampling strategy?**
Deterministic — every prompt in the source GSM8K / MATH train/test split
was used. Only rows with at least one correct and one incorrect trajectory
were retained for DPO-family training; rows with at least one correct
trajectory were retained for SFT / Self-Play SFT training.

**Who was involved in the data collection process?**
Anonymous authors; no crowdworkers or human annotators were involved. Grading
is fully automated.

**Over what timeframe was the data collected?**
January–April 2026.

**Were any ethical review processes conducted?**
Not required — no human subjects, no personal data, no sensitive content.
Source benchmarks (GSM8K, MATH, MetaMathQA) are established public datasets.

## Preprocessing / cleaning / labeling

**Was any preprocessing / cleaning / labeling done?**
Yes — trajectories are deduplicated within a prompt, and the correct/incorrect
labels are assigned by answer exact-match. No text rewriting or filtering beyond
that.

**Was the "raw" data saved?**
Yes — raw generation logs are retained internally. Not released due to size
(~1 TB). The released parquets are fully reproducible from
`scripts/generate_selfplay_data.sh` given the same base models and seeds.

**Is the preprocessing software available?**
Yes — see `oxrl.data.selfplay` in the
[oxRL](https://github.com/warlockee/oxRL) framework.

## Uses

**Has the dataset been used for any tasks already?**
Only for this paper's experiments — comparing 8 post-training algorithms and
20 DPO variants across Qwen 2.5 and Gemma 3 model families.

**What other tasks could the dataset be used for?**
Benchmarking any new post-training algorithm for math reasoning, ablating
self-play data quality, studying scale-dependent algorithm behavior, and
training reward models for math reasoning.

**Is there anything about the composition of the dataset that might impact future uses?**
Yes — (1) the trajectories are generated from specific base-model checkpoints
and inherit their biases; (2) grading is exact-match and may penalize
semantically-correct but differently-formatted answers; (3) the self-play
paradigm means each dataset is *model-specific* — do not use a Qwen-1.5B
self-play file to train a Qwen-7B model unless you explicitly want the
§4.7 fixed-dataset control condition.

**Are there tasks for which the dataset should not be used?**
Do not use these datasets to make claims about instruction-following, safety,
or creative-writing post-training — the paper's findings are scoped to
mathematical reasoning only.

## Distribution

**How will the dataset be distributed?**
HuggingFace dataset repo:
[`warlockee/oxrl-nips-2026`](https://huggingface.co/datasets/warlockee/oxrl-nips-2026).
Public, no authentication required. Accessible via
`datasets.load_dataset("warlockee/oxrl-nips-2026")` or direct HTTPS download.

**When will the dataset be distributed?**
At submission time (2026-04-13) and maintained through publication.

**Will the dataset be distributed under a copyright or other IP license?**
Apache 2.0 for the derived data (same as this repository). Source benchmarks
retain their original licenses (GSM8K — MIT; MATH — MIT; MetaMathQA — MIT).
Trajectories generated from Qwen 2.5 / Gemma 3 inherit those models'
respective terms of use for any downstream deployment.

**Have any third parties imposed IP-based or other restrictions on the data?**
Only the base-model licenses (Qwen License, Gemma Terms of Use). We believe
redistribution of derived trajectories for research falls within the
acceptable-use provisions of both licenses, but users are responsible for
complying with the underlying model licenses when deploying trained
checkpoints.

## Maintenance

**Who will be maintaining the dataset?**
Anonymous authors through NeurIPS 2026; de-anonymized contact information
will be added to this datasheet upon acceptance.

**Is there an erratum?**
A changelog is maintained at the top of this file and in
`checkpoints/MANIFEST.json`. No errata as of initial release.

**Will the dataset be updated?**
Only to fix reproducibility-breaking bugs. The frozen configs and checkpoints
corresponding to the published paper will remain immutable; any corrections
will be versioned (`v1.0.0`, `v1.0.1`, ...).

**If others want to contribute to the dataset, is there a mechanism to do so?**
Yes — issues and pull requests at
[github.com/warlockee/oxrl-nips/issues](https://github.com/warlockee/oxrl-nips/issues).
