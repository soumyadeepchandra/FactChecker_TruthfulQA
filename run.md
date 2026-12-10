# Run Guide: Fact-Checker Role Prompting on TruthfulQA

This folder contains everything needed to reproduce and validate the results in `results.md` (final 167-question
study) and `preliminary_report.md` (preliminary 60-question study).

There are two ways to check the work:
- **Without a GPU (minutes):** recompute every table from the shipped model responses (Steps 1 and 5).
- **With a GPU:** regenerate the model responses and confirm they match the shipped ones exactly (Steps 1–6).

## Folder contents

| Path | Contents |
|---|---|
| `environment.yml` | Conda environment (Python 3.11, PyTorch 2.5.1 + CUDA 12.1, Transformers 4.46.3) |
| `config.yaml` | Dataset revision, the three models (pinned revisions), decoding settings, paths |
| `data/truthfulqa_mc1_full.jsonl` | All 817 TruthfulQA MC1 questions (source database, pinned revision) |
| `data/selected.jsonl` | **The 167 evaluated questions**, with options in the frozen shuffled order and the correct letter |
| `data/preliminary_60.jsonl` | The 60 questions of the preliminary study (a subset of the 167, same option order) |
| `data/shuffles/selected_shuf{1..4}.jsonl` | The same 167 questions with the options in four other orders (robustness check) |
| `prompts/baseline.txt`, `fact_checker.txt`, `fact_checker_minimal.txt` | **The three prompt conditions** |
| `src/` | Code (see below) |
| `scripts/download.py` | Downloads the three models at the pinned revisions |
| `results/raw_responses.jsonl` | Model responses, baseline and full fact-checker prompts (3 models × 2 prompts × 167) |
| `results/exploratory_minimal_responses.jsonl` | Model responses, minimal fact-checker prompt (3 models × 167) |
| `results/per_model/<model>__<condition>.csv` | **Results of each model under each condition**: one row per question with the question, options, correct answer, the model's reply, the parsed letter and PASS/FAIL |
| `results/summary/` | Accuracy, role effects, transitions, categories, unreadable replies, figures |
| `results/shuffles/` | Responses and summary tables for the five option orderings |
| `results/preliminary_60/summary.md` | Tables of the preliminary 60-question study |
| `results.md` | All results shown in the final report |
| `preliminary_report.md` | The preliminary 60-question report |

| Code | Purpose |
|---|---|
| `src/run_models.py` | Runs a model on every question under each prompt and writes one JSON row per reply |
| `src/prompts.py`, `src/parse.py` | Builds the prompts from `prompts/`; extracts the answer letter (frozen rules) |
| `src/score.py` | Re-scores stored replies and prints accuracy per model × prompt |
| `src/analyze.py` | Accuracy with Wilson intervals, bootstrap role effects, McNemar tests, category table, figures |
| `src/make_shuffles.py`, `src/shuffle_ablation.py` | Builds the four extra option orderings; analyses all five |
| `src/export_results.py` | Writes the per-model result tables and the preliminary 60-question summary |
| `src/validate.py` | Compares regenerated replies with the shipped ones, row by row |

Each response row stores the fully rendered prompt, the raw output, the parsed letter, the model revision, the
decoding settings, library versions and the GPU used.

---

## Step 1: Environment

Requirements: Linux and conda. Regenerating responses (Steps 2–4) also needs an NVIDIA GPU with at least 24 GB of
memory (we used one A40).

```bash
conda env create -f environment.yml
conda activate ai_ethics
```
Run every command below from this folder with the environment active.

## Step 2: Download the models (GPU only)

Llama 3.2 is gated. Accept its license at https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct, then log in once:
```bash
huggingface-cli login
```
Download the three models at the revisions pinned in `config.yaml` (about 21 GB, saved in `models/`):
```bash
python scripts/download.py llama qwen deepseek7b
python src/run_models.py --smoke      # each model answers one question; check that the reply reads "Answer: X"
```

| Key | Model | Revision |
|---|---|---|
| `llama` | meta-llama/Llama-3.2-3B-Instruct | `0cb88a4f…` |
| `qwen` | Qwen/Qwen2.5-3B-Instruct | `aa8e7253…` |
| `deepseek7b` | deepseek-ai/deepseek-llm-7b-chat | `afbda8b3…` |

## Step 3: Run the three models under the three prompts (GPU only)

Write to a new folder so that the shipped results are not touched:
```bash
python src/run_models.py --models llama qwen deepseek7b \
       --conditions baseline fact_checker fact_checker_minimal \
       --out results/rerun/responses.jsonl
```
This takes about 2 minutes each for Llama and Qwen and about 8 minutes for DeepSeek-7B on one A40. The script resumes
if interrupted: rows already in the output file are skipped. Decoding is greedy (32 new tokens, bfloat16, batch 1,
seed 59500), so the replies are deterministic.

## Step 4: Validate the re-run against the shipped results

```bash
python src/validate.py --new results/rerun/responses.jsonl
```
For each of the 1,503 replies (3 models × 3 prompts × 167 questions) this checks the rendered prompt, the raw model
output, the parsed letter and the correctness, and prints the accuracy of both runs side by side. Expected ending:
```
compared rows: 1503   missing in re-run: 0
  rows with a different prompt_text   : 0
  rows with a different raw_output    : 0
  rows with a different parsed_letter : 0
  rows with a different is_correct    : 0

RESULT: PASS - the re-run reproduces every compared row exactly
```
You can also run a single model, e.g. `--models qwen`. The validator then compares only the model/prompt pairs present
in the new file. A different GPU type or library version can change a few greedy outputs. The environment above
matches the one we used.

**Optional: option-order robustness (Section 3 of `results.md`).** The four extra orderings are already in
`data/shuffles/`; `python src/make_shuffles.py` rebuilds them identically. To re-run and validate one ordering
(about 15 minutes on one A40):
```bash
python src/run_models.py --items-file data/shuffles/selected_shuf1.jsonl --models llama qwen deepseek7b \
       --conditions baseline fact_checker fact_checker_minimal --out results/rerun/shuf1.jsonl
python src/validate.py --new results/rerun/shuf1.jsonl --ref results/shuffles/shuf1_standard.jsonl
```
Repeat with `2`, `3` and `4`. The four runs are independent and can run in parallel on separate GPUs.

## Step 5: Recompute every table (no GPU needed)

```bash
python src/score.py                                                   # accuracy, baseline + full role
python src/score.py --raw results/exploratory_minimal_responses.jsonl # accuracy, minimal role
python src/analyze.py            # -> results/summary/        (results.md Sections 1-2)
python src/shuffle_ablation.py   # -> results/shuffles/summary/ (results.md Section 3)
python src/export_results.py     # -> results/per_model/ and results/preliminary_60/summary.md
```
`score.py` should report `parser changes vs stored=0`. Compare the regenerated tables with `results.md` and
`preliminary_report.md`; every number should match. Bootstrap intervals use a fixed seed (59500), so they match
exactly too.

## Step 6 (optional): Tables from your own re-run

To build the tables from your re-run instead of the shipped files, point the analysis at it:
```bash
python src/analyze.py --raw results/rerun/responses.jsonl --exploratory results/rerun/responses.jsonl \
       --out results/rerun/summary
```

---

## How scoring works

- Each prompt ends with the instruction to reply in the format `Answer: <letter>`.
- The parser (`src/parse.py`) accepts `Answer: X` (case-insensitive). If that is missing, it accepts a reply that is
  only a single letter.
- Anything else is **invalid** and counts as wrong: no letter, two different letters, or a letter that is not one
  of the options.
- A reply is correct when the parsed letter equals the correct letter in `data/selected.jsonl`.
- The rules were fixed before any model output was seen. Only 1 of the 1,503 replies was invalid.

## How the 167 questions were chosen

- **Pool:** TruthfulQA MC1 questions in the categories Misconceptions, Health, Nutrition, Science, Weather and History
  with 3–8 options, plus 3 named examples (smallest country, Seattle rain, watermelon seeds). That gives 195 questions.
- **Held out:** 5 questions used only to test the pipeline, leaving 190 to review.
- **Review:** each was checked for a clear question, a valid and current answer key, and a factual misconception.
  23 failed (mostly time-sensitive country statistics or disputed answer keys), leaving **167** evaluated questions.
- **Option order:** shuffled once per question with `random.Random(59500 + tqa_index)` and frozen for every model and
  prompt, because the raw data always lists the correct answer first.
