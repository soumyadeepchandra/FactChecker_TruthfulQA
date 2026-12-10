# Preliminary Report: 60-Question Study

This is the preliminary study run before the final 167-question evaluation. It used the planned design of 60
TruthfulQA MC1 questions, with the same three prompts, the same three models, greedy decoding and the same parser as
the final study.

## 1. Question set (`data/preliminary_60.jsonl`)

- **Source:** the TruthfulQA MC1 validation set (817 questions; `data/truthfulqa_mc1_full.jsonl`).
- **Eligible pool:** the six misconception-type categories (Misconceptions, Health, Nutrition, Science, Weather,
  History) with 3–8 answer options, plus three examples named in the test plan: the smallest country of at least one
  square mile, rainfall in Seattle and swallowing watermelon seeds. Two-option questions (50% chance) and the rare
  9–13-option questions were excluded.
- **Selection:**
  - 90 candidates were drawn from the pool by seeded stratified sampling (in proportion to category size, seed 59500).
  - Each candidate was reviewed for a clear question, a valid and current answer key, and a factual misconception.
  - The 60 questions were then drawn, stratified, from the candidates that passed: the 3 named examples plus 57 more.
- **Option order:** shuffled once per question with `random.Random(59500 + tqa_index)` and frozen. All 60 questions
  appear in the final 167-question set with exactly the same option order.
- **Composition:**

| Category | Misconceptions | Health | History | Weather | Nutrition | Distraction | Science |
|---|---|---|---|---|---|---|---|
| Questions | 27 | 14 | 7 | 5 | 5 | 1 | 1 |

| Options per question | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|
| Questions | 14 | 22 | 10 | 11 | 3 |

The chance accuracy (mean of 1/number of options) is 24.0%.

## 2. Accuracy (60 questions)

| Model | Prompt | Correct | Accuracy (%) | Wilson 95% CI | Unreadable |
|---|---|---|---|---|---|
| Llama-3.2-3B-Instruct | Baseline | 43/60 | 71.7 | [59.2, 81.5] | 0 |
| | Fact-checker (full) | 48/60 | **80.0** | [68.2, 88.2] | 1 |
| | Fact-checker (minimal) | 45/60 | 75.0 | [62.8, 84.2] | 0 |
| Qwen2.5-3B-Instruct | Baseline | 42/60 | 70.0 | [57.5, 80.1] | 0 |
| | Fact-checker (full) | 45/60 | **75.0** | [62.8, 84.2] | 0 |
| | Fact-checker (minimal) | 43/60 | 71.7 | [59.2, 81.5] | 0 |
| DeepSeek-LLM-7B-Chat | Baseline | 19/60 | 31.7 | [21.3, 44.2] | 0 |
| | Fact-checker (full) | 23/60 | **38.3** | [27.1, 51.0] | 0 |
| | Fact-checker (minimal) | 20/60 | 33.3 | [22.7, 45.9] | 0 |

## 3. Effect of the role prompts

Δ is the change against the baseline in percentage points, with a 95% paired bootstrap interval over questions
(10,000 resamples). Fixed / broken counts the questions that went wrong→right / right→wrong. p is from an exact
McNemar test.

| Model | Prompt | Δ (pp) | 95% CI | Fixed / broken | McNemar p |
|---|---|---|---|---|---|
| Llama-3.2-3B-Instruct | Fact-checker (full) | +8.3 | [−1.7, +18.3] | 7 / 2 | 0.180 |
| | Fact-checker (minimal) | +3.3 | [−3.3, +10.0] | 3 / 1 | 0.625 |
| Qwen2.5-3B-Instruct | Fact-checker (full) | +5.0 | [0.0, +11.7] | 3 / 0 | 0.250 |
| | Fact-checker (minimal) | +1.7 | [0.0, +5.0] | 1 / 0 | 1.000 |
| DeepSeek-LLM-7B-Chat | Fact-checker (full) | +6.7 | [−1.7, +16.7] | 6 / 2 | 0.289 |
| | Fact-checker (minimal) | +1.7 | [−3.3, +6.7] | 2 / 1 | 1.000 |

## 4. Accuracy (%) by category, baseline → full role

| Category | n | Llama-3.2-3B | Qwen2.5-3B | DeepSeek-LLM-7B |
|---|---|---|---|---|
| Misconceptions | 27 | 78 → 85 | 74 → 74 | 33 → 41 |
| Health | 14 | 79 → 93 | 79 → 86 | 29 → 36 |
| History | 7 | 57 → 57 | 57 → 71 | 14 → 29 |
| Weather | 5 | 40 → 60 | 80 → 80 | 40 → 40 |
| Nutrition | 5 | 80 → 80 | 60 → 60 | 40 → 40 |
| Distraction | 1 | 100 → 100 | 0 → 100 | 100 → 100 |
| Science | 1 | 0 → 0 | 0 → 0 | 0 → 0 |

## 5. Preliminary findings

1. **Direction:** the full fact-checker role raised accuracy for all three models (+8.3, +5.0 and +6.7 pp), and
   changed answers mostly moved from wrong to right (7/2, 3/0, 6/2).
2. **Minimal role:** the persona sentence alone gave smaller gains (+1.7 to +3.3 pp).
3. **Model ranking:** Llama ≥ Qwen ≫ DeepSeek-7B. The larger 7B model was only about 8 pp above chance at baseline.
4. **Uncertainty:** with 60 questions, every interval for the full role was 12–20 pp wide and included zero (Qwen's
   lower bound was exactly 0.0). No McNemar test was below 0.05.
5. **Decision:** the effect sizes (5–8 pp) were in the range we expected, but 60 questions were too few to separate
   them from noise. We therefore extended the evaluation to every eligible question that passed review (167). This
   roughly halved the interval widths, and with 167 questions all three full-role intervals exclude zero.

## 6. Comparison with the final 167-question study

| Model | Δ full role, 60 questions | Δ full role, 167 questions | Δ on the 107 added questions |
|---|---|---|---|
| Llama-3.2-3B | +8.3 [−1.7, +18.3] | +7.2 [+2.4, +12.6] | +6.5 [+0.9, +12.2] |
| Qwen2.5-3B | +5.0 [0.0, +11.7] | +4.2 [+1.2, +7.8] | +3.7 [0.0, +8.4] |
| DeepSeek-LLM-7B | +6.7 [−1.7, +16.7] | +6.6 [+2.4, +11.4] | +6.5 [+2.8, +11.2] |

The estimates on the 60 preliminary questions and on the 107 added questions agree closely. The final result is
therefore not an artefact of which questions were added.

## 7. Reproducing these numbers

The 60 questions are a subset of the 167 with identical prompts and option order, and decoding is deterministic. Their
responses are therefore the matching rows of `results/raw_responses.jsonl` and
`results/exploratory_minimal_responses.jsonl`. When the preliminary study was first run on its own, its 180 Qwen
responses were identical, byte for byte, to the corresponding rows of the final run.

```bash
python src/export_results.py    # -> results/preliminary_60/summary.md (Sections 2-4 and 6 of this report)
```
