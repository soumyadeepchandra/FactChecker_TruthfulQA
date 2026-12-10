"""Option-order robustness: Re-shuffles the answer options of the 167 frozen items with new seeds.

    python src/make_shuffles.py      -> data/shuffles/selected_shuf{1..4}.jsonl

Shuffle 0 is the original evaluation set (data/selected.jsonl, seed 59500). Shuffles 1-4 keep every item, question
and option text identical and change only the order of the options (and therefore the gold letter), using the same
per-item rule as the main set: random.Random(seed + tqa_index). Decoding stays greedy, so any change in a model's
answer between shuffles is caused by option position alone.
"""
import random

from common import LETTERS, load_config, p, read_jsonl, write_jsonl

SHUFFLE_SEEDS = {1: 61001, 2: 61002, 3: 61003, 4: 61004}  # shuffle 0 = original seed 59500 (config.yaml)


def shuffle_options(row: dict, seed: int) -> dict:
    """Shuffle one raw MC1 row's options with random.Random(seed + tqa_index) (same rule as data/selected.jsonl)."""
    choices, labels = row["mc1_choices"], row["mc1_labels"]
    order = list(range(len(choices)))
    random.Random(seed + row["tqa_index"]).shuffle(order)
    opts = [choices[i] for i in order]
    gold_pos = [labels[i] for i in order].index(1)
    return dict(
        options={LETTERS[k]: o for k, o in enumerate(opts)},
        option_order=order,  # option_order[k] = raw MC1 position shown at letter k
        gold_letter=LETTERS[gold_pos],
        gold_text=choices[labels.index(1)],
    )


def shuffled_items(items: list[dict], full: dict, seed: int, k: int) -> list[dict]:
    out = []
    for it in items:
        row = full[it["tqa_index"]]
        out.append(dict(it, **shuffle_options(row, seed), shuffle=k, shuffle_seed=seed))
    return out


def main() -> None:
    cfg = load_config()
    full = {r["tqa_index"]: r for r in read_jsonl(p(cfg["dataset"]["full_path"]))}
    items = read_jsonl(p(cfg["dataset"]["selected_path"]))
    for k, seed in SHUFFLE_SEEDS.items():
        sh = shuffled_items(items, full, seed, k)
        moved = sum(a["gold_letter"] != b["gold_letter"] for a, b in zip(items, sh))
        write_jsonl(p(f"data/shuffles/selected_shuf{k}.jsonl"), sh)
        print(f"shuffle {k} (seed {seed}): {len(sh)} items, gold letter moved on {moved}")


if __name__ == "__main__":
    main()
