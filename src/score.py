"""Re-score stored responses with the frozen parser and print accuracy per model x condition.

    python src/score.py                                   # results/raw_responses.jsonl (baseline + full role)
    python src/score.py --raw results/exploratory_minimal_responses.jsonl

The response files are never modified; parser columns are recomputed from raw_output on load.
"""
import argparse
from pathlib import Path

import pandas as pd

from common import load_config, p, read_jsonl
from parse import answer_text, score_row


def load_scored(raw_path) -> pd.DataFrame:
    """Load raw rows and recompute parser columns with the *current* parser."""
    df = pd.DataFrame(read_jsonl(raw_path))
    s = df.apply(lambda r: score_row(answer_text(r.to_dict()), r.n_options, r.gold_letter), axis=1, result_type="expand")
    df["stored_parsed_letter"] = df.parsed_letter
    for c in s.columns:
        df[c] = s[c]
    df["parsed_letter"] = df.parsed_letter.where(df.parsed_letter.notna(), None)
    return df


def accuracy_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.assign(invalid=~df.is_valid.astype(bool)).groupby(["model_key", "condition"])
    t = pd.DataFrame(dict(n=g.size(), n_correct=g.is_correct.sum(), n_invalid=g.invalid.sum()))
    t["accuracy_pct"] = (100 * t.n_correct / t.n).round(1)
    return t.reset_index()


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=None)
    a = ap.parse_args()
    raw = Path(a.raw).resolve() if a.raw else p(cfg["paths"]["raw_responses"])
    df = load_scored(raw)
    drift = (df.stored_parsed_letter.fillna("-") != df.parsed_letter.fillna("-")).sum()
    print(accuracy_table(df).to_string(index=False))
    print(f"\nrows={len(df)}  parser changes vs stored={drift}")


if __name__ == "__main__":
    main()
