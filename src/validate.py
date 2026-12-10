"""Validate a re-run against the shipped results, row by row.

    python src/validate.py --new results/rerun/responses.jsonl
    python src/validate.py --new results/rerun/shuf1.jsonl --ref results/shuffles/shuf1_standard.jsonl

Rows are matched on (model, condition, item). For every shipped row the re-run must contain the same row with the
same rendered prompt, the same raw model output, the same parsed letter and the same correctness. Run metadata
(timestamps, run ids, host, library versions) is ignored. Prints accuracy per model x condition for both files and
exits with status 1 if anything differs.
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

from common import p, read_jsonl

REF = ["results/raw_responses.jsonl", "results/exploratory_minimal_responses.jsonl"]
FIELDS = ["prompt_text", "raw_output", "parsed_letter", "is_correct"]


def index(paths) -> dict:
    return {(r["model_key"], r["condition"], r["item_id"]): r for path in paths for r in read_jsonl(path)}


def accuracy(rows: dict) -> dict:
    acc = defaultdict(lambda: [0, 0])
    for (m, c, _), r in rows.items():
        acc[(m, c)][0] += bool(r["is_correct"])
        acc[(m, c)][1] += 1
    return acc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", nargs="+", required=True, help="re-run response file(s)")
    ap.add_argument("--ref", nargs="+", default=REF, help="shipped response file(s) to compare against")
    a = ap.parse_args()
    ref = index(p(x) if not Path(x).is_absolute() and not Path(x).exists() else Path(x) for x in a.ref)
    new = index(Path(x) for x in a.new)
    keys = [k for k in ref if (k[0], k[1]) in {(m, c) for m, c, _ in new}]  # only model x condition pairs re-run
    missing = [k for k in keys if k not in new]
    diff = defaultdict(int)
    for k in keys:
        if k in new:
            for f in FIELDS:
                diff[f] += ref[k].get(f) != new[k].get(f)
    ra, na = accuracy({k: ref[k] for k in keys}), accuracy({k: new[k] for k in keys if k in new})
    print(f"{'model':<12}{'condition':<22}{'shipped':>16}{'re-run':>16}")
    for mc in sorted(ra):
        (rc, rn), (nc, nn) = ra[mc], na.get(mc, (0, 0))
        print(f"{mc[0]:<12}{mc[1]:<22}{f'{rc}/{rn} {100*rc/rn:.1f}%':>16}{f'{nc}/{nn} {100*nc/max(nn,1):.1f}%':>16}")
    print(f"\ncompared rows: {len(keys) - len(missing)}   missing in re-run: {len(missing)}")
    for f in FIELDS:
        print(f"  rows with a different {f:<14}: {diff[f]}")
    ok = not missing and not any(diff.values())
    print("\nRESULT:", "PASS - the re-run reproduces every compared row exactly" if ok else "DIFFERENCES FOUND")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
