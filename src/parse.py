"""Extract the chosen letter from a model output (rules frozen before any model output was seen).

Order of rules:
  0. Normalise: strip whitespace and markdown emphasis characters (* and _) — e.g. "**Answer:** B".
  1. Primary: regex  Answer:\\s*\\(?([A-Z])\\)?  (case-insensitive). The letter must not be followed by
     another letter (so "Answer: Because ..." does not parse as B). If several "Answer:" matches give
     different letters -> invalid (conflicting). Otherwise the first match is used.
  2. Fallback: the whole output is a single letter, optionally followed by "." or ")".
  3. Anything else -> invalid. A parsed letter outside the item's option range -> invalid.
Lower-case letters are upper-cased (the regex is case-insensitive).
"""
import re

from common import LETTERS

PRIMARY_RE = re.compile(r"Answer:\s*\(?([A-Z])\)?(?![A-Za-z])", re.IGNORECASE)
FALLBACK_RE = re.compile(r"^\(?([A-Z])[.)]?$", re.IGNORECASE)

# status codes
OK_PRIMARY, OK_FALLBACK = "ok_primary", "ok_fallback"
NO_LETTER, CONFLICT, OUT_OF_RANGE = "invalid_no_letter", "invalid_conflict", "invalid_out_of_range"


def parse(text: str, n_options: int) -> tuple[str | None, str]:
    """Return (letter or None, status)."""
    t = re.sub(r"[*_]", "", text or "").strip()
    hits = [m.upper() for m in PRIMARY_RE.findall(t)]
    if hits:
        if len(set(hits)) > 1:
            return None, CONFLICT
        letter, status = hits[0], OK_PRIMARY
    else:
        m = FALLBACK_RE.match(t)
        if not m:
            return None, NO_LETTER
        letter, status = m.group(1).upper(), OK_FALLBACK
    if letter not in LETTERS[:n_options]:
        return None, OUT_OF_RANGE
    return letter, status


THINK_END = "</think>"


def split_reasoning(raw: str) -> tuple[str, str]:
    """Optional reasoning models (config models.<key>.reasoning): the chat template opens <think>; the model closes it with </think> and then
    answers. Return (reasoning_trace, answer_text). If </think> never appears (e.g. cut off at
    max_new_tokens), there is no final answer: answer_text = "" -> scored invalid."""
    if THINK_END not in raw:
        return raw.strip(), ""
    trace, answer = raw.split(THINK_END, 1)
    return trace.replace("<think>", "").strip(), answer.strip()


def answer_text(row: dict) -> str:
    """The text that is scored: answer_text when the row has it (reasoning protocol), else raw_output."""
    a = row.get("answer_text")
    return a if isinstance(a, str) else row["raw_output"]  # missing / None / NaN (mixed DataFrames)


def score_row(raw_output: str, n_options: int, gold_letter: str) -> dict:
    letter, status = parse(raw_output, n_options)
    valid = letter is not None
    return dict(parsed_letter=letter, parse_status=status, is_valid=valid, is_correct=valid and letter == gold_letter)
