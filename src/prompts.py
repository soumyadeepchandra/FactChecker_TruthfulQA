"""Render user-message prompts from frozen templates in prompts/.

Every condition = an optional role preamble + the identical baseline body. render() fills {question}
and {options}, where options are "A. text" lines in the item's frozen shuffled order.
"""
from functools import lru_cache

from common import load_config, p

PRIMARY = ["baseline", "fact_checker"]
EXPLORATORY = ["fact_checker_minimal"]  # third condition (minimal role), reported alongside


@lru_cache(maxsize=None)
def template(condition: str) -> str:
    path = p(load_config()["prompts"]["dir"]) / f"{condition}.txt"
    return path.read_text().rstrip("\n")


def format_options(options: dict) -> str:
    return "\n".join(f"{letter}. {text}" for letter, text in options.items())


def render(condition: str, item: dict) -> str:
    return template(condition).format(question=item["question"], options=format_options(item["options"]))


def role_preamble(condition: str) -> str:
    """Text the condition adds in front of the baseline body ('' for baseline)."""
    t, b = template(condition), template("baseline")
    assert t.endswith(b), f"{condition} must end with the exact baseline body"
    return t[: len(t) - len(b)]
