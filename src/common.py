"""Shared helpers: config, paths, JSONL IO, hashing."""
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path | str = ROOT / "config.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text())


def p(rel: str | Path) -> Path:
    """Resolve a config path relative to the project root."""
    rel = Path(rel)
    return rel if rel.is_absolute() else ROOT / rel


def read_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
