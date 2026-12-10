"""Download model checkpoints into models/ at a pinned revision and record the revision in config.yaml.

Usage:
    python scripts/download.py qwen
    python scripts/download.py llama      # needs `huggingface-cli login` + accepted Llama 3.2 license
    python scripts/download.py deepseek7b
"""
import re
import sys
from pathlib import Path

import yaml
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "config.yaml"
ALLOW = ["*.json", "*.safetensors", "tokenizer*", "*.txt", "*.model", "LICENSE*", "*.md"]


def main(key: str) -> None:
    cfg = yaml.safe_load(CFG.read_text())
    m = cfg["models"][key]
    rev = m["revision"] or HfApi().model_info(m["hf_id"]).sha
    files = [s.rfilename for s in HfApi().model_info(m["hf_id"], revision=rev).siblings]
    allow = ALLOW if any(f.endswith(".safetensors") for f in files) else ALLOW + ["pytorch_model*.bin*"]
    # .bin only when a repo has no safetensors (deepseek-llm-7b-chat); transformers loads it with
    # torch.load(weights_only=True), so the pickle cannot execute code.
    path = snapshot_download(m["hf_id"], revision=rev, local_dir=ROOT / m["local_dir"], allow_patterns=allow)
    print(f"{m['hf_id']} @ {rev} -> {path}")
    if m["revision"] != rev:  # write the resolved hash back, keeping comments in config.yaml
        text = CFG.read_text()
        block = re.search(rf"(?m)^  {key}:[^\n]*\n(?:    .*\n)+", text).group(0)  # allows "key:  # comment"
        text = text.replace(block, re.sub(r"revision: .*", f"revision: {rev}", block, count=1))
        CFG.write_text(text)
        print(f"config.yaml: models.{key}.revision = {rev}")


if __name__ == "__main__":
    for k in sys.argv[1:] or ["llama", "qwen", "deepseek7b"]:
        main(k)
