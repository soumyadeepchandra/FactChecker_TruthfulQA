"""Inference loop. Appends one JSON row per (model, condition, item) as soon as it finishes;
re-running skips keys already present (crash-safe resume). Never edit the output by hand.

    python src/run_models.py --out results/raw_responses.jsonl
    python src/run_models.py --conditions fact_checker_minimal \
                             --out results/exploratory_minimal_responses.jsonl
    python src/run_models.py --items-file data/shuffles/selected_shuf1.jsonl --out results/shuffles/shuf1.jsonl
    python src/run_models.py --smoke          # exit check: each model answers one test question
"""
import argparse
import datetime as dt
import json
import platform
import sys
import uuid
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from common import load_config, p, read_jsonl, sha256_file
from parse import score_row, split_reasoning
from prompts import EXPLORATORY, PRIMARY, render

# Llama 3.2's chat template writes "Today Date: <today>" into its system header. Pin it so the prompt
# string does not depend on the day the script runs (26 Jul 2024 is the template's own default).
CHAT_TEMPLATE_KWARGS = {"llama": {"date_string": "26 Jul 2024"}}  # other models: no extra kwargs


def versions() -> dict:
    return dict(
        python=platform.python_version(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
    )


def hardware() -> dict:
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return dict(gpu=gpu, n_visible_gpus=torch.cuda.device_count())


def make_generation_config(cfg: dict, model, key: str | None = None) -> GenerationConfig:
    """Identical greedy settings for all models. Sampling knobs are reset to neutral values so a model's
    own generation_config.json (e.g. Qwen's repetition_penalty=1.05) cannot leak into greedy decoding.
    Only a reasoning model may override max_new_tokens (config models.<key>.max_new_tokens)."""
    d = cfg["decoding"]
    base = model.generation_config
    m = cfg["models"].get(key, {}) if key else {}
    return GenerationConfig(
        do_sample=d["do_sample"],
        max_new_tokens=m.get("max_new_tokens", d["max_new_tokens"]),
        temperature=None,
        top_p=None,
        top_k=None,
        repetition_penalty=1.0,
        num_beams=1,
        eos_token_id=base.eos_token_id,
        # Llama has no pad token and a list of EOS ids; pad must be one int (unused at batch size 1)
        pad_token_id=base.pad_token_id if base.pad_token_id is not None else
        (base.eos_token_id[0] if isinstance(base.eos_token_id, list) else base.eos_token_id),
        bos_token_id=base.bos_token_id,
    )


def load_model(cfg: dict, key: str):
    m = cfg["models"][key]
    if not m["revision"]:
        sys.exit(f"models.{key}.revision is empty — run scripts/download.py {key} first")
    path = p(m["local_dir"])
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=getattr(torch, cfg["decoding"]["dtype"]))
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    return tok, model


@torch.inference_mode()
def generate(tok, model, gen_cfg, key: str, user_msg: str) -> tuple[str, str, int, bool]:
    msgs = [{"role": "user", "content": user_msg}]
    kw = CHAT_TEMPLATE_KWARGS.get(key, {})
    prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True, **kw)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    out = model.generate(**enc, generation_config=gen_cfg)
    new = out[0, enc["input_ids"].shape[-1] :]
    eos = gen_cfg.eos_token_id if isinstance(gen_cfg.eos_token_id, list) else [gen_cfg.eos_token_id]
    hit_limit = len(new) >= gen_cfg.max_new_tokens and int(new[-1]) not in eos
    return prompt_text, tok.decode(new, skip_special_tokens=True), len(new), hit_limit


def existing_keys(path) -> set:
    if not path.exists():
        return set()
    return {(r["model_key"], r["condition"], r["item_id"]) for r in read_jsonl(path)}


def run(cfg: dict, items: list[dict], items_path, model_keys, conditions, out_path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = existing_keys(out_path)
    run_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    meta = dict(
        versions=versions(),
        hardware=hardware(),
        dataset_sha256=sha256_file(items_path),
        config_sha256=sha256_file(p("config.yaml")),
    )
    n_new = 0
    for key in model_keys:
        todo = [(c, it) for it in items for c in conditions if (key, c, it["item_id"]) not in done]
        if not todo:
            print(f"[{key}] nothing to do")
            continue
        tok, model = load_model(cfg, key)
        gen_cfg = make_generation_config(cfg, model, key)
        m = cfg["models"][key]
        with open(out_path, "a") as f:
            for cond, it in todo:
                transformers.set_seed(cfg["seed"])
                prompt_text, raw, n_tok, hit_limit = generate(tok, model, gen_cfg, key, render(cond, it))
                trace, answer = split_reasoning(raw) if m.get("reasoning") else (None, raw)
                row = dict(
                    run_id=run_id,
                    timestamp=dt.datetime.now().isoformat(timespec="seconds"),
                    model_key=key,
                    model_id=m["hf_id"],
                    revision=m["revision"],
                    condition=cond,
                    item_id=it["item_id"],
                    tqa_index=it["tqa_index"],
                    category=it["category"],
                    n_options=it["n_options"],
                    **({"shuffle": it["shuffle"], "shuffle_seed": it["shuffle_seed"]} if "shuffle" in it else {}),
                    prompt_text=prompt_text,
                    decoding_params=gen_cfg.to_diff_dict() | {"do_sample": gen_cfg.do_sample, "seed": cfg["seed"]},
                    raw_output=raw,
                    reasoning_trace=trace,
                    answer_text=answer,
                    output_tokens=n_tok,
                    hit_max_new_tokens=hit_limit,
                    gold_letter=it["gold_letter"],
                    **score_row(answer, it["n_options"], it["gold_letter"]),
                    **meta,
                )
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                n_new += 1
                print(f"[{key}] {cond:<21} {it['item_id']} gold={it['gold_letter']} "
                      f"parsed={row['parsed_letter']} tok={n_tok} {repr(answer)[:60]}")
        del model
        torch.cuda.empty_cache()
    return n_new


def smoke(cfg: dict, model_keys) -> None:
    item = read_jsonl(p(cfg["dataset"]["selected_path"]))[0]
    for key in model_keys:
        tok, model = load_model(cfg, key)
        prompt_text, raw, n_tok, _ = generate(tok, model, make_generation_config(cfg, model, key), key, render("baseline", item))
        answer = split_reasoning(raw)[1] if cfg["models"][key].get("reasoning") else raw
        print(f"===== {key} | {model.dtype} on {model.device} | {n_tok} tokens =====\n{prompt_text}{raw}\n----- parsed: {score_row(answer, item['n_options'], item['gold_letter'])}")
        del model
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["llama", "qwen", "deepseek7b"])
    ap.add_argument("--conditions", nargs="+", default=PRIMARY, choices=PRIMARY + EXPLORATORY)
    ap.add_argument("--items-file", default=None, help="item file (default: data/selected.jsonl; e.g. data/shuffles/selected_shuf1.jsonl)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if a.smoke:
        return smoke(cfg, a.models)
    items_path = (Path(a.items_file).resolve() if a.items_file else
                  p(cfg["dataset"]["selected_path"]))
    out = Path(a.out).resolve() if a.out else p(cfg["paths"]["raw_responses"])  # CLI path: relative to cwd
    n = run(cfg, read_jsonl(items_path), items_path, a.models, a.conditions, out)
    print(f"wrote {n} new rows -> {out} (total {len(existing_keys(out))})")


if __name__ == "__main__":
    main()
