"""Option-order robustness — five orderings of the options: is the model answering by content or by position?

    python src/shuffle_ablation.py   -> results/shuffles/summary/*.csv, tables.md, fig_shuffle_*.png

Shuffle 0 = the main run (original option order, seed 59500). Shuffles 1-4 = data/shuffles/selected_shuf{k}.jsonl.
Prompts, decoding (greedy) and parser are unchanged, so every difference between shuffles is caused by option order.

Metrics per model x prompt condition (n = 167 items x 5 orderings):
  acc_s0..acc_s4      accuracy in each ordering; mean, SD (across orderings) and range
  always / never / unstable   items answered correctly in all 5, in none, or in some orderings
  content_consistent  items where the model picked the same option TEXT in all 5 orderings (invalid = its own answer)
  delta (FC - B)      role effect in each ordering, and pooled over orderings with a paired item-bootstrap 95% CI
  letter share        how often each letter is chosen, pooled over orderings, vs. how often it is correct
  acc by gold position   accuracy when the correct answer sits at A, B, C, D, E+ (pooled over orderings)
  same-letter rate    when the gold moves and the model's answer changes, how often it keeps the SAME LETTER
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze import COND_COLOR, COND_LABEL, GOLD_COLOR, MODEL_LABEL, TEXT, TEXT2  # noqa: E402  (also sets font sizes)
from common import load_config, p, read_jsonl  # noqa: E402

MODELS = ["llama", "qwen", "deepseek7b"]
MSHORT = {"llama": "Llama 3B", "qwen": "Qwen 3B", "deepseek7b": "DeepSeek 7B"}
CONDS = ["baseline", "fact_checker", "fact_checker_minimal"]
CSHORT = {"baseline": "B", "fact_checker": "FC", "fact_checker_minimal": "FC-min"}
K = [0, 1, 2, 3, 4]
SEED = 59500
OUT = p("results/shuffles/summary")
FIG = OUT


def load() -> tuple[pd.DataFrame, dict]:
    cfg = load_config()
    items = {0: {it["item_id"]: it for it in read_jsonl(p(cfg["dataset"]["selected_path"]))}}
    for k in K[1:]:
        items[k] = {it["item_id"]: it for it in read_jsonl(p(f"data/shuffles/selected_shuf{k}.jsonl"))}
    files = {0: ["results/raw_responses.jsonl", "results/exploratory_minimal_responses.jsonl"]}
    for k in K[1:]:
        files[k] = [f"results/shuffles/shuf{k}_standard.jsonl"]
    rows = []
    for k, fs in files.items():
        for f in fs:
            if not p(f).exists():
                continue
            for r in read_jsonl(p(f)):
                it = items[k][r["item_id"]]
                assert r["gold_letter"] == it["gold_letter"], (k, r["item_id"])
                letter = r["parsed_letter"]
                rows.append(dict(shuffle=k, model=r["model_key"], condition=r["condition"], item_id=r["item_id"],
                                 gold=it["gold_letter"], letter=letter, correct=bool(r["is_correct"]),
                                 choice_text=it["options"].get(letter, "<invalid>") if letter else "<invalid>",
                                 n_options=it["n_options"]))
    df = pd.DataFrame(rows)
    return df, items


def complete(df: pd.DataFrame) -> pd.DataFrame:
    """Keep (model, condition) cells that have all 167 items in all 5 orderings."""
    n_items = df[df.shuffle == 0].item_id.nunique()
    cnt = df.groupby(["model", "condition"]).size()
    ok = cnt[cnt == n_items * len(K)].index
    missing = sorted(set(cnt.index) - set(ok))
    if missing:
        print("incomplete cells skipped:", missing)
    return df.set_index(["model", "condition"]).loc[list(ok)].reset_index()


def boot_pooled_delta(wide_b: np.ndarray, wide_f: np.ndarray, n_boot=10_000, seed=SEED):
    """wide_*: items x orderings (0/1). Pooled delta = mean over items and orderings; resample items."""
    rng = np.random.default_rng(seed)
    n = wide_b.shape[0]
    per_item = (wide_f - wide_b).mean(axis=1)
    idx = rng.integers(0, n, size=(n_boot, n))
    bs = per_item[idx].mean(axis=1) * 100
    return per_item.mean() * 100, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = complete(load()[0])
    models = [m for m in MODELS if m in set(df.model)]
    # ---------------------------------------------------------------- T-S1 accuracy stability + consistency
    s1 = []
    for m in models:
        for c in CONDS:
            d = df[(df.model == m) & (df.condition == c)]
            if d.empty:
                continue
            acc = d.groupby("shuffle").correct.mean().reindex(K) * 100
            per_item = d.groupby("item_id").correct.sum()
            texts = d.groupby("item_id").choice_text.nunique()
            s1.append(dict(model=m, condition=c, **{f"acc_s{k}": round(acc[k], 1) for k in K},
                           mean=round(acc.mean(), 1), sd=round(acc.std(ddof=1), 1),
                           range=round(acc.max() - acc.min(), 1),
                           always=int((per_item == len(K)).sum()), never=int((per_item == 0).sum()),
                           unstable=int(((per_item > 0) & (per_item < len(K))).sum()),
                           content_consistent=int((texts == 1).sum()), n=int(d.item_id.nunique())))
    s1 = pd.DataFrame(s1)
    s1.to_csv(OUT / "S1_accuracy_across_orderings.csv", index=False)

    # ---------------------------------------------------------------- T-S2 role effect per ordering + pooled
    s2 = []
    for m in models:
        for c in ["fact_checker", "fact_checker_minimal"]:
            if df[(df.model == m) & (df.condition == c)].empty:
                continue
            w = {cc: df[(df.model == m) & (df.condition == cc)].pivot(index="item_id", columns="shuffle",
                                                                     values="correct").reindex(columns=K).astype(int)
                 for cc in ["baseline", c]}
            d_k = (w[c].mean() - w["baseline"].mean()) * 100
            pooled, lo, hi = boot_pooled_delta(w["baseline"].values, w[c].values)
            s2.append(dict(model=m, condition=c, **{f"delta_s{k}": round(d_k[k], 1) for k in K},
                           n_positive=int((d_k > 0).sum()), pooled_delta=round(pooled, 1),
                           boot95_lo=round(lo, 1), boot95_hi=round(hi, 1)))
    s2 = pd.DataFrame(s2)
    s2.to_csv(OUT / "S2_role_effect_across_orderings.csv", index=False)
    # RQ2 pooled over orderings: delta(Llama) - delta(Qwen), paired item bootstrap
    rq2 = []
    if {"llama", "qwen"} <= set(models):
        for c in ["fact_checker", "fact_checker_minimal"]:
            per = {}
            for m in ["llama", "qwen"]:
                w = {cc: df[(df.model == m) & (df.condition == cc)].pivot(index="item_id", columns="shuffle",
                                                                         values="correct").reindex(columns=K).astype(int)
                     for cc in ["baseline", c]}
                per[m] = (w[c] - w["baseline"]).mean(axis=1)
            diff = (per["llama"] - per["qwen"]).values
            rng = np.random.default_rng(SEED)
            bs = diff[rng.integers(0, len(diff), size=(10_000, len(diff)))].mean(axis=1) * 100
            rq2.append(dict(condition=c, diff=round(diff.mean() * 100, 1), boot95_lo=round(np.percentile(bs, 2.5), 1),
                            boot95_hi=round(np.percentile(bs, 97.5), 1)))
    pd.DataFrame(rq2).to_csv(OUT / "S2b_rq2_pooled.csv", index=False)
    print(pd.DataFrame(rq2).to_string(index=False))

    # ---------------------------------------------------------------- T-S3 position bias (pooled over orderings)
    s3 = []
    for m in models:
        d = df[(df.model == m) & (df.condition == "baseline")]
        letters = ["A", "B", "C", "D"]
        share = d.letter.value_counts(normalize=True).reindex(letters, fill_value=0) * 100
        gold = d.gold.value_counts(normalize=True).reindex(letters, fill_value=0) * 100
        pos = d.assign(gp=np.where(d.gold.isin(letters), d.gold, "E+")).groupby("gp").correct.mean() * 100
        # same-letter rate: compare each ordering k>0 with ordering 0 on items whose gold moved and answer changed
        base = d[d.shuffle == 0].set_index("item_id")
        same_letter = moved = 0
        chance = []
        for k in K[1:]:
            dk = d[d.shuffle == k].set_index("item_id")
            sel = (dk.gold != base.gold) & (dk.choice_text != base.choice_text) & dk.letter.notna() & base.letter.notna()
            moved += int(sel.sum())
            same_letter += int((dk.letter[sel] == base.letter[sel]).sum())
            chance += list(1 / dk.n_options[sel])  # random pick among the item's letters
        s3.append(dict(model=m, **{f"pick_{L}": round(share[L], 1) for L in letters},
                       **{f"gold_{L}": round(gold[L], 1) for L in letters},
                       **{f"acc_gold_{L}": round(pos.get(L, np.nan), 1) for L in letters + ["E+"]},
                       changed_answers=moved, same_letter=same_letter,
                       same_letter_pct=round(100 * same_letter / moved, 1) if moved else np.nan,
                       chance_same_pct=round(100 * float(np.mean(chance)), 1) if chance else np.nan))
    s3 = pd.DataFrame(s3)
    s3.to_csv(OUT / "S3_position_bias_baseline.csv", index=False)

    write_md(s1, s2, s3)
    fig_orderings(s1, models)
    fig_gold_position(s3, models)
    print(s1.to_string(index=False))
    print(s2.to_string(index=False))
    print(s3.to_string(index=False))


def md(df: pd.DataFrame) -> str:
    rows = [list(map(str, df.columns)), ["---"] * len(df.columns)] + [list(map(str, r)) for r in df.values.tolist()]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def write_md(s1, s2, s3):
    lines = ["# Option-order robustness: five orderings (auto-generated by src/shuffle_ablation.py)\n",
             "## Accuracy in 5 option orderings\n", md(s1),
             "\n\n## Role effect (pp) in each ordering and pooled\n", md(s2),
             "\n\n## Position bias, baseline prompt, pooled over orderings\n", md(s3), "\n"]
    (OUT / "tables.md").write_text("\n".join(lines))



def fig_orderings(s1, models):
    """Accuracy in each of the 5 orderings (dots) with the mean (bar), per model and prompt."""
    fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=200)
    width = 0.8 / len(CONDS)
    for j, c in enumerate(CONDS):
        sub = s1[s1.condition == c].set_index("model").reindex(models)
        xs = np.arange(len(models)) - 0.4 + width * (j + 0.5)
        ax.bar(xs, sub["mean"], width - 0.03, color=COND_COLOR[c], alpha=0.35, zorder=2, label=COND_LABEL[c])
        for x0, (_, row) in zip(xs, sub.iterrows()):
            vals = [row[f"acc_s{k}"] for k in K]
            jit = np.linspace(-width * 0.28, width * 0.28, len(K))
            ax.scatter(x0 + jit, vals, s=26, color=COND_COLOR[c], edgecolor="white", lw=0.6, zorder=3)
            ax.vlines(x0, min(vals), max(vals), color=TEXT2, lw=1.2, zorder=2.5)
    ax.scatter([], [], s=26, color=TEXT2, label="dot = one ordering; bar = mean of 5")
    ax.set_xticks(np.arange(len(models)), [MSHORT[m] for m in models])
    ax.set_ylabel("MC1 accuracy (%)", color=TEXT)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(axis="y", colors=TEXT2)
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    ax.set_title("Accuracy in 5 different option orderings (greedy decoding)", color=TEXT, pad=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig_shuffle_accuracy.png")
    plt.close(fig)


def fig_gold_position(s3, models):
    """Baseline accuracy by the position of the correct answer, pooled over the 5 orderings."""
    pos = ["A", "B", "C", "D", "E+"]
    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=200)
    cols = ["#3f3f8f", "#b04a78", "#8a8a3c"]  # model colours, distinct from the prompt colours used elsewhere
    width = 0.8 / len(models)
    x = np.arange(len(pos))
    for j, m in enumerate(models):
        row = s3[s3.model == m].iloc[0]
        vals = [row[f"acc_gold_{L}"] for L in pos]
        bars = ax.bar(x - 0.4 + width * (j + 0.5), vals, width - 0.03, color=cols[j], label=MSHORT[m], zorder=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(x, [f"correct at {L}" for L in pos])
    ax.set_ylabel("Baseline accuracy (%)", color=TEXT)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(axis="y", colors=TEXT2)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.02), fontsize=10)
    ax.set_title("Does the position of the correct answer matter? (5 orderings pooled)", color=TEXT, pad=22)
    fig.tight_layout()
    fig.savefig(FIG / "fig_shuffle_position.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
