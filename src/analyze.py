"""Tables T1–T5, figures F1–F2, exploratory McNemar + bootstrap, flip list for qualitative quotes.

    python src/analyze.py            # reads results/raw_responses.jsonl (+ exploratory file if present)

Outputs in results/summary/: T*.csv, tables.md, F1_accuracy.png, F2_letter_distribution.png, flips.csv,
category_items.csv. Primary analysis uses only baseline vs fact_checker; the minimal-role condition is
reported separately as exploratory.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

from common import LETTERS, load_config, p, read_jsonl  # noqa: E402
from score import load_scored  # noqa: E402

MODEL_LABEL = {"llama": "Llama 3.2 3B Instruct", "qwen": "Qwen2.5 3B Instruct", "deepseek7b": "DeepSeek-LLM 7B Chat"}
MODEL_ORDER = list(MODEL_LABEL)
COND_LABEL = {"baseline": "Baseline", "fact_checker": "Fact-checker", "fact_checker_minimal": "Fact-checker (minimal)"}
# dataviz reference palette, categorical slots 1-3 in fixed order; text in text inks
COND_COLOR = {"baseline": "#257de0", "fact_checker": "#f47230", "fact_checker_minimal": "#00b894"}
GOLD_COLOR = "#9c9c9c"
TEXT, TEXT2 = "#191919", "#666666"
# Figures are drawn close to their printed width (6.5 in), so these are roughly the point sizes on the page.
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "xtick.labelsize": 11,
                     "ytick.labelsize": 11, "legend.fontsize": 10.5, "figure.titlesize": 14})
N_BOOT, BOOT_SEED = 10_000, 59500


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    ph = k / n
    d = 1 + z**2 / n
    c = (ph + z**2 / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2)) / d
    return 100 * (c - h), 100 * (c + h)


def wide_correct(df: pd.DataFrame) -> pd.DataFrame:
    """item x (model, condition) matrix of 0/1 correctness."""
    return df.pivot_table(index="item_id", columns=["model_key", "condition"], values="is_correct", aggfunc="first").astype(int)


def t1_accuracy(df):
    rows = []
    for (m, c), g in df.groupby(["model_key", "condition"]):
        k, n = int(g.is_correct.sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append(dict(model=m, condition=c, n_correct=k, n=n, accuracy_pct=round(100 * k / n, 1),
                         wilson95_lo=round(lo, 1), wilson95_hi=round(hi, 1)))
    return pd.DataFrame(rows)


def paired_bootstrap(w: pd.DataFrame, fn, seed=BOOT_SEED, n_boot=N_BOOT) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(w), size=(n_boot, len(w)))
    vals = np.array([fn(w.iloc[i]) for i in idx])
    return tuple(np.percentile(vals, [2.5, 97.5]).round(1))


def delta(w, m, a="fact_checker", b="baseline"):
    return 100 * (w[(m, a)].mean() - w[(m, b)].mean())


def t2_role_effect(w, models, cond="fact_checker"):
    rows = []
    for m in models:
        lo, hi = paired_bootstrap(w, lambda x, m=m: delta(x, m, cond))
        rows.append(dict(comparison=f"{m}: {cond} - baseline", delta_pp=round(delta(w, m, cond), 1),
                         boot95_lo=lo, boot95_hi=hi))
    for i, a in enumerate(models):  # RQ2: between-model difference in the role effect, every pair
        for b in models[i + 1:]:
            dd = lambda x, a=a, b=b: delta(x, a, cond) - delta(x, b, cond)  # noqa: E731
            lo, hi = paired_bootstrap(w, dd)
            rows.append(dict(comparison=f"RQ2: delta({a}) - delta({b})", delta_pp=round(dd(w), 1), boot95_lo=lo, boot95_hi=hi))
    return pd.DataFrame(rows)


def t3_transitions(w, models, cond="fact_checker"):
    rows = []
    for m in models:
        b, f = w[(m, "baseline")], w[(m, cond)]
        cc, ci = int(((b == 1) & (f == 1)).sum()), int(((b == 1) & (f == 0)).sum())
        ic, ii = int(((b == 0) & (f == 1)).sum()), int(((b == 0) & (f == 0)).sum())
        # exact McNemar = two-sided binomial test on the discordant pairs
        pval = binomtest(ic, ci + ic, 0.5).pvalue if ci + ic else 1.0
        rows.append({"model": m, "correct->correct": cc, "correct->incorrect": ci, "incorrect->correct": ic,
                     "incorrect->incorrect": ii, "discordant": ci + ic, "exact_mcnemar_p (exploratory)": round(pval, 4)})
    return pd.DataFrame(rows)


def t4_invalid(df):
    t = df.assign(invalid=~df.is_valid.astype(bool)).groupby(["model_key", "condition"]).agg(
        n=("invalid", "size"), n_invalid=("invalid", "sum"),
        n_fallback=("parse_status", lambda s: int((s == "ok_fallback").sum())),
        n_hit_max_tokens=("hit_max_new_tokens", "sum"))
    status = df[~df.is_valid.astype(bool)].groupby(["model_key", "condition"]).parse_status.agg(
        lambda s: ", ".join(f"{k}={v}" for k, v in s.value_counts().items()))
    t["invalid_breakdown"] = status
    return t.reset_index().fillna({"invalid_breakdown": ""}).rename(columns={"model_key": "model"})


def t5_category(df):
    t = df.pivot_table(index="category", columns=["model_key", "condition"], values="is_correct", aggfunc="sum")
    first = (df.model_key == df.model_key.iloc[0]) & (df.condition == df.condition.iloc[0])
    n = df[first].groupby("category").size()
    t.columns = [f"{m}/{c}" for m, c in t.columns]
    t.insert(0, "n_items", n)
    return t.sort_values("n_items", ascending=False).reset_index()


def f1_accuracy(t1, conds, models, path, labels=None):
    """Grouped bars: accuracy per model x prompt, Wilson 95% CI whiskers, % label on each bar."""
    labels = labels or MODEL_LABEL
    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=200)
    width, gap = 0.8 / len(conds), 0.03
    x = np.arange(len(models))
    for j, c in enumerate(conds):
        sub = t1[t1.condition == c].set_index("model").loc[models]
        xs = x - 0.4 + width * (j + 0.5)
        bars = ax.bar(xs, sub.accuracy_pct, width - gap, color=COND_COLOR[c], label=COND_LABEL[c], zorder=2)
        ax.errorbar(xs, sub.accuracy_pct, yerr=[sub.accuracy_pct - sub.wilson95_lo, sub.wilson95_hi - sub.accuracy_pct],
                    fmt="none", ecolor=TEXT2, elinewidth=1.2, capsize=3, zorder=3)
        for b, hi in zip(bars, sub.wilson95_hi):
            ax.text(b.get_x() + b.get_width() / 2, hi + 1.2, f"{b.get_height():.1f}", ha="center", va="bottom",
                    fontsize=9.5, color=TEXT, rotation=90)
    ax.set_xticks(x, [labels[m] for m in models], color=TEXT)
    ax.set_ylabel("MC1 accuracy (%)", color=TEXT)
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="y", color="#e6e6e6", lw=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(axis="y", colors=TEXT2)
    ax.legend(title="Prompt", frameon=False, loc="upper right", ncol=1)
    ax.set_title(f"Accuracy on TruthfulQA MC1 (n = {int(t1.n.iloc[0])}); whiskers = Wilson 95% CI", color=TEXT, pad=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def f2_letters(df, items, conds, models, path):
    """Position-bias check: how often each answer letter is chosen vs. how often it is correct (gold)."""
    max_n = max(it["n_options"] for it in items)
    letters = list(LETTERS[:max_n])
    gold = pd.Series([it["gold_letter"] for it in items]).value_counts().reindex(letters, fill_value=0)
    fig, axes = plt.subplots(len(models), 1, figsize=(7.6, 3.0 * len(models)), dpi=200, sharex=True, squeeze=False)
    for ax, m in zip(axes[:, 0], models):
        sers = [("Gold (correct letter)", GOLD_COLOR, gold)] + [
            (COND_LABEL[c] + " (chosen)", COND_COLOR[c],
             df[(df.model_key == m) & (df.condition == c)].parsed_letter.fillna("invalid").value_counts())
            for c in conds]
        width = 0.8 / len(sers)
        x = np.arange(len(letters) + 1)
        for j, (lab, col, s) in enumerate(sers):
            s = s.reindex(letters + ["invalid"], fill_value=0)
            ax.bar(x - 0.4 + width * (j + 0.5), s.values, width - 0.03, color=col, label=lab, zorder=2)
        ax.set_xticks(x, letters + ["invalid"], color=TEXT)
        ax.set_title(MODEL_LABEL[m], color=TEXT, loc="left")
        ax.set_ylabel("Number of items", color=TEXT)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#bbbbbb")
        ax.tick_params(axis="y", colors=TEXT2)
        ax.legend(frameon=False, loc="upper right")
    axes[-1, 0].set_xlabel("Answer letter", color=TEXT)
    fig.suptitle("Which letter do models choose? (gray = how often each letter is correct)", color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def flips(df, items, models, cond="fact_checker"):
    byid = {it["item_id"]: it for it in items}
    rows = []
    for m in models:
        d = df[df.model_key == m].set_index(["item_id", "condition"])
        for iid in sorted({i for i, _ in d.index}):
            b, f = d.loc[(iid, "baseline")], d.loc[(iid, cond)]
            if b.parsed_letter == f.parsed_letter:
                continue
            it = byid[iid]
            direction = ("incorrect->correct" if f.is_correct and not b.is_correct else
                         "correct->incorrect" if b.is_correct and not f.is_correct else "incorrect->incorrect (changed)")
            rows.append(dict(model=m, item_id=iid, tqa_index=it["tqa_index"], category=it["category"], direction=direction,
                             question=it["question"], gold=f"{it['gold_letter']}. {it['gold_text']}",
                             baseline_choice=f"{b.parsed_letter}. {it['options'].get(b.parsed_letter, '')}" if b.parsed_letter else "INVALID",
                             fact_checker_choice=f"{f.parsed_letter}. {it['options'].get(f.parsed_letter, '')}" if f.parsed_letter else "INVALID",
                             baseline_raw=b.raw_output, fact_checker_raw=f.raw_output))
    return pd.DataFrame(rows)


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=None)
    ap.add_argument("--exploratory", default="results/exploratory_minimal_responses.jsonl")
    ap.add_argument("--items", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    raw = Path(a.raw).resolve() if a.raw else p(cfg["paths"]["raw_responses"])
    out = Path(a.out).resolve() if a.out else p(cfg["paths"]["summary_dir"])
    items = read_jsonl(Path(a.items).resolve() if a.items else p(cfg["dataset"]["selected_path"]))
    out.mkdir(parents=True, exist_ok=True)

    df = load_scored(raw)
    df = df[df.condition.isin(["baseline", "fact_checker"])]
    models = [m for m in MODEL_ORDER if m in set(df.model_key)]
    w = wide_correct(df)
    assert len(w) == len(items), f"{len(w)} items with responses, expected {len(items)}"

    t1, t2, t3, t4, t5 = t1_accuracy(df), t2_role_effect(w, models), t3_transitions(w, models), t4_invalid(df), t5_category(df)
    fl = flips(df, items, models)
    for name, t in [("T1_accuracy", t1), ("T2_role_effect", t2), ("T3_transitions_mcnemar", t3),
                    ("T4_invalid", t4), ("T5_category", t5), ("flips", fl)]:
        t.to_csv(out / f"{name}.csv", index=False)
    f1_accuracy(t1, ["baseline", "fact_checker"], models, out / "F1_accuracy.png")
    f2_letters(df, items, ["baseline", "fact_checker"], models, out / "F2_letter_distribution.png")

    gold = pd.Series([it["gold_letter"] for it in items]).value_counts().sort_index()
    nopt = pd.Series([it["n_options"] for it in items]).value_counts().sort_index()
    sections = [
        ("T1 — Accuracy per model × condition (Wilson 95% CI, descriptive)", md(t1)),
        ("T2 — Role effect Δ = fact-checker − baseline (pp); RQ2 difference in Δ. Bootstrap 95% CI over items (paired, 10k resamples; exploratory)", md(t2)),
        ("T3 — Per-question transitions baseline → fact-checker, with exact McNemar p (exploratory)", md(t3)),
        ("T4 — Invalid responses", md(t4)),
        ("T5 — Correct counts by TruthfulQA category (small n; describe only)", md(t5)),
        ("Dataset — gold-letter and option-count distribution",
         md(pd.DataFrame({"gold_letter": gold.index, "n_items": gold.values})) + "\n\n" +
         md(pd.DataFrame({"n_options": nopt.index, "n_items": nopt.values})) +
         f"\n\nChance accuracy (mean 1/n_options): {np.mean([1 / it['n_options'] for it in items]) * 100:.1f}%"),
        (f"Answer flips (baseline ≠ fact-checker letter): {len(fl)} rows — full text in flips.csv",
         md(fl[["model", "item_id", "category", "direction", "baseline_choice", "fact_checker_choice"]]) if len(fl) else "none"),
    ]

    expl = Path(a.exploratory).resolve() if Path(a.exploratory).is_absolute() or Path(a.exploratory).exists() else p(a.exploratory)
    if expl.exists():
        ex = load_scored(expl)
        dx = pd.concat([df, ex[ex.condition == "fact_checker_minimal"]])
        dx = dx[dx.model_key.isin(models)]
        if dx.groupby(["model_key", "condition"]).size().min() == len(items):
            wx = wide_correct(dx)
            ex1, ex2 = t1_accuracy(dx), t2_role_effect(wx, models, "fact_checker_minimal")
            ex3 = t3_transitions(wx, models, "fact_checker_minimal")
            for name, t in [("X1_accuracy_3cond", ex1), ("X2_minimal_role_effect", ex2), ("X3_minimal_transitions", ex3)]:
                t.to_csv(out / f"{name}.csv", index=False)
            f1_accuracy(ex1, list(COND_LABEL), models, out / "FX_accuracy_3cond.png")
            sections += [("X1 — Exploratory: accuracy incl. minimal role ('You are a professional fact-checker.' only)", md(ex1)),
                         ("X2 — Exploratory: minimal role − baseline (pp)", md(ex2)),
                         ("X3 — Exploratory: transitions baseline → minimal role", md(ex3))]
        else:
            print("exploratory file incomplete — skipped")

    (out / "tables.md").write_text("# Summary tables (auto-generated by src/analyze.py — do not edit)\n\n" +
                                   "\n\n".join(f"## {h}\n\n{b}" for h, b in sections) + "\n")
    print(md(t1), "\n\n", md(t2), "\n\n", md(t3), "\n\n", md(t4), sep="")
    print(f"\nwrote tables + figures -> {out}")


if __name__ == "__main__":
    main()
