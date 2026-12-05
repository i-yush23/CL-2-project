"""D2: corpus study of code-mixing: CMI, switch-point rate (SPR), I-index.

Definitions (Hin/Eng tokens only count as language-tagged; O/EMT ignored):
  n = all tokens, m = #Hin+#Eng tokens, sw = #adjacent Hin<->Eng changes (O skipped)
  CMI    = 100 * (1 - max(#Hin,#Eng)/m)            (0 if m == 0)        [Gambaeck & Das]
  I-index= sw / (m - 1)                            (undefined if m < 2) [Guzman et al. 2017]
  SPR    = sw / (n - 1)                            (0 if n < 2)  switch points per token boundary
Gold tags first, predicted (NB LID; train = 5-fold OOF, dev = full-train model) second.
Dev sentiment distribution and R1 error are reported by mixing bin (bins from the same tag source).

Run: python -m src.d2_codemix_study
Out: results/d2_summary.csv (the table), d2_lid_noise.csv, d2_by_bin.csv, d2_<metric>.png
"""
from src.d_common import (load_all, add_pred_tags, r1_dev_preds, boot_mean_ci, SEED, SENTIMENT_LABELS)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

METRICS = ["CMI", "I_index", "SPR"]
BINS = {  # right-inclusive edges; first bin is exactly 0
    "CMI": ([-1, 0, 15, 30, 101], ["0", "0-15", "15-30", "30+"]),
    "I_index": ([-1, 0, .25, .5, 1.01], ["0", "0-.25", ".25-.5", ".5+"]),
    "SPR": ([-1, 0, .1, .25, 1.01], ["0", "0-.1", ".1-.25", ".25+"]),
}
N_BOOT = 1000


def tweet_metrics(tags):
    n = len(tags)
    lt = [t for t in tags if t in ("Hin", "Eng")]
    m = len(lt)
    sw = sum(a != b for a, b in zip(lt, lt[1:]))
    cmi = 0.0 if m == 0 else 100.0 * (1 - max(lt.count("Hin"), lt.count("Eng")) / m)
    return {"CMI": cmi,
            "I_index": sw / (m - 1) if m >= 2 else np.nan,
            "SPR": sw / (n - 1) if n >= 2 else 0.0}


def metric_frame(tweets, source):
    key = "gold_tags" if source == "gold" else "pred_tags"
    return pd.DataFrame([tweet_metrics(t[key]) for t in tweets])


def f1m(y, p):
    return f1_score(y, p, labels=SENTIMENT_LABELS, average="macro", zero_division=0)


def bin_rows(metric, source, mf, dev, r1pred):
    edges, labels = BINS[metric]
    b = pd.cut(mf[metric], edges, labels=labels).astype(object).where(mf[metric].notna(), "NA")
    y = np.array([t["sentiment"] for t in dev]); p = np.array(r1pred)
    rng = np.random.default_rng(SEED)
    rows = []
    for lab in labels + ["NA"]:
        idx = np.where(b.values == lab)[0]
        if len(idx) == 0:
            continue
        acc = (y[idx] == p[idx]).astype(float)
        boot_acc, boot_f1 = [], []
        for _ in range(N_BOOT):
            r = rng.integers(0, len(idx), len(idx))
            boot_acc.append(acc[r].mean())
            boot_f1.append(f1m(y[idx][r], p[idx][r]))
        row = {"metric": metric, "tag_source": source, "bin": lab, "n": len(idx)}
        for s in SENTIMENT_LABELS:
            row[f"pct_{s}"] = 100 * (y[idx] == s).mean()
        row.update({"R1_acc": acc.mean(), "acc_lo": np.percentile(boot_acc, 2.5), "acc_hi": np.percentile(boot_acc, 97.5),
                    "R1_error": 1 - acc.mean(),
                    "R1_macroF1": f1m(y[idx], p[idx]), "f1_lo": np.percentile(boot_f1, 2.5), "f1_hi": np.percentile(boot_f1, 97.5)})
        rows.append(row)
    return rows


def main():
    train, dev, _ = load_all()
    add_pred_tags(train, dev)
    r1 = r1_dev_preds(train, dev)["pred"].tolist()
    frames = {(sp, src): metric_frame(tw, src) for sp, tw in (("train", train), ("dev", dev)) for src in ("gold", "pred")}

    summ = []
    for (sp, src), df in frames.items():
        for m in METRICS:
            mean, lo, hi, nv = boot_mean_ci(df[m].values)
            summ.append({"metric": m, "split": sp, "tag_source": src, "n_valid": nv, "mean": mean, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(summ).to_csv("results/d2_summary.csv", index=False)

    noise = []
    for sp in ("train", "dev"):
        g, p = frames[(sp, "gold")], frames[(sp, "pred")]
        for m in METRICS:
            ok = g[m].notna() & p[m].notna()
            d = (p[m] - g[m])[ok].values
            mean, lo, hi, _ = boot_mean_ci(d)
            noise.append({"metric": m, "split": sp, "spearman_gold_vs_pred": spearmanr(g[m][ok], p[m][ok])[0],
                          "mean_pred_minus_gold": mean, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(noise).to_csv("results/d2_lid_noise.csv", index=False)

    rows = []
    for m in METRICS:
        for src in ("gold", "pred"):
            rows += bin_rows(m, src, frames[("dev", src)], dev, r1)
    bins = pd.DataFrame(rows)
    bins.to_csv("results/d2_by_bin.csv", index=False)

    for m in METRICS:  # one figure per metric
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        for src, c in (("gold", "C0"), ("pred", "C1")):
            v = frames[("dev", src)][m].dropna()
            ax[0].hist(v, bins=20, alpha=.5, density=True, label=src, color=c)
        ax[0].set_xlabel(m); ax[0].set_ylabel("density"); ax[0].set_title(f"{m}: dev distribution"); ax[0].legend()
        sub = bins[bins.metric == m]
        labs = list(dict.fromkeys(sub["bin"]))
        x = np.arange(len(labs))
        for k, (src, c) in enumerate((("gold", "C0"), ("pred", "C1"))):
            s = sub[sub.tag_source == src].set_index("bin").reindex(labs)
            ax[1].bar(x + (k - .5) * .38, s["R1_acc"], .38, label=f"{src} bins", color=c,
                      yerr=[s["R1_acc"] - s["acc_lo"], s["acc_hi"] - s["R1_acc"]], capsize=3)
        nmap = sub[sub.tag_source == 'gold'].set_index('bin')['n'].to_dict()
        ax[1].set_xticks(x); ax[1].set_xticklabels([f"{l}\n(n={nmap.get(l, 0)})" for l in labs])
        ax[1].set_xlabel(f"{m} bin"); ax[1].set_ylabel("R1 dev accuracy (95% CI)"); ax[1].set_title("Baseline accuracy by mixing level"); ax[1].legend()
        fig.tight_layout(); fig.savefig(f"results/d2_{m}.png", dpi=150); plt.close(fig)

    print(pd.DataFrame(summ).round(4).to_string(index=False))
    print(pd.DataFrame(noise).round(4).to_string(index=False))
    print(bins.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
