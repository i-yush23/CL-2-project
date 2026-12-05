"""D3: theory-grounded feature analysis (gold tags throughout, so LID noise is not a confound).

A. Most informative LR features (F1 word, F2 char, F3 language-prefixed), per class and block.
B. Rudra et al. (2016) language-preference hypothesis:
   B1. Hindi share of tweet tokens by sentiment class (CI, Kruskal-Wallis, neg-vs-pos Mann-Whitney).
   B2. Do Hin_ or Eng_ features carry more polarity? (|coef| mass in F3 vs base rate; word-level
       log-odds pos-vs-neg for words with train tweet-frequency >= 10, Hin vs Eng, Mann-Whitney.)
C. Switch points vs. constraints. Tag-only proxies (no parses / parallel text available):
   C1. Matrix Language Frame proxy: closed-class words should be matrix-language more often than
       other words. Per mixed tweet: matrix-share(function words) - matrix-share(other words).
   C2. Run structure: observed switches vs permutation null (language labels shuffled within tweet).
       Fewer-than-random switches = switching is constrained to some positions.
   C3. I-index by sentiment class.
   The Equivalence Constraint proper needs word-order/parse information; C2 is only a weak proxy.
   Each result prints "CI/p excludes null" or "NO detectable effect".

Run: python -m src.d3_feature_theory
Out: results/d3_*.csv
"""
from collections import Counter
from src.d_common import load_all, boot_mean_ci, SEED
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import kruskal, mannwhitneyu, wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Closed-class lists; forms ambiguous between the languages (the, to, me, hi, is, do, par, pe) are excluded.
FW_HIN = set("hai hain tha thi hota hoti hote ka ki ke ko se mein ne nahi nahin aur ya bhi toh kya yeh ye woh wo ek kuch jo".split())
FW_ENG = set("the a an are was were been of in on at and or for with that this it as by from but will can".split())
TOPK = 20
RNG = np.random.default_rng(SEED)


def verdict(lo, hi):
    return "CI excludes 0" if (lo > 0 or hi < 0) else "NO detectable effect"


def lang_string(tw):
    return " ".join(f"{g}_{t}" for t, g in zip(tw["cleaned_tokens"], tw["gold_tags"]) if g in ("Hin", "Eng"))


def part_a_b2(train, dev):
    ytr = [t["sentiment"] for t in train]
    v1 = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"\S+", lowercase=False)
    v2 = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=False)
    v3 = TfidfVectorizer(token_pattern=r"\S+", lowercase=False)
    txt = [" ".join(t["cleaned_tokens"]) for t in train]
    X = sp.hstack([v1.fit_transform(txt), v2.fit_transform(txt), v3.fit_transform([lang_string(t) for t in train])]).tocsr()
    names = np.concatenate([v.get_feature_names_out() for v in (v1, v2, v3)])
    block = np.array(["F1_word"] * len(v1.vocabulary_) + ["F2_char"] * len(v2.vocabulary_) + ["F3_langword"] * len(v3.vocabulary_))
    lr = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=SEED).fit(X, ytr)
    rows = []
    for ci, cls in enumerate(lr.classes_):
        w = lr.coef_[ci]
        for b in ("F1_word", "F2_char", "F3_langword"):
            idx = np.where(block == b)[0]
            for j in idx[np.argsort(-w[idx])[:TOPK]]:
                rows.append({"class": cls, "block": b, "feature": names[j], "coef": w[j]})
    pd.DataFrame(rows).to_csv("results/d3_top_features.csv", index=False)

    # B2a: weight mass of Hin_/Eng_ features vs their share of features
    f3 = np.where(block == "F3_langword")[0]
    hin = np.array([names[j].startswith("Hin_") for j in f3]); eng = ~hin
    out = []
    for ci, cls in enumerate(lr.classes_):
        a = np.abs(lr.coef_[ci][f3])
        top = np.argsort(-a)[:200]
        out.append({"class": cls, "share_Hin_features": hin.mean(), "share_Hin_in_top200_abs_coef": hin[top].mean(),
                    "mean_abs_coef_Hin": a[hin].mean(), "mean_abs_coef_Eng": a[eng].mean()})
    pd.DataFrame(out).to_csv("results/d3_lang_weight.csv", index=False)
    print(pd.DataFrame(out).round(4).to_string(index=False))

    # B2b: word-level log-odds positive vs negative, by majority gold language
    df_cnt = {s: Counter() for s in ("positive", "negative")}
    lang_cnt = {}
    ntw = Counter(ytr)
    for tw in train:
        seen = set()
        for t, g in zip(tw["cleaned_tokens"], tw["gold_tags"]):
            if g in ("Hin", "Eng"):
                lang_cnt.setdefault(t, Counter())[g] += 1
                seen.add(t)
        if tw["sentiment"] in df_cnt:
            df_cnt[tw["sentiment"]].update(seen)
    rows = []
    for t, lc in lang_cnt.items():
        n = df_cnt["positive"][t] + df_cnt["negative"][t]
        if sum(lc.values()) >= 10 and n >= 10:
            lo = np.log((df_cnt["positive"][t] + 1) / (ntw["positive"] + 2)) - np.log((df_cnt["negative"][t] + 1) / (ntw["negative"] + 2))
            rows.append({"word": t, "lang": lc.most_common(1)[0][0], "n_pos_neg_tweets": n, "logodds_pos_vs_neg": lo})
    w = pd.DataFrame(rows)
    w.to_csv("results/d3_word_logodds.csv", index=False)
    h, e = w[w.lang == "Hin"], w[w.lang == "Eng"]
    p_abs = mannwhitneyu(h.logodds_pos_vs_neg.abs(), e.logodds_pos_vs_neg.abs()).pvalue
    p_sgn = mannwhitneyu(h.logodds_pos_vs_neg, e.logodds_pos_vs_neg).pvalue
    res = pd.DataFrame([{"n_Hin_words": len(h), "n_Eng_words": len(e),
                         "mean_abs_logodds_Hin": h.logodds_pos_vs_neg.abs().mean(), "mean_abs_logodds_Eng": e.logodds_pos_vs_neg.abs().mean(),
                         "p_abs_MWU": p_abs, "mean_signed_Hin": h.logodds_pos_vs_neg.mean(), "mean_signed_Eng": e.logodds_pos_vs_neg.mean(),
                         "p_signed_MWU": p_sgn}])
    res.to_csv("results/d3_word_polarity_by_lang.csv", index=False)
    print(res.round(4).to_string(index=False))


def part_b1(tweets):
    rows, groups = [], {}
    for s in ("negative", "neutral", "positive"):
        v = []
        for t in tweets:
            if t["sentiment"] == s:
                h, e = t["gold_tags"].count("Hin"), t["gold_tags"].count("Eng")
                if h + e:
                    v.append(h / (h + e))
        groups[s] = np.array(v)
        m, lo, hi, n = boot_mean_ci(v)
        rows.append({"class": s, "n": n, "mean_Hindi_share": m, "ci_lo": lo, "ci_hi": hi})
    kw = kruskal(*groups.values()).pvalue
    mw = mannwhitneyu(groups["negative"], groups["positive"]).pvalue
    df = pd.DataFrame(rows); df["p_kruskal"] = kw; df["p_neg_vs_pos_MWU"] = mw
    df.to_csv("results/d3_hindi_share_by_sentiment.csv", index=False)
    print(df.round(4).to_string(index=False))
    print("Language preference:", "evidence of difference" if kw < .05 else "NO detectable effect", f"(Kruskal p={kw:.4f})")


def part_c1(tweets, label):
    diffs = []
    for t in tweets:
        tags = t["gold_tags"]; h, e = tags.count("Hin"), tags.count("Eng")
        if h == 0 or e == 0 or h == e:
            continue
        mat = "Hin" if h > e else "Eng"
        fw = [g for tok, g in zip(t["cleaned_tokens"], tags) if g in ("Hin", "Eng") and (tok in FW_HIN or tok in FW_ENG)]
        ot = [g for tok, g in zip(t["cleaned_tokens"], tags) if g in ("Hin", "Eng") and not (tok in FW_HIN or tok in FW_ENG)]
        if fw and ot:
            diffs.append(np.mean([g == mat for g in fw]) - np.mean([g == mat for g in ot]))
    m, lo, hi, n = boot_mean_ci(diffs)
    p = wilcoxon(diffs).pvalue if n > 10 else np.nan
    return {"split": label, "test": "C1_MLF_function_vs_other_matrix_share", "n_tweets": n, "mean": m, "ci_lo": lo, "ci_hi": hi, "p": p, "verdict": verdict(lo, hi)}


def part_c2(tweets, label, n_perm=200):
    diffs = []
    for t in tweets:
        lt = np.array([g for g in t["gold_tags"] if g in ("Hin", "Eng")])
        if len(lt) < 3 or len(set(lt)) < 2:
            continue
        obs = (lt[1:] != lt[:-1]).sum()
        exp = np.mean([(p[1:] != p[:-1]).sum() for p in (RNG.permutation(lt) for _ in range(n_perm))])
        diffs.append(obs - exp)
    m, lo, hi, n = boot_mean_ci(diffs)
    p = wilcoxon(diffs).pvalue if n > 10 else np.nan
    return {"split": label, "test": "C2_observed_minus_permutation_switches", "n_tweets": n, "mean": m, "ci_lo": lo, "ci_hi": hi, "p": p, "verdict": verdict(lo, hi)}


def part_c3(tweets):
    rows, groups = [], {}
    for s in ("negative", "neutral", "positive"):
        v = []
        for t in tweets:
            if t["sentiment"] == s:
                lt = [g for g in t["gold_tags"] if g in ("Hin", "Eng")]
                if len(lt) >= 2:
                    v.append(sum(a != b for a, b in zip(lt, lt[1:])) / (len(lt) - 1))
        groups[s] = v
        m, lo, hi, n = boot_mean_ci(v)
        rows.append({"class": s, "n": n, "mean_I_index": m, "ci_lo": lo, "ci_hi": hi})
    df = pd.DataFrame(rows); df["p_kruskal"] = kruskal(*groups.values()).pvalue
    df.to_csv("results/d3_iindex_by_sentiment.csv", index=False)
    print(df.round(4).to_string(index=False))


def main():
    train, dev, _ = load_all()
    print("== A + B2: LR features and language weight"); part_a_b2(train, dev)
    print("== B1: Hindi share by sentiment (train+dev)"); part_b1(train + dev)
    print("== C: switch points vs constraints")
    rows = [f(tw, lab) for lab, tw in (("train", train), ("dev", dev)) for f in (part_c1, part_c2)]
    df = pd.DataFrame(rows); df.to_csv("results/d3_constraint_tests.csv", index=False)
    print(df.round(4).to_string(index=False))
    part_c3(train + dev)


if __name__ == "__main__":
    main()
