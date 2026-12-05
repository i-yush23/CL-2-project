"""D4: better LID (CRF: word identity memory + sequence context) and audited dictionary.

  python -m src.d4_lid_audit lid      # NB vs CRF x {raw, cleaned, normalised}; Hin/Eng-only accuracy;
                                      # McNemar + flip table: does the retraining effect (Sec 5.1) survive?
  python -m src.d4_lid_audit sample   # draws 200 random dictionary entries -> results/d4_audit_sample.csv
  # ...fill the 'label' column by hand: ok = variant is a genuine spelling variant of the canonical word,
  #    bad = different word / wrong merge. Then:
  python -m src.d4_lid_audit score    # error rate + 95% Wilson interval, by origin too

Requires: pip install sklearn-crfsuite
"""
import sys
import random
from collections import Counter
from src.d_common import load_all, fit_nb, predict_tweets, SEED
from src.lid import _is_language_independent
import numpy as np
import pandas as pd
from scipy.stats import binomtest

KEYS = {"raw": "tokens", "cleaned": "cleaned_tokens", "normalised": "normalised_tokens"}
AUDIT_PATH = "results/d4_audit_sample.csv"


# ---------- CRF LID ----------
def tok_feats(toks, i):
    w = toks[i]; lw = w.lower()
    f = {"bias": 1.0, "w": lw, "len": min(len(w), 10), "upper": w.isupper(), "title": w.istitle(),
         "digit": w.isdigit(), "alpha": w.isalpha(), "ascii": w.isascii(), "indep": _is_language_independent(w)}
    for k in range(1, 5):
        f[f"p{k}"] = lw[:k]; f[f"s{k}"] = lw[-k:]
    for k in (2, 3):
        for j in range(max(len(lw) - k + 1, 0)):
            f["c_" + lw[j:j + k]] = True
    for o in (-2, -1, 1, 2):
        j = i + o
        f[f"w{o}"] = toks[j].lower() if 0 <= j < len(toks) else "<pad>"
        if abs(o) == 1:
            f[f"s2{o}"] = toks[j].lower()[-2:] if 0 <= j < len(toks) else "<pad>"
    f["bg-1"] = (toks[i - 1].lower() if i > 0 else "<s>") + "|" + lw
    f["bg+1"] = lw + "|" + (toks[i + 1].lower() if i + 1 < len(toks) else "</s>")
    return f


def crf_fit(train, key):
    import sklearn_crfsuite
    X = [[tok_feats(t[key], i) for i in range(len(t[key]))] for t in train]
    y = [t["gold_tags"] for t in train]
    crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.1, c2=0.1, max_iterations=100, all_possible_transitions=True)
    crf.fit(X, y)
    return crf


def crf_predict(crf, tweets, key):
    X = [[tok_feats(t[key], i) for i in range(len(t[key]))] for t in tweets]
    out = []
    for t, p in zip(tweets, crf.predict(X)):
        out.append(["O" if _is_language_independent(tok) else lab for tok, lab in zip(t[key], p)])
    return out


# ---------- evaluation ----------
def evaluate(dev, preds, name, cond):
    g = np.array([x for t in dev for x in t["gold_tags"]]); p = np.array([x for ps in preds for x in ps])
    he = np.isin(g, ["Hin", "Eng"])
    return {"model": name, "condition": cond, "acc_all": (g == p).mean(), "acc_Hin_Eng_only": (g[he] == p[he]).mean(),
            "recall_Hin": (p[g == "Hin"] == "Hin").mean(), "recall_Eng": (p[g == "Eng"] == "Eng").mean()}


def change_class(raw, cleaned, norm):
    if norm != cleaned:
        return "rewritten_by_dictionary"
    if cleaned == raw:
        return "unchanged"
    if cleaned == raw.lower():
        return "case_only"
    return "cleaning_only"


def mcnemar(dev, pa, pb, label):
    g = [x for t in dev for x in t["gold_tags"]]
    a = [x for ps in pa for x in ps]; b = [x for ps in pb for x in ps]
    helped = sum(x != y and z == y for x, y, z in zip(a, g, b))  # a wrong, b right
    hurt = sum(x == y and z != y for x, y, z in zip(a, g, b))
    p = binomtest(helped, helped + hurt, 0.5).pvalue if helped + hurt else 1.0
    return {"comparison": label, "helped": helped, "hurt": hurt, "net": helped - hurt, "mcnemar_exact_p": p}


def run_lid(train, dev):
    res, P = [], {}
    for cond, key in KEYS.items():
        nb = fit_nb(train, key)
        P[("NB", cond)] = predict_tweets(nb, dev, key)
        crf = crf_fit(train, key)
        P[("CRF", cond)] = crf_predict(crf, dev, key)
        for m in ("NB", "CRF"):
            res.append(evaluate(dev, P[(m, cond)], m, cond))
        print(pd.DataFrame(res[-2:]).round(4).to_string(index=False))
    pd.DataFrame(res).to_csv("results/d4_lid_comparison.csv", index=False)
    mc = []
    for m in ("NB", "CRF"):
        mc.append(mcnemar(dev, P[(m, "cleaned")], P[(m, "normalised")], f"{m}: cleaned -> normalised"))
        mc.append(mcnemar(dev, P[(m, "raw")], P[(m, "normalised")], f"{m}: raw -> normalised"))
    pd.DataFrame(mc).to_csv("results/d4_mcnemar.csv", index=False)
    print(pd.DataFrame(mc).round(4).to_string(index=False))
    # flip table (CRF, cleaned -> normalised), same layout as Table 2 of the mid report
    c = Counter()
    for t, pa, pb in zip(dev, P[("CRF", "cleaned")], P[("CRF", "normalised")]):
        for raw, cl, nm, g, x, y in zip(t["tokens"], t["cleaned_tokens"], t["normalised_tokens"], t["gold_tags"], pa, pb):
            k = change_class(raw, cl, nm)
            c[(k, "helped")] += (x != g and y == g); c[(k, "hurt")] += (x == g and y != g)
    fl = pd.DataFrame([{"token_change": k, "helped": c[(k, "helped")], "hurt": c[(k, "hurt")],
                        "net": c[(k, "helped")] - c[(k, "hurt")]}
                       for k in ("rewritten_by_dictionary", "case_only", "cleaning_only", "unchanged")])
    fl.to_csv("results/d4_flips_crf.csv", index=False)
    print(fl.to_string(index=False))
    print("Retraining effect survives if the CRF cleaned->normalised net is still negative with small p, "
          "concentrated in 'unchanged' tokens.")


# ---------- dictionary audit ----------
def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def make_sample(train, vd):
    from src.normalise import build_variant_dictionary
    build_variant_dictionary(train)  # sets .source_origin
    origin = getattr(build_variant_dictionary, "source_origin", {})
    cnt = Counter(t for tw in train for t in tw["cleaned_tokens"])
    ctx = {}
    for tw in train:
        for t in tw["cleaned_tokens"]:
            if t in vd and t not in ctx:
                ctx[t] = " ".join(tw["cleaned_tokens"])[:160]
    keys = random.Random(SEED).sample(sorted(vd), min(200, len(vd)))
    df = pd.DataFrame([{"variant": k, "canonical": vd[k], "origin": origin.get(k, "learned"),
                        "n_variant": cnt[k], "n_canonical": cnt[vd[k]], "context": ctx.get(k, ""),
                        "label": "", "note": ""} for k in keys])
    df.to_csv(AUDIT_PATH, index=False)
    print(f"wrote {AUDIT_PATH} ({len(df)} rows). Fill 'label' with ok / bad, then run: score")


def score():
    df = pd.read_csv(AUDIT_PATH, keep_default_na=False)
    lab = df["label"].astype(str).str.strip().str.lower()
    if (lab == "").any():
        sys.exit(f"{(lab == '').sum()} rows unlabelled")
    bad = lab.isin(["bad", "error", "wrong", "0", "n", "no"])
    ok = lab.isin(["ok", "correct", "1", "y", "yes"])
    if (~(bad | ok)).any():
        sys.exit("labels must be ok/bad")
    rows = []
    for name, mask in [("all", np.ones(len(df), bool))] + [(o, (df.origin == o).values) for o in df.origin.unique()]:
        n, k = int(mask.sum()), int(bad[mask].sum())
        lo, hi = wilson(k, n)
        rows.append({"subset": name, "n": n, "errors": k, "error_rate": k / n, "wilson_lo": lo, "wilson_hi": hi})
    out = pd.DataFrame(rows)
    out.to_csv("results/d4_audit_result.csv", index=False)
    print(out.round(4).to_string(index=False))


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "score":
        return score()
    train, dev, vd = load_all()
    if mode == "lid":
        run_lid(train, dev)
    elif mode == "sample":
        make_sample(train, vd)
    else:
        sys.exit("usage: python -m src.d4_lid_audit {lid|sample|score}")


if __name__ == "__main__":
    main()
