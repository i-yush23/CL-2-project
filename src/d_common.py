"""Shared helpers for D1-D4. Run every script from repo root: python -m src.dX_name"""
import os
import sys
import pickle

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.data_io import load_dataset
from src.normalise import build_variant_dictionary, normalise_tokens, clean_token
from src.lid import NaiveBayesLID, predict_tweets, build_flat_token_label_lists, TAG_MAP
from src.run_baseline import (build_features, tune_and_eval, paired_bootstrap,
                              SENTIMENT_LABELS, SEED, N_FOLDS)

CACHE = os.path.join(PROJECT_ROOT, "results", "cache")
os.makedirs(CACHE, exist_ok=True)


def load_all():
    """Train/dev tweets with cleaned, normalised and gold (mapped) tags."""
    train, dev = load_dataset()
    vd, _ = build_variant_dictionary(train)
    for tw in train + dev:
        tw["cleaned_tokens"] = [clean_token(t) for t in tw["tokens"]]
        tw["normalised_tokens"] = normalise_tokens(tw["tokens"], vd)
        tw["gold_tags"] = [TAG_MAP.get(t, "O") for t in tw["tags"]]
    return train, dev, vd


def fit_nb(train, key="normalised_tokens"):
    toks, tags = build_flat_token_label_lists(train, key)
    m = NaiveBayesLID()
    m.fit(toks, tags)
    return m


def add_pred_tags(train, dev, key="normalised_tokens"):
    """Train: 5-fold out-of-fold NB tags. Dev: NB trained on all train (as in mid report)."""
    path = os.path.join(CACHE, f"d_oof_tags_{key}.pkl")
    if os.path.exists(path):
        oof = pickle.load(open(path, "rb"))
    else:
        oof = {}
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        for tr_idx, va_idx in kf.split(range(len(train))):
            m = fit_nb([train[i] for i in tr_idx], key)
            preds = predict_tweets(m, [train[i] for i in va_idx], key)
            oof.update(dict(zip(va_idx, preds)))
        pickle.dump(oof, open(path, "wb"))
    for i, tw in enumerate(train):
        tw["pred_tags"] = oof[i]
    m = fit_nb(train, key)
    for tw, p in zip(dev, predict_tweets(m, dev, key)):
        tw["pred_tags"] = p


def r1_dev_preds(train, dev):
    """R1 (F1+F2) dev predictions, tuned C as in the mid report. Cached."""
    path = os.path.join(CACHE, "d_r1_dev_preds.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    y_tr = [t["sentiment"] for t in train]
    y_dv = [t["sentiment"] for t in dev]
    Xtr, Xdv, _ = build_features(train, dev, ["F1", "F2"], "normalised_tokens")
    c, acc, f1, _, pred = tune_and_eval(Xtr, y_tr, Xdv, y_dv)
    print(f"R1 reproduced: C={c} acc={acc:.4f} macroF1={f1:.4f} (mid report: 0.6167 / 0.6184)")
    df = pd.DataFrame({"uid": [t["uid"] for t in dev], "gold": y_dv, "pred": pred})
    df.to_csv(path, index=False)
    return df


def boot_mean_ci(x, n_boot=1000, seed=SEED):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), len(x)
