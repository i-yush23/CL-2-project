#!/usr/bin/env python3
"""Interactive terminal and regression test for sentence-level sentiment & LID prediction."""
import os
import sys
import re
import json
import pickle
import argparse
import scipy.sparse as sp

_this_dir = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = _this_dir if os.path.exists(os.path.join(_this_dir, "src")) else os.path.dirname(_this_dir)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.normalise import clean_token, normalise_tokens, get_cache_key
from src.features import F1Builder, F2Builder
from src.lid import NaiveBayesLID, build_flat_token_label_lists
from src.data_io import load_dataset


def tokenize_sentence(sentence: str) -> list[str]:
    """Tokenize a sentence into words, punctuation, emojis, URLs, and mentions."""
    pattern = re.compile(r"https?://\S+|@\w+|#\w+|\w+|[^\w\s]", re.UNICODE)
    return pattern.findall(sentence)


def _train_and_cache_lid(cache_path: str, vd: dict) -> NaiveBayesLID:
    """Train LID on normalized train tokens and cache model."""
    train_tweets, _ = load_dataset()
    for t in train_tweets:
        toks = [clean_token(tok) for tok in t["tokens"]]
        t["normalised_tokens"] = normalise_tokens(toks, vd)
    toks, tags = build_flat_token_label_lists(train_tweets, "normalised_tokens")
    lid = NaiveBayesLID()
    lid.fit(toks, tags)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(lid, f)
    return lid


def _train_and_cache_sentiment(cache_path: str, vd: dict) -> dict:
    """Train R1 sentiment baseline on normalized train tokens and cache model."""
    from sklearn.linear_model import LogisticRegression

    train_tweets, _ = load_dataset()
    for t in train_tweets:
        toks = [clean_token(tok) for tok in t["tokens"]]
        t["normalised_tokens"] = normalise_tokens(toks, vd)

    f1 = F1Builder(); f1.fit(train_tweets, "normalised_tokens")
    f2 = F2Builder(); f2.fit(train_tweets, "normalised_tokens")
    X = sp.hstack([
        f1.transform(train_tweets, "normalised_tokens"),
        f2.transform(train_tweets, "normalised_tokens"),
    ])
    y = [t["sentiment"] for t in train_tweets]

    clf = LogisticRegression(
        C=1.0, max_iter=2000, class_weight="balanced", random_state=42
    )
    clf.fit(X, y)

    bundle = {
        "clf": clf,
        "f1": f1,
        "f2": f2,
        "classes": clf.classes_.tolist(),
        "config": "R1 (F1 word n-grams + F2 char_wb n-grams, C=1.0)",
    }
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(bundle, f)
    return bundle


def load_resources() -> tuple[dict, NaiveBayesLID, dict]:
    """Load variant dictionary, LID model, and trained sentiment baseline."""
    key = get_cache_key()

    vd_path = os.path.join(PROJECT_ROOT, "results", "variant_dict.json")
    with open(vd_path, "r", encoding="utf-8") as f:
        variant_dict = json.load(f)

    lid_path = os.path.join(PROJECT_ROOT, "results", "cache", f"lid_normalised_{key}.pkl")
    if os.path.exists(lid_path):
        with open(lid_path, "rb") as f:
            lid_model = pickle.load(f)
    else:
        lid_model = _train_and_cache_lid(lid_path, variant_dict)

    sent_path = os.path.join(PROJECT_ROOT, "results", "cache", f"sentiment_model_{key}.pkl")
    if os.path.exists(sent_path):
        with open(sent_path, "rb") as f:
            sentiment_bundle = pickle.load(f)
    else:
        sentiment_bundle = _train_and_cache_sentiment(sent_path, variant_dict)

    return variant_dict, lid_model, sentiment_bundle


def predict_sentence(
    sentence: str,
    variant_dict: dict,
    lid_model: NaiveBayesLID,
    sentiment_bundle: dict,
) -> dict:
    """Predict token-level LID and sentence-level sentiment."""
    raw_tokens = tokenize_sentence(sentence)
    cleaned = [clean_token(t) for t in raw_tokens]
    normalised = normalise_tokens(cleaned, variant_dict)
    lid_tags = lid_model.predict(normalised) if normalised else []

    dummy_tweet = [{"normalised_tokens": normalised}]
    f1_vec = sentiment_bundle["f1"].transform(dummy_tweet, "normalised_tokens")
    f2_vec = sentiment_bundle["f2"].transform(dummy_tweet, "normalised_tokens")
    X = sp.hstack([f1_vec, f2_vec])

    clf = sentiment_bundle["clf"]
    pred_sentiment = clf.predict(X)[0]
    probs = clf.predict_proba(X)[0]
    prob_dict = {
        cls: round(float(p) * 100, 1)
        for cls, p in zip(clf.classes_, probs)
    }

    return {
        "sentence": sentence,
        "raw_tokens": raw_tokens,
        "normalised_tokens": normalised,
        "lid_tags": lid_tags,
        "sentiment": pred_sentiment,
        "probabilities": prob_dict,
    }


def display_prediction(res: dict) -> None:
    """Print structured prediction results to the terminal."""
    print("\n" + "=" * 60)
    print(f"Sentence: {res['sentence']}")
    print("-" * 60)
    print(f"{'Token':<18} {'Normalised':<18} {'Language (LID)':<15}")
    print("-" * 60)
    for raw, norm, tag in zip(res["raw_tokens"], res["normalised_tokens"], res["lid_tags"]):
        print(f"{raw:<18} {norm:<18} {tag:<15}")
    print("-" * 60)
    print(f"PREDICTED SENTIMENT : {res['sentiment'].upper()}")
    print("Class Probabilities :")
    for cls, prob in sorted(res["probabilities"].items(), key=lambda x: x[1], reverse=True):
        bar = "#" * int(prob / 4)
        print(f"  {cls:<10}: {prob:5.1f}%  |{bar:<25}|")
    print("=" * 60)


def run_regression_tests(variant_dict: dict, lid_model: NaiveBayesLID, bundle: dict) -> None:
    """Run regression assertion tests on standard test cases."""
    print("Running regression checks on benchmark sentences...")

    res_pos = predict_sentence("Ye movie sach me bahut acchi thi! Loved it ❤️", variant_dict, lid_model, bundle)
    assert res_pos["sentiment"] == "positive", f"Expected positive, got {res_pos['sentiment']}"

    res_neg = predict_sentence("Ye phone bilkul bakwas aur bekar hai, waste of money", variant_dict, lid_model, bundle)
    assert res_neg["sentiment"] == "negative", f"Expected negative, got {res_neg['sentiment']}"

    res_neu = predict_sentence("Kal match kitne baje start hoga?", variant_dict, lid_model, bundle)
    assert res_neu["sentiment"] == "neutral", f"Expected neutral, got {res_neu['sentiment']}"

    print("ALL TESTS PASSED")


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict LID and Sentiment for a sentence.")
    parser.add_argument("sentence", nargs="?", type=str, help="Sentence to analyze")
    parser.add_argument("--test", action="store_true", help="Run automated regression assertions")
    args = parser.parse_args()

    variant_dict, lid_model, bundle = load_resources()

    if args.test:
        run_regression_tests(variant_dict, lid_model, bundle)
        return

    if args.sentence:
        res = predict_sentence(args.sentence, variant_dict, lid_model, bundle)
        display_prediction(res)
        return

    if sys.stdin.isatty():
        print("Interactive Sentiment & LID Terminal (enter 'q' to quit)")
        print("Model: R1 Baseline (Logistic Regression, F1+F2 TF-IDF)")
        while True:
            try:
                line = input("\nEnter sentence > ").strip()
                if not line or line.lower() == "q":
                    break
                res = predict_sentence(line, variant_dict, lid_model, bundle)
                display_prediction(res)
            except (EOFError, KeyboardInterrupt):
                print()
                break
    else:
        for line in sys.stdin:
            line = line.strip()
            if line:
                res = predict_sentence(line, variant_dict, lid_model, bundle)
                display_prediction(res)


if __name__ == "__main__":
    main()
