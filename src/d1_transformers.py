"""D1: fine-tune mBERT, XLM-R, MuRIL, HingBERT on SentiMix Hinglish; 5+ seeds each.

Usage (GPU strongly advised):
  python -m src.d1_transformers --smoke                 # tiny sanity run
  python -m src.d1_transformers                         # all models, seeds 0-4
  python -m src.d1_transformers --models xlmr --seeds 0 1 2
  python -m src.d1_transformers --aggregate-only

Protocol: same train/dev splits, fixed hyperparameters, final-epoch model (no dev-based
checkpoint selection, so no tuning optimism). Test split never loaded.
Outputs: results/d1/preds_<model>_s<seed>.csv, results/d1_summary.csv, results/d1_vs_R1.csv
Low-VRAM option: --freeze-emb freezes word embeddings (needed for XLM-R / MuRIL on a 6 GB GPU).
Requires: pip install torch transformers
"""
import argparse
import gc
import os
import random

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from collections import Counter

from src.d_common import (load_all, r1_dev_preds, paired_bootstrap,
                          SENTIMENT_LABELS, SEED)
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score

MODELS = {
    "mbert": "bert-base-multilingual-cased",
    "xlmr": "xlm-roberta-base",
    "muril": "google/muril-base-cased",
    "hingbert": "l3cube-pune/hing-bert",  # verify this is the Roman-script Hinglish BERT you want
}
OUT = "results/d1"
LABEL2ID = {l: i for i, l in enumerate(SENTIMENT_LABELS)}


def text_of(tw):
    return " ".join(tw["tokens"])


def run_one(name, seed, train, dev, args):
    import torch
    from torch.utils.data import DataLoader
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                              get_linear_schedule_with_warmup)
    path = f"{OUT}/preds_{name}_s{seed}.csv"
    if os.path.exists(path) and not args.smoke:
        print(f"skip {name} s{seed} (exists)")
        return
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    dev_ = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODELS[name])
    model = AutoModelForSequenceClassification.from_pretrained(MODELS[name], num_labels=3).to(dev_)
    if args.freeze_emb:
        for n, p in model.named_parameters():
            if "word_embeddings" in n:
                p.requires_grad = False

    def enc(tweets):
        e = tok([text_of(t) for t in tweets], truncation=True, max_length=args.max_len,
                padding=True, return_tensors="pt")
        y = torch.tensor([LABEL2ID[t["sentiment"]] for t in tweets])
        return e, y

    def batches(tweets, shuffle):
        idx = list(range(len(tweets)))
        if shuffle:
            random.shuffle(idx)
        for i in range(0, len(idx), args.bs):
            yield enc([tweets[j] for j in idx[i:i + args.bs]])

    steps = args.epochs * ((len(train) + args.bs - 1) // args.bs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=dev_ == "cuda")
    for ep in range(args.epochs):
        model.train()
        for e, y in batches(train, True):
            e = {k: v.to(dev_) for k, v in e.items()}
            with torch.autocast(device_type="cuda", enabled=dev_ == "cuda"):
                loss = model(**e, labels=y.to(dev_)).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
        print(f"{name} s{seed} epoch {ep + 1}/{args.epochs} last loss {loss.item():.4f}")
    model.eval()
    preds = []
    with torch.no_grad():
        for e, _ in batches(dev, False):
            e = {k: v.to(dev_) for k, v in e.items()}
            preds += model(**e).logits.argmax(-1).cpu().tolist()
    df = pd.DataFrame({"uid": [t["uid"] for t in dev], "gold": [t["sentiment"] for t in dev],
                       "pred": [SENTIMENT_LABELS[p] for p in preds]})
    f1 = f1_score(df.gold, df.pred, labels=SENTIMENT_LABELS, average="macro")
    print(f"== {name} s{seed}: dev macro-F1 {f1:.4f}")
    if not args.smoke:
        df.to_csv(path, index=False)
    del model, opt, sch, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def aggregate(dev, train_for_r1):
    rows, vs = [], []
    r1 = r1_dev_preds(*train_for_r1)["pred"].tolist()
    y = [t["sentiment"] for t in dev]
    for name in MODELS:
        files = sorted(f for f in os.listdir(OUT) if f.startswith(f"preds_{name}_s")) if os.path.isdir(OUT) else []
        if not files:
            continue
        runs = [pd.read_csv(f"{OUT}/{f}") for f in files]
        f1s = [f1_score(r.gold, r.pred, labels=SENTIMENT_LABELS, average="macro") for r in runs]
        accs = [accuracy_score(r.gold, r.pred) for r in runs]
        perclass = np.array([f1_score(r.gold, r.pred, labels=SENTIMENT_LABELS, average=None) for r in runs])
        row = {"model": name, "n_seeds": len(runs),
               "macroF1_mean": np.mean(f1s), "macroF1_sd": np.std(f1s, ddof=1) if len(runs) > 1 else np.nan,
               "acc_mean": np.mean(accs), "acc_sd": np.std(accs, ddof=1) if len(runs) > 1 else np.nan}
        for i, l in enumerate(SENTIMENT_LABELS):
            row[f"F1_{l}_mean"] = perclass[:, i].mean()
        rows.append(row)
        # majority-vote prediction across seeds vs R1 (paired bootstrap, same protocol as Part B)
        votes = [Counter(r.pred.iloc[i] for r in runs).most_common(1)[0][0] for i in range(len(dev))]
        d, lo, hi = paired_bootstrap(y, votes, r1)
        vs.append({"model": name, "n_seeds": len(runs), "vote_minus_R1_macroF1": d, "ci_lo": lo, "ci_hi": hi})
        # per-seed deltas too
        for f, r in zip(files, runs):
            d, lo, hi = paired_bootstrap(y, r.pred.tolist(), r1)
            vs.append({"model": name, "n_seeds": f, "vote_minus_R1_macroF1": d, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(rows).to_csv("results/d1_summary.csv", index=False)
    pd.DataFrame(vs).to_csv("results/d1_vs_R1.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(pd.DataFrame(vs).round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--freeze-emb", action="store_true", help="freeze word embeddings (saves VRAM)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    train, dev, _ = load_all()
    if args.aggregate_only:
        return aggregate(dev, (train, dev))
    if args.smoke:
        train, args.epochs, args.seeds, args.models = train[:200], 1, [0], args.models[:1]
    for name in args.models:
        for s in args.seeds:
            run_one(name, s, train, dev, args)
    if not args.smoke:
        aggregate(dev, (train, dev))


if __name__ == "__main__":
    main()
