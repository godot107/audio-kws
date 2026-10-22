"""python -m kws <command>  (see CLAUDE.md for the full workflow)"""
from __future__ import annotations

import argparse


def main():
    ap = argparse.ArgumentParser(prog="kws")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="download + extract Speech Commands v0.02 (2.4 GB)")
    sub.add_parser("prepare", help="index clips, write log-mel caches for official and leaky splits")
    b = sub.add_parser("baseline", help="logistic regression on MFCC mean/std")
    b.add_argument("--split", default="official", choices=["official", "leaky"])
    t = sub.add_parser("train", help="train gru | lstm | cnn")
    t.add_argument("arch", choices=["gru", "lstm", "cnn"])
    t.add_argument("--split", default="official", choices=["official", "leaky"])
    t.add_argument("--epochs", type=int)
    t.add_argument("--limit", type=int, help="first N training clips (smoke test)")
    t.add_argument("--run")
    t.add_argument("--patience", type=int, help="stop after N epochs without val improvement (default 0 = off)")
    t.add_argument("--device", default="auto", choices=["auto", "cuda"], help="cuda: stop if no GPU")
    e = sub.add_parser("eval", help="score a trained run on its test split")
    e.add_argument("run")
    e.add_argument("--no-ablations", action="store_true")
    a = sub.add_parser("ast", help="score the published AST checkpoint (official split)")
    a.add_argument("--limit", type=int)
    r = sub.add_parser("report")
    r.add_argument("--split", default="official", choices=["official", "leaky"])
    args = ap.parse_args()

    if args.cmd == "fetch":
        from .data import fetch
        print(fetch())
    elif args.cmd == "prepare":
        from . import config, data, features
        df = data.index()
        config.FEATURES.mkdir(parents=True, exist_ok=True)
        df.to_csv(config.FEATURES / "index.csv", index=False)
        print(df.groupby("split").agg(clips=("path", "size"), speakers=("speaker", "nunique")))
        for split_name, frame in (("official", df), ("leaky", data.leaky_split(df))):
            for part in ("train", "val", "test"):
                sel = frame[frame["split"] == part]
                print(f"caching {split_name}-{part}: {len(sel)} clips")
                features.build_cache(sel, f"{split_name}-{part}")
    elif args.cmd == "baseline":
        from .evaluate import baseline
        baseline(args.split)
    elif args.cmd == "train":
        from .train import train
        kw = {k: v for k, v in (("epochs", args.epochs), ("patience", args.patience)) if v is not None}
        train(args.arch, args.split, args.run, args.limit, require_cuda=args.device == "cuda", **kw)
    elif args.cmd == "eval":
        from .evaluate import neural
        neural(args.run, ablations=not args.no_ablations)
    elif args.cmd == "ast":
        from .ast_ref import run
        run(args.limit)
    elif args.cmd == "report":
        from .evaluate import report
        report(args.split)


if __name__ == "__main__":
    main()
