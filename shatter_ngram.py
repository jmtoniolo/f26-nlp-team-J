"""
Run: python3 -u shatter_ngram.py --n 1000
"""
import argparse
import math

from ngram import NGram, TOKENIZED, evaluate, generate_events

N = 1000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=N)
    args = parser.parse_args()

    model = NGram(args.n)  # unsmoothed
    model.fit(TOKENIZED["train"], cross_sentences=True)
    # Train CE straight from the counts (same as evaluate() on the train events), so the
    # 999-token contexts aren't held in memory a second time as an event list
    points = sum(model.ctx.values())
    train_ce = -sum(count * math.log(count / model.ctx[c]) for (c, _), count in model.joint.items()) / points
    train_ppl = math.exp(train_ce)
    valid_ce, valid_unseen = evaluate(model, list(generate_events(TOKENIZED["valid"], args.n, cross_sentences=True)))

    print(f"n={args.n}  train points={points:,}  distinct contexts={len(model.ctx):,}")
    print(f"train ppl={train_ppl:.5f}  valid ppl={math.exp(valid_ce):.5f}  valid unseen={valid_unseen:.4f}")
    if train_ppl == 1.0:
        print(f"shattered: VC dimension >= {points:,}")


if __name__ == "__main__":
    main()
