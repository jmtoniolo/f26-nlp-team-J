"""
Run: python3 -u shatter_ngram.py --n 1000
"""
import argparse
import math

from ngram import NGram, TOKENIZED, generate_events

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
    if points == 0:
        raise SystemExit("Train split produced no events; nothing to evaluate.")
    train_ce = -sum(count * math.log(count / model.ctx[c]) for (c, _), count in model.joint.items()) / points
    train_ppl = math.exp(train_ce)
    
    # Valid CE streamed event by event, so the validation event list is never materialized
    total, unseen, n_valid = 0.0, 0, 0
    for c, w in generate_events(TOKENIZED["valid"], args.n, cross_sentences=True):
        p = model.prob(c, w)
        total += -math.log(p) if p > 0 else math.inf
        unseen += not model.seen(c, w)
        n_valid += 1
    valid_ce = total / n_valid if n_valid else math.nan
    valid_unseen = unseen / n_valid if n_valid else math.nan

    print(f"n={args.n}  train points={points:,}  distinct contexts={len(model.ctx):,}")
    print(f"train ppl={train_ppl:.5f}  valid ppl={math.exp(valid_ce):.5f}  valid unseen={valid_unseen:.4f}")
    
    # This claim is stricter than train_ppl = 1.0, as unique contexts imply ppl = 1
    if len(model.ctx) == points:
        print(f"shattered: every context is unique, VC dimension >= {points:,}")


if __name__ == "__main__":
    main()
