from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from collections.abc import Iterator
from typing import Protocol

from main import load_and_tokenize_dat, SOS

TOKENIZED, TOKEN_DICT, _ = load_and_tokenize_dat()
SOS_ID = TOKEN_DICT[SOS]
TARGET_IDS = [i for i in TOKEN_DICT.values() if i != SOS_ID]  # V-1 predictable tokens (<eos> included)
VOCAB_SIZE = len(TARGET_IDS)
ORDERS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20)  # This determines how many tokens are looked at, n-1 tokens of context plus the word being predicted
KS = (0.0, 0.0001, 0.001, 0.01, 0.1, 1.0)  # Smoothing constant k


def generate_events(sentences: list[list[int]], n: int, cross_sentences: bool = False) -> Iterator[tuple[tuple[int, ...], int]]:
    """Generate (context, target) training/evaluation events for an n-gram model. The loader already puts one <sos> at the start of each sentence, so only n-2 extra pads are needed.
    cross_sentences reads the split as one long stream (like rnn.py's batchify), so context runs across sentence boundaries.
    <sos> is never a target, same as rnn.py's ignore_index."""
    if cross_sentences:
        sentences = [[tok for sent in sentences for tok in sent]]
    pad = [SOS_ID] * max(n - 2, 0)
    first = max(n - 1, 1)  # index of first predicted token in the padded sequence
    for sent in sentences:
        seq = pad + sent
        for i in range(first, len(seq)):
            if seq[i] != SOS_ID:
                yield tuple(seq[i - (n - 1): i]), seq[i]
            
            
class LanguageModel(Protocol):
    def prob(self, c: tuple[int, ...], w: int) -> float: ...
    
    def seen(self, c: tuple[int, ...], w: int) -> bool: ...
    
    def n_params(self) -> int: ...


class NGram:
    """
    Count-based n-gram language model with optional add-k smoothing.

    The model is two count tables: how often each context occurs, and how often
    each (context, next word) pair occurs. "Training" is a single counting pass;
    there is no gradient descent.
    
    Args:
        n: Model order. Contexts are the previous n-1 tokens (n=1 is a unigram
            model with the empty context).
        k: Add-k smoothing constant. k=0 is unsmoothed maximum likelihood; k>0
            gives every word k pseudo-counts so no probability is zero. Can be
            changed after fitting without refitting.
        V: Number of predictable tokens (vocabulary size excluding <sos>), used
            in the smoothing denominator so probabilities sum to 1.
    """    
    def __init__(self, n: int, k: float = 0.0, V: int = VOCAB_SIZE):
        self.n, self.k, self.V = n, k, V
        self.ctx: Counter[tuple[int, ...]] = Counter()    # count(context)
        self.joint = Counter()  # count(context, word)

    def fit(self, sentences: list[list[int]], cross_sentences: bool = False) -> None:
        """Accumulate context and (context, word) counts from tokenized sentences."""
        for c, w in generate_events(sentences, self.n, cross_sentences):
            self.ctx[c] += 1
            self.joint[(c, w)] += 1

    def prob(self, c: tuple[int, ...], w: int) -> float:
        """Calculates conditional probability."""
        den = self.ctx.get(c, 0) + self.k * self.V
        if den == 0: # unseen context and no smoothing
            return 0.0
        return (self.joint.get((c, w), 0) + self.k) / den
    
    def seen(self, c: tuple[int, ...], w: int) -> bool:
        """True if this (context, word) pair appeared in the training data"""
        return (c, w) in self.joint

    def n_params(self) -> int:
        """Distinct stored (context, word) pairs: the n-gram's effective parameter count."""
        return len(self.joint)
    
    
class KneserNeyNGram():
    """Interpolated Kneser-Ney language model (Jurafsky & Martin, App. C, Eq. C.9-C.11)."""
    def __init__(self, n: int, V: int = VOCAB_SIZE):
        self.n, self.V = n, V
        self.num: dict[int, Counter] = {}    # num[j][(context, word)] -> c_KN
        self.den: dict[int, Counter] = {}    # den[j][context] -> sum over words of c_KN
        self.types: dict[int, Counter] = {}  # types[j][context] -> distinct words with c_KN > 0
        self.d: dict[int, float] = {}        # d[j] -> discount for order j
        
    def fit(self, sentences: list[list[int]], cross_sentences: bool = False) -> None:
        """Build count tables for orders 1..n. Replaces any previous fit."""
        # Highest order: raw counts.
        self.num = {self.n: Counter(generate_events(sentences, self.n, cross_sentences))}
        
        # Lower orders: continuation count = number of distinct left-extending words 
        for j in range(self.n - 1, 0, -1):
            cont = Counter()
            for (c, w) in self.num[j + 1]:
                cont[(c[1:], w)] += 1
            self.num[j] = cont
            
        # Per-order totals, follower type counts, and discounts
        for j, table in self.num.items():
            den = Counter()
            types = Counter()
            for (c, w), cnt in table.items():
                den[c] += cnt
                types[c] += 1
            self.den[j], self.types[j] = den, types
            n1 = sum(1 for cnt in table.values() if cnt == 1)
            n2 = sum(1 for cnt in table.values() if cnt == 2)
            self.d[j] = n1 / (n1 + 2 * n2) if (n1 + 2 * n2) > 0 else 0.0
    
    def prob(self, c: tuple[int, ...], w: int) -> float:
        """P_KN(w | c). Built bottom-up from the uniform distribution through orders 1..len(c)+1. An unseen context at some order passes the lower-order estimate through unchanged."""
        L = len(c)
        p = 1.0 / self.V
        for j in range(1, L + 2):
            ctx = c[L - (j - 1):]  # last j-1 tokens of the context
            den = self.den[j].get(ctx, 0)
            if den == 0:
                continue
            d = self.d[j]
            num = self.num[j].get((ctx, w), 0)
            lam = d * self.types[j][ctx] / den
            p = max(num - d, 0.0) / den + lam * p
        return p
    
    def seen(self, c: tuple[int, ...], w: int) -> bool:
        """True if the highest-order (context, word) pair occurred in training."""
        return (c, w) in self.num[self.n]
    
    def n_params(self) -> int:
        """Distinct highest-order pairs (same definition as NGram.n_params)."""
        return len(self.num[self.n])
    
    def n_params_total(self) -> int:
        """Distinct stored entries summed over all orders."""
        return sum(len(t) for t in self.num.values())
    
    
def evaluate(model: LanguageModel, event_list: list[tuple[tuple[int, ...], int]]) -> tuple[float, float]:
    """Mean NLL in nats per predicted token, and fraction of (context, word) events unseen in training.
    exp() of the first value is perplexity; it's directly comparable to log(valid_ppl) in the RNN script."""
    if not event_list:
        return math.nan, math.nan
    total, unseen = 0.0, 0
    for c, w in event_list:
        p = model.prob(c, w)
        total += -math.log(p) if p > 0 else math.inf
        if not model.seen(c, w):
            unseen += 1
    return total / len(event_list), unseen / len(event_list)


def make_row(
    label: str,
    n: int,
    k: float | None,
    model: LanguageModel, ev: dict[str, list[tuple[tuple[int, ...], int]]]
):
    """Evaluate one fitted model on train and valid, returning a dict of results for CSV output."""
    tr_ce, _ = evaluate(model, ev["train"])
    va_ce, va_unseen = evaluate(model, ev["valid"])
    row = dict(
        model=label,
        n=n,
        k=k,
        params=model.n_params(),
        train_ce=tr_ce,
        valid_ce=va_ce,
        valid_unseen=va_unseen
    )
    k_str = "-" if k is None else str(k)
    print(f"{label:<10} n={n:<2} k={k_str:<7} params={row['params']:>8} "
          f"train={tr_ce:.3f} valid={va_ce:.3f} unseen={va_unseen:.3f}")
    return row


def build(row: dict) -> LanguageModel:
    """Re-create (unfitted) the model described by a results row."""
    if row["model"] == "kneser-ney":
        return KneserNeyNGram(row["n"])
    return NGram(row["n"], row["k"])


def best_of(rows: list[dict]) -> dict | None:
    finite = [r for r in rows if math.isfinite(r["valid_ce"])]
    return min(finite, key=lambda r: r["valid_ce"]) if finite else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("ngram", "kneser-ney"), default="ngram", help="ngram = count-based with add-k (see --ks); kneser-ney = interpolated Kneser-Ney")
    parser.add_argument("--orders", type=int, nargs="+", default=ORDERS)
    parser.add_argument("--ks", type=float, nargs="+", default=None, help="add-k constants to sweep (only valid with --model ngram)")
    parser.add_argument("--out", default="ngram_results.csv")
    parser.add_argument("--cross-sentences", action="store_true", help="read each split as one continuous stream (like rnn.py's batchify)")
    args = parser.parse_args()
    if args.model == "kneser-ney" and args.ks is not None:
        parser.error("--ks cannot be used with --model=kneser-ney: Kneser-Ney has no k")
    ks = args.ks if args.ks is not None else KS
    cs = args.cross_sentences

    label = args.model
    print(f"Evaluating {label} models on train and valid sets...")

    rows = []
    for n in args.orders:
        ev = {s: list(generate_events(TOKENIZED[s], n, cs)) for s in ("train", "valid")}
        if args.model == "kneser-ney":
            model = KneserNeyNGram(n)
            model.fit(TOKENIZED["train"], cs)
            rows.append(make_row(label, n, None, model, ev))
        else:
            model = NGram(n)
            model.fit(TOKENIZED["train"], cs)
            for k in ks:
                model.k = k
                rows.append(make_row(label, n, k, model, ev))
            
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    best = best_of(rows)
    if best is None:
        print("No configuration had a finite valid CE; skipping the test-set evaluation.")
        return
    final = build(best)
    final.fit(TOKENIZED["train"], cs)
    test_ce, _ = evaluate(final, list(generate_events(TOKENIZED["test"], best["n"], cs)))
    print("best config", best, "test CE", test_ce, "test ppl", math.exp(test_ce))
    

if __name__ == "__main__":
    main()