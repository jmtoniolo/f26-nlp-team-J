from __future__ import annotations

import csv
import math
from collections import Counter
from collections.abc import Iterator
from typing import Protocol

from main import load_and_tokenize_dat, SOS

TOKENIZED, TOKEN_DICT, _ = load_and_tokenize_dat()
SOS_ID = TOKEN_DICT[SOS]
target_ids = [i for i in TOKEN_DICT.values() if i != SOS_ID]  # V-1 predictable tokens (<eos> included)
VOCAB_SIZE = len(target_ids)
ORDERS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20)  # This determines how many tokens are looked at, n-1 tokens of context plus the word being predicted
KS = (0.0, 0.0001, 0.001, 0.01, 0.1, 1.0)  # Smoothing constant k


def generate_events(sentences: list[list[int]], n: int) -> Iterator[tuple[tuple[int, ...], int]]:
    """Generate (context, target) training/evaluation events for an n-gram model. The loader already puts one <sos> at the start of each sentence, so only n-2 extra pads are needed."""
    pad = [SOS_ID] * max(n - 2, 0)
    first = max(n - 1, 1)  # index of first predicted token in the padded sequence
    for sent in sentences:
        seq = pad + sent
        for i in range(first, len(seq)):
            yield tuple(seq[i - (n - 1): i]), seq[i]
            
            
class LanguageModel(Protocol):
    def prob(self, c: tuple[int, ...], w: int) -> float:
        pass
    
    def seen(self, c: tuple[int, ...], w: int) -> float:
        pass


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

    def fit(self, sentences: list[list[int]]) -> None:
        """Accumulate context and (context, word) counts from tokenized sentences."""
        for c, w in generate_events(sentences, self.n):
            self.ctx[c] += 1
            self.joint[(c, w)] += 1

    def prob(self, c: tuple[int, ...], w: int) -> float:
        """Calculates conditional probability."""
        den = self.ctx.get(c, 0) + self.k * self.V
        if den == 0: # unseen context and no smoothing
            return 0.0
        return (self.joint.get((c, w), 0) + self.k) / den
    
    def seen(self, c: tuple[int, ...], w: int):
        """True if this (context, word) pair appeared in the training data"""
        return (c, w) in self.joint

    def n_params(self) -> int:
        """Distinct stored (context, word) pairs: the n-gram's effective parameter count."""
        return len(self.joint)
    
    
class KneserNeyNGram():
    """Interpolated Kneser-Ney language model (Jurafsky & Martin, App. C, Eq. C.9-C.11)."""
    def __init__(self, n: int, V: int = VOCAB_SIZE):
        self.n, self.V = n, V
        
    def fit(self, sentences: list[list[str]]) -> None:
        pass
    
    def prob(self, c: tuple[int, ...], w: int) -> float:
        pass
    
    def seen(self, c: tuple[int, ...], w: int) -> bool:
        pass
    
    def n_params(self) -> int:
        pass
    
    
def evaluate(model: NGram, event_list: list[tuple[tuple[int, ...], int]]) -> tuple[float, float]:
    """Mean NLL in nats per predicted token, and fraction of (context, word) events unseen in training.
    exp() of the first value is perplexity; it's directly comparable to log(valid_ppl) in the RNN script."""
    total, unseen = 0.0, 0
    for c, w in event_list:
        p = model.prob(c, w)
        total += -math.log(p) if p > 0 else math.inf
        if not model.seen(c, w):
            unseen += 1
    return total / len(event_list), unseen / len(event_list)


def main():
    rows = []
    for n in ORDERS:
        model = NGram(n)
        model.fit(TOKENIZED["train"])
        ev = {s: list(generate_events(TOKENIZED[s], n)) for s in ("train", "valid")}  # test intentionally excluded

        for k in KS:
            model.k = k
            tr_ce, _ = evaluate(model, ev["train"])
            va_ce, va_unseen = evaluate(model, ev["valid"])
            rows.append(dict(n=n, k=k, params=model.n_params(), train_ce=tr_ce, valid_ce=va_ce, valid_unseen=va_unseen))
            print(f"n={n} k={k:<5} params={model.n_params():>8} "
                f"train={tr_ce:.3f} valid={va_ce:.3f} unseen={va_unseen:.3f}")
    
    with open("ngram_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
        
    best = min((r for r in rows if math.isfinite(r["valid_ce"])), key=lambda r: r["valid_ce"])
    final = NGram(best["n"], best["k"]); final.fit(TOKENIZED["train"])
    test_ce, _ = evaluate(final, list(generate_events(TOKENIZED["test"], best["n"])))
    print("best config", best, "test CE", test_ce, "test ppl", math.exp(test_ce))
    

if __name__ == "__main__":
    main()