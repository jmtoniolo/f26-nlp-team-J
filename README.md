# f26-nlp-team-J

Word-level language models on the Penn Treebank (PTB) corpus, compared by cross-entropy and perplexity:
 
- **N-grams:** count-based models with add-k smoothing or interpolated Kneser-Ney, swept over model order.
- **Shattering demo:** an unsmoothed, very high-order n-gram that memorizes its training data (train perplexity 1).
- **RNN:** a PyTorch RNN language model (configurable hidden size and layers) trained with plain SGD, gradient clipping, and truncated BPTT. It reads the data as one continuous stream, trains until a target validation loss or a time limit, and reports validation/test perplexity and next-token accuracy.

## Repo structure

```
.
├── main.py              # Data loading and tokenization (load_and_tokenize_dat, SOS)
├── ngram.py             # N-gram models + order/smoothing sweep
├── shatter_ngram.py     # Memorization ("shattering") demo at one very high order
├── rnn.py               # RNN language model
├── run_three.sh         # Runs every experiment in the report (bash)
├── data/                # Not tracked; PTB files are downloaded here automatically
├── results/             # Not tracked; logs and CSVs land here
└── requirements.txt     # Project dependencies
```

`data/` and `results/` are git-ignored, so a fresh clone won't have them. `data/` is created on first run; `results/three/` is created by the run scripts.

## Setup

Python virtual environment in `.venv`:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows Git Bash: source .venv/Scripts/activate
```

`requirements.txt` installs `torch` and `numpy`. It points pip at PyTorch's CPU-only wheel index, which is smaller and fine for the n-gram scripts. To use GPUs (e.g. for `rnn.py` on an EC2 GPU instance), delete the `--extra-index-url` line at the top of `requirements.txt` before installing. `main.py` imports torch at module level, so every script needs it, even the n-gram ones.

## Data
 
On first run, `main.py` downloads `ptb.{train,valid,test}.txt` from [wojzaremba/lstm](https://github.com/wojzaremba/lstm/tree/master/data) into `data/`. The files are one sentence per line, with rare words already replaced by `<unk>`.
 
Tokenization (`load_and_tokenize_dat()`): each sentence becomes `<sos> w1 ... wn <eos>`, and words map to integer IDs built from the training split only. IDs are shuffled with a fixed seed (`TOKEN_SEED = 2049`) so every team member gets identical IDs. **Do not change the seed**: the hard-coded spot checks in `main.py` depend on it.

## Usage

### `main.py`
 
Checks that PyTorch and your device (CPU/CUDA) work, then tokenizes the data and asserts that a few training sentences match hard-coded expected token IDs.
 
```bash
python main.py
```
 
It prints `All data checks passed` on success and raises an assertion error on a mismatch. Importing from it (as `ngram.py` does) doesn't run any of this.

### `ngram.py`

Fits n-gram models on the train split, evaluates on train and valid, writes a CSV, then evaluates the best config (lowest finite validation cross-entropy) on test.

```bash
python -u ngram.py --model ngram --orders 1 3 6 --ks 0 0.01 --cross-sentences --out results/ngram.csv
python -u ngram.py --model kneser-ney --orders 1 3 6 --cross-sentences --out results/kn.csv
```

| Flag | Meaning |
|---|---|
| `--model` | `ngram` (count-based, add-k; default) or `kneser-ney` |
| `--orders` | Model orders to sweep (default: 1 2 3 4 5 6 8 10 12 16 20) |
| `--ks` | Add-k constants to sweep; `ngram` only (default: 0, 0.0001, 0.001, 0.01, 0.1, 1) |
| `--cross-sentences` | Read each split as one continuous stream, matching `rnn.py`'s batchify |
| `--out` | CSV path (default: `ngram_results.csv`) |

Output columns: `model, n, k, params, train_ce, valid_ce, valid_unseen`. Cross-entropy is in nats per token; `exp()` gives perplexity. `k=0` is unsmoothed, so unseen n-grams give infinite validation perplexity. If no config has a finite validation CE, the test step is skipped.

### `shatter_ngram.py`

Fits one unsmoothed n-gram at a very high order. If every training context is unique, train perplexity is exactly 1 and the script prints a VC-dimension lower bound equal to the number of training points.

```bash
python -u shatter_ngram.py --n 1000
```

Memory-heavy: each context is an (n-1)-token tuple, so RAM grows with n times the number of training tokens. Lower `--n` if it runs out of memory; the result holds as long as contexts stay unique.

### `rnn.py`

Trains an RNN language model on the train split, keeps the epoch with the best validation perplexity, then evaluates it on test once at the end.

```bash
python -u rnn.py --hidden 384 --layers 2 --lr 2.5 --max-hours 4 --save results/rnn_384x2
```

| Flag | Meaning |
|---|---|
| `--hidden` | Hidden dimension size, also used as the embedding size (default: 200) |
| `--layers` | Number of RNN layers (default: 1) |
| `--lr` | Starting SGD learning rate. The learning rate is halved when train perplexity stops improving (default: 0.2) |
| `--target-loss` | Stop once valididation loss drops below this (default: 0.01) |
| `--max-hours` | Estimated epoch time is the time of the last epoch. If the next epoch's estimated time would exceed the max hours we do not proceed. (default: 1.0) |
| `--save` | Saves models to disc. We save the final epoch model and the best epoch model (using validaiton ppl) as `<prefix>_final.pt` and `<prefix>_best.pt` respectively |

### Run scripts

`run_three.sh` runs the n-gram sweeps (orders 1, 3, 6) and the shattering demo, saving logs and CSVs to `results/three/`:

```bash
./run_three.sh
```
