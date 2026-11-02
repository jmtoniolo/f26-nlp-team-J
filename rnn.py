"""
Reuses the data loading from main.py, so the token IDs match the rest of the team.
Used as a reference: https://github.com/pytorch/examples/tree/main/word_language_model

loss is in perplexity so [1, inf]
Run: python rnn_example.py --max-hours 2 --target-loss 5.0
"""
import copy
import math
import argparse
import time

import torch
import torch.nn as nn

from main import load_and_tokenize_dat, SOS

WEIGHT_SEED = 2049  # initial rnn random weight values
HIDDEN_DIM = 200
NUM_LAYERS = 1
BATCH_SIZE = 20 # see batchify, parallelizes training 
SEQ_LEN = 35  # how many time steps we backprop through before cutting the graph (truncated BPTT)
LR = .2  # regular SGD, no need for that fancy adam thing, stick between 1-20 or 30 for a little recklessly fast
CLIP = 0.25  # max gradient norm; vanilla RNNs are prone to exploding gradients. With SGD the biggest
             # possible step is LR * CLIP, so lower CLIP if you raise LR
LR_FACTOR = 0.5  # halve the LR when train ppl stops improving (train, not valid, so it helps memorizing)
LR_PATIENCE = 1  # epochs without improvement before halving
MIN_LR = 0.001
TARGET_LOSS = 0.01  # stop once validation loss (avg nats per token, = ln(valid ppl)) drops below this
MAX_HOURS = 1.0  # stop before this much training time, whether or not TARGET_LOSS was reached

def batchify(sentences, batch_size):
    """
    Make one long list of tokens, concat all sentences (the <sos>/<eos> tags stay in so the 
    model still knows sentence boundareis) then make batch size rows, now you have a grid. 
    
 ->   [[word1, word2, word3]
    [word4, word5, word6]] ->

    RETURNS: tensor of shape (batch_size, n_steps).
    """
    stream = torch.tensor([tok for sentence in sentences for tok in sentence], dtype=torch.long)
    n_steps = len(stream) // batch_size
    return stream[: n_steps * batch_size].view(batch_size, n_steps)


def chunks(data):
    """
    Yield gives us part of a pair x, y
    """
    for i in range(0, data.size(1) - 1, SEQ_LEN):
        seq = min(SEQ_LEN, data.size(1) - 1 - i)
        # i+1 gives you the next word so our models
        # logits at time step 't' get compared to the word 
        # at 't+1', which is the next word anyway. 
        yield data[:, i : i + seq], data[:, i + 1 : i + 1 + seq] 



def detach(hidden):
    """
    Stops backprop from running through the whole sequence as you compute, we only want
    to keep hidden states for up to our SEQ_LEN.     

    nn.LSTM's hidden state is a tuple (h, c)
    nn.RNN's is a single tensor
    This detches either/both in case we deside to try an LSTM
    """
    if hidden is None:
        return None
    if isinstance(hidden, tuple):
        return tuple(h.detach() for h in hidden)
    return hidden.detach()


class RNNLM(nn.Module):
    """token IDs -> embeddings -> RNN -> scores over the whole vocab for the next token"""

    def __init__(self, vocab_size, hidden=HIDDEN_DIM, layers=NUM_LAYERS):
        super().__init__()
        # Embedding is as wide as the hidden layer, so a small model is small all the way through
        self.embed = nn.Embedding(vocab_size, hidden) # Takes entire vocab and learns an embedding in d^hidden
        # Can use nn.RNN or nn.LSTM, everything else stays same
        # self.rnn = nn.LSTM(hidden, hidden, layers, batch_first=True)
        self.rnn = nn.RNN(hidden, hidden, layers, batch_first=True)
        self.out = nn.Linear(hidden, vocab_size)

    def forward(self, x, hidden=None):
        emb = self.embed(x)
        output, hidden = self.rnn(emb, hidden)
        logits = self.out(output)
        return logits, hidden


def train_epoch(model, data, optimizer, criterion, vocab_size):
    model.train()
    hidden = None
    n_chunks = (data.size(1) - 1 + SEQ_LEN - 1) // SEQ_LEN
    for step, (x, y) in enumerate(chunks(data)):
        hidden = detach(hidden)
        logits, hidden = model(x, hidden)
        loss = criterion(logits.reshape(-1, vocab_size), y.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        optimizer.step()

        if step % 200 == 0:
            print(f"  step {step:5d}/{n_chunks}  loss {loss.item():.3f}  ppl {math.exp(loss.item()):8.2f}")


@torch.no_grad()
def perplexity(model, data, criterion, vocab_size, ignore_id):
    """
    e^(average negative log-likelihood per predicted token), and actual accuracy: the share of
    tokens where the highest scoring word is the actual next word. PPL may never be close to 1
    but our most probable word could still be correct.
    """
    model.eval()
    hidden = None
    total_nll, total_tokens, total_correct = 0.0, 0, 0
    for x, y in chunks(data):
        logits, hidden = model(x, hidden)
        total_nll += criterion(logits.reshape(-1, vocab_size), y.reshape(-1)).item()
        counted = y != ignore_id
        total_tokens += counted.sum().item()
        total_correct += ((logits.argmax(-1) == y) & counted).sum().item()
    # average ce (sum of all ce residuals divided by sample count) taken as exponent of e to get out of log space
    return math.exp(total_nll / total_tokens), total_correct / total_tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-loss", type=float, default=TARGET_LOSS)
    parser.add_argument("--max-hours", type=float, default=MAX_HOURS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--hidden", type=int, default=HIDDEN_DIM)
    parser.add_argument("--layers", type=int, default=NUM_LAYERS)
    parser.add_argument("--save", help="path prefix, writes <prefix>_final.pt and <prefix>_best.pt (best valid) weights")
    args = parser.parse_args()

    torch.manual_seed(WEIGHT_SEED) # To make weights always init the same,
                                   # gpus need another setting though, so don't
                                   # trust this for gpus
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenized_data, token_dict, _ = load_and_tokenize_dat()
    vocab_size = len(token_dict) # How many unique words we have.
    sos_id = token_dict[SOS] # Start of sentence, we count eos but not sos for perplexity because Jurafsky & Martin section 3.2.1

    # DATA TO DEVICE HERE - do it once

    data = {split: batchify(tokenized_data[split], BATCH_SIZE).to(device) for split in tokenized_data}

    # MODEL TO DEVICE HERE - do it once

    model = RNNLM(vocab_size, args.hidden, args.layers).to(device)
    print(f"hidden={args.hidden} layers={args.layers} lr={args.lr}  params={sum(p.numel() for p in model.parameters()):,}")
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=LR_FACTOR, patience=LR_PATIENCE, min_lr=MIN_LR)
    # Predicting <sos> right after <eos> always p(1) it inflates the accuracy
    train_criterion = nn.CrossEntropyLoss(ignore_index=sos_id)
    eval_criterion = nn.CrossEntropyLoss(ignore_index=sos_id, reduction="sum")

    # Validation picks the best epoch; test is only touched once, at the very end.
    best_valid, best_state = float("inf"), None
    max_seconds = args.max_hours * 3600
    train_start = time.time()
    epoch = 0
    while True:
        epoch += 1
        start = time.time()
        print(f"epoch {epoch}")
        train_epoch(model, data["train"], optimizer, train_criterion, vocab_size)
        train_ppl, train_acc = perplexity(model, data["train"], eval_criterion, vocab_size, sos_id)  # full pass, so it's comparable to valid
        valid_ppl, valid_acc = perplexity(model, data["valid"], eval_criterion, vocab_size, sos_id)
        valid_loss = math.log(valid_ppl)  # perplexity = e^loss, so loss = ln(perplexity)
        epoch_seconds = time.time() - start
        print(f"epoch {epoch} done in {epoch_seconds:.0f}s  lr {optimizer.param_groups[0]['lr']:g}  "
              f"train ppl {train_ppl:.2f}  valid loss {valid_loss:.3f}  valid ppl {valid_ppl:.2f}  "
              f"train acc {train_acc:.4%}  valid acc {valid_acc:.4%}")
        scheduler.step(train_ppl)
        if valid_ppl < best_valid:
            best_valid, best_state = valid_ppl, copy.deepcopy(model.state_dict())

        if valid_loss < args.target_loss:
            print(f"stopping: valid loss below target {args.target_loss}")
            break
        # Stop if another epoch (assumed as long as this one) would run past the deadline,
        # rather than finding out we're over only after it finishes.
        elapsed = time.time() - train_start
        if elapsed + epoch_seconds > max_seconds:
            print(f"stopping: another epoch would exceed {args.max_hours}h ({elapsed / 3600:.2f}h used)")
            break

    if args.save:
        torch.save(model.state_dict(), f"{args.save}_final.pt")  # end of training, the most memorized
        torch.save(best_state, f"{args.save}_best.pt")
    model.load_state_dict(best_state)
    test_ppl, test_acc = perplexity(model, data["test"], eval_criterion, vocab_size, sos_id)
    print(f"best valid ppl {best_valid:.2f}  test ppl {test_ppl:.2f}  test acc {test_acc:.4%}")


if __name__ == "__main__":
    main()
