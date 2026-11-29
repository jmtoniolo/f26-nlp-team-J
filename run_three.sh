#!/usr/bin/env bash
# Logs saved to results/three/<name>.log
# Just ./run_three.sh
set -euo pipefail  # stop on the first failure; pipefail so `| tee` doesn't hide a crash
cd "$(dirname "$0")"
if [ -f .venv/Scripts/activate ]; then source .venv/Scripts/activate; else source .venv/bin/activate; fi
mkdir -p results/three

# N-GRAM
# k=0 is unsmoothed (memorizes, unseen n-grams give infinite valid ppl), k=0.01 is add-k smoothed
for n in 1 3 6; do
    python3 -u ngram.py --model ngram --orders "$n" --ks 0 0.01 --cross-sentences \
        --out "results/three/ngram_n${n}.csv" | tee "results/three/ngram_n${n}.log"
done

# SHATTERING THE DATA
# One huge order, unsmoothed: every context is unique, so train ppl = 1 and the VC bound is printed
python3 -u shatter_ngram.py --n 1000 | tee results/three/shatter_ngram_n1000.log

# RNN
# Max hours set to ensure my EC2 instance isn't overbilled
python3 -u rnn.py --hidden 12   --layers 2 --lr 2.5 --max-hours 2  --save results/three/rnn_12x2   | tee results/three/rnn_12x2.log
python3 -u rnn.py --hidden 384  --layers 2 --lr 2.5 --max-hours 4  --save results/three/rnn_384x2  | tee results/three/rnn_384x2.log
python3 -u rnn.py --hidden 2048 --layers 2 --lr 2.5 --max-hours 8  --save results/three/rnn_2048x2 | tee results/three/rnn_2048x2.log

# sudo shutdown -h +5  # This is to stop my EC2 instance once all training is done. 
