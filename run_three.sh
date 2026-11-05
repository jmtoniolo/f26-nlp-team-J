#!/usr/bin/env bash
# Logs saved to results/three/<name>.log
# Just ./run_three.sh
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p results/three

# N-GRAM
# n-gram, k=0 is unsmoothed (memorizes, unseen n-grams give infinite valid ppl), k=0.01 is add-k smoothed
python3 -u ngram.py --orders 1 --ks 0 0.01 --out results/three/ngram_n1.csv | tee results/three/ngram_n1.log
python3 -u ngram.py --orders 3 --ks 0 0.01 --out results/three/ngram_n3.csv | tee results/three/ngram_n3.log
python3 -u ngram.py --orders 6 --ks 0 0.01 --out results/three/ngram_n6.csv | tee results/three/ngram_n6.log
# for shattering the data
python3 -u shatter_ngram.py --n 1000 | tee results/three/shatter_ngram_n1000.log

# RNN
# Max hours set to ensure my EC2 instance isn't overbilled
python3 -u rnn.py --hidden 12   --layers 2 --lr 2.5 --max-hours 2  --save results/three/rnn_12x2 | tee results/three/rnn_12x2.log
python3 -u rnn.py --hidden 384  --layers 2 --lr 2.5 --max-hours 4  --save results/three/rnn_384x2 | tee results/three/rnn_384x2.log
python3 -u rnn.py --hidden 2048 --layers 2 --lr 2.5 --max-hours 12 --save results/three/rnn_2048x2 | tee results/three/rnn_2048x2.log

sudo shutdown -h +5  # This is to stop my EC2 instance once all training is done. 
