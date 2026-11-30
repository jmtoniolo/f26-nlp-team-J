"""
John M Toniolo, Nov 30, 2026
python plot.py
"""
import re
import sys
import os
from pathlib import Path

import matplotlib.pyplot as plt

BASE_DIR = os.getcwd() + "/results/three_rerun/"
LOGS = ["rnn_12x2.log", "rnn_384x2.log", "rnn_2048x2.log"]
MODELS = ["12x2", "384x2", "2048x2"]

def read_log(path):
    epochs, train, valid = [], [], []

    with open(path) as f:
        for line in f:
            #                              cap-grp   .* zero or more, any char    [\d. gets digit or dot]
            reg_groups = re.search(r'epoch (\d+) done.*train ppl ([\d.]+).*valid ppl ([\d.]+)', line)
            if reg_groups:
                epochs.append(int(reg_groups.group(1)))
                train.append(float(reg_groups.group(2)))
                valid.append(float(reg_groups.group(3)))
    return epochs, train, valid


def main():
    for model, log in zip(MODELS, LOGS):
        epochs, train, valid = read_log(BASE_DIR + log)
        fig, ax = plt.subplots() 
        ax.plot(epochs, train, label="train")
        ax.plot(epochs, valid, label="validation")
        title = model + " RNN Perplexity"
        ax.set_title(title)
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.set_ylabel("perplexity")
        ax.legend()
        file_name = model + "_training_curve"
        fig.savefig(file_name+".png", dpi=500)
        plt.close(fig)

if __name__ == "__main__":
    main()
