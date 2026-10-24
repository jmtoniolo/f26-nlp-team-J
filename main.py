"""
JMT
Usage:
python3 ./main.py
"""
import torch

import os
import random
import urllib.request

# ==============================================================================================================
# DATA LOADING TOOLS ===========================================================================================
DATA_URL = "https://raw.githubusercontent.com/wojzaremba/lstm/master/data/"
DATA_DIR = os.path.join(os.path.dirname(__file__), "data") # cwd + 'data' *don't put this in git
SPLITS = ["train", "valid", "test"]
TOKEN_SEED = 2049 # Arbitrarily chosen; shuffles token IDs. Never change it, every team member's IDs depend on it

# Unknown, Start-of-Sentence, End-of-Sentence
UNK = "<unk>"
SOS = "<sos>"
EOS = "<eos>"

def download_data():
    """
    Read the data from disc, or if its not there download it and write to disc.

    Either way return the data, its just the words. Not tokenized in this function.

    NOTES: The data is one sentence per line. Rare words already called <unk> so whatever we tokenize 
           <unk> as will be universal across the dataset.

    RETURNS: We strip so each row (each row is a sentence in ptb) is just the sentence example 'cat in the hat'
             with no periods or anything. 
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    dat = {}
    for split in SPLITS:
        path = os.path.join(DATA_DIR, f"ptb.{split}.txt")
        if not os.path.exists(path):
            urllib.request.urlretrieve(f"{DATA_URL}ptb.{split}.txt", path)
        with open(path) as f:
            dat[split] = [line.strip() for line in f if line.strip()]
    return dat

def build_token_dict(sentences):
    """
    Builds a dictionary that makes any word we know (anything in our training vocab)
    to a unique token ID.

    NOTES: The shuffle uses the fixed TOKEN_SEED so any user running this lib
           gets the same randomized token so our results can be repeatable

    RETURNS: Returns a dictionary, so you can do token_dict[<your word] and get the token ID
    """
    unique_word_set = {word for sentence in sentences for word in sentence.split()} | {SOS} | {EOS} # We don't add UNK, its already in the corpus and will get tokenized
    unique_word_set = sorted(unique_word_set)
    #make a list of IDs
    token_list = (list(range(len(unique_word_set))))

    #randomize, I don't want word order to impart any information into the tokens
    random.Random(TOKEN_SEED).shuffle(token_list)
    
    return dict(zip(unique_word_set, token_list))

def tokenize(sentences, token_table):
    """
    Given a list of sentences, turn each known word into a token; unknown become <unk>
    """
    # split sentence by whitespace, lets add a start/end of sentence tag (<sos> <eos>)
    tokenized_sentences = [ 
        [token_table[SOS]] + [token_table.get(word, token_table[UNK]) for word in sentence.split() ] + [token_table[EOS]]
        for sentence in sentences]

    return tokenized_sentences

def load_and_tokenize_dat():
    """
    Gives you tokenized data for all splits, and the token_dict we learned
    from training data only. Also returns the raw sentences (dat) so we can check the tokenizing.
    """
    dat = download_data()
    token_dict = build_token_dict(dat["train"])
    tokenized_data = {split: tokenize(dat[split], token_dict) for split in SPLITS}

    return tokenized_data, token_dict, dat

"""
Hard coded correct answers for our spot check to ensure team members get same tokenized output for repeatability
"""
FIRST_CHECK_ANSWER = [3178, 1791, 5133, 2006, 9599, 2693, 5222, 7653, 6044, 3540, 4031, 1128, 5358, 6539, 5481, 5052, 6448, 5691, 6064, 9893, 5339, 9062, 2075, 6322, 9937, 8606]
MID_CHECK_ANSWERS = [3178, 239, 124, 1187, 4556, 2430, 6561, 5271, 265, 8331, 3295, 1432, 8289, 8260, 6965, 2604, 6346, 6346, 681, 6346, 6346, 8606]
LAST_CHECK_ANSWERS = [3178, 3811, 6586, 8748, 8289, 8260, 2360, 4373, 4440, 6863, 7428, 711, 4062, 3068, 1353, 3295, 5973, 4373, 1493, 7777, 829, 3193, 2604, 3151, 2975, 8606]

def quick_inspect(tokenized_data):
    """
    Sanity check the data with asserts, then print a few sentences so we can visually inspect them.

    Always print the same sentences so team members can compare
    """

    # Same IDs as everyone else on the team? (only holds for TOKEN_SEED = 2049)
    train = tokenized_data["train"]
    FIRST_CHECK = 0
    MID_CHECK = 42
    LAST_CHECK = len(train) - 1
    assert train[FIRST_CHECK] == FIRST_CHECK_ANSWER, "first-check tokens do not match hard coded answers"
    assert train[MID_CHECK] == MID_CHECK_ANSWERS, "mid-check tokens do not match hard coded answers"
    assert train[LAST_CHECK] == LAST_CHECK_ANSWERS, "last-check tokens do not match hard coded answers"

    print("All data checks passed")
    print(train[FIRST_CHECK])
    print(train[MID_CHECK])
    print(train[LAST_CHECK])
# End DATA LOADING TOOLS section =================================================================================
# ================================================================================================================

def device_check():
    """
    Quick sanity check, just ensures we can load an available device if it exists. Does a simple torch dot product.
    """
    print(f"torch version: {torch.__version__}")
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"

    print(f"device: {device}")

    x = torch.rand(3, 3, device=device)
    print(x @ x.T) #quick check to make sure device check and torch and numpy are working as expected

def main():
    # Check we can load the gpu if its available
    device_check()

    # load the token, get tokenized data, the token dictionary we learned, and the original sentence data
    tokenized_data, token_dict, dat = load_and_tokenize_dat()

    # Checks a few of our training data tokenized sentences to make sure they match our source of truth.
    # This ensures our randomized token function produces repeatable results for all team members.
    # Hard assert upon failure; prints some info; no return code. 
    quick_inspect(tokenized_data)
    
    # TODO, train an n-gram or rnn here with our data. 
    

if __name__ == "__main__":
    main()
