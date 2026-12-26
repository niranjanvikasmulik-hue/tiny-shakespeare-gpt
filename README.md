# Tiny Shakespeare GPT, built in three days

A from-scratch character language model in PyTorch. This repository will grow one runnable stage per day.

| Day | Stage | Release |
| --- | --- | --- |
| 1 | Bigram baseline | Published December 24, 2026 |
| 2 | Single-head and multi-head causal attention | Published |
| 3 | Stacked GPT, sampling, tests and measured results | Next stage |

## Day 1 — bigram

The baseline predicts the next character using only the current character. It downloads the Tiny Shakespeare training text the first time it runs, maps characters to integer IDs and prints validation loss and sample text during training.

Install PyTorch using requirements.txt, then run:

    python day1/train_bigram.py

The default run trains for 500 steps. Use --help to see options. Training data and checkpoints are written under data/ and runs/, both ignored by Git.

The dataset is from Karpathy’s Tiny Shakespeare file: https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt

## What comes next

Day 2 adds masked causal self-attention, first with one head and then with multiple heads. Run `python day2/attention.py` for the demonstration.

Day 3 will stack transformer blocks, add sampling controls, and publish evaluation results and tests.

This is a small teaching model. It demonstrates the decoder-only attention pattern used by modern language models, with a much smaller dataset and parameter count.
