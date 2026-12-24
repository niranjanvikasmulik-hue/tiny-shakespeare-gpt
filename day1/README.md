# Day 1 — bigram baseline

Run from the repository root:

    python day1/train_bigram.py

The script downloads Tiny Shakespeare into data/ when needed. It builds a character vocabulary, splits the sequence into train and validation portions, and trains a table of next-character scores. It prints validation loss and a short sample every 100 steps.

The model has no attention and cannot use more than one preceding character. That makes it a baseline for the attention stages that follow.
