# Tiny Shakespeare GPT

A character language model built from scratch in PyTorch, released in three stages.

| Stage | Contents |
| --- | --- |
| [Day 1](day1/README.md) | Bigram baseline and character encoding |
| [Day 2](day2/README.md) | Single-head and multi-head causal attention |
| Day 3 | Stacked GPT, sampling, evaluation and training results |

## Quick start

Use Python 3.10 or newer from the repository root.

    python -m pip install -r requirements.txt
    python -m tinygpt.generate runs/finetuned/best.pt --prompt "ROMEO:" --temperature 0.7 --top-k 10
    python -m tinygpt.compare runs/finetuned/best.pt --prompt "ROMEO:"

The trained checkpoint is included. Generated dialogue can contain misspellings and grammatical errors.

## Train from scratch

Download the [Tiny Shakespeare text](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) first.

    python -m tinygpt.download
    python -m tinygpt.train --model bigram --steps 500 --sample-interval 0
    python -m tinygpt.train --model single --steps 400 --sample-interval 0
    python -m tinygpt.train --model multi --steps 400 --sample-interval 0
    python -m tinygpt.train --model gpt --steps 2500 --out-dir runs/shakespeare
    python -m tinygpt.train --model gpt --init-checkpoint runs/shakespeare/best.pt --steps 3000 --lr 0.0015 --seed 2024 --eval-seed 1339 --out-dir runs/finetuned

Training overwrites checkpoints in its output directory. Choose a different --out-dir to preserve the included checkpoint. The default GPT has 353,472 parameters and prints samples every 200 steps.

## Explore

- [Training results](RESULTS.md) include validation losses, generated text and a learning curve.
- [Model walkthrough](LESSONS.md) explains the architecture.
- [Sampling comparison](runs/finetuned/sampling-comparison.txt) shows temperature and top-k settings side by side.
- Train on your own UTF-8 text with python -m tinygpt.train --text my_text.txt --out-dir runs/my-text. Reduce --block-size for short files.

The code is a compact decoder-only teaching model. The transformer paper describes an encoder-decoder architecture. Modern chat systems can include additional training and system components.
