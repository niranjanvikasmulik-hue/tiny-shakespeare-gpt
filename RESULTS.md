# Training results

The models were trained on Tiny Shakespeare with Python 3.11 and PyTorch 2.12.1 on CPU. The full validation split contains 111,539 next-character targets. Loss is measured in nats per target.

| Model | Parameters | Training steps | Full validation loss |
| --- | ---: | ---: | ---: |
| Bigram | 4,225 | 500 | 2.5077 |
| Single-head attention | 55,968 | 400 | 2.2425 |
| Multi-head attention | 55,968 | 400 | 2.1849 |
| GPT | 353,472 | 2,500 | 1.7134 |
| GPT, continued training | 353,472 | 2,500 + 3,000 | 1.6341 |

The GPT continuation starts from the best first-run checkpoint and uses a fresh AdamW optimizer with a lower peak learning rate. The stages have different training budgets, so the table shows the results of these runs.

Training selected checkpoints using eight fixed validation batches of 32 windows of 64 characters. On those batches, GPT validation loss fell from 4.2124 at initialization to 1.6243 after continuation. The table uses a separate evaluation over every target in the held-out split.

![Training and validation loss across both GPT runs](runs/learning-curve.svg)

## Generated text

This excerpt comes from the continued checkpoint with prompt `ROMEO:`, temperature 0.7, top-k 10 and seed 1337. The full output is in [example.txt](runs/finetuned/example.txt). The small model often misspells words and loses grammatical coherence.

```text
ROMEO:
The may thee, we have not bage we are
Thought my fear true to some in the best.

KING RICHARD III:
Thy more shall so lay move to present of heart
```

See the [side-by-side sampling comparison](runs/finetuned/sampling-comparison.txt) and [training samples](runs/shakespeare/samples.txt). Each run also includes its metrics and full-split evaluation under `runs/`.

## Resume line

Built and trained a 0.353M-parameter character-level transformer from scratch in PyTorch, reducing sampled validation loss from 4.2124 to 1.6243 nats and generating Shakespeare-style dialogue.
