# Walk through the model

## 1. Characters become numbers

Open `tinygpt/data.py`. The vocabulary sorts the distinct characters and assigns each an integer. A batch contains an input window and the same window shifted one character forward. For example, `hello` can supply `hell` as input and `ello` as targets.

The 90/10 split keeps the end of the text for validation. Random windows are drawn separately from each split.

## 2. The bigram baseline

In `BigramLM`, an embedding table holds one row per character and one score per possible next character. Cross-entropy compares those scores with the actual next characters. The model has no access to earlier context.

Train with `python -m tinygpt.train --model bigram --steps 500 --sample-interval 0`. Inspect `runs/bigram/metrics.json` and generate with `python -m tinygpt.generate runs/bigram/best.pt`.

## 3. Causal attention

In `CausalSelfAttention`, each input vector is projected into a query, key and value. The query at each position scores the keys at visible positions. Scores are divided by the square root of the head size, then a triangular mask hides future positions. Softmax converts the remaining scores to weights. A weighted sum of the values gives the attention output.

The `single` stage uses one head. The `multi` stage splits the projected channels into several heads, computes attention for each head, then combines their outputs through a learned projection. Both stages include a residual connection and layer normalization.

## 4. Stack decoder blocks

Each `Block` adds attention to its input, then adds a feed-forward network. Layer normalization is applied before each sublayer. The final projection produces one score per character at every position. During training, the model predicts all positions in a window in parallel.

At generation time, the model selects the next character from the final position, appends it, and repeats. The context is cropped to `block_size` characters when needed.

## 5. Inspect learning

Open `runs/shakespeare/metrics.json` and `runs/shakespeare/samples.txt` to compare loss with generated text. The continuation is recorded in `runs/finetuned/`. Validation loss measures prediction quality on held-out windows. Samples also depend on the sampling settings and seed.

Try increasing `--n-layer` or reducing `--block-size` in a new output directory. For a fair experiment, hold the dataset, seed, batch size and evaluation settings fixed, and record the training budget.

## 6. Change the sampling settings

Run `python -m tinygpt.compare runs/finetuned/best.pt --prompt "ROMEO:"` to see three settings side by side. Temperature changes the spread of the distribution. Top-k keeps only the highest-scoring candidates before sampling. Use `--setting 0.6:10 --setting 1.0:none` to choose two columns.
