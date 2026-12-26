# Day 2 — causal and multi-head attention

Run the standalone attention demonstration from the repository root:

    python day2/attention.py

The demo builds query, key and value projections with PyTorch linear layers. It computes scaled dot-product attention with a lower-triangular mask. It then repeats the example with one head and four heads and checks that changing future input characters cannot change earlier outputs.

The attention calculation uses tensor operations directly, so the score calculation, scaling, softmax and mask remain visible in the code. The full language model, training script and validation comparison arrive in the final stage.
