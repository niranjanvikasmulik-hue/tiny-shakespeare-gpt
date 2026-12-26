"""A from-scratch single-head or multi-head causal attention demonstration."""

import torch
from torch import nn
from torch.nn import functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, channels=64, heads=1, block_size=32, dropout=0.0):
        super().__init__()
        if channels % heads:
            raise ValueError("channels must be divisible by heads")
        self.channels = channels
        self.heads = heads
        self.head_size = channels // heads
        self.block_size = block_size
        self.qkv = nn.Linear(channels, 3 * channels, bias=False)
        self.projection = nn.Linear(channels, channels)
        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)
        causal_mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def forward(self, x):
        batch, time, channels = x.shape
        if channels != self.channels or time > self.block_size:
            raise ValueError("Input shape does not match the attention configuration")

        query, key, value = self.qkv(x).split(channels, dim=-1)

        def split_heads(tensor):
            return tensor.view(batch, time, self.heads, self.head_size).transpose(1, 2)

        query, key, value = map(split_heads, (query, key, value))
        scores = query @ key.transpose(-2, -1)
        scores = scores * (self.head_size ** -0.5)
        scores = scores.masked_fill(~self.causal_mask[:time, :time], float("-inf"))
        weights = self.attention_dropout(F.softmax(scores, dim=-1))
        mixed = weights @ value
        mixed = mixed.transpose(1, 2).contiguous().view(batch, time, channels)
        return x + self.output_dropout(self.projection(mixed))


def main():
    torch.manual_seed(7)
    x = torch.randn(2, 16, 64)
    changed_future = x.clone()
    changed_future[:, 8:, :] += 4.0

    for heads in (1, 4):
        attention = CausalSelfAttention(channels=64, heads=heads, block_size=32).eval()
        output = attention(x)
        changed_output = attention(changed_future)
        prefix_is_unchanged = torch.allclose(output[:, :8], changed_output[:, :8], atol=1e-6)
        assert prefix_is_unchanged, "Causal attention looked at a future position"
        print(f"{heads} head(s): output shape {tuple(output.shape)}, causal-mask check passed")


if __name__ == "__main__":
    main()
