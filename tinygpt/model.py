"""Bigram, attention-only, and decoder-only transformer language models."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    kind: str = "gpt"
    vocab_size: int = 65
    block_size: int = 64
    n_embd: int = 96
    n_head: int = 4
    n_layer: int = 3
    dropout: float = 0.1

    def validate(self):
        if self.kind not in {"bigram", "single", "multi", "gpt"}:
            raise ValueError(f"Unknown model kind: {self.kind}")
        if min(self.vocab_size, self.block_size, self.n_embd, self.n_head, self.n_layer) < 1:
            raise ValueError("Model dimensions must be positive")
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


def loss_for(logits, targets):
    if targets is None:
        return None
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))


class BigramLM(nn.Module):
    """The current character directly predicts the next character."""

    def __init__(self, config):
        super().__init__()
        self.table = nn.Embedding(config.vocab_size, config.vocab_size)

    def forward(self, ids, targets=None):
        logits = self.table(ids)
        return logits, loss_for(logits, targets)


class CausalSelfAttention(nn.Module):
    """Compute scaled dot-product attention with a causal mask."""

    def __init__(self, config, n_head=None):
        super().__init__()
        self.n_head = n_head or config.n_head
        self.head_size = config.n_embd // self.n_head
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.out_dropout = nn.Dropout(config.dropout)
        self.register_buffer("mask", torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool)), persistent=False)

    def forward(self, x):
        batch, time, channels = x.shape
        q, k, v = self.qkv(x).split(channels, dim=-1)
        # Each head receives its own slice of the projected channels.
        def split_heads(tensor):
            return tensor.view(batch, time, self.n_head, self.head_size).transpose(1, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)
        scores = (q @ k.transpose(-2, -1)) * (self.head_size ** -0.5)
        scores = scores.masked_fill(~self.mask[:time, :time], float("-inf"))
        weights = self.attn_dropout(F.softmax(scores, dim=-1))
        out = (weights @ v).transpose(1, 2).contiguous().view(batch, time, channels)
        return self.out_dropout(self.proj(out))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attention = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class TransformerLM(nn.Module):
    """Attention-only teaching stages or a stack of GPT blocks."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        if config.kind == "gpt":
            self.blocks = nn.Sequential(*(Block(config) for _ in range(config.n_layer)))
        else:
            heads = 1 if config.kind == "single" else config.n_head
            self.blocks = AttentionStage(config, heads)
        self.final_norm = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, ids, targets=None):
        _, time = ids.shape
        if time > self.config.block_size:
            raise ValueError("Input exceeds the model context length")
        positions = torch.arange(time, device=ids.device)
        x = self.token_embedding(ids) + self.position_embedding(positions)
        logits = self.lm_head(self.final_norm(self.blocks(x)))
        return logits, loss_for(logits, targets)


class AttentionStage(nn.Module):
    def __init__(self, config, heads):
        super().__init__()
        self.norm = nn.LayerNorm(config.n_embd)
        self.attention = CausalSelfAttention(config, heads)

    def forward(self, x):
        return x + self.attention(self.norm(x))


def build_model(config: ModelConfig):
    config.validate()
    return BigramLM(config) if config.kind == "bigram" else TransformerLM(config)
