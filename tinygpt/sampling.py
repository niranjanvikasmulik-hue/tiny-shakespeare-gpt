"""Autoregressive generation with temperature and top-k sampling."""

import math

import torch


@torch.inference_mode()
def generate(model, ids, block_size, max_new_tokens, temperature=1.0, top_k=None, seed=1337):
    if ids.ndim != 2 or ids.size(1) == 0:
        raise ValueError("Provide at least one prompt token per sequence")
    if not math.isfinite(temperature) or temperature < 0 or max_new_tokens < 0 or (top_k is not None and top_k < 1):
        raise ValueError("Temperature and length must be nonnegative and top_k must be positive")
    was_training = model.training
    model.eval()
    # MPS does not support a device-specific generator on every PyTorch version.
    rng = torch.Generator(device="cpu").manual_seed(seed)
    try:
        for _ in range(max_new_tokens):
            logits, _ = model(ids[:, -block_size:])
            logits = logits[:, -1, :].float()
            if temperature == 0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    cutoff = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
                    logits = logits.masked_fill(logits < cutoff, float("-inf"))
                probs = torch.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs.cpu(), 1, generator=rng).to(ids.device)
            ids = torch.cat((ids, next_id), dim=1)
        return ids
    finally:
        model.train(was_training)
