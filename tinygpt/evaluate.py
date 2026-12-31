"""Evaluate every next-character target in a held-out split."""

import argparse
import json
import math
from pathlib import Path

import torch

from .data import TextData
from .runtime import choose_device, load_checkpoint

ROOT = Path(__file__).resolve().parent.parent


@torch.inference_mode()
def evaluate_split(model, tokens, block_size, batch_size, device):
    if len(tokens) < 2 or batch_size < 1:
        raise ValueError("Evaluation needs at least two tokens and a positive batch size")
    model.eval()
    full_windows, tail = divmod(len(tokens) - 1, block_size)
    offsets = torch.arange(block_size + 1)
    total_loss, count = 0.0, 0
    for start in range(0, full_windows, batch_size):
        end = min(start + batch_size, full_windows)
        positions = torch.arange(start, end)[:, None] * block_size + offsets[None, :]
        windows = tokens[positions].to(device)
        _, loss = model(windows[:, :-1], windows[:, 1:])
        targets = (end - start) * block_size
        total_loss += loss.item() * targets
        count += targets
    if tail:
        window = tokens[full_windows * block_size:].unsqueeze(0).to(device)
        _, loss = model(window[:, :-1], window[:, 1:])
        total_loss += loss.item() * tail
        count += tail
    return total_loss / count, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--text", type=Path, default=ROOT / "data" / "tiny_shakespeare.txt")
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1:
        parser.error("batch size and threads must be positive")
    torch.set_num_threads(args.threads)
    device = choose_device(args.device)
    model, config, vocab, state = load_checkpoint(args.checkpoint, device)
    data = TextData.from_file(args.text, config.block_size)
    if data.vocab.chars != vocab.chars:
        parser.error("The text vocabulary does not match the checkpoint")
    loss, targets = evaluate_split(model, getattr(data, args.split), config.block_size, args.batch_size, device)
    result = {"checkpoint_step": state["step"], "split": args.split, "targets": targets,
              "loss_nats": loss, "perplexity": math.exp(loss)}
    output = json.dumps(result, indent=2)
    print(output)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
