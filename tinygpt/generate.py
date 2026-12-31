"""Generate text from a saved checkpoint."""

import argparse
import sys
from pathlib import Path

import torch

from .runtime import choose_device, load_checkpoint
from .sampling import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--length", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.set_num_threads(2)
    device = choose_device(args.device)
    model, config, vocab, _ = load_checkpoint(args.checkpoint, device)
    prompt = args.prompt if args.prompt is not None else ("\n" if "\n" in vocab.stoi else vocab.chars[0])
    ids = torch.tensor([vocab.encode(prompt)], dtype=torch.long, device=device)
    result = generate(model, ids, config.block_size, args.length, args.temperature, args.top_k, args.seed)
    print(vocab.decode(result[0].tolist()))


if __name__ == "__main__":
    main()
