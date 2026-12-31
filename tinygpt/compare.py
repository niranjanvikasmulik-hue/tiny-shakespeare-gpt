"""Compare sampling settings using the same checkpoint, prompt and seed."""

import argparse
import sys
import textwrap
from itertools import zip_longest
from pathlib import Path

import torch

from .runtime import choose_device, load_checkpoint
from .sampling import generate


def parse_setting(value):
    try:
        temperature, top_k = value.split(":")
        temperature = float(temperature)
        top_k = None if top_k.lower() == "none" else int(top_k)
        if temperature < 0 or (top_k is not None and top_k < 1):
            raise ValueError
        return temperature, top_k
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use temperature:top_k, for example 0.7:10 or 1.0:none") from exc


def column_lines(text, width):
    lines = []
    for line in text.split("\n"):
        lines.extend(textwrap.wrap(line, width=width, replace_whitespace=False, drop_whitespace=False) or [""])
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--length", type=int, default=240)
    parser.add_argument("--setting", action="append", type=parse_setting, help="Repeat temperature:top_k")
    parser.add_argument("--width", type=int, default=34)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.width < 10:
        parser.error("width must be at least 10")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.set_num_threads(2)
    device = choose_device(args.device)
    model, config, vocab, _ = load_checkpoint(args.checkpoint, device)
    prompt = args.prompt if args.prompt is not None else ("\n" if "\n" in vocab.stoi else vocab.chars[0])
    ids = torch.tensor([vocab.encode(prompt)], dtype=torch.long, device=device)
    settings = args.setting or [(0.7, 10), (1.0, None), (1.3, 20)]
    headers, columns = [], []
    for temperature, top_k in settings:
        result = generate(model, ids, config.block_size, args.length, temperature, top_k, args.seed)
        headers.append(f"temp={temperature:g}, top-k={top_k or 'none'}")
        columns.append(column_lines(vocab.decode(result[0].tolist()), args.width))
    print(" | ".join(header.ljust(args.width) for header in headers))
    print("-+-".join("-" * args.width for _ in headers))
    for row in zip_longest(*columns, fillvalue=""):
        print(" | ".join(line.ljust(args.width) for line in row).rstrip())


if __name__ == "__main__":
    main()
