"""Train a character bigram model on Tiny Shakespeare."""

import argparse
import math
import time
from pathlib import Path
from urllib.request import urlopen

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "tiny_shakespeare.txt"
DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def load_text(path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading Tiny Shakespeare to {path}...")
        with urlopen(DATA_URL, timeout=60) as response:
            raw = response.read()
        if len(raw) < 1_000_000:
            raise RuntimeError("The dataset download was unexpectedly small.")
        raw.decode("utf-8")
        path.write_bytes(raw)
    return path.read_text(encoding="utf-8")


def make_batch(tokens, block_size, batch_size, rng, device):
    starts = torch.randint(len(tokens) - block_size, (batch_size,), generator=rng)
    offsets = torch.arange(block_size)
    positions = starts[:, None] + offsets[None, :]
    return tokens[positions].to(device), tokens[positions + 1].to(device)


class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.next_character = nn.Embedding(vocab_size, vocab_size)

    def forward(self, inputs, targets=None):
        logits = self.next_character(inputs)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


@torch.no_grad()
def estimate_loss(model, train, val, block_size, batch_size, device, seed):
    model.eval()
    losses = {}
    for name, tokens in (("train", train), ("val", val)):
        rng = torch.Generator().manual_seed(seed)
        values = []
        for _ in range(8):
            inputs, targets = make_batch(tokens, block_size, batch_size, rng, device)
            _, loss = model(inputs, targets)
            values.append(loss.item())
        losses[name] = sum(values) / len(values)
    model.train()
    return losses


@torch.no_grad()
def sample(model, stoi, itos, block_size, length, device, seed):
    rng = torch.Generator(device=device).manual_seed(seed)
    start = stoi.get("\n", 0)
    ids = torch.tensor([[start]], dtype=torch.long, device=device)
    model.eval()
    for _ in range(length):
        logits, _ = model(ids[:, -block_size:])
        probabilities = torch.softmax(logits[:, -1, :], dim=-1)
        next_id = torch.multinomial(probabilities, 1, generator=rng)
        ids = torch.cat((ids, next_id), dim=1)
    model.train()
    return "".join(itos[i] for i in ids[0].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, default=DATA_PATH)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--sample-length", type=int, default=120)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if min(args.steps, args.block_size, args.batch_size, args.eval_interval) < 1:
        parser.error("steps, block size, batch size and eval interval must be positive")

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    text = load_text(args.text)
    chars = sorted(set(text))
    stoi = {char: index for index, char in enumerate(chars)}
    itos = chars
    encoded = torch.tensor([stoi[char] for char in text], dtype=torch.long)
    split = int(0.9 * len(encoded))
    train, val = encoded[:split], encoded[split:]
    if min(len(train), len(val)) <= args.block_size:
        parser.error("Text is too short for this block size.")
    print(f"{len(text):,} characters | {len(chars)} unique characters | {device}")

    model = BigramLanguageModel(len(chars)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03, weight_decay=0.01)
    batch_rng = torch.Generator().manual_seed(args.seed + 1)
    output_dir = ROOT / "runs"
    output_dir.mkdir(exist_ok=True)
    started = time.perf_counter()

    for step in range(1, args.steps + 1):
        inputs, targets = make_batch(train, args.block_size, args.batch_size, batch_rng, device)
        _, loss = model(inputs, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % args.eval_interval == 0 or step == args.steps:
            estimates = estimate_loss(model, train, val, args.block_size, args.batch_size, device, args.seed + 2)
            print(f"step {step:4d} | train {estimates['train']:.4f} | val {estimates['val']:.4f} | {time.perf_counter() - started:.1f}s")
            print("--- sample ---")
            print(sample(model, stoi, itos, args.block_size, args.sample_length, device, args.seed + step))
            print("--- end sample ---")

    checkpoint = {"model": model.state_dict(), "chars": chars, "block_size": args.block_size}
    torch.save(checkpoint, output_dir / "bigram.pt")
    print(f"Saved runs/bigram.pt ({sum(p.numel() for p in model.parameters()):,} parameters)")


if __name__ == "__main__":
    main()
