"""Train any stage of the model on a UTF-8 text file."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

from .data import TextData
from .model import ModelConfig, build_model
from .runtime import choose_device, load_checkpoint, save_checkpoint
from .sampling import generate

ROOT = Path(__file__).resolve().parent.parent


def portable_path(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


@torch.no_grad()
def estimate_loss(model, data, batch_size, batches, device, seed):
    was_training = model.training
    model.eval()
    result = {}
    try:
        for split in ("train", "val"):
            # Fixed evaluation windows make changes between evaluations comparable.
            rng = torch.Generator().manual_seed(seed)
            losses = []
            for _ in range(batches):
                x, y = data.batch(split, batch_size, rng, device)
                _, loss = model(x, y)
                losses.append(loss.item())
            result[split] = sum(losses) / len(losses)
        return result
    finally:
        model.train(was_training)


def learning_rate(step, steps, peak, warmup):
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, steps - warmup - 1)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, progress))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["bigram", "single", "multi", "gpt"], default="gpt")
    parser.add_argument("--text", type=Path, default=ROOT / "data" / "tiny_shakespeare.txt")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--init-checkpoint", type=Path, help="Initialize weights from a matching checkpoint with a fresh optimizer")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--n-embd", type=int, default=96)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-layer", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=None, help="Peak learning rate")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--sample-interval", type=int, default=200, help="Set to 0 to disable samples")
    parser.add_argument("--sample-length", type=int, default=120)
    parser.add_argument("--sample-temperature", type=float, default=1.0)
    parser.add_argument("--sample-top-k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--eval-seed", type=int, default=None, help="Fixed evaluation-window seed, defaults to seed + 2")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument("--threads", type=int, default=2, help="CPU intra-op threads")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.eval_interval, args.eval_batches, args.threads) < 1:
        parser.error("steps, batch size, evaluation settings and threads must be positive")
    if min(args.warmup, args.sample_interval, args.sample_length) < 0 or (args.lr is not None and args.lr <= 0):
        parser.error("warmup and sample settings must be nonnegative, and lr must be positive")
    if not math.isfinite(args.sample_temperature) or args.sample_temperature < 0 or (args.sample_top_k is not None and args.sample_top_k < 1):
        parser.error("sample temperature must be finite and nonnegative, and sample top-k must be positive")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    data = TextData.from_file(args.text, args.block_size)
    config = ModelConfig(args.model, len(data.vocab.chars), args.block_size,
                         args.n_embd, args.n_head, args.n_layer, args.dropout)
    model = build_model(config).to(device)
    if args.init_checkpoint:
        initialized, saved_config, saved_vocab, _ = load_checkpoint(args.init_checkpoint, device)
        if saved_config != config or saved_vocab.chars != data.vocab.chars:
            parser.error("Checkpoint configuration and vocabulary must match the training settings")
        model.load_state_dict(initialized.state_dict())
        del initialized
    parameters = sum(p.numel() for p in model.parameters())
    peak_lr = args.lr if args.lr is not None else (0.03 if args.model == "bigram" else 0.003)
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=0.01)
    batch_rng = torch.Generator().manual_seed(args.seed + 1)
    eval_seed = args.eval_seed if args.eval_seed is not None else args.seed + 2
    out = args.out_dir or ROOT / "runs" / args.model
    out.mkdir(parents=True, exist_ok=True)
    history = []
    samples_path = out / "samples.txt"
    samples_path.write_text("", encoding="utf-8")
    start = time.perf_counter()
    best = float("inf")
    print(f"{args.model} | {parameters:,} parameters | {device} | "
          f"{len(data.vocab.chars)} characters | {len(data.train):,}/{len(data.val):,} train/val", flush=True)

    def evaluate(step):
        nonlocal best
        losses = estimate_loss(model, data, args.batch_size, args.eval_batches, device, eval_seed)
        row = {"step": step, **losses, "seconds": round(time.perf_counter() - start, 3)}
        history.append(row)
        print(f"step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} | {row['seconds']:.1f}s", flush=True)
        if losses["val"] < best:
            best = losses["val"]
            save_checkpoint(out / "best.pt", model, config, data.vocab, step, best)
        report = {"model": args.model, "parameters": parameters, "seed": args.seed, "eval_seed": eval_seed,
                  "text": portable_path(args.text), "config": vars(config), "history": history}
        report["training"] = {"steps": args.steps, "batch_size": args.batch_size, "peak_lr": peak_lr,
                              "warmup": min(args.warmup, args.steps), "eval_interval": args.eval_interval,
                              "eval_batches": args.eval_batches, "sample_interval": args.sample_interval,
                              "sample_length": args.sample_length, "sample_temperature": args.sample_temperature,
                              "sample_top_k": args.sample_top_k, "threads": args.threads, "device": str(device),
                              "weight_decay": 0.01, "gradient_clip": 1.0}
        if args.init_checkpoint:
            report["initialized_from"] = portable_path(args.init_checkpoint)
        (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return losses["val"]

    evaluate(0)
    for step in range(1, args.steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step - 1, args.steps, peak_lr, min(args.warmup, args.steps))
        x, y = data.batch("train", args.batch_size, batch_rng, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % args.eval_interval == 0 or step == args.steps:
            val_loss = evaluate(step)
        if args.sample_interval and (step % args.sample_interval == 0 or step == args.steps):
            prompt = "\n" if "\n" in data.vocab.stoi else data.vocab.chars[0]
            ids = torch.tensor([data.vocab.encode(prompt)], dtype=torch.long, device=device)
            generated = generate(model, ids, args.block_size, args.sample_length, args.sample_temperature,
                                 args.sample_top_k, seed=args.seed + step)
            sample = data.vocab.decode(generated[0].tolist())
            print(f"--- sample at step {step} ---\n{sample}\n--- end sample ---", flush=True)
            with samples_path.open("a", encoding="utf-8") as file:
                file.write(f"--- step {step} ---\n{sample}\n\n")
    save_checkpoint(out / "last.pt", model, config, data.vocab, args.steps, val_loss)
    print(f"Saved best and last checkpoints to {out}", flush=True)


if __name__ == "__main__":
    main()
