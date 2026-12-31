"""Character vocabulary, contiguous train/validation split, and batches."""

from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class Vocabulary:
    chars: list[str]

    def __post_init__(self):
        self.stoi = {char: i for i, char in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text: str):
        return cls(sorted(set(text)))

    def encode(self, text: str) -> list[int]:
        unknown = sorted(set(text) - self.stoi.keys())
        if unknown:
            raise ValueError(f"Characters outside this vocabulary: {unknown!r}")
        return [self.stoi[char] for char in text]

    def decode(self, ids) -> str:
        return "".join(self.chars[int(i)] for i in ids)


class TextData:
    def __init__(self, text: str, block_size: int):
        if block_size < 1:
            raise ValueError("block_size must be positive")
        self.vocab = Vocabulary.from_text(text)
        ids = torch.tensor(self.vocab.encode(text), dtype=torch.long)
        split = int(0.9 * len(ids))
        self.train, self.val = ids[:split], ids[split:]
        self.block_size = block_size
        if min(len(self.train), len(self.val)) < block_size + 1:
            raise ValueError("Text is too short for the 90/10 split and block size; use more text or a smaller --block-size.")

    @classmethod
    def from_file(cls, path: Path, block_size: int):
        return cls(Path(path).read_text(encoding="utf-8"), block_size)

    def batch(self, split: str, batch_size: int, rng: torch.Generator, device):
        data = self.train if split == "train" else self.val
        starts = torch.randint(len(data) - self.block_size, (batch_size,), generator=rng)
        offsets = torch.arange(self.block_size)
        positions = starts[:, None] + offsets[None, :]
        return data[positions].to(device), data[positions + 1].to(device)
