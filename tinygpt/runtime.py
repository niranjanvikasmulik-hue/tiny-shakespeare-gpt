"""Device selection and portable checkpoints."""

from dataclasses import asdict
from pathlib import Path

import torch

from .data import Vocabulary
from .model import ModelConfig, build_model


def choose_device(name="auto"):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def save_checkpoint(path, model, config, vocab, step, val_loss):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {"config": asdict(config), "chars": vocab.chars, "model": model.state_dict(),
             "step": step, "val_loss": float(val_loss)}
    # Replace only after the entire checkpoint has been written.
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temp)
    temp.replace(path)


def load_checkpoint(path, device):
    state = torch.load(path, map_location=device, weights_only=True)
    config = ModelConfig(**state["config"])
    model = build_model(config).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, config, Vocabulary(state["chars"]), state
