# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "torchvision", "numpy", "matplotlib"]
# ///
"""World 1: the MNIST shift world.

A handwritten digit sits on a 28 x 28 wrap-around grid. Four actions (up, down, left, right)
shift it cyclically by STEP pixels. The true state is three numbers: which digit, its row
offset and its column offset. The agent only ever sees the image.

This script trains nothing. It shows what the data looks like: time-aligned observations and
actions, with no states, rewards or labels.

    uv run scripts/mnist_world.py

Takes a few seconds.
Writes deck/data/mnist_world.json and a preview deck/data/mnist_world.png.
"""

import base64
import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torchvision.datasets import MNIST

plt.switch_backend("Agg")

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data"  # downloaded MNIST
OUT = ROOT / "deck" / "data"  # figure data read by the slides
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

GRID = 28  # the image is a GRID x GRID wrap-around grid
STEP = 4  # pixels moved by one action
ACTIONS = ["up", "down", "left", "right"]
MOVES = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1]], device=DEVICE)  # (row, column) change per action
ARROWS = ["↑", "↓", "←", "→"]

EPISODES = 3
LENGTH = 8


def load_mnist(train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Digits as floats in [0, 1] with shape (N, 28, 28), and their labels."""
    dataset = MNIST(CACHE, train=train, download=True)
    return dataset.data.float().div(255).to(DEVICE), dataset.targets.to(DEVICE)


def render(digits: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """The observation: each digit cyclically shifted by its (row, column) offset."""
    cells = torch.arange(GRID, device=DEVICE)
    rows = (cells[None, :] - offset[:, 0:1]) % GRID
    cols = (cells[None, :] - offset[:, 1:2]) % GRID
    batch = torch.arange(len(digits), device=DEVICE)[:, None, None]
    return digits[batch, rows[:, :, None], cols[:, None, :]]


def sample_episodes(digits: torch.Tensor, n: int, length: int, centered: bool = False):
    """Play data: n episodes of uniformly random actions.

    Returns observations (n, length + 1, 28, 28), actions (n, length), the digit index (n,)
    and the hidden offsets (n, length + 1, 2).
    """
    index = torch.randint(len(digits), (n,), device=DEVICE)
    start = torch.randint(GRID, (n, 2), device=DEVICE)
    if centered:
        start = torch.zeros_like(start)
    actions = torch.randint(len(ACTIONS), (n, length), device=DEVICE)
    offsets = [start]
    for t in range(length):
        offsets.append((offsets[-1] + STEP * MOVES[actions[:, t]]) % GRID)  # the true transition
    offsets = torch.stack(offsets, 1)
    frames = render(digits[index].repeat_interleave(length + 1, 0), offsets.flatten(0, 1))
    return frames.view(n, length + 1, GRID, GRID), actions, index, offsets


def pack(images: torch.Tensor) -> dict:
    """Images in [0, 1] as base64 uint8, with their shape."""
    array = (images.clamp(0, 1) * 255).round().byte().cpu().numpy()
    return {"shape": list(array.shape), "dtype": "uint8", "base64": base64.b64encode(array.tobytes()).decode()}


def write(name: str, payload: dict, fig) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stamped = {"generated_utc": datetime.now(UTC).isoformat(timespec="seconds"), **payload}
    (OUT / f"{name}.json").write_text(json.dumps(stamped))
    fig.savefig(OUT / f"{name}.png", dpi=110)
    print(f"wrote {OUT / name}.json and .png")


def main() -> None:
    torch.manual_seed(0)
    digits, labels = load_mnist(train=True)
    obs, actions, index, offsets = sample_episodes(digits, EPISODES, LENGTH, centered=True)

    fig, axes = plt.subplots(EPISODES, LENGTH + 1, figsize=(1.3 * (LENGTH + 1), 1.55 * EPISODES))
    for e in range(EPISODES):
        for t in range(LENGTH + 1):
            ax = axes[e, t]
            ax.imshow(obs[e, t].cpu(), cmap="gray_r", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"o{t}", fontsize=9)
            if t < LENGTH:
                ax.set_xlabel(f"a{t} = {ARROWS[actions[e, t]]}", fontsize=9)
    fig.suptitle(f"MNIST shift world: each action shifts the digit {STEP} pixels with wrap-around", fontsize=10)
    fig.tight_layout()

    write(
        "mnist_world",
        {
            "grid": GRID,
            "step_pixels": STEP,
            "actions": ACTIONS,
            "steps_to_wrap": GRID // STEP,
            "train_digits": len(digits),
            "offsets_per_digit": GRID * GRID,
            "distinct_states": len(digits) * GRID * GRID,
            "episodes": [
                {
                    "label": int(labels[index[e]]),
                    "frames": pack(obs[e]),
                    "actions": [ACTIONS[a] for a in actions[e].tolist()],
                    "offsets": offsets[e].tolist(),
                }
                for e in range(EPISODES)
            ],
        },
        fig,
    )


if __name__ == "__main__":
    main()
