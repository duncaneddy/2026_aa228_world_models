# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "torchvision", "numpy", "matplotlib"]
# ///
"""Why the model needs the action.

Trains two copies of the same world model on the MNIST shift world. One sees the action. The
other is given a constant in its place, so it has to predict the next observation from the
current one alone. The four actions are equally likely, so the best it can do under a squared
error is the average of the four possible next images.

    uv run scripts/mnist_action_ablation.py

Takes about two minutes on one GPU.
Writes deck/data/mnist_action_ablation.json and a preview deck/data/mnist_action_ablation.png.
"""

import base64
import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn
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

LATENT = 32
TRAIN_STEPS = 15_000
BATCH = 256
EXAMPLE_LABELS = [2, 5, 7, 4, 8, 3]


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


def mlp(*sizes: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class WorldModel(nn.Module):
    """Encoder, predictor and decoder, each a small MLP."""

    def __init__(self, latent_dim: int, hidden: int = 512):
        super().__init__()
        self.encoder = mlp(GRID * GRID, hidden, hidden, latent_dim)
        self.predictor = mlp(latent_dim + len(ACTIONS), hidden, hidden, latent_dim)
        self.decoder = mlp(latent_dim, hidden, hidden, GRID * GRID)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs.flatten(-2))

    def predict(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return z + self.predictor(torch.cat([z, F.one_hot(action, len(ACTIONS)).float()], -1))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z).unflatten(-1, (GRID, GRID))


def pack(images: torch.Tensor) -> dict:
    """Images in [0, 1] as base64 uint8, with their shape."""
    array = (images.clamp(0, 1) * 255).round().byte().cpu().numpy()
    return {"shape": list(array.shape), "dtype": "uint8", "base64": base64.b64encode(array.tobytes()).decode()}


def tile(images: torch.Tensor) -> torch.Tensor:
    """(rows, cols, H, W) images as one (rows * H, cols * W) picture."""
    return images.clamp(0, 1).permute(0, 2, 1, 3).flatten(0, 1).flatten(1, 2).cpu()


def write(name: str, payload: dict, fig) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stamped = {"generated_utc": datetime.now(UTC).isoformat(timespec="seconds"), **payload}
    (OUT / f"{name}.json").write_text(json.dumps(stamped))
    fig.savefig(OUT / f"{name}.png", dpi=110)
    print(f"wrote {OUT / name}.json and .png")


def train(digits: torch.Tensor, use_action: bool) -> WorldModel:
    torch.manual_seed(0)
    model = WorldModel(LATENT).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(TRAIN_STEPS):
        obs, actions, _, _ = sample_episodes(digits, BATCH, 1)
        seen = actions[:, 0] if use_action else torch.zeros_like(actions[:, 0])
        z = model.encode(obs[:, 0])
        loss = F.mse_loss(model.decode(z), obs[:, 0]) + F.mse_loss(model.decode(model.predict(z, seen)), obs[:, 1])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 5000 == 0:
            print(f"  use_action={use_action} step {step:>6} loss {loss.item():.4f}", flush=True)
    return model.eval()


def all_next(digits: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """The four possible next observations, shape (n, 4, 28, 28), in the order of ACTIONS."""
    return torch.stack([render(digits, (offset + STEP * move) % GRID) for move in MOVES], 1)


@torch.no_grad()
def predict_all(model: WorldModel, obs: torch.Tensor, use_action: bool) -> torch.Tensor:
    """Predicted next observation for each of the four actions, shape (n, 4, 28, 28)."""
    z = model.encode(obs)
    frames = []
    for a in range(len(ACTIONS)):
        action = torch.full((len(obs),), a if use_action else 0, device=DEVICE)
        frames.append(model.decode(model.predict(z, action)))
    return torch.stack(frames, 1)


def main() -> None:
    train_digits, _ = load_mnist(train=True)
    test_digits, test_labels = load_mnist(train=False)
    with_action = train(train_digits, use_action=True)
    without_action = train(train_digits, use_action=False)

    torch.manual_seed(1)
    index = torch.randint(len(test_digits), (4000,), device=DEVICE)
    offset = torch.randint(GRID, (4000, 2), device=DEVICE)
    obs = render(test_digits[index], offset)
    truth = all_next(test_digits[index], offset)
    average = truth.mean(1, keepdim=True)
    seeing = predict_all(with_action, obs, use_action=True)
    blind = predict_all(without_action, obs, use_action=False)
    metrics = {
        "with_action_mse": F.mse_loss(seeing, truth).item(),
        "without_action_mse": F.mse_loss(blind, truth).item(),
        "average_of_four_mse": F.mse_loss(average.expand_as(truth), truth).item(),
        "without_action_vs_average_mse": F.mse_loss(blind, average.expand_as(blind)).item(),
    }
    print("  ".join(f"{k} {v:.4f}" for k, v in metrics.items()))

    example_index = torch.stack([(test_labels == label).nonzero()[0, 0] for label in EXAMPLE_LABELS])
    centre = torch.zeros(len(example_index), 2, dtype=torch.long, device=DEVICE)
    example_obs = render(test_digits[example_index], centre)
    example_truth = all_next(test_digits[example_index], centre)
    example_seeing = predict_all(with_action, example_obs, use_action=True)
    example_blind = predict_all(without_action, example_obs, use_action=False)[:, 0]
    example_average = example_truth.mean(1)

    columns = torch.cat(
        [example_obs[:, None], example_truth, example_seeing, example_blind[:, None], example_average[:, None]], 1
    )
    fig, ax = plt.subplots(figsize=(13, 7.5))
    ax.imshow(tile(columns), cmap="gray_r", vmin=0, vmax=1)
    names = [
        "o_t",
        *[f"true {a}" for a in ACTIONS],
        *[f"pred {a}" for a in ACTIONS],
        "pred, no action",
        "mean of 4 true",
    ]
    ax.set_xticks([GRID * (i + 0.5) for i in range(len(names))], names, fontsize=8)
    ax.set_yticks([])
    ax.set_title(
        f"with action MSE {metrics['with_action_mse']:.4f}   without action MSE {metrics['without_action_mse']:.4f}   "
        f"average of the four futures MSE {metrics['average_of_four_mse']:.4f}",
        fontsize=10,
    )
    fig.tight_layout()

    write(
        "mnist_action_ablation",
        {
            "latent_size": LATENT,
            "train_steps": TRAIN_STEPS,
            "actions": ACTIONS,
            "metrics": {k: round(v, 5) for k, v in metrics.items()},
            "example_labels": EXAMPLE_LABELS,
            "obs": pack(example_obs),
            "true_next": pack(example_truth),
            "predicted_with_action": pack(example_seeing),
            "predicted_without_action": pack(example_blind),
            "average_of_true_next": pack(example_average),
        },
        fig,
    )


if __name__ == "__main__":
    main()
