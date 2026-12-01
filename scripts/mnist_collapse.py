# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "torchvision", "numpy", "matplotlib"]
# ///
"""Representation collapse, and ways to prevent it.

Every run trains the encoder and predictor on the MNIST shift world with a loss in latent space,

    L_pred = || predictor(encoder(o_t), a_t) - encoder(o_{t+1}) ||^2 ,

and differs only in what stops the encoder from mapping every observation to the same point:

  none            nothing; encoder(o) = constant gives L_pred = 0
  frozen_codec    the encoder and decoder are trained first as an autoencoder and then frozen, so the
                  encoder cannot move; only the predictor is trained on the latent loss
  reconstruction  a decoder whose pixel loss reaches the encoder (Dreamer family)
  sigreg          every random 1-D projection of the latents should look Gaussian (LeJEPA, LeWorldModel);
                  the encoder output is batch-normalised, as the projector in the LeJEPA code is

A decoder is trained in every run so that the latent can be looked at: it rebuilds six test digits
from their latents, and decodes the latent predicted for each of them under one action. Except in the
reconstruction run it is a probe: it reads a detached copy of z and cannot shape the encoder.
(In the frozen_codec run it is the autoencoder's own decoder, frozen with the encoder.)

    uv run scripts/mnist_collapse.py

Takes about six minutes on one GPU.
Writes deck/data/mnist_collapse.json and a preview deck/data/mnist_collapse.png.
"""

import base64
import json
import math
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
TRAIN_STEPS = 20_000
CODEC_STEPS = 5_000
BATCH = 256
UNROLL = 4
SIGREG_WEIGHT = 0.04
SIGREG_DIRECTIONS = 64
ROLLOUT = 20
EXAMPLE_LABELS = [2, 5, 7, 4, 8, 3]
EXAMPLE_ACTIONS = ["right", "up", "left", "down", "left", "up"]  # the action applied to each example
MAP_POINTS = 1500
HISTOGRAM_DIRECTIONS = 4
VARIANTS = ["none", "frozen_codec", "reconstruction", "sigreg"]
LOG_STEPS = sorted({0, *(round(10 ** (i * math.log10(TRAIN_STEPS) / 40)) for i in range(41))})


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
        return self.encoder(obs.flatten(-2).flatten(0, -2)).unflatten(0, obs.shape[:-2])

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


def sigreg(z: torch.Tensor) -> torch.Tensor:
    """Epps-Pulley test statistic between random 1-D projections of z and a standard normal.

    The empirical characteristic function of each projection is compared with exp(-t^2 / 2) on a
    grid of 17 points, weighted by a Gaussian window, and multiplied by the number of latents as
    in the LeJEPA paper.
    """
    directions = F.normalize(torch.randn(z.shape[1], SIGREG_DIRECTIONS, device=DEVICE), dim=0)
    projected = z @ directions
    t = torch.linspace(-5, 5, 17, device=DEVICE)
    target = torch.exp(-(t**2) / 2)
    real = torch.cos(projected[:, :, None] * t).mean(0)
    imaginary = torch.sin(projected[:, :, None] * t).mean(0)
    return len(z) * torch.trapezoid(target * ((real - target) ** 2 + imaginary**2), t, dim=-1).mean()


def spread(z: torch.Tensor) -> tuple[float, float]:
    """Mean per-dimension standard deviation, and effective rank (participation ratio)."""
    centred = z - z.mean(0)
    eigenvalues = torch.linalg.eigvalsh(centred.T @ centred / (len(z) - 1)).clamp(min=0)
    return z.std(0).mean().item(), (eigenvalues.sum() ** 2 / (eigenvalues.pow(2).sum() + 1e-30)).item()


def pca_2d(z: torch.Tensor) -> torch.Tensor:
    centred = z - z.mean(0)
    _, _, vt = torch.linalg.svd(centred, full_matrices=False)
    return centred @ vt[:2].T


def train_codec(model: WorldModel, digits: torch.Tensor) -> None:
    """Train the encoder and decoder to reconstruct single observations."""
    optimizer = torch.optim.Adam([*model.encoder.parameters(), *model.decoder.parameters()], lr=1e-3)
    for _ in range(CODEC_STEPS):
        obs = sample_episodes(digits, BATCH, 0)[0][:, 0]
        loss = F.mse_loss(model.decode(model.encode(obs)), obs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def run(variant: str, digits: torch.Tensor, held_out: dict) -> dict:
    torch.manual_seed(0)
    model = WorldModel(LATENT).to(DEVICE)
    if variant == "sigreg":
        model.encoder.append(nn.BatchNorm1d(LATENT, affine=False).to(DEVICE))
    if variant == "frozen_codec":
        train_codec(model, digits)
        model.encoder.requires_grad_(False)
        model.decoder.requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    log = {"step": [], "prediction_loss": [], "latent_std": [], "effective_rank": [], "probe_mse": []}
    for step in range(TRAIN_STEPS + 1):
        obs, actions, _, _ = sample_episodes(digits, BATCH, UNROLL)
        z_all = model.encode(obs)  # (batch, UNROLL + 1, LATENT)
        z, prediction_loss = z_all[:, 0], 0.0
        for t in range(UNROLL):
            z = model.predict(z, actions[:, t])
            prediction_loss = prediction_loss + F.mse_loss(z, z_all[:, t + 1]) / UNROLL

        flat = z_all.flatten(0, 1)
        decoder_input = flat if variant == "reconstruction" else flat.detach()
        probe_mse = F.mse_loss(model.decode(decoder_input), obs.flatten(0, 1))
        loss = prediction_loss + probe_mse
        if variant == "sigreg":
            loss = loss + SIGREG_WEIGHT * sigreg(flat)

        if step in LOG_STEPS:
            std, rank = spread(flat.detach())
            for key, value in zip(log, (step, prediction_loss.item(), std, rank, probe_mse.item())):
                log[key].append(value)
        if step % 5000 == 0:
            print(
                f"  {variant:<15} step {step:>6}  L_pred {prediction_loss.item():.2e}  "
                f"std {log['latent_std'][-1]:.2e}  rank {log['effective_rank'][-1]:5.1f}  probe {probe_mse.item():.4f}",
                flush=True,
            )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        obs, actions = held_out["obs"], held_out["actions"]
        z0 = model.encode(obs[:, 0])
        z, rollout_error = z0, []
        for t in range(ROLLOUT):
            z = model.predict(z, actions[:, t])
            rollout_error.append(F.mse_loss(model.decode(z), obs[:, t + 1]).item())
        std, rank = spread(z0)
        map_z = model.encode(held_out["map_obs"])
        example_z = model.encode(held_out["example_obs"])
        return {
            "log": log,
            "latent_std": std,
            "effective_rank": rank,
            "probe_mse": F.mse_loss(model.decode(z0), obs[:, 0]).item(),
            "rollout_mse": [rollout_error[0], rollout_error[ROLLOUT // 2 - 1], rollout_error[-1]],
            "map": pca_2d(map_z),
            "projections": (map_z - map_z.mean(0)) @ held_out["directions"],
            "probe_reconstruction": model.decode(example_z),
            "probe_prediction": model.decode(model.predict(example_z, held_out["example_actions"])),
        }


def main() -> None:
    train_digits, _ = load_mnist(train=True)
    test_digits, test_labels = load_mnist(train=False)

    torch.manual_seed(1)
    obs, actions, _, _ = sample_episodes(test_digits, 4000, ROLLOUT)
    map_obs, _, map_index, map_offsets = sample_episodes(test_digits, MAP_POINTS, 0)
    example_index = torch.stack([(test_labels == label).nonzero()[0, 0] for label in EXAMPLE_LABELS])
    example_obs = render(
        test_digits[example_index], torch.zeros(len(example_index), 2, dtype=torch.long, device=DEVICE)
    )
    held_out = {
        "obs": obs,
        "actions": actions,
        "map_obs": map_obs[:, 0],
        "example_obs": example_obs,
        "example_actions": torch.tensor([ACTIONS.index(name) for name in EXAMPLE_ACTIONS], device=DEVICE),
        "directions": F.normalize(torch.randn(LATENT, HISTOGRAM_DIRECTIONS, device=DEVICE), dim=0),
    }
    mean_image = render(train_digits[:10_000], torch.randint(GRID, (10_000, 2), device=DEVICE)).mean(0)
    mean_image_mse = F.mse_loss(mean_image.expand_as(obs[:, 0]), obs[:, 0]).item()

    results = {}
    for variant in VARIANTS:
        print(variant)
        results[variant] = run(variant, train_digits, held_out)
        r = results[variant]
        print(
            f"  final: std {r['latent_std']:.2e}  rank {r['effective_rank']:.1f}  probe {r['probe_mse']:.4f}  "
            f"rollout {r['rollout_mse'][-1]:.4f}"
        )

    fig = plt.figure(figsize=(14, 10.5))
    grid = fig.add_gridspec(4, 6, height_ratios=[1.2, 1.2, 1.2, 0.5])
    panels = (
        ("prediction_loss", "L_pred (latent)"),
        ("latent_std", "latent std per dimension"),
        ("effective_rank", "effective rank"),
    )
    for column, (key, title) in enumerate(panels):
        ax = fig.add_subplot(grid[0, 2 * column : 2 * column + 2])
        for variant in VARIANTS:
            ax.plot(results[variant]["log"]["step"][1:], results[variant]["log"][key][1:], label=variant)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("training step")
        ax.set_title(title, fontsize=10)
        if column == 0:
            ax.legend(fontsize=7)
    for column, variant in enumerate(VARIANTS):
        r = results[variant]
        ax = fig.add_subplot(grid[1, column])
        xy = r["map"].cpu()
        ax.scatter(xy[:, 0], xy[:, 1], c=map_offsets[:, 0, 1].cpu(), cmap="hsv", s=3)
        ax.set_title(f"{variant}\nPCA, colour = column", fontsize=9)
        ax.tick_params(labelsize=6)
        ax = fig.add_subplot(grid[2, column])
        ax.hist(r["projections"][:, 0].cpu(), bins=40, density=True, color="C0")
        ticks = torch.linspace(-4, 4, 200)
        ax.plot(ticks, torch.exp(-(ticks**2) / 2) / math.sqrt(2 * math.pi), color="C3", lw=1)
        ax.set_title(
            f"one random projection\nrank {r['effective_rank']:.1f}, rollout {r['rollout_mse'][-1]:.3f}", fontsize=8
        )
        ax.tick_params(labelsize=6)
        ax = fig.add_subplot(grid[3, column])
        ax.imshow(tile(r["probe_reconstruction"][None]), cmap="gray_r", vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"probe decoder, MSE {r['probe_mse']:.3f}", fontsize=8)
    fig.tight_layout()

    write(
        "mnist_collapse",
        {
            "latent_size": LATENT,
            "train_steps": TRAIN_STEPS,
            "unroll": UNROLL,
            "sigreg_weight": SIGREG_WEIGHT,
            "rollout_steps": [1, ROLLOUT // 2, ROLLOUT],
            "mean_image_mse": round(mean_image_mse, 5),
            "example_labels": EXAMPLE_LABELS,
            "example_actions": EXAMPLE_ACTIONS,
            "example_obs": pack(example_obs),
            "map_labels": test_labels[map_index].tolist(),
            "map_rows": map_offsets[:, 0, 0].tolist(),
            "map_cols": map_offsets[:, 0, 1].tolist(),
            "variants": [
                {
                    "name": variant,
                    "log": {k: [float(f"{v:.4g}") for v in values] for k, values in results[variant]["log"].items()},
                    "latent_std": float(f"{results[variant]['latent_std']:.4g}"),
                    "effective_rank": round(results[variant]["effective_rank"], 2),
                    "probe_mse": round(results[variant]["probe_mse"], 5),
                    "rollout_mse": [round(v, 5) for v in results[variant]["rollout_mse"]],
                    "map_xy": [[float(f"{v:.4g}") for v in point] for point in results[variant]["map"].tolist()],
                    "projections": [
                        [float(f"{v:.4g}") for v in row] for row in results[variant]["projections"].tolist()
                    ],
                    "probe_reconstruction": pack(results[variant]["probe_reconstruction"]),
                    "probe_prediction": pack(results[variant]["probe_prediction"]),
                }
                for variant in VARIANTS
            ],
        },
        fig,
    )


if __name__ == "__main__":
    main()
