# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "torchvision", "numpy", "matplotlib", "scikit-learn"]
# ///
"""Step 1, the codec: encode an image to a few numbers and decode it back.

No time and no actions yet. An encoder maps a 28 x 28 digit (784 numbers) to a latent z of d
numbers, and a decoder maps z back to an image. The pair is trained only to reconstruct its
input. The script sweeps the latent size d from 2 up to 784, the size of the image, and records for each:

  - reconstructions of held-out digits and the reconstruction error,
  - a 2-D map of the latent, coloured by digit (the latent itself for d = 2, t-SNE otherwise),
    with the centre of each digit's cluster and an example digit from it,
  - the share of a latent's nearest neighbours that are the same digit.

The digit labels are used only to colour the maps and to score the neighbours, never in training.

    uv run scripts/mnist_autoencoder.py

Takes about two minutes on one GPU.
Writes deck/data/mnist_autoencoder.json and a preview deck/data/mnist_autoencoder.png.
"""

import base64
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE
from torch import nn
from torchvision.datasets import MNIST

plt.switch_backend("Agg")

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data"  # downloaded MNIST
OUT = ROOT / "deck" / "data"  # figure data read by the slides
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

GRID = 28
LATENT_SIZES = [2, 4, 8, 16, 32, 64, 128, 256, 784]
TRAIN_STEPS = 10_000
BATCH = 256
EXAMPLE_LABELS = [2, 5, 7, 4, 8, 3]
MAP_POINTS = 3000
NEIGHBOURS = 10


def load_mnist(train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Digits as floats in [0, 1] with shape (N, 28, 28), and their labels."""
    dataset = MNIST(CACHE, train=train, download=True)
    return dataset.data.float().div(255).to(DEVICE), dataset.targets.to(DEVICE)


def mlp(*sizes: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class Autoencoder(nn.Module):
    """An encoder and a decoder, each a small MLP, joined by a latent of `latent_dim` numbers."""

    def __init__(self, latent_dim: int, hidden: int = 512):
        super().__init__()
        self.encoder = mlp(GRID * GRID, hidden, hidden, latent_dim)
        self.decoder = mlp(latent_dim, hidden, hidden, GRID * GRID)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs.flatten(-2))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z).unflatten(-1, (GRID, GRID))


def train(digits: torch.Tensor, latent_dim: int) -> Autoencoder:
    """Minimise the pixel error between each digit and its reconstruction."""
    torch.manual_seed(0)
    model = Autoencoder(latent_dim).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(TRAIN_STEPS):
        obs = digits[torch.randint(len(digits), (BATCH,), device=DEVICE)]
        loss = F.mse_loss(model.decode(model.encode(obs)), obs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 5000 == 0:
            print(f"  d={latent_dim:<3} step {step:>6} loss {loss.item():.4f}", flush=True)
    return model.eval()


def neighbour_agreement(z: torch.Tensor, labels: torch.Tensor) -> float:
    """Mean share of a latent's nearest neighbours that are the same digit (the point itself excluded)."""
    distance = torch.cdist(z, z)
    distance.fill_diagonal_(float("inf"))
    neighbours = labels[distance.topk(NEIGHBOURS, largest=False).indices]
    return (neighbours == labels[:, None]).float().mean().item()


def map_2d(z: torch.Tensor) -> torch.Tensor:
    """The latent itself when it has two dimensions, its t-SNE embedding otherwise. Scaled to [-1, 1]."""
    if z.shape[1] > 2:
        z = torch.tensor(TSNE(n_components=2, perplexity=30, random_state=0).fit_transform(z.cpu().numpy()))
    xy = z.cpu() - z.cpu().mean(0)
    return xy / xy.abs().max()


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


@torch.no_grad()
def evaluate(model: Autoencoder, digits: torch.Tensor, labels: torch.Tensor, examples: torch.Tensor) -> dict:
    z = model.encode(digits[:MAP_POINTS])
    map_labels = labels[:MAP_POINTS].cpu()
    xy = map_2d(z)
    centres = torch.stack([xy[map_labels == d].median(0).values for d in range(10)])
    exemplars = torch.stack(
        [
            digits[:MAP_POINTS][labels[:MAP_POINTS] == d][(xy[map_labels == d] - centres[d]).norm(dim=1).argmin()]
            for d in range(10)
        ]
    )
    return {
        "reconstruction_mse": F.mse_loss(model.decode(model.encode(digits)), digits).item(),
        "digit_agreement": neighbour_agreement(z, labels[:MAP_POINTS]),
        "reconstruction": model.decode(model.encode(examples)),
        "map": xy,
        "centres": centres,
        "exemplars": exemplars,
    }


def main() -> None:
    train_digits, _ = load_mnist(train=True)
    test_digits, test_labels = load_mnist(train=False)
    examples = torch.stack([test_digits[(test_labels == label).nonzero()[0, 0]] for label in EXAMPLE_LABELS])

    results = {}
    for latent_dim in LATENT_SIZES:
        print(f"latent size {latent_dim}")
        results[latent_dim] = evaluate(train(train_digits, latent_dim), test_digits, test_labels, examples)
        r = results[latent_dim]
        print(f"  reconstruction MSE {r['reconstruction_mse']:.4f}  same-digit neighbours {r['digit_agreement']:.3f}")
    mean_image_mse = F.mse_loss(train_digits.mean(0).expand_as(test_digits), test_digits).item()

    map_rows = math.ceil(len(LATENT_SIZES) / 3)
    fig = plt.figure(figsize=(14, 4 + 4 * map_rows))
    grid = fig.add_gridspec(1 + map_rows, 3, height_ratios=[1.1, *[1] * map_rows])
    ax = fig.add_subplot(grid[0, :2])
    ax.imshow(
        tile(torch.stack([examples, *[results[d]["reconstruction"] for d in LATENT_SIZES]])),
        cmap="gray_r",
        vmin=0,
        vmax=1,
    )
    ax.set_yticks(
        [GRID * (i + 0.5) for i in range(len(LATENT_SIZES) + 1)], ["input", *[f"d={d}" for d in LATENT_SIZES]]
    )
    ax.set_xticks([])
    ax.set_title("held-out digits and their reconstructions", fontsize=10)
    ax = fig.add_subplot(grid[0, 2])
    ax.plot(
        LATENT_SIZES, [results[d]["reconstruction_mse"] for d in LATENT_SIZES], marker="o", label="reconstruction MSE"
    )
    ax.axhline(mean_image_mse, color="gray", ls="--", lw=1, label="always output the mean digit")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("latent size d")
    twin = ax.twinx()
    twin.plot(
        LATENT_SIZES,
        [results[d]["digit_agreement"] for d in LATENT_SIZES],
        marker="s",
        color="C3",
        label="neighbours with the same digit (right axis)",
    )
    twin.set_ylabel("share of neighbours with the same digit", color="C3")
    handles = ax.get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
    twin.legend(handles=handles, fontsize=8, loc="center right")
    map_labels = test_labels[:MAP_POINTS].cpu()
    for i, d in enumerate(LATENT_SIZES):
        ax = fig.add_subplot(grid[1 + i // 3, i % 3])
        xy = results[d]["map"]
        ax.scatter(xy[:, 0], xy[:, 1], c=map_labels, cmap="tab10", s=3)
        for digit, centre in enumerate(results[d]["centres"]):
            ax.annotate(
                str(digit),
                centre.tolist(),
                fontsize=13,
                weight="bold",
                ha="center",
                va="center",
                bbox={"boxstyle": "round", "fc": "white", "ec": plt.cm.tab10(digit)},
            )
        ax.set_xticks([])
        ax.set_yticks([])
        kind = "the latent itself" if d == 2 else "t-SNE of the latent"
        ax.set_title(f"d={d}: {kind}, same-digit neighbours {results[d]['digit_agreement']:.2f}", fontsize=10)
    fig.tight_layout()

    write(
        "mnist_autoencoder",
        {
            "latent_sizes": LATENT_SIZES,
            "train_steps": TRAIN_STEPS,
            "batch_size": BATCH,
            "pixels": GRID * GRID,
            "neighbours": NEIGHBOURS,
            "mean_image_mse": round(mean_image_mse, 5),
            "example_labels": EXAMPLE_LABELS,
            "examples": pack(examples),
            "map_labels": map_labels.tolist(),
            "models": [
                {
                    "latent_size": d,
                    "map_kind": "latent" if d == 2 else "tsne",
                    "reconstruction_mse": round(results[d]["reconstruction_mse"], 5),
                    "digit_neighbour_agreement": round(results[d]["digit_agreement"], 4),
                    "reconstruction": pack(results[d]["reconstruction"]),
                    "map_xy": [[round(v, 3) for v in point] for point in results[d]["map"].tolist()],
                    "cluster_centres": [[round(v, 3) for v in point] for point in results[d]["centres"].tolist()],
                    "exemplars": pack(results[d]["exemplars"]),
                }
                for d in LATENT_SIZES
            ],
        },
        fig,
    )


if __name__ == "__main__":
    main()
