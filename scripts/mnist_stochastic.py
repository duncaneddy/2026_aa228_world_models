# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "torchvision", "numpy", "matplotlib"]
# ///
"""Predicting a distribution: direct, Gaussian, mixture and flow-matching heads on a slippery grid.

The MNIST shift world is made stochastic: the commanded action is executed 80% of the time.
Otherwise the digit moves in the opposite direction (10%) or to one of the two sides (5% each).
The next observation is now one of four images, and the model cannot know which.

Four predictors of the next latent share one frozen encoder and decoder:

  direct    one point, trained with squared error; it lands on the average of the outcomes
  gaussian  a mean and a standard deviation per latent dimension, sampled (Dreamer v1 style)
  mixture   several Gaussians with one shared standard deviation per latent dimension, and a weight
            for each; a sample picks one component by its weight and then draws from that component
  flow      a velocity field that carries Gaussian noise to a sample of the next latent
            (conditional flow matching; tau = 0 is noise and tau = 1 is data)

Each sampled latent is decoded and compared with the four real outcomes: how close is it to
the nearest one, and how often is the nearest one the commanded outcome, the opposite one or
each of the two side ones?

    uv run scripts/mnist_stochastic.py

Takes about two minutes on one GPU.
Writes deck/data/mnist_stochastic.json and a preview deck/data/mnist_stochastic.png.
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
BATCH = 256
P_COMMANDED, P_OPPOSITE, P_SIDE = 0.8, 0.1, 0.05  # the executed move, relative to the commanded one
OPPOSITE = torch.tensor([1, 0, 3, 2], device=DEVICE)  # index of the action opposite to each action
# TRANSITION[a, e]: the probability that commanded action a is executed as action e
TRANSITION = torch.full((len(ACTIONS), len(ACTIONS)), P_SIDE, device=DEVICE)
TRANSITION[torch.arange(len(ACTIONS)), torch.arange(len(ACTIONS))] = P_COMMANDED
TRANSITION[torch.arange(len(ACTIONS)), OPPOSITE] = P_OPPOSITE
SIDES = torch.tensor([[2, 3], [2, 3], [0, 1], [0, 1]], device=DEVICE)  # the two side moves of each action
MODEL_STEPS = 15_000
GAUSSIAN_STEPS = 10_000
MIXTURE_STEPS = 20_000
MIXTURE_COMPONENTS = 4
FLOW_STEPS = 20_000
EULER_STEPS = 20
TIME_FREQUENCIES = 8
EVAL_STATES = 500
EVAL_SAMPLES = 64
EXAMPLE_LABELS = [2, 5, 7, 4]
EXAMPLE_ACTION = ACTIONS.index("right")
SHOWN_SAMPLES = 6
PATH_SAMPLES = 200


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


def slippery_pairs(digits: torch.Tensor, n: int):
    """One step of the slippery world: observation, commanded action, next observation."""
    index = torch.randint(len(digits), (n,), device=DEVICE)
    offset = torch.randint(GRID, (n, 2), device=DEVICE)
    action = torch.randint(len(ACTIONS), (n,), device=DEVICE)
    executed = torch.multinomial(TRANSITION[action], 1).squeeze(1)
    return render(digits[index], offset), action, render(digits[index], (offset + STEP * MOVES[executed]) % GRID)


def outcomes(digits: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """The four possible next observations, shape (n, 4, 28, 28), in the order of ACTIONS."""
    return torch.stack([render(digits, (offset + STEP * move) % GRID) for move in MOVES], 1)


def time_features(tau: torch.Tensor) -> torch.Tensor:
    angles = 2 * math.pi * tau[:, None] * torch.arange(1, TIME_FREQUENCIES + 1, device=DEVICE)
    return torch.cat([angles.cos(), angles.sin()], -1)


class Heads(nn.Module):
    """Three predictors of the next latent that output a distribution instead of a point."""

    def __init__(self):
        super().__init__()
        context = LATENT + len(ACTIONS)
        self.gaussian = mlp(context, 512, 512, 2 * LATENT)
        self.velocity = mlp(LATENT + 2 * TIME_FREQUENCIES + context, 512, 512, 512, LATENT)
        self.mixture = mlp(context, 512, 512, MIXTURE_COMPONENTS * (1 + LATENT) + LATENT)

    @staticmethod
    def context(z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return torch.cat([z, F.one_hot(action, len(ACTIONS)).float()], -1)

    def gaussian_parameters(self, z: torch.Tensor, action: torch.Tensor):
        mean, log_std = self.gaussian(self.context(z, action)).chunk(2, -1)
        return mean, log_std.clamp(-5, 2)

    def mixture_parameters(self, z: torch.Tensor, action: torch.Tensor):
        """Log-weights (n, K), means (n, K, LATENT) and the log standard deviations the components share."""
        logits, log_std, mean = self.mixture(self.context(z, action)).split(
            [MIXTURE_COMPONENTS, LATENT, MIXTURE_COMPONENTS * LATENT], -1
        )
        mean = mean.view(len(z), MIXTURE_COMPONENTS, LATENT)
        return logits.log_softmax(-1), mean, log_std.clamp(-5, 2)[:, None].expand_as(mean)

    def flow_velocity(self, x: torch.Tensor, tau: torch.Tensor, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.velocity(torch.cat([x, time_features(tau), self.context(z, action)], -1))

    @torch.no_grad()
    def sample_gaussian(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        mean, log_std = self.gaussian_parameters(z, action)
        return mean + log_std.exp() * torch.randn_like(mean)

    @torch.no_grad()
    def sample_mixture(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Pick one component by its weight, then draw from that component."""
        log_weight, mean, log_std = self.mixture_parameters(z, action)
        chosen = torch.multinomial(log_weight.exp(), 1)[:, :, None].expand(-1, -1, LATENT)
        mean, log_std = mean.gather(1, chosen).squeeze(1), log_std.gather(1, chosen).squeeze(1)
        return mean + log_std.exp() * torch.randn_like(mean)

    @torch.no_grad()
    def sample_flow(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Euler integration from noise at tau = 0 to a sample at tau = 1. Returns every step."""
        x = torch.randn_like(z)
        path = [x]
        for k in range(EULER_STEPS):
            tau = torch.full((len(z),), k / EULER_STEPS, device=DEVICE)
            x = x + self.flow_velocity(x, tau, z, action) / EULER_STEPS
            path.append(x)
        return torch.stack(path, 1)


def train_model(digits: torch.Tensor) -> WorldModel:
    """Encoder, decoder and the direct predictor, trained on pixels."""
    torch.manual_seed(0)
    model = WorldModel(LATENT).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(MODEL_STEPS):
        obs, action, next_obs = slippery_pairs(digits, BATCH)
        z = model.encode(obs)
        loss = F.mse_loss(model.decode(z), obs) + F.mse_loss(model.decode(model.predict(z, action)), next_obs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 5000 == 0:
            print(f"  world model step {step:>6} loss {loss.item():.4f}", flush=True)
    return model.eval().requires_grad_(False)


def train_heads(digits: torch.Tensor, model: WorldModel, mean: torch.Tensor, std: torch.Tensor) -> Heads:
    """Every head predicts the next latent, standardised with the dataset mean and std."""
    heads = Heads().to(DEVICE)
    steps = max(GAUSSIAN_STEPS, MIXTURE_STEPS, FLOW_STEPS)
    optimizer = torch.optim.Adam(heads.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for step in range(steps):
        obs, action, next_obs = slippery_pairs(digits, BATCH)
        z = (model.encode(obs) - mean) / std
        z_next = (model.encode(next_obs) - mean) / std
        loss = torch.zeros((), device=DEVICE)
        if step < GAUSSIAN_STEPS:
            mu, log_std = heads.gaussian_parameters(z, action)
            nll = (log_std + 0.5 * ((z_next - mu) / log_std.exp()) ** 2).mean()
            loss = loss + nll
        if step < FLOW_STEPS:
            noise = torch.randn_like(z_next)
            tau = torch.rand(len(z), device=DEVICE)
            x = tau[:, None] * z_next + (1 - tau[:, None]) * noise
            flow_loss = F.mse_loss(heads.flow_velocity(x, tau, z, action), z_next - noise)
            loss = loss + flow_loss
        if step < MIXTURE_STEPS:
            log_weight, mu, log_std = heads.mixture_parameters(z, action)
            log_density = -(log_std + 0.5 * ((z_next[:, None] - mu) / log_std.exp()) ** 2).sum(-1)
            mixture_nll = -(log_weight + log_density).logsumexp(-1).mean() / LATENT
            loss = loss + mixture_nll
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 5000 == 0:
            print(
                f"  heads step {step:>6} flow loss {flow_loss.item():.4f} mixture nll {mixture_nll.item():.4f}",
                flush=True,
            )
    return heads.eval()


def nearest_outcome(frames: torch.Tensor, possible: torch.Tensor):
    """For frames (n, s, 28, 28) and outcomes (n, 4, 28, 28): MSE to the nearest outcome and its index."""
    distance = ((frames[:, :, None] - possible[:, None]) ** 2).mean((-1, -2))
    return distance.min(-1)


def main() -> None:
    train_digits, _ = load_mnist(train=True)
    test_digits, test_labels = load_mnist(train=False)
    model = train_model(train_digits)
    with torch.no_grad():
        z = model.encode(slippery_pairs(train_digits, 20_000)[0])
        mean, std = z.mean(0), z.std(0)
    heads = train_heads(train_digits, model, mean, std)

    def sample(kind: str, obs: torch.Tensor, action: torch.Tensor, samples: int):
        """Decoded samples (n, samples, 28, 28) and, for the flow head, the latent paths."""
        z = ((model.encode(obs) - mean) / std).repeat_interleave(samples, 0)
        action = action.repeat_interleave(samples, 0)
        if kind == "flow":
            path = heads.sample_flow(z, action)
        else:
            path = (heads.sample_mixture if kind == "mixture" else heads.sample_gaussian)(z, action)[:, None]
        frames = model.decode(path[:, -1] * std + mean).view(len(obs), samples, GRID, GRID)
        return frames, path.view(len(obs), samples, -1, LATENT)

    with torch.no_grad():
        torch.manual_seed(1)
        index = torch.randint(len(test_digits), (EVAL_STATES,), device=DEVICE)
        offset = torch.randint(GRID, (EVAL_STATES, 2), device=DEVICE)
        action = torch.randint(len(ACTIONS), (EVAL_STATES,), device=DEVICE)
        obs = render(test_digits[index], offset)
        possible = outcomes(test_digits[index], offset)
        expected = (TRANSITION[action][:, :, None, None] * possible).sum(1)

        direct = model.decode(model.predict(model.encode(obs), action))
        direct_distance, _ = nearest_outcome(direct[:, None], possible)
        floor, _ = nearest_outcome(model.decode(model.encode(possible.flatten(0, 1))).view_as(possible), possible)
        metrics = {
            "autoencoder_floor_mse": floor.mean().item(),
            "direct": {
                "nearest_outcome_mse": direct_distance.mean().item(),
                "mse_to_average_of_outcomes": F.mse_loss(direct, expected).item(),
            },
        }
        for kind in ("gaussian", "flow", "mixture"):
            frames, _ = sample(kind, obs, action, EVAL_SAMPLES)
            distance, nearest = nearest_outcome(frames, possible)
            # The two side moves of an action are the two that are neither it nor its opposite; SIDES lists
            # them in the order of ACTIONS, so the shares are of the first and the second of those.
            metrics[kind] = {
                "nearest_outcome_mse": distance.mean().item(),
                "commanded_outcome_share": (nearest == action[:, None]).float().mean().item(),
                "opposite_outcome_share": (nearest == OPPOSITE[action][:, None]).float().mean().item(),
                "side_outcome_shares": [
                    (nearest == SIDES[action][:, k, None]).float().mean().item() for k in range(SIDES.shape[1])
                ],
            }
        print(json.dumps(metrics, indent=1))

        example_index = torch.stack([(test_labels == label).nonzero()[0, 0] for label in EXAMPLE_LABELS])
        centre = torch.zeros(len(example_index), 2, dtype=torch.long, device=DEVICE)
        example_action = torch.full((len(example_index),), EXAMPLE_ACTION, device=DEVICE)
        example_obs = render(test_digits[example_index], centre)
        example_outcomes = outcomes(test_digits[example_index], centre)
        example_direct = model.decode(model.predict(model.encode(example_obs), example_action))
        example_expected = (TRANSITION[example_action][:, :, None, None] * example_outcomes).sum(1)
        example_mean, example_log_std = heads.gaussian_parameters(
            (model.encode(example_obs) - mean) / std, example_action
        )
        example = {}
        for kind in ("gaussian", "flow", "mixture"):
            frames, path = sample(kind, example_obs, example_action, PATH_SAMPLES)
            example[kind] = {"frames": frames[:, :SHOWN_SAMPLES], "pixel_std": frames.std(1), "path": path}

        # The mixture the head returns for the first example: the weight of every component, the decoded mean
        # of every component and the outcome that mean is nearest to.
        log_weight, component_mean, component_log_std = heads.mixture_parameters(
            (model.encode(example_obs[:1]) - mean) / std, example_action[:1]
        )
        component_frames = model.decode(component_mean[0] * std + mean)
        _, component_outcome = nearest_outcome(component_frames[None], example_outcomes[:1])

        # The flow paths of the first example, projected onto the two leading principal components
        # of the outcome latents, with the outcome that each sample ends nearest to.
        path = example["flow"]["path"][0]
        outcome_z = (model.encode(example_outcomes[0]) - mean) / std
        centre_z = outcome_z.mean(0)
        _, _, axes = torch.linalg.svd(outcome_z - centre_z, full_matrices=False)
        path_xy = (path - centre_z) @ axes[:2].T
        outcome_xy = (outcome_z - centre_z) @ axes[:2].T
        flow_frames = model.decode(path[:, -1] * std + mean)
        _, path_nearest = nearest_outcome(flow_frames[None], example_outcomes[:1])

    shown = SHOWN_SAMPLES
    fig = plt.figure(figsize=(14, 9))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.5], width_ratios=[1.6, 1])
    ax = fig.add_subplot(grid[0, :])
    rows = torch.cat(
        [
            example_obs[:, None],
            example_outcomes,
            example_direct[:, None],
            example["gaussian"]["frames"][:, :shown],
            example["flow"]["frames"][:, :shown],
            example["mixture"]["frames"][:, :shown],
            (example["flow"]["pixel_std"] / example["flow"]["pixel_std"].amax((-1, -2), keepdim=True))[:, None],
        ],
        1,
    )
    ax.imshow(tile(rows), cmap="gray_r", vmin=0, vmax=1)
    names = [
        "o_t",
        *[f"true {a}" for a in ACTIONS],
        "direct",
        *["gaussian"] * shown,
        *["flow"] * shown,
        *["mixture"] * shown,
        "flow std",
    ]
    ax.set_xticks([GRID * (i + 0.5) for i in range(len(names))], names, fontsize=7)
    ax.set_yticks([])
    ax.set_title(
        f"commanded action: {ACTIONS[EXAMPLE_ACTION]}, executed with probability {P_COMMANDED:.1f}", fontsize=10
    )
    ax = fig.add_subplot(grid[1, 0])
    for line, nearest in zip(path_xy.cpu(), path_nearest[0].cpu()):
        ax.plot(line[:, 0], line[:, 1], color=f"C{int(nearest)}", lw=0.4, alpha=0.5)
    ax.scatter(
        outcome_xy[:, 0].cpu(),
        outcome_xy[:, 1].cpu(),
        c=[f"C{i}" for i in range(len(ACTIONS))],
        s=140,
        marker="*",
        edgecolor="k",
        zorder=3,
    )
    for name, point in zip(ACTIONS, outcome_xy.cpu()):
        ax.annotate(name, point, textcoords="offset points", xytext=(8, 8), fontsize=9)
    ax.set_title(f"{PATH_SAMPLES} flow paths from noise to the four outcome latents (first example)", fontsize=10)
    ax = fig.add_subplot(grid[1, 1])
    kinds = ["direct", "gaussian", "mixture", "flow"]
    ax.bar(kinds, [metrics[k]["nearest_outcome_mse"] for k in kinds], color=["gray", "C1", "C2", "C0"])
    ax.axhline(metrics["autoencoder_floor_mse"], color="k", ls="--", lw=1, label="autoencoder floor")
    ax.set_ylabel("pixel MSE to the nearest real outcome")
    ax.set_title(
        f"share of samples nearest the commanded outcome\ntruth {P_COMMANDED:.2f}, flow "
        f"{metrics['flow']['commanded_outcome_share']:.2f}, mixture {metrics['mixture']['commanded_outcome_share']:.2f}, "
        f"gaussian {metrics['gaussian']['commanded_outcome_share']:.2f}",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    fig.tight_layout()

    def rounded(tensor: torch.Tensor) -> list:
        return [[[round(v, 3) for v in point] for point in line] for line in tensor.tolist()]

    def round_metrics(value):
        if isinstance(value, dict):
            return {k: round_metrics(v) for k, v in value.items()}
        return [round(v, 5) for v in value] if isinstance(value, list) else round(value, 5)

    write(
        "mnist_stochastic",
        {
            "latent_size": LATENT,
            "outcome_probabilities": {"commanded": P_COMMANDED, "opposite": P_OPPOSITE, "each_side": P_SIDE},
            "example_outcome_probabilities": TRANSITION[EXAMPLE_ACTION].tolist(),
            "euler_steps": EULER_STEPS,
            "eval_states": EVAL_STATES,
            "eval_samples": EVAL_SAMPLES,
            "actions": ACTIONS,
            "metrics": round_metrics(metrics),
            "example_labels": EXAMPLE_LABELS,
            "example_action": ACTIONS[EXAMPLE_ACTION],
            "obs": pack(example_obs),
            "outcomes": pack(example_outcomes),
            "direct": pack(example_direct),
            "average_of_outcomes": pack(example_expected),
            "gaussian_mean": pack(model.decode(example_mean * std + mean)),
            "gaussian_latent": {
                "mean": [round(v, 3) for v in example_mean[0].tolist()],
                "std": [round(v, 3) for v in example_log_std[0].exp().tolist()],
            },
            "gaussian_samples": pack(example["gaussian"]["frames"]),
            "mixture": {
                "components": MIXTURE_COMPONENTS,
                "weights": [round(v, 4) for v in log_weight[0].exp().tolist()],
                "mean_std": [round(v, 3) for v in component_log_std[0].exp().mean(-1).tolist()],
                "nearest_outcome": component_outcome[0].tolist(),
                "means": pack(component_frames[None]),
                "samples": pack(example["mixture"]["frames"]),
            },
            "flow_samples": pack(example["flow"]["frames"]),
            "gaussian_pixel_std": pack(example["gaussian"]["pixel_std"] / example["gaussian"]["pixel_std"].max()),
            "flow_pixel_std": pack(example["flow"]["pixel_std"] / example["flow"]["pixel_std"].max()),
            "flow_paths": {
                "xy": rounded(path_xy),
                "outcome_xy": [[round(v, 3) for v in point] for point in outcome_xy.tolist()],
                "nearest_outcome": path_nearest[0].tolist(),
            },
        },
        fig,
    )


if __name__ == "__main__":
    main()
