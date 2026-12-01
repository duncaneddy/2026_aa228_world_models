# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "numpy", "matplotlib"]
# ///
"""The data manifold: a pendulum seen through a camera.

A damped pendulum with a torque input has two state variables, the angle theta and the angular
velocity omega:

    omega' = omega + dt * (-(g / l) * sin(theta) - c * omega + a)
    theta' = theta + dt * omega'

The observation is a pair of consecutive 32 x 32 camera frames, 2048 numbers. Those 2048 numbers
are produced from two, so the observations lie on a two-dimensional surface inside pixel space.

The script trains two world models with an 8-D latent on these image pairs, one on one-step
prediction and one on 8-step rollouts, and records:

  - the true phase portrait (unforced trajectories spiralling to rest),
  - a 3-D PCA of the raw pixels,
  - a 3-D PCA of the latent, with lines of constant theta and constant omega drawn through it:
    the observations form a curved 2-D sheet, the phase plane bent,
  - open-loop rollouts in latent space beside the encoded true trajectories,
  - the same rollouts decoded to image pairs and matched to the nearest real observation on a
    dense grid of states. That gives the (theta, omega) each prediction looks like, and how far
    the predicted images are from any real pendulum image. The rollout-trained model keeps
    producing real pendulum images; the one-step model drifts away from them.

    uv run scripts/pendulum_manifold.py

Takes about five minutes on one GPU.
Writes deck/data/pendulum_manifold.json and a preview deck/data/pendulum_manifold.png.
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

plt.switch_backend("Agg")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deck" / "data"  # figure data read by the slides
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

G_OVER_L = 9.81  # 1 / s^2
DAMPING = 0.3  # 1 / s
DT = 0.1  # s
TORQUE_MAX = 2.0  # rad / s^2
THETA_MAX = 2.2  # the largest swing in the data (rad)
ENERGY_MAX = G_OVER_L * (1 - math.cos(THETA_MAX))  # energy of a pendulum released from rest at THETA_MAX
OMEGA_MAX = math.sqrt(2 * ENERGY_MAX)  # its speed at the bottom (rad / s)

SIZE = 32  # camera frames are SIZE x SIZE
ROD = 11.0  # rod length in pixels

LATENT = 8
TRAIN_STEPS = 20_000
EPISODES = 5000
BATCH = 256
UNROLL = 8
MAP_POINTS = 4000
GRID_LINES = 9
ROLLOUT_STEPS = 100
ROLLOUT_STARTS = [(-2.0, 0.0), (-1.4, 2.5), (-0.7, -3.0), (0.6, 3.2), (1.3, -2.2), (2.0, 0.5)]
REFERENCE_GRID = 200  # real observations on a REFERENCE_GRID x REFERENCE_GRID grid of states
REFERENCE_THETA = 3.0  # the grid covers more than the training states
REFERENCE_OMEGA = 1.3 * OMEGA_MAX
FILM_FRAMES = 10
FILM_STRIDE = 2


def step(theta: torch.Tensor, omega: torch.Tensor, torque: torch.Tensor):
    """One step of the true dynamics (semi-implicit Euler)."""
    omega = omega + DT * (-G_OVER_L * torch.sin(theta) - DAMPING * omega + torque)
    return theta + DT * omega, omega


def render(theta: torch.Tensor) -> torch.Tensor:
    """One camera frame per angle, shape (n, SIZE, SIZE). theta = 0 hangs straight down."""
    pixels = torch.arange(SIZE, device=DEVICE, dtype=torch.float32)
    rows, cols = pixels[None, :, None], pixels[None, None, :]
    centre = (SIZE - 1) / 2
    frame = torch.zeros(len(theta), SIZE, SIZE, device=DEVICE)
    for fraction in torch.linspace(0.1, 1.0, 10):
        row = centre + fraction * ROD * torch.cos(theta)[:, None, None]
        col = centre + fraction * ROD * torch.sin(theta)[:, None, None]
        width, weight = (2.0, 1.0) if fraction == 1.0 else (0.8, 0.35)  # the bob, then the rod
        frame = frame + weight * torch.exp(-((rows - row) ** 2 + (cols - col) ** 2) / (2 * width**2))
    return frame.clamp(0, 1)


def observe(theta: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """The previous and the current camera frame, shape (n, 2, SIZE, SIZE).

    The dynamics give theta_previous = theta - DT * omega exactly, so the pair of frames
    determines both state variables.
    """
    return torch.stack([render(theta - DT * omega), render(theta)], 1)


def speed_limit(theta: torch.Tensor) -> torch.Tensor:
    """The speed at which a pendulum at angle theta has energy ENERGY_MAX."""
    return torch.sqrt(2 * (ENERGY_MAX - G_OVER_L * (1 - torch.cos(theta))).clamp(min=0))


def sample_states(n: int):
    """States with energy below ENERGY_MAX. Without torque the pendulum never leaves this set."""
    theta = (torch.rand(n, device=DEVICE) * 2 - 1) * THETA_MAX
    omega = (torch.rand(n, device=DEVICE) * 2 - 1) * speed_limit(theta)
    return theta, omega


def reference_observations():
    """Real observations on a dense grid of states: the states (n, 2) and the flattened image pairs."""
    theta = torch.linspace(-REFERENCE_THETA, REFERENCE_THETA, REFERENCE_GRID, device=DEVICE)
    omega = torch.linspace(-REFERENCE_OMEGA, REFERENCE_OMEGA, REFERENCE_GRID, device=DEVICE)
    states = torch.cartesian_prod(theta, omega)
    return states, observe(states[:, 0], states[:, 1]).flatten(1)


def nearest_real(frames: torch.Tensor, reference_states: torch.Tensor, reference_obs: torch.Tensor):
    """For each image pair, the state of the nearest real observation and the RMS pixel distance to it."""
    distance, index = torch.cdist(frames.flatten(1), reference_obs).min(1)
    return reference_states[index], distance / math.sqrt(reference_obs.shape[1])


def sample_episodes(n: int, length: int):
    """Play data: short episodes from random states with random torques.

    Returns observations (n, length + 1, 2, SIZE, SIZE) and torques (n, length).
    """
    theta, omega = sample_states(n)
    torques = (torch.rand(n, length, device=DEVICE) * 2 - 1) * TORQUE_MAX
    frames = [observe(theta, omega)]
    for t in range(length):
        theta, omega = step(theta, omega, torques[:, t])
        frames.append(observe(theta, omega))
    return torch.stack(frames, 1), torques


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
        pixels = 2 * SIZE * SIZE
        self.encoder = mlp(pixels, hidden, hidden, latent_dim)
        self.predictor = mlp(latent_dim + 1, hidden, hidden, latent_dim)
        self.decoder = mlp(latent_dim, hidden, hidden, pixels)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs.flatten(-3))

    def predict(self, z: torch.Tensor, torque: torch.Tensor) -> torch.Tensor:
        return z + self.predictor(torch.cat([z, torque[:, None] / TORQUE_MAX], -1))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z).unflatten(-1, (2, SIZE, SIZE))


def train(unroll: int) -> WorldModel:
    """Reconstruct o_t, then predict the next `unroll` observations from the model's own latents."""
    torch.manual_seed(0)
    model = WorldModel(LATENT).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, TRAIN_STEPS)
    data_obs, data_torques = sample_episodes(EPISODES, UNROLL)
    for iteration in range(TRAIN_STEPS):
        index = torch.randint(EPISODES, (BATCH,), device=DEVICE)
        obs, torques = data_obs[index], data_torques[index]
        z = model.encode(obs[:, 0])
        loss = F.mse_loss(model.decode(z), obs[:, 0])
        for t in range(unroll):
            z = model.predict(z, torques[:, t])
            loss = loss + F.mse_loss(model.decode(z), obs[:, t + 1]) / unroll
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if iteration % 5000 == 0:
            print(f"  unroll={unroll} step {iteration:>6} loss {loss.item():.5f}", flush=True)
    return model.eval()


def pack(images: torch.Tensor) -> dict:
    """Images in [0, 1] as base64 uint8, with their shape."""
    array = (images.clamp(0, 1) * 255).round().byte().cpu().numpy()
    return {"shape": list(array.shape), "dtype": "uint8", "base64": base64.b64encode(array.tobytes()).decode()}


def rounded(tensor: torch.Tensor, digits: int = 3):
    def walk(value):
        return [walk(v) for v in value] if isinstance(value, list) else round(value, digits)

    return walk(tensor.tolist())


def write(name: str, payload: dict, fig) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stamped = {"generated_utc": datetime.now(UTC).isoformat(timespec="seconds"), **payload}
    (OUT / f"{name}.json").write_text(json.dumps(stamped))
    fig.savefig(OUT / f"{name}.png", dpi=110)
    print(f"wrote {OUT / name}.json and .png")


@torch.no_grad()
def analyse(model: WorldModel) -> dict:
    torch.manual_seed(1)

    # Observations spread over the training states, their raw-pixel PCA and their latents.
    theta, omega = sample_states(MAP_POINTS)
    obs = observe(theta, omega)
    pixels = obs.flatten(1)
    centred = pixels - pixels.mean(0)
    _, singular, axes = torch.linalg.svd(centred, full_matrices=False)
    pixel_pca = centred @ axes[:3].T
    pixel_variance = singular**2 / (singular**2).sum()
    latent = model.encode(obs)
    latent_mean = latent.mean(0)
    _, latent_singular, latent_axes = torch.linalg.svd(latent - latent_mean, full_matrices=False)
    latent_variance = latent_singular**2 / (latent_singular**2).sum()

    def view(z: torch.Tensor) -> torch.Tensor:
        """Coordinates on the three leading principal components of the latent."""
        return (z - latent_mean) @ latent_axes[:3].T

    # Lines of constant theta and of constant omega, carried into the latent.
    ticks_theta = torch.linspace(-0.9 * THETA_MAX, 0.9 * THETA_MAX, GRID_LINES, device=DEVICE)
    ticks_omega = torch.linspace(-0.9 * OMEGA_MAX, 0.9 * OMEGA_MAX, GRID_LINES, device=DEVICE)
    fraction = torch.linspace(-1, 1, 60, device=DEVICE)
    constant_theta = torch.stack([model.encode(observe(t.expand(60), fraction * speed_limit(t))) for t in ticks_theta])
    reach = [torch.acos(1 - (ENERGY_MAX - w**2 / 2) / G_OVER_L).clamp(max=THETA_MAX) for w in ticks_omega]
    constant_omega = torch.stack(
        [model.encode(observe(fraction * a, w.expand(60))) for a, w in zip(reach, ticks_omega)]
    )

    # Unforced trajectories: the truth, its encoding, and the model's open-loop rollout.
    start = torch.tensor(ROLLOUT_STARTS, device=DEVICE)
    theta_t, omega_t = start[:, 0], start[:, 1]
    zero = torch.zeros(len(start), device=DEVICE)
    z = model.encode(observe(theta_t, omega_t))
    true_states, true_latents, predicted_latents = [start], [z], [z]
    for _ in range(ROLLOUT_STEPS):
        theta_t, omega_t = step(theta_t, omega_t, zero)
        z = model.predict(z, zero)
        true_states.append(torch.stack([theta_t, omega_t], 1))
        true_latents.append(model.encode(observe(theta_t, omega_t)))
        predicted_latents.append(z)
    true_states = torch.stack(true_states, 1)  # (starts, steps + 1, 2)
    true_latents = torch.stack(true_latents, 1)
    predicted_latents = torch.stack(predicted_latents, 1)

    # Decode every rollout latent and match it to the nearest real observation. The same match on
    # the true observations gives a baseline: what the spacing of the grid alone contributes.
    reference_states, reference_obs = reference_observations()
    shape = true_states.shape[:2]
    predicted_states, pixel_distance = nearest_real(
        model.decode(predicted_latents.flatten(0, 1)), reference_states, reference_obs
    )
    true_obs = observe(true_states[..., 0].flatten(), true_states[..., 1].flatten())
    baseline_states, baseline_distance = nearest_real(true_obs, reference_states, reference_obs)
    predicted_states, pixel_distance = predicted_states.view(*shape, 2), pixel_distance.view(shape)
    baseline_error = (baseline_states.view(*shape, 2) - true_states).abs().mean(0)
    error = (predicted_states - true_states).abs().mean(0)  # (steps + 1, 2)

    film = observe(true_states[1, ::FILM_STRIDE][:FILM_FRAMES, 0], true_states[1, ::FILM_STRIDE][:FILM_FRAMES, 1])[:, 1]
    decoded = model.decode(predicted_latents[1, ::FILM_STRIDE][:FILM_FRAMES])[:, 1]
    reconstruction_mse = F.mse_loss(model.decode(latent), obs).item()
    return {
        "theta": theta,
        "omega": omega,
        "pixel_pca": pixel_pca / pixel_pca.abs().max(),
        "pixel_variance": pixel_variance[:8],
        "latent": view(latent),
        "latent_variance": latent_variance,
        "constant_theta": view(constant_theta),
        "constant_omega": view(constant_omega),
        "ticks_theta": ticks_theta,
        "ticks_omega": ticks_omega,
        "true_states": true_states,
        "true_latents": view(true_latents),
        "predicted_latents": view(predicted_latents),
        "predicted_states": predicted_states,
        "pixel_distance": pixel_distance.mean(0),
        "pixel_distance_baseline": baseline_distance.view(shape).mean(0),
        "error": error,
        "error_baseline": baseline_error,
        "film": film,
        "film_states": true_states[1, ::FILM_STRIDE][:FILM_FRAMES],
        "decoded": decoded,
        "reconstruction_mse": reconstruction_mse,
    }


def main() -> None:
    one_step = analyse(train(unroll=1))
    r = analyse(train(unroll=UNROLL))
    seconds = [DT * t for t in range(ROLLOUT_STEPS + 1)]
    print(
        f"reconstruction MSE {r['reconstruction_mse']:.5f}; the three leading components hold "
        f"{r['pixel_variance'][:3].sum().item():.2f} of the pixel variance and "
        f"{r['latent_variance'][:3].sum().item():.2f} of the latent variance"
    )
    for name, result in (("one-step training", one_step), ("rollout training", r)):
        print(
            f"{name}: after {seconds[-1]:.0f} s open loop the mean error is {result['error'][-1, 0].item():.3f} rad "
            f"and {result['error'][-1, 1].item():.3f} rad/s; RMS pixel distance to the nearest real observation "
            f"{result['pixel_distance'][-1].item():.4f} (true-observation grid baseline {result['pixel_distance_baseline'][-1].item():.4f})"
        )

    fig = plt.figure(figsize=(16, 10))
    grid = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.42])
    ax = fig.add_subplot(grid[0, 0])
    for path in r["true_states"].cpu():
        ax.plot(path[:, 0], path[:, 1], lw=1)
    ax.set_xlabel("theta (rad)")
    ax.set_ylabel("omega (rad/s)")
    ax.set_title("true phase portrait, no torque", fontsize=10)
    ax = fig.add_subplot(grid[0, 1], projection="3d")
    ax.scatter(*r["pixel_pca"].T.cpu(), c=r["theta"].cpu(), cmap="coolwarm", s=3)
    ax.set_title(f"3-D PCA of the {2 * SIZE * SIZE} pixels, colour = theta", fontsize=10)
    for column, (label, values) in enumerate((("theta", r["theta"]), ("omega", r["omega"]))):
        ax = fig.add_subplot(grid[0, 2 + column], projection="3d")
        ax.scatter(*r["latent"].T.cpu(), c=values.cpu(), cmap="coolwarm", s=2, alpha=0.4)
        for line in r["constant_theta"].cpu():
            ax.plot(*line.T, color="k", lw=0.6)
        for line in r["constant_omega"].cpu():
            ax.plot(*line.T, color="k", lw=0.6, ls="--")
        ax.set_title(
            f"3-D PCA of the latent, colour = {label}\nsolid: constant theta, dashed: constant omega", fontsize=10
        )
    ax = fig.add_subplot(grid[1, 0], projection="3d")
    for i, (true, predicted) in enumerate(zip(r["true_latents"].cpu(), r["predicted_latents"].cpu())):
        ax.plot(*true.T, color=f"C{i}", lw=1)
        ax.plot(*predicted.T, color=f"C{i}", lw=1, ls="--")
    ax.set_title("latent: encoded truth (solid),\nopen-loop rollout (dashed)", fontsize=10)
    ax = fig.add_subplot(grid[1, 1])
    for i, (true, predicted) in enumerate(zip(r["true_states"].cpu(), r["predicted_states"].cpu())):
        ax.plot(true[:, 0], true[:, 1], color=f"C{i}", lw=1)
        ax.plot(predicted[:, 0], predicted[:, 1], color=f"C{i}", lw=1, ls="--")
    ax.set_xlabel("theta (rad)")
    ax.set_ylabel("omega (rad/s)")
    ax.set_title("decoded rollout, matched to the\nnearest real observation (dashed)", fontsize=10)
    ax = fig.add_subplot(grid[1, 2])
    for name, result, style in (("rollout training", r, "-"), ("one-step training", one_step, ":")):
        ax.plot(seconds, result["error"][:, 0].cpu(), style, color="C0", label=f"theta error (rad), {name}")
        ax.plot(seconds, result["error"][:, 1].cpu(), style, color="C1", label=f"omega error (rad/s), {name}")
    ax.plot(
        seconds,
        r["error_baseline"][:, 0].cpu(),
        color="gray",
        lw=0.8,
        label="true observations through the same readout (grid baseline)",
    )
    ax.plot(seconds, r["error_baseline"][:, 1].cpu(), color="gray", lw=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("seconds of open-loop rollout")
    ax.legend(fontsize=7)
    ax = fig.add_subplot(grid[1, 3])
    ax.plot(seconds, r["pixel_distance"].cpu(), label="rollout training")
    ax.plot(seconds, one_step["pixel_distance"].cpu(), ":", label="one-step training")
    ax.plot(
        seconds, r["pixel_distance_baseline"].cpu(), color="gray", lw=0.8, label="true observations (grid baseline)"
    )
    ax.set_yscale("log")
    ax.set_xlabel("seconds of open-loop rollout")
    ax.legend(fontsize=8)
    ax.set_title("RMS pixel distance from the decoded rollout\nto the nearest real observation", fontsize=9)
    ax = fig.add_subplot(grid[2, :])
    strip = torch.cat([r["film"], r["decoded"]], 0).view(2, FILM_FRAMES, SIZE, SIZE)
    ax.imshow(strip.permute(0, 2, 1, 3).flatten(0, 1).flatten(1, 2).clamp(0, 1).cpu(), cmap="gray_r", vmin=0, vmax=1)
    ax.set_yticks([SIZE * 0.5, SIZE * 1.5], ["truth", "rollout"])
    ax.set_xticks(
        [SIZE * (i + 0.5) for i in range(FILM_FRAMES)], [f"{DT * FILM_STRIDE * i:.1f} s" for i in range(FILM_FRAMES)]
    )
    fig.tight_layout()

    write(
        "pendulum_manifold",
        {
            "g_over_l": G_OVER_L,
            "damping": DAMPING,
            "dt": DT,
            "torque_max": TORQUE_MAX,
            "frame_size": SIZE,
            "pixels_per_observation": 2 * SIZE * SIZE,
            "state_variables": 2,
            "latent_size": LATENT,
            "train_steps": TRAIN_STEPS,
            "reconstruction_mse": round(r["reconstruction_mse"], 6),
            "pixel_variance_fraction": rounded(r["pixel_variance"], 4),
            "latent_variance_fraction": rounded(r["latent_variance"], 4),
            "unroll": UNROLL,
            "map": {
                "theta": rounded(r["theta"]),
                "omega": rounded(r["omega"]),
                "pixel_pca_xyz": rounded(r["pixel_pca"]),
                "latent_xyz": rounded(r["latent"]),
            },
            "grid": {
                "theta_values": rounded(r["ticks_theta"]),
                "omega_values": rounded(r["ticks_omega"]),
                "constant_theta_xyz": rounded(r["constant_theta"]),
                "constant_omega_xyz": rounded(r["constant_omega"]),
            },
            "rollouts": {
                "seconds": [round(s, 3) for s in seconds],
                "true_states": rounded(r["true_states"]),
                "true_latent_xyz": rounded(r["true_latents"]),
                "predicted_latent_xyz": rounded(r["predicted_latents"]),
                "predicted_states": rounded(r["predicted_states"]),
                "mean_abs_error": rounded(r["error"], 4),
                "mean_abs_error_grid_baseline": rounded(r["error_baseline"], 4),
                "rms_pixel_distance_to_nearest_real_observation": rounded(r["pixel_distance"], 5),
                "rms_pixel_distance_grid_baseline": rounded(r["pixel_distance_baseline"], 5),
                "reference_grid": REFERENCE_GRID,
                "one_step_training": {
                    "predicted_states": rounded(one_step["predicted_states"]),
                    "mean_abs_error": rounded(one_step["error"], 4),
                    "rms_pixel_distance_to_nearest_real_observation": rounded(one_step["pixel_distance"], 5),
                },
            },
            "film": {
                "seconds": [round(DT * FILM_STRIDE * i, 2) for i in range(FILM_FRAMES)],
                "states": rounded(r["film_states"]),
                "true_frames": pack(r["film"]),
                "rollout_frames": pack(r["decoded"]),
            },
        },
        fig,
    )


if __name__ == "__main__":
    main()
