# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "numpy", "matplotlib"]
# ///
"""Play data or expert data? Five world models on five mixes of the two.

Two datasets of the same size are collected in the torus world:

  play    thrust that wanders with no task; it visits the whole torus
  expert  a planner that knows the true dynamics, flying between the four goals on the outer
          ring; it demonstrates one task and stays in one part of the world

A world model is trained on each of five mixes, from all play to all expert, always with the
same number of episodes. The data sets are small, so that the mixes differ, and the whole
experiment is repeated on SEEDS independently collected pairs of data sets; the scores are
averaged over those repeats. Each model is scored on:

  - 16-step open-loop prediction on held-out play episodes and on held-out expert episodes,
  - control with MPPI on the demonstrated task (the four outer goals),
  - control with MPPI on quickdraw's benchmark, which adds the four inner-ring goals and starts
    anywhere on the torus.

    uv run scripts/torus_data_mix.py

Takes about forty minutes on one GPU.
Writes deck/data/torus_data_mix.json and a preview deck/data/torus_data_mix.png.
"""

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn

plt.switch_backend("Agg")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deck" / "data"  # figure data read by the slides
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

R_MAJOR = 0.75  # distance from the centre of the torus to the centre of its tube
R_MINOR = 0.25  # radius of the tube
MASS = 0.6
DRAG = 0.3  # 1 / s
THRUST_MAX = 4.0
INIT_SPEED = 1.0  # rad / s
SIM_DT = 1 / 60  # s, one simulator step
FRAME_SKIP = 4  # simulator steps per action
DT = SIM_DT * FRAME_SKIP  # s between observations
EPISODES = 16
EPISODE_STEPS = 64
PLAY_DECAY = 0.85**FRAME_SKIP  # an Ornstein-Uhlenbeck process with decay 0.85 and noise 0.4 per
PLAY_NOISE = 0.4 * math.sqrt(
    (1 - 0.85 ** (2 * FRAME_SKIP)) / (1 - 0.85**2)
)  # simulator step, sampled every FRAME_SKIP steps


def step(state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """The true dynamics: a point mass on a torus with thrust and drag.

    state (..., 4) = (theta, phi, theta_dot, phi_dot), where theta goes around the ring and phi
    around the tube. action (..., 2) is the thrust along each angle, held for FRAME_SKIP
    simulator steps of semi-implicit Euler.
    """
    angle, rate = state[..., :2], state[..., 2:]
    action = action.clamp(-THRUST_MAX, THRUST_MAX)
    for _ in range(FRAME_SKIP):
        rate = rate + SIM_DT * (action / MASS - DRAG * rate)
        angle = (angle + SIM_DT * rate) % (2 * math.pi)
    return torch.cat([angle, rate], -1)


def observe(state: torch.Tensor) -> torch.Tensor:
    """What the agent sees: Cartesian position and velocity, shape (..., 6). The angles stay hidden."""
    theta, phi, theta_dot, phi_dot = state.unbind(-1)
    ring = R_MAJOR + R_MINOR * phi.cos()
    position = torch.stack([ring * theta.cos(), ring * theta.sin(), R_MINOR * phi.sin()], -1)
    along_theta = torch.stack([-ring * theta.sin(), ring * theta.cos(), torch.zeros_like(theta)], -1)
    along_phi = torch.stack(
        [-R_MINOR * phi.sin() * theta.cos(), -R_MINOR * phi.sin() * theta.sin(), R_MINOR * phi.cos()], -1
    )
    velocity = theta_dot[..., None] * along_theta + phi_dot[..., None] * along_phi
    return torch.cat([position, velocity], -1)


def reset(n: int) -> torch.Tensor:
    """Random points on the torus, moving at INIT_SPEED in a random direction."""
    angle = torch.rand(n, 2, device=DEVICE) * 2 * math.pi
    heading = torch.rand(n, device=DEVICE) * 2 * math.pi
    return torch.cat([angle, INIT_SPEED * torch.stack([heading.cos(), heading.sin()], -1)], -1)


def surface_distance(position: torch.Tensor) -> torch.Tensor:
    """Distance from a Cartesian point to the torus surface. Zero for every true observation."""
    to_tube_centre = torch.sqrt((position[..., :2].norm(dim=-1) - R_MAJOR) ** 2 + position[..., 2] ** 2)
    return (to_tube_centre - R_MINOR).abs()


def play(n: int, length: int):
    """Play data: thrust that wanders as an Ornstein-Uhlenbeck process, with no task.

    Returns states (n, length + 1, 4) and actions (n, length, 2).
    """
    state, wander = reset(n), torch.zeros(n, 2, device=DEVICE)
    states, actions = [state], []
    for _ in range(length):
        wander = PLAY_DECAY * wander + PLAY_NOISE * torch.randn(n, 2, device=DEVICE)
        action = (THRUST_MAX * wander).clamp(-THRUST_MAX, THRUST_MAX)
        state = step(state, action)
        states.append(state)
        actions.append(action)
    return torch.stack(states, 1), torch.stack(actions, 1)


LATENT = 32
HIDDEN = 256
UNROLL = 16
TRAIN_STEPS = 10_000
BATCH = 256

HORIZON = 16  # planned steps: 64 simulator steps, about 1.07 s
SAMPLES = 128
NOISE = 2.0  # standard deviation of the sampled thrust around the current plan
TEMPERATURE = 0.075
REPLAN_EVERY = 2  # steps executed from each plan
EFFORT_WEIGHT = 0.02
GOAL_RADIUS = 0.30
HOLD_STEPS = 11  # consecutive steps inside GOAL_RADIUS before a goal counts, about 0.75 s
GOALS_PER_EPISODE = 5
BUDGET = 250  # steps allowed for the whole goal sequence: 1000 simulator steps
EXPERT_START_SPREAD = 0.3  # rad around the tube: how far from the outer equator expert episodes start
PLAY_SHARES = [1.0, 0.75, 0.5, 0.25, 0.0]
HELD_OUT_EPISODES = 512
EVAL_EPISODES = 64
SEEDS = 3  # independently collected pairs of data sets


def mlp(*sizes: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class WorldModel(nn.Module):
    """Encoder, predictor and decoder, each a small MLP. Observations are standardised inside."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.encoder = mlp(6, HIDDEN, HIDDEN, LATENT)
        self.predictor = mlp(LATENT + 2, HIDDEN, HIDDEN, LATENT)
        self.decoder = mlp(LATENT, HIDDEN, HIDDEN, 6)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder((obs - self.mean) / self.std)

    def predict(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return z + self.predictor(torch.cat([z, action / THRUST_MAX], -1))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z) * self.std + self.mean

    def error(self, z: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """Squared error of the decoded observation, in standardised units."""
        return ((self.decode(z) - obs) / self.std).pow(2).mean()


def train_world_model(states: torch.Tensor, actions: torch.Tensor, label: str = "") -> WorldModel:
    """Fit a world model to logged episodes: states (n, T + 1, 4) and actions (n, T, 2).

    Only the observations of the states are used. The loss reconstructs o_t and then predicts
    the next UNROLL observations from the model's own latents.
    """
    torch.manual_seed(0)
    obs = observe(states)
    flat = obs.flatten(0, 1)
    model = WorldModel(flat.mean(0), flat.std(0)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, TRAIN_STEPS)
    offsets = torch.arange(UNROLL + 1, device=DEVICE)
    for iteration in range(TRAIN_STEPS):
        episode = torch.randint(len(obs), (BATCH, 1), device=DEVICE)
        time = torch.randint(obs.shape[1] - UNROLL, (BATCH, 1), device=DEVICE) + offsets
        window, thrust = obs[episode, time], actions[episode, time[:, :-1]]
        z = model.encode(window[:, 0])
        loss = model.error(z, window[:, 0])
        for t in range(UNROLL):
            z = model.predict(z, thrust[:, t])
            loss = loss + model.error(z, window[:, t + 1]) / UNROLL
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if iteration % 2500 == 0:
            print(f"  {label}step {iteration:>6} loss {loss.item():.5f}", flush=True)
    return model.eval().requires_grad_(False)


def ring_goals(phi_values: list[float]) -> torch.Tensor:
    """Goal points at east, north, west and south for each given angle around the tube."""
    phi = torch.tensor(phi_values, device=DEVICE).repeat_interleave(4)
    theta = torch.arange(4, device=DEVICE).repeat(len(phi_values)) * math.pi / 2
    return observe(torch.stack([theta, phi, torch.zeros_like(theta), torch.zeros_like(theta)], -1))[:, :3]


def goal_sequences(points: torch.Tensor, n: int, count: int = GOALS_PER_EPISODE) -> torch.Tensor:
    """For each episode, `count` distinct goals in random order, shape (n, count, 3)."""
    return points[torch.rand(n, len(points), device=DEVICE).argsort(1)[:, :count]]


def goal_reward(obs: torch.Tensor, actions: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    """Return of imagined rollouts: obs (n, samples, horizon, 6), actions (n, samples, horizon, 2), goal (n, 3)."""
    distance = (obs[..., :3] - goal[:, None, None]).norm(dim=-1).sum(-1)
    return -distance - EFFORT_WEIGHT * actions.pow(2).sum((-1, -2))


class Planner:
    """Model-predictive path integral control (MPPI).

    Samples SAMPLES thrust sequences around the current plan, rolls each one out for HORIZON
    steps, and replaces the plan by their average weighted by exp(return / TEMPERATURE). With
    model=None the rollouts use the true dynamics (the oracle). Otherwise they happen in the
    world model's latent space, starting from the encoding of the current observation.
    """

    def __init__(self, model=None, reward=goal_reward):
        self.model, self.reward = model, reward
        self.plan = torch.zeros(0, HORIZON, 2, device=DEVICE)
        self.imagined = self.weights = None

    def start(self, n: int) -> None:
        self.plan = torch.zeros(n, HORIZON, 2, device=DEVICE)

    def __call__(self, state: torch.Tensor, goal: torch.Tensor | None, t: int) -> torch.Tensor:
        n = len(state)
        if t % REPLAN_EVERY == 0:
            noise = NOISE * torch.randn(n, SAMPLES, HORIZON, 2, device=DEVICE)
            actions = (self.plan[:, None] + noise).clamp(-THRUST_MAX, THRUST_MAX)
            x = state if self.model is None else self.model.encode(observe(state))
            x = x[:, None].expand(n, SAMPLES, x.shape[-1]).flatten(0, 1)
            imagined = []
            for h in range(HORIZON):
                thrust = actions[:, :, h].flatten(0, 1)
                x = step(x, thrust) if self.model is None else self.model.predict(x, thrust)
                imagined.append(observe(x) if self.model is None else self.model.decode(x))
            self.imagined = torch.stack(imagined, 1).view(n, SAMPLES, HORIZON, 6)
            returns = self.reward(self.imagined, actions, goal)
            self.weights = torch.softmax((returns - returns.max(1, keepdim=True).values) / TEMPERATURE, 1)
            self.plan = (self.weights[:, :, None, None] * actions).sum(1)
        action = self.plan[:, 0]
        self.plan = torch.cat([self.plan[:, 1:], torch.zeros(n, 1, 2, device=DEVICE)], 1)
        return action


@torch.no_grad()
def fly(controller, start: torch.Tensor, steps: int, goals: torch.Tensor | None = None) -> dict:
    """Run a controller on the true simulator from the given start states.

    With goals (n, G, 3), a goal counts as reached after HOLD_STEPS consecutive steps within
    GOAL_RADIUS of it, and the next goal becomes active.
    """
    n, state = len(start), start
    controller.start(n)
    episode = torch.arange(n, device=DEVICE)
    reached = torch.zeros(n, dtype=torch.long, device=DEVICE)
    held = torch.zeros(n, device=DEVICE)
    finish = torch.full((n,), float(steps), device=DEVICE)
    states, actions, active = [state], [], []
    for t in range(steps):
        goal = None if goals is None else goals[episode, reached.clamp(max=goals.shape[1] - 1)]
        action = controller(state, goal, t)
        state = step(state, action)
        states.append(state)
        actions.append(action)
        if goals is not None:
            active.append(reached.clamp(max=goals.shape[1] - 1))
            near = (observe(state)[:, :3] - goal).norm(dim=-1) < GOAL_RADIUS
            held = torch.where(near, held + 1, torch.zeros_like(held))
            done = (held >= HOLD_STEPS) & (reached < goals.shape[1])
            reached = reached + done.long()
            held[done] = 0
            finish[(reached == goals.shape[1]) & (finish == steps)] = t + 1
    result = {"states": torch.stack(states, 1), "actions": torch.stack(actions, 1)}
    if goals is not None:
        result |= {"goals_reached": reached, "finish_step": finish, "active_goal": torch.stack(active, 1)}
        result["goal_count"] = goals.shape[1]
    return result


def score(result: dict) -> dict:
    """Goals reached, share of episodes that finished, and mean seconds taken with unfinished episodes counted at the full budget."""
    reached, finish = result["goals_reached"].float(), result["finish_step"]
    return {
        "mean_goals_reached": round(reached.mean().item(), 3),
        "finished_share": round((reached == result["goal_count"]).float().mean().item(), 3),
        "mean_seconds_capped": round(finish.mean().item() * DT, 2),
    }


def expert(n: int, length: int) -> dict:
    """Expert data: a planner that knows the true dynamics, flying between the four outer-ring goals.

    Episodes start near the outer equator, so the data covers one task in one part of the world.
    """
    start = reset(n)
    start[:, 1] = (EXPERT_START_SPREAD * torch.randn(n, device=DEVICE)) % (2 * math.pi)
    return fly(Planner(), start, length, goal_sequences(ring_goals([0.0]), n, count=4))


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
def prediction_error(model: WorldModel, states: torch.Tensor, actions: torch.Tensor) -> dict:
    """Open-loop rollout from the first observation of each episode: errors after 1 and UNROLL steps."""
    truth = observe(states)
    z, position_error, off_surface = model.encode(truth[:, 0]), [], []
    for t in range(UNROLL):
        z = model.predict(z, actions[:, t])
        position = model.decode(z)[:, :3]
        position_error.append((position - truth[:, t + 1, :3]).norm(dim=-1).mean().item())
        off_surface.append(surface_distance(position).mean().item())
    return {
        "one_step_position_error": round(position_error[0], 5),
        "position_error": round(position_error[-1], 5),
        "surface_distance": round(off_surface[-1], 5),
    }


def average(runs: list):
    """The mean of a list of equally shaped nested dicts of numbers, leaf by leaf."""
    if isinstance(runs[0], dict):
        return {key: average([run[key] for run in runs]) for key in runs[0]}
    return round(sum(runs) / len(runs), 5)


def main() -> None:
    torch.manual_seed(1)
    held_out = {"play": play(HELD_OUT_EPISODES, EPISODE_STEPS)}
    held = expert(HELD_OUT_EPISODES, EPISODE_STEPS)
    held_out["expert"] = (held["states"], held["actions"])

    # The two control tasks, with the same starts and goals for every model.
    demonstrated_start = reset(EVAL_EPISODES)
    demonstrated_start[:, 1] = (EXPERT_START_SPREAD * torch.randn(EVAL_EPISODES, device=DEVICE)) % (2 * math.pi)
    tasks = {
        "demonstrated": (demonstrated_start, goal_sequences(ring_goals([0.0]), EVAL_EPISODES, count=4)),
        "benchmark": (reset(EVAL_EPISODES), goal_sequences(ring_goals([0.0, math.pi]), EVAL_EPISODES)),
    }

    def control(model: WorldModel | None) -> dict:
        scores = {}
        for task, (start, goals) in tasks.items():
            torch.manual_seed(2)
            scores[task] = score(fly(Planner(model), start, BUDGET, goals))
        return scores

    oracle = control(None)
    print("oracle", json.dumps(oracle))
    runs = {share: [] for share in PLAY_SHARES}
    for seed in range(SEEDS):
        torch.manual_seed(seed)
        play_states, play_actions = play(EPISODES, EPISODE_STEPS)
        flown = expert(EPISODES, EPISODE_STEPS)
        for share in PLAY_SHARES:
            n_play = round(share * EPISODES)
            states = torch.cat([play_states[:n_play], flown["states"][: EPISODES - n_play]])
            actions = torch.cat([play_actions[:n_play], flown["actions"][: EPISODES - n_play]])
            model = train_world_model(states, actions, label=f"seed {seed} play share {share:.2f} ")
            run = {
                "prediction": {name: prediction_error(model, *data) for name, data in held_out.items()},
                "control": control(model),
            }
            runs[share].append(run)
            print(f"seed {seed} play share {share:.2f}", json.dumps(run))
    results = [
        {
            "play_share": share,
            "play_episodes": round(share * EPISODES),
            "expert_episodes": EPISODES - round(share * EPISODES),
            **average(runs[share]),
            "finished_share_per_seed": {
                task: [run["control"][task]["finished_share"] for run in runs[share]] for task in tasks
            },
        }
        for share in PLAY_SHARES
    ]
    print(json.dumps(results))

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    percent = [100 * r["play_share"] for r in results]
    for name in held_out:
        axes[0].plot(
            percent, [r["prediction"][name]["position_error"] for r in results], marker="o", label=f"held-out {name}"
        )
        axes[1].plot(
            percent, [r["prediction"][name]["surface_distance"] for r in results], marker="o", label=f"held-out {name}"
        )
    axes[0].set_title(f"position error after {UNROLL} steps ({UNROLL * DT:.2f} s)", fontsize=10)
    axes[1].set_title(f"distance from the torus surface after {UNROLL} steps", fontsize=10)
    for task, color in (("demonstrated", "C2"), ("benchmark", "C3")):
        axes[2].plot(
            percent, [r["control"][task]["mean_goals_reached"] for r in results], marker="o", color=color, label=task
        )
        axes[2].axhline(oracle[task]["mean_goals_reached"], color=color, ls=":", lw=1)
        axes[3].plot(
            percent, [r["control"][task]["mean_seconds_capped"] for r in results], marker="o", color=color, label=task
        )
        axes[3].axhline(oracle[task]["mean_seconds_capped"], color=color, ls=":", lw=1)
    axes[2].set_title("goals reached (dotted: oracle)", fontsize=10)
    axes[2].set_ylabel("of 4 (demonstrated) or 5 (benchmark)")
    axes[3].set_title("mean seconds to finish; unfinished episodes count the\nfull budget (dotted: oracle)", fontsize=9)
    for ax in axes:
        ax.set_xlabel("play data in the training set (%)")
        ax.legend(fontsize=8)
    for ax in axes[:2]:
        ax.set_yscale("log")
    fig.tight_layout()

    write(
        "torus_data_mix",
        {
            "episodes": EPISODES,
            "steps_per_episode": EPISODE_STEPS,
            "minutes_of_experience": round(EPISODES * EPISODE_STEPS * DT / 60, 1),
            "prediction_steps": UNROLL,
            "prediction_seconds": round(UNROLL * DT, 3),
            "eval_episodes": EVAL_EPISODES,
            "seeds": SEEDS,
            "budget_seconds": round(BUDGET * DT, 2),
            "tasks": {
                "demonstrated": {
                    "goals_per_episode": 4,
                    "goal_points": "the four outer-ring goals",
                    "starts": "near the outer equator",
                },
                "benchmark": {
                    "goals_per_episode": GOALS_PER_EPISODE,
                    "goal_points": "outer and inner ring",
                    "starts": "anywhere",
                },
            },
            "oracle": oracle,
            "mixes": results,
        },
        fig,
    )


if __name__ == "__main__":
    main()
