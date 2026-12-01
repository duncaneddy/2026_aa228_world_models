# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "numpy", "matplotlib"]
# ///
"""Using a world model: planning by sampling, and one model for several tasks.

A world model is trained on 18 minutes of play data in the torus world. It has never seen a
goal or a reward. A planner (MPPI) then uses it to choose thrust: sample 128 thrust sequences,
roll each one out in the model for 16 steps, score the imagined rollouts, average the sequences
weighted by their scores, execute the first steps, and plan again.

The benchmark follows quickdraw's control evaluation: eight goal points (east, north, west and
south on the outer and the inner ring), five of them per episode in random order, a goal counts
after 0.75 s within 0.30 of it, and the episode has 1000 simulator steps. The same planner with
the true dynamics in place of the model is the oracle.

Only the scoring function changes between tasks. The model is trained once and then frozen:

  goals        reach each goal in turn (the benchmark)
  orbit        circle the outer equator at a set speed
  speed limit  reach the goals without exceeding a speed limit

    uv run scripts/torus_mppi.py

Takes about three minutes on one GPU.
Writes deck/data/torus_mppi.json and a preview deck/data/torus_mppi.png.
"""

import json
import math
import time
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

R_MAJOR = 0.75  # distance from the centre of the torus to the centre of its tube
R_MINOR = 0.25  # radius of the tube
MASS = 0.6
DRAG = 0.3  # 1 / s
THRUST_MAX = 4.0
INIT_SPEED = 1.0  # rad / s
SIM_DT = 1 / 60  # s, one simulator step
FRAME_SKIP = 4  # simulator steps per action
DT = SIM_DT * FRAME_SKIP  # s between observations
EPISODES = 256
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
EVAL_EPISODES = 64
FAN_PATHS = 32  # imagined rollouts kept from each recorded plan
FAN_EVERY = 4  # record every FAN_EVERY-th plan
ORBIT_SPEED = 1.5  # target speed along the outer equator
ORBIT_SPEED_WEIGHT = 0.5
SPEED_LIMIT = 1.0
SPEED_LIMIT_WEIGHT = 5.0
SETTLED_FROM = 100  # orbit statistics use the steps after this one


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
        self.imagined = self.weights = self.costs = None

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
            self.costs = -returns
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


def timed_fly(controller, start: torch.Tensor, goals: torch.Tensor | None, seed: int):
    """Fly the full budget twice with the same random seed and time the second flight.

    The first flight warms up the GPU. Its queue is emptied before the clock starts and before
    it stops, so the time covers this controller's work and nothing else. Returns the result and
    the seconds per control step for the whole batch of episodes.
    """
    for _ in range(2):
        torch.manual_seed(seed)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        began = time.perf_counter()
        result = fly(controller, start, BUDGET, goals)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
    return result, (time.perf_counter() - began) / BUDGET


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


def draw_torus(ax) -> None:
    """A light wireframe of the torus on a 3-D axis, with equal scales."""
    theta, phi = torch.meshgrid(torch.linspace(0, 2 * math.pi, 49), torch.linspace(0, 2 * math.pi, 25), indexing="ij")
    ring = R_MAJOR + R_MINOR * phi.cos()
    ax.plot_wireframe(
        ring * theta.cos(),
        ring * theta.sin(),
        R_MINOR * phi.sin(),
        color="gray",
        lw=0.3,
        alpha=0.4,
        rstride=2,
        cstride=2,
    )
    ax.set_box_aspect((2, 2, 0.5))
    ax.set_zlim(-R_MINOR, R_MINOR)
    ax.set_axis_off()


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


def orbit_reward(obs: torch.Tensor, actions: torch.Tensor, goal: torch.Tensor | None) -> torch.Tensor:
    """Stay on the outer equator and move along it at ORBIT_SPEED, counter-clockwise."""
    off_ring, along = orbit_errors(obs)
    cost = off_ring + ORBIT_SPEED_WEIGHT * (along - ORBIT_SPEED).abs()
    return -cost.sum(-1) - EFFORT_WEIGHT * actions.pow(2).sum((-1, -2))


def orbit_errors(obs: torch.Tensor):
    """Distance from the outer equator, and speed along it (counter-clockwise positive)."""
    position, velocity = obs[..., :3], obs[..., 3:]
    radius = position[..., :2].norm(dim=-1)
    off_ring = torch.sqrt((radius - (R_MAJOR + R_MINOR)) ** 2 + position[..., 2] ** 2)
    along = (position[..., 0] * velocity[..., 1] - position[..., 1] * velocity[..., 0]) / radius
    return off_ring, along


def speed_limit_reward(obs: torch.Tensor, actions: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    """The goal-reaching return, minus a penalty on any speed above SPEED_LIMIT."""
    excess = F.relu(obs[..., 3:].norm(dim=-1) - SPEED_LIMIT).sum(-1)
    return goal_reward(obs, actions, goal) - SPEED_LIMIT_WEIGHT * excess


class Recorder:
    """Wraps a planner and keeps, for the first episode, what it imagined at every FAN_EVERY-th plan."""

    def __init__(self, planner: Planner):
        self.planner, self.fans = planner, []

    def start(self, n: int) -> None:
        self.planner.start(n)

    def __call__(self, state: torch.Tensor, goal: torch.Tensor | None, t: int) -> torch.Tensor:
        action = self.planner(state, goal, t)
        if t % (REPLAN_EVERY * FAN_EVERY) == 0:
            weights, paths = self.planner.weights[0], self.planner.imagined[0, :, :, :3]
            best = weights.argsort(descending=True)[:: SAMPLES // FAN_PATHS]  # evenly spread over the ranking
            self.fans.append(
                {
                    "step": t,
                    "start": observe(state[0])[:3],
                    "paths": paths[best],
                    "weights": weights[best],
                    "costs": self.planner.costs[0][best],
                    "weighted_mean_path": (weights[:, None, None] * paths).sum(0),
                    "goal": goal[0] if goal is not None else None,
                }
            )
        return action


def speeds(result: dict) -> torch.Tensor:
    return observe(result["states"])[..., 3:].norm(dim=-1)


def main() -> None:
    torch.manual_seed(0)
    states, actions = play(EPISODES, EPISODE_STEPS)
    model = train_world_model(states, actions)

    torch.manual_seed(1)
    start = reset(EVAL_EPISODES)
    goals = goal_sequences(ring_goals([0.0, math.pi]), EVAL_EPISODES)
    tasks = {"goals": (goal_reward, goals), "orbit": (orbit_reward, None), "speed_limit": (speed_limit_reward, goals)}
    runs, recorders, seconds_per_step = {}, {}, {}
    for task, (reward, task_goals) in tasks.items():
        for name, world in (("oracle", None), ("world_model", model)):
            recorder = Recorder(Planner(world, reward))
            runs[task, name], seconds_per_step[task, name] = timed_fly(recorder, start, task_goals, seed=2)
            recorder.fans = recorder.fans[len(recorder.fans) // 2 :]  # drop what the warm-up flight recorded
            recorders[task, name] = recorder

    metrics = {}
    for name in ("oracle", "world_model"):
        off_ring, along = orbit_errors(observe(runs["orbit", name]["states"][:, SETTLED_FROM:]))
        limited, free = speeds(runs["speed_limit", name]), speeds(runs["goals", name])
        metrics[name] = {
            "goals": score(runs["goals", name]),
            "orbit": {
                "mean_distance_from_equator": round(off_ring.mean().item(), 4),
                "mean_speed_along_equator": round(along.mean().item(), 3),
                "mean_speed_error": round((along - ORBIT_SPEED).abs().mean().item(), 4),
            },
            "speed_limit": {
                **score(runs["speed_limit", name]),
                "share_of_steps_over_limit": round((limited > 1.05 * SPEED_LIMIT).float().mean().item(), 4),
                "share_of_steps_over_limit_without_penalty": round(
                    (free > 1.05 * SPEED_LIMIT).float().mean().item(), 4
                ),
                "top_speed": round(limited.quantile(0.99).item(), 3),
                "top_speed_without_penalty": round(free.quantile(0.99).item(), 3),
            },
        }
        print(name, json.dumps(metrics[name]))

    fig = plt.figure(figsize=(15, 10))
    grid = fig.add_gridspec(2, 3)
    titles = {
        "goals": "goals",
        "orbit": f"orbit the outer equator at speed {ORBIT_SPEED}",
        "speed_limit": f"goals with a speed limit of {SPEED_LIMIT}",
    }
    for column, task in enumerate(tasks):
        ax = fig.add_subplot(grid[0, column], projection="3d")
        draw_torus(ax)
        for name, style in (("oracle", "k-"), ("world_model", "C0-")):
            path = observe(runs[task, name]["states"][0])[:, :3].cpu()
            ax.plot(*path.T, style, lw=1.5, label=name.replace("_", " "))
        if tasks[task][1] is not None:
            ax.scatter(*goals[0].T.cpu(), color="C3", marker="*", s=80)
        ax.set_title(f"{titles[task]}: episode 1", fontsize=10)
        ax.legend(fontsize=8)
    ax = fig.add_subplot(grid[1, 0], projection="3d")
    draw_torus(ax)
    fan = recorders["goals", "world_model"].fans[1]
    for path, weight in zip(fan["paths"].cpu(), (fan["weights"] / fan["weights"].max()).cpu()):
        ax.plot(*torch.cat([fan["start"][None].cpu(), path]).T, color="C0", lw=0.8, alpha=0.15 + 0.85 * float(weight))
    ax.plot(*torch.cat([fan["start"][None], fan["weighted_mean_path"]]).T.cpu(), color="C3", lw=2)
    ax.scatter(*fan["goal"].cpu(), color="C3", marker="*", s=80)
    ax.set_title(
        f"one plan: {FAN_PATHS} of the {SAMPLES} imagined rollouts, shaded by weight,\nand the weighted mean of all of them (red)",
        fontsize=10,
    )
    ax = fig.add_subplot(grid[1, 1])
    names = ["oracle", "world_model"]
    ax.bar(
        [n.replace("_", " ") for n in names],
        [metrics[n]["goals"]["mean_seconds_capped"] for n in names],
        color=["k", "C0"],
    )
    ax.set_ylabel(
        "mean seconds to reach five goals (all episodes finished)"
        if all(metrics[n]["goals"]["finished_share"] == 1 for n in names)
        else "mean seconds, unfinished episodes at the full budget"
    )
    ax.set_title(
        "goals reached of 5: "
        + ", ".join(f"{n.replace('_', ' ')} {metrics[n]['goals']['mean_goals_reached']:.2f}" for n in names),
        fontsize=10,
    )
    ax = fig.add_subplot(grid[1, 2])
    seconds = [t * DT for t in range(BUDGET + 1)]
    for name, style in (("oracle", "k"), ("world_model", "C0")):
        ax.plot(
            seconds,
            speeds(runs["goals", name]).mean(0).cpu(),
            style,
            ls=":",
            label=f"{name.replace('_', ' ')}, no limit",
        )
        ax.plot(
            seconds, speeds(runs["speed_limit", name]).mean(0).cpu(), style, label=f"{name.replace('_', ' ')}, limit"
        )
    ax.axhline(SPEED_LIMIT, color="C3", lw=1)
    ax.set_xlabel("seconds")
    ax.set_ylabel("mean speed over episodes")
    ax.legend(fontsize=7)
    fig.tight_layout()

    write(
        "torus_mppi",
        {
            "planner": {
                "horizon_steps": HORIZON,
                "horizon_seconds": round(HORIZON * DT, 3),
                "samples": SAMPLES,
                "noise": NOISE,
                "temperature": TEMPERATURE,
                "replan_every_steps": REPLAN_EVERY,
                "model_calls_per_plan": SAMPLES * HORIZON,
            },
            "benchmark": {
                "episodes": EVAL_EPISODES,
                "goals_per_episode": GOALS_PER_EPISODE,
                "goal_radius": GOAL_RADIUS,
                "hold_seconds": round(HOLD_STEPS * DT, 3),
                "budget_seconds": round(BUDGET * DT, 2),
                "goal_points": rounded(ring_goals([0.0, math.pi])),
            },
            "train_transitions": EPISODES * EPISODE_STEPS,
            "train_minutes": round(EPISODES * EPISODE_STEPS * DT / 60, 1),
            "tasks": {"orbit_speed": ORBIT_SPEED, "speed_limit": SPEED_LIMIT},
            "metrics": metrics,
            "milliseconds_per_control_step": {
                name: round(1000 * seconds_per_step["goals", name], 2) for name in ("oracle", "world_model")
            },
            "quickdraw_reference": {
                "source": "quickdraw conf/model/mm_flow.yaml, world models trained on images and proprioception",
                "learned_mean_goals_reached": [4.12, 3.5, 3.88],
            },
            "seconds": [round(t * DT, 3) for t in range(BUDGET + 1)],
            "examples": {
                task: {
                    "goals": rounded(goals[0]) if tasks[task][1] is not None else None,
                    **{
                        name: rounded(observe(runs[task, name]["states"][0])[:, :3])
                        for name in ("oracle", "world_model")
                    },
                }
                for task in tasks
            },
            "mean_speed": {
                f"{task}_{name}": rounded(speeds(runs[task, name]).mean(0))
                for task in ("goals", "speed_limit")
                for name in ("oracle", "world_model")
            },
            "fans": [
                {
                    "step": fan["step"],
                    "start": rounded(fan["start"]),
                    "goal": rounded(fan["goal"]),
                    "paths": rounded(fan["paths"]),
                    "weights": rounded(fan["weights"], 4),
                    "costs": rounded(fan["costs"]),
                    "weighted_mean_path": rounded(fan["weighted_mean_path"]),
                }
                for fan in recorders["goals", "world_model"].fans
            ],
        },
        fig,
    )


if __name__ == "__main__":
    main()
