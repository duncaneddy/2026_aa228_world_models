# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "numpy", "matplotlib"]
# ///
"""World 2: the torus world, and two ways to collect data in it.

A point mass moves on the surface of a torus under thrust and drag. In the two angles that
parameterise the surface the dynamics are two lines:

    theta_ddot = a_theta / m - gamma * theta_dot
    phi_ddot   = a_phi   / m - gamma * phi_dot

The agent does not see the angles. It sees the Cartesian position and velocity, six numbers
that always lie on a lower-dimensional surface. The dynamics, parameters, goals and planner
settings follow the torus world of quickdraw (https://github.com/isaac-ward/quickdraw); each
action is held for four of its 60 Hz simulator steps.

Two datasets of the same size are collected:

  play    thrust that wanders as an Ornstein-Uhlenbeck process, with no task
  expert  a planner that knows the true dynamics, flying between the four goal points on the
          outer ring, starting near the outer equator: one task, in one part of the world

The script records the path of every episode, what a few rows of the dataset look like, and how each
dataset is spread over the surface (the share of its visits in each cell of a grid over the two
angles, and the share of the cells it visits at all), over speed and over thrust.

    uv run scripts/torus_data.py

Takes a few seconds.
Writes deck/data/torus_data.json and a preview deck/data/torus_data.png.
"""

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import torch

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
COVERAGE_BINS = (36, 18)  # cells in theta and phi
HISTOGRAM_BINS = 24
SHOWN_EPISODES = 4
TABLE_ROWS = 6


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


def coverage(states: torch.Tensor) -> torch.Tensor:
    """Share of visits falling in each (theta, phi) cell, shape COVERAGE_BINS."""
    angles = states[..., :2].flatten(0, -2)
    cell = (angles / (2 * math.pi) * torch.tensor(COVERAGE_BINS, device=DEVICE)).long()
    cell = cell.clamp(max=torch.tensor(COVERAGE_BINS, device=DEVICE) - 1)
    counts = torch.zeros(COVERAGE_BINS, device=DEVICE)
    counts.index_put_((cell[:, 0], cell[:, 1]), torch.ones(len(cell), device=DEVICE), accumulate=True)
    return counts / counts.sum()


def histogram(values: torch.Tensor, upper: float) -> torch.Tensor:
    """Share of values in each of HISTOGRAM_BINS equal bins on [0, upper]."""
    counts = torch.histc(values.flatten().clamp(max=upper), HISTOGRAM_BINS, 0, upper)
    return counts / counts.sum()


def main() -> None:
    torch.manual_seed(0)
    play_states, play_actions = play(EPISODES, EPISODE_STEPS)
    flown = expert(EPISODES, EPISODE_STEPS)
    datasets = {
        "play": {"states": play_states, "actions": play_actions},
        "expert": {"states": flown["states"], "actions": flown["actions"]},
    }

    speed_upper = max(observe(d["states"])[..., 3:].norm(dim=-1).quantile(0.995).item() for d in datasets.values())
    summary = {}
    for name, d in datasets.items():
        obs = observe(d["states"])
        cells = coverage(d["states"])
        summary[name] = {
            "coverage": cells,
            "cells_visited_share": (cells > 0).float().mean().item(),
            "speed": histogram(obs[..., 3:].norm(dim=-1), speed_upper),
            "thrust": histogram(d["actions"].norm(dim=-1), THRUST_MAX * math.sqrt(2)),
            "mean_speed": obs[..., 3:].norm(dim=-1).mean().item(),
            "mean_thrust": d["actions"].norm(dim=-1).mean().item(),
            "positions": obs[..., :3],
        }
        print(
            f"{name:<7} visits {summary[name]['cells_visited_share']:.2f} of the (theta, phi) cells, "
            f"mean speed {summary[name]['mean_speed']:.2f}, mean thrust {summary[name]['mean_thrust']:.2f}"
        )
    transitions = EPISODES * EPISODE_STEPS
    print(
        f"each dataset: {EPISODES} episodes x {EPISODE_STEPS} steps = {transitions} transitions, {transitions * DT / 60:.1f} minutes"
    )

    fig = plt.figure(figsize=(14, 11))
    grid = fig.add_gridspec(3, 2, height_ratios=[1.3, 1, 0.8])
    for column, name in enumerate(datasets):
        ax = fig.add_subplot(grid[0, column], projection="3d")
        draw_torus(ax)
        for i, path in enumerate(summary[name]["positions"][:SHOWN_EPISODES].cpu()):
            ax.plot(*path.T, color=f"C{i}", lw=1.5)
        if name == "expert":
            ax.scatter(*ring_goals([0.0]).T.cpu(), color="k", marker="*", s=60)
        ax.set_title(f"{name}: {SHOWN_EPISODES} episodes of {EPISODE_STEPS * DT:.1f} s", fontsize=10)
        ax = fig.add_subplot(grid[1, column])
        image = ax.imshow(
            summary[name]["coverage"].T.cpu(), origin="lower", extent=(0, 360, 0, 360), aspect="auto", cmap="Blues"
        )
        fig.colorbar(image, ax=ax, label="share of visits")
        ax.set_xlabel("theta, around the ring (deg)")
        ax.set_ylabel("phi, around the tube (deg)")
        ax.set_title(
            f"{name}: {summary[name]['cells_visited_share']:.0%} of the cells visited",
            fontsize=10,
        )
    for column, (key, upper, label) in enumerate(
        (("speed", speed_upper, "speed"), ("thrust", THRUST_MAX * math.sqrt(2), "thrust magnitude"))
    ):
        ax = fig.add_subplot(grid[2, column])
        edges = torch.linspace(0, upper, HISTOGRAM_BINS + 1)
        for name in datasets:
            ax.stairs(summary[name][key].cpu(), edges, label=name, lw=1.5)
        ax.set_xlabel(label)
        ax.set_ylabel("share of steps")
        ax.legend(fontsize=8)
    fig.tight_layout()

    table_obs = observe(play_states[0, :TABLE_ROWS])
    write(
        "torus_data",
        {
            "parameters": {
                "R": R_MAJOR,
                "r": R_MINOR,
                "mass": MASS,
                "drag": DRAG,
                "thrust_max": THRUST_MAX,
                "simulator_hz": round(1 / SIM_DT),
                "frame_skip": FRAME_SKIP,
                "seconds_per_step": round(DT, 5),
            },
            "episodes": EPISODES,
            "steps_per_episode": EPISODE_STEPS,
            "transitions": transitions,
            "minutes_of_experience": round(transitions * DT / 60, 1),
            "observation_size": 6,
            "state_size": 4,
            "expert_goals": rounded(ring_goals([0.0])),
            "goal_radius": GOAL_RADIUS,
            "table": {
                "columns": ["t (s)", "x", "y", "z", "vx", "vy", "vz", "a_theta", "a_phi"],
                "rows": [
                    [round(i * DT, 3), *rounded(table_obs[i]), *rounded(play_actions[0, i])] for i in range(TABLE_ROWS)
                ],
            },
            "coverage_bins": list(COVERAGE_BINS),
            "speed_upper": round(speed_upper, 3),
            "thrust_upper": round(THRUST_MAX * math.sqrt(2), 3),
            "datasets": {
                name: {
                    "coverage": rounded(s["coverage"], 5),
                    "cells_visited_share": round(s["cells_visited_share"], 4),
                    "speed_histogram": rounded(s["speed"], 4),
                    "thrust_histogram": rounded(s["thrust"], 4),
                    "mean_speed": round(s["mean_speed"], 3),
                    "mean_thrust": round(s["mean_thrust"], 3),
                    "positions": rounded(s["positions"]),
                }
                for name, s in summary.items()
            },
            "expert_example_active_goal": flown["active_goal"][:SHOWN_EPISODES].tolist(),
            "expert_goals_reached_per_episode": round(flown["goals_reached"].float().mean().item(), 2),
        },
        fig,
    )


if __name__ == "__main__":
    main()
