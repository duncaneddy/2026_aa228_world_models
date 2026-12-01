# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "numpy", "matplotlib"]
# ///
"""World 3: a drone orbiting a die in a room, seen through several sensors.

The drone flies on a sphere around a die that sits on the floor of a room, always facing it.
Its true state has four numbers: two angles and their rates. Two torques move it. The world is
rebuilt from the rotorcraft environment of seamstress (https://github.com/isaac-ward/seamstress)
with a small ray caster in place of a 3-D engine.

Nothing reports the state. Four sensors do the observing:

  ego    an onboard camera that looks at the die, 128 x 128 pixels
  room   a fixed camera in a ceiling corner that sees the die and the drone, 64 x 64 pixels
  lidar  32 ranges around the drone
  imu    the drone's velocity, 3 numbers

Each face of the die carries its own symbol. The room is not centred on the die, so the lidar
sees a different outline from every place.

The script collects play data (a new random torque at every step) and records what it looks
like: one episode through every sensor, the die seen from around the orbit, and the die with a
face the model will never be trained on, which the surprise experiment uses later. It also
renders a showcase for the slides: one smooth orbit seen from the room camera with the drone
beside the onboard view and the lidar beams, at display resolution.

    uv run scripts/drone_data.py

Takes a few seconds.
Writes deck/data/drone_data.json, the showcase frames deck/data/drone_data_scene.png and
drone_data_ego.png, and a preview deck/data/drone_data.png.
"""

import base64
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

plt.switch_backend("Agg")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deck" / "data"  # figure data read by the slides
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ORBIT_RADIUS = 6.0  # the drone stays on a sphere of this radius around the die
INERTIA = 0.5
DAMPING = 0.2
TORQUE_MAX = 0.5
SIM_DT = 0.1  # s, one simulator step
FRAME_SKIP = 5  # simulator steps per action
DT = SIM_DT * FRAME_SKIP  # s between observations
POLAR_MIN, POLAR_MAX = math.radians(10), math.radians(80)  # limits of the angle from the vertical
GUST = 0.1  # standard deviation of the random torque added at every simulator step when gusts are on
SENSOR_NOISE = {"ego": 0.03, "room": 0.03, "lidar": 0.01, "imu": 0.05}  # standard deviation per sensor when noise is on

DIE_HALF = 1.2  # the die is a cube of side 2.4 centred on the origin
ROOM_LOW = (-15.0, -9.0, -1.2)  # the room is a box that is not centred on the die, so that
ROOM_HIGH = (11.0, 13.0, 14.8)  # no two places in it look the same to the lidar
LIGHT = (0.41, 0.31, 0.86)  # unit vector towards the light
AMBIENT = 0.45
COLOURS = {
    "red": (0.85, 0.10, 0.10),
    "green": (0.10, 0.60, 0.20),
    "orange": (0.95, 0.55, 0.05),
    "purple": (0.55, 0.20, 0.75),
    "blue": (0.10, 0.45, 0.95),
    "black": (0.10, 0.10, 0.10),
    "cardinal": (0.55, 0.08, 0.08),
}
# The symbol on each face of the die, in the order +x, -x, +y, -y, top, bottom.
STANDARD_DIE = [
    ("plus", "red"),
    ("disc", "green"),
    ("star", "orange"),
    ("triangle", "purple"),
    ("diamond", "black"),
    ("disc", "black"),
]
DIE_BODY = 0.93  # shade of the die's faces around their symbols

EGO_SIZE = 128  # onboard camera, pixels per side
EGO_FOV = math.radians(60)
ROOM_SIZE = 64  # fixed camera in a ceiling corner
ROOM_FOV = math.radians(62)
ROOM_CAMERA = (8.5, -7.0, 13.0)
SUPERSAMPLE = 2  # rays per pixel side, averaged
QUAD_BODY = 0.26  # the drone as the room camera sees it: radius of its body,
QUAD_ARM = 0.5  # distance from the body to each rotor hub along the forward and right axes,
QUAD_ROTOR = 0.32  # and radius of each rotor disc
RENDER_CHUNK = 128  # images traced, or passed through a model, at once
LIDAR_BEAMS = 32
LIDAR_MAX = 30.0  # ranges are reported as a share of this distance
IMAGES = {"ego": EGO_SIZE, "room": ROOM_SIZE}  # image sensors and their size
VECTORS = {"lidar": LIDAR_BEAMS, "imu": 3}  # vector sensors and their length

EPISODES = 1024
EPISODE_STEPS = 32


def simulator_step(state: torch.Tensor, applied: torch.Tensor) -> torch.Tensor:
    """One simulator step (SIM_DT) under the applied torque: two damped rotors, integrated with RK4."""

    def derivative(s: torch.Tensor) -> torch.Tensor:
        return torch.cat([s[..., 2:], (applied - DAMPING * s[..., 2:]) / INERTIA], -1)

    k1 = derivative(state)
    k2 = derivative(state + 0.5 * SIM_DT * k1)
    k3 = derivative(state + 0.5 * SIM_DT * k2)
    k4 = derivative(state + SIM_DT * k3)
    state = state + SIM_DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    polar = state[..., 1].clamp(POLAR_MIN, POLAR_MAX)
    polar_rate = torch.where(polar != state[..., 1], torch.zeros_like(polar), state[..., 3])
    return torch.stack([state[..., 0] % (2 * math.pi), polar, state[..., 2], polar_rate], -1)


def step(state: torch.Tensor, torque: torch.Tensor, gusts: bool = False) -> torch.Tensor:
    """The true dynamics. state (n, 4) = (azimuth, polar angle, and their rates), in radians.

    Each angle is a damped rotor driven by its own torque. The polar angle stops at its limits.
    The action is held for FRAME_SKIP simulator steps. With gusts on, a random torque is added at
    every simulator step, so the same state and action lead to different next states.
    """
    torque = torque.clamp(-TORQUE_MAX, TORQUE_MAX)
    for _ in range(FRAME_SKIP):
        state = simulator_step(state, torque + GUST * torch.randn_like(torque) if gusts else torque)
    return state


def kinematics(state: torch.Tensor):
    """Cartesian position and velocity of the drone, each (n, 3)."""
    azimuth, polar, azimuth_rate, polar_rate = state.unbind(-1)
    position = torch.stack([polar.sin() * azimuth.cos(), polar.sin() * azimuth.sin(), polar.cos()], -1)
    along_azimuth = torch.stack(
        [-polar.sin() * azimuth.sin(), polar.sin() * azimuth.cos(), torch.zeros_like(polar)], -1
    )
    along_polar = torch.stack([polar.cos() * azimuth.cos(), polar.cos() * azimuth.sin(), -polar.sin()], -1)
    velocity = azimuth_rate[..., None] * along_azimuth + polar_rate[..., None] * along_polar
    return ORBIT_RADIUS * position, ORBIT_RADIUS * velocity


def reset(n: int) -> torch.Tensor:
    """Drones at rest at random places on the sphere."""
    azimuth = torch.rand(n, device=DEVICE) * 2 * math.pi
    polar = POLAR_MIN + torch.rand(n, device=DEVICE) * (POLAR_MAX - POLAR_MIN)
    return torch.stack([azimuth, polar, torch.zeros_like(polar), torch.zeros_like(polar)], -1)


def play(n: int, length: int, gusts: bool = False):
    """Play data: a new random torque at every step. Returns states (n, length + 1, 4) and actions (n, length, 2)."""
    state = reset(n)
    states, actions = [state], []
    for _ in range(length):
        torque = (torch.rand(n, 2, device=DEVICE) * 2 - 1) * TORQUE_MAX
        state = step(state, torque, gusts)
        states.append(state)
        actions.append(torque)
    return torch.stack(states, 1), torch.stack(actions, 1)


def symbol(name: str, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Where a symbol covers a face, for face coordinates u and v in [-1, 1]."""
    radius = torch.sqrt(u**2 + v**2)
    if name == "plus":
        return ((u.abs() < 0.2) & (v.abs() < 0.65)) | ((v.abs() < 0.2) & (u.abs() < 0.65))
    if name == "disc":
        return radius < 0.58
    if name == "diamond":
        return (u.abs() + v.abs()) < 0.7
    if name == "triangle":
        return (v > -0.55) & (v < 0.65) & (u.abs() < 0.65 * (0.65 - v) / 1.2)
    if name == "star":
        fold = ((torch.atan2(u, v) % (2 * math.pi / 5)) - math.pi / 5).abs() / (math.pi / 5)
        return radius < 0.28 + 0.44 * fold
    if name == "square":
        return (u.abs() < 0.5) & (v.abs() < 0.5)
    if name == "ring":
        return (radius > 0.35) & (radius < 0.65)
    raise ValueError(name)


def trace(origin: torch.Tensor, direction: torch.Tensor, die=STANDARD_DIE, drone: torch.Tensor | None = None):
    """Follow rays through the room. origin and unit direction are (n, ..., 3).

    Returns the colour seen along each ray (n, ..., 3) and the distance to what it hits (n, ...).
    The scene is the room (a grey box), the die, and optionally one drone per batch entry, drawn
    as a quadrotor at `drone` (n, 3).
    """
    light = torch.tensor(LIGHT, device=DEVICE)
    low, high = torch.tensor(ROOM_LOW, device=DEVICE), torch.tensor(ROOM_HIGH, device=DEVICE)

    def lit(normal: torch.Tensor) -> torch.Tensor:
        return AMBIENT + (1 - AMBIENT) * (normal * light).sum(-1).clamp(min=0)

    # The room: where the ray leaves the box, and through which wall.
    distance, axis = torch.maximum((low - origin) / direction, (high - origin) / direction).min(-1)
    heading = torch.gather(direction, -1, axis[..., None])[..., 0]
    wall_normal = -F.one_hot(axis, 3) * heading.sign()[..., None]
    floor = (axis == 2) & (heading < 0)
    colour = (torch.where(floor, 0.62, 0.83) * lit(wall_normal))[..., None].expand(*axis.shape, 3)

    # The die: the nearest of its faces that the ray enters.
    near, axis = torch.minimum((-DIE_HALF - origin) / direction, (DIE_HALF - origin) / direction).max(-1)
    far = torch.maximum((-DIE_HALF - origin) / direction, (DIE_HALF - origin) / direction).min(-1).values
    hit = (far > near) & (near > 0)
    side = -torch.gather(direction, -1, axis[..., None])[..., 0].sign()
    face = axis * 2 + (side < 0).long()
    point = origin + near[..., None] * direction
    uv = torch.gather(point, -1, torch.tensor([[1, 2], [0, 2], [0, 1]], device=DEVICE)[axis]) / DIE_HALF
    paint = torch.full_like(colour, DIE_BODY)
    for index, (name, shade) in enumerate(die):
        paint[(face == index) & symbol(name, uv[..., 0], uv[..., 1])] = torch.tensor(COLOURS[shade], device=DEVICE)
    die_normal = F.one_hot(axis, 3) * side[..., None]
    colour = torch.where(hit[..., None], paint * lit(die_normal)[..., None], colour)
    distance = torch.where(hit, near, distance)

    if drone is not None:
        colour, distance = draw_quadrotor(origin, direction, colour, distance, drone, lit)
    return colour, distance


def draw_quadrotor(origin, direction, colour, distance, drone: torch.Tensor, lit):
    """Draw a quadrotor at `drone` (n, 3) into a traced image: a dark body and four rotor discs.

    It faces the die, as the simulated drone always does. Returns the updated colour and distance.
    """
    lead = [1] * (origin.dim() - 2)
    forward, right, up = (axis.view(len(drone), *lead, 3) for axis in camera_axes(drone))
    centre = drone.view(len(drone), *lead, 3)

    offset = origin - centre
    along = (offset * direction).sum(-1)
    discriminant = along**2 - (offset * offset).sum(-1) + QUAD_BODY**2
    reach = -along - discriminant.clamp(min=0).sqrt()
    seen = (discriminant > 0) & (reach > 0) & (reach < distance)
    normal = (offset + reach[..., None] * direction) / QUAD_BODY
    colour = torch.where(
        seen[..., None], torch.tensor(COLOURS["black"], device=DEVICE) * lit(normal)[..., None], colour
    )
    distance = torch.where(seen, reach, distance)

    facing = (direction * up).sum(-1)
    for along_forward, along_right in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        hub = centre + QUAD_ARM * (along_forward * forward + along_right * right) + 0.4 * QUAD_BODY * up
        reach = ((hub - origin) * up).sum(-1) / facing
        inside = (origin + reach[..., None] * direction - hub).norm(dim=-1) < QUAD_ROTOR
        seen = inside & (reach > 0) & (reach < distance)
        rotor = (
            torch.tensor(COLOURS["cardinal"], device=DEVICE)
            * lit(up.expand_as(direction) * facing.sign()[..., None] * -1)[..., None]
        )
        colour = torch.where(seen[..., None], rotor, colour)
        distance = torch.where(seen, reach, distance)
    return colour, distance


def camera_axes(position: torch.Tensor):
    """Forward, right and up axes of a camera at `position` (n, 3) that looks at the die with z up."""
    forward = -position / position.norm(dim=-1, keepdim=True)
    right = torch.cross(forward, torch.tensor([0.0, 0.0, 1.0], device=DEVICE).expand_as(forward), dim=-1)
    right = right / right.norm(dim=-1, keepdim=True)
    return forward, right, torch.cross(right, forward, dim=-1)


def photograph(
    position: torch.Tensor, size: int, fov: float, die=STANDARD_DIE, drone: torch.Tensor | None = None
) -> torch.Tensor:
    """An image (n, 3, size, size) in [0, 1] from a camera at `position` looking at the die."""
    forward, right, up = camera_axes(position)
    ticks = ((torch.arange(size * SUPERSAMPLE, device=DEVICE) + 0.5) / (size * SUPERSAMPLE) * 2 - 1) * math.tan(fov / 2)
    direction = (
        forward[:, None, None]
        + ticks[None, None, :, None] * right[:, None, None]
        - ticks[None, :, None, None] * up[:, None, None]
    )
    direction = direction / direction.norm(dim=-1, keepdim=True)
    colour, _ = trace(position[:, None, None].expand_as(direction), direction, die, drone)
    return F.avg_pool2d(colour.permute(0, 3, 1, 2), SUPERSAMPLE).clamp(0, 1)


def scan(position: torch.Tensor) -> torch.Tensor:
    """Lidar: ranges (n, LIDAR_BEAMS) of beams spread around the drone in the plane of its forward and right axes."""
    forward, right, _ = camera_axes(position)
    angle = torch.arange(LIDAR_BEAMS, device=DEVICE) * 2 * math.pi / LIDAR_BEAMS
    direction = angle.cos()[None, :, None] * forward[:, None] + angle.sin()[None, :, None] * right[:, None]
    _, distance = trace(position[:, None].expand_as(direction), direction)
    return (distance / LIDAR_MAX).clamp(max=1.0)


def sense(states: torch.Tensor, die=STANDARD_DIE, noisy: bool = False) -> dict:
    """Every sensor reading for states (..., 4). With noisy on, each reading carries Gaussian noise.

    ego    onboard camera looking at the die, uint8 (..., 3, EGO_SIZE, EGO_SIZE)
    room   fixed camera in a ceiling corner that sees the die and the drone, uint8 (..., 3, ROOM_SIZE, ROOM_SIZE)
    lidar  32 ranges around the drone, as a share of LIDAR_MAX
    imu    the drone's velocity, (..., 3)
    """
    lead = states.shape[:-1]
    position, velocity = kinematics(states.reshape(-1, 4))
    corner = torch.tensor(ROOM_CAMERA, device=DEVICE)

    def noise(reading: torch.Tensor, name: str) -> torch.Tensor:
        return reading + SENSOR_NOISE[name] * torch.randn_like(reading) if noisy else reading

    ego, room = [], []
    for chunk in position.split(RENDER_CHUNK):
        ego.append((noise(photograph(chunk, EGO_SIZE, EGO_FOV, die), "ego").clamp(0, 1) * 255).round().byte())
        seen = photograph(corner.expand_as(chunk), ROOM_SIZE, ROOM_FOV, die, drone=chunk)
        room.append((noise(seen, "room").clamp(0, 1) * 255).round().byte())
    return {
        "ego": torch.cat(ego).view(*lead, 3, EGO_SIZE, EGO_SIZE),
        "room": torch.cat(room).view(*lead, 3, ROOM_SIZE, ROOM_SIZE),
        "lidar": noise(scan(position), "lidar").view(*lead, LIDAR_BEAMS),
        "imu": noise(velocity, "imu").view(*lead, 3),
    }


UNSEEN_DIE = [("square", "blue"), *STANDARD_DIE[1:]]  # the +x face carries a symbol and a colour absent from the data
SHOWN_STEPS = 12
ORBIT_VIEWS = 8

# The showcase: one smooth orbit rendered for the slides, larger than the sensors report.
SHOWCASE_SECONDS = 10.4
SHOWCASE_EVERY = 2  # simulator steps between rendered frames
SHOWCASE_AZIMUTH_TORQUE = 0.12  # holds a steady 0.6 rad/s around the die
SHOWCASE_POLAR_TORQUE = 0.07  # amplitude of a slow up-and-down
SCENE_SIZE = 320
SCENE_FOV = math.radians(54)  # tighter than the room camera sensor, so the die and drone fill the frame
SHOWCASE_EGO_SIZE = 256
SPRITE_COLUMNS = 8


def pack(images: torch.Tensor) -> dict:
    """uint8 images as base64, with their shape."""
    array = images.cpu().numpy()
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


def showcase() -> dict:
    """One smooth orbit: the room camera's view with the quadrotor in it, the onboard view, and the lidar beams."""
    state = torch.tensor([[-0.9, math.radians(62), SHOWCASE_AZIMUTH_TORQUE / DAMPING, 0.0]], device=DEVICE)
    steps = round(SHOWCASE_SECONDS / SIM_DT)
    states = []
    for k in range(steps):
        if k % SHOWCASE_EVERY == 0:
            states.append(state)
        polar_torque = SHOWCASE_POLAR_TORQUE * math.sin(2 * math.pi * k * SIM_DT / SHOWCASE_SECONDS * 2)
        state = simulator_step(state, torch.tensor([[SHOWCASE_AZIMUTH_TORQUE, polar_torque]], device=DEVICE))
    states = torch.cat(states)
    position, _ = kinematics(states)
    corner = torch.tensor(ROOM_CAMERA, device=DEVICE).expand_as(position)
    scene = photograph(corner, SCENE_SIZE, SCENE_FOV, drone=position)
    ego = photograph(position, SHOWCASE_EGO_SIZE, EGO_FOV)
    forward, right, _ = camera_axes(position)
    angle = torch.arange(LIDAR_BEAMS, device=DEVICE) * 2 * math.pi / LIDAR_BEAMS
    beams = angle.cos()[None, :, None] * forward[:, None] + angle.sin()[None, :, None] * right[:, None]
    hits = position[:, None] + (scan(position) * LIDAR_MAX)[..., None] * beams
    return {"states": states, "position": position, "scene": scene, "ego": ego, "lidar_hits": hits}


def sprite(images: torch.Tensor, path: Path) -> dict:
    """Save frames (n, 3, size, size) as one PNG, SPRITE_COLUMNS to a row. Returns how to cut it up again."""
    n, size = len(images), images.shape[-1]
    rows = math.ceil(n / SPRITE_COLUMNS)
    sheet = torch.ones(rows * size, SPRITE_COLUMNS * size, 3)
    for k, image in enumerate(images.clamp(0, 1).permute(0, 2, 3, 1).cpu()):
        row, column = divmod(k, SPRITE_COLUMNS)
        sheet[row * size : (row + 1) * size, column * size : (column + 1) * size] = image
    plt.imsave(path, sheet.numpy())
    return {"file": path.name, "frames": n, "frame_size": size, "columns": SPRITE_COLUMNS}


def main() -> None:
    torch.manual_seed(0)
    states, actions = play(EPISODES, EPISODE_STEPS)
    episode = sense(states[0, : SHOWN_STEPS + 1])
    position, _ = kinematics(states)

    # The die from eight places around the orbit, with the standard faces and with the unseen face.
    azimuth = torch.arange(ORBIT_VIEWS, device=DEVICE) * 2 * math.pi / ORBIT_VIEWS
    around = torch.stack(
        [azimuth, torch.full_like(azimuth, math.radians(60)), torch.zeros_like(azimuth), torch.zeros_like(azimuth)], -1
    )
    views = {"standard": sense(around)["ego"], "unseen_face": sense(around, UNSEEN_DIE)["ego"]}

    numbers = {"ego": 3 * EGO_SIZE**2, "room": 3 * ROOM_SIZE**2, "lidar": LIDAR_BEAMS, "imu": 3}
    transitions = EPISODES * EPISODE_STEPS
    print(
        f"{EPISODES} episodes x {EPISODE_STEPS} steps = {transitions} transitions, {transitions * DT / 60:.0f} minutes; "
        f"{sum(numbers.values())} numbers per observation from a state of 4"
    )

    show = showcase()
    OUT.mkdir(parents=True, exist_ok=True)
    sprites = {name: sprite(show[name], OUT / f"drone_data_{name}.png") for name in ("scene", "ego")}

    fig = plt.figure(figsize=(16, 15))
    grid = fig.add_gridspec(7, SHOWN_STEPS, height_ratios=[2, 2, 1, 1, 0.8, 1, 1])
    for k in range(6):
        frame = k * len(show["scene"]) // 6
        for row, name in enumerate(("scene", "ego")):
            ax = fig.add_subplot(grid[row, 2 * k : 2 * k + 2])
            ax.imshow(show[name][frame].permute(1, 2, 0).cpu())
            if k == 0:
                ax.set_ylabel("showcase: room view" if row == 0 else "showcase: onboard", fontsize=8)
    grid = grid[2:, :].subgridspec(5, SHOWN_STEPS, height_ratios=[1, 1, 0.8, 1, 1])
    for t in range(SHOWN_STEPS):
        ax = fig.add_subplot(grid[0, t])
        ax.imshow(episode["ego"][t].permute(1, 2, 0).cpu())
        ax.set_title(f"t = {t * DT:.1f} s", fontsize=8)
        ax = fig.add_subplot(grid[1, t])
        ax.imshow(episode["room"][t].permute(1, 2, 0).cpu())
        ax = fig.add_subplot(grid[2, t])
        ax.plot(episode["lidar"][t].cpu(), lw=1)
        ax.set_ylim(0, 0.8)
        ax.set_xlabel(f"a = ({actions[0, t, 0].item():+.2f}, {actions[0, t, 1].item():+.2f})", fontsize=7)
    for t in range(ORBIT_VIEWS):
        for row, name in ((3, "standard"), (4, "unseen_face")):
            ax = fig.add_subplot(grid[row, t])
            ax.imshow(views[name][t].permute(1, 2, 0).cpu())
            if t == 0:
                ax.set_ylabel(name.replace("_", " "), fontsize=8)
    for ax in fig.axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.axes[12].set_ylabel("ego camera", fontsize=8)
    fig.axes[13].set_ylabel("room camera", fontsize=8)
    fig.axes[14].set_ylabel("lidar", fontsize=8)
    fig.tight_layout()

    write(
        "drone_data",
        {
            "parameters": {
                "orbit_radius": ORBIT_RADIUS,
                "inertia": INERTIA,
                "damping": DAMPING,
                "torque_max": TORQUE_MAX,
                "seconds_per_step": DT,
                "polar_limits_deg": [round(math.degrees(POLAR_MIN)), round(math.degrees(POLAR_MAX))],
                "die_side": 2 * DIE_HALF,
                "room_low": ROOM_LOW,
                "room_high": ROOM_HIGH,
                "room_camera": ROOM_CAMERA,
            },
            "state_size": 4,
            "numbers_per_observation": numbers,
            "episodes": EPISODES,
            "steps_per_episode": EPISODE_STEPS,
            "transitions": transitions,
            "minutes_of_experience": round(transitions * DT / 60, 1),
            "die_faces": {
                "order": ["+x", "-x", "+y", "-y", "top", "bottom"],
                "standard": STANDARD_DIE,
                "unseen_face": UNSEEN_DIE,
            },
            "episode": {
                "seconds": [round(t * DT, 2) for t in range(SHOWN_STEPS + 1)],
                "ego": pack(episode["ego"]),
                "room": pack(episode["room"]),
                "lidar": rounded(episode["lidar"]),
                "imu": rounded(episode["imu"]),
                "actions": rounded(actions[0, :SHOWN_STEPS]),
                "position": rounded(position[0, : SHOWN_STEPS + 1]),
            },
            "orbit_views": {
                "azimuth_deg": [round(math.degrees(a)) for a in azimuth.tolist()],
                "polar_deg": 60,
                "standard": pack(views["standard"]),
                "unseen_face": pack(views["unseen_face"]),
            },
            "example_paths": rounded(position[:6]),
            "showcase": {
                "seconds_per_frame": round(SHOWCASE_EVERY * SIM_DT, 3),
                "scene": sprites["scene"],
                "ego": sprites["ego"],
                "position": rounded(show["position"]),
                "lidar_hits": rounded(show["lidar_hits"], 2),
                "room_camera": ROOM_CAMERA,
                "note": f"Rendered for display. The cameras the models see are {EGO_SIZE} and {ROOM_SIZE} pixels wide.",
            },
        },
        fig,
    )


if __name__ == "__main__":
    main()
