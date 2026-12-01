# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "numpy", "matplotlib"]
# ///
"""The drone world model with its encodings side by side: the model of the architecture slide.

The drone world has four sensors: an onboard camera, a fixed room camera, a lidar and an IMU.
Each camera has a small CNN encoder and the lidar an MLP; each returns fewer numbers than it is
given. The IMU reading is three numbers and is used as it is. The latent is these encodings
side by side, 128 + 128 + 8 + 3 = 267 numbers, with no further step that mixes them. A
predictor advances the latent given the torque, and every sensor is decoded from the whole of
it.

scripts/drone_world_model.py is a second drone model, whose sizes the talk quotes. It differs in
two ways: it encodes every sensor to 128 numbers, and an MLP fuses those 512 numbers into a
latent of 64. This script is trained and evaluated in the same way, on the same data, and
prints the same errors, so the two models can be compared as wholes; the comparison does not
isolate the fusion step.

The script also records one step of a held-out episode for the slide: an observation, the
torque applied, and the model's prediction of every sensor one step later.

    uv run scripts/drone_concat_model.py

Takes about seven minutes on one GPU.
Writes deck/data/drone_concat_model.json and a preview deck/data/drone_concat_model.png.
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


def step(state: torch.Tensor, torque: torch.Tensor, gusts: bool = False) -> torch.Tensor:
    """The true dynamics. state (n, 4) = (azimuth, polar angle, and their rates), in radians.

    Each angle is a damped rotor driven by its own torque, integrated with RK4. The polar angle
    stops at its limits. The action is held for FRAME_SKIP simulator steps. With gusts on, a
    random torque is added at every simulator step, so the same state and action lead to
    different next states.
    """
    torque = torque.clamp(-TORQUE_MAX, TORQUE_MAX)

    def derivative(s: torch.Tensor, applied: torch.Tensor) -> torch.Tensor:
        return torch.cat([s[..., 2:], (applied - DAMPING * s[..., 2:]) / INERTIA], -1)

    for _ in range(FRAME_SKIP):
        applied = torque + GUST * torch.randn_like(torque) if gusts else torque
        k1 = derivative(state, applied)
        k2 = derivative(state + 0.5 * SIM_DT * k1, applied)
        k3 = derivative(state + 0.5 * SIM_DT * k2, applied)
        k4 = derivative(state + SIM_DT * k3, applied)
        state = state + SIM_DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        polar = state[..., 1].clamp(POLAR_MIN, POLAR_MAX)
        polar_rate = torch.where(polar != state[..., 1], torch.zeros_like(polar), state[..., 3])
        state = torch.stack([state[..., 0] % (2 * math.pi), polar, state[..., 2], polar_rate], -1)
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


# The size of each sensor's part of the latent. The IMU reading is kept as it is.
ENCODING = {"ego": 128, "room": 128, "lidar": 8, "imu": 3}
LATENT = sum(ENCODING.values())  # the latent is the encodings side by side
WIDTH = 128  # hidden width of the vector encoders and decoders
HIDDEN = 256
UNROLL = 8
TRAIN_STEPS = 10_000
BATCH = 64
IMAGE_WEIGHT = 20.0  # pixel errors are small numbers; this puts cameras on the scale of the standardised vectors
PROBE_STEPS = 3000
SENSORS = ["ego", "room", "lidar", "imu"]
HELD_OUT_EPISODES = 256
SHOWN_EPISODE, SHOWN_STEP = 1, 7  # the held-out step recorded for the slide
SHOWN_STEPS = [0, 1, 2, 4, 8, 12, 16, 24, 32]


def mlp(*sizes: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class WorldModel(nn.Module):
    """The four boxes with several sensors: an encoder and a decoder per sensor, one latent, one predictor.

    Each sensor is encoded on its own: a small CNN for a camera, an MLP for the lidar, and the
    IMU reading as it is. The encodings side by side are the latent z. The predictor maps
    (z, torque) to the next z, and every sensor is decoded from the whole of z.
    """

    def __init__(self, sensors: list[str], scale: dict):
        super().__init__()
        self.sensors, self.scale = sensors, scale
        self.encoders, self.decoders = nn.ModuleDict(), nn.ModuleDict()
        for name in sensors:
            if name in IMAGES:
                halvings = int(math.log2(IMAGES[name] // 4))  # stride-2 layers down to a 4 x 4 map
                width = [3, 32, 64, 128, 128, 128][: halvings + 1]
                down = [
                    layer for i in range(halvings) for layer in (nn.Conv2d(width[i], width[i + 1], 4, 2, 1), nn.ReLU())
                ]
                up = [
                    layer
                    for i in range(halvings, 0, -1)
                    for layer in (nn.ConvTranspose2d(width[i], width[i - 1], 4, 2, 1), nn.ReLU())
                ]
                self.encoders[name] = nn.Sequential(*down, nn.Flatten(), nn.Linear(width[-1] * 16, ENCODING[name]))
                self.decoders[name] = nn.Sequential(
                    nn.Linear(LATENT, width[-1] * 16), nn.ReLU(), nn.Unflatten(1, (width[-1], 4, 4)), *up[:-1]
                )
            else:
                same = ENCODING[name] == VECTORS[name]
                self.encoders[name] = nn.Identity() if same else mlp(VECTORS[name], WIDTH, ENCODING[name])
                self.decoders[name] = mlp(LATENT, WIDTH, WIDTH, VECTORS[name])
        self.predictor = mlp(LATENT + 2, HIDDEN, HIDDEN, LATENT)

    def normalise(self, name: str, reading: torch.Tensor) -> torch.Tensor:
        """Images to [0, 1]; vectors to zero mean and unit spread."""
        if name in IMAGES:
            return reading.float() / 255
        return (reading - self.scale[name][0]) / self.scale[name][1]

    def encode(self, obs: dict) -> torch.Tensor:
        return torch.cat([self.encoders[name](self.normalise(name, obs[name])) for name in self.sensors], -1)

    def predict(self, z: torch.Tensor, torque: torch.Tensor) -> torch.Tensor:
        return z + self.predictor(torch.cat([z, torque / TORQUE_MAX], -1))

    def decode(self, z: torch.Tensor) -> dict:
        """Every sensor reading in sensor units: images in [0, 1], vectors as measured."""
        out = {}
        for name in self.sensors:
            reading = self.decoders[name](z)
            out[name] = reading if name in IMAGES else reading * self.scale[name][1] + self.scale[name][0]
        return out

    def error(self, z: torch.Tensor, obs: dict) -> torch.Tensor:
        """Squared error of every decoded sensor against the real reading, in normalised units."""
        total = 0.0
        for name in self.sensors:
            target = self.normalise(name, obs[name])
            if name in IMAGES:
                total = total + IMAGE_WEIGHT * F.mse_loss(self.decoders[name](z), target)
            else:
                total = total + F.mse_loss(self.decoders[name](z), target)
        return total


def train_world_models(
    data: dict, actions: torch.Tensor, sensors: list[str], members: int = 1, label: str = ""
) -> list[WorldModel]:
    """Fit `members` world models, differing only in their random start, to logged episodes.

    data[name] has shape (episodes, steps + 1, ...). The loss reconstructs every sensor at time t
    and then predicts every sensor for the next UNROLL steps from the model's own latents.
    """
    torch.manual_seed(0)
    scale = {name: (data[name].mean(), data[name].std()) for name in sensors if name in VECTORS}
    models = [WorldModel(sensors, scale).to(DEVICE) for _ in range(members)]
    optimizer = torch.optim.Adam([p for model in models for p in model.parameters()], lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, TRAIN_STEPS)
    episodes, length = actions.shape[:2]
    offsets = torch.arange(UNROLL + 1, device=DEVICE)
    for iteration in range(TRAIN_STEPS):
        episode = torch.randint(episodes, (BATCH, 1), device=DEVICE)
        time = torch.randint(length - UNROLL + 1, (BATCH, 1), device=DEVICE) + offsets
        window = {name: data[name][episode, time] for name in sensors}
        torque = actions[episode, time[:, :-1]]
        loss = 0.0
        for model in models:
            z = model.encode({name: reading[:, 0] for name, reading in window.items()})
            loss = loss + model.error(z, {name: reading[:, 0] for name, reading in window.items()})
            for t in range(UNROLL):
                z = model.predict(z, torque[:, t])
                loss = loss + model.error(z, {name: reading[:, t + 1] for name, reading in window.items()}) / UNROLL
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if iteration % 2500 == 0:
            print(f"  {label}step {iteration:>6} loss {loss.item() / members:.4f}", flush=True)
    return [model.eval().requires_grad_(False) for model in models]


def fit_position_probe(model: WorldModel, data: dict, position: torch.Tensor) -> nn.Module:
    """A readout of the drone's position from the latent, used only to score the model.

    The model is never given the position. The probe is trained on latents of real observations.
    """
    torch.manual_seed(0)
    probe = mlp(LATENT, HIDDEN, HIDDEN, 3).to(DEVICE)
    optimizer = torch.optim.Adam(probe.parameters(), lr=1e-3)
    flat = {name: data[name].flatten(0, 1) for name in model.sensors}
    target = position.flatten(0, 1)
    for _ in range(PROBE_STEPS):
        index = torch.randint(len(target), (256,), device=DEVICE)
        loss = F.mse_loss(probe(model.encode({name: reading[index] for name, reading in flat.items()})), target[index])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return probe.eval().requires_grad_(False)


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


def to_uint8(images: torch.Tensor) -> torch.Tensor:
    return (images.clamp(0, 1) * 255).round().byte()


@torch.no_grad()
def main() -> None:
    torch.manual_seed(0)
    states, actions = play(EPISODES, EPISODE_STEPS)
    data = sense(states)
    position, _ = kinematics(states)
    with torch.enable_grad():
        model = train_world_models(data, actions, SENSORS)[0]
        probe = fit_position_probe(model, data, position)

    torch.manual_seed(1)
    held_states, held_actions = play(HELD_OUT_EPISODES, EPISODE_STEPS)
    truth = sense(held_states)
    true_position, _ = kinematics(held_states)

    # Imagine: encode the first observation, then apply the torques with no further observations.
    z = model.encode({name: truth[name][:, 0] for name in SENSORS})
    imagined = {name: [] for name in SENSORS}
    imagined_position = []
    for t in range(EPISODE_STEPS + 1):
        if t > 0:
            z = model.predict(z, held_actions[:, t - 1])
        for name, reading in model.decode(z).items():
            imagined[name].append(reading)
        imagined_position.append(probe(z))
    imagined = {name: torch.stack(frames, 1) for name, frames in imagined.items()}
    imagined_position = torch.stack(imagined_position, 1)

    curves = {
        "position": (imagined_position - true_position).norm(dim=-1).mean(0),
        "ego_pixel_rmse": (imagined["ego"] - truth["ego"].float() / 255).pow(2).mean((0, 2, 3, 4)).sqrt(),
        "room_pixel_rmse": (imagined["room"] - truth["room"].float() / 255).pow(2).mean((0, 2, 3, 4)).sqrt(),
        "lidar_rmse_m": LIDAR_MAX * (imagined["lidar"] - truth["lidar"]).pow(2).mean((0, 2)).sqrt(),
        "imu_rmse": (imagined["imu"] - truth["imu"]).pow(2).mean((0, 2)).sqrt(),
    }
    seconds = [round(t * DT, 2) for t in range(EPISODE_STEPS + 1)]
    for t in (0, 1, 8, 16, 32):
        print(f"t = {seconds[t]:>4} s  " + "  ".join(f"{key} {value[t].item():.4f}" for key, value in curves.items()))
    parameters = {
        "encoders": {name: sum(p.numel() for p in model.encoders[name].parameters()) for name in SENSORS},
        "predictor": sum(p.numel() for p in model.predictor.parameters()),
        "decoders": {name: sum(p.numel() for p in model.decoders[name].parameters()) for name in SENSORS},
        "total": sum(p.numel() for p in model.parameters()),
    }
    print(f"{parameters['total']:,} parameters")

    columns = len(SHOWN_STEPS)
    fig = plt.figure(figsize=(16, 12))
    grid = fig.add_gridspec(7, columns, height_ratios=[1, 1, 1, 1, 0.8, 0.15, 1.4])
    for column, t in enumerate(SHOWN_STEPS):
        rows = (
            (truth["ego"][0, t].float() / 255, "ego camera"),
            (imagined["ego"][0, t], "imagined"),
            (truth["room"][0, t].float() / 255, "room camera"),
            (imagined["room"][0, t], "imagined"),
        )
        for row, (image, label) in enumerate(rows):
            ax = fig.add_subplot(grid[row, column])
            ax.imshow(image.permute(1, 2, 0).clamp(0, 1).cpu())
            ax.set_xticks([])
            ax.set_yticks([])
            if column == 0:
                ax.set_ylabel(label, fontsize=9)
            if row == 0:
                ax.set_title(f"t = {seconds[t]} s", fontsize=9)
        ax = fig.add_subplot(grid[4, column])
        ax.plot(truth["lidar"][0, t].cpu(), color="k", lw=1)
        ax.plot(imagined["lidar"][0, t].cpu(), color="C0", lw=1, ls="--")
        ax.set_ylim(0, 0.8)
        ax.set_xticks([])
        ax.set_yticks([])
        if column == 0:
            ax.set_ylabel("lidar", fontsize=9)
    panels = (
        ("position", "position error (orbit radius 6)"),
        ("ego_pixel_rmse", "ego camera, RMS pixel error"),
        ("lidar_rmse_m", "lidar, RMS range error (m)"),
    )
    for column, (key, title) in enumerate(panels):
        ax = fig.add_subplot(grid[6, column * 3 : column * 3 + 3])
        ax.plot(seconds, curves[key].cpu())
        ax.set_xlabel("seconds imagined from one observation")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(bottom=0)
    fig.tight_layout()

    # One step for the slide: the observation at SHOWN_STEP, the torque applied, the prediction one step on,
    # and the first camera frame decoded from the latent of the observation itself.
    here = {name: truth[name][SHOWN_EPISODE : SHOWN_EPISODE + 1, SHOWN_STEP] for name in SENSORS}
    torque = held_actions[SHOWN_EPISODE : SHOWN_EPISODE + 1, SHOWN_STEP]
    ahead = model.decode(model.predict(model.encode(here), torque))
    rebuilt = model.decode(model.encode(here))
    write(
        "drone_concat_model",
        {
            "sensors": SENSORS,
            "numbers_per_observation": {
                "ego": 3 * EGO_SIZE**2,
                "room": 3 * ROOM_SIZE**2,
                "lidar": LIDAR_BEAMS,
                "imu": 3,
            },
            "encoding_sizes": ENCODING,
            "latent_size": LATENT,
            "hidden_size": HIDDEN,
            "parameters": parameters,
            "train_steps": TRAIN_STEPS,
            "unroll": UNROLL,
            "train_transitions": EPISODES * EPISODE_STEPS,
            "held_out_episodes": HELD_OUT_EPISODES,
            "orbit_radius": ORBIT_RADIUS,
            "seconds": seconds,
            "curves": {key: rounded(value, 4) for key, value in curves.items()},
            "example": {
                "action": rounded(torque[0]),
                "ego": pack(here["ego"][0]),
                "room": pack(here["room"][0]),
                "lidar": rounded(here["lidar"][0]),
                "imu": rounded(here["imu"][0]),
                "ego_next": pack(to_uint8(ahead["ego"][0])),
                "room_next": pack(to_uint8(ahead["room"][0])),
                "lidar_next": rounded(ahead["lidar"][0]),
                "imu_next": rounded(ahead["imu"][0]),
                "ego_rebuilt": pack(to_uint8(rebuilt["ego"][0])),
            },
        },
        fig,
    )


if __name__ == "__main__":
    main()
