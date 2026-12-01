# Building World Models: code

Code that goes along with the talk
[Building World Models](https://duncaneddy.com/talks/world-models/2026-aa228-world-models/)
(Stanford AA 228 / CS 238, December 1, 2026). Every figure with data in the slides was produced
by one of these scripts.

## Setup

Install [uv](https://docs.astral.sh/uv/). Nothing else: each script is a single file that
declares its own dependencies, and `uv run` installs them on first use.

```bash
git clone https://github.com/duncaneddy/2026_aa228_world_models.git
cd 2026_aa228_world_models
uv run scripts/mnist_world.py
```

A script trains its models from scratch, prints its numbers, and writes
`deck/data/<name>.json` (the data the slides draw from) and a preview figure
`deck/data/<name>.png`. The MNIST scripts download the dataset to `data/` on first use. The
times below are for one GPU; with no GPU the scripts fall back to the CPU, which is much slower.

## Scripts

Grouped by system: the digit world, the torus, the drone, the pendulum.

| Script | What it does | Time |
|---|---|---|
| `mnist_world.py` | The digit world: a handwritten digit on a wrap-around grid, shifted by four actions. | seconds |
| `mnist_autoencoder.py` | An autoencoder at latent sizes from 2 to 784, and the digit clusters in its latent. | 2 min |
| `mnist_action_ablation.py` | The same predictor with and without the action as an input. | 2 min |
| `mnist_collapse.py` | Representation collapse under a latent prediction loss, and three ways to prevent it: a frozen encoder and decoder, SIGReg, a decoder in the loss. | 6 min |
| `mnist_stochastic.py` | Stochastic transitions: one-point, Gaussian, mixture and flow-matching predictions of the next latent. | 2 min |
| `torus_data.py` | A point mass on a torus: random and expert trajectories, and where each data set has been. | seconds |
| `torus_data_mix.py` | World models trained on five mixes of random and expert data, scored by a planner. | 40 min |
| `torus_mppi.py` | Control with the learned model: MPPI against the true equations, and one model for several cost functions. | 3 min |
| `drone_data.py` | A drone orbiting a die, seen by two cameras, a lidar and an IMU: the simulator and its data. | seconds |
| `drone_concat_model.py` | A world model of the drone with one encoder and decoder per sensor and its encodings side by side: the model drawn on the architecture slide. | 7 min |
| `drone_world_model.py` | A second drone model that fuses its encodings into a latent of 64 numbers: the sizes quoted on the language-model slide. | 7 min |
| `pendulum_manifold.py` | A pendulum seen by a camera: the images lie on a two-dimensional sheet in the latent. | 5 min |

The torus world follows the torus environment of
[quickdraw](https://github.com/isaac-ward/quickdraw).
