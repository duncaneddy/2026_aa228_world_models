# Building World Models: code

Code that goes along with the talk
[Building World Models](https://duncaneddy.com/talks/world-models/2026-aa228-world-models/)
(Stanford AA 228 / CS 238, December 1, 2026).

## Setup

Install [uv](https://docs.astral.sh/uv/). Each script is a single file that declares its own
dependencies, and `uv run` installs them on first use.

```bash
git clone https://github.com/duncaneddy/2026_aa228_world_models.git
cd 2026_aa228_world_models
uv run scripts/mnist_world.py
```

A script trains its models from scratch, prints its numbers, and writes
`deck/data/<name>.json` (the data the slides draw from) and a preview figure
`deck/data/<name>.png`. The MNIST scripts download the dataset to `data/` on first use. With no
GPU the scripts fall back to the CPU, which is much slower.

## Scripts

Grouped by system: the digit world, the torus, the drone, the pendulum.

| Script | What it does |
|---|---|
| `mnist_world.py` | The digit world: a handwritten digit on a wrap-around grid, shifted by four actions. |
| `mnist_autoencoder.py` | An autoencoder at latent sizes from 2 to 784, and the digit clusters in its latent. |
| `mnist_action_ablation.py` | The same predictor with and without the action as an input. |
| `mnist_collapse.py` | Representation collapse under a latent prediction loss, and three ways to prevent it: a frozen encoder and decoder, SIGReg, a decoder in the loss. |
| `mnist_stochastic.py` | Stochastic transitions: one-point, Gaussian, mixture and flow-matching predictions of the next latent. |
| `torus_data.py` | A point mass on a torus: random and expert trajectories, and where each data set has been. |
| `torus_data_mix.py` | World models trained on five mixes of random and expert data, scored by a planner. |
| `torus_mppi.py` | Control with the learned model: MPPI against the true equations, and one model for several cost functions. |
| `drone_data.py` | A drone orbiting a die, seen by two cameras, a lidar and an IMU: the simulator and its data. |
| `drone_concat_model.py` | A world model of the drone with one encoder and decoder per sensor and its encodings side by side: the model drawn on the architecture slide. |
| `drone_world_model.py` | A second drone model that fuses its encodings into a latent of 64 numbers: the sizes quoted on the language-model slide. |
| `pendulum_manifold.py` | A pendulum seen by a camera: the images lie on a two-dimensional sheet in the latent. |

The torus world follows the torus environment of
[quickdraw](https://github.com/isaac-ward/quickdraw).

## License

MIT. See [LICENSE](LICENSE).
