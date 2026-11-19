<p align="center">
  <img src="assets/logo.png" alt="WindGym Logo" width="400"/>
</p>

<h1 align="center">WindGym</h1>

<p align="center">
  <b>Reinforcement Learning Environment for Wind Farm Control</b>
</p>

<p align="center">
  <a href="https://gitlab.windenergy.dtu.dk/sys/windgym/-/commits/main">
    <img src="https://gitlab.windenergy.dtu.dk/sys/windgym/badges/main/coverage.svg" alt="Coverage"/>
  </a>
  <a href="https://gitlab.windenergy.dtu.dk/sys/windgym/-/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"/>
  </a>
  <a href="https://www.python.org/downloads/">
    <img src="https://img.shields.io/badge/python-3.10--3.14-blue.svg" alt="Python 3.10-3.14"/>
  </a>
  <a href="https://pixi.sh">
    <img src="https://img.shields.io/badge/package%20manager-pixi-blue" alt="Pixi"/>
  </a>
  <a href="https://doi.org/10.21105/joss.09946">
    <img src="https://joss.theoj.org/papers/10.21105/joss.09946/status.svg" alt="DOI"/>
  </a>
</p>

---

## Overview

WindGym provides a dynamic wind farm environment for developing and evaluating reinforcement learning agents for wind farm control. Built on [DYNAMIKS](https://gitlab.windenergy.dtu.dk/DYNAMIKS/dynamiks) and [PyWake](https://gitlab.windenergy.dtu.dk/TOPFARM/PyWake), it enables agents to learn optimal turbine yaw control strategies for power maximization and load reduction in complex wake interactions.

**📚 [View the full documentation here](https://sys.pages.windenergy.dtu.dk/windgym/)**

---

## Key Features

- **Realistic Simulations**: High-fidelity wind farm dynamics using DYNAMIKS and PyWake
- **Flexible Environments**: Support for single-agent and multi-agent scenarios
- **Turbulence Modeling**: Mann turbulence boxes and realistic wind conditions
- **Multiple Turbine Models**: From simplified PyWake models to high-fidelity HAWC2 simulations
- **Baseline Agents**: Pre-built agents including PyWake optimizer, greedy, and random controllers
- **Comprehensive Evaluation**: Tools for comparing agents across various wind conditions
- **Noise & Uncertainty**: Built-in support for noisy measurements and uncertainty modeling
- **Gymnasium Compatible**: Standard RL interface compatible with popular frameworks

---

## Quick Start

### Installation

```bash
git clone https://gitlab.windenergy.dtu.dk/sys/windgym.git
cd windgym
```

**Option A — pip:**

```bash
pip install -e .
```

**Option B — [pixi](https://pixi.sh)** (manages Python and all dependencies in an isolated environment):

| Platform | Install pixi |
|----------|-------------|
| Linux / macOS | `curl -fsSL https://pixi.sh/install.sh \| bash` |
| Windows | `powershell -c "irm https://pixi.sh/install.ps1 \| iex"` |

```bash
pixi install
pixi shell
```

For detailed installation instructions, see the [Installation Guide](https://sys.pages.windenergy.dtu.dk/windgym/installation).

### Basic Usage

```python
from WindGym import WindFarmEnv
from py_wake.examples.data.hornsrev1 import V80

# Create a wind farm environment
env = WindFarmEnv(
    turbine=V80(),           # PyWake turbine model
    x_pos=[0, 500, 1000],    # Turbine x positions (m)
    y_pos=[0, 0, 0],         # Turbine y positions (m)
    config="EnvConfigs/Env1.yaml",  # Configuration file
    n_passthrough=10,        # Number of flow passthroughs
    turbtype="Random",       # Turbulence type
)

# Run a simple episode
obs, info = env.reset()
for _ in range(100):
    action = env.action_space.sample()  # Random action
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break

env.close()
```

### Evaluate a Baseline Agent

```python
from WindGym.Agents import PyWakeAgent
from WindGym import FarmEval
from py_wake.examples.data.hornsrev1 import V80

# Turbine positions
x_pos = [0, 500, 1000]
y_pos = [0, 0, 0]

# Create environment with evaluation wrapper
env = FarmEval(
    turbine=V80(),
    x_pos=x_pos,
    y_pos=y_pos,
    config="EnvConfigs/Env1.yaml",
    Baseline_comp=True,  # Enable baseline comparison
)

# Use PyWake optimization as baseline
agent = PyWakeAgent(x_pos=x_pos, y_pos=y_pos, turbine=V80())

# Run evaluation
obs, info = env.reset()
for _ in range(100):
    action, _ = agent.predict(obs)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break

# Get results
results = env.get_results()
print(f"Average power: {results['power'].mean():.2f} W")
```

---

## Examples

See the [examples directory](examples/) for complete demonstrations:

| Example | Description |
|---------|-------------|
| [Quick start](examples/Quick%201%20Start.ipynb) | Quick start example |
| [Example 1](examples/Example%201%20Make%20environment.ipynb) | Create and configure environments |
| [Example 2](examples/Example%202%20Evaluate%20pretrained%20agent.ipynb) | Evaluate pre-trained RL agents |
| [Example 3](examples/Example%203%20load%20results%20from%20pre%20evaluated%20model.ipynb) | Analyze evaluation results |
| [Agent Comparison](examples/compare_agents_grid.py) | Compare multiple agents across wind conditions |
| [Measurement Error](examples/measurement_error/) | Working with measurement uncertainty |

<p align="center">
  <img src="examples/images/Flowfield_gif.gif" alt="Flow field animation" width="600"/>
</p>

---

## Documentation

- **[Installation Guide](https://sys.pages.windenergy.dtu.dk/windgym/installation)** - Setup instructions
- **[Core Concepts](https://sys.pages.windenergy.dtu.dk/windgym/concepts)** - Understanding WindGym architecture
- **[Agents](https://sys.pages.windenergy.dtu.dk/windgym/agents)** - Creating custom control agents
- **[Evaluation](https://sys.pages.windenergy.dtu.dk/windgym/evaluations)** - Testing and comparing agents
- **[Noise & Uncertainty](https://sys.pages.windenergy.dtu.dk/windgym/noise-and-uncertainty)** - Robust agent development

---


## Contributing

We welcome contributions! Feel free to open a merge request if you have anything you want to add.

---


## License

WindGym is released under the [MIT License](LICENSE).

Copyright (c) 2025 Technical University of Denmark (DTU)

---

## Citation

If you find WindGym useful in your research, please cite our JOSS paper:

```bibtex
@article{Nilsen2026,
  doi = {10.21105/joss.09946},
  url = {https://doi.org/10.21105/joss.09946},
  year = {2026},
  publisher = {The Open Journal},
  volume = {11},
  number = {120},
  pages = {9946},
  author = {Nilsen, Marcus Binder and Quick, Julian and Åstrand, Teodor Olof Benedict and Simutis, Ernestas and Réthoré, Pierre-Elouan Mikael},
  title = {WindGym: A Reinforcement Learning Environment for Wind Farm Control},
  journal = {Journal of Open Source Software}
}
```

For a list of research that uses WindGym — and how to add yours — see the
[Publications page](https://sys.pages.windenergy.dtu.dk/windgym/publications).

---

## Acknowledgements

<img align="left" src="assets/eu_flag.jpg" alt="Flag of the European Union" width="100">

The IntelliWind project has received funding from the European Union's Horizon Europe research and innovation programme under the Marie Skłodowska-Curie grant agreement No. 101168725.

<br clear="left"/>

---

## Support

- **Documentation**: https://sys.pages.windenergy.dtu.dk/windgym/
- **Issues**: https://gitlab.windenergy.dtu.dk/sys/windgym/-/issues
- **Discussions**: https://gitlab.windenergy.dtu.dk/sys/windgym/-/discussions

---

<p align="center">
  Developed by the <a href="https://windenergy.dtu.dk/">DTU Wind Energy Systems</a> group
</p>
