# NeuroDrive

### Biological Intelligence for Autonomous Vehicle Navigation

![Status](https://img.shields.io/badge/Status-Experimental-orange)
![Version](https://img.shields.io/badge/Version-0.3.0--alpha-blue)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688)
![Compute](https://img.shields.io/badge/Compute-CPU-green)

## Overview

NeuroDrive is an experimental autonomous navigation framework
that investigates the application of biological neural networks
to vehicle navigation.

Unlike conventional steering approaches that rely entirely on
engineered controllers or artificial neural networks, NeuroDrive integrates
a reconstructed fruit fly (Drosophila melanogaster) connectome as part
of its steering controller.

Version 0.3 introduces hybrid neural navigation, combining biological
neural steering with conventional A* route planning, dynamic obstacle
avoidance, prediction experiments, and independent simulated movement checks.

The project combines computational neuroscience, spiking neural
networks, robotics, and autonomous navigation. It remains a
simulation-only research prototype.

## Biological Neural Engine

NeuroDrive integrates the open-source FlyBrain simulation engine
and the MaleCNS v1.0 connectome.

| Metric | Value |
|---|---:|
| Biological neurons retained | 165,384 |
| Neural connections | 10,383,990 |
| Synapses | Approximately 103.2 million |
| Inhibitory neurons | 50,990 |
| Neural simulation | Spiking Neural Network |
| Current compute platform | CPU |

## System Architecture

```mermaid
flowchart TD
    A[Virtual Vehicle Sensors and Environment] --> B[Perception and Direction Selection]
    B --> P[Route Selection and A-Star Planning]
    P --> C[Sensory Spike Encoder]
    C --> D[FlyBrain Connectome]
    D --> E[Neural Activity Readout]
    E --> F[Motor Decoder]
    F --> G[Independent Simulated Movement Checks]
    G --> H[Vehicle Simulation]
    H --> A
    H --> I[Interactive Dashboard]
    D --> I
```

## Key Features

- Integration with a biologically reconstructed neural network.
- Direction-specific neuron stimulation.
- Biological steering signal decoding.
- Closed-loop heading control.
- Destination navigation.
- Single and multiple static-obstacle avoidance.
- Seven virtual LiDAR sensors.
- Corridor and reproducible seeded random environments.
- Dynamic obstacles with configurable simulated trajectories.
- Configurable prediction horizon and obstacle yielding.
- A* route planning around known moving-obstacle regions.
- Swept-motion collision checking.
- Interactive 2D vehicle simulator with environment selection.
- Live neural telemetry, vehicle speed, simulated time, and trajectory visualization.
- REST API using FastAPI.
- Automated navigation benchmarks and CSV result reports.

## How It Works

1. Virtual sensors measure the vehicle's surrounding environment.
2. Conventional navigation software selects a desired direction. In hybrid
   dynamic mode, A* plans a route around the known movement regions of obstacles.
3. The sensory encoder converts the heading error into neural stimulation.
4. FlyBrain propagates activity through biological synaptic connections.
5. Downstream neural firing rates are decoded into steering commands.
6. Independent software validates the proposed simulated movement, including
   relative motion between the vehicle and moving obstacles.
7. The virtual vehicle advances and returns updated sensor measurements
   to the dashboard.

The steering response is derived from simulated neural activity.
Route planning, speed selection, obstacle prediction, and movement checks
remain conventional software components. NeuroDrive is a hybrid controller,
not an end-to-end biological driving system.

## Experimental Results

### Experiment 1: Neural Steering

| Metric | Left Stimulation | Right Stimulation |
|---|---:|---:|
| Left firing rate | 43.33 Hz | 0.00 Hz |
| Right firing rate | 0.00 Hz | 43.33 Hz |
| Active neurons | 89 | 66 |

### Experiment 2: Heading Control

| Metric | Result |
|---|---:|
| Target heading | 90 degrees |
| Final heading | 90.6 degrees |
| Absolute heading error | 0.6 degrees |
| Control steps | 7 |

### Experiment 3: Destination Navigation

| Metric | Result |
|---|---:|
| Target position | (4, 4) |
| Final distance error | 0.242 units |
| Control steps | 23 |
| Destination reached | Yes |

### Experiment 4: Obstacle Avoidance

| Metric | Result |
|---|---:|
| Virtual LiDAR sensors | 7 |
| Final distance error | 0.179 units |
| Control steps | 32 |
| Simulated travel time | 9.6 seconds |
| Destination reached | Yes |
| Collision reported | No |

### Experiment 5: Multi-Environment Static Navigation

| Scenario | Control Steps | Final Distance | Path Length | Result |
|---|---:|---:|---:|---|
| Single obstacle | 32 | 0.179 | 5.987 | Reached |
| Multiple obstacles | 34 | 0.226 | 6.273 | Reached |
| Corridor | 36 | 0.184 | 6.587 | Reached |
| Random seed 42 | 48 | 0.200 | 7.981 | Reached |
| Random seed 43 | 32 | 0.216 | 6.065 | Reached |

Observed success rate: **5/5 (100%)** on the five tested static environments.

### Experiment 6: Dynamic Obstacle Avoidance

The first moving-obstacle experiment completed in 49 control steps
with 14 yield steps and a final goal distance of 0.193 units.

Five dynamic scenarios were then tested using the original
three-step prediction horizon.

| Scenario | Result | Final Distance |
|---|---|---:|
| Standard moving obstacle | Reached | 0.193 |
| Slow-moving obstacle | Reached | 0.200 |
| Fast-moving obstacle | Safety stop | 3.357 |
| Shifted obstacle starting position | Safety stop | 3.210 |
| Multiple moving obstacles | Reached | 0.193 |

Initial observed success rate: **3/5 (60%)**.

### Experiment 7: Prediction Horizon Optimization

The two scenarios that originally produced safety stops were
tested using five prediction horizons.

| Prediction Steps | Simulated Lookahead | Fast | Shifted | Success |
|---:|---:|---|---|---:|
| 3 | 0.9 s | Safety stop | Safety stop | 0% |
| 5 | 1.5 s | Safety stop | Safety stop | 0% |
| 8 | 2.4 s | Reached | Safety stop | 50% |
| 12 | 3.6 s | Reached | Reached | 100% |
| 16 | 4.8 s | Safety stop | Reached | 50% |

A 12-step horizon was provisionally selected. It achieved 5/5
successful runs when the original dynamic test suite was repeated,
but reached the destination in only 3/6 previously unseen scenarios.
This limitation motivated the hybrid route-planning approach.

### Experiment 8: Hybrid A* Route Planning

The hybrid planner uses the known swept regions of moving obstacles
to construct waypoints with a conservative clearance margin.
FlyBrain remains responsible for the neural steering response.

| Scenario | Control Steps | Final Distance | Minimum Clearance | Mean Neural Latency | Result |
|---|---:|---:|---:|---:|---|
| Diagonal | 43 | 0.157 | 0.427 | 340.77 ms | Reached |
| Larger obstacle | 45 | 0.166 | 0.335 | 327.79 ms | Reached |
| New phase | 45 | 0.193 | 0.487 | 334.46 ms | Reached |
| New speed | 45 | 0.193 | 0.331 | 339.13 ms | Reached |
| Two crossing | 40 | 0.150 | 0.394 | 305.62 ms | Reached |
| Vertical | 38 | 0.164 | 0.363 | 342.39 ms | Reached |

| Metric | Result |
|---|---:|
| Successful runs | 6/6 |
| Observed success rate | 100% |
| Safety stops | 0 |
| Minimum accepted swept-motion clearance | 0.331 units |
| Mean neural latency (average of scenario means) | Approximately 332 ms |

### Controller Comparison

| Controller | Evaluation Set | Success Rate |
|---|---|---:|
| Reactive, 3-step prediction | 5 original dynamic scenarios | 60% |
| Reactive, 12-step prediction | Same 5 original scenarios | 100% |
| Reactive, 12-step prediction | 6 initially unseen scenarios | 50% |
| Hybrid A* and FlyBrain steering | Same 6 difficult scenarios | 100% |

All distances are simulation units. A safety stop represents a rejected
simulated movement, not a recorded collision. Reported minimum clearances
are measured over accepted movements.

The six initially unseen scenarios became development tests once their
failures informed the hybrid planner. These results are initial
proof-of-concept experiments, not independent validation or
comprehensive autonomous driving benchmarks.

## Technology Stack

### Backend

- Python 3.12
- FastAPI
- Uvicorn
- NumPy
- PyArrow
- FlyBrain

### Frontend

- HTML5
- CSS3
- JavaScript
- Canvas API

### Research and Visualization

- Matplotlib
- Biological connectome data
- Spiking neural simulation
- A* route planning
- CSV-based benchmark evaluation

### Infrastructure

- Lightning AI Studio
- Linux cloud environment
- SSH port forwarding
- Git and GitHub
- Development compute: 4 virtual CPUs (2 cores / 4 threads), approximately 15 GiB RAM

## Project Structure

```text
NeuroDrive/
├── backend/
│   ├── brain/
│   │   └── adapter.py
│   ├── simulation/
│   │   ├── world.py
│   │   ├── scenarios.py
│   │   └── planner.py
│   └── main.py
├── frontend/
│   └── index.html
├── experiments/
│   ├── neurodrive_test.py
│   ├── neurodrive_controller.py
│   ├── neurodrive_nav.py
│   ├── neurodrive_obstacle.py
│   ├── phase6_benchmark.py
│   ├── phase63_dynamic_benchmark.py
│   ├── phase65_prediction.py
│   └── phase65_holdout.py
├── results/
│   └── ...                        # Benchmark CSVs and plots
├── .gitignore
└── README.md
```

## Installation

### Prerequisites

- Python 3.12 (tested version)
- Git
- Linux, macOS or Windows with WSL
- Sufficient memory and storage for the FlyBrain connectome

### 1. Clone FlyBrain

```bash
cd ~
git clone https://github.com/jppaquet/flybrain.git
cd flybrain
```

Follow the upstream FlyBrain repository setup instructions.

For systems with Python 3.12 installed:

```bash
PYTHON="$(command -v python3.12)" bash setup.sh
```

Alternatively, if using uv:

```bash
uv python install 3.12
PYTHON="$(uv python find 3.12)" bash setup.sh
```

### 2. Clone NeuroDrive

```bash
cd ~
git clone https://github.com/sahilc497/NeuroDrive.git neurodrive
```

Use the branch containing the v0.3 implementation if it has not yet
been merged into the default branch.

### 3. Install additional dependencies

```bash
cd ~/flybrain

.venv/bin/python -m pip install fastapi "uvicorn[standard]" python-dotenv matplotlib
```

### 4. Launch NeuroDrive

```bash
cd ~/flybrain

.venv/bin/python -m uvicorn backend.main:app \
--app-dir "$HOME/neurodrive" \
--host 127.0.0.1 \
--port 8766
```

Open the dashboard:

http://localhost:8766

API documentation:

http://localhost:8766/docs

For cloud-hosted installations, use private SSH port forwarding
to access the application from your local machine.

Choose an environment, press **Load map**, and then **Start**.
Use the seed field when selecting a random environment.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Navigation dashboard |
| GET | /health | Backend health check |
| POST | /brain/steer | Neural steering request |
| POST | /brain/reset | Reset neural state |
| GET | /simulation/state | Current simulation state |
| POST | /simulation/step | Advance simulation |
| POST | /simulation/reset | Reset current simulation |
| POST | /simulation/stop | Stop simulation |
| POST | /simulation/scenario | Load a preset, random or moving-obstacle environment |

### Load a Random Environment

```bash
curl -X POST http://127.0.0.1:8766/simulation/scenario \
-H "Content-Type: application/json" \
-d '{"scenario":"random","seed":42}'
```

Supported scenario names: `single`, `multiple`, `corridor`,
`random`, and `dynamic`.

### Neural Steering Request

```bash
curl -X POST http://127.0.0.1:8766/brain/steer \
-H "Content-Type: application/json" \
-d '{"error":90}'
```

The neural steering endpoint is intended for experiments when
the simulation is not running.

## Running Benchmarks

```bash
cd ~/flybrain

PYTHONPATH="$HOME/neurodrive" .venv/bin/python \
  ~/neurodrive/experiments/phase63_dynamic_benchmark.py

PYTHONPATH="$HOME/neurodrive" .venv/bin/python \
  ~/neurodrive/experiments/phase65_holdout.py
```

The experiments save CSV reports to `~/neurodrive/results`.
They use the current configured planner. Preserve previous CSVs
before rerunning experiments to compare controller versions.

The historical `phase65_prediction.py` study used the reactive planner,
not the subsequent A* controller. Select the reactive mode when
reproducing that experiment.

## Development Roadmap

- [x] Phase 1: FlyBrain installation and cloud infrastructure
- [x] Phase 2: Biological steering and heading control
- [x] Phase 3: 2D destination navigation
- [x] Phase 4: Single-obstacle avoidance and virtual LiDAR
- [x] Phase 5: Interactive dashboard and REST API
- [x] Phase 6.1: Multi-obstacle and randomized environment benchmarking
- [x] Phase 6.2: Interactive environment selection
- [x] Phase 6.3: Dynamic obstacle avoidance
- [x] Phase 6.4: Dynamic navigation benchmarking
- [x] Phase 6.5: Prediction horizon experiments
- [x] Phase 6.6: Hybrid route planning prototype
- [ ] Phase 7: Improved vehicle dynamics and road navigation
  - Kinematic bicycle model, acceleration, braking, and steering constraints
  - More realistic vehicle geometry and independent scenario validation
  - Camera-based perception and lane navigation
- [ ] Phase 8: Reinforcement learning and neural optimization
- [ ] Phase 9: Controlled low-speed physical robotic vehicle research, subject to validation

## Research Objectives

- Investigate biological connectomes as navigation controllers.
- Evaluate biological neural responses to environmental stimuli.
- Compare connectome-based steering against conventional controllers.
- Investigate neural processing latency and computational efficiency.
- Explore trainable sensory and motor adapters.
- Assess whether biological connectivity provides measurable
  advantages over artificial neural architectures.
- Measure the robustness of the hybrid controller across independent
  environments and obstacle trajectories.

## Current Limitations

- Direction and route selection use conventional algorithms.
- Forward speed is externally controlled; physical acceleration, braking,
  and steering geometry are not yet modeled.
- The simulator uses idealized sensors and obstacle shapes.
- The hybrid planner assumes known obstacle trajectories and can take
  conservative detours or reject feasible time-dependent routes.
- Obstacle avoidance has only been tested in limited scenarios, some
  of which were used during controller development.
- CPU latency remains substantial for real-time control.
- GPU acceleration and reinforcement learning are not implemented.
- Biological superiority over conventional navigation methods
  has not been established.

## Credits and Acknowledgements

NeuroDrive builds upon the following projects and research:

- FlyBrain: https://github.com/jppaquet/flybrain
- MaleCNS v1.0 connectome dataset and its contributing researchers.
- Shiu et al., "A Drosophila computational brain model reveals
  sensorimotor processing", Nature, 2024 (related research).

The upstream FlyBrain engine and biological connectome data
retain their respective licenses and attribution requirements.
Consult the upstream project and dataset terms before redistribution.

## Disclaimer

NeuroDrive is an experimental research project intended for
simulation and computational neuroscience exploration.

It is not a certified autonomous driving system and must not
be deployed on public roads or full-sized vehicles.

---

**Exploring autonomous navigation through biological intelligence.**
