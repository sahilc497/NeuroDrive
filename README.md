# NeuroDrive

### Biological Intelligence for Autonomous Vehicle Navigation

![Status](https://img.shields.io/badge/Status-Experimental-orange)
![Version](https://img.shields.io/badge/Version-0.4.0--alpha-blue)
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

Version 0.4 extends the hybrid neural navigation framework with a
kinematic bicycle vehicle model, acceleration and braking, bounded wheel
steering, rectangular vehicle geometry, and navigation around static and
moving obstacles. The original simplified motion model is retained as a
separate simulation mode.

The latest vehicle-physics benchmarks reached the destination and stopped
in all four tested static scenarios and all eleven tested dynamic scenarios.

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
    A[Simulated Environment and Virtual Sensors] --> B[Conventional Direction Selection]
    B --> P[Route Selection and A-Star Planning]
    P --> T[Waypoint Tracking and Heading Error]
    T --> C[Sensory Spike Encoder]
    C --> D[FlyBrain Connectome]
    D --> E[Neural Activity Readout]
    E --> F[Motor Decoder]
    F --> G[Vehicle Control and Simulated Movement Checks]
    T --> S[Conventional Speed and Braking Controller]
    S --> G
    G --> H[Legacy or Kinematic Bicycle Simulation]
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
- Kinematic bicycle motion with a configurable wheelbase, steering limits,
  acceleration, braking, and speed limits.
- Independent rectangular vehicle footprint and conservative swept-motion
  clearance checking against static and moving circular obstacles.
- Adaptive route-planning margins in dynamic bicycle mode.
- Guard braking and rejection of unsafe simulated movements.
- Destination arrival with zero final speed in bicycle mode.
- Interactive 2D vehicle simulator with environment and motion-model selection.
- Visualized planned route, actual trajectory, rectangular vehicle footprint,
  wheel angle, speed, guard braking steps, and live neural telemetry.
- Automated vehicle and geometry unit tests.
- REST API using FastAPI.
- Automated navigation benchmarks and CSV result reports.

## How It Works

1. The simulator provides the environment geometry and virtual LiDAR readings.
2. Conventional navigation software selects a desired direction. In bicycle
   mode, A* plans waypoints around known obstacle regions; the controller
   tracks these waypoints. Virtual LiDAR is visualized but is not the
   primary input to the bicycle-mode route planner.
3. The sensory encoder converts the heading error into neural stimulation.
4. FlyBrain propagates activity through biological synaptic connections.
5. Downstream neural firing rates are decoded into steering commands.
6. The conventional longitudinal controller selects acceleration or braking.
   In bicycle mode, the neural steering output sets the bounded wheel angle,
   and the kinematic model predicts the next movement.
7. Independent software checks the swept rectangular vehicle body against
   static and moving obstacles. The controller can attempt braking if the
   proposed movement fails the guard; unsafe motion is not committed.
8. The virtual vehicle advances and returns updated state and telemetry
   to the dashboard.

The steering response is derived from simulated neural activity.
Route planning, speed selection, obstacle prediction, and movement checks
remain conventional software components. NeuroDrive is a hybrid controller,
not an end-to-end biological driving system.

## Vehicle Physics

Version 0.4 adds an independent kinematic bicycle model that replaces
instantaneous heading changes with steering-dependent curved motion.

| Default Parameter | Value |
|---|---:|
| Wheelbase | 0.30 units |
| Maximum forward speed | 0.65 units/s |
| Maximum absolute wheel steering angle | 35° |
| Maximum acceleration | 0.45 units/s² |
| Maximum braking deceleration | 0.80 units/s² |
| Vehicle body length | 0.42 units |
| Vehicle body width | 0.22 units |
| Control interval | 0.30 s |

The rear-axle reference point follows the kinematic bicycle equations:

```math
\dot{x}=v\cos(\theta),\qquad
\dot{y}=v\sin(\theta)
```

```math
\dot{\theta}=\frac{v}{L}\tan(\delta)
```

Here, v is forward speed, L is wheelbase, theta is vehicle heading, and
delta is front-wheel steering angle. Vehicle motion is integrated with
bounded acceleration and braking; the vehicle cannot rotate in place
or reverse under the current model.

The rectangular footprint is defined relative to the rear axle. Movement
checks account for translation, rotation, and moving obstacle positions
within the simulated integration substeps. The reported clearance is a
conservative lower bound for accepted simulated motion, not a measurement
from a real vehicle.

Dynamic route planning starts with an additional margin of 0.35 units
and can fall back to 0.30, 0.25, or 0.20 units if no route is found.
These planning margins do not relax the rectangular-body movement guard.
This approach plans around the complete known travel regions of moving
obstacles rather than relying solely on online collision prediction.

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

### Experiment 9: Vehicle Physics and Geometry Validation

| Unit Test Suite | Passed | Total |
|---|---:|---:|
| Kinematic bicycle model | 8 | 8 |
| Rectangular vehicle geometry | 6 | 6 |
| Total | 14 | 14 |

The vehicle tests cover straight-line acceleration, braking without
reversing, speed limits, stationary behavior, symmetric turns, turn
radius, consistent time steps, and invalid controls. The geometry tests
cover front, side and corner clearance, rotated footprints, vehicle
length, and obstacle overlap.

A scripted driving experiment demonstrates acceleration, curved motion
at a fixed wheel angle, straight driving, and braking to a stop.

![Kinematic bicycle model demonstration](results/phase72_vehicle_demo.png)

### Experiment 10: FlyBrain Bicycle Steering

| Target Heading | Final Heading | Absolute Heading Error | Steps | Final Speed | Result |
|---:|---:|---:|---:|---:|---|
| 45° | 42.627° | 2.373° | 11 | 0.000 | Reached and stopped |
| 90° | 86.761° | 3.239° | 15 | 0.000 | Reached and stopped |
| −90° | 272.582° | 2.582° | 15 | 0.000 | Reached and stopped |

The final heading of 272.582° is equivalent to −87.418°. All three
experiments stopped at zero speed with an absolute wrapped heading error
below 4°.

![FlyBrain bicycle steering trajectories](results/phase73_neural_vehicle.png)

### Experiment 11: Static Bicycle Navigation

The following results use the rectangular vehicle footprint and the
kinematic bicycle model.

| Scenario | Steps | Final Distance | Final Speed | Path Length | Clearance Lower Bound | Result |
|---|---:|---:|---:|---:|---:|---|
| Empty | 53 | 0.178 | 0.000 | 5.551 | N/A | Reached |
| Single obstacle | 62 | 0.185 | 0.000 | 6.480 | 0.632 | Reached |
| Multiple obstacles | 62 | 0.171 | 0.000 | 6.698 | 0.565 | Reached |
| Corridor | 74 | 0.169 | 0.000 | 7.728 | 0.531 | Reached |

Observed success rate: **4/4 (100%)**. All four runs stopped at the
destination within the configured 0.25-unit goal tolerance. There were
no recorded guard-braking steps or safety stops in these four runs.
Clearance is not applicable to the empty environment.

![Static bicycle navigation trajectories](results/phase74_bicycle_navigation.png)

### Experiment 12: Dynamic Bicycle Navigation

An initial test with a fixed 0.35-unit planning margin reached the goal
in 9/11 scenarios. The multiple-moving-obstacle and two-crossing-obstacle
cases were blocked before vehicle movement because no route was found
under that configuration.

The adaptive planning margin was then introduced, while preserving
the independent rectangular-body movement guard.

| Scenario | Steps | Final Distance | Path Length | Clearance Lower Bound | Mean Neural Latency | Result |
|---|---:|---:|---:|---:|---:|---|
| Standard | 65 | 0.168 | 7.038 | 0.658 | 350.90 ms | Reached |
| Slow | 65 | 0.168 | 7.038 | 0.555 | 308.53 ms | Reached |
| Fast | 65 | 0.168 | 7.038 | 0.544 | 332.48 ms | Reached |
| Shifted | 65 | 0.168 | 7.038 | 0.851 | 328.41 ms | Reached |
| Multiple moving | 64 | 0.172 | 6.942 | 0.636 | 315.88 ms | Reached |
| New phase | 65 | 0.168 | 7.038 | 0.742 | 319.91 ms | Reached |
| New speed | 65 | 0.168 | 7.038 | 0.626 | 322.98 ms | Reached |
| Diagonal | 70 | 0.172 | 6.907 | 0.500 | 335.34 ms | Reached |
| Vertical | 63 | 0.175 | 6.843 | 0.637 | 325.77 ms | Reached |
| Larger obstacle | 76 | 0.175 | 7.859 | 0.604 | 329.32 ms | Reached |
| Two crossing | 66 | 0.174 | 7.196 | 0.573 | 322.89 ms | Reached |

| Metric | Result |
|---|---:|
| Fixed-margin baseline | 9/11 (81.8%) |
| Adaptive-margin results | 11/11 (100%) |
| Blocked runs after adaptation | 0 |
| Safety stops | 0 |
| Total guard-braking steps | 0 |
| Final speed in all eleven runs | 0.000 units/s |
| Minimum reported accepted-motion clearance lower bound | 0.500 units |
| Mean final distance (average of scenario values) | 0.171 units |
| Mean neural latency (average of scenario means) | 326.58 ms |

![Dynamic bicycle navigation trajectories](results/phase79_dynamic_bicycle.png)

The fixed-margin and adaptive-margin results are comparisons on the same
development scenarios, not independent test sets. The improvement
demonstrates better route availability in these known environments.
Identical trajectories in some speed and start-phase variants reflect
planning around full known obstacle travel regions. Since no guard
braking occurred, these runs do not independently establish the
effectiveness of emergency braking under unexpected obstacles.

### Phase 7 Validation Summary

| Evaluation | Observed Result |
|---|---:|
| Vehicle and geometry unit tests | 14/14 |
| Neural bicycle heading experiments | 3/3 |
| Static bicycle navigation | 4/4 |
| Dynamic bicycle navigation | 11/11 |

All results refer to the specified simulation configurations and CPU
development runs. Additional independent scenarios, repeated trials,
and conventional steering-controller comparisons are still required.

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
- Kinematic bicycle modeling
- Rectangular vehicle collision geometry
- Python unittest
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
│   │   ├── planner.py
│   │   ├── vehicle.py
│   │   ├── geometry.py
│   │   └── bicycle_world.py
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
│   ├── phase65_holdout.py
│   ├── phase72_vehicle_demo.py
│   ├── phase73_neural_vehicle.py
│   ├── phase74_bicycle_navigation.py
│   └── phase79_dynamic_bicycle.py
├── tests/
│   ├── test_vehicle.py
│   └── test_geometry.py
├── results/
│   ├── phase72_vehicle_demo.csv
│   ├── phase73_neural_vehicle.csv
│   ├── phase74_bicycle_navigation.csv
│   ├── phase79_baseline_margin035.csv
│   ├── phase79_dynamic_bicycle.csv
│   └── ...                        # Benchmark plots and earlier CSVs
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

If v0.4 is still on its development branch, switch to it after cloning:

```bash
cd ~/neurodrive
git switch phase7-vehicle-physics
```

Once v0.4 is merged into the default branch, this step is unnecessary.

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

Choose the legacy or bicycle motion model, select an environment,
press **Load map**, and then **Start**. Use the seed field when selecting
a random environment.

In bicycle mode, the dashed line represents the planned route and the
solid trajectory represents the actual vehicle motion.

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
| POST | /simulation/stop | Halt simulation advancement |
| POST | /simulation/scenario | Load an environment and select a motion model |

### Load a Random Environment

```bash
curl -X POST http://127.0.0.1:8766/simulation/scenario \
-H "Content-Type: application/json" \
-d '{"scenario":"random","seed":42}'
```

Supported scenario names: `single`, `multiple`, `corridor`,
`random`, and `dynamic`. The optional `motion_model` field selects
`legacy` (default) or `bicycle`. See the interactive API documentation
for the current request schema.

Example: select the dynamic environment in bicycle mode:

```bash
curl -X POST http://127.0.0.1:8766/simulation/scenario \
-H "Content-Type: application/json" \
-d '{"scenario":"dynamic","seed":42,"motion_model":"bicycle"}'
```

The stop endpoint halts simulation advancement; it is not a physical
emergency-braking interface.

### Neural Steering Request

```bash
curl -X POST http://127.0.0.1:8766/brain/steer \
-H "Content-Type: application/json" \
-d '{"error":90}'
```

The neural steering endpoint is intended for experiments when
the simulation is not running.

## Running Tests

Run the vehicle and geometry tests from the NeuroDrive repository:

```bash
cd ~/neurodrive

~/flybrain/.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v
```

## Running Benchmarks

### Phase 7: Vehicle Physics

```bash
cd ~/flybrain

PYTHONPATH="$HOME/neurodrive" .venv/bin/python \
  ~/neurodrive/experiments/phase72_vehicle_demo.py

PYTHONPATH="$HOME/neurodrive" .venv/bin/python \
  ~/neurodrive/experiments/phase73_neural_vehicle.py

PYTHONPATH="$HOME/neurodrive" .venv/bin/python \
  ~/neurodrive/experiments/phase74_bicycle_navigation.py

PYTHONPATH="$HOME/neurodrive" .venv/bin/python \
  ~/neurodrive/experiments/phase79_dynamic_bicycle.py
```

### Phase 6: Legacy Hybrid Navigation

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
- [x] Phase 7: Improved vehicle physics (v0.4 milestone)
  - [x] Kinematic bicycle model, acceleration, braking, and steering constraints
  - [x] FlyBrain-driven bicycle heading control
  - [x] Static navigation and dashboard integration
  - [x] Rectangular footprint and swept-motion clearance checking
  - [x] Dynamic bicycle navigation with adaptive route-planning margins
  - [x] Static and dynamic development benchmark suite
- [ ] Next milestone: Road and lane navigation
  - [ ] Road geometry, lane boundaries, and centerline tracking
  - [ ] Curved roads, intersections, and simulated traffic
  - [ ] Independent scenario validation and conventional-controller baselines
  - [ ] Camera-based perception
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
- Forward speed and braking remain controlled by conventional software.
- Vehicle motion uses a simplified kinematic bicycle model rather than
  full vehicle dynamics (tire forces, slip, friction, and inertia).
- The simulator uses idealized sensors, rectangular vehicle geometry, and
  circular obstacles; true road perception and lane tracking are not
  implemented.
- Bicycle-mode routing uses obstacle geometry known to the simulator,
  not an independently learned perception system.
- The adaptive planner can still fail to find routes that might be
  feasible with time-dependent planning.
- Guard braking has not yet been comprehensively evaluated under
  unexpected obstacles; simulation halt is not a real-world braking system.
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
