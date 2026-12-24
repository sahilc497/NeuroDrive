# NeuroDrive

### Biological Intelligence for Autonomous Vehicle Navigation

![Status](https://img.shields.io/badge/Status-Experimental-orange)
![Version](https://img.shields.io/badge/Version-0.2.0--alpha-blue)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688)
![Compute](https://img.shields.io/badge/Compute-CPU-green)

## Overview

NeuroDrive is an experimental autonomous navigation framework
that investigates the application of biological neural networks
to vehicle navigation.

Unlike conventional approaches that rely entirely on artificial neural
networks, NeuroDrive integrates a reconstructed fruit fly
(Drosophila melanogaster) connectome as part of its steering controller.

The project combines computational neuroscience, spiking neural
networks, robotics, and autonomous navigation.

## Biological Neural Engine

NeuroDrive integrates the open-source FlyBrain simulation engine
and the MaleCNS v1.0 connectome.

| Metric | Value |
|---|---:|
| Biological neurons | 165,384 |
| Neural connections | 10,383,990 |
| Inhibitory neurons | 50,990 |
| Neural simulation | Spiking Neural Network |
| Current compute platform | CPU |

## System Architecture

```mermaid
flowchart TD
    A[Virtual Vehicle Sensors] --> B[Perception and Direction Selection]
    B --> C[Sensory Spike Encoder]
    C --> D[FlyBrain Connectome]
    D --> E[Neural Activity Readout]
    E --> F[Motor Decoder]
    F --> G[Independent Safety Controller]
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
- Single-obstacle avoidance.
- Seven virtual LiDAR sensors.
- Independent collision checking.
- Interactive 2D vehicle simulator.
- Live neural telemetry.
- REST API using FastAPI.
- Reproducible navigation experiments.

## How It Works

1. Virtual sensors measure the vehicle's surrounding environment.
2. A rule-based navigation policy selects a desired direction.
3. The sensory encoder converts heading error into neural stimulation.
4. FlyBrain propagates activity through biological synaptic connections.
5. Downstream neural firing rates are decoded into steering commands.
6. An independent safety layer validates the proposed movement.
7. The virtual vehicle moves and returns updated sensor measurements.

The steering response is derived from actual simulated neural activity.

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

These results represent initial proof-of-concept experiments,
not comprehensive autonomous driving benchmarks.

## Technology Stack

### Backend

- Python 3.12
- FastAPI
- Uvicorn
- NumPy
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

### Infrastructure

- Lightning AI Studio
- Linux cloud environment
- SSH port forwarding
- Git and GitHub

## Project Structure

```text
NeuroDrive/
├── backend/
│   ├── brain/
│   │   └── adapter.py
│   ├── simulation/
│   │   └── world.py
│   └── main.py
├── frontend/
│   └── index.html
├── experiments/
│   ├── neurodrive_test.py
│   ├── neurodrive_controller.py
│   ├── neurodrive_nav.py
│   └── neurodrive_obstacle.py
├── .gitignore
└── README.md
```

## Installation

### Prerequisites

- Python 3.12 or a compatible newer version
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

### 2. Clone NeuroDrive

```bash
cd ~
git clone https://github.com/sahilc497/NeuroDrive.git neurodrive
```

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

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Backend health check |
| POST | /brain/steer | Neural steering request |
| POST | /brain/reset | Reset neural state |
| GET | /simulation/state | Current simulation state |
| POST | /simulation/step | Advance simulation |
| POST | /simulation/reset | Reset simulation |
| POST | /simulation/stop | Stop simulation |

## Development Roadmap

- [x] Phase 1: FlyBrain installation and cloud infrastructure
- [x] Phase 2: Biological steering and heading control
- [x] Phase 3: 2D destination navigation
- [x] Phase 4: Single-obstacle avoidance and virtual LiDAR
- [x] Phase 5: Interactive dashboard and REST API
- [ ] Phase 6: Multi-obstacle and randomized environments
- [ ] Phase 7: Improved vehicle dynamics and road navigation
- [ ] Phase 8: Reinforcement learning and neural optimization
- [ ] Phase 9: Controlled physical robotic vehicle prototype

## Research Objectives

- Investigate biological connectomes as navigation controllers.
- Evaluate biological neural responses to environmental stimuli.
- Compare connectome-based steering against conventional controllers.
- Investigate neural processing latency and computational efficiency.
- Explore trainable sensory and motor adapters.
- Assess whether biological connectivity provides measurable
  advantages over artificial neural architectures.

## Current Limitations

- Direction selection currently uses a rule-based policy.
- Forward speed is externally controlled.
- Vehicle physics are simplified.
- Obstacle avoidance has only been validated in limited scenarios.
- GPU acceleration and reinforcement learning are not implemented.
- Biological superiority over conventional navigation methods
  has not been established.

## Credits and Acknowledgements

NeuroDrive builds upon the following projects and research:

- FlyBrain: https://github.com/jppaquet/flybrain
- MaleCNS v1.0 connectome dataset by Janelia FlyEM and Google Research.
- Shiu et al., "A Drosophila computational brain model reveals
  sensorimotor processing", Nature, 2024.

The upstream FlyBrain engine and biological connectome data
retain their respective licenses and attribution requirements.

## Disclaimer

NeuroDrive is an experimental research project intended for
simulation and computational neuroscience exploration.

It is not a certified autonomous driving system and must not
be deployed on public roads or full-sized vehicles.

---

**Exploring autonomous navigation through biological intelligence.**
