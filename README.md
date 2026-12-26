# NeuroDrive

### Biological Intelligence for Autonomous Vehicle Navigation

![Status](https://img.shields.io/badge/Status-Experimental-orange)
![Version](https://img.shields.io/badge/Version-0.6.0--alpha-blue)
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

Version 0.6 adds a guarded lane-following reinforcement learning
environment, a standalone Proximal Policy Optimization (PPO) steering
policy, supervised neural readout calibration, a bounded FlyBrain + PPO
residual controller, and a separate interactive research dashboard.
The frozen-controller final evaluation compares four steering methods on
12 reserved random-road seeds under clean and noisy heading measurements.

The v0.5 known-road, signalized intersection and moving cross-traffic
simulation remains available, as do the v0.4 open-space bicycle and legacy
navigation modes. Reinforcement learning in this release is confined to
steering on known roads; it does not control perception, route planning,
traffic admission, vehicle speed or the independent movement guard.

The following observed results use the specified simulation configurations:

| Benchmark | Successful Runs |
|---|---:|
| Static bicycle navigation | 4/4 |
| Dynamic bicycle navigation | 11/11 |
| Guarded lane following | 7/7 |
| Paired lane benchmark (FlyBrain / proportional) | 6/6 each |
| Signalized intersections | 3/3 |
| Cross-traffic intersections | 4/4 |
| RL environment validation (proportional) | 12/12 |
| PPO validation (PPO / proportional) | 12/12 each |
| Motor decoder development (four controllers) | 24/24 |
| Residual PPO development (four controllers) | 24/24 |
| Paired heading-noise stress development | 32/32 |
| Final reserved holdout (four controllers, two conditions) | **96/96** |

In the final holdout, all four controllers reached and stopped at the
destination in every episode. Proportional steering had the lowest mean
centerline tracking RMSE under both conditions, and original FlyBrain had
lower mean RMSE than standalone PPO. The learned residual produced almost
no clean-road improvement over FlyBrain and increased noisy-road RMSE.
A previously promising development stress result did not generalize.
FlyBrain inference also remains substantially slower than the conventional
and learned artificial steering policies. These finite, simulation-only
results establish neither biological superiority nor physical safety.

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
    A[Known Simulated Environment] --> B[Navigation Mode]
    B --> P[Open-space A-Star or Legacy Policy]
    B --> R[Road Centerline and Lookahead]
    P --> T[Desired Heading and Heading Error]
    R --> T
    T --> C[Sensory Spike Encoder]
    C --> D[FlyBrain Connectome]
    D --> E[Neural Activity Readout]
    E --> F[Motor Decoder]
    T --> Q[Proportional Steering Baseline - Road Mode]
    F --> G[Vehicle Motion and Independent Guards]
    Q --> G
    T --> S[Conventional Speed and Braking]
    A --> J[Signal Schedule and Known Traffic Forecast]
    J --> S
    S --> G
    A --> G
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
- Road geometry with straight, curved and S-shaped centerlines, station
  sampling, signed lateral offset, lane boundaries, and finite end caps.
- FlyBrain lane following with conservative full rectangular body checks.
- Selectable classical proportional steering baseline under the same
  lane-navigation configuration.
- Deterministic signal timing, green-entry windows, stop-line bounds,
  crossing completion and traffic-aware admission.
- Known-trajectory moving cross-traffic, with rectangular agents
  conservatively enclosed in disks for ego collision checks.
- Road and intersection dashboard modes with signal countdown, live agent
  positions, forecast status, wait time, tracking error and clearance bounds.
- Automated vehicle, geometry, lane, signal and traffic unit tests.
- REST API using FastAPI.
- Automated navigation benchmarks and CSV result reports.
- Gymnasium-compatible, reproducibly seeded steering-only RL environment.
- Standalone PPO using 15 normalized observation features.
- Supervised calibration of the firing-rate motor decoder (experimental).
- Bounded PPO residual corrections with original FlyBrain held fixed.
- Paired clean/noisy development and reserved holdout evaluations.
- Dedicated research dashboard with four controller modes, road presets,
  heading-measurement noise, neural firing rates and residual telemetry.

## How It Works

1. The simulator provides the environment geometry and virtual LiDAR readings.
2. Conventional navigation software selects a desired direction. In bicycle
   mode, A* plans waypoints around known obstacle regions; the controller
   tracks these waypoints. Road mode instead projects the rear axle onto
   a known centerline and targets a point ahead. Virtual LiDAR is visualized
   but is not the primary input to either planner.
3. The sensory encoder converts the heading error into neural stimulation.
4. FlyBrain propagates activity through biological synaptic connections.
5. Downstream neural firing rates are decoded into steering commands.
6. The conventional longitudinal controller selects acceleration or braking.
   In bicycle mode, the neural steering output sets the bounded wheel angle,
   and the kinematic model predicts the next movement.
7. Independent software checks the configured swept rectangular vehicle
   body against obstacles or lane boundaries, including stop lines and
   cross-traffic in intersection scenarios. The signal and traffic admission
   policy uses the known schedule and predefined trajectories to hold entry.
   The controller can attempt braking if the proposed motion fails the guard;
   an uncertified movement is not committed.
8. The virtual vehicle advances and returns updated state and telemetry
   to the dashboard.

In FlyBrain mode the steering response is derived from simulated neural
activity; the proportional baseline can be selected for road experiments.
The v0.6 research mode additionally supports standalone PPO or original
FlyBrain with a bounded PPO correction. Route planning, speed selection,
signal and traffic admission, obstacle prediction and movement checks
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

### Vehicle Physics Validation Summary

| Evaluation | Observed Result |
|---|---:|
| Vehicle and geometry unit tests | 14/14 |
| Neural bicycle heading experiments | 3/3 |
| Static bicycle navigation | 4/4 |
| Dynamic bicycle navigation | 11/11 |

All results refer to the specified simulation configurations and CPU
development runs. Additional independent scenarios and repeated trials
are still required.

## Road and Intersection Navigation (v0.5)

### Road Geometry and Lane Following

The road abstraction represents a sampled centerline with a lane width,
arc-length station, signed projection and finite end caps. The geometry
demo includes a straight road (length 8.00), a quarter-circle curve
(6.28), and an S-curve (8.77), in simulation units. All 10 road geometry
unit tests passed in the reported Studio run.

![Road geometry](results/phase710_road_geometry.png)

A lookahead target on the known centerline generates the heading error.
FlyBrain supplies bounded steering; conventional software controls speed
and braking. The initial lane experiment used sampled rear-axle tracking
and reached and stopped in all five scenarios, with no sampled lane
departures. Full-body containment was evaluated separately in the
subsequent guarded experiment.

![Lane-following trajectories and lateral tracking errors](results/phase711_lane_navigation.png)

### Full-Body Guarded Lane Navigation

The lane guard accounts for the rectangular footprint, lane boundaries
and finite end caps. It checks modeled swept movement conservatively.
Positive bounds describe accepted simulated motion, not measured
real-world clearance. The guard can reject a trial, attempt braking or
halt the simulation if no motion can be certified.

| Scenario | Lane Width | Initial Offset | RMSE | Minimum Body Bound | Steps |
|---|---:|---:|---:|---:|---:|
| Straight center | 1.20 | 0.00 | 0.0000 | 0.13944 | 71 |
| Curve center | 1.20 | 0.00 | 0.0249 | 0.13518 | 55 |
| S-curve center | 1.20 | 0.00 | 0.0191 | 0.13910 | 78 |
| Straight left offset | 1.20 | -0.25 | 0.0750 | 0.13903 | 72 |
| Straight right offset | 1.20 | +0.25 | 0.0766 | 0.13914 | 72 |
| Narrow curve offset | 1.00 | -0.20 | 0.0702 | 0.09486 | 56 |
| Narrow S-curve offset | 0.90 | +0.15 | 0.0472 | 0.10397 | 78 |

- Completed and stopped: **7/7 (100%)**.
- Sampled rear-axle lane departures: **0**.
- Guard braking, rejected trials and guard stops: **0**.
- Minimum reported accepted body-clearance lower bound: **0.09486 units**.
- Final goal distance ranged from 0.0872 to 0.1143 units.

![Full-body guarded lane following](results/phase712_guarded_lane_navigation.png)

Raw results: [guarded lane benchmark](results/phase712_guarded_lane_navigation.csv).

### Paired FlyBrain vs. Proportional Steering Benchmark

Both steering adapters were evaluated on six paired lane configurations
including initial heading and lateral offsets, left and right curves,
different lane widths and cruise speeds. The road, lookahead policy,
vehicle model and independent movement guard were shared. The proportional
controller uses a 4-degree deadband and a clipped heading-error gain.

| Metric | FlyBrain | Proportional |
|---|---:|---:|
| Reached and stopped | 6/6 | 6/6 |
| Observed success rate | 100% | 100% |
| Mean RMSE of completed runs (units) | 0.06503 | 0.05975 |
| Minimum accepted body-clearance bound (units) | 0.04812 | 0.05530 |
| Guard stops | 0 | 0 |
| Guard braking steps | 0 | 0 |
| Mean steering-call latency (ms) | 304.141858 | 0.001120 |
| Total episode wall time (s) | 105.459 | 2.722 |

![Paired steering trajectories](results/phase713_controller_comparison.png)

![Controller comparison metrics](results/phase713_controller_metrics.png)

FlyBrain had the lower RMSE in two of six scenarios; proportional steering
had lower RMSE in the other four. The proportional controller's mean RMSE
was about 8.1% lower, and its combined episode wall time was about 38.7
times smaller. This is a small paired development study, not a statistical
demonstration of generalization or biological advantage. CPU steering-call
latency remains a major constraint for FlyBrain.

Raw results: [comparison](results/phase713_controller_comparison.csv) and
[summary](results/phase713_summary.csv).

### Signalized Intersection Prototype

The deterministic traffic-light cycle has red, green and amber phases.
Entry requires sufficient remaining green time; the conventional
longitudinal policy approaches and holds before the stop line when entry
is prohibited. Once admitted, the modeled vehicle continues through the
intersection. An independent stop-line movement check operates on top of
the lane guard. This experiment has no cross-traffic agents.

| Scenario | Entry Phase | Entry Time (s) | Exit Time (s) | Stopped Wait (s) | Result |
|---|---|---:|---:|---:|---|
| Red wait | Green | 15.9 | 21.0 | 4.2 | Reached and stopped |
| Green pass | Green | 10.8 | 15.9 | 0.0 | Reached and stopped |
| Late green | Green | 25.2 | 30.3 | 13.5 | Reached and stopped |

All three scenarios completed at zero speed, entered on green and exited
the intersection. No prohibited entries, sampled lane departures or guard
stops were recorded. Minimum accepted body-clearance lower bound was
0.13914 units in each case, and the minimum held stop-line clearance
bound in the two waiting scenarios was 0.1362 units.

![Signalized intersection benchmark](results/phase715_signal_intersection.png)

Raw results: [signal benchmark](results/phase715_signal_intersection.csv).

### Cross-Traffic Intersections

Cross-traffic agents follow known vertical tracks with predefined speeds
and start times, remaining parked at track endpoints. The admission policy
checks the known traffic occupancy over an 8.4-second forecast window.
A green light alone is insufficient when predicted traffic occupancy
conflicts with entry. Agents have rectangular visual footprints; the
ego-only movement guard checks their conservative enclosing disks,
accounting for relative motion through each accepted simulation tick.
Agent-to-agent collision management and perception are not modeled.

| Scenario | Traffic Agents | Total Stopped Wait (s) | Traffic-Only Wait (s) | Minimum Traffic Clearance Bound | Result |
|---|---:|---:|---:|---:|---|
| Clear before arrival | 1 | 0.0 | 0.0 | 2.30284 | Reached and stopped |
| Cross during green | 1 | 3.6 | 3.6 | 0.49765 | Reached and stopped |
| Two crossings | 2 | 30.0 | 6.3 | 0.20393 | Reached and stopped |
| Red with cross traffic | 1 | 4.2 | 0.0 | 1.63479 | Reached and stopped |

- Completed and stopped: **4/4 (100%)**.
- All four runs entered during green and successfully exited.
- Prohibited entries, sampled lane departures, rejected traffic trials,
  rejected signal trials, guard braking and guard stops: **0**.
- Minimum reported accepted ego-to-traffic clearance lower bound:
  **0.20393 units**.
- Minimum accepted lane-body clearance bound: **0.13914 units**.

Traffic-only stopped wait is the subset of total stopped wait during
which the base signal would otherwise permit admission. The two-crossing
scenario waited longer because its traffic occupancy restriction and
the subsequent signal cycle constrained entry. Forecast-block steps
are not equivalent to stopped wait steps.

![Cross-traffic intersection benchmark](results/phase715b_traffic_intersection.png)

Raw results: [traffic benchmark](results/phase715b_traffic_intersection.csv).

### Interactive Road and Intersection Dashboard

Road navigation supports FlyBrain or proportional steering with
configurable lane width and initial offset on the basic roads. Benchmark
and intersection presets retain their fixed parameters. The intersection
adapter exposes phase countdown, stop/exit lines, agent positions,
entry/exit state, wait time and accepted clearance bounds without
changing the tested signal or traffic controller.

The Phase 7.15D integration was checked using mock-controller unit tests
(8 new tests), local API requests, and Canvas rendering. Live end-to-end
FlyBrain browser validation of this intersection dashboard is not
documented in the above benchmark results.

## Reinforcement Learning and Neural Steering (v0.6)

### Reinforcement Learning Environment

Phase 8 introduces a Gymnasium-compatible lane-following task. A normalized
continuous steering action in [-1, 1] drives the existing guarded kinematic
bicycle through the same lookahead, speed and arrival logic used by the
Phase 7 lane controller. There are 15 normalized observation features:
lateral offset, lookahead and tangent heading errors, two upcoming tangent
changes, speed, wheel angle, remaining station and goal distance, lane
width, cruise speed, previous steering action, braking state, remaining
attempt budget and body clearance. A conventional speed planner and
independent full-body lane guard are retained.

The reward includes route progress, tracking error, time, steering-command
changes, guard rejections/braking and terminal outcomes. A successful
episode requires reaching and stopping at the goal. An episode can also
terminate unsuccessfully or truncate at the attempt limit (180 steps).
Observations use known simulated geometry, not real sensors.

| Phase 8.1 environment validation | Successful |
|---|---:|
| Fixed benchmark roads | 6/6 |
| Seeded randomized development roads | 6/6 |

All 12 proportional-baseline runs completed without sampled lane departures
or guard stops.

[Environment results](results/phase81_rl_environment.csv) ·
[Trajectories](results/phase81_rl_environment.png)

### Standalone PPO (Phases 8.3–8.4)

A CPU-trained Stable-Baselines3 PPO policy maps the 15 observations to a
single normalized steering command. The reference training run uses
training seed 7 and 20,480 environment steps, a two-layer 64-unit policy
and value network, learning rate 0.0003, gamma 0.99 and GAE lambda 0.95.
The evaluation uses deterministic policy inference.

Training draws road seeds in [100000, 999999]. Separate validation roads
use 20000–20011; those results are development evidence, not the final
holdout.

| Controller | Validation success | Mean tracking RMSE | Mean action-selection latency |
|---|---:|---:|---:|
| PPO | 12/12 | 0.05235 | 0.465527 ms |
| Proportional | 12/12 | 0.04590 | 0.005663 ms |

Both controllers completed every validation run; proportional steering
had lower mean tracking error. The training curve is not evaluation data.

[Training curve](results/phase83_ppo_seed7/training_curve.png) ·
[Validation summary](results/phase83_ppo_seed7/phase84_validation_summary.csv) ·
[Validation trajectories](results/phase83_ppo_seed7/phase84_validation.png)

### Neural Motor Decoder Calibration (Phase 8.5)

A supervised experiment fitted an alternative decoder from left and right
simulated firing rates to proportional teacher steering. It used 153
training and 78 held-out probe samples. The original decoder obtained
held-out steering RMSE 0.217940 versus 0.238846 for the calibrated decoder.

The closed-loop motor development benchmark used six new road seeds
(31000–31005):

| Controller | Success | Mean tracking RMSE |
|---|---:|---:|
| Proportional | 6/6 | 0.03438 |
| Original FlyBrain | 6/6 | 0.03463 |
| Calibrated FlyBrain | 6/6 | 0.03555 |
| Standalone PPO | 6/6 | 0.04203 |

The calibrated decoder did not improve imitation or mean tracking accuracy.
It remains a supervised ablation rather than the default neural readout.
No synaptic weights or connectome structure were trained or modified.

[Probe summary](results/phase85_motor/phase85a_probe_summary.csv) ·
[Motor comparison summary](results/phase85_motor/phase85b_motor_summary.csv) ·
[Motor comparison](results/phase85_motor/phase85b_motor_comparison.png)

### FlyBrain + Residual PPO (Phase 8.6)

The original FlyBrain adapter remains frozen. The residual policy receives
the 15 base observations, the original normalized neural steering command,
and two transformed firing-rate features. It learns only a bounded steering
correction, using actual FlyBrain inference during training. The reference
run uses seed 7 and 2,048 environment steps.

```mermaid
flowchart TD
    A[Known road and vehicle state] --> B[15 normalized steering observations]
    B --> C[Proportional baseline]
    B --> D[Standalone PPO]
    B --> E[Heading measurement]
    E --> F[Frozen FlyBrain]
    F --> G[Original motor decoder]
    F --> H[Left and right neural rates]
    G --> I[Bounded residual PPO]
    H --> I
    B --> I
    G --> J[Sum and clamp]
    I --> J
    C --> K[Select steering controller]
    D --> K
    G --> K
    J --> K
    K --> L[Independent lane guard and bicycle]
    M[Conventional speed planner] --> L
    L --> N[Vehicle state and research telemetry]
    N --> A
```

The implemented combined steering is:

`clip(original_steering + 0.20 * residual_policy_action, -1, 1)`

The learned motor decoder from Phase 8.5 is not used as the hybrid base.
A single original neural decision is reused for the hybrid input and
combined command; the residual policy runs deterministically in evaluation.

| Development controller (seeds 41000–41005) | Success | Mean tracking RMSE |
|---|---:|---:|
| Proportional | 6/6 | 0.03603 |
| Original FlyBrain | 6/6 | 0.03575 |
| FlyBrain + residual PPO | 6/6 | 0.03680 |
| Standalone PPO | 6/6 | 0.04988 |

The mean absolute applied residual was 0.022113; its maximum was 0.030373.
All 24 episodes succeeded, with no observed guard intervention or sampled
lane departure. The hybrid did not lower mean error relative to the
original neural controller on these development roads.

[Training curve](results/phase86_hybrid_seed7/training_curve.png) ·
[Residual development summary](results/phase86_hybrid_seed7/phase86_validation_summary.csv) ·
[Residual development trajectories](results/phase86_hybrid_seed7/phase86_validation.png)

### Development Robustness Benchmark (Phase 8.7)

Four challenging roads (narrow angled straight, tight left/right arcs and
a sharper fast S-curve) were run with all four controllers in clean and
noisy conditions: 32 episodes in total. The lookahead heading measurement
was perturbed by zero-mean Gaussian noise with nominal standard deviation
6 degrees, clipped to +/-12 degrees. Other state and road features remain
idealized, and the physical simulation and guard receive true geometry.

| Controller | Clean RMSE | Noisy RMSE | Paired change (noisy - clean) |
|---|---:|---:|---:|
| Proportional | 0.05598 | 0.05675 | +0.000775 |
| Standalone PPO | 0.06870 | 0.06753 | -0.001175 |
| Original FlyBrain | 0.06538 | 0.07153 | +0.006150 |
| FlyBrain + residual PPO | 0.06580 | 0.06713 | +0.001325 |

All 32 runs reached and stopped, with no observed guard intervention or
sampled lane departure. The hybrid had lower noisy RMSE and smaller
paired degradation than original FlyBrain in this small development
suite. This result motivated independent testing rather than a claim of
general robustness.

[Stress summary](results/phase87_robustness/phase87_robustness_summary.csv) ·
[Paired noise effects](results/phase87_robustness/phase87_paired_noise_effect.csv) ·
[Stress trajectories](results/phase87_robustness/phase87_robustness.png)

### Interactive Research Dashboard (Phase 8.8)

The research dashboard is a separate single-session FastAPI application,
`backend.research_app:app`, served by `frontend/research.html`. It does
not replace the earlier dashboard or API. It supports original FlyBrain,
proportional steering, standalone PPO and the FlyBrain + residual PPO
controller, random roads, fixed benchmarks, stress presets and optional
heading noise. It visualizes the accepted trajectory, full vehicle body,
tracking RMSE, goal distance, clearance, steering latency, firing rates,
applied residual, combined command and guard counters.

The hybrid mode was exercised in the running Studio dashboard. This is
an integration smoke check, not exhaustive end-to-end validation of all
interface modes.

### Final Reserved Holdout (Phase 8.9)

**96/96 successful episodes (100% observed completion).**

The final evaluation used 12 reserved random-road seeds (90000–90011),
four controllers and two measurement conditions. All controllers used
the same road and initial configuration within each seed. The noisy
condition uses the same nominal 6-degree, +/-12-degree-clipped heading
measurement model with a separate seeded noise stream matched by
decision index. No additional training, model selection or retuning was
performed for this evaluation.

The holdout includes four straight roads, four arcs and four S-curves,
generated from the existing road distribution. There are 12 distinct
roads, not 96 independent road samples.

| Controller | Clean success | Noisy success | Clean RMSE | Noisy RMSE | Clean latency (ms) | Noisy latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Proportional | 12/12 | 12/12 | **0.02871** | **0.03009** | **0.004245** | **0.004971** |
| Standalone PPO | 12/12 | 12/12 | 0.04457 | 0.04513 | 0.306683 | 0.341639 |
| Original FlyBrain | 12/12 | 12/12 | 0.03124 | 0.03648 | 326.804988 | 350.506939 |
| FlyBrain + residual PPO | 12/12 | 12/12 | 0.03122 | 0.03918 | 327.759331 | 347.945591 |

RMSE is the mean of per-episode centerline tracking RMSE in simulation
units; completion and all-episode means coincide here because every run
completed. Latencies are mean action-selection times, not sensor-to-actuator
or complete control-loop deadlines.

| Final paired noise effect | Mean RMSE change | Roads with higher noisy RMSE |
|---|---:|---:|
| Proportional | +0.001383 | 7/12 |
| Standalone PPO | +0.000567 | 8/12 |
| Original FlyBrain | +0.005233 | 11/12 |
| FlyBrain + residual PPO | +0.007958 | 11/12 |

Across all 96 episodes, the minimum reported accepted full-body clearance
lower bound was 0.12551 simulation units. There were zero guard stops,
guard rejections, guard braking steps and sampled lane departures. These
are observations about the modeled plant and guard only.

**Interpretation:**

- Proportional steering has the best overall mean tracking accuracy and
  lowest action-selection latency in this benchmark.
- Original FlyBrain has lower average RMSE than standalone PPO in clean
  and noisy conditions.
- The hybrid's clean paired RMSE change relative to FlyBrain is -0.000025
  (six roads improved, six worsened); this is practically negligible in
  this sample.
- The hybrid's noisy mean RMSE is 0.002700 higher than original FlyBrain's
  (approximately 7.4% higher; three roads improved, nine worsened).
  The small development robustness advantage did not transfer to the
  final holdout. The learned residual is an experimental alternative,
  not a demonstrated improvement.
- Neural controllers require approximately 327–351 ms per action on the
  reported CPU, already exceeding the simulated 300 ms integration tick
  on average. Real-time deployment has not been established; the
  controller must not be used to drive a physical vehicle on these results.
- The test covers 12 road seeds, one model-training seed per learned
  policy and one heading-noise configuration. It is not a multi-seed
  training study, broad out-of-distribution evaluation or statistical
  demonstration of superiority. FlyBrain's neural randomness is not
  assumed to be fully deterministic between runs.

The benchmark retains unsuccessful episodes and logs checkpoint/code
SHA-256 fingerprints, package versions, seed partition, measurement
condition and completion status in its protocol manifest. The final test
seeds must not be used to choose the next model or hyperparameters; future
iterations require new independent test seeds.

![Reserved holdout — clean heading trajectories](results/phase89_final_holdout/phase89_clean.png)

![Reserved holdout — noisy heading trajectories](results/phase89_final_holdout/phase89_noisy.png)

**Reproducibility artifacts:**
[Episode-level CSV](results/phase89_final_holdout/phase89_holdout.csv) ·
[Summary CSV](results/phase89_final_holdout/phase89_holdout_summary.csv) ·
[Paired noise effects](results/phase89_final_holdout/phase89_paired_noise_effect.csv) ·
[Paired controller effects](results/phase89_final_holdout/phase89_paired_controller_effect.csv) ·
[Protocol and checkpoint fingerprints](results/phase89_final_holdout/phase89_protocol.json)

## Technology Stack

### Backend

- Python 3.12
- FastAPI
- Uvicorn
- NumPy
- PyArrow
- FlyBrain
- Gymnasium
- PyTorch (CPU)
- Stable-Baselines3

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
- Parametric road centerlines and guarded lane tracking
- Deterministic signal and cross-traffic occupancy modeling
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
│   │   ├── bicycle_world.py
│   │   ├── road.py
│   │   ├── lane_controller.py
│   │   ├── lane_guard.py
│   │   ├── lane_benchmark.py
│   │   ├── road_dashboard.py
│   │   ├── signal_world.py
│   │   ├── traffic_world.py
│   │   └── intersection_dashboard.py
│   ├── rl/
│   │   ├── lane_task.py
│   │   ├── lane_env.py
│   │   ├── ppo_protocol.py
│   │   ├── neural_decoder.py
│   │   ├── neural_probes.py
│   │   ├── motor_benchmark.py
│   │   ├── residual_control.py
│   │   ├── residual_env.py
│   │   ├── stress_suite.py
│   │   └── research_session.py
│   ├── research_app.py
│   └── main.py
├── frontend/
│   ├── index.html
│   └── research.html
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
│   ├── phase79_dynamic_bicycle.py
│   ├── phase710_road_geometry.py
│   ├── phase711_lane_navigation.py
│   ├── phase712_guarded_lane_navigation.py
│   ├── phase713_controller_comparison.py
│   ├── phase715_signal_intersection.py
│   ├── phase715b_traffic_intersection.py
│   ├── phase81_rl_environment.py
│   ├── phase83_train_ppo.py
│   ├── phase84_evaluate_ppo.py
│   ├── phase85a_motor_calibration.py
│   ├── phase85b_motor_comparison.py
│   ├── phase86_train_residual.py
│   ├── phase86_evaluate_residual.py
│   ├── phase87_robustness.py
│   └── phase89_final_holdout.py
├── tests/
│   ├── test_vehicle.py
│   ├── test_geometry.py
│   ├── test_road.py
│   ├── test_lane_controller.py
│   ├── test_lane_guard.py
│   ├── test_lane_benchmark.py
│   ├── test_road_dashboard.py
│   ├── test_signal_world.py
│   ├── test_traffic_world.py
│   ├── test_intersection_dashboard.py
│   ├── test_rl_lane_task.py
│   ├── test_ppo_protocol.py
│   ├── test_neural_decoder.py
│   ├── test_motor_benchmark.py
│   ├── test_residual_control.py
│   ├── test_stress_suite.py
│   ├── test_research_dashboard.py
│   └── test_final_holdout.py
├── results/
│   ├── phase72_vehicle_demo.csv
│   ├── phase73_neural_vehicle.csv
│   ├── phase74_bicycle_navigation.csv
│   ├── phase79_baseline_margin035.csv
│   ├── phase79_dynamic_bicycle.csv
│   ├── phase711_lane_navigation.csv
│   ├── phase712_guarded_lane_navigation.csv
│   ├── phase713_controller_comparison.csv
│   ├── phase713_summary.csv
│   ├── phase715_signal_intersection.csv
│   ├── phase715b_traffic_intersection.csv
│   ├── phase81_rl_environment.csv
│   ├── phase83_ppo_seed7/         # Standalone PPO run and validation
│   ├── phase85_motor/             # Decoder calibration and comparison
│   ├── phase86_hybrid_seed7/      # Residual PPO run and development results
│   ├── phase87_robustness/        # Development stress results
│   ├── phase89_final_holdout/     # Reserved holdout and protocol
│   └── ...                        # Benchmark plots, traces and earlier CSVs
├── requirements-rl.txt
├── requirements-ppo.txt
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

If the v0.6 work has not yet been merged into the default branch, use its
development branch:

```bash
cd ~/neurodrive
git switch phase8-reinforcement-learning
```

After merging, use the default branch or the corresponding release tag.

### 3. Install additional dependencies

```bash
cd ~/flybrain

.venv/bin/python -m pip install fastapi "uvicorn[standard]" python-dotenv matplotlib
```

For the Phase 8 research environment and CPU PPO policies:

```bash
cd ~/flybrain
.venv/bin/python -m pip install -r "$HOME/neurodrive/requirements-rl.txt"
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r "$HOME/neurodrive/requirements-ppo.txt"
```

For exact model reproduction, retain the versions recorded in each
training configuration and the final protocol manifest. Only load
checkpoints from a trusted source.

### 4. Launch NeuroDrive (legacy, bicycle and road/intersection modes)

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

Choose the legacy, bicycle or road navigation motion model, select an
environment, press **Load map**, and then **Start**. Use the seed field
when selecting a random environment. In road mode, choose a basic road
or a benchmark/intersection preset and select the steering controller
(FlyBrain or proportional). For intersection navigation, try
**Traffic · Two crossings** and observe the signal countdown and
traffic-aware admission status.

In bicycle mode, the dashed line represents the planned route and the
solid trajectory represents the actual vehicle motion.

### 5. Launch the v0.6 RL research dashboard

Stop the previous server first to avoid loading another FlyBrain instance
and to free port 8766. The research application uses one worker and a
private loopback address:

```bash
cd ~/flybrain

PYTHONPATH="$HOME/neurodrive" .venv/bin/python -m uvicorn \
  backend.research_app:app --host 127.0.0.1 --port 8766 --workers 1
```

Open http://localhost:8766 using the existing private SSH forwarding.
Select a controller, scenario and optional noise setting; click **Load
scenario**, then **Run**. The two learned controllers require the
following trusted, project-generated checkpoints:

- `results/phase83_ppo_seed7/ppo_final.zip`
- `results/phase86_hybrid_seed7/hybrid_final.zip`
- `results/phase86_hybrid_seed7/configuration.json`

If a checkpoint has not been distributed with the repository, preserve
the original benchmark artifacts and train your own policy as described
below. A newly trained checkpoint is not necessarily identical to the
reported benchmark checkpoint. Proportional and original FlyBrain do not
require PPO checkpoints. The research dashboard excludes the reserved
final seeds from its road selector.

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
`legacy` (default), `bicycle`, or `road`. Road mode also accepts
`controller` (`flybrain` or `proportional`), with lane width and
initial offset configurable for the basic roads. See the interactive API
documentation for the current request schema.

Example: select the dynamic environment in bicycle mode:

```bash
curl -X POST http://127.0.0.1:8766/simulation/scenario \
-H "Content-Type: application/json" \
-d '{"scenario":"dynamic","seed":42,"motion_model":"bicycle"}'
```

Example: load an intersection with two cross-traffic vehicles:

```bash
curl -X POST http://127.0.0.1:8766/simulation/scenario \
-H "Content-Type: application/json" \
-d '{"scenario":"road_traffic_two_crossings","motion_model":"road","controller":"flybrain"}'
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

### Research dashboard API (separate server)

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Research dashboard |
| GET | /api/options | Available controllers and road scenarios |
| GET | /api/state | Current simulation and research telemetry |
| POST | /api/reset | Reset to selected controller and scenario, seed and noise setting |
| POST | /api/step | Advance one simulation decision |
| POST | /api/stop | Stop current episode |

## Running Tests

Run the unit-test suites from the NeuroDrive repository (the lane and intersection tests use injected test controllers):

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

### Phase 7: Road and Intersection Navigation

```bash
cd ~/flybrain

PYTHONPATH="$HOME/neurodrive" .venv/bin/python \
  ~/neurodrive/experiments/phase710_road_geometry.py

PYTHONPATH="$HOME/neurodrive" .venv/bin/python \
  ~/neurodrive/experiments/phase711_lane_navigation.py

PYTHONPATH="$HOME/neurodrive" .venv/bin/python \
  ~/neurodrive/experiments/phase712_guarded_lane_navigation.py

PYTHONPATH="$HOME/neurodrive" .venv/bin/python \
  ~/neurodrive/experiments/phase713_controller_comparison.py

PYTHONPATH="$HOME/neurodrive" .venv/bin/python \
  ~/neurodrive/experiments/phase715_signal_intersection.py

PYTHONPATH="$HOME/neurodrive" .venv/bin/python \
  ~/neurodrive/experiments/phase715b_traffic_intersection.py
```

### Phase 8: Reinforcement learning and neural optimization

First stop the research dashboard before running training or benchmarks.
The following reference training commands are for a fresh checkout **only
if the original model directories do not already exist**. They must not
overwrite the frozen reference checkpoints or the final test artifacts.

```bash
cd ~/flybrain
export PYTHONPATH="$HOME/neurodrive"

.venv/bin/python ~/neurodrive/experiments/phase81_rl_environment.py

.venv/bin/python ~/neurodrive/experiments/phase83_train_ppo.py \
  --seed 7 --timesteps 20480

.venv/bin/python ~/neurodrive/experiments/phase84_evaluate_ppo.py \
  --model "$HOME/neurodrive/results/phase83_ppo_seed7/ppo_final.zip" \
  --suite validation

.venv/bin/python ~/neurodrive/experiments/phase85a_motor_calibration.py
.venv/bin/python ~/neurodrive/experiments/phase85b_motor_comparison.py

.venv/bin/python ~/neurodrive/experiments/phase86_train_residual.py \
  --seed 7 --timesteps 2048

.venv/bin/python ~/neurodrive/experiments/phase86_evaluate_residual.py
.venv/bin/python ~/neurodrive/experiments/phase87_robustness.py
```

For the final evaluation, use the original frozen trusted checkpoints,
not newly tuned policies. Do not repeatedly evaluate the reserved seeds
for model selection. The script refuses to overwrite a nonempty output
directory.

```bash
cd ~/flybrain
PYTHONPATH="$HOME/neurodrive" .venv/bin/python \
  ~/neurodrive/experiments/phase89_final_holdout.py
```

The result directory is `results/phase89_final_holdout/`. Inspect
`phase89_protocol.json` for completion and fingerprints; the complete
benchmark has 96 episode rows in `phase89_holdout.csv`.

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
- [x] Phase 7 extension: Road and intersection navigation (v0.5 implementation)
  - [x] Road geometry, lane boundaries and centerline tracking
  - [x] Full-body guarded lane following
  - [x] Paired classical steering-controller benchmark
  - [x] Road navigation dashboard
  - [x] Signalized intersection experiments
  - [x] Moving cross-traffic experiments
  - [x] Intersection dashboard integration (mock-tested)
  - [ ] Live end-to-end intersection dashboard verification
- [x] Phase 8: Reinforcement learning and neural steering research (v0.6)
  - [x] 8.1–8.2: Seeded RL environment, reward, observation and action contracts
  - [x] 8.3: Standalone PPO training
  - [x] 8.4: Paired PPO validation against proportional steering
  - [x] 8.5: Supervised motor decoder calibration and closed-loop comparison
  - [x] 8.6: Bounded residual PPO on the frozen original FlyBrain controller
  - [x] 8.7: Paired development robustness benchmark
  - [x] 8.8: Separate research dashboard and hybrid smoke check
  - [x] 8.9: Final reserved four-controller holdout (96/96 episodes)
  - [ ] Future research: learnable sensory encoding, multiple training seeds,
    broader disturbances and neural inference latency optimization
- [ ] Future extensions: camera-based perception, independent scenario
  validation, uncertain traffic prediction and broader road layouts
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
  simplified obstacles. Road tracking uses exact known centerlines rather
  than camera-based lane detection or uncertain localization.
- Intersections model deterministic signals and predefined cross-traffic
  tracks, not sensor-derived motion forecasts, arbitrary turns, pedestrian
  behavior, traffic-to-traffic interactions or a general traffic network.
- The positive clearance bounds depend on the simulated geometry and
  modeled motion. Guard rejection halts simulated advancement and is not
  proof of safe physical stopping under real-world dynamics.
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
- CPU latency remains substantial for real-time control; the paired
  benchmark showed a large latency disadvantage for FlyBrain relative to
  proportional steering.
- PPO is implemented for lane steering only. Reward learning is not applied
  to biological synapses, sensory encoding, obstacle planning, signal
  admission, perception or longitudinal vehicle control.
- The final heading-noise suite perturbs only the lookahead heading
  measurement; other features remain idealized, including the geometry
  used by the guard. It is not a full sensor robustness or real-world test.
- Standalone PPO and the hybrid are evaluated from one training seed each.
  The hybrid's favorable stress result did not generalize to the final
  holdout. No statistical superiority is established.
- GPU acceleration and real-time neural inference remain unverified.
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
