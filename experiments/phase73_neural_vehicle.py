import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from backend.brain.adapter import BrainAdapter
from backend.simulation.vehicle import BicycleVehicle


def wrap(angle):
    return (angle + 180) % 360 - 180


brain = BrainAdapter()
vehicle = BicycleVehicle()

dt = 0.3
targets = [45, 90, -90]
results = []

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, target in zip(axes, targets):

    brain.reset()
    vehicle.reset()

    trajectory = [(0.0, 0.0)]
    status = "timeout"

    print(f"\n===== TARGET: {target} degrees =====")

    for step in range(1, 101):

        state = vehicle.state

        error = wrap(target - state.heading)

        neural = brain.steer(error)

        steering = max(
            -1.0,
            min(1.0, neural["steering"])
        )

        # Move slowly while turning.
        # Brake when inside the target heading tolerance.
        desired_speed = (
            0.0 if abs(error) < 4.0 else 0.28
        )

        speed_error = desired_speed - state.speed

        rate = (
            vehicle.config.acceleration
            if speed_error >= 0
            else vehicle.config.braking
        )

        throttle = max(
            -1.0,
            min(1.0, speed_error / (rate * dt))
        )

        state = vehicle.step(
            steering=steering,
            throttle=throttle,
            dt=dt
        )

        trajectory.append((state.x, state.y))

        final_error = abs(
            wrap(target - state.heading)
        )

        print(
            f"Step {step:03d} | "
            f"Heading {state.heading:.2f} | "
            f"Error {final_error:.2f} | "
            f"Speed {state.speed:.3f} | "
            f"Wheel angle {state.steering_deg:+.2f} | "
            f"Neural steering {steering:+.3f}"
        )

        if final_error < 4.0 and state.speed < 1e-6:
            status = "reached_and_stopped"
            break

    results.append({
        "target_heading": target,
        "final_heading": round(state.heading, 3),
        "heading_error": round(final_error, 3),
        "final_speed": round(state.speed, 6),
        "steps": step,
        "status": status
    })

    xs = [p[0] for p in trajectory]
    ys = [p[1] for p in trajectory]

    ax.plot(xs, ys, color="blue")
    ax.scatter(xs[0], ys[0], color="green", label="Start")
    ax.scatter(xs[-1], ys[-1], color="red", label="Final")
    ax.set_title(f"Target: {target}° | {status}")
    ax.set_aspect("equal", adjustable="datalim")
    ax.invert_yaxis()
    ax.grid(True)
    ax.legend()

output = Path.home() / "neurodrive/results"
output.mkdir(exist_ok=True, parents=True)

fig.suptitle("NeuroDrive — Neural Bicycle Model Steering")
plt.tight_layout()

plt.savefig(
    output / "phase73_neural_vehicle.png",
    dpi=150
)

plt.close()

with (output / "phase73_neural_vehicle.csv").open(
    "w", newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

print("\n===== SUMMARY =====")

for result in results:
    print(result)
