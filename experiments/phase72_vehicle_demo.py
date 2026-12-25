import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from backend.simulation.vehicle import BicycleVehicle


vehicle = BicycleVehicle()
dt = 0.3

records = [{
    "time": 0.0,
    "x": 0.0,
    "y": 0.0,
    "heading": 0.0,
    "speed": 0.0,
    "steering_deg": 0.0,
    "phase": "start"
}]

commands = [
    ("Accelerate", 0.0, 1.0, 8),
    ("Turning", 0.55, 0.0, 7),
    ("Straight", 0.0, 0.0, 5),
    ("Braking", 0.0, -1.0, 4)
]

time = 0.0

for phase, steering, throttle, steps in commands:

    print(f"\n--- {phase} ---")

    for _ in range(steps):

        state = vehicle.step(
            steering=steering,
            throttle=throttle,
            dt=dt
        )

        time += dt

        records.append({
            "time": round(time, 3),
            "x": state.x,
            "y": state.y,
            "heading": state.heading,
            "speed": state.speed,
            "steering_deg": state.steering_deg,
            "phase": phase
        })

        print(
            f"Time: {time:.1f}s | "
            f"Speed: {state.speed:.3f} | "
            f"Heading: {state.heading:.1f}°"
        )

output = Path.home() / "neurodrive/results"
output.mkdir(parents=True, exist_ok=True)

with (output / "phase72_vehicle_demo.csv").open(
    "w", newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=records[0].keys()
    )

    writer.writeheader()
    writer.writerows(records)

times = [r["time"] for r in records]
speeds = [r["speed"] for r in records]
headings = [r["heading"] for r in records]
steering = [r["steering_deg"] for r in records]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

colors = {
    "Accelerate": "green",
    "Turning": "orange",
    "Straight": "blue",
    "Braking": "red"
}

for phase, color in colors.items():

    indices = [
        i for i, r in enumerate(records)
        if r["phase"] == phase
    ]

    if indices:
        points = [
            records[indices[0] - 1]
        ] + [records[i] for i in indices]

        axes[0, 0].plot(
            [p["x"] for p in points],
            [p["y"] for p in points],
            color=color,
            linewidth=2,
            label=phase
        )

axes[0, 0].scatter(0, 0, color="green")
axes[0, 0].scatter(
    records[-1]["x"],
    records[-1]["y"],
    color="black"
)
axes[0, 0].set_title("Vehicle Trajectory")
axes[0, 0].axis("equal")
axes[0, 0].invert_yaxis()
axes[0, 0].legend()

axes[0, 1].plot(times, speeds, color="blue")
axes[0, 1].set_title("Vehicle Speed")
axes[0, 1].set_xlabel("Time (s)")
axes[0, 1].set_ylabel("Speed (units/s)")

axes[1, 0].plot(times, headings, color="purple")
axes[1, 0].set_title("Vehicle Heading")
axes[1, 0].set_xlabel("Time (s)")
axes[1, 0].set_ylabel("Heading (degrees)")

axes[1, 1].step(
    times, steering,
    where="pre",
    color="orange"
)
axes[1, 1].set_title("Steering Angle")
axes[1, 1].set_xlabel("Time (s)")
axes[1, 1].set_ylabel("Angle (degrees)")

for ax in axes.flat:
    ax.grid(True, alpha=0.3)

fig.suptitle(
    "NeuroDrive — Kinematic Bicycle Model",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    output / "phase72_vehicle_demo.png",
    dpi=150
)

plt.close()

print("\n===== FINAL STATE =====")
print(f"Position: ({state.x:.3f}, {state.y:.3f})")
print(f"Heading: {state.heading:.2f} degrees")
print(f"Final speed: {state.speed:.3f}")
print("Results saved successfully.")
