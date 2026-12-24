import math
import time
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from flyenv import FlyBrain

brain = FlyBrain()
brain.reset(seed=42)

left_neurons = brain.group("^LAL018$", side="L")
right_neurons = brain.group("^LAL018$", side="R")

# Virtual environment
x, y = 0.0, 0.0
heading = 0.0
goal_x, goal_y = 4.0, 4.0

dt = 0.3
speed = 0.8
max_turn_rate = 60.0

trajectory = [(x, y)]

for step in range(100):

    dx = goal_x - x
    dy = goal_y - y
    distance = math.hypot(dx, dy)

    if distance < 0.25:
        print("Destination reached!")
        break

    target = math.degrees(math.atan2(dy, dx))
    error = (target - heading + 180) % 360 - 180

    # Sensory encoding
    rate = min(150, max(75, abs(error) * 2))

    if abs(error) < 3:
        stimulus = {left_neurons: 0, right_neurons: 0}
    elif error > 0:
        stimulus = {right_neurons: rate}
    else:
        stimulus = {left_neurons: rate}

    # Biological neural simulation
    start = time.perf_counter()

    activity = brain.step(stimulus, ms=300)

    # Motor decoder
    left = float(activity["turnL"])
    right = float(activity["turnR"])

    steering = max(-1, min(1, (right - left) / 50))

    # Vehicle physics
    heading = (heading + steering * max_turn_rate * dt) % 360

    angle = math.radians(heading)

    velocity = min(speed, distance / dt)

    x += velocity * math.cos(angle) * dt
    y += velocity * math.sin(angle) * dt

    trajectory.append((x, y))

    latency = time.perf_counter() - start

    print(
        f"Step {step + 1:03d} | "
        f"Position ({x:.2f}, {y:.2f}) | "
        f"Distance {distance:.2f} | "
        f"Steering {steering:+.3f} | "
        f"Latency {latency:.3f}s"
    )

# Visualize trajectory
xs, ys = zip(*trajectory)

plt.figure(figsize=(8, 8))

plt.plot(xs, ys, color="blue", label="Vehicle trajectory")

plt.scatter(0, 0, color="green", s=100, label="Start")
plt.scatter(goal_x, goal_y, color="red", s=150, label="Goal")
plt.scatter(x, y, color="orange", s=100, label="Final position")

plt.title("NeuroDrive — Biological Neural Navigation")
plt.xlabel("X position")
plt.ylabel("Y position")
plt.axis("equal")
plt.gca().invert_yaxis()
plt.grid()
plt.legend()

plt.savefig("neurodrive_trajectory.png", dpi=150)

print(f"Final distance: {math.hypot(goal_x-x, goal_y-y):.3f}")
print("Trajectory saved.")