import math
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from flyenv import FlyBrain

brain = FlyBrain()
brain.reset(seed=42)

left = brain.group("^LAL018$", side="L")
right = brain.group("^LAL018$", side="R")

# World configuration
x, y, heading = 0.0, 0.0, 0.0
goal_x, goal_y = 4.0, 4.0

obstacles = [(2.0, 2.0, 0.65)]

sensor_angles = [-90, -60, -30, 0, 30, 60, 90]
sensor_range = 2.5
vehicle_radius = 0.15

dt = 0.3
trajectory = [(x, y)]
status = "TIMEOUT"


def wrap(angle):
    return (angle + 180) % 360 - 180


def raycast(px, py, angle):

    theta = math.radians(angle)
    ux, uy = math.cos(theta), math.sin(theta)

    nearest = sensor_range

    for ox, oy, radius in obstacles:

        # Include clearance around the vehicle
        radius += vehicle_radius + 0.15

        dx, dy = ox - px, oy - py

        projection = dx * ux + dy * uy
        perpendicular = dx * dx + dy * dy - projection**2

        if dx * dx + dy * dy <= radius**2:
            return 0.0

        if perpendicular <= radius**2:
            hit = projection - math.sqrt(
                max(0, radius**2 - perpendicular)
            )

            if 0 <= hit < nearest:
                nearest = hit

    return nearest


def safe_movement(x1, y1, x2, y2):

    vx, vy = x2 - x1, y2 - y1
    length_sq = vx * vx + vy * vy

    for ox, oy, radius in obstacles:

        t = 0 if length_sq == 0 else (
            (ox - x1) * vx + (oy - y1) * vy
        ) / length_sq

        t = max(0, min(1, t))

        cx = x1 + t * vx
        cy = y1 + t * vy

        if math.hypot(cx - ox, cy - oy) <= radius + vehicle_radius:
            return False

    return True


for step in range(120):

    distance = math.hypot(goal_x - x, goal_y - y)

    if distance < 0.25:
        status = "DESTINATION REACHED"
        break

    # Seven virtual LiDAR readings
    readings = [
        raycast(x, y, heading + a)
        for a in sensor_angles
    ]

    goal_bearing = math.degrees(
        math.atan2(goal_y - y, goal_x - x)
    )

    # Select a direction using sensor clearance
    candidates = []

    for offset, clearance in zip(sensor_angles, readings):

        if clearance >= min(1.3, distance):

            bearing = heading + offset

            cost = abs(wrap(goal_bearing - bearing))
            cost += 20 * (1 - clearance / sensor_range)

            candidates.append((cost, bearing))

    if not candidates:
        status = "STOPPED: NO CLEAR DIRECTION"
        break

    _, desired_heading = min(candidates)

    error = wrap(desired_heading - heading)

    # Sensory stimulation
    rate = min(150, max(60, abs(error) * 2.5))

    if abs(error) < 4:
        stimulus = {left: 0, right: 0}
    elif error > 0:
        stimulus = {right: rate}
    else:
        stimulus = {left: rate}

    activity = brain.step(stimulus, ms=300)

    # Biological motor decoding
    steering = (
        float(activity["turnR"])
        - float(activity["turnL"])
    ) / 50

    steering = max(-1, min(1, steering))

    heading = (heading + steering * 60 * dt) % 360

    # Slow down while turning or approaching the goal
    speed = min(0.65, distance)

    if abs(error) > 45:
        speed = 0.0

    angle = math.radians(heading)

    nx = x + speed * math.cos(angle) * dt
    ny = y + speed * math.sin(angle) * dt

    # Independent collision check
    if not safe_movement(x, y, nx, ny):
        status = "SAFETY STOP"
        break

    x, y = nx, ny

    trajectory.append((x, y))

    print(
        f"Step {step + 1:03d} | "
        f"Pos ({x:.2f}, {y:.2f}) | "
        f"Front sensor {readings[3]:.2f} | "
        f"Steering {steering:+.2f}"
    )

print(status)

print(
    "Final distance:",
    round(math.hypot(goal_x - x, goal_y - y), 3)
)

# Plot experiment
fig, ax = plt.subplots(figsize=(8, 8))

xs, ys = zip(*trajectory)

ax.plot(xs, ys, color="blue", label="Trajectory")

for ox, oy, radius in obstacles:
    obstacle = plt.Circle(
        (ox, oy),
        radius,
        color="red",
        alpha=0.4
    )
    ax.add_patch(obstacle)

ax.scatter(0, 0, color="green", label="Start")
ax.scatter(goal_x, goal_y, color="red", label="Goal")
ax.scatter(x, y, color="orange", label="Final position")

ax.set_title(f"NeuroDrive: {status}")
ax.set_aspect("equal")
ax.invert_yaxis()
ax.grid()
ax.legend()

plt.savefig("neurodrive_obstacle.png", dpi=150)