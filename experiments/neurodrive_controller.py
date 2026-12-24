from flyenv import FlyBrain
import time

brain = FlyBrain()
brain.reset(seed=42)

heading = 0.0
target_heading = 90.0

step_ms = 300
max_turn_rate = 60.0


def angle_error(target, current):
    return (target - current + 180) % 360 - 180


def sensory_encoder(error):
    side = "R" if error > 0 else "L"

    population = brain.group("^LAL018$", side=side)

    rate = min(150, max(75, abs(error) * 2))

    return {population: rate}


def motor_decoder(activity):
    left = float(activity["turnL"])
    right = float(activity["turnR"])

    steering = (right - left) / 50.0

    return max(-1.0, min(1.0, steering))


for step in range(30):

    error = angle_error(target_heading, heading)

    if abs(error) <= 5:
        print("\nTarget heading reached!")
        break

    start = time.perf_counter()

    stimulus = sensory_encoder(error)
    activity = brain.step(stimulus, ms=step_ms)

    steering = motor_decoder(activity)

    heading = (
        heading + steering * max_turn_rate * step_ms / 1000
    ) % 360

    latency = time.perf_counter() - start

    print(
        f"Step: {step + 1:02d} | "
        f"Heading: {heading:6.2f}° | "
        f"Steering: {steering:+.3f} | "
        f"Latency: {latency:.3f}s"
    )

print(f"\nFinal heading: {heading:.2f}°")
print(f"Target heading: {target_heading:.2f}°")
print(f"Final error: {angle_error(target_heading, heading):.2f}°")