from flyenv import FlyBrain
import time

brain = FlyBrain()

for side in ("L", "R"):
    brain.reset(seed=42)

    neurons = brain.group("^LAL018$", side=side)

    start = time.perf_counter()
    activity = brain.step({neurons: 150}, ms=300)
    elapsed = time.perf_counter() - start

    left = float(activity["turnL"])
    right = float(activity["turnR"])

    print(f"\nStimulated side: {side}")
    print(f"Left turn activity: {left:.2f} Hz")
    print(f"Right turn activity: {right:.2f} Hz")
    print(f"Active neurons: {brain.n_active}")
    print(f"Processing time: {elapsed:.3f} seconds")