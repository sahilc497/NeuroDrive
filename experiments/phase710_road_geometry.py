"""Plot the three reference roads (no FlyBrain calls)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.simulation.road import make_road


def main():
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), constrained_layout=True)
    for ax, name in zip(axes, ("straight", "curve", "s_curve")):
        road = make_road(name)
        left, right = road.boundaries()
        polygon = left + right[::-1]
        ax.fill(*zip(*polygon), color="#dce3e9", label="Lane")
        ax.plot(*zip(*left), color="#344054", lw=1.7)
        ax.plot(*zip(*right), color="#344054", lw=1.7)
        ax.plot(*zip(*road.points), "--", color="#007f99", lw=1.5,
                label="Centerline")
        ax.scatter(*road.points[0], color="green", label="Start", zorder=4)
        ax.scatter(*road.points[-1], color="red", label="Goal", zorder=4)
        ax.set_title(name.replace("_", " ").title()
                     + f" | Length {road.length:.2f}")
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xlabel("x (units)")
        ax.set_ylabel("y (units)")
        ax.grid(alpha=0.2)
        print(f"{name}: length={road.length:.3f}, width={road.lane_width:.2f}")
    axes[0].legend(loc="best")
    fig.suptitle("NeuroDrive — Road Geometry")
    output = Path(__file__).resolve().parents[1] / "results" / "phase710_road_geometry.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"Road geometry saved: {output}")


if __name__ == "__main__":
    main()
