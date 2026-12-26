"""Check the real Gymnasium wrapper and run the classical steering baseline.

No model is trained yet. Fixed Phase 7 development cases and six seeded
random development cases are reported separately; neither is a held-out
RL evaluation set.
"""
import csv
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from gymnasium.utils.env_checker import check_env

from backend.rl.lane_env import NeuroDriveLaneEnv
from backend.rl.lane_task import OBSERVATION_NAMES
from backend.simulation.lane_benchmark import benchmark_cases, ProportionalSteering


def main():
    env = NeuroDriveLaneEnv()
    check_env(env, skip_render_check=True)
    print("Gymnasium environment check passed.", flush=True)
    print("Observation shape:", env.observation_space.shape,
          "Action shape:", env.action_space.shape, flush=True)
    print("Observation features:", ", ".join(OBSERVATION_NAMES), flush=True)
    baseline = ProportionalSteering()
    out = Path(__file__).resolve().parents[1] / "results"
    out.mkdir(exist_ok=True)
    cases = [("fixed", 0, c.name) for c in benchmark_cases()]
    cases += [("random_development", seed, "random") for seed in range(42,48)]
    fig, axes = plt.subplots(3,4,figsize=(17,12),constrained_layout=True)
    results=[]
    for ax,(group,seed,name) in zip(axes.flat,cases):
        obs, info=env.reset(seed=seed,options={"case":name})
        start=time.perf_counter()
        while True:
            command = baseline.steer(info["heading_error_deg"])["steering"]
            obs,reward,terminated,truncated,info=env.step(
                np.asarray([command],dtype=np.float32))
            assert env.observation_space.contains(obs)
            if terminated or truncated:
                break
        elapsed=time.perf_counter()-start
        sim=env.task.sim
        m=sim.metrics()
        # The steering-call timing in the task is only a trivial action
        # relay, not the measured wall-time cost of the entire environment.
        m.pop("mean_brain_call_ms",None)
        results.append({
            "group":group, "seed":seed, "scenario":info["scenario"],
            "controller":"proportional", "lane_width":info["lane_width"],
            "initial_heading_offset":info["initial_heading_offset"],
            "cruise_speed":info["cruise_speed"],
            **m,"terminated":int(terminated),"truncated":int(truncated),
            "episode_return":round(info["episode_return"],4),
            "wall_time_seconds":round(elapsed,4),
        })
        print(f"{group} | {seed} | {info['scenario']} | {info['status']} | "
              f"steps={info['steps']} | reward={info['episode_return']:.2f}",flush=True)
        left,right=sim.road.boundaries()
        ax.fill(*zip(*(left+right[::-1])),color="#e2e8f0")
        ax.plot(*zip(*left),color="#475569")
        ax.plot(*zip(*right),color="#475569")
        ax.plot(*zip(*sim.road.points), "--", color="#64748b",lw=1)
        ax.plot([r["x"] for r in sim.history],[r["y"] for r in sim.history],
                color="#00879a",lw=2)
        ax.scatter([sim.history[0]["x"],sim.history[-1]["x"]],
                   [sim.history[0]["y"],sim.history[-1]["y"]],
                   c=["green","#f59e0b"],s=24)
        ax.scatter(sim.goal.x,sim.goal.y,marker="x",c="red",s=35)
        ax.set_title(f"{name if group=='fixed' else info['scenario']+' '+str(seed)}\n"
                     f"{info['status']} | return {info['episode_return']:.1f}")
        ax.set_aspect("equal",adjustable="datalim")
        ax.invert_yaxis()
        ax.grid(alpha=.2)
    env.close()
    fig.suptitle("NeuroDrive — RL environment validation (proportional baseline)")
    fig.savefig(out/"phase81_rl_environment.png",dpi=135)
    plt.close(fig)
    with (out/"phase81_rl_environment.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    for group in ("fixed","random_development"):
        rows=[r for r in results if r["group"]==group]
        complete=sum(r["status"]=="reached_and_stopped" for r in rows)
        print(f"{group}: {complete}/{len(rows)} reached and stopped")
    print("Results saved:",out/"phase81_rl_environment.csv")


if __name__=="__main__":
    main()
