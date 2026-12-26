"""Paired PPO vs proportional evaluation on separately seeded roads."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from stable_baselines3 import PPO

from backend.rl.lane_env import NeuroDriveLaneEnv
from backend.rl.ppo_protocol import evaluation_cases,run_episode,summarize
from backend.simulation.lane_benchmark import ProportionalSteering


def write_csv(path, rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--suite",choices=("development","validation","final_test"),
                   default="validation")
    p.add_argument("--output-dir",type=Path,default=None)
    args=p.parse_args()
    if not args.model.is_file():
        p.error(f"model not found: {args.model}")
    output=(args.output_dir or args.model.parent).resolve()
    output.mkdir(parents=True,exist_ok=True)
    prefix=output/f"phase84_{args.suite}"
    paths=[Path(str(prefix)+suffix) for suffix in (".csv","_summary.csv",".png")]
    if any(path.exists() for path in paths):
        p.error("evaluation outputs already exist; choose a new --output-dir")
    torch.set_num_threads(1)
    model=PPO.load(str(args.model),device="cpu")
    env=NeuroDriveLaneEnv()
    if (model.observation_space.shape!=env.observation_space.shape
            or model.action_space.shape!=env.action_space.shape):
        p.error("model shape does not match Phase 8.1 environment")
    baseline=ProportionalSteering()
    controllers=[
        ("proportional",lambda obs,info: [baseline.steer(info["heading_error_deg"])["steering"]]),
        ("ppo",lambda obs,info: model.predict(obs,deterministic=True)[0]),
    ]
    cases=evaluation_cases(args.suite)
    rows=[]
    fig,axes=plt.subplots(3,4,figsize=(17,12),constrained_layout=True)
    try:
        for ax,case in zip(axes.flat,cases):
            trajectories=[]
            for label,choose in controllers:
                row,trace=run_episode(env,case,label,choose)
                rows.append(row)
                print(f"{case.key} | {row['scenario']} | {label} | "
                      f"{row['status']} | RMSE {row['rmse_centerline_error']:.4f} | "
                      f"return {row['episode_return']:.2f}",flush=True)
                trajectories.append((label,trace,row))
            sim=env.task.sim
            left,right=sim.road.boundaries()
            ax.fill(*zip(*(left+right[::-1])),color="#e2e8f0")
            ax.plot(*zip(*left),color="#475569",lw=1)
            ax.plot(*zip(*right),color="#475569",lw=1)
            ax.plot(*zip(*sim.road.points),"--",color="#64748b",lw=0.8)
            for label,trace,row in trajectories:
                color="#d97706" if label=="proportional" else "#00879a"
                ax.plot(*zip(*trace),label=label,color=color,
                        linestyle="--" if label=="proportional" else "-",lw=2)
                ax.scatter(*trace[-1],color=color,s=18)
            ax.scatter(*trajectories[0][1][0],c="green",s=18)
            ax.scatter(sim.goal.x,sim.goal.y,marker="x",c="red",s=35)
            ax.set_title(f"{rows[-1]['scenario']} · seed {case.seed}\n"
                         f"PPO: {rows[-1]['status'].replace('_',' ')}",fontsize=10)
            ax.set_aspect("equal",adjustable="datalim")
            ax.invert_yaxis()
            ax.grid(alpha=.2)
        axes.flat[0].legend(loc="best",fontsize=8)
    finally:
        env.close()
    summary=summarize(rows)
    write_csv(paths[0],rows)
    write_csv(paths[1],summary)
    fig.suptitle(f"NeuroDrive — Paired PPO vs proportional ({args.suite})")
    fig.savefig(paths[2],dpi=140)
    plt.close(fig)
    for row in summary:
        print(row,flush=True)
    print("Results:",paths[1],flush=True)


if __name__=="__main__":
    main()
