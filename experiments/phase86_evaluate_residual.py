"""Paired frozen-controller development evaluation, not the final holdout."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from backend.rl.ppo_protocol import EvaluationCase, run_episode, summarize
from backend.rl.residual_control import RESIDUAL_FEATURES, RESIDUAL_LIMIT, ResidualSelector
from backend.rl.motor_benchmark import steering_action
from backend.simulation.lane_benchmark import ProportionalSteering

ROOT = Path(__file__).resolve().parents[1]
SEEDS = tuple(range(41000, 41006))
COLORS = {"proportional":"#d97706","ppo":"#7c3aed",
          "flybrain_original":"#00859a","flybrain_residual_ppo":"#d1495b"}


def save_csv(path, rows):
    tmp = path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def evaluate(env, brain, baseline_ppo, residual_ppo, directory):
    directory.mkdir(parents=True,exist_ok=True)
    paths=[directory/("phase86_validation"+s) for s in (".csv","_summary.csv",".png")]
    if any(p.exists() for p in paths):
        raise FileExistsError("Outputs already exist. Choose a new --output-dir.")
    baseline=ProportionalSteering()
    hybrid=ResidualSelector(brain,residual_ppo)
    controllers=[
        ("proportional",baseline.reset,lambda o,i:steering_action(baseline,o,i)),
        ("ppo",lambda:None,lambda o,i:baseline_ppo.predict(o,deterministic=True)[0]),
        ("flybrain_original",brain.reset,lambda o,i:steering_action(brain,o,i)),
        ("flybrain_residual_ppo",hybrid.reset,hybrid.choose),
    ]
    rows=[]
    fig,axes=plt.subplots(2,3,figsize=(15,9),constrained_layout=True)
    try:
        for idx,(ax,seed) in enumerate(zip(axes.flat,SEEDS)):
            case=EvaluationCase("hybrid_development",seed,"random")
            # Alternate the two stateful controllers to reduce order effects.
            order=controllers if idx%2==0 else controllers[:2]+controllers[2:][::-1]
            results=[]
            for label,reset,choose in order:
                reset()
                row,trace=run_episode(env,case,label,choose)
                row["mean_abs_applied_residual"]=(round(mean(hybrid.applied),6)
                    if label=="flybrain_residual_ppo" and hybrid.applied else 0.0)
                row["max_abs_applied_residual"]=(round(max(hybrid.applied),6)
                    if label=="flybrain_residual_ppo" and hybrid.applied else 0.0)
                rows.append(row)
                save_csv(paths[0],rows)
                results.append((row,trace))
                print(f"{seed} | {label} | {row['status']} | "
                      f"RMSE={row['rmse_centerline_error']:.4f} | "
                      f"mean residual={row['mean_abs_applied_residual']:.4f}",flush=True)
            sim=env.task.sim
            left,right=sim.road.boundaries()
            ax.fill(*zip(*(list(left)+list(right)[::-1])),color="#e2e8f0")
            for side in (left,right):
                ax.plot(*zip(*side),color="#475569",lw=1)
            ax.plot(*zip(*sim.road.points),"--",color="#64748b",lw=.8)
            for row,trace in results:
                label=row["controller"]
                color=COLORS[label]
                status=row["status"]=="reached_and_stopped"
                ax.plot(*zip(*trace),color=color,lw=1.7,label=label,
                        linestyle="--" if label=="proportional" else "-")
                ax.scatter(*trace[-1],c=color,s=24,marker="o" if status else "x",zorder=5)
            ax.scatter(*results[0][1][0],c="green",s=20,zorder=6)
            ax.scatter(sim.goal.x,sim.goal.y,c="black",marker="*",s=60,zorder=6)
            ax.set_title(f"{results[0][0]['scenario']} | seed {seed}\n"
                         f"Reached: {sum(r['status']=='reached_and_stopped' for r,t in results)}/4",
                         fontsize=10)
            ax.set_aspect("equal",adjustable="datalim")
            ax.invert_yaxis()
            ax.grid(alpha=.2)
        axes.flat[0].legend(fontsize=8)
        fig.suptitle("NeuroDrive — Residual PPO with original FlyBrain (development)")
        fig.savefig(paths[2],dpi=150)
        summary=summarize(rows)
        for item in summary:
            subset=[r for r in rows if r["controller"]==item["controller"]]
            item["mean_episode_abs_applied_residual"]=round(mean(r["mean_abs_applied_residual"] for r in subset),6)
            item["max_abs_applied_residual"]=max(r["max_abs_applied_residual"] for r in subset)
        save_csv(paths[1],summary)
        for item in summary:
            print(item,flush=True)
        print("Saved:",paths[1],flush=True)
    finally:
        plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--hybrid-model",type=Path,default=ROOT/"results/phase86_hybrid_seed7/hybrid_final.zip")
    p.add_argument("--ppo-model",type=Path,default=ROOT/"results/phase83_ppo_seed7/ppo_final.zip")
    p.add_argument("--output-dir",type=Path,default=None)
    args=p.parse_args()
    out=args.output_dir or args.hybrid_model.parent
    if not args.hybrid_model.is_file() or not args.ppo_model.is_file():
        p.error("Both the trained hybrid ZIP and original PPO ZIP are required.")
    config_path=args.hybrid_model.parent/"configuration.json"
    if not config_path.is_file():
        p.error("Hybrid training configuration not found beside checkpoint.")
    cfg=json.loads(config_path.read_text())
    if (cfg.get("observation_features")!=list(RESIDUAL_FEATURES) or
            cfg.get("residual_limit")!=RESIDUAL_LIMIT or
            cfg.get("base_controller")!="original FlyBrain"):
        p.error("Incompatible hybrid configuration.")
    if any((out/("phase86_validation"+s)).exists() for s in (".csv","_summary.csv",".png")):
        p.error("Outputs already exist. Choose a new --output-dir.")
    import torch
    from stable_baselines3 import PPO
    from backend.brain.adapter import BrainAdapter
    from backend.rl.lane_env import NeuroDriveLaneEnv
    torch.set_num_threads(1)
    # Load only the user's own trusted training outputs.
    base=PPO.load(str(args.ppo_model),device="cpu")
    hybrid=PPO.load(str(args.hybrid_model),device="cpu")
    env=NeuroDriveLaneEnv()
    try:
        if (base.observation_space.shape!=env.observation_space.shape or
            hybrid.observation_space.shape!=(len(RESIDUAL_FEATURES),) or
            base.action_space.shape!=(1,) or hybrid.action_space.shape!=(1,)):
            p.error("PPO model dimensions do not match the defined environments.")
        evaluate(env,BrainAdapter(),base,hybrid,out)
    finally:
        env.close()


if __name__=="__main__":
    main()
