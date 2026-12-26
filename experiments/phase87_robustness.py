"""Freeze all models; compare paired out-of-training road and noise conditions."""
import argparse
import json
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from backend.rl.stress_suite import StressEvalEnv,stress_cases,NOISE_SIGMA_DEG,NOISE_LIMIT_DEG
from backend.rl.ppo_protocol import run_episode,summarize
from backend.rl.residual_control import RESIDUAL_FEATURES,RESIDUAL_LIMIT,ResidualSelector
from backend.rl.motor_benchmark import steering_action
from backend.rl.lane_task import OBSERVATION_NAMES
from backend.simulation.lane_benchmark import ProportionalSteering
from experiments.phase86_evaluate_residual import save_csv,COLORS

ROOT=Path(__file__).resolve().parents[1]


def noise_effects(rows):
    effects=[]
    for label in sorted({r["controller"] for r in rows}):
        clean={r["seed"]:r for r in rows if r["controller"]==label and r["group"]=="stress_clean"}
        noisy={r["seed"]:r for r in rows if r["controller"]==label and r["group"]=="stress_heading_noise"}
        if clean.keys()!=noisy.keys() or not clean:
            raise ValueError("incomplete clean/noisy pairs for "+label)
        pairs=[(clean[s],noisy[s]) for s in sorted(clean)]
        both=[(a,b) for a,b in pairs if a["status"]==b["status"]=="reached_and_stopped"]
        effects.append({
            "controller":label,"paired_roads":len(pairs),
            "clean_successful":sum(a["status"]=="reached_and_stopped" for a,b in pairs),
            "noisy_successful":sum(b["status"]=="reached_and_stopped" for a,b in pairs),
            "clean_guard_stops":sum(a["guard_stop"] for a,b in pairs),
            "noisy_guard_stops":sum(b["guard_stop"] for a,b in pairs),
            "both_successful_pairs":len(both),
            "mean_noisy_minus_clean_rmse_both_successful":round(mean(
                b["rmse_centerline_error"]-a["rmse_centerline_error"] for a,b in both),6) if both else None,
            "mean_noisy_minus_clean_return_all_pairs":round(mean(
                b["episode_return"]-a["episode_return"] for a,b in pairs),6),
        })
    return effects


def evaluate(env,brain,ppo,residual_model,out):
    out.mkdir(parents=True,exist_ok=True)
    detail=out/"phase87_robustness.csv"
    summary_path=out/"phase87_robustness_summary.csv"
    paired_path=out/"phase87_paired_noise_effect.csv"
    plot_path=out/"phase87_robustness.png"
    if any(x.exists() for x in (detail,summary_path,paired_path,plot_path)):
        raise FileExistsError("Existing results; choose a new --output-dir.")
    print("Actual initial body clearance checks:",flush=True)
    for label,value in env.check_initial_clearances():
        print(f"  {label}: {value:.6f}",flush=True)
    baseline=ProportionalSteering()
    hybrid=ResidualSelector(brain,residual_model)
    controllers=[
        ("proportional",baseline.reset,lambda o,i:steering_action(baseline,o,i)),
        ("ppo",lambda:None,lambda o,i:ppo.predict(o,deterministic=True)[0]),
        ("flybrain_original",brain.reset,lambda o,i:steering_action(brain,o,i)),
        ("flybrain_residual_ppo",hybrid.reset,hybrid.choose),
    ]
    rows=[]
    fig,axes=plt.subplots(2,4,figsize=(19,9),constrained_layout=True)
    try:
        for idx,(ax,case) in enumerate(zip(axes.flat,stress_cases())):
            noisy=case.group=="stress_heading_noise"
            env.set_noise(noisy)
            order=controllers if idx%2==0 else controllers[:2]+controllers[2:][::-1]
            results=[]
            for label,reset,choose in order:
                reset()
                row,trace=run_episode(env,case,label,choose)
                row["heading_noise_nominal_sigma_deg"]=NOISE_SIGMA_DEG if noisy else 0.0
                row["heading_noise_clip_deg"]=NOISE_LIMIT_DEG if noisy else 0.0
                row["realized_heading_noise_rms_deg"]=round(float(np.sqrt(np.mean(np.square(env.errors)))),5)
                row["mean_abs_applied_residual"]=(round(mean(hybrid.applied),6)
                    if label=="flybrain_residual_ppo" and hybrid.applied else 0.0)
                rows.append(row)
                save_csv(detail,rows)
                results.append((row,trace))
                print(f"{case.group} | {case.case} | {label} | {row['status']} | "
                      f"RMSE {row['rmse_centerline_error']:.4f} | "
                      f"guard stops {row['guard_stop']}",flush=True)
            sim=env.task.sim
            left,right=sim.road.boundaries()
            ax.fill(*zip(*(list(left)+list(right)[::-1])),color="#e2e8f0")
            for side in (left,right):
                ax.plot(*zip(*side),color="#475569",lw=.9)
            ax.plot(*zip(*sim.road.points),"--",color="#64748b",lw=.8)
            for row,trace in results:
                label=row["controller"]
                color=COLORS[label]
                good=row["status"]=="reached_and_stopped"
                ax.plot(*zip(*trace),color=color,lw=1.7,label=label,
                        linestyle="--" if label=="proportional" else "-")
                ax.scatter(*trace[-1],c=color,s=25,marker="o" if good else "x",zorder=5)
            ax.scatter(*results[0][1][0],c="green",s=20,zorder=6)
            ax.scatter(sim.goal.x,sim.goal.y,c="black",marker="*",s=60,zorder=6)
            reached=sum(r["status"]=="reached_and_stopped" for r,t in results)
            ax.set_title(f"{case.case.replace('_',' ')}\n{'Noisy heading' if noisy else 'Clean heading'} | reached {reached}/4",fontsize=10)
            ax.set_aspect("equal",adjustable="datalim")
            ax.invert_yaxis()
            ax.grid(alpha=.2)
        axes.flat[0].legend(fontsize=7)
        fig.suptitle("NeuroDrive — Paired road stress and heading-measurement noise (development)")
        fig.savefig(plot_path,dpi=150)
        summary=summarize(rows)
        save_csv(summary_path,summary)
        save_csv(paired_path,noise_effects(rows))
        for item in summary:
            print(item,flush=True)
        print("Saved:",summary_path,flush=True)
    finally:
        plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--hybrid-model",type=Path,default=ROOT/"results/phase86_hybrid_seed7/hybrid_final.zip")
    p.add_argument("--ppo-model",type=Path,default=ROOT/"results/phase83_ppo_seed7/ppo_final.zip")
    p.add_argument("--output-dir",type=Path,default=ROOT/"results/phase87_robustness")
    args=p.parse_args()
    if not args.hybrid_model.is_file() or not args.ppo_model.is_file():
        p.error("Both trusted trained checkpoints are required.")
    config_path=args.hybrid_model.parent/"configuration.json"
    if not config_path.is_file():
        p.error("Hybrid configuration missing.")
    cfg=json.loads(config_path.read_text())
    if (cfg.get("observation_features")!=list(RESIDUAL_FEATURES) or
            cfg.get("residual_limit")!=RESIDUAL_LIMIT or
            cfg.get("base_controller")!="original FlyBrain"):
        p.error("Incompatible hybrid configuration.")
    import torch
    from stable_baselines3 import PPO
    from backend.brain.adapter import BrainAdapter
    torch.set_num_threads(1)
    # Load only user's own checkpoints; neither model is trained here.
    ppo=PPO.load(str(args.ppo_model),device="cpu")
    hybrid=PPO.load(str(args.hybrid_model),device="cpu")
    if (ppo.observation_space.shape!=(len(OBSERVATION_NAMES),) or
        hybrid.observation_space.shape!=(len(RESIDUAL_FEATURES),) or
        ppo.action_space.shape!=(1,) or hybrid.action_space.shape!=(1,)):
        p.error("Checkpoint observation/action shapes do not match.")
    env=StressEvalEnv()
    try:
        evaluate(env,BrainAdapter(),ppo,hybrid,args.output_dir)
    finally:
        env.close()


if __name__=="__main__":
    main()
