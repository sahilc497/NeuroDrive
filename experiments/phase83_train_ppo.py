"""Train a small continuous-steering PPO baseline on CPU.

Run in the FlyBrain venv, but no FlyBrain model is imported or stimulated.
Checkpoints, training episode log and run configuration are retained.
"""
import argparse
import csv
import json
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
import torch
import stable_baselines3 as sb3
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from backend.rl.lane_env import NeuroDriveLaneEnv
from backend.rl.lane_task import OBSERVATION_NAMES
from backend.rl.ppo_protocol import TrainingSeeds, TRAIN_SEED_LOW, TRAIN_SEED_HIGH

ROOT = Path(__file__).resolve().parents[1]
N_STEPS = 512


class SeededTrainingEnv(gym.Wrapper):
    """Every episode draws its reset seed from the training domain."""
    def __init__(self, env, seed):
        super().__init__(env)
        self.seeds=TrainingSeeds(seed)
        self.episode_seed=None

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.seeds=TrainingSeeds(seed)
        self.episode_seed=self.seeds.next()
        obs,info=self.env.reset(seed=self.episode_seed,options={"case":"random"})
        return obs,{**info,"training_seed":self.episode_seed}

    def step(self, action):
        obs,reward,terminated,truncated,info=self.env.step(action)
        return obs,reward,terminated,truncated,{**info,"training_seed":self.episode_seed}


class EpisodeLog(BaseCallback):
    """Persist per-episode outcomes even when training is interrupted."""
    fields=("timesteps","episode","training_seed","scenario","status",
            "episode_return","steps","guard_stops","guard_rejected_steps",
            "guard_brake_steps","min_accepted_body_clearance_bound",
            "wall_time_seconds")

    def __init__(self, file):
        super().__init__()
        self.file=file
        self.writer=csv.DictWriter(file,fieldnames=self.fields)
        self.writer.writeheader()
        self.file.flush()
        self.started=time.perf_counter()
        self.episodes=0

    def _on_step(self):
        for done,info in zip(self.locals["dones"],self.locals["infos"]):
            if not done:
                continue
            self.episodes+=1
            self.writer.writerow({
                "timesteps":self.num_timesteps,"episode":self.episodes,
                "training_seed":info["training_seed"],"scenario":info["scenario"],
                "status":info["status"],"episode_return":round(info["episode_return"],6),
                "steps":info["steps"],"guard_stops":int(info["guard_stop"]),
                "guard_rejected_steps":info["guard_rejected_steps"],
                "guard_brake_steps":info["guard_brake_steps"],
                "min_accepted_body_clearance_bound":round(info["min_accepted_body_clearance_bound"],6),
                "wall_time_seconds":round(time.perf_counter()-self.started,2),
            })
            self.file.flush()
        return True


def plot_training(path):
    """Report actual completed episodes, not performance estimates."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with (path/"training_episodes.csv").open(newline="") as f:
        records=list(csv.DictReader(f))
    if not records:
        return
    x=np.array([int(r["timesteps"]) for r in records])
    reward=np.array([float(r["episode_return"]) for r in records])
    success=np.array([r["status"]=="reached_and_stopped" for r in records],dtype=float)
    guards=np.array([int(r["guard_stops"]) for r in records],dtype=float)
    def rolling(a, window=20):
        return np.asarray([a[max(0,i-window+1):i+1].mean() for i in range(len(a))])
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True,constrained_layout=True)
    axes[0].plot(x,reward,color="#94a3b8",alpha=.45,lw=1,label="Episode return")
    axes[0].plot(x,rolling(reward),color="#087e99",lw=2,label="20-episode rolling mean")
    axes[0].set_ylabel("Training return")
    axes[0].legend()
    axes[1].plot(x,100*rolling(success),color="#159447",lw=2,label="Reached and stopped")
    axes[1].plot(x,100*rolling(guards),color="#c2413d",lw=2,label="Guard stop")
    axes[1].set_ylabel("Rolling episode rate (%)")
    axes[1].set_ylim(-3,103)
    axes[1].set_xlabel("Environment attempts")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=.2)
    fig.suptitle("NeuroDrive — PPO training episodes (not evaluation)")
    fig.savefig(path/"training_curve.png",dpi=150)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--timesteps",type=int,default=20480,
                        help="positive multiple of 512 (PPO rollout length)")
    parser.add_argument("--seed",type=int,default=7)
    parser.add_argument("--run-dir",type=Path,default=None)
    args=parser.parse_args()
    if args.timesteps<=0 or args.timesteps%N_STEPS:
        parser.error("--timesteps must be a positive multiple of 512")
    if not 0<=args.seed<2**32:
        parser.error("--seed must be in [0, 2**32)")
    run_dir=(args.run_dir or ROOT/"results"/f"phase83_ppo_seed{args.seed}").resolve()
    if run_dir.exists():
        parser.error(f"{run_dir} already exists; choose a new --run-dir")
    run_dir.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config={
        "algorithm":"PPO","policy":"MlpPolicy","device":"cpu",
        "seed":args.seed,"requested_timesteps":args.timesteps,
        "training_seed_interval":[TRAIN_SEED_LOW,TRAIN_SEED_HIGH-1],
        "observation_features":list(OBSERVATION_NAMES),
        "action":"normalized steering only",
        "learning_rate":3e-4,"n_steps":N_STEPS,"batch_size":64,
        "n_epochs":10,"gamma":.99,"gae_lambda":.95,"clip_range":.2,
        "ent_coef":0.0,"policy_kwargs":{"net_arch":{"pi":[64,64],"vf":[64,64]},
                                        "log_std_init":-1.0},
        "versions":{"sb3":sb3.__version__,"gymnasium":gym.__version__,
                    "torch":str(torch.__version__),"numpy":np.__version__},
    }
    (run_dir/"configuration.json").write_text(json.dumps(config,indent=2)+"\n")
    env=Monitor(SeededTrainingEnv(NeuroDriveLaneEnv(),args.seed))
    model=PPO("MlpPolicy",env,device="cpu",seed=args.seed,verbose=1,
              learning_rate=config["learning_rate"],n_steps=N_STEPS,
              batch_size=config["batch_size"],n_epochs=config["n_epochs"],
              gamma=config["gamma"],gae_lambda=config["gae_lambda"],
              clip_range=config["clip_range"],ent_coef=config["ent_coef"],
              policy_kwargs=config["policy_kwargs"])
    checkpoint=CheckpointCallback(save_freq=4096,
                save_path=str(run_dir/"checkpoints"),name_prefix="ppo")
    interrupted=False
    start=time.perf_counter()
    try:
        with (run_dir/"training_episodes.csv").open("w",newline="") as f:
            try:
                model.learn(total_timesteps=args.timesteps,
                            callback=[EpisodeLog(f),checkpoint],log_interval=4)
            except KeyboardInterrupt:
                interrupted=True
                print("\nTraining interrupted. Saving current policy.",flush=True)
        filename="ppo_interrupted" if interrupted else "ppo_final"
        model.save(str(run_dir/filename))
        (run_dir/"training_status.json").write_text(json.dumps({
            "interrupted":interrupted,"actual_environment_steps":model.num_timesteps,
            "wall_time_seconds":round(time.perf_counter()-start,2),
            "model":filename+".zip"},indent=2)+"\n")
        print("Model saved:",run_dir/(filename+".zip"),flush=True)
        plot_training(run_dir)
    finally:
        env.close()


if __name__=="__main__":
    main()
