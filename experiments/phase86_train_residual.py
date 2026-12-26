"""Train a small PPO residual on actual FlyBrain calls, without changing it."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import gymnasium as gym
import numpy as np
import stable_baselines3 as sb3
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
import torch

from backend.brain.adapter import BrainAdapter
from backend.rl.lane_env import NeuroDriveLaneEnv
from backend.rl.ppo_protocol import TRAIN_SEED_LOW, TRAIN_SEED_HIGH
from backend.rl.residual_control import RESIDUAL_LIMIT, RESIDUAL_FEATURES
from backend.rl.residual_env import ResidualLaneEnv
from experiments.phase83_train_ppo import SeededTrainingEnv, EpisodeLog, plot_training

ROOT = Path(__file__).resolve().parents[1]
N_STEPS = 256


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=2048)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--run-dir", type=Path, default=None)
    args = p.parse_args()
    if args.timesteps <= 0 or args.timesteps % N_STEPS:
        p.error("timesteps must be a positive multiple of 256")
    if not 0 <= args.seed < 2**32:
        p.error("seed must be in [0, 2**32)")
    out = (args.run_dir or ROOT/"results"/f"phase86_hybrid_seed{args.seed}").resolve()
    if out.exists():
        p.error("run directory exists; choose a new --run-dir")
    out.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config = {
        "algorithm":"PPO residual", "base_controller":"original FlyBrain",
        "residual_limit":RESIDUAL_LIMIT, "seed":args.seed,
        "requested_timesteps":args.timesteps,
        "training_seed_interval":[TRAIN_SEED_LOW,TRAIN_SEED_HIGH-1],
        "observation_features":list(RESIDUAL_FEATURES),
        "action":"normalized residual, multiplied by fixed residual_limit",
        "reward":"unchanged Phase 8.1 lane task reward",
        "learning_rate":3e-4, "n_steps":N_STEPS, "batch_size":64,
        "n_epochs":10, "gamma":.99, "gae_lambda":.95, "clip_range":.2,
        "policy_kwargs":{"net_arch":{"pi":[64,64],"vf":[64,64]},"log_std_init":-1.0},
        "versions":{"sb3":sb3.__version__,"gymnasium":gym.__version__,
                    "torch":str(torch.__version__),"numpy":np.__version__},
    }
    (out/"configuration.json").write_text(json.dumps(config,indent=2)+"\n")
    env = Monitor(SeededTrainingEnv(ResidualLaneEnv(NeuroDriveLaneEnv(), BrainAdapter()), args.seed))
    start = perf_counter()
    interrupted = False
    try:
        model = PPO("MlpPolicy", env, device="cpu", seed=args.seed, verbose=1,
                    learning_rate=config["learning_rate"], n_steps=N_STEPS,
                    batch_size=64, n_epochs=10, gamma=.99, gae_lambda=.95,
                    clip_range=.2, policy_kwargs=config["policy_kwargs"])
        # A near-zero mean output initially makes the deterministic residual
        # neutral; training exploration still draws bounded corrections.
        with torch.no_grad():
            model.policy.action_net.weight.zero_()
            model.policy.action_net.bias.zero_()
        checkpoint = CheckpointCallback(save_freq=512, save_path=str(out/"checkpoints"),
                                       name_prefix="hybrid")
        with (out/"training_episodes.csv").open("w", newline="") as f:
            try:
                model.learn(total_timesteps=args.timesteps,
                            callback=[EpisodeLog(f),checkpoint],log_interval=1)
            except KeyboardInterrupt:
                interrupted = True
                print("Interrupted; saving current residual policy.",flush=True)
        name = "hybrid_interrupted" if interrupted else "hybrid_final"
        model.save(str(out/name))
        (out/"training_status.json").write_text(json.dumps({
            "interrupted":interrupted,"actual_environment_steps":model.num_timesteps,
            "wall_time_seconds":round(perf_counter()-start,2),
            "model":name+".zip"},indent=2)+"\n")
        plot_training(out)
        print("Saved:",out/(name+".zip"),flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
