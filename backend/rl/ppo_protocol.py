"""Reproducible seed partitions and paired evaluation for Phase 8 PPO.

Validation seeds are separate from reset seeds used for PPO training.
Once validation results inform model selection they are development data.
Do not use the reserved final-test seeds for tuning.
"""
from dataclasses import dataclass
from statistics import mean
from time import perf_counter
import numpy as np

from backend.simulation.lane_benchmark import benchmark_cases

TRAIN_SEED_LOW = 100_000
TRAIN_SEED_HIGH = 1_000_000  # exclusive
VALIDATION_SEEDS = tuple(range(20_000,20_012))
FINAL_TEST_SEEDS = tuple(range(90_000,90_012))


@dataclass(frozen=True)
class EvaluationCase:
    group: str
    seed: int
    case: str

    @property
    def key(self):
        return f"{self.group}:{self.seed}:{self.case}"


def evaluation_cases(suite):
    if suite == "development":
        return ([EvaluationCase("fixed",0,c.name) for c in benchmark_cases()]
                + [EvaluationCase("random_development",i,"random") for i in range(42,48)])
    if suite == "validation":
        return [EvaluationCase("validation",i,"random") for i in VALIDATION_SEEDS]
    if suite == "final_test":
        return [EvaluationCase("final_test",i,"random") for i in FINAL_TEST_SEEDS]
    raise ValueError("unknown suite")


class TrainingSeeds:
    """A deterministic stream of reset seeds in a disjoint seed domain."""
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def next(self):
        return int(self.rng.integers(TRAIN_SEED_LOW, TRAIN_SEED_HIGH))


def run_episode(env, case, controller, choose_action):
    """Run one controller on the exact same reset specification.

    choose_action(obs, info) returns a normalized shape-(1,) action.
    """
    obs, info = env.reset(seed=case.seed, options={"case":case.case})
    start = perf_counter()
    times = []
    while True:
        tick = perf_counter()
        action = np.asarray(choose_action(obs,info),dtype=np.float32)
        times.append((perf_counter()-tick)*1000)
        obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    elapsed = perf_counter()-start
    sim = env.task.sim
    metrics = sim.metrics()
    metrics.pop("mean_brain_call_ms",None)
    row = {
        "case_id":case.key, "group":case.group, "seed":case.seed,
        "scenario":info["scenario"], "controller":controller,
        "lane_width":info["lane_width"],
        "initial_heading_offset":info["initial_heading_offset"],
        "cruise_speed":info["cruise_speed"],
        **metrics,
        "terminated":int(terminated),"truncated":int(truncated),
        "episode_return":round(info["episode_return"],4),
        "mean_action_selection_ms":round(mean(times),6),
        "wall_time_seconds":round(elapsed,4),
    }
    return row, [(r["x"],r["y"]) for r in sim.history]


def summarize(rows):
    """Summaries retain failures, including unconditional episode reward."""
    result=[]
    for group in sorted({r["group"] for r in rows}):
        for controller in sorted({r["controller"] for r in rows if r["group"]==group}):
            items=[r for r in rows if r["group"]==group and r["controller"]==controller]
            successes=[r for r in items if r["status"]=="reached_and_stopped"]
            result.append({
                "group":group,"controller":controller,"successful":len(successes),
                "total":len(items),"success_rate_pct":round(100*len(successes)/len(items),3),
                "mean_rmse_completed":round(mean(r["rmse_centerline_error"] for r in successes),5)
                    if successes else None,
                "mean_rmse_all_episodes":round(mean(r["rmse_centerline_error"] for r in items),5),
                "min_accepted_body_clearance_bound":min(r["body_clearance_lower_bound"] for r in items),
                "guard_stops":sum(r["guard_stop"] for r in items),
                "guard_rejected_steps":sum(r["guard_rejected_steps"] for r in items),
                "guard_brake_steps":sum(r["guard_brake_steps"] for r in items),
                "sampled_lane_departures":sum(r["sampled_lane_departures"] for r in items),
                "mean_return_all_episodes":round(mean(r["episode_return"] for r in items),4),
                "mean_action_selection_ms":round(mean(r["mean_action_selection_ms"] for r in items),6),
                "total_wall_time_seconds":round(sum(r["wall_time_seconds"] for r in items),4),
            })
    return result
