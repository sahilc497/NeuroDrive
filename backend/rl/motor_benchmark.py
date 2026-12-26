"""Paired development benchmark of the original and learned motor decoders."""
import math
from dataclasses import dataclass

from backend.rl.ppo_protocol import EvaluationCase, run_episode
from backend.rl.neural_decoder import CalibratedBrain
from backend.simulation.lane_benchmark import ProportionalSteering

# New development seeds: do not use the reserved PPO final-test set.
MOTOR_DEV_SEEDS = tuple(range(31000, 31006))


def motor_cases():
    return [EvaluationCase("motor_development", seed, "random")
            for seed in MOTOR_DEV_SEEDS]


def steering_action(adapter, obs, info):
    value = float(adapter.steer(info["heading_error_deg"])["steering"])
    if not math.isfinite(value):
        raise ValueError("non-finite steering command")
    return [max(-1.0, min(1.0, value))]


@dataclass
class Controller:
    label: str
    reset: object
    choose: object


def make_controllers(brain, decoder, ppo):
    baseline = ProportionalSteering()
    calibrated = CalibratedBrain(brain, decoder)
    def wrap(label, adapter):
        return Controller(label, adapter.reset,
                          lambda obs, info: steering_action(adapter, obs, info))
    return [
        wrap("proportional", baseline),
        Controller("ppo", lambda: None,
                   lambda obs, info: ppo.predict(obs, deterministic=True)[0]),
        wrap("flybrain_original", brain),
        wrap("flybrain_calibrated", calibrated),
    ]


def paired_case(env, case, controllers, *, reverse_neural=False, on_episode=None):
    """Same road seed, same task and speed policy; reset neural state per run."""
    order = list(controllers)
    if reverse_neural:
        order[-2:] = reversed(order[-2:])
    entries = []
    for controller in order:
        controller.reset()
        row, trace = run_episode(env, case, controller.label, controller.choose)
        entries.append((row, trace))
        if on_episode is not None:
            on_episode(row)
    return entries
