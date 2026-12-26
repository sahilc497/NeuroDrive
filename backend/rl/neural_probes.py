"""Predeclared probe sequences, with entire sequences kept out of fitting."""
from dataclasses import dataclass
from statistics import mean
import math
from time import perf_counter
import numpy as np

from backend.rl.neural_decoder import neural_rates
from backend.simulation.lane_benchmark import ProportionalSteering


@dataclass(frozen=True)
class Probe:
    split:str
    name:str
    errors:tuple
    reset_each:bool=False


def probe_sequences():
    low=(-90,-60,-40,-30,-20,-12,-8,-5,-4,-3,-2,0,2,3,4,5,8,12,20,30,40,60,90)
    rng=np.random.default_rng(8501)
    rng_val=np.random.default_rng(8502)
    return [
        Probe("train","isolated",low,True),
        Probe("train","ramp_up",tuple(float(x) for x in range(-60,61,4))),
        Probe("train","ramp_down",tuple(float(x) for x in range(60,-61,-4))),
        Probe("train","small_error_changes",tuple(map(float,rng.uniform(-18,18,36)))),
        Probe("train","smooth_turn",tuple(28*math.sin(i*math.pi/12) for i in range(32))),
        Probe("validation","interleaved",tuple(map(float,rng_val.uniform(-45,45,36)))),
        Probe("validation","gentle_sine",tuple(11*math.sin(i*math.pi/10+0.7) for i in range(30))),
        Probe("validation","isolated_holdout",(-75,-50,-25,-15,-7,-1,1,7,15,25,50,75),True),
    ]


def collect_probe(brain,probe):
    teacher=ProportionalSteering()
    brain.reset()
    rows=[]
    for i,error in enumerate(probe.errors):
        if probe.reset_each and i:
            brain.reset()
        start=perf_counter()
        reply=brain.steer(error)
        elapsed=(perf_counter()-start)*1000
        left,right=neural_rates(reply)
        raw=float(reply["steering"])
        if not math.isfinite(raw):
            raise ValueError("non-finite original steering response")
        rows.append({
            "split":probe.split,"sequence":probe.name,"index":i,
            "reset_before":int(i==0 or probe.reset_each),
            "heading_error_deg":float(error),"left_hz":left,"right_hz":right,
            "original_steering":max(-1,min(1,raw)),
            "teacher_steering":teacher.steer(error)["steering"],
            "brain_call_ms":round(elapsed,4),
        })
    return rows


def summarize_probes(rows):
    result=[]
    for split in ("train","validation"):
        data=[r for r in rows if r["split"]==split]
        for label in ("original","calibrated"):
            errors=[r[label+"_steering"]-r["teacher_steering"] for r in data]
            result.append({
                "split":split,"decoder":label,"samples":len(data),
                "steering_rmse_vs_proportional":round(math.sqrt(mean(e*e for e in errors)),6),
                "steering_mae_vs_proportional":round(mean(abs(e) for e in errors),6),
                "mean_brain_call_ms":round(mean(r["brain_call_ms"] for r in data),4),
                "equal_rate_samples":sum(abs(r["right_hz"]-r["left_hz"])<1e-9 for r in data),
            })
    return result
