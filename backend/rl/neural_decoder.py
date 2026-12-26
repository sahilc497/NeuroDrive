"""Learn a compact antisymmetric motor decoder from FlyBrain firing rates.

The original adapter still performs sensory encoding and connectome
simulation. The learned output receives only the left/right neural
readout, not the requested heading, proportional action, vehicle state
or PPO action. No connectome weights are changed.
"""
from dataclasses import dataclass
import math
import json
from pathlib import Path
import numpy as np


FEATURES=("tanh_fast_difference","tanh_slow_difference","normalized_difference")


def neural_rates(reply):
    """Use the actual FlyBrain adapter telemetry, never substitute a proxy."""
    try:
        left,right=float(reply["left_hz"]),float(reply["right_hz"])
    except (KeyError,TypeError,ValueError) as exc:
        raise ValueError(
            "Expected finite left_hz/right_hz from BrainAdapter.steer; "
            f"received keys {list(reply) if isinstance(reply,dict) else type(reply).__name__}"
        ) from exc
    if not all(math.isfinite(x) and x>=0 for x in (left,right)):
        raise ValueError("neural firing rates must be finite and nonnegative")
    return left,right


def _features(left,right,scale):
    l,r=np.asarray(left,dtype=np.float64),np.asarray(right,dtype=np.float64)
    d=r-l
    return np.stack([np.tanh(d/scale),np.tanh(d/(3*scale)),
                     d/(l+r+scale)],axis=-1)


@dataclass(frozen=True)
class MotorDecoder:
    scale_hz: float
    weights: tuple
    ridge: float = 0.01

    def __post_init__(self):
        if not math.isfinite(self.scale_hz) or self.scale_hz<=0:
            raise ValueError("invalid firing-rate scale")
        if len(self.weights)!=len(FEATURES) or not all(math.isfinite(w) for w in self.weights):
            raise ValueError("invalid decoder weights")
        if not math.isfinite(self.ridge) or self.ridge<=0:
            raise ValueError("invalid ridge strength")

    def predict(self,left,right):
        left,right=neural_rates({"left_hz":left,"right_hz":right})
        output=float(_features(left,right,self.scale_hz)@np.asarray(self.weights))
        return max(-1.0,min(1.0,output))

    def save(self,path):
        Path(path).write_text(json.dumps({
            "version":1,"features":list(FEATURES),"scale_hz":self.scale_hz,
            "weights":list(self.weights),"ridge":self.ridge,
            "target":"proportional steering; not RL",
            "inputs":"left_hz, right_hz only",
        },indent=2)+"\n")

    @classmethod
    def load(cls,path):
        d=json.loads(Path(path).read_text())
        if d.get("version")!=1 or d.get("features")!=list(FEATURES):
            raise ValueError("incompatible motor decoder")
        return cls(float(d["scale_hz"]),tuple(map(float,d["weights"])),float(d["ridge"]))


def fit_motor_decoder(rows, ridge=0.01):
    """Fit only rows explicitly labeled train; other rows cannot leak."""
    if not math.isfinite(ridge) or ridge<=0:
        raise ValueError("ridge must be positive")
    data=[r for r in rows if r["split"]=="train"]
    if len(data)<10:
        raise ValueError("at least 10 train samples are required")
    rates=np.asarray([neural_rates(r) for r in data],dtype=np.float64)
    target=np.asarray([float(r["teacher_steering"]) for r in data])
    if not np.all(np.isfinite(target)) or np.any(abs(target)>1):
        raise ValueError("invalid teacher targets")
    diff=np.abs(rates[:,1]-rates[:,0])
    nonzero=diff[diff>1e-9]
    if len(nonzero)<3:
        raise ValueError("insufficient nonzero left/right neural difference; inspect probe data")
    scale=max(float(np.median(nonzero)),1e-6)
    X=_features(rates[:,0],rates[:,1],scale)
    # Mean squared loss plus fixed L2 penalty; no fitted intercept.
    w=np.linalg.solve(X.T@X/len(X)+ridge*np.eye(X.shape[1]),X.T@target/len(X))
    return MotorDecoder(scale,tuple(map(float,w)),ridge)


class CalibratedBrain:
    """Duck-typed replacement for the steering adapter, with telemetry."""
    def __init__(self,brain,decoder):
        self.brain=brain
        self.decoder=decoder

    def reset(self):
        return self.brain.reset()

    def steer(self,error):
        # Exactly one original connectome call, using the same heading input.
        original=self.brain.steer(error)
        left,right=neural_rates(original)
        raw=float(original["steering"])
        if not math.isfinite(raw):
            raise ValueError("invalid original steering output")
        calibrated=self.decoder.predict(left,right)
        return {**original,"raw_steering":raw,"steering":calibrated,
                "calibrated_steering":calibrated}
