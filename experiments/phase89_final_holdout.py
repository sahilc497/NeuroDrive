"""Final frozen-policy, paired holdout. No training, tuning or seed selection."""
import argparse
import hashlib
import json
import math
import platform
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from backend.rl.ppo_protocol import FINAL_TEST_SEEDS, EvaluationCase, run_episode, summarize
from backend.rl.stress_suite import StressEvalEnv, NOISE_SIGMA_DEG, NOISE_LIMIT_DEG
from backend.rl.residual_control import ResidualSelector, RESIDUAL_LIMIT
from backend.rl.motor_benchmark import steering_action
from backend.simulation.lane_benchmark import ProportionalSteering
from experiments.phase86_evaluate_residual import COLORS, save_csv

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("final_clean", "final_heading_noise")
LABELS = ("proportional", "ppo", "flybrain_original", "flybrain_residual_ppo")
SUCCESS = "reached_and_stopped"
NOISE_STREAM = 8901


def cases():
    return [EvaluationCase(group, seed, "random")
            for group in GROUPS for seed in FINAL_TEST_SEEDS]


class HoldoutEnv(StressEvalEnv):
    """Same lane plant and Phase 8.7 measurement perturbation, new roads."""
    def reset(self, *, seed, options):
        if seed not in FINAL_TEST_SEEDS or options.get("case") != "random":
            raise ValueError("Only the reserved final random-road seeds are permitted")
        self.rng = np.random.default_rng(np.random.SeedSequence([int(seed), NOISE_STREAM]))
        self.errors = []
        obs, info = self.task.reset(np.random.default_rng(int(seed)), "random")
        return self._measure(obs, info)


def row_index(rows):
    expected = {(g, s, c) for g in GROUPS for s in FINAL_TEST_SEEDS for c in LABELS}
    index = {}
    for row in rows:
        key = (row["group"], row["seed"], row["controller"])
        if key in index or key not in expected:
            raise ValueError("Duplicate or unexpected episode: " + str(key))
        index[key] = row
    if set(index) != expected:
        raise ValueError("Final evaluation incomplete; no final summary")
    for seed in FINAL_TEST_SEEDS:
        keys = ("scenario", "lane_width", "initial_offset", "initial_heading_offset",
                "cruise_speed", "road_sha256")
        ref = index[(GROUPS[0], seed, LABELS[0])]
        for group in GROUPS:
            for label in LABELS:
                if any(index[(group, seed, label)][k] != ref[k] for k in keys):
                    raise ValueError("Road or reset mismatch for seed " + str(seed))
    return index


def compare_pairs(pairs, metadata):
    both = [(a,b) for a,b in pairs if a["status"] == b["status"] == SUCCESS]
    deltas = [b["rmse_centerline_error"] - a["rmse_centerline_error"] for a,b in both]
    return {**metadata,
            "paired_roads": len(pairs),
            "reference_successful": sum(a["status"] == SUCCESS for a,b in pairs),
            "comparison_successful": sum(b["status"] == SUCCESS for a,b in pairs),
            "reference_only_successful": sum(a["status"] == SUCCESS and b["status"] != SUCCESS for a,b in pairs),
            "comparison_only_successful": sum(a["status"] != SUCCESS and b["status"] == SUCCESS for a,b in pairs),
            "both_successful": len(both),
            "comparison_lower_rmse": sum(d < -1e-9 for d in deltas),
            "comparison_higher_rmse": sum(d > 1e-9 for d in deltas),
            "rmse_ties": sum(abs(d) <= 1e-9 for d in deltas),
            "mean_comparison_minus_reference_rmse_both_successful": round(mean(deltas), 6) if deltas else None,
            "mean_comparison_minus_reference_return_all_pairs": round(mean(b["episode_return"]-a["episode_return"] for a,b in pairs), 6),
            "reference_guard_stops": sum(a["guard_stop"] for a,b in pairs),
            "comparison_guard_stops": sum(b["guard_stop"] for a,b in pairs)}


def paired_summaries(rows):
    index = row_index(rows)
    noise = [compare_pairs([(index[(GROUPS[0], s, c)], index[(GROUPS[1], s, c)]) for s in FINAL_TEST_SEEDS],
                           {"controller": c, "reference": GROUPS[0], "comparison": GROUPS[1]})
             for c in LABELS]
    controllers = []
    for group in GROUPS:
        for ref in ("proportional", "flybrain_original"):
            for comparison in LABELS:
                if comparison == ref or (ref == "flybrain_original" and comparison != "flybrain_residual_ppo"):
                    continue
                controllers.append(compare_pairs(
                    [(index[(group,s,ref)], index[(group,s,comparison)]) for s in FINAL_TEST_SEEDS],
                    {"group": group, "reference": ref, "comparison": comparison}))
    return noise, controllers


def road_hash(sim):
    data = np.asarray(sim.road.points, dtype="<f8")
    return hashlib.sha256(data.tobytes()).hexdigest()


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def protocol_manifest():
    paths = [
        "results/phase83_ppo_seed7/ppo_final.zip",
        "results/phase86_hybrid_seed7/hybrid_final.zip",
        "results/phase86_hybrid_seed7/configuration.json",
        "backend/brain/adapter.py", "backend/rl/ppo_protocol.py", "backend/rl/stress_suite.py",
        "backend/rl/lane_task.py", "backend/rl/residual_control.py",
        "backend/rl/neural_decoder.py", "backend/rl/research_session.py",
        "backend/simulation/lane_benchmark.py", "backend/simulation/lane_controller.py",
        "backend/simulation/lane_guard.py", "backend/simulation/vehicle.py",
        "backend/simulation/geometry.py", "backend/simulation/road.py",
        "experiments/phase89_final_holdout.py",
    ]
    packages = {}
    for name in ("numpy","torch","stable-baselines3","gymnasium","matplotlib"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "phase": "8.9", "purpose": "final frozen-controller evaluation, not tuning",
        "seeds": list(FINAL_TEST_SEEDS), "controllers": list(LABELS), "groups": list(GROUPS),
        "expected_episodes": len(cases()) * len(LABELS),
        "road_distribution": "same random-road generator as training; distinct reserved seeds",
        "measurement_noise": {"nominal_sigma_deg": NOISE_SIGMA_DEG, "clip_deg": NOISE_LIMIT_DEG,
                              "independent_rng_tag": NOISE_STREAM,
                              "only_feature": "lookahead heading error", "other_features": "idealized"},
        "neural_state_reset_per_episode": True, "neural_rng_determinism_not_assumed": True,
        "ppo_deterministic_inference": True, "training": False,
        "max_steps": 180, "residual_magnitude_limit": RESIDUAL_LIMIT,
        "python": platform.python_version(), "package_versions": packages,
        "sha256": {p:hash_file(ROOT/p) for p in paths},
    }


def write_json(path, payload):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def draw_road(ax, sim, entries):
    left, right = sim.road.boundaries()
    ax.fill(*zip(*(list(left)+list(right)[::-1])), color="#e2e8f0")
    for side in (left,right):
        ax.plot(*zip(*side), color="#475569", lw=.9)
    ax.plot(*zip(*sim.road.points), "--", color="#64748b", lw=.8)
    for row, trace in entries:
        label = row["controller"]
        color = COLORS[label]
        ax.plot(*zip(*trace), color=color, lw=1.7, label=label,
                linestyle="--" if label=="proportional" else "-")
        ax.scatter(*trace[-1], c=color, s=26, marker="o" if row["status"]==SUCCESS else "x")
    ax.scatter(*entries[0][1][0], c="green", s=20, zorder=6)
    ax.scatter(sim.goal.x, sim.goal.y, c="black", marker="*", s=60, zorder=6)
    first = entries[0][0]
    ax.set_title(f"{first['scenario']} · {first['seed']}\n"
                 f"Reached: {sum(r['status']==SUCCESS for r,t in entries)}/4", fontsize=10)
    ax.set_aspect("equal", adjustable="datalim")
    ax.invert_yaxis()
    ax.grid(alpha=.2)


def evaluate(env, brain, ppo, hybrid_model, out, protocol):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Output directory is not empty; preserve previous results.")
    manifest = out/"phase89_protocol.json"
    progress = dict(protocol, status="in_progress", completed_episodes=0)
    write_json(manifest, progress)
    rows = []
    baseline = ProportionalSteering()
    hybrid = ResidualSelector(brain, hybrid_model)
    controllers = [
        ("proportional", baseline.reset, lambda o,i: steering_action(baseline,o,i)),
        ("ppo", lambda:None, lambda o,i: ppo.predict(o,deterministic=True)[0]),
        ("flybrain_original", brain.reset, lambda o,i: steering_action(brain,o,i)),
        ("flybrain_residual_ppo", hybrid.reset, hybrid.choose),
    ]
    total = len(cases())*len(controllers)
    try:
        # Do not discard or substitute an invalid reserved seed.
        env.set_noise(False)
        for seed in FINAL_TEST_SEEDS:
            _, info = env.reset(seed=seed, options={"case":"random"})
            clearance = info["body_clearance_lower_bound"]
            if not math.isfinite(clearance) or clearance <= 0:
                raise RuntimeError("Invalid initial clearance on reserved seed "+str(seed))
        for gi, group in enumerate(GROUPS):
            noisy = group == GROUPS[1]
            env.set_noise(noisy)
            fig, axes = plt.subplots(math.ceil(len(FINAL_TEST_SEEDS)/4), 4,
                                     figsize=(20, 4.6*math.ceil(len(FINAL_TEST_SEEDS)/4)),
                                     squeeze=False, constrained_layout=True)
            try:
                for idx, seed in enumerate(FINAL_TEST_SEEDS):
                    case = EvaluationCase(group, seed, "random")
                    order = controllers if (idx+gi)%2 == 0 else controllers[:2]+controllers[2:][::-1]
                    entries = []
                    for label, reset, choose in order:
                        reset()
                        row, trace = run_episode(env, case, label, choose)
                        if not env.errors or not all(math.isfinite(x) for x in env.errors):
                            raise RuntimeError("Invalid heading noise trace")
                        row["road_sha256"] = road_hash(env.task.sim)
                        row["heading_noise_nominal_sigma_deg"] = NOISE_SIGMA_DEG if noisy else 0.0
                        row["heading_noise_clip_deg"] = NOISE_LIMIT_DEG if noisy else 0.0
                        row["realized_heading_noise_rms_deg"] = round(float(np.sqrt(np.mean(np.square(env.errors)))),5)
                        residual = hybrid.applied if label == "flybrain_residual_ppo" else []
                        row["mean_abs_applied_residual"] = round(mean(residual),6) if residual else 0.0
                        row["max_abs_applied_residual"] = round(max(residual),6) if residual else 0.0
                        rows.append(row)
                        entries.append((row,trace))
                        save_csv(out/"phase89_holdout.csv",rows)
                        progress["completed_episodes"] = len(rows)
                        write_json(manifest,progress)
                        print(f"[{len(rows)}/{total}] {group} | {seed} | {label} | {row['status']} | "
                              f"RMSE {row['rmse_centerline_error']:.4f}",flush=True)
                    draw_road(axes.flat[idx],env.task.sim,entries)
                for ax in list(axes.flat)[len(FINAL_TEST_SEEDS):]:
                    ax.set_visible(False)
                axes.flat[0].legend(fontsize=7)
                fig.suptitle("NeuroDrive — Reserved holdout: "+("noisy headings" if noisy else "clean headings"))
                fig.savefig(out/("phase89_noisy.png" if noisy else "phase89_clean.png"),dpi=140)
            finally:
                plt.close(fig)
        noise, comparison = paired_summaries(rows)
        summary = summarize(rows)
        for item in summary:
            subset = [r for r in rows if r["controller"]==item["controller"] and r["group"]==item["group"]]
            item["mean_episode_abs_applied_residual"] = round(mean(r["mean_abs_applied_residual"] for r in subset),6)
            item["max_abs_applied_residual"] = max(r["max_abs_applied_residual"] for r in subset)
        save_csv(out/"phase89_holdout_summary.csv",summary)
        save_csv(out/"phase89_paired_noise_effect.csv",noise)
        save_csv(out/"phase89_paired_controller_effect.csv",comparison)
        progress["status"] = "complete"
        write_json(manifest,progress)
        print("\n===== FINAL HOLDOUT SUMMARY =====",flush=True)
        for item in summary:
            print(item,flush=True)
    except BaseException:
        progress["status"] = "incomplete"
        write_json(manifest,progress)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"results/phase89_final_holdout")
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Existing outputs; preserve them. Do not rerun to select favorable results.")
    from backend.rl.research_session import load_model, load_brain
    # Exact same trusted checkpoints used by Phase 8.8. No arbitrary model path.
    protocol = protocol_manifest()
    ppo = load_model("ppo")
    hybrid = load_model("flybrain_residual_ppo")
    env = HoldoutEnv()
    try:
        evaluate(env,load_brain(),ppo,hybrid,args.output_dir,protocol)
    finally:
        env.close()


if __name__ == "__main__":
    main()
