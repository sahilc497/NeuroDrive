"""Characterize real FlyBrain, then fit a rate-only supervised decoder."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.brain.adapter import BrainAdapter
from backend.rl.neural_decoder import fit_motor_decoder
from backend.rl.neural_probes import probe_sequences,collect_probe,summarize_probes

ROOT=Path(__file__).resolve().parents[1]


def write_csv(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output-dir",type=Path,default=ROOT/"results"/"phase85_motor")
    args=p.parse_args()
    out=args.output_dir.resolve()
    if out.exists():
        p.error("output directory already exists; choose a new --output-dir")
    out.mkdir(parents=True)
    brain=BrainAdapter()
    rows=[]
    for probe in probe_sequences():
        rows.extend(collect_probe(brain,probe))
        # Retain completed sequences even if a later brain call fails.
        write_csv(out/"neural_probes.csv",rows)
        print(f"{probe.split} | {probe.name} | {len(probe.errors)} calls | total {len(rows)}",flush=True)
    decoder=fit_motor_decoder(rows)
    decoder.save(out/"motor_decoder.json")
    for r in rows:
        r["calibrated_steering"]=decoder.predict(r["left_hz"],r["right_hz"])
    write_csv(out/"neural_probes.csv",rows)
    summary=summarize_probes(rows)
    write_csv(out/"phase85a_probe_summary.csv",summary)

    fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    data=[r for r in rows if r["split"]=="validation"]
    axes[0].scatter([r["heading_error_deg"] for r in data],
                    [r["right_hz"]-r["left_hz"] for r in data],
                    c="#087e99",s=20,alpha=.75)
    axes[0].axhline(0,color="#94a3b8",lw=1)
    axes[0].set(xlabel="Requested heading error (degrees)",
                ylabel="Right minus left firing rate (Hz)",
                title="Held-out probe sequences")
    axes[1].scatter([r["teacher_steering"] for r in data],
                    [r["original_steering"] for r in data],
                    color="#d97706",s=22,alpha=.65,label="Original adapter")
    axes[1].scatter([r["teacher_steering"] for r in data],
                    [r["calibrated_steering"] for r in data],
                    color="#00879a",s=22,alpha=.65,label="Learned rate decoder")
    axes[1].plot([-1,1],[-1,1],"--",color="#64748b",label="Exact teacher match")
    axes[1].set(xlabel="Proportional teacher steering",ylabel="Predicted steering",
                title="Held-out imitation accuracy",xlim=(-1.05,1.05),ylim=(-1.05,1.05))
    axes[1].set_aspect("equal")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.suptitle("NeuroDrive — supervised motor decoder calibration (open loop)")
    fig.savefig(out/"phase85a_neural_calibration.png",dpi=150)
    plt.close(fig)
    for row in summary:
        print(row)
    print("Decoder:",out/"motor_decoder.json")


if __name__=="__main__":
    main()
