"""Generate a static comparison from archived records, not a new evaluation."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from compare_recorded import main

rows = main()
labels = ["pi05_lora_n10", "pi05_lora_n10_sg11"]
suites = ["t1", "spatial", "omni_spatial", "omni_object", "omni_goal", "omni_10"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
for k, label in enumerate(labels):
    data = {r["suite"]: r for r in rows if r["model"] == label}
    for ax, metric in zip(axes, ["success_rate", "rms_cartesian_jerk"]):
        ax.bar([i + (k - .5) * .36 for i in range(len(suites))],
               [data[s][metric] for s in suites], .36,
               label=["LoRA + n10", "LoRA + n10 + SG11"][k])
for ax, title in zip(axes, ["Success rate (task mean)", "RMS Cartesian jerk (recorded units)"]):
    ax.set_title(title)
    ax.set_xticks(range(len(suites)), ["T1\n12 ep", "Texture\n20 ep", "Omni spatial\n14 ep", "Omni object\n14 ep", "Omni goal\n14 ep", "Omni long\n14 ep"], fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8)
axes[0].set_ylim(0, 1.1)
fig.suptitle("PARC preliminary round: archived local evaluations, single seed protocol")
out = Path(__file__).resolve().parents[1] / "figures"
out.mkdir(exist_ok=True)
fig.savefig(out / "smoothing-comparison.png", dpi=160)
plt.close(fig)
