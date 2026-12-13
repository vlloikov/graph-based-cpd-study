"""Generate an illustration of the models (not an estimate of test performance)."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.45), sharex=True, sharey=True)
for ax, title, rho in zip(axes, ["До: независимость", "После: смесь ±0,95"],
                         [np.zeros(350), rng.choice([-0.95, 0.95], 350)]):
    z = rng.normal(size=(350, 2))
    y = rho*z[:,0] + np.sqrt(1-rho*rho)*z[:,1]
    ax.scatter(z[:,0], y, s=6, c="#252525", alpha=.52, edgecolors="none")
    ax.set(title=title, xlabel="X", xlim=(-3.5, 3.5), ylim=(-3.5, 3.5),
           xticks=[-3,0,3], yticks=[-3,0,3], aspect="equal")
    ax.grid(alpha=.15)
axes[0].set_ylabel("Y")
fig.text(.5,.015,"В обоих случаях теоретическая корреляция равна нулю",ha="center",fontsize=9)
fig.tight_layout(rect=(0,.06,1,1),pad=.35)
fig.savefig(Path(__file__).parent / "figure.png", dpi=250, bbox_inches="tight")
