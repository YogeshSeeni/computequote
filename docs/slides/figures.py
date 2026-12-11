"""Charts for the demo slides, computed by the engine. Run from the repo root:

uv run --with matplotlib python docs/slides/figures.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from engine.validation import TOLERANCE, validate_all

OUT = "docs/slides/figs/"
BLUE, RED, GREY = "#4477aa", "#ee6677", "#bbbbbb"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

# Predicted / reported GPU-hours for every published run.
rows = validate_all()
fig, ax = plt.subplots(figsize=(4.3, 2.7))
ax.axvspan(1 - TOLERANCE, 1 + TOLERANCE, color=BLUE, alpha=0.12)
ax.axvline(1, color="#777777", lw=1)
for i, r in enumerate(rows):
    color = BLUE if r.within_tolerance else RED
    ax.plot([r.ratio], [i], "o", color=color, ms=7)
    ax.text(r.ratio + 0.04, i, f"{r.ratio:.2f}", va="center", fontsize=8, color=color)
ax.set(
    yticks=range(len(rows)),
    yticklabels=[r.run.name for r in rows],
    ylim=(len(rows) - 0.4, -0.6),
    xlim=(0, 1.6),
    xlabel="Predicted / reported GPU-hours",
)
ax.tick_params(left=False, labelsize=8)
fig.savefig(OUT + "validation.pdf", bbox_inches="tight")
n_within = sum(r.within_tolerance for r in rows)
print(f"validation: {n_within} of {len(rows)} within tolerance")
