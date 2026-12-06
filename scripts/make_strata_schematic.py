#!/usr/bin/env python3
"""
Schematic of the three FVL strata (Reviewer 2, comment 5): for three illustrative general
foods, the grade the official 2023 algorithm returns at every FVL value from 0 to 100,
computed with the scorer itself (FVL points at >40, >60, >80; grade cutoffs of the 2023
general-food table) from a fixed score at FVL = 0.

Run: PYTHONPATH=scripts python scripts/make_strata_schematic.py <out.jpg>
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from nutriscore_2023 import compute_grade_2023, TH, _points

OUT = sys.argv[1]
COL = {"a": "#038141", "b": "#85BB2F", "c": "#FECB02", "d": "#EE8100", "e": "#E63E11"}
TXT = {"a": "white", "b": "black", "c": "black", "d": "black", "e": "white"}


def grade(score0, fvl):
    return compute_grade_2023(score0 - _points(fvl, TH["fruits_vegetables_legumes"]), False, False, False)


# (label, score at FVL = 0, declared FVL, illustrative estimate or None)
ROWS = [("FVL-invariant", 25, 50, None),
        ("FVL-sensitive", 11, 55, None),
        ("Overestimation-\nexposed", 3, 20, 70)]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
fig, ax = plt.subplots(figsize=(6.3, 3.9), dpi=300)
xs = np.linspace(0, 100, 2001)
H, GAP = 0.55, 1.45
for k, (lab, s0, dec, est) in enumerate(ROWS):
    y = (len(ROWS) - 1 - k) * GAP
    g = [grade(s0, x) for x in xs]
    start = 0
    for i in range(1, len(xs) + 1):
        if i == len(xs) or g[i] != g[start]:
            x0, x1 = xs[start], xs[i - 1]
            ax.add_patch(Rectangle((x0, y - H / 2), max(x1 - x0, 0.4), H, color=COL[g[start]], lw=0))
            ax.text((x0 + x1) / 2, y, g[start].upper(), ha="center", va="center", fontsize=8,
                    fontweight="bold", color=TXT[g[start]])
            start = i
    gd, g0 = grade(s0, dec), grade(s0, 0)
    ax.plot(dec, y + H / 2 + 0.08, marker="v", color="black", ms=5, clip_on=False)
    ax.text(dec, y + H / 2 + 0.2, f"entered {dec}%: {gd.upper()}", ha="center", va="bottom", fontsize=6.5)
    ax.plot(0, y - H / 2 - 0.08, marker="^", color="black", ms=5, mfc="white", clip_on=False)
    note = ("zero substitution gives " + g0.upper() + (" (correct)" if g0 == gd else " (wrong)"))
    ax.text(1, y - H / 2 - 0.2, note, ha="left", va="top", fontsize=6.5)
    if est is not None:
        ge = grade(s0, est)
        ax.annotate("", xy=(est, y - H / 2 - 0.08), xytext=(dec, y - H / 2 - 0.08),
                    arrowprops=dict(arrowstyle="->", lw=0.8, color="black"))
        ax.text(est + 1, y - H / 2 - 0.2, f"overestimate {est}%: {ge.upper()} (wrong)", ha="left",
                va="top", fontsize=6.5)
    ax.text(-3, y, lab, ha="right", va="center", fontsize=7.5, fontweight="bold")
for t in (40, 60, 80):
    ax.axvline(t, color="0.35", lw=0.6, ls=(0, (3, 2)), zorder=0)
# bracket for the FVL-dependent population (rows 2 and 3)
yb0, yb1 = -H / 2, GAP + H / 2
ax.plot([103, 105, 105, 103], [yb1, yb1, yb0, yb0], color="black", lw=0.8, clip_on=False)
ax.text(106.5, (yb0 + yb1) / 2, "FVL-dependent", rotation=90, ha="left", va="center", fontsize=7.5,
        fontweight="bold")
ax.set_xlim(0, 100)
ax.set_ylim(-0.85, (len(ROWS) - 1) * GAP + 0.7)
ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.set_xlabel("FVL value (%); dashed lines mark the thresholds at 40%, 60%, and 80%")
ax.set_yticks([])
for s in ("left", "right", "top"):
    ax.spines[s].set_visible(False)
fig.subplots_adjust(left=0.2, right=0.92, top=0.96, bottom=0.14)
fig.savefig(OUT, dpi=300, pil_kwargs={"quality": 95})
print("[written]", OUT)
