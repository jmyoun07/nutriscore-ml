#!/usr/bin/env python3
"""
Figure 2: provenance of the fruit, vegetable, and legume (FVL) value across the
non-obsolete products of the pinned Open Food Facts snapshot.

Every count is read from data/study_flow_audit.json (the same audit that drives
Figure 1), and percentages are computed from those counts, so the figure cannot
drift from the audit or from Table 2.

Run: python make_provenance_figure.py [study_flow_audit.json] [out.jpg]
"""
import sys, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SRC = sys.argv[1] if len(sys.argv) > 1 else "data/study_flow_audit.json"
OUT = sys.argv[2] if len(sys.argv) > 2 else "fig2_provenance.jpg"
DPI = 300
WARM, NEUTRAL, INK, GRID = "#E07B39", "#B9C2CC", "#222831", "#E4E8EC"
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.edgecolor": INK,
                     "axes.linewidth": 0.8, "text.color": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.labelcolor": INK, "figure.dpi": DPI})

A = json.load(open(SRC, encoding="utf-8"))
pc = A["provenance_counts"]
total = {s["label"]: s["n"] for s in A["cascade_snapshot"]}["Non-obsolete food products"]
rows = [("Entered in product record", pc["declared"]),
        ("Estimated from ingredients", pc["estimate_from_ingredients"]),
        ("Imputed from category", pc["from_category"]),
        ("No FVL value", pc["absent"])]
assert sum(n for _, n in rows) == total, "provenance counts do not sum to the snapshot"

fig, ax = plt.subplots(figsize=(7.0, 3.6))
y = np.arange(len(rows))[::-1]
cnt = [n for _, n in rows]
ax.barh(y, cnt, color=[WARM] + [NEUTRAL] * 3, edgecolor=INK, linewidth=0.6, height=0.66, zorder=3)
ax.set_xscale("log"); ax.set_xlim(1e3, 3e7)
ax.set_yticks(y); ax.set_yticklabels([r for r, _ in rows])
ax.set_xlabel(f"Number of products (log scale); N = {total:,}")
ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0); ax.set_axisbelow(True)
for yi, n in zip(y, cnt):
    lab = f"{n:,} ({100 * n / total:.1f}%)"
    first = yi == y[0]
    if first:
        lab += "  leakage-free"
    ax.text(n * 1.3, yi, lab, va="center", ha="left", fontsize=9.5, color=WARM if first else INK,
            fontweight="bold" if first else "normal")
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(left=False)
fig.savefig(OUT, format="jpg", dpi=DPI, bbox_inches="tight", pad_inches=0.06, facecolor="white",
            pil_kwargs={"quality": 95})
print("[written]", OUT)
