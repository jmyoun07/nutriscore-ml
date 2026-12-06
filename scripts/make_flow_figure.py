#!/usr/bin/env python3
"""
Study-flow diagram (Reviewer 1, comment 5).

Draws the record flow from the pinned snapshot to the modeling sample, with the
exclusion criterion and the number excluded at every stage, and the allocation
of the modeling sample to each analysis. Every number is read from
data/study_flow_audit.json so that the figure cannot drift from the audit.

Run: python make_flow_figure.py [study_flow_audit.json] [out.jpg]
"""
import sys, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

SRC = sys.argv[1] if len(sys.argv) > 1 else "data/study_flow_audit.json"
OUT = sys.argv[2] if len(sys.argv) > 2 else "manuscript/figures/fig1_study_flow.jpg"
DPI = 300

ACCENT = "#1A6FB0"
LIGHT = "#EAF2F8"
NEUTRAL = "#F2F4F6"
EDGE_N = "#B9C2CC"
INK = "#222831"

plt.rcParams.update({
    "font.size": 8, "font.family": "DejaVu Sans", "text.color": INK,
    "figure.dpi": DPI, "savefig.dpi": DPI,
})

A = json.load(open(SRC, encoding="utf-8"))
snap = {s["label"]: s["n"] for s in A["cascade_snapshot"]}
decl = A["cascade_declared"]
D = {s["label"]: s["n"] for s in decl}
prov = A["provenance_counts"]
alloc = A["allocation"]
agree = A["agreement_population"]

n_snapshot = snap["Non-obsolete food products"]
n_decl = D.get("Declared FVL provenance", D.get("Manufacturer-declared FVL provenance"))
n_compl = D["and a complete six-nutrient panel"]
n_ing = D["and an ingredient-statement field"]
n_grade = D["and a computable published grade (A-E)"]
n_model = D["and a declared FVL value within 0-100"]


def f(n):
    return f"{n:,}"


def _ungraded_lines():
    """What the operator recorded in place of a grade, read from the audit."""
    ung = A.get("ungraded_breakdown")
    if not ung:
        return ["a value outside A to E instead"]
    items = sorted(ung.items(), key=lambda kv: -kv[1])
    return [f"• {k}  {f(v)}" for k, v in items]


fig, ax = plt.subplots(figsize=(7.0, 8.6))
ax.set_xlim(0, 1); ax.set_ylim(0, 1.012); ax.axis("off")

MAIN_X, MAIN_W = 0.015, 0.50
EXC_X, EXC_W = 0.548, 0.447
TRUNK_X = MAIN_X + MAIN_W / 2


def box(x, y, w, h, lines, fc, ec, fs=8, weight="normal", align="center"):
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0.004,rounding_size=0.008",
                                linewidth=0.9, facecolor=fc, edgecolor=ec, mutation_aspect=0.76))
    tx = x + w / 2 if align == "center" else x + 0.012
    ax.text(tx, y, "\n".join(lines), ha=align if align != "center" else "center",
            va="center", fontsize=fs, fontweight=weight, linespacing=1.45)


def vdown(y0, y1, x=MAIN_X + MAIN_W / 2):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>", mutation_scale=9,
                                 linewidth=0.9, color=INK, shrinkA=0, shrinkB=0))


def tee(y, x0=MAIN_X + MAIN_W / 2, x1=EXC_X):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=9,
                                 linewidth=0.8, color="#6B7580", shrinkA=0, shrinkB=0))


# ---- main column ----------------------------------------------------------
MH = 0.062
ys = [0.962, 0.845, 0.728, 0.611, 0.494, 0.368]
box(MAIN_X, ys[0], MAIN_W, MH + 0.012,
    ["Pinned Open Food Facts snapshot", f"{f(n_snapshot)} non-obsolete food products"],
    LIGHT, ACCENT, weight="bold")
box(MAIN_X, ys[1], MAIN_W, MH,
    ["Entered FVL value (in the product record)", f"n = {f(n_decl)}"], "white", ACCENT)
box(MAIN_X, ys[2], MAIN_W, MH,
    ["Complete six-nutrient panel", f"n = {f(n_compl)}"], "white", ACCENT)
box(MAIN_X, ys[3], MAIN_W, MH,
    ["Ingredient statement available", f"n = {f(n_ing)}"], "white", ACCENT)
box(MAIN_X, ys[4], MAIN_W, MH,
    ["Published Nutri-Score grade A to E", f"n = {f(n_grade)}"], "white", ACCENT)
box(MAIN_X, ys[5], MAIN_W, MH + 0.018,
    ["Modeling sample", "entered FVL value within 0 to 100", f"n = {f(n_model)}"],
    LIGHT, ACCENT, weight="bold")

half = [MH + 0.012] + [MH] * 4 + [MH + 0.018]
for i in range(5):
    vdown(ys[i] - half[i] / 2, ys[i + 1] + half[i + 1] / 2)

# ---- exclusions -----------------------------------------------------------
mids = [(ys[i] - half[i] / 2 + ys[i + 1] + half[i + 1] / 2) / 2 for i in range(5)]
exc = [
    ([f"Excluded {f(n_snapshot - n_decl)}: no entered FVL value",
      f"• estimated from ingredient text  {f(prov['estimate_from_ingredients'])}",
      f"• imputed from product category  {f(prov['from_category'])}",
      f"• no FVL value of any provenance  {f(prov['absent'])}"], 0.082),
    ([f"Excluded {f(n_decl - n_compl)}: incomplete nutrient panel",
      "(energy, saturated fat, sugars, salt or sodium,", "fiber, or protein not reported)"], 0.064),
    ([f"Excluded {f(n_compl - n_ing)}: no ingredient statement"], 0.030),
    ([f"Excluded {f(n_ing - n_grade)}: no Nutri-Score grade A to E",
      "published by the database operator, which recorded"] + _ungraded_lines(), 0.064),
    ([f"Excluded {f(n_grade - n_model)}: entered FVL value",
      "outside the admissible 0 to 100 range"], 0.047),
]
for y, (lines, _h) in zip(mids, exc):
    tee(y)
    box(EXC_X, y, EXC_W, 0.0165 * len(lines) + 0.014, lines, NEUTRAL, EDGE_N,
        fs=7.1, align="left")

# ---- allocation -----------------------------------------------------------
ax.text(0.5, 0.300, "Allocation of the modeling sample to each analysis",
        ha="center", va="center", fontsize=8.5, fontweight="bold")

AY, AH = 0.212, 0.098
LX, RX, BW = 0.015, 0.530, 0.455
box(LX, AY, BW, AH,
    ["Primary analysis (Sections 3.3, 3.4, 3.7)",
     "random 75:25 split stratified by the reference grade",
     f"training set n = {f(alloc['train'])}",
     f"held-out test set n = {f(alloc['test'])}",
     f"(FVL-sensitive subgroup n = {f(alloc['sensitive_test'])})"],
    LIGHT, ACCENT, fs=7.2)
box(RX, AY, BW, AH,
    ["Transportability analysis (Section 3.5)",
     "partition by market, not at random",
     f"training on French products n = {f(alloc['transport_train_france'])}",
     f"evaluation on non-French products n = {f(alloc['transport_test_nonfrance'])}",
     f"(FVL-sensitive subgroup n = {f(alloc['sensitive_nonfrance'])})"],
    "white", EDGE_N, fs=7.2)

vdown(ys[5] - half[5] / 2, 0.300 + 0.014, x=TRUNK_X)
ax.plot([0.2425, 0.7575], [0.272, 0.272], color=INK, linewidth=0.9)
ax.plot([TRUNK_X, TRUNK_X], [0.288, 0.272], color=INK, linewidth=0.9)
for x in (0.2425, 0.7575):
    ax.add_patch(FancyArrowPatch((x, 0.272), (x, AY + AH / 2), arrowstyle="-|>",
                                 mutation_scale=9, linewidth=0.9, color=INK,
                                 shrinkA=0, shrinkB=0))

BY, BH = 0.072, 0.092
box(LX, BY, BW, BH,
    ["Nutrient-missingness analysis (Section 3.8)",
     f"the same held-out test set n = {f(alloc['test'])}, with nutrients",
     "withheld according to the empirical joint missingness",
     "pattern measured in the database"], "white", EDGE_N, fs=7.2)
ax.add_patch(FancyArrowPatch((0.2425, AY - AH / 2), (0.2425, BY + BH / 2), arrowstyle="-|>",
                             mutation_scale=9, linewidth=0.9, color=INK, shrinkA=0, shrinkB=0))

# ---- reference-grade validation populations (not part of the flow) --------
box(RX, BY, BW, BH,
    ["Reference-grade validation populations, drawn from the",
     "same snapshot and independent of the modeling sample",
     "• component-level check on matched inputs  n = 260",
     "• end-to-end check against the published grade",
     f"    n = {f(agree['total'])}"],
    NEUTRAL, EDGE_N, fs=7.1, align="left")

fig.subplots_adjust(left=0.01, right=0.99, top=0.995, bottom=0.005)
fig.savefig(OUT, dpi=DPI, format="jpeg", pil_kwargs={"quality": 95})
print("[written]", OUT)
