#!/usr/bin/env python3
"""
Supplementary Table S8 (revision, Reviewer 2 comment 11): label noise in the entered FVL value.
(a) record check of 250 randomly drawn entered values against the ingredient statement;
(b) noise-injection sensitivity analysis.

Run from the Nutrients folder: python "raw data/scripts/make_table_s8.py"
Reads raw data/data/entered_value_check.json, raw data/data/noise_sensitivity.json
Writes Supplementary_Table_S8.docx
"""
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
import docx
from docx.shared import Pt, Cm
from docx.enum.section import WD_ORIENT

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "raw data", "data")
EC = json.load(open(os.path.join(DATA, "entered_value_check.json"), encoding="utf-8"))
NS = json.load(open(os.path.join(DATA, "noise_sensitivity.json"), encoding="utf-8"))
f3 = lambda x: f"{x:.3f}"
p1 = lambda x: f"{x:.1f}"

doc = docx.Document()
sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = sec.page_height, sec.page_width
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(1.5))
st = doc.styles["Normal"]; st.font.name = "Palatino Linotype"; st.font.size = Pt(9)


def table(rows, size=7.5):
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            cell = t.cell(i, j); cell.text = ""
            r = cell.paragraphs[0].add_run(str(v)); r.font.size = Pt(size); r.bold = i == 0


p = doc.add_paragraph(); r = p.add_run(
    "Table S8. Label noise in the entered FVL value: record check and noise-injection sensitivity analysis.")
r.bold = True
ag = EC["agreement"]
doc.add_paragraph(
    f"(a) Record check of {EC['n_drawn']} products drawn at random from the modeling sample. Reference: FVL value "
    f"determined from the recorded ingredient statement in two independent passes (intraclass correlation "
    f"{f3(ag['icc_2_1'])}; same FVL point band {100 * ag['band_agreement']:.1f}%; {ag['adjudicated_n']} adjudicated). "
    f"In the sample, {p1(EC['entry_pattern_sample']['zero_pct'])}% of entered values were exactly zero and "
    f"{p1(EC['entry_pattern_sample']['multiple_of_10_pct'])}% a multiple of ten.")
rows = [("Value compared with the reference", "Products", "n", "Mean absolute difference, points",
         "Median absolute difference", "Mean difference (value minus reference)", "Correlation",
         "Within 10 points, %", "25 points or more apart, %", "Same FVL point band, %",
         "Grade differs from the reference grade, n (%; 95% CI)")]
for lab, key in (("Entered value", "entered_vs_reference"), ("Operator's estimate", "operator_vs_reference")):
    for sk, sl in (("all", "All"), ("fvl_dependent", "FVL-dependent")):
        x = EC[key][sk]
        lo, hi = x["grade_differs_wilson"]
        rows.append((lab, sl, x["n"], p1(x["mean_abs_diff"]), p1(x["median_abs_diff"]), f"{x['mean_diff']:+.1f}",
                     f"{x['pearson_r']:.2f}", p1(x["within_10_pct"]), p1(x["diff_25_or_more_pct"]),
                     p1(x["same_band_pct"]), f"{x['grade_differs']} ({p1(x['grade_differs_pct'])}; {p1(lo)}-{p1(hi)})"))
table(rows)
e = EC["entered_vs_reference"]["all"]
doc.add_paragraph(f"Of the {e['grade_differs']} grades that differ, the entered value gave a more favorable grade for "
                  f"{e['grade_entered_more_favorable']} and a less favorable grade for {e['grade_entered_less_favorable']}.")
doc.add_paragraph()

SC = {"gauss5": "Gaussian error, SD 5 points", "gauss10": "Gaussian error, SD 10 points",
      "gauss20": "Gaussian error, SD 20 points", "round10": "Rounding to the nearest multiple of 10",
      "swap10": "10% of values replaced by the operator's estimate",
      "swap25": "25% of values replaced by the operator's estimate",
      "empirical": "Record-check differences (a) imposed again"}
c = NS["clean"]
doc.add_paragraph(
    f"(b) Noise injection on the held-out test set (n = {NS['n_test']:,}; FVL-dependent n = {NS['n_fvl_dependent_test']:,}). "
    f"Without perturbation, accuracy of the two-stage model was {f3(c['all']['model'])} (all) and "
    f"{f3(c['fvl_dependent']['model'])} (FVL-dependent), and its advantage over category-mean imputation among "
    f"FVL-dependent products {c['fvl_dependent']['model_minus_category_mean']:+.3f}. Values: mean over "
    f"{NS['repetitions']} repetitions (2.5th-97.5th percentile).")
rng = lambda x, sgn=False: (f"{x['mean']:+.3f} ({x['lo']:+.3f} to {x['hi']:+.3f})" if sgn
                            else f"{f3(x['mean'])} ({f3(x['lo'])}-{f3(x['hi'])})")
rows = [("Scenario", "Mean absolute perturbation, points", "Reference grades changed, %", "Perturbed",
         "Accuracy, all", "Accuracy, FVL-dependent", "Category-mean imputation, FVL-dependent",
         "Two-stage model minus category-mean imputation, FVL-dependent")]
for sc, lab in SC.items():
    if sc not in NS["scenarios"]:
        continue
    s = NS["scenarios"][sc]
    rc = s["reference_grade_changed"]
    for part, pl in (("train", "Training values"), ("test", "Reference values"), ("both", "Both")):
        x = s[part]
        rows.append((lab, p1(s["mean_abs_perturbation"]), f"{100 * rc['mean']:.1f}" if part != "train" else "",
                     pl, rng(x["all"]["model"]), rng(x["fvl_dependent"]["model"]),
                     rng(x["fvl_dependent"]["category_mean"]),
                     rng(x["fvl_dependent"]["model_minus_category_mean"], True)))
table(rows)
notes = [
    "Record check: products drawn by entered_value_check_sample.py (seed 42) from the modeling sample; the FVL value "
    "was determined from the recorded ingredient statement under the 2023 definition by a generative AI tool, in two "
    "passes blinded to each other, to the entered value, and to the operator's estimate, with the rules used for the "
    "reference sample of Table S6; products whose passes differed in FVL point band or by more than 10 points were "
    "adjudicated. The reference is read from the ingredient statement, as is the operator's estimate, and cannot "
    "detect an error the statement shares. 95% CI: Wilson. Script: entered_value_check_analysis.py.",
    "Noise injection: training values perturbed, estimator and category means refitted, scored against the reference "
    "grade of the values as entered; reference values perturbed, predictions of the unperturbed fit scored against "
    "the reference grade recomputed from the perturbed values; both, the two combined. Perturbed values are clipped to "
    "0-100. Rounding is deterministic and is run once. FVL-dependent: the grade at an FVL value of 0 differs from the "
    "grade at 100. Script: noise_sensitivity.py.",
]
for s in notes:
    q = doc.add_paragraph(s); q.paragraph_format.space_after = Pt(3)
OUT = os.path.join(ROOT, "Supplementary_Table_S8.docx")
doc.save(OUT)
print("[written]", OUT)
