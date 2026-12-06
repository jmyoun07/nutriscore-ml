#!/usr/bin/env python3
"""
Supplementary Table S7 (revision, Reviewer 2 comment 10): per-grade recall, precision, and F1
on the held-out test set, for all products and for the FVL-dependent products.

Run from the Nutrients folder: python "raw data/scripts/make_table_s7.py"
Reads raw data/data/per_grade_metrics.json (per_grade_metrics.py); writes Supplementary_Table_S7.docx
"""
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
import docx
from docx.shared import Pt, Cm
from docx.enum.section import WD_ORIENT

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
J = json.load(open(os.path.join(ROOT, "raw data", "data", "per_grade_metrics.json"), encoding="utf-8"))
c = lambda k: f"{int(k):,}"
f3 = lambda x: "-" if x != x else f"{x:.3f}"
ARMS = ["Two-stage model", "Category-mean imputation", "Zero substitution", "Direct classifier (D3)",
        "Operator estimate"]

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
    "Table S7. Per-grade recall, precision, and F1 of grade recovery.")
r.bold = True
for k, lab in (("all", "All held-out products"), ("fvl_dependent", "FVL-dependent held-out products")):
    R = J[k]
    doc.add_paragraph(f"({'a' if k == 'all' else 'b'}) {lab} (n = {c(R['n'])}). Recall with 95% CI; "
                      "precision; F1.")
    rows = [("Reference grade", "n") + tuple(ARMS)]
    for g, row in R["grades"].items():
        cells = []
        for a in ARMS:
            x = row[a]
            cells.append(f"R {f3(x['recall'])} ({f3(x['recall_lo'])}-{f3(x['recall_hi'])}); "
                         f"P {f3(x['precision'])}; F1 {f3(x['f1'])}")
        rows.append((g, c(row["n"])) + tuple(cells))
    rows.append(("Macro-averaged F1 (95% CI)", "") + tuple(
        f"{f3(R['macro_f1'][a]['est'])} ({f3(R['macro_f1'][a]['lo'])}-{f3(R['macro_f1'][a]['hi'])})" for a in ARMS))
    ed = R["error_direction"]
    rows.append(("Errors to a more favorable grade, %", "") + tuple(f"{100 * ed[a]['more_favorable']:.1f}" for a in ARMS))
    rows.append(("Errors to a less favorable grade, %", "") + tuple(f"{100 * ed[a]['less_favorable']:.1f}" for a in ARMS))
    rows.append(("Off by two grades or more, %", "") + tuple(f"{100 * ed[a]['off_by_2_or_more']:.1f}" for a in ARMS))
    table(rows)
    dm = R["macro_f1_difference_vs_category_mean"]
    doc.add_paragraph(f"Macro-averaged F1, two-stage model minus category-mean imputation: {dm['est']:+.3f} "
                      f"(95% CI {dm['lo']:+.3f} to {dm['hi']:+.3f}).")
notes = [
    "R, recall: share of the products of a reference grade that a method assigns to that grade. P, precision: "
    "share of the products a method assigns to a grade that have that reference grade. '-' marks a precision that "
    "is undefined because the method assigns no product to the grade (zero substitution never assigns grade A to an "
    "FVL-dependent product, since such a product reaches grade A only through its FVL value).",
    "FVL-dependent: the grade at an FVL value of 0 differs from the grade at 100. These products can be identified "
    "from the nutrient panel and category alone, unlike the FVL-sensitive subgroup, which is defined by the "
    "reference FVL value.",
    f"Intervals: product-level percentile bootstrap, {c(J['bootstrap'])} resamples, fixed seed. Script: "
    "per_grade_metrics.py (predictions: fvl_strata.py, operator_paired_comparison.py).",
]
for s in notes:
    q = doc.add_paragraph(s); q.paragraph_format.space_after = Pt(3)
OUT = os.path.join(ROOT, "Supplementary_Table_S7.docx")
doc.save(OUT)
print("[written]", OUT)
