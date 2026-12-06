#!/usr/bin/env python3
"""
Supplementary Table S10 (revision, Reviewer 2 comment 13): head-to-head comparison of the reported
two-stage estimator with the operator's own ingredient-based FVL estimator, by FVL mean absolute error,
grade accuracy, and quadratic weighted kappa, on every evaluation in which both are available.

Run from the Nutrients folder: python "raw data/scripts/make_table_s10.py"
Reads raw data/data/operator_paired_comparison.json (operator_paired_comparison.py) and
raw data/data/verification_results.json (verification_analysis.py); writes Supplementary_Table_S10.docx
"""
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
import docx
from docx.shared import Pt, Cm
from docx.enum.section import WD_ORIENT

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "raw data", "data")
OPC = json.load(open(os.path.join(D, "operator_paired_comparison.json"), encoding="utf-8"))
VR = json.load(open(os.path.join(D, "verification_results.json"), encoding="utf-8"))
f1 = lambda x: f"{x:.1f}"
f3 = lambda x: f"{x:.3f}"
sg = lambda x: ("+" if x >= 0 else "-") + f"{abs(x):.3f}"
sg1 = lambda x: ("+" if x >= 0 else "-") + f"{abs(x):.1f}"
c = lambda k: f"{int(k):,}"
pv = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"

doc = docx.Document()
sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = sec.page_height, sec.page_width
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(1.5))
st = doc.styles["Normal"]; st.font.name = "Palatino Linotype"; st.font.size = Pt(9)

p = doc.add_paragraph(); r = p.add_run(
    "Table S10. Comparison with the operator's ingredient-based FVL estimator by FVL mean absolute error, accuracy, and quadratic weighted kappa.")
r.bold = True

rows = [("Evaluation", "Products", "n", "FVL MAE, points: model / operator (difference, 95% CI)",
         "Accuracy: model / operator", "Accuracy difference (95% CI)", "QWK: model / operator",
         "QWK difference (95% CI)", "Correct by model only / operator only (exact McNemar p)")]
POP = (("all", "All"), ("fvl_dependent", "FVL-dependent"), ("fvl_sensitive", "FVL-sensitive"))
EV = (("held-out test set", "Reported held-out test set (entered value)"),
      ("product-level cross-validation", f"Product-level {OPC['folds']}-fold cross-validation, out of fold (entered value)"),
      ("brand-grouped cross-validation", f"Brand-grouped {OPC['folds']}-fold cross-validation, out of fold (entered value)"))
for key, lab in EV:
    for k, (pk, pl) in enumerate(POP):
        x = OPC["paired"][key][pk]
        rows.append((lab if k == 0 else "", pl, c(x["n"]),
                     f"{f1(x['mae_model'])} / {f1(x['mae_operator'])} ({sg1(x['mae_diff'])}, "
                     f"{sg1(x['mae_diff_ci'][0])} to {sg1(x['mae_diff_ci'][1])})",
                     f"{f3(x['acc_model'])} / {f3(x['acc_operator'])}",
                     f"{sg(x['delta'])} ({sg(x['delta_ci'][0])} to {sg(x['delta_ci'][1])})",
                     f"{f3(x['qwk_model'])} / {f3(x['qwk_operator'])}",
                     f"{sg(x['qwk_diff'])} ({sg(x['qwk_diff_ci'][0])} to {sg(x['qwk_diff_ci'][1])})",
                     f"{x['model_only']} / {x['operator_only']} ({pv(x['mcnemar_exact_p'])})"))
R = VR["fvl_dependent"]; Q = R["qwk_weighted"]
m, o, d = R["Two-stage model"]["weighted"], R["Operator estimate"]["weighted"], R["Two-stage model minus Operator estimate"]
rows.append(("Reference sample of products without an entered value (ingredient-derived reference; weighted)",
             "FVL-dependent", c(R["n"]),
             f"{f1(R['fvl_mae'])} / {f1(R['fvl_mae_operator'])} (unweighted)",
             f"{f3(m['est'])} / {f3(o['est'])}", f"{sg(d['est'])} ({sg(d['lo'])} to {sg(d['hi'])})",
             f"{f3(Q['grade_from_model']['est'])} / {f3(Q['op_grade']['est'])}",
             f"{sg(Q['model minus operator']['est'])} ({sg(Q['model minus operator']['lo'])} to "
             f"{sg(Q['model minus operator']['hi'])})", ""))
t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"
for i, row in enumerate(rows):
    for j, v in enumerate(row):
        cell = t.cell(i, j); cell.text = ""
        rr = cell.paragraphs[0].add_run(str(v)); rr.font.size = Pt(7.5); rr.bold = i == 0
notes = [
    "Model: the reported two-stage estimator (LightGBM on the nutrients and the TF-IDF features of the ingredient "
    "statement), whose FVL estimate is passed to the official 2023 scorer. Operator: the ingredient-based FVL "
    "estimate stored by Open Food Facts, passed to the same scorer, with zero substituted for the "
    f"{OPC['operator_grade_modeling_sample']['all']['n'] - OPC['operator_grade_modeling_sample']['all']['n_with_estimate']} "
    "products of the modeling sample for which none is stored; stored values above 100 are clipped to 100, as "
    "the model's estimates are, before the FVL error is computed. The operator's estimate is not fitted to these "
    "data, so it is the same in every evaluation; only the evaluated products differ.",
    "Reference: in the first three evaluations, the grade from the entered FVL value; in the reference sample, the "
    "grade from the FVL value derived from the recorded ingredient statement (Section 2.5 of the article), which is "
    "read from the same statement as the operator's estimate and may favor it. All: all products of the evaluation; "
    "FVL-dependent: the grade at an FVL value of 0 differs from the grade at 100 (identifiable without the FVL "
    "value); FVL-sensitive: the reference grade differs from the grade at 0 (outcome-defined).",
    f"Intervals: paired cluster bootstrap ({OPC['bootstrap']:,} resamples) over groups of products linked by a "
    "near-identical ingredient statement or a shared packer code; in the reference sample, a bootstrap stratified "
    "by sampling stratum, with accuracy and QWK weighted to the FVL-dependent products of the target population. "
    "QWK, quadratic weighted kappa of the five grades. MAE, mean absolute error of the FVL value against the "
    "reference value. Scripts: operator_paired_comparison.py, verification_analysis.py, make_table_s10.py.",
]
for s in notes:
    q = doc.add_paragraph(s); q.paragraph_format.space_after = Pt(3)
OUT = os.path.join(ROOT, "Supplementary_Table_S10.docx")
doc.save(OUT)
print("[written]", OUT)
