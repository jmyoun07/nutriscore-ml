#!/usr/bin/env python3
"""
Supplementary Table S13 (revision, Reviewer 2 comment 16): direction of the FVL and grade errors across the
FVL-dependent population, and the hybrid rule under nutrient missingness drawn from the pooled pattern
distribution and from the distribution within each food group.

Run from the Nutrients folder: python "raw data/scripts/make_table_s13.py"
Reads raw data/data/fvl_error_direction.json (fvl_error_direction.py) and missingness_validation.json
(missingness_validation.py); writes Supplementary_Table_S13.docx
"""
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
import docx
from docx.shared import Pt, Cm
from docx.enum.section import WD_ORIENT

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "raw data", "data")
ED = json.load(open(os.path.join(D, "fvl_error_direction.json"), encoding="utf-8"))
MV = json.load(open(os.path.join(D, "missingness_validation.json"), encoding="utf-8"))
f1 = lambda x: f"{x:.1f}"
f2 = lambda x: f"{x:.2f}"
f3 = lambda x: f"{x:.3f}"
s2 = lambda x: ("+" if x >= 0 else "-") + f"{abs(x):.2f}"
s3 = lambda x: ("+" if x >= 0 else "-") + f"{abs(x):.3f}"
pc = lambda x: f"{100 * x:.1f}"
c = lambda k: f"{int(k):,}"

doc = docx.Document()
sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = sec.page_height, sec.page_width
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(1.5))
st = doc.styles["Normal"]; st.font.name = "Palatino Linotype"; st.font.size = Pt(9)


def heading(t):
    p = doc.add_paragraph(); r = p.add_run(t); r.bold = True


def table(rows, size=7.5):
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            cell = t.cell(i, j); cell.text = ""
            rr = cell.paragraphs[0].add_run(str(v)); rr.font.size = Pt(size); rr.bold = i == 0
    doc.add_paragraph()


heading("Table S13. Direction of the FVL and grade errors, and a hybrid of the two-stage model and the direct classifier under nutrient missingness.")

heading("(a) Signed FVL error and direction of grade errors.")
rows = [("Evaluation", "Population", "Estimator", "Products", "Signed FVL error, points (95% CI); median",
         "Estimate above / below the entered value, %", "Misgraded", "More favorable grade, %",
         "Less favorable grade, %", "More minus less favorable (95% CI)")]
POP = (("fvl_dependent", "FVL-dependent"), ("fvl_sensitive", "FVL-sensitive"),
       ("overestimation_exposed", "Overestimation-exposed"))
for ev in ("held-out test set", "product-level cross-validation", "brand-grouped cross-validation"):
    first = True
    for pk, pl in POP:
        for est in ("Two-stage model", "Operator estimate"):
            x = ED[ev][pk][est]; e = x["signed_fvl_error"]; d = x["more_minus_less_favorable"]
            rows.append((ev[0].upper() + ev[1:] if first else "", pl if est == "Two-stage model" else "", est,
                         c(x["n"]), f"{s2(e['est'])} ({s2(e['lo'])} to {s2(e['hi'])}); {s2(x['median_signed_fvl_error'])}",
                         f"{pc(x['share_over'])} / {pc(x['share_under'])}", c(x["misgraded"]),
                         pc(x["more_favorable"]["est"]), pc(x["less_favorable"]["est"]),
                         f"{s3(d['est'])} ({s3(d['lo'])} to {s3(d['hi'])})"))
            first = False
table(rows, 7)


def hybrid_panel(H, title):
    heading(title)
    t = H["selected_threshold"]
    rows = [("Method", "Accuracy", "QWK", "Misgraded by more than one grade, %", "Accuracy, FVL-sensitive",
             "Accuracy, no nutrient withheld", "Accuracy, one withheld", "Accuracy, two or more withheld")]
    for k, a in H["arms"].items():
        lab = k + (" (selected in the training partition)" if k == f"Hybrid, t = {t}" else "")
        rows.append((lab, f3(a["acc"]), f3(a["qwk"]), f1(100 * a["off1"]), f3(a["acc_sens"]),
                     f3(H["strata"]["0"][k]), f3(H["strata"]["1"][k]), f3(H["strata"]["2 or more"][k])))
    rows.append(("Products", "", "", "", "", c(H["strata"]["0"]["n"]), c(H["strata"]["1"]["n"]),
                 c(H["strata"]["2 or more"]["n"])))
    table(rows)
    rows = [("Paired difference in accuracy, selected hybrid", "Estimate (95% CI)")]
    for k, v in H["bootstrap"].items():
        rows.append((k[0].upper() + k[1:], f"{s3(v['point'])} ({s3(v['ci'][0])} to {s3(v['ci'][1])})"))
    rows.append(("Cross-validated accuracy in the training partition, t = 1 ... 7",
                 " / ".join(f3(v) for v in H["inner_cv_accuracy"].values())))
    table(rows)


hybrid_panel(MV["hybrid"], "(b) Hybrid rule, held-out test set, nutrients withheld by the pooled pattern "
                           "distribution (as in Table 7).")
G = MV.get("mar_food_group")
if G:
    hybrid_panel(G["hybrid"], "(c) Hybrid rule, held-out test set, nutrients withheld by the pattern "
                              "distribution of each product's food group.")
    heading("(d) Share of held-out products with at least one nutrient withheld, by food group, under the "
            "food-group patterns.")
    rows = [("Food group", "Withheld, %", "Pattern source")]
    for g, v in G["test_any_missing_by_group"].items():
        rows.append((g.replace("en:", "") if g != "(none)" else "Not assigned", f1(v), G["pattern_source"].get(g, "")))
    rows.append(("All (pooled patterns, as in Table 7)", f1(G["test_any_missing_pct_pooled"]), ""))
    rows.append(("All (food-group patterns)", f1(G["test_any_missing_pct"]), ""))
    table(rows)

notes = [
    "(a) Signed FVL error: the estimate minus the entered value, in percentage points; the operator's estimate "
    "is the ingredient-based value stored by Open Food Facts, scored only where stored and clipped to 0–100, as the model's estimates are. More or less favorable: "
    "the grade returned from the estimate is better or worse than the reference grade, as a share of all "
    "products of the row. By construction, an estimate can misgrade an overestimation-exposed product only by "
    "exceeding the entered value, and so only toward a more favorable grade; neither that stratum nor the "
    "FVL-sensitive subgroup alone indicates the direction of errors in the population. Intervals: bootstrap "
    f"({ED['bootstrap']:,} resamples) over groups of products linked by a near-identical ingredient statement "
    "or a shared packer code.",
    "(b, c) Hybrid, t = k: the two-stage model trained on complete panels is used when fewer than k of the six "
    "nutrients are withheld, and the direct classifier trained with missingness augmentation otherwise (t = 7: "
    "never switched). The threshold was selected by four-fold cross-validation within the training partition, "
    "with the pooled patterns; panel (c) applies the same threshold, and its last row repeats that selection. "
    "t = 1 and t = 2 are also shown. QWK, quadratic weighted kappa. "
    "Intervals: product-level bootstrap of the test set (2,000 resamples), as in Table 7.",
    "(c, d) Food-group patterns: each product's pattern is drawn from the joint pattern distribution of the "
    "products in its first-level Open Food Facts food group, among the products of the pinned snapshot that "
    "carry an ingredient statement; products without a food group draw from the distribution of the snapshot "
    "products without one, and the pooled distribution is used for a group holding fewer than 1,000 such "
    "products. The augmented arms were refitted on training products masked "
    "the same way. Scripts: fvl_error_direction.py, missingness_by_group.py, missingness_validation.py, "
    "make_table_s13.py.",
]
for s in notes:
    q = doc.add_paragraph(s); q.paragraph_format.space_after = Pt(3)
OUT = os.path.join(ROOT, "Supplementary_Table_S13.docx")
doc.save(OUT)
print("[written]", OUT)
