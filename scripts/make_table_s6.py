#!/usr/bin/env python3
"""
Supplementary Table S6 (revision, Reviewer 2 comment 9): grade-recovery accuracy by food
group, market, and reference grade, and accuracy reweighted to the products that carry no
declared FVL value (inverse-probability weighting), with 95% confidence intervals.

Run from the Nutrients folder: python "raw data/scripts/make_table_s6.py"
Reads raw data/data/ipw_stratified.json (ipw_stratified.py); writes Supplementary_Table_S6.docx
"""
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
import docx
from docx.shared import Pt, Cm
from docx.enum.section import WD_ORIENT

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
J = json.load(open(os.path.join(ROOT, "raw data", "data", "ipw_stratified.json"), encoding="utf-8"))
OPC = json.load(open(os.path.join(ROOT, "raw data", "data", "operator_paired_comparison.json"),
                     encoding="utf-8"))
c = lambda k: f"{int(k):,}"
f3 = lambda x: f"{x:.3f}"
MIN_N = 10
FM, ZS, OE = "Two-stage model", "Zero substitution", "Operator estimate"
CNAME = {"en:austria": "Austria", "en:belgium": "Belgium", "en:bulgaria": "Bulgaria", "en:france": "France",
         "en:germany": "Germany", "en:italy": "Italy", "en:portugal": "Portugal", "en:spain": "Spain"}


def ci(r):
    if r is None or r["n"] < MIN_N:
        return "-"
    return f"{f3(r['acc'])} ({f3(r['lo'])}-{f3(r['hi'])})"


def n_(r):
    return "0" if r is None else c(r["n"])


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
            r = cell.paragraphs[0].add_run(str(v)); r.font.size = Pt(size)
            r.bold = i == 0 or (len(row) > 1 and all(x == "" for x in row[1:]))


p = doc.add_paragraph(); r = p.add_run(
    "Table S6. Grade-recovery accuracy by food group, market, and reference grade, and reweighted to the products without an entered FVL value and against a reference sample of such products.")
r.bold = True

# ---- (a) stratified --------------------------------------------------------------------------
doc.add_paragraph(f"(a) Accuracy (95% CI) of the out-of-fold predictions of product-level "
                  f"{OPC['folds']}-fold cross-validation, for all {c(J['n_sample'])} products of the "
                  "modeling sample, by stratum.")
HEAD = ("Stratum", "All products, n", "Two-stage model", "FVL-dependent, n", "Two-stage model",
        "Zero substitution", "FVL-sensitive, n", "Two-stage model", "Operator estimate")
rows = [HEAD]
LAB = {"food_group": "Food group (first food group recorded)", "market": "Market (first market recorded)",
       "reference_grade": "Reference grade"}
for sn, title in LAB.items():
    rows.append((title,) + ("",) * (len(HEAD) - 1))
    for lv, row in J["stratified"][sn].items():
        a, d, s = row["all"], row["fvl_dependent"], row["zero_sensitive"]
        rows.append((lv, n_(a[FM]), ci(a[FM]), n_(d[FM]), ci(d[FM]), ci(d[ZS]),
                     n_(s[FM]), ci(s[FM]), ci(s[OE])))
table(rows)
doc.add_paragraph()

# ---- (b) IPW ---------------------------------------------------------------------------------
I = J["ipw"]
NA = ("en:united-states", "en:united-kingdom", "en:canada")
NA_T = sum(I["target_share_by_market"].get(m, 0) for m in NA)
NA_S = sum(J["stratified"]["market"][CNAME3]["all"][FM]["n"] for CNAME3 in ("United States", "United Kingdom", "Canada"))
sup = ", ".join(CNAME.get(m, m) for m in I["supported_markets"])
doc.add_paragraph("(b) Accuracy (95% CI) unweighted and reweighted by inverse-probability weighting to "
                  "two target populations: every eligible product of the snapshot without a declared FVL "
                  f"value (n = {c(I['full_target']['n_target'])}), and those of the markets with at least "
                  f"{I['support_threshold']} products in the modeling sample ({sup}; n = "
                  f"{c(I['supported_target']['n_target'])}).")
TG = (("full_target", "All products without a declared value"),
      ("supported_target", "Markets represented in the modeling sample"))
HB = ("Target population", "Subset", "Method", "Unweighted", "Reweighted")
rows = [HB]
SUB = (("all", "All products"), ("fvl_dependent", "FVL-dependent"), ("zero_sensitive", "FVL-sensitive"))
for k, lab in TG:
    R = I[k]
    for sk, sl in SUB:
        for arm in (FM, ZS, OE):
            if sk == "zero_sensitive" and arm == ZS:
                continue
            rows.append((lab, sl, arm, ci(R["unweighted"][sk][arm]), ci(R["weighted"][sk][arm])))
        dpd = R["weighted_paired_difference"][sk]
        if sk != "zero_sensitive":
            rows.append((lab, sl, "Two-stage model minus zero substitution", "",
                         f"+{f3(dpd['acc'])} (+{f3(dpd['lo'])} to +{f3(dpd['hi'])})"))
table(rows, 8)
doc.add_paragraph()

doc.add_paragraph("(c) Weighting diagnostics and covariate balance (population stability index, unweighted "
                  "-> reweighted).")
CV = {"market": "Market", "food_group": "Food group", "grade": "Published grade", "nova": "NOVA group",
      "lang": "Ingredient-text language"}
HC = ("Target population", "Products, sample; target", "Membership AUC", "Effective sample size",
      "Largest weight / mean") + tuple(CV.values()) + ("FVL-dependent share, unweighted -> reweighted",
                                                       "FVL-sensitive share, unweighted -> reweighted")
rows = [HC]
for k, lab in TG:
    R = I[k]; ws = R["weighted_share"]; b = R["balance"]
    rows.append((lab, f"{c(R['n_sample'])}; {c(R['n_target'])}", f3(R["auc_membership"]),
                 c(round(R["effective_sample_size"])), f"{R['weight_max_over_mean']:.1f}")
                + tuple(f"{b[v]['psi_unweighted']:.3f} -> {b[v]['psi_weighted']:.3f}" for v in CV)
                + (f"{f3(ws['unweighted_fvl_dependent'])} -> {f3(ws['fvl_dependent'])}",
                   f"{f3(ws['unweighted_zero_sensitive'])} -> {f3(ws['zero_sensitive'])}"))
table(rows, 7.5)
doc.add_paragraph()

# ---- (d) reference sample of products without a declared value ----------------------------------
VR = json.load(open(os.path.join(ROOT, "raw data", "data", "verification_results.json"), encoding="utf-8"))
ag = VR["agreement"]
doc.add_paragraph(f"(d) Reference sample of {VR['n_verified']} FVL-dependent products without a declared FVL value, "
                  "with the FVL value determined from the recorded ingredient statement in two independent passes "
                  f"(intraclass correlation {f3(ag['icc_2_1'])}; same FVL point band {100 * ag['band_agreement']:.1f}%; "
                  f"{ag['adjudicated_n']} adjudicated). Accuracy unweighted (Wilson 95% CI) and weighted to the "
                  "FVL-dependent products of the target population (stratified bootstrap 95% CI).")
wi = lambda x: f"{f3(x['acc'])} ({f3(x['wilson'][0])}-{f3(x['wilson'][1])})"
we = lambda x: f"{f3(x['est'])} ({f3(x['lo'])}-{f3(x['hi'])})"
sd = lambda x: f"{x['est']:+.3f} ({x['lo']:+.3f} to {x['hi']:+.3f})"
HD = ("Subset", "n", "Method", "Unweighted", "Weighted", "Two-stage model minus method, weighted",
      "FVL MAE, points")
rows = [HD]
for k, lab in (("fvl_dependent", "All (FVL-dependent)"), ("zero_sensitive", "FVL-sensitive"),
               ("supported_market", "Markets represented in the modeling sample"),
               ("unsupported_market", "Other markets")):
    R = VR[k]
    for arm in (FM, ZS, OE):
        if k == "zero_sensitive" and arm == ZS:
            continue
        rows.append((lab, c(R["n"]), arm, wi(R[arm]), we(R[arm]["weighted"]),
                     "" if arm == FM else sd(R[f"Two-stage model minus {arm}"]),
                     f"{R['fvl_mae']:.1f}" if arm == FM else (f"{R['fvl_mae_operator']:.1f}" if arm == OE else "")))
PA = VR["population_accuracy"]
rows.append(("All products without a declared value (FVL-invariant counted as correct)", "", FM, "", we(PA), "", ""))
rows.append(("All products without a declared value (FVL-invariant counted as correct)", "", ZS, "", we(PA[ZS]), "", ""))
rows.append(("All products without a declared value (FVL-invariant counted as correct)", "", OE, "", we(PA[OE]), "", ""))
table(rows, 7.5)
doc.add_paragraph()

notes = [
    "FVL-dependent: the grade at an FVL value of 0 differs from the grade at 100. FVL-sensitive: the "
    "reference grade differs from the grade at 0, so that zero substitution is wrong by definition and "
    "its accuracy, 0, is not shown. Operator estimate: the operator's ingredient-based FVL estimate "
    "through the same scorer, with zero where none is recorded.",
    f"Intervals: product-level percentile bootstrap, {c(J['bootstrap'])} resamples, fixed seed; "
    "for the reweighted estimates the weights are resampled with the corresponding products. A cell is shown as "
    f"'-' when it holds fewer than {MIN_N} products. Market and food group are the first recorded in "
    "the snapshot; 'No food group' includes the few alcoholic beverages.",
    "Weighting: logistic model of membership in the modeling sample against the target population, on "
    "market (twelve named markets, the rest pooled), food group, published grade, NOVA group, and "
    "ingredient-text language; weight (1 - p)/p for each product of the modeling sample, truncated at the "
    f"99th percentile and normalized to mean 1. In the full target, products from the United States, the "
    f"United Kingdom, and Canada form {100 * NA_T:.0f}% of the target but {NA_S} products of the modeling "
    "sample, so the weights cannot reproduce the target market distribution (market stability index after "
    f"weighting {I['full_target']['balance']['market']['psi_weighted']:.2f}); the second target is "
    "restricted to markets the sample supports, where every covariate is balanced (stability index "
    f"{max(v['psi_weighted'] for v in I['supported_target']['balance'].values()):.3f} or less).",
    "The weighting removes differences in the modeled covariates only. It assumes that, given those "
    "covariates, the relation between the label inputs and the FVL value is the same in products that "
    "carry an entered value and products that do not. Script: ipw_stratified.py (data: fetch_target_population.py).",
    "Reference sample (d): drawn by verification_sample.py from a seeded pool of the target population "
    "(fetch_verification_pool.py) in four strata of 75 (market represented in the modeling sample or not, by "
    "predicted FVL value of at most 40% or above it), weights proportional to the stratum size in the pool. The "
    "reference value was determined from the recorded ingredient statement under the 2023 definition by a "
    "generative AI tool, in two passes blinded to each other, to the model, and to the operator's estimate, not "
    "from package photographs by human raters; the operator's estimate reads the same ingredient statement. "
    "Script: verification_analysis.py (sheets: verification_ai_sheets.py).",
]
for s in notes:
    q = doc.add_paragraph(s); q.paragraph_format.space_after = Pt(3)
OUT = os.path.join(ROOT, "Supplementary_Table_S6.docx")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from revision_edits import rename_doc_runs
rename_doc_runs(doc)   # Reviewer 2, comment 11: "declared" -> "entered"
doc.save(OUT)
print("[written]", OUT)
