#!/usr/bin/env python3
"""
Supplementary Table S14 (revision, Reviewer 2 comment 17): evaluation of the category-mean FVL feature as a
candidate predictor, with the text that explains why the feature was excluded. The material stood in the
main text as Section 3.9 and Table 8 and is summarized there in one paragraph.

Run from the Nutrients folder: python "raw data/scripts/make_table_s14.py"
Reads raw data/data/category_feature_audit.json (category_feature_audit.py); writes Supplementary_Table_S14.docx
"""
import json, os, re, sys
sys.stdout.reconfigure(encoding="utf-8")
import docx
from docx.shared import Pt, Cm

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CF = json.load(open(os.path.join(ROOT, "raw data", "data", "category_feature_audit.json"), encoding="utf-8"))
DI, ARM, DL, ATT, TR, FT = (CF["diagnostics"], CF["arms"], CF["deltas_vs_A0"], CF["attribution"],
                            CF["transport"], CF["feature_target_correlation"])
K0, K1, K2, K3 = ("A0 as published", "A1 leave-one-out", "A2 leave-one-out with shrinkage",
                  "A3 no category feature")
A0, A1, A2, A3 = (ARM[k] for k in (K0, K1, K2, K3))
c = lambda k: f"{int(k):,}"
f1 = lambda x: f"{x:.1f}"
f3 = lambda x: f"{x:.3f}"
sg3 = lambda x: ("+" if x >= 0 else "-") + f"{abs(x):.3f}"
m3 = lambda x: ("-" if x < 0 else "") + f"{abs(x):.3f}"
ci = lambda d: f"{sg3(d['delta'])}, 95% CI {m3(d['lo'])} to {m3(d['hi'])}"
d1, d2, d3, td = DL[K1], DL[K2], DL[K3], TR["delta_A1_minus_A0_fvl_sensitive"]

TEXT = [
    # construction and the training-to-deployment asymmetry
    f"The candidate feature is the mean entered FVL value of the training products in the product's leaf "
    f"category. For a training product, that mean includes the product's own value, which is the target. The "
    f"training partition held {c(DI['train_n'])} products spread over {c(DI['n_leaf_categories_training'])} "
    f"distinct leaf categories, so the categories are small: {c(DI['singleton_training_rows'])} training "
    f"products ({f1(DI['singleton_training_pct'])}%) were the only member of the leaf category, and for each of "
    f"those the feature equals the entered value the model is asked to predict. Averaged over all training "
    f"products, a product's own value carried a weight of {f3(DI['mean_self_weight'])} in its category mean, "
    f"with a median of {f3(DI['median_self_weight'])}. A held-out product contributes nothing to the mean it "
    f"receives, so the feature is more informative in training than in evaluation: its correlation with the "
    f"entered value was {f3(FT[K0]['train'])} in the training partition against {f3(FT[K0]['test'])} in the "
    f"held-out partition. The same gap would separate training from deployment.",
    # granularity
    f"The granularity of the leaf categories also leaves part of the evaluation population without a category "
    f"value. Of the {c(DI['test_n'])} held-out products, {DI['test_unseen_category']} "
    f"({f1(DI['test_unseen_pct'])}%) fell into a leaf category that does not occur in the training partition "
    f"and therefore received the training global mean of {f1(DI['training_global_mean'])} rather than a "
    f"category value, and another {DI['test_singleton_category']} ({f1(DI['test_singleton_pct'])}%) fell into a "
    f"category represented by a single training product. The feature is thus precise for the common categories "
    f"and absent or noisy across the long tail, which is the condition that would prevail on an independently "
    f"curated database.",
    # leakage-free constructions
    f"Three alternatives were fitted on the identical partition, seed, and remaining predictors (table below). "
    f"Removing the training product's own value from its category mean (leave-one-out) closed the "
    f"training-to-held-out correlation gap from {sg3(FT[K0]['gap'])} to {sg3(FT[K1]['gap'])} and did not lower "
    f"held-out performance: accuracy in the FVL-sensitive subgroup moved from {f3(A0['acc_fvl_sensitive'])} to "
    f"{f3(A1['acc_fvl_sensitive'])} (paired difference {ci(d1['fvl_sensitive'])}) and overall accuracy from "
    f"{f3(A0['acc_all'])} to {f3(A1['acc_all'])} ({ci(d1['all'])}). Shrinkage toward the global mean raised "
    f"FVL-sensitive accuracy further, to {f3(A2['acc_fvl_sensitive'])} ({ci(d2['fvl_sensitive'])}). Under the "
    f"France-to-non-French transport, the leave-one-out construction reached "
    f"{f3(TR[K1]['acc_fvl_sensitive'])} against {f3(TR[K0]['acc_fvl_sensitive'])} for the inclusive "
    f"construction, a paired difference of {ci(td)}, which includes the null. The within-training leak "
    f"therefore does not inflate held-out results, as held-out feature values never contain the product's own "
    f"value.",
    # removal
    f"Removing the feature altogether did not degrade the estimator; it improved it. Accuracy in the "
    f"FVL-sensitive subgroup rose from {f3(A0['acc_fvl_sensitive'])} to {f3(A3['acc_fvl_sensitive'])} "
    f"({ci(d3['fvl_sensitive'])}), overall accuracy from {f3(A0['acc_all'])} to {f3(A3['acc_all'])} "
    f"({ci(d3['all'])}), and the FVL mean absolute error fell from {f1(A0['fvl_mae'])} to {f1(A3['fvl_mae'])}. "
    f"The feature nonetheless remained the highest-attribution single predictor under every construction that "
    f"included it, accounting for {f1(ATT[K0]['gain_share_pct'])}% of total split gain in the inclusive "
    f"construction and {f1(ATT[K1]['gain_share_pct'])}% in the leave-one-out construction. Attribution and "
    f"usefulness are therefore not the same quantity here: the category mean is a compact restatement of "
    f"information the ingredient text already carries, and supplying it concentrates attribution without "
    f"adding predictive value.",
    # conclusion
    "The feature is therefore excluded on three counts: it leaks within training, it behaves differently at "
    "deployment, and it adds no predictive value. The estimator reported in the main text uses the nutrient "
    "vector and the ingredient text alone, which is the last row of the table. The category mean of the FVL "
    "value remains one of the deterministic imputation baselines, where it is a method under comparison rather "
    "than a predictor.",
]

ROWS = [("Construction of the category feature", "FVL MAE", "Accuracy, all", "Accuracy, FVL-sensitive",
         "Accuracy, FVL-dependent", "Correlation with the entered FVL value, training / held-out")]
for lab, k, ft in (("Inclusive: training category mean including the product's own value", K0, FT[K0]),
                   ("Leave-one-out: the product's own value removed from its category mean", K1, FT[K1]),
                   ("Leave-one-out shrunk toward the training global mean", K2, FT[K2]),
                   ("Category feature not used (the estimator reported in the main text)", K3, None)):
    a = ARM[k]
    ROWS.append((lab, f"{a['fvl_mae']:.2f}", f3(a["acc_all"]), f3(a["acc_fvl_sensitive"]),
                 f3(a["acc_fvl_dependent"]), f"{f3(ft['train'])} / {f3(ft['test'])}" if ft else "Not applicable"))

NOTE = (f"Held-out test set, n = {c(DI['test_n'])} (FVL-sensitive n = {c(A0['n_fvl_sensitive'])}, FVL-dependent "
        f"n = {c(A0['n_fvl_dependent'])}). The four constructions are fitted on the identical partition, seed and "
        "remaining predictors. Only the category feature differs across the four constructions; the "
        "training and held-out partitions, the random seed, the nutrient vector and the ingredient-text "
        "vocabulary are identical. Held-out feature values are the same in the first two constructions, as a "
        "held-out product never entered the training mean. The last column gives the Pearson correlation between "
        "the feature and the product's own entered FVL value, in the training partition and in the held-out "
        "partition; a gap between the two is the training-to-deployment asymmetry the construction introduces. "
        f"Shrinkage weight m = {CF['shrinkage_weight']:g}. Paired differences against the inclusive construction, "
        f"from a product-level bootstrap of {CF['bootstrap_resamples']:,} resamples, are given in the text above. "
        "Abbreviations: FVL, fruit, vegetable, and legume; MAE, mean absolute error. Scripts: "
        "category_feature_audit.py, make_table_s14.py.")

doc = docx.Document()
sec = doc.sections[0]
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(2))
st = doc.styles["Normal"]; st.font.name = "Palatino Linotype"; st.font.size = Pt(10)
p = doc.add_paragraph(); r = p.add_run(
    "Table S14. Evaluation of a category-mean FVL feature as a candidate predictor."); r.bold = True
for s in TEXT:
    q = doc.add_paragraph(s); q.paragraph_format.space_after = Pt(6)
t = doc.add_table(rows=len(ROWS), cols=len(ROWS[0])); t.style = "Table Grid"
for i, row in enumerate(ROWS):
    for j, v in enumerate(row):
        cell = t.cell(i, j); cell.text = ""
        rr = cell.paragraphs[0].add_run(v); rr.font.size = Pt(8.5); rr.bold = i == 0
q = doc.add_paragraph(NOTE); q.paragraph_format.space_before = Pt(4)
for run in q.runs:
    run.font.size = Pt(9)
allt = " ".join(TEXT + [NOTE] + [v for row in ROWS for v in row])
bad = re.findall(r"\b(we|our|us|they|their|them|themselves|published|earlier|submitted)\b", allt, flags=re.I)
assert not bad, bad
long_ = [s for s in re.split(r"(?<=[.;])\s+", " ".join(TEXT)) if len(s.split()) >= 60]
print("sentences of 60+ words:", len(long_))
OUT = os.path.join(ROOT, "Supplementary_Table_S14.docx")
doc.save(OUT)
print("[written]", OUT)
