#!/usr/bin/env python3
"""
Supplementary Table S9 (revision, Reviewer 2 comment 12): repeated product-level and brand-grouped
cross-validation and nested cross-validation, with linear and multilingual-embedding comparators.

Run from the Nutrients folder: python "raw data/scripts/make_table_s9.py"
Reads raw data/data/cv_comparators.json (cv_comparators.py); writes Supplementary_Table_S9.docx
"""
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
import docx
from docx.shared import Pt, Cm
from docx.enum.section import WD_ORIENT

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
J = json.load(open(os.path.join(ROOT, "raw data", "data", "cv_comparators.json"), encoding="utf-8"))
f3 = lambda x: f"{x:.3f}"
sg = lambda x: f"{x:+.3f}"
c = lambda k: f"{int(k):,}"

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
    "Table S9. Repeated and nested cross-validation with linear and multilingual-embedding comparators.")
r.bold = True
ARMS = list(J["repeated"]["product-level"])
FIT = list(J["nested"])
for k, (sch, lab) in enumerate((("product-level", "Product-level folds, stratified by reference grade"),
                                ("brand-grouped", "Brand-grouped folds (no brand split between training and evaluation)"))):
    S = J["repeated"][sch]
    doc.add_paragraph(f"({'ab'[k]}) {lab}: {J['folds']}-fold cross-validation repeated {J['repeats']} times "
                      f"(all products n = {c(J['n'])}; FVL-dependent n = {c(J['n_fvl_dependent'])}; FVL-sensitive "
                      f"n = {c(J['n_fvl_sensitive'])}). Mean over repetitions (minimum–maximum).")
    rows = [("Method", "Accuracy, all", "Accuracy, FVL-dependent", "Accuracy, FVL-sensitive",
             "Minus category-mean imputation, FVL-dependent", "Minus two-stage gradient boosting, FVL-dependent",
             "FVL MAE, points")]
    for a in ARMS:
        x = S[a]
        mm = lambda v: f"{f3(v['mean'])} ({f3(v['min'])}–{f3(v['max'])})"
        dd = lambda key: (f"{sg(x[key]['mean'])} ({sg(x[key]['min'])} to {sg(x[key]['max'])})" if key in x else "")
        rows.append((a, mm(x["all"]), mm(x["fvl_dependent"]), mm(x["fvl_sensitive"]),
                     dd("minus Category-mean imputation: fvl_dependent"),
                     dd("minus Two-stage gradient boosting (reported): fvl_dependent"),
                     f"{x['fvl_mae']['mean']:.1f}" if "fvl_mae" in x else ""))
    table(rows)
    doc.add_paragraph()
doc.add_paragraph(f"(c) Nested cross-validation: brand-grouped {J['folds']}-fold outer loop; inside each outer training set, "
                  f"a brand-grouped {J['inner_folds']}-fold inner loop selected the hyperparameters by FVL-dependent "
                  "accuracy. The untuned configuration is scored on the same outer folds.")
rows = [("Method", "Grid searched", "Configuration selected (outer folds 1-5)", "Accuracy, all, tuned / untuned",
         "Accuracy, FVL-dependent, tuned / untuned", "Accuracy, FVL-sensitive, tuned / untuned")]
GRID = {"Two-stage gradient boosting (reported)": "leaves 15 or 63; trees 200 or 800",
        "Linear, TF-IDF": "ridge penalty 0.1, 1, 10, 100", "Multilingual embedding, linear": "ridge penalty 0.1, 1, 10, 100",
        "Multilingual embedding, boosting": "leaves 15 or 63; trees 200 or 800", "Direct linear classifier": "inverse penalty 0.1, 1, 10"}
for a in FIT:
    x = J["nested"][a]
    cfg = "; ".join(",".join(f"{k}={v}" for k, v in ch["config"].items()) for ch in x["chosen"])
    rows.append((a, GRID[a], cfg) + tuple(f"{f3(x['tuned'][k])} / {f3(x['untuned_same_folds'][k])}"
                                         for k in ("all", "fvl_dependent", "fvl_sensitive")))
table(rows)
notes = [
    "Two-stage arms estimate the FVL value and pass it, clipped to 0-100, to the official scorer; the direct linear "
    "classifier predicts the grade. Two-stage gradient boosting: LightGBM on the nutrients and the TF-IDF features of "
    "the ingredient statement, with the reported hyperparameters. Linear, TF-IDF: ridge regression on the standardized "
    "nutrients and the same TF-IDF features. Multilingual embedding: the ingredient statement encoded by the pretrained "
    f"sentence model {J['embedding_model']} (revision {J['embedding_revision'][:12]}; 384 dimensions; statements longer "
    "than 128 tokens truncated; no fine-tuning), with the nutrients, by ridge regression or LightGBM. Direct linear "
    "classifier: multinomial logistic regression on the standardized nutrients, the TF-IDF features, and the category "
    "flags. Embedding model: Reimers, N.; Gurevych, I. Making Monolingual Sentence Embeddings Multilingual Using "
    "Knowledge Distillation. In Proceedings of the 2020 Conference on Empirical Methods in Natural Language "
    "Processing (EMNLP), Online, 16–20 November 2020; pp. 4512–4525. https://doi.org/10.18653/v1/2020.emnlp-main.365. "
    "The TF-IDF vocabulary, the scaler, the category means, and the keyword rule are fitted on the training "
    "folds only. The operator's estimate is not fitted and is shown for reference.",
    "FVL-dependent: the grade at an FVL value of 0 differs from the grade at 100. FVL-sensitive: the reference grade "
    "differs from the grade at 0 (outcome-defined). Brand groups: related_products_audit.py. MAE, mean absolute error "
    "of the predicted FVL value. Script: cv_comparators.py (embeddings: embed_ingredients.py).",
]
for s in notes:
    q = doc.add_paragraph(s); q.paragraph_format.space_after = Pt(3)
OUT = os.path.join(ROOT, "Supplementary_Table_S9.docx")
doc.save(OUT)
print("[written]", OUT)
