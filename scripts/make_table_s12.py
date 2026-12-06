#!/usr/bin/env python3
"""
Supplementary Table S12 (revision, Reviewer 2 comment 15): grade-recovery accuracy by language of the
ingredient statement, with a language-transfer analysis and a multilingual-embedding sensitivity analysis.

Run from the Nutrients folder: python "raw data/scripts/make_table_s12.py"
Reads raw data/data/language_analysis.json (language_analysis.py); writes Supplementary_Table_S12.docx
"""
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
import docx
from docx.shared import Pt, Cm
from docx.enum.section import WD_ORIENT

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LA = json.load(open(os.path.join(ROOT, "raw data", "data", "language_analysis.json"), encoding="utf-8"))
f1 = lambda x: f"{x:.1f}"
f3 = lambda x: "" if x is None else f"{x:.3f}"
sg = lambda x: ("+" if x >= 0 else "-") + f"{abs(x):.3f}"
ci = lambda d: f"{sg(d['diff'])} ({f3(d['lo'])} to {f3(d['hi'])})" if d else ""
c = lambda k: f"{int(k):,}"
LN = LA["languages"]
TFA, EMA, EML = "TF-IDF, boosting (reported)", "Multilingual embedding, boosting", "Multilingual embedding, linear"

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


def share(d, l):
    if l != "other":
        return 100 * d.get(l, 0.0)
    return 100 * sum(v for k, v in d.items() if k not in ("fr", "es", "en"))


heading("Table S12. Grade-recovery accuracy by language of the ingredient statement, with a multilingual-embedding sensitivity analysis.")

heading("(a) Language of the ingredient statement, percent of products.")
CP = LA["composition"]
rows = [("Partition", "Products") + tuple(LN[l] for l in LN)]
for k, lab in (("training_partition", "Training partition of the reported split (text the reported vocabulary was fitted on)"),
               ("test_set", "Held-out test set"), ("modeling_sample", "Modeling sample")):
    rows.append((lab, c(CP[k]["n"])) + tuple(f1(share(CP[k]["share"], l)) for l in LN))
table(rows)

heading("(b) Reported held-out test set, by language.")
H = LA["held_out"]
A = ("Two-stage model", "Category-mean imputation", "Zero substitution", "Operator estimate")
rows = [("Language", "Products (FVL-dependent; FVL-sensitive)",
         "Accuracy, all: model / category mean / zero / operator",
         "Accuracy, FVL-dependent: model / category mean / zero / operator",
         "Accuracy, FVL-sensitive: model / category mean / zero / operator",
         "FVL MAE, points: model / operator",
         "FVL-dependent: model minus category mean (95% CI)", "FVL-dependent: model minus operator (95% CI)")]
for l, lab in (("all_languages", "All"),) + tuple(LN.items()):
    x = H[l]
    rows.append((lab, f"{c(x['n'])} ({c(x['n_fvl_dependent'])}; {c(x['n_fvl_sensitive'])})",
                 " / ".join(f3(x["all"][a]) for a in A), " / ".join(f3(x["fvl_dependent"][a]) for a in A),
                 " / ".join(f3(x["fvl_sensitive"][a]) for a in A),
                 f"{f1(x['fvl_mae']['Two-stage model'])} / {f1(x['fvl_mae']['Operator estimate'])}",
                 ci(x["Two-stage model minus Category-mean imputation"]["fvl_dependent"]),
                 ci(x["Two-stage model minus Operator estimate"]["fvl_dependent"])))
table(rows)

heading("(c) Out-of-fold predictions of the reported model under four-fold cross-validation (the predictions of "
        "Table S10 and Data S1), by language.")
rows = [("Cross-validation", "Language", "Products (FVL-dependent)", "Accuracy, all: model / operator",
         "Accuracy, FVL-dependent: model / operator", "FVL MAE, points: model / operator",
         "FVL-dependent: model minus operator (95% CI)")]
for k, lab in (("product_level_cv", "Product-level"), ("brand_grouped_cv", "Brand-grouped")):
    for i, (l, ll) in enumerate(LN.items()):
        x = LA[k][l]
        rows.append((lab if i == 0 else "", ll, f"{c(x['n'])} ({c(x['n_fvl_dependent'])})",
                     f"{f3(x['all']['Two-stage model'])} / {f3(x['all']['Operator estimate'])}",
                     f"{f3(x['fvl_dependent']['Two-stage model'])} / {f3(x['fvl_dependent']['Operator estimate'])}",
                     f"{f1(x['fvl_mae']['Two-stage model'])} / {f1(x['fvl_mae']['Operator estimate'])}",
                     ci(x["Two-stage model minus Operator estimate"]["fvl_dependent"])))
table(rows)

heading("(d) TF-IDF against the multilingual sentence embedding: every language in training (five-fold "
        "cross-validation, first repeat) and language transfer (fitted on French statements only).")
B = (TFA, EMA, EML, "Category-mean imputation", "Operator estimate")
rows = [("Evaluation", "Language", "Products (FVL-dependent)",
         "Accuracy, FVL-dependent: TF-IDF boosting / embedding boosting / embedding linear / category mean / operator",
         "Accuracy, all: TF-IDF boosting / embedding boosting / operator",
         "FVL MAE, points: TF-IDF boosting / embedding boosting",
         "FVL-dependent: embedding minus TF-IDF (95% CI)", "FVL-dependent: TF-IDF minus operator (95% CI)")]
for k, lab, langs in (("embedding_product-level", "Product-level cross-validation", ("all_languages",) + tuple(LN)),
                      ("embedding_brand-grouped", "Brand-grouped cross-validation", ("all_languages",) + tuple(LN)),
                      ("language_transfer", f"Fitted on the {c(LA['language_transfer']['n_train_french'])} products "
                                            "with a French statement", ("all_non_french", "es", "en", "other"))):
    for i, l in enumerate(langs):
        x = LA[k][l]
        ll = {"all_languages": "All", "all_non_french": "All non-French"}.get(l, LN.get(l))
        rows.append((lab if i == 0 else "", ll, f"{c(x['n'])} ({c(x['n_fvl_dependent'])})",
                     " / ".join(f3(x["fvl_dependent"][a]) for a in B),
                     " / ".join(f3(x["all"][a]) for a in (TFA, EMA, "Operator estimate")),
                     f"{f1(x['fvl_mae'][TFA])} / {f1(x['fvl_mae'][EMA])}",
                     ci(x[f"{EMA} minus {TFA}"]["fvl_dependent"]),
                     ci(x[f"{TFA} minus Operator estimate"]["fvl_dependent"])))
table(rows)

heading("(e) Coverage of the TF-IDF vocabulary, by language of the statement.")
V = LA["vocabulary_coverage"]
rows = [("Vocabulary", "Measure") + tuple(LN.values())]
for k, lab in (("reported_vocabulary", "Reported (training partition, all languages)"),
               ("french_only_vocabulary", "Fitted on French statements only")):
    rows.append((lab, "Statements matching no term, %") + tuple(f"{V[k][l]['zero_match_pct']:.2f}" for l in LN))
    rows.append(("", "Median matched terms per statement") + tuple(f"{V[k][l]['median_terms']:.0f}" for l in LN))
table(rows)

notes = [
    "Language: the language of the ingredient statement recorded by Open Food Facts; Other: every remaining "
    "language together, led by German and Italian. Model: the reported two-stage estimator (LightGBM on the "
    "nutrients and the TF-IDF features of the ingredient statement), whose FVL estimate is passed to the official "
    "2023 scorer; Operator: the ingredient-based FVL estimate stored by Open Food Facts, with zero substituted "
    "where none is stored and values above 100 clipped to 100; Embedding: the 384-dimensional sentence embedding of the statement from the pretrained "
    "multilingual model paraphrase-multilingual-MiniLM-L12-v2 (no fine-tuning; Table S9), in place of the TF-IDF "
    "features, with gradient boosting (reported configuration) or ridge regression. Machine translation of the "
    "statements was not performed; the embedding is the language-independent alternative.",
    "Reference: the grade from the entered FVL value. FVL-dependent: the grade at an FVL value of 0 differs from "
    "the grade at 100; FVL-sensitive: the reference grade differs from the grade at 0. Panels (c) and (d) use "
    "different folds, so their values for the reported model differ slightly: (c) gives the stored out-of-fold "
    "predictions of the four-fold cross-validation of Table S10 and Data S1, and in (d) every arm is refitted on "
    "the training folds only (vocabulary included), with the five folds of the first repeat of Table S9 (seed 0). "
    "In the language "
    "transfer, every arm, including the TF-IDF vocabulary and the category means, is fitted on the products with "
    "a French statement and evaluated on all others.",
    f"Intervals: paired bootstrap ({LA['bootstrap']:,} resamples) over groups of products linked by a "
    "near-identical ingredient statement or a shared packer code. MAE, mean absolute error of the FVL value against "
    "the entered value. Scripts: language_analysis.py, make_table_s12.py.",
]
for s in notes:
    q = doc.add_paragraph(s); q.paragraph_format.space_after = Pt(3)
OUT = os.path.join(ROOT, "Supplementary_Table_S12.docx")
doc.save(OUT)
print("[written]", OUT)
