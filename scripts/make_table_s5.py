#!/usr/bin/env python3
"""
Supplementary Table S5 (revision, Reviewer 1 comment 3): overlap of closely related
products across the reported partition, and grouped cross-validation.

Run from the Nutrients folder: python "raw data/scripts/make_table_s5.py"
Reads raw data/data/related_products_audit.json; writes Supplementary_Table_S5.docx
"""
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
import docx
from docx.shared import Pt, Cm
from docx.enum.section import WD_ORIENT

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RP = json.load(open(os.path.join(ROOT, "raw data", "data", "related_products_audit.json"),
                    encoding="utf-8"))
c = lambda k: f"{int(k):,}"
f1 = lambda x: f"{x:.1f}"
f3 = lambda x: f"{x:.3f}"
sg = lambda x: ("+" if x >= 0 else "-") + f"{abs(x):.3f}"
FM, CMI, OPE, D3 = ("Full model (two-stage)", "Category-mean imputation", "Operator estimate",
                    "Direct classifier (D3)")
dk = lambda b: f"{FM} minus {b}"

OV = RP["overlap_reported_split"]
A_ROWS = [("Link to a training product", "Held-out products, n (%)",
           "FVL-sensitive held-out products, %")]
for k, lab in [("identical ingredient statement", "Identical ingredient statement"),
               ("near-identical ingredient statement (recipe family)",
                f"Same recipe family (cosine similarity >= {RP['similarity_threshold']:.2f})"),
               ("same brand", "Same brand (first brand recorded)"),
               ("same brand, any brand tag", "Same brand (any brand recorded)"),
               ("same packer code", "Same packer (establishment) code"),
               ("same packaging description", "Same packaging description (material and shape)"),
               ("any of recipe family, brand or packer", "Any of recipe family, brand or packer")]:
    A_ROWS.append((lab, f"{c(OV[k]['n'])} ({f1(OV[k]['pct'])})", f1(OV[k]["sensitive_pct"])))

LAB = {"product-level (ungrouped)": "Product-level (reference)",
       "recipe family": "Grouped by recipe family", "brand": "Grouped by brand",
       "packer": "Grouped by packer",
       "brand-grouped, recipe and packer purged": "Brand-grouped, recipe and packer links removed"}
ci = lambda r, a: f"{f3(r['acc'][a])} ({f3(r['acc_ci'][a][0])} to {f3(r['acc_ci'][a][1])})"
dci = lambda r, b: f"{sg(r['delta'][dk(b)])} ({sg(r['delta_ci'][dk(b)][0])} to {sg(r['delta_ci'][dk(b)][1])})"
B_ROWS = [("Cross-validation scheme", "Products evaluated, n; FVL-sensitive, n",
           "Full model, FVL-sensitive accuracy (95% CI)", "Category-mean imputation",
           "Operator estimate", "Direct classifier (D3)",
           "Full model minus category-mean (95% CI)", "Full model minus operator estimate (95% CI)",
           "Full model minus D3 (95% CI)", "Full model, overall accuracy", "FVL MAE, points")]
for k, lab in LAB.items():
    v = RP["cv"][k]; s = v["fvl_sensitive"]
    B_ROWS.append((lab, f"{c(v['n'])}; {c(s['n'])}", ci(s, FM), f3(s["acc"][CMI]),
                   f3(s["acc"][OPE]), f3(s["acc"][D3]), dci(s, CMI), dci(s, OPE), dci(s, D3),
                   f3(v["all"]["acc"][FM]), f1(v["fvl_mae_full"])))

doc = docx.Document()
sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = sec.page_height, sec.page_width
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(1.5))
st = doc.styles["Normal"]; st.font.name = "Palatino Linotype"; st.font.size = Pt(9)


def table(rows, size=8):
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            cell = t.cell(i, j); cell.text = ""
            r = cell.paragraphs[0].add_run(str(v)); r.font.size = Pt(size); r.bold = i == 0


p = doc.add_paragraph(); r = p.add_run(
    "Table S5. Overlap of closely related products and grouped cross-validation.")
r.bold = True
doc.add_paragraph(f"(a) Held-out products of the reported 75:25 partition (n = "
                  f"{c(OV['identical ingredient statement']['test_n'])}) with a related product "
                  f"in the training partition.")
table(A_ROWS, 8.5)
doc.add_paragraph()
doc.add_paragraph(f"(b) Grade-stratified {RP['folds']}-fold cross-validation, every arm refitted "
                  f"in each fold with unchanged hyperparameters; each product is evaluated once.")
table(B_ROWS, 7.5)
doc.add_paragraph()
g = RP["groups"]
notes = [
    "Recipe family: ingredient statements normalized (lower case; accents, digits, percentages "
    "and punctuation removed) and linked when the cosine similarity of the word "
    f"unigram-bigram TF-IDF vectors of the two statements is {RP['similarity_threshold']:.2f} or more; families are "
    f"the connected components ({c(g['recipe family']['n_groups'])} families; largest "
    f"{c(g['recipe family']['largest'])} products). Brand: first brands_tags entry "
    f"({c(g['brand']['n_groups'])} groups; largest {c(g['brand']['largest'])} products). "
    "Packer: shared emb_codes_tags entry, excluding forest-certification codes "
    f"({c(RP['fields_present']['packer'])} products carry one). Packaging descriptions "
    f"(packaging_tags) record material and shape, the most common being shared by "
    f"{c(RP['packaging_descriptions']['most_common_n'])} products, and were not used for grouping.",
    "Linking products through any of recipe family, any brand tag, or packer joins "
    f"{c(RP['all_keys_linked_largest_component'])} of the modeling sample into one component, "
    "which cannot be held out; the strictest scheme therefore uses brand-grouped folds and "
    "removes from each evaluation fold every product with a recipe-family or packer link to its "
    "training folds.",
    "Intervals: cluster bootstrap with "
    f"{c(RP['bootstrap'])} resamples of whole recipe-family-or-packer groups. The operator "
    "estimate is not fitted to these data, so its accuracy changes only with the products "
    "evaluated. Script: related_products_audit.py (data: fetch_related_meta.py).",
]
for s in notes:
    q = doc.add_paragraph(s); q.paragraph_format.space_after = Pt(3)
OUT = os.path.join(ROOT, "Supplementary_Table_S5.docx")
doc.save(OUT)
print("[written]", OUT)
