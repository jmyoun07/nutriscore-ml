#!/usr/bin/env python3
"""
Supplementary Table S11 (revision, Reviewer 2 comment 14): the FoodData Central barcodes that also carry an
entered FVL value in Open Food Facts, one row per barcode.

Run from the Nutrients folder: python "raw data/scripts/make_table_s11.py"
Reads raw data/data/fdc_overlap_analysis.parquet and fdc_overlap.json (fdc_overlap.py); writes
Supplementary_Table_S11.docx
"""
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd
import docx
from docx.shared import Pt, Cm
from docx.enum.section import WD_ORIENT

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "raw data", "data")
r = pd.read_parquet(os.path.join(D, "fdc_overlap_analysis.parquet"))
O = json.load(open(os.path.join(D, "fdc_overlap.json"), encoding="utf-8"))
f1 = lambda x: "" if pd.isna(x) else f"{x:.1f}"
yn = lambda b: "Yes" if b else "No"

doc = docx.Document()
sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = sec.page_height, sec.page_width
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(1.2))
st = doc.styles["Normal"]; st.font.name = "Palatino Linotype"; st.font.size = Pt(9)
p = doc.add_paragraph(); x = p.add_run(
    "Table S11. FoodData Central barcodes with an entered FVL value in Open Food Facts.")
x.bold = True
rows = [("Item", "Barcode", "FDC description", "FDC category", "Modeling sample (partition)",
         "Complete FDC panel", "FVL, entered in OFF", "FVL, checked against the FDC statement", "FVL, model",
         "FVL, operator", "Grade: entered / checked / model / operator / zero")]
for _, q in r.iterrows():
    part = ("training" if q.in_training_partition else "held-out test") if q.in_modeling_sample else "No"
    gr = " / ".join(q[f"grade_{k}"] for k in ("entered_off", "checked", "model", "operator_off", "zero")) \
        if q.gradable else "Not computable"
    rows.append((q["item"], q.code_norm, str(q.description).title(), q.branded_food_category, part,
                 yn(q.gradable), f1(q.entered_off), f1(q.checked), f1(q.model), f1(q.operator_off), gr))
t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"
for i, row in enumerate(rows):
    for j, v in enumerate(row):
        cell = t.cell(i, j); cell.text = ""
        rr = cell.paragraphs[0].add_run(str(v)); rr.font.size = Pt(7); rr.bold = i == 0
fon = O["records_with_nutrients"]
notes = [
    "Overlap: every FDC Branded Foods record with at least one Nutri-Score nutrient (leading zeros of the barcode "
    "removed) matched against the "
    f"{O['entered_tag_products']:,} Open Food Facts (OFF) barcodes with an entered-value provenance tag. Counting "
    f"every FDC record with a barcode gives the same {O['all_records']['overlap_entered']}.",
    "FDC record: the most recent record of the barcode (latest available date, then highest FDC identifier). "
    "Complete FDC panel: energy, sugars, saturated fat, fat, sodium, fiber, and protein all reported; grades are "
    "computed on the FDC panel, with the keyword mapping of the FDC category to the Nutri-Score sub-tables "
    "(Section 2.5 of the article), and are not computable otherwise.",
    "FVL, entered in OFF: the value read by the extraction rule of Table S4; values entered under the "
    "fruits-vegetables-nuts field follow the earlier definition, which counted nuts, and one value (255) lies "
    "outside the admissible range. FVL, checked: the value the FDC ingredient statement supports under the 2023 "
    f"definition, determined in two blinded passes by a generative AI tool under the written rules of the "
    f"reference sample (mean of the two passes, which differed by "
    f"{O['passes_mean_abs_diff']:.1f} points on average; none required adjudication). FVL, model: the archived reported "
    "estimator applied to the FDC record; for products in the training partition, the model was fitted to the OFF "
    "entered value. FVL, operator: the ingredient-based estimate stored in OFF.",
    "Script: fdc_overlap.py (passes in FDC_overlap/), make_table_s11.py.",
]
for s in notes:
    q = doc.add_paragraph(s); q.paragraph_format.space_after = Pt(3)
OUT = os.path.join(ROOT, "Supplementary_Table_S11.docx")
doc.save(OUT)
print("[written]", OUT)
