#!/usr/bin/env python3
"""
Supplementary Data S1 (revision, Reviewer 1 comment 4): product-level paired values for
every product of the modeling sample -- declared FVL value, the operator's
ingredient-based estimate, the reported estimator's prediction (held-out, out-of-fold
product-level and out-of-fold brand-grouped), and the grade each gives.

Run from the Nutrients folder: python "raw data/scripts/make_data_s1.py"
Reads raw data/data/paired_predictions.parquet; writes Supplementary_Data_S1.xlsx
"""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
tab = pd.read_parquet(os.path.join(ROOT, "raw data", "data", "paired_predictions.parquet"))
DESC = [
    ("code", "Barcode of the product in the pinned Open Food Facts snapshot"),
    ("leaf_category", "Most specific category recorded"),
    ("market", "First market recorded"),
    ("brand", "First brand recorded"),
    ("declared_fvl", "Entered FVL value (%), as entered in the product record"),
    ("operator_estimate_fvl", "Operator's ingredient-based FVL estimate (%) stored in the snapshot; "
                              "empty where the operator recorded none (zero was then substituted); values above 100 are given as "
                              "stored and were clipped to 100 before any error was computed"),
    ("reference_grade", "Grade computed from the entered value by the version-pinned 2023 scorer"),
    ("grade_at_fvl_0", "Grade computed with an FVL value of 0"),
    ("grade_at_fvl_100", "Grade computed with an FVL value of 100"),
    ("stratum", "FVL-sensitive (zero substitution misgrades), overestimation-exposed, or "
                "FVL-invariant"),
    ("grade_from_operator_estimate", "Grade computed from the operator's estimate"),
    ("in_reported_test_set", "True for the 3,142 products of the reported held-out test set"),
    ("model_fvl_heldout", "Reported estimator, trained on the reported training partition "
                          "(held-out products only)"),
    ("grade_from_model_heldout", "Grade computed from model_fvl_heldout"),
    ("model_fvl_cv", "Out-of-fold prediction, product-level grade-stratified 4-fold "
                     "cross-validation"),
    ("grade_from_model_cv", "Grade computed from model_fvl_cv"),
    ("model_fvl_brandcv", "Out-of-fold prediction, brand-grouped grade-stratified 4-fold "
                          "cross-validation"),
    ("grade_from_model_brandcv", "Grade computed from model_fvl_brandcv"),
]
assert [d[0] for d in DESC] == list(tab.columns), list(tab.columns)
OUT = os.path.join(ROOT, "Supplementary_Data_S1.xlsx")
with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
    pd.DataFrame(DESC, columns=["column", "description"]).to_excel(xw, sheet_name="README", index=False)
    tab.to_excel(xw, sheet_name="paired_values", index=False)
print("[written]", OUT, len(tab), "rows")
