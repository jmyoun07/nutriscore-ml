#!/usr/bin/env python3
"""
Where a reference grade exists (the declared-FVL development set), how many of the grade
changes the model makes relative to zero substitution are corrections, and how many
replace a correct grade with an incorrect one (Reviewer 1, comment 6). This is the
quantity that cannot be measured on FDC; it is reported for the development set only.

Run: python scripts/change_precision.py
Needs data/paired_predictions.parquet (operator_paired_comparison.py)
Writes data/change_precision.json
"""
import json
import pandas as pd

t = pd.read_parquet("data/paired_predictions.parquet")
OUT = {}
for key, label, mask in (("heldout", "held-out test set", t.in_reported_test_set),
                         ("cv", "product-level cross-validation", t.code.notna()),
                         ("brandcv", "brand-grouped cross-validation", t.code.notna())):
    d = t[mask]
    g = d[f"grade_from_model_{key}"]
    ch = g != d.grade_at_fvl_0
    n_ch = int(ch.sum())
    corr = int((ch & (g == d.reference_grade)).sum())
    zero_right = int((ch & (d.grade_at_fvl_0 == d.reference_grade)).sum())
    OUT[label] = dict(n=int(len(d)), changed=n_ch, changed_pct=100 * n_ch / len(d),
                      corrections=corr, corrections_pct=100 * corr / n_ch,
                      correct_replaced=zero_right, correct_replaced_pct=100 * zero_right / n_ch,
                      both_wrong=n_ch - corr - zero_right)
    print(label, OUT[label])
with open("data/change_precision.json", "w", encoding="utf-8") as fh:
    json.dump(OUT, fh, indent=1)
print("[written] data/change_precision.json")
