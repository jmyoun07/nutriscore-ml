#!/usr/bin/env python3
"""
Update data/study_flow_audit.json after the FVL field-rule correction without
rescanning the snapshot (revision, Reviewer 1 comments 1-2).

The snapshot-wide stages (provenance counts, nutrient completeness, grade
availability, reference-grade agreement) do not involve the FVL value and are carried
over from the submitted audit (data/v1_submitted/study_flow_audit.json). The two
stages that do -- the admissible-range filter and the allocation of the modeling
sample -- are recomputed here by running the allocation section of
study_flow_audit.py verbatim on the corrected data/declared_dataset.parquet.

Run: python scripts/study_flow_local.py
"""
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

OUT = json.load(open("data/v1_submitted/study_flow_audit.json", encoding="utf-8"))
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "study_flow_audit.py"),
           encoding="utf-8").read()
head = src[:src.index("PARQUET =")]
RNG = 42
for line in head.splitlines():          # pick up module-level constants such as RNG
    if line.startswith("RNG"):
        exec(line)
tail = src[src.index("# ---- downstream allocation"):]
exec(tail)   # writes data/study_flow_audit.json with the recomputed allocation

df_all = pd.read_parquet("data/declared_dataset.parquet")
n_model = int(df_all.fvl_declared.between(0, 100).sum())
OUT = json.load(open("data/study_flow_audit.json", encoding="utf-8"))
OUT["cascade_declared"][-1]["n"] = n_model
OUT["cascade_declared"][-1]["label"] = "and a declared FVL value within 0-100"
OUT["single_criterion_losses"]["fvl_out_of_range"] = int(len(df_all) - n_model)
for s in OUT["cascade_declared"]:
    s["label"] = s["label"].replace("Manufacturer-declared", "Declared")
with open("data/study_flow_audit.json", "w", encoding="utf-8") as f:
    json.dump(OUT, f, indent=1)
print("[updated] cascade and single-criterion losses:", n_model, len(df_all) - n_model)
