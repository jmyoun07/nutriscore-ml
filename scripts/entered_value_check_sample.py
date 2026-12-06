#!/usr/bin/env python3
"""
Record check of entered FVL values (Reviewer 2, comment 11): sample.

Draws a simple random sample of 250 products from the modeling sample (entered FVL value
within 0-100), seed 42, and writes the product category and ingredient statement to batch
files for two independent passes that determine the FVL value from the ingredient statement
under the 2023 definition (rules: ../Entered_value_check/RULES.md, identical to those of the
reference sample of Comment 9). The passes see neither the entered value nor the operator's
estimate; both are kept in a key file read only by entered_value_check_analysis.py.

Run: python scripts/entered_value_check_sample.py
Reads data/declared_dataset.parquet
Writes ../Entered_value_check/input/batch_{1..5}.txt, data/entered_check_key.parquet
"""
import os, re, shutil, sys, hashlib
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd

RNG, N, PER = 42, 250, 50
D = "../Entered_value_check"
os.makedirs(f"{D}/input", exist_ok=True)
df = pd.read_parquet("data/declared_dataset.parquet")
df = df[df.fvl_declared.between(0, 100)].reset_index(drop=True)
rng = np.random.default_rng(RNG)
take = np.sort(rng.choice(len(df), size=N, replace=False))
S = df.iloc[take].reset_index(drop=True)
S["check_id"] = [f"E{i + 1:03d}" for i in range(N)]
S = S.iloc[rng.permutation(N)].reset_index(drop=True)      # batch order unrelated to row order
S["check_id"] = [f"E{i + 1:03d}" for i in range(N)]


def clean(t):
    t = re.sub(r"<[^>]+>", "", t or "")
    t = re.sub(r"\s+", " ", t).strip()
    head = t[:60]                       # the stored statement often repeats itself; keep one copy
    k = t.find(head, 1) if len(t) > 120 else -1
    if k > 0:
        t = t[:k].strip()
    return t[:2500]


for b in range(N // PER):
    with open(f"{D}/input/batch_{b + 1}.txt", "w", encoding="utf-8") as f:
        for _, r in S.iloc[b * PER:(b + 1) * PER].iterrows():
            cats = [c for c in (r.categories_tags if r.categories_tags is not None else [])][-3:]
            f.write(f"### {r.check_id}\nCategory: {', '.join(cats) or r.cat_leaf}\n"
                    f"Ingredients: {clean(r.ingredients_text)}\n\n")
shutil.copy("../Verification_sample/AI_assisted/RULES.md", f"{D}/RULES.md")
K = S[["check_id", "code", "fvl_declared", "fvl_operator_estimate", "owner", "country1"]]
K.to_parquet("data/entered_check_key.parquet", index=False)
print("sample", N, "of", len(df), "| key sha256",
      hashlib.sha256(open("data/entered_check_key.parquet", "rb").read()).hexdigest()[:12])
