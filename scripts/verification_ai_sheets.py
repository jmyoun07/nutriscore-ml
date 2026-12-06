#!/usr/bin/env python3
"""
AI-assisted reference values for the verified sample (Reviewer 2, comment 9).

Two independent passes (A and B) determined the FVL value of each main-sample product from the
recorded ingredient statement under the 2023 definition (Verification_sample/AI_assisted/RULES.md),
each blinded to the other, to the model, to the operator's estimate, and to the sealed key. This
script collects the two passes into sheets with the layout of the rater sheets, and writes an
adjudication sheet listing the products whose two values differ in FVL point band or by more than
10 points (the protocol's rule). Adjudicated values are entered in adjudication.tsv and copied in.

Run: python scripts/verification_ai_sheets.py
Reads ../Verification_sample/AI_assisted/rater{A,B}/batch_*.tsv, adjudication.tsv (if present)
Writes ../Verification_sample/AI_assisted/Verification_rater{A,B}.xlsx, Verification_adjudication.xlsx
"""
import glob, os, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd

D = "../Verification_sample/AI_assisted"
FV, OK = "FVL %, 2023 definition (0-100)", "Verifiable (Y/N)"
base = pd.read_excel("../Verification_sample/Verification_rater1.xlsx", dtype={"GTIN": str}).iloc[:, :11]
MAP = {"verifiable": OK, "reason_if_N": "If N: reason",
       "percentages_printed": "Percentages printed for FVL ingredients (all / some / none)",
       "fvl_ingredients_used": "FVL ingredients and amounts used (ingredient: % ; x2 if dried/concentrate)",
       "fvl_pct": FV, "confidence": "Confidence (high / medium / low)"}


def load(r):
    fs = sorted(glob.glob(f"{D}/rater{r}/*.tsv"))
    x = pd.concat([pd.read_csv(f, sep="\t", dtype=str, quoting=3).fillna("") for f in fs], ignore_index=True)
    x.columns = [c.strip() for c in x.columns]
    x["sample_id"] = x.sample_id.str.strip()
    assert x.sample_id.is_unique, f"rater {r}: duplicate IDs"
    x["fvl_pct"] = pd.to_numeric(x.fvl_pct.str.replace(",", ".").str.strip(), errors="coerce")
    x["verifiable"] = x.verifiable.str.strip().str.upper()
    bad = x[(x.verifiable == "Y") & (x.fvl_pct.isna() | (x.fvl_pct < 0) | (x.fvl_pct > 100))]
    assert bad.empty, f"rater {r}: invalid values {bad.sample_id.tolist()}"
    return x.set_index("sample_id")


def sheet(x):
    s = base.copy()
    for k, col in MAP.items():
        s[col] = s["Sample ID"].map(x[k]) if k in x else np.nan
    return s


A, B = load("A"), load("B")
main = base[base.List.str.startswith("main")]["Sample ID"]
for nm, x in (("A", A), ("B", B)):
    miss = set(main) - set(x.index)
    assert not miss, f"rater {nm}: {len(miss)} main products missing, e.g. {sorted(miss)[:5]}"
    sheet(x).to_excel(f"{D}/Verification_rater{nm}.xlsx", sheet_name="Verification", index=False)

band = lambda v: np.select([v > 80, v > 60, v > 40], [3, 2, 1], 0)
ids = [i for i in base["Sample ID"] if i in A.index and i in B.index
       and A.loc[i, "verifiable"] == "Y" and B.loc[i, "verifiable"] == "Y"]
a, b = A.loc[ids, "fvl_pct"].values, B.loc[ids, "fvl_pct"].values
need = ~((band(a) == band(b)) & (np.abs(a - b) <= 10))
NEED = pd.DataFrame({"sample_id": np.array(ids)[need], "A": a[need], "B": b[need],
                     "A_used": A.loc[np.array(ids)[need], "fvl_ingredients_used"].values,
                     "B_used": B.loc[np.array(ids)[need], "fvl_ingredients_used"].values})
NEED.to_csv(f"{D}/needs_adjudication.tsv", sep="\t", index=False)
print(f"both verifiable {len(ids)} (main and reserves rated); need adjudication {need.sum()}; "
      f"N by A {int((A.loc[main, 'verifiable'] == 'N').sum())}, by B {int((B.loc[main, 'verifiable'] == 'N').sum())}")

adj = sheet(A)
adj["Rater 1 FVL"] = adj["Sample ID"].map(A.fvl_pct)
adj["Rater 2 FVL"] = adj["Sample ID"].map(B.fvl_pct)
adj["Adjudicated FVL %"], adj["Adjudication note"] = np.nan, ""
af = f"{D}/adjudication.tsv"
if os.path.exists(af):
    J = pd.read_csv(af, sep="\t", dtype=str).fillna("").set_index("sample_id")
    J["fvl"] = pd.to_numeric(J.adjudicated_fvl, errors="coerce")
    adj["Adjudicated FVL %"] = adj["Sample ID"].map(J.fvl)
    adj["Adjudication note"] = adj["Sample ID"].map(J.note).fillna("")
    left = set(NEED.sample_id) - set(J.index[J.fvl.notna()])
    print("adjudicated", int(J.fvl.notna().sum()), "; still missing", len(left))
for c in list(MAP.values()):
    adj[c] = np.nan
adj.to_excel(f"{D}/Verification_adjudication.xlsx", sheet_name="Verification", index=False)
print("[written] rater A, rater B, adjudication sheets in", D)
