#!/usr/bin/env python3
"""
Study-flow audit: the exact record count at every stage from the raw snapshot to
the modeling sample and its allocation to each analysis, plus the denominator of
the end-to-end scorer-agreement figure.

Every stage below is a cumulative filter applied in the order the pipeline
applies it, so that the counts reconcile without residual. The predicates are
the same expressions used by extract_declared.py, provenance_split.py and
pilot_baseline.py; this script re-evaluates them in one pass so that each
intermediate size can be reported.

Run: python study_flow_audit.py [path/to/food.parquet]
Writes data/study_flow_audit.json
"""
import sys, json, os
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import duckdb
import numpy as np
import pandas as pd

PARQUET = sys.argv[1] if len(sys.argv) > 1 else "data/food.parquet"
RNG = 42
OUT = {}

con = duckdb.connect(); con.execute("PRAGMA threads=4")
if str(PARQUET).startswith('http'):
    con.execute('INSTALL httpfs; LOAD httpfs;')
try:
    con.execute("SET lambda_syntax='ENABLE_SINGLE_ARROW'")
except Exception:
    pass
try:
    con.execute("SET lambda_syntax='ENABLE_SINGLE_ARROW'")
except Exception:
    pass
src = f"read_parquet('{PARQUET}')"

def nut(n):
    return (f"list_extract(list_transform(list_filter(nutriments, x -> x.name='{n}'), "
            f"x -> x['100g']),1)")

DECL = ("(list_contains(misc_tags,'en:nutrition-fruits-vegetables-nuts') OR "
        " list_contains(misc_tags,'en:nutrition-fruits-vegetables-legumes'))")
EST = ("(list_contains(misc_tags,'en:nutrition-fruits-vegetables-legumes-estimate-from-ingredients') OR "
       " list_contains(misc_tags,'en:nutrition-fruits-vegetables-nuts-estimate-from-ingredients'))")
FC = ("(len(list_filter(misc_tags, x -> x LIKE 'en:nutrition-fruits-vegetables-%-from-category%'))>0)")
COMPLETE = (f"({nut('saturated-fat')} IS NOT NULL AND {nut('sugars')} IS NOT NULL AND "
            f"{nut('proteins')} IS NOT NULL AND {nut('fiber')} IS NOT NULL AND "
            f"(coalesce({nut('salt')}, {nut('sodium')})) IS NOT NULL AND "
            f"(coalesce({nut('energy-kj')}, {nut('energy-kcal')}, {nut('energy')})) IS NOT NULL)")
# entered value: legumes only when the 2023 computation tagged it as entered (see extract_declared.py)
FVLNUM = (f"(CASE WHEN list_contains(misc_tags,'en:nutrition-fruits-vegetables-legumes') "
          f"THEN {nut('fruits-vegetables-legumes')} ELSE {nut('fruits-vegetables-nuts')} END)")
# flattened ingredient text: ingredients_text is a LIST of per-language structs
ING_FLAT = ("coalesce(list_aggregate(list_transform(coalesce(ingredients_text, []), "
            "x -> coalesce(x.text,'')), 'string_agg', ' '),'')")

print("building the audit view ...", flush=True)
con.execute(f"""
CREATE OR REPLACE TEMP VIEW v AS
SELECT
  NOT coalesce(obsolete,false)                     AS keep_active,
  {COMPLETE}                                       AS complete_nutrients,
  {DECL}                                           AS prov_declared,
  ({EST})                                          AS prov_estimate,
  ({FC})                                           AS prov_from_category,
  (nutriscore_grade IN ('a','b','c','d','e'))      AS grade_computable,
  ({FVLNUM} IS NOT NULL)                           AS fvl_value_present,
  {FVLNUM}                                         AS fvl_value,
  (coalesce(len(ingredients_text),0) > 0)          AS ing_field_nonempty,
  (length({ING_FLAT}) > 3)                         AS ing_text_usable,
  (list_extract(countries_tags,1) IS NOT NULL AND
   list_extract(countries_tags,1) LIKE '%france%') AS is_france
FROM {src}
""")

n_rows = con.execute("SELECT count(*) FROM v").fetchone()[0]
print(f"snapshot rows: {n_rows:,}\n", flush=True)

def c(where):
    return con.execute(f"SELECT count(*) FROM v WHERE {where}").fetchone()[0]

# ---- cascade --------------------------------------------------------------
A = "keep_active"
stages = []
def stage(label, where, criterion):
    n = c(where)
    stages.append(dict(label=label, n=n, criterion=criterion))
    prev = stages[-2]["n"] if len(stages) > 1 else None
    drop = (prev - n) if prev is not None else None
    print(f"  {label:58} n={n:>11,}" + (f"   (-{drop:,})" if drop is not None else ""))
    return n

print("=== snapshot-level cascade (provenance accounting, Table 2) ===")
stage("Records in the pinned snapshot", "TRUE", "none")
stage("Non-obsolete food products", A, "obsolete records excluded")
stage("Complete six-nutrient panel", f"{A} AND complete_nutrients",
      "energy, saturated fat, sugars, salt or sodium, fiber, protein all reported")
stage("Complete panel and a non-absent FVL provenance",
      f"{A} AND complete_nutrients AND (prov_declared OR prov_estimate OR prov_from_category)",
      "FVL declared, estimated from ingredients, or imputed from category")
OUT["cascade_snapshot"] = stages

prov_counts = {
    "declared": c(f"{A} AND prov_declared"),
    "estimate_from_ingredients": c(f"{A} AND NOT prov_declared AND prov_estimate"),
    "from_category": c(f"{A} AND NOT prov_declared AND NOT prov_estimate AND prov_from_category"),
}
prov_counts["absent"] = (stages[1]["n"] - sum(prov_counts.values()))
OUT["provenance_counts"] = prov_counts
print("\n  provenance of the FVL value (priority-ordered, non-obsolete products):")
for k, v in prov_counts.items():
    print(f"    {k:28} {v:>11,}")

print("\n=== declared-FVL cascade to the modeling sample ===")
stages = []
stage("Manufacturer-declared FVL provenance", f"{A} AND prov_declared", "declared provenance tag present")
stage("and a complete six-nutrient panel", f"{A} AND prov_declared AND complete_nutrients",
      "complete nutrient panel")
stage("and an ingredient-statement field", f"{A} AND prov_declared AND complete_nutrients AND ing_field_nonempty",
      "ingredients_text field populated")
stage("and a computable published grade (A-E)",
      f"{A} AND prov_declared AND complete_nutrients AND ing_field_nonempty AND grade_computable",
      "nutriscore_grade in a..e (excludes not-applicable and unknown)")
stage("and a numeric declared FVL value",
      f"{A} AND prov_declared AND complete_nutrients AND ing_field_nonempty AND grade_computable "
      f"AND fvl_value_present",
      "declared FVL present as a value, not only as a provenance tag")
stage("and usable ingredient text (>3 characters)",
      f"{A} AND prov_declared AND complete_nutrients AND ing_field_nonempty AND grade_computable "
      f"AND fvl_value_present AND ing_text_usable",
      "flattened multilingual ingredient text longer than 3 characters")
stage("and a declared FVL value within 0-100",
      f"{A} AND prov_declared AND complete_nutrients AND ing_field_nonempty AND grade_computable "
      f"AND fvl_value_present AND ing_text_usable AND fvl_value BETWEEN 0 AND 100",
      "out-of-range FVL values excluded")
OUT["cascade_declared"] = stages

# non-exclusive attribution of the losses after the ingredient-statement stage
base = f"{A} AND prov_declared AND complete_nutrients AND ing_field_nonempty"
OUT["single_criterion_losses"] = {
    "grade_not_computable": c(f"{base} AND NOT grade_computable"),
    "fvl_tag_without_value": c(f"{base} AND NOT fvl_value_present"),
    "ingredient_text_too_short": c(f"{base} AND NOT ing_text_usable"),
    "fvl_out_of_range": c(f"{base} AND fvl_value_present AND NOT (fvl_value BETWEEN 0 AND 100)"),
}
print("\n  single-criterion losses from the ingredient-statement stage (not mutually exclusive):")
for k, v in OUT["single_criterion_losses"].items():
    print(f"    {k:32} {v:>8,}")

# what the database operator recorded instead of a grade, for the records the
# grade criterion removes
con.execute(f"""
CREATE OR REPLACE TEMP VIEW ungraded AS
SELECT coalesce(nutriscore_grade,'(not recorded)') AS g
FROM {src}
WHERE NOT coalesce(obsolete,false) AND {DECL} AND {COMPLETE}
  AND coalesce(len(ingredients_text),0) > 0
  AND nutriscore_grade NOT IN ('a','b','c','d','e') IS NOT FALSE
""")
ung = con.execute("SELECT g, count(*) c FROM ungraded GROUP BY g ORDER BY c DESC").fetchall()
OUT["ungraded_breakdown"] = {g: n for g, n in ung}
print("\n  published grade recorded for the excluded records:")
for g, n in ung:
    print(f"    {g:32} {n:>8,}")

# ---- end-to-end agreement denominator -------------------------------------
# The end-to-end agreement figure is computed over every non-obsolete product
# that carries a published grade and score together with the nutrients the
# scorer needs. Fiber is NOT an eligibility criterion there, because an
# unreported fiber value contributes zero fiber points under the operator's own
# convention; the two strata are therefore reported separately below.
print("\n=== denominator of the end-to-end scorer-agreement figure ===")
con.execute(f"""
CREATE OR REPLACE TEMP VIEW agree AS
SELECT (nutriscore_grade IN ('a','b','c','d','e') AND nutriscore_score IS NOT NULL
        AND {nut('sugars')} IS NOT NULL AND {nut('saturated-fat')} IS NOT NULL
        AND {nut('proteins')} IS NOT NULL
        AND (coalesce({nut('salt')}, {nut('sodium')})) IS NOT NULL
        AND (coalesce({nut('energy-kj')}, {nut('energy-kcal')}, {nut('energy')})) IS NOT NULL
       ) AS eligible,
       ({nut('fiber')} IS NOT NULL) AS fiber_reported
FROM {src} WHERE NOT coalesce(obsolete,false)
""")
a_all = con.execute("SELECT count(*) FROM agree WHERE eligible").fetchone()[0]
a_fib = con.execute("SELECT count(*) FROM agree WHERE eligible AND fiber_reported").fetchone()[0]
print(f"  published grade A-E, published score, scorer nutrients present: {a_all:,}")
print(f"    of which fiber also reported: {a_fib:,} ({100*a_fib/a_all:.1f}%)")
print(f"    of which fiber not reported : {a_all-a_fib:,} ({100*(a_all-a_fib)/a_all:.1f}%)")
OUT["agreement_population"] = dict(total=a_all, fiber_reported=a_fib,
                                   fiber_not_reported=a_all - a_fib)

# Agreement rate within each fiber stratum, so that the headline figure is not
# carried by the records for which fiber is simply assumed to be zero.
print("\n  scoring the agreement population by fiber availability ...", flush=True)
from nutriscore_2023 import (NutriInput as _NI, flags_from_categories as _flags,
                             compute_score_2023 as _score, compute_grade_2023 as _grade)
sql_ag = f"""
SELECT nutriscore_grade, categories_tags, coalesce(with_non_nutritive_sweeteners,0) AS sweet,
  coalesce({nut('energy-kj')}, {nut('energy')}, {nut('energy-kcal')} * 4.184) AS energy_kj,
  {nut('sugars')} AS sugars, {nut('saturated-fat')} AS satfat, {nut('fat')} AS fat,
  coalesce({nut('salt')}, {nut('sodium')} * 2.5) AS salt,
  {nut('fiber')} AS fiber, {nut('proteins')} AS proteins,
  coalesce({nut('fruits-vegetables-legumes')}, {nut('fruits-vegetables-nuts')},
           {nut('fruits-vegetables-legumes-estimate-from-ingredients')},
           {nut('fruits-vegetables-nuts-estimate-from-ingredients')}, 0) AS fvl
FROM {src}
WHERE NOT coalesce(obsolete,false)
  AND nutriscore_grade IN ('a','b','c','d','e') AND nutriscore_score IS NOT NULL
  AND {nut('sugars')} IS NOT NULL AND {nut('saturated-fat')} IS NOT NULL
  AND {nut('proteins')} IS NOT NULL
  AND (coalesce({nut('salt')}, {nut('sodium')})) IS NOT NULL
  AND (coalesce({nut('energy-kj')}, {nut('energy-kcal')}, {nut('energy')})) IS NOT NULL
"""
cur = con.execute(sql_ag)
GRD = "abcde"
strata = {"fiber_reported": [0, 0, 0], "fiber_not_reported": [0, 0, 0]}  # n, exact, within1
while True:
    batch = cur.fetchmany(200000)
    if not batch:
        break
    for r in batch:
        (off, cats, sweet, energy, sugars, satfat, fat, salt, fiber, prot, fvl) = r
        fl = _flags(cats, sweet)
        x = _NI(energy=energy, sugars=sugars, saturated_fat=satfat, fat=fat, salt=salt,
                fiber=fiber, proteins=prot, fvl=fvl, **fl)
        mine = _grade(_score(x)["score"], fl["is_beverage"], fl["is_water"],
                      fl["is_fat_oil_nuts_seeds"])
        k = "fiber_reported" if fiber is not None else "fiber_not_reported"
        s = strata[k]
        s[0] += 1
        if mine == off:
            s[1] += 1; s[2] += 1
        elif abs(GRD.index(mine) - GRD.index(off)) == 1:
            s[2] += 1
OUT["agreement_by_fiber"] = {}
tot = [0, 0, 0]
for k, (n, ex, w1) in strata.items():
    tot = [tot[i] + [n, ex, w1][i] for i in range(3)]
    OUT["agreement_by_fiber"][k] = dict(n=n, exact_pct=100*ex/max(n, 1),
                                        within1_pct=100*w1/max(n, 1))
    print(f"    {k:20} n={n:>10,}  exact={100*ex/max(n,1):.2f}%  within1={100*w1/max(n,1):.2f}%")
OUT["agreement_by_fiber"]["all"] = dict(n=tot[0], exact_pct=100*tot[1]/max(tot[0], 1),
                                        within1_pct=100*tot[2]/max(tot[0], 1))
print(f"    {'all':20} n={tot[0]:>10,}  exact={100*tot[1]/max(tot[0],1):.2f}%  "
      f"within1={100*tot[2]/max(tot[0],1):.2f}%")

# ---- downstream allocation ------------------------------------------------
print("\n=== allocation of the modeling sample ===")
from sklearn.model_selection import train_test_split
from nutriscore_2023 import NutriInput, flags_from_categories, compute_score_2023, compute_grade_2023

df = pd.read_parquet("data/declared_dataset.parquet")
n_extract = len(df)
df = df[df["fvl_declared"].between(0, 100)].reset_index(drop=True)
n_model = len(df)
print(f"  extract_declared.py output                   n={n_extract:,}")
print(f"  modeling sample (FVL within 0-100)           n={n_model:,}")

flags_list = [flags_from_categories(ct, sw) for ct, sw in zip(df["categories_tags"], df["sweet"])]
GR = "abcde"
def grade_of(i, fvl):
    r = df.iloc[i]; fl = flags_list[i]
    x = NutriInput(energy=r.energy_kj, sugars=r.sugars, saturated_fat=r.satfat, fat=r.fat,
                   salt=r.salt, fiber=r.fiber, proteins=r.proteins, fvl=float(fvl), **fl)
    return compute_grade_2023(compute_score_2023(x)["score"], fl["is_beverage"],
                              fl["is_water"], fl["is_fat_oil_nuts_seeds"])
idx = np.arange(n_model)
true_grade = np.array([grade_of(i, df.fvl_declared[i]) for i in idx])
grade0 = np.array([grade_of(i, 0.0) for i in idx])
sens = true_grade != grade0
tr, te = train_test_split(idx, test_size=0.25, random_state=RNG, stratify=true_grade)

is_fr = df.country1.fillna("").str.contains("france")
n_fr = int(is_fr.sum()); n_nonfr = int((~is_fr).sum())

print(f"  development split: train                     n={len(tr):,}")
print(f"  development split: held-out test             n={len(te):,}")
print(f"  FVL-sensitive in the modeling sample         n={int(sens.sum()):,} ({100*sens.mean():.1f}%)")
print(f"  FVL-sensitive in the held-out test set       n={int(sens[te].sum()):,}")
print(f"  transport analysis: France training          n={n_fr:,}")
print(f"  transport analysis: non-French evaluation    n={n_nonfr:,}")
print(f"  FVL-sensitive among non-French               n={int(sens[np.where(~is_fr.values)[0]].sum()):,}")

OUT["allocation"] = dict(
    extract_output=n_extract, modeling_sample=n_model,
    train=len(tr), test=len(te),
    sensitive_total=int(sens.sum()), sensitive_test=int(sens[te].sum()),
    transport_train_france=n_fr, transport_test_nonfrance=n_nonfr,
    sensitive_nonfrance=int(sens[np.where(~is_fr.values)[0]].sum()),
)
gd = pd.Series(true_grade).value_counts().reindex(list(GR)).fillna(0).astype(int)
OUT["grade_distribution_modeling_sample"] = {k: int(v) for k, v in gd.items()}
print("  reference-grade distribution: " + ", ".join(f"{k}={v:,}" for k, v in gd.items()))

with open("data/study_flow_audit.json", "w", encoding="utf-8") as f:
    json.dump(OUT, f, indent=1)
print("\n[written] data/study_flow_audit.json")
