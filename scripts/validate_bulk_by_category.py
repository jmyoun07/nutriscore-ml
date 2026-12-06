#!/usr/bin/env python3
"""
Category-specific breakdown of the end-to-end reference-grade validation
(Reviewer 1, comment 3).

validate_bulk_v2.py reports the overall agreement between the version-pinned
scorer and the grade published by the database operator, together with mismatch
counts by category. This script adds the denominators, so that an agreement RATE
can be reported for each Nutri-Score category class, and localizes every
disagreement to one of two causes:

  category routing or grade cutoff : the recomputed score equals the published
                                     score but the grade differs
  input derivation                 : the recomputed score differs from the
                                     published score

It also reports agreement within the slice where the FVL value is
grade-determining, which is the slice that matters for the model evaluation and
the one the reviewer identifies as the concern for beverages.

No sampling is applied: every eligible product in the pinned snapshot is scored.

Run: PYTHONPATH=scripts python scripts/validate_bulk_by_category.py <food.parquet> [out.json]
"""
import sys, json
from collections import defaultdict
import duckdb
from nutriscore_2023 import (NutriInput, flags_from_categories,
                             compute_score_2023, compute_grade_2023)

sys.stdout.reconfigure(encoding="utf-8")
PARQUET = sys.argv[1] if len(sys.argv) > 1 else "data/food.parquet"
OUTJSON = sys.argv[2] if len(sys.argv) > 2 else "data/validate_bulk_by_category.json"
GRADES = "abcde"
G2I = {g: i for i, g in enumerate(GRADES)}

con = duckdb.connect()
con.execute("PRAGMA threads=4")
con.execute("PRAGMA memory_limit='6GB'")
# DuckDB 2.0 deprecated the single-arrow lambda used by the other scripts in this
# repository; keep the same SQL working on both old and new engines.
try:
    con.execute("SET lambda_syntax='ENABLE_SINGLE_ARROW'")
except Exception:
    pass


def nut(name):
    return (f"list_extract(list_transform(list_filter(nutriments, x -> x.name='{name}'), "
            f"x -> x['100g']),1)")


sql = f"""
SELECT
    nutriscore_grade, nutriscore_score, categories_tags,
    coalesce(with_non_nutritive_sweeteners,0) AS sweet,
    {nut('energy-kj')} AS energy_kj, {nut('energy-kcal')} AS energy_kcal,
    {nut('energy')} AS energy_any,
    {nut('sugars')} AS sugars, {nut('saturated-fat')} AS satfat, {nut('fat')} AS fat,
    {nut('salt')} AS salt, {nut('sodium')} AS sodium,
    {nut('fiber')} AS fiber, {nut('proteins')} AS proteins,
    {nut('fruits-vegetables-legumes')} AS fvl_leg_final,
    {nut('fruits-vegetables-nuts')} AS fvl_nut_final,
    {nut('fruits-vegetables-legumes-estimate-from-ingredients')} AS fvl_leg_est,
    {nut('fruits-vegetables-nuts-estimate-from-ingredients')} AS fvl_nut_est
FROM read_parquet('{PARQUET}')
WHERE NOT coalesce(obsolete,false)
  AND nutriscore_grade IN ('a','b','c','d','e')
  AND nutriscore_score IS NOT NULL
  AND {nut('sugars')} IS NOT NULL AND {nut('saturated-fat')} IS NOT NULL
  AND {nut('proteins')} IS NOT NULL
  AND ({nut('salt')} IS NOT NULL OR {nut('sodium')} IS NOT NULL)
  AND ({nut('energy-kj')} IS NOT NULL OR {nut('energy-kcal')} IS NOT NULL
       OR {nut('energy')} IS NOT NULL)
"""
print("extracting eligible products (no sampling)...", flush=True)
cur = con.execute(sql)
cols = [d[0] for d in cur.description]
I = {c: i for i, c in enumerate(cols)}

CLASSES = ["General foods", "Beverages", "Fats, oils, nuts and seeds", "Cheese",
           "Red-meat products", "Water"]


def cls_of(fl):
    if fl["is_water"]:
        return "Water"
    if fl["is_beverage"]:
        return "Beverages"
    if fl["is_cheese"]:
        return "Cheese"
    if fl["is_fat_oil_nuts_seeds"]:
        return "Fats, oils, nuts and seeds"
    if fl["is_red_meat_product"]:
        return "Red-meat products"
    return "General foods"


def blank():
    return dict(n=0, exact=0, within1=0, score_match=0, cause_cat=0, cause_input=0,
                sens_n=0, sens_exact=0)


agg = defaultdict(blank)
total = blank()
BATCH = 200_000
done = 0
while True:
    rows = cur.fetchmany(BATCH)
    if not rows:
        break
    for r in rows:
        e = r[I["energy_kj"]]
        if e is None:
            e = r[I["energy_any"]]
        if e is None and r[I["energy_kcal"]] is not None:
            e = r[I["energy_kcal"]] * 4.184
        salt = r[I["salt"]]
        if salt is None and r[I["sodium"]] is not None:
            salt = r[I["sodium"]] * 2.5
        fvl = r[I["fvl_leg_final"]]
        for k in ("fvl_nut_final", "fvl_leg_est", "fvl_nut_est"):
            if fvl is None:
                fvl = r[I[k]]
        if fvl is None:
            fvl = 0.0
        fl = flags_from_categories(r[I["categories_tags"]], r[I["sweet"]])
        base = dict(energy=e, sugars=r[I["sugars"]], saturated_fat=r[I["satfat"]],
                    fat=r[I["fat"]], salt=salt, fiber=r[I["fiber"]],
                    proteins=r[I["proteins"]])
        x = NutriInput(fvl=float(fvl), **base, **fl)
        s = compute_score_2023(x)
        my_g = compute_grade_2023(s["score"], fl["is_beverage"], fl["is_water"],
                                  fl["is_fat_oil_nuts_seeds"])
        x0 = NutriInput(fvl=0.0, **base, **fl)
        g0 = compute_grade_2023(compute_score_2023(x0)["score"], fl["is_beverage"],
                                fl["is_water"], fl["is_fat_oil_nuts_seeds"])
        off_g = r[I["nutriscore_grade"]]
        off_s = r[I["nutriscore_score"]]
        exact = my_g == off_g
        w1 = abs(G2I[my_g] - G2I[off_g]) <= 1
        sm = s["score"] == off_s
        sens = my_g != g0
        for d in (agg[cls_of(fl)], total):
            d["n"] += 1
            d["exact"] += exact
            d["within1"] += w1
            d["score_match"] += sm
            if not exact:
                if sm:
                    d["cause_cat"] += 1
                else:
                    d["cause_input"] += 1
            if sens:
                d["sens_n"] += 1
                d["sens_exact"] += exact
    done += len(rows)
    print(f"  scored {done:,}", flush=True)

out = {"classes": [], "total": None}


def fmt(c, d):
    r = dict(klass=c, n=d["n"],
             exact_pct=100 * d["exact"] / max(d["n"], 1),
             within1_pct=100 * d["within1"] / max(d["n"], 1),
             score_match_pct=100 * d["score_match"] / max(d["n"], 1),
             discordant_n=d["n"] - d["exact"],
             cause_category_n=d["cause_cat"], cause_input_n=d["cause_input"],
             fvl_sensitive_pct=100 * d["sens_n"] / max(d["n"], 1),
             sens_n=d["sens_n"],
             sens_exact_pct=100 * d["sens_exact"] / max(d["sens_n"], 1))
    print(f"  {c:30} {r['n']:>9,} {r['exact_pct']:>7.2f}% {r['within1_pct']:>8.2f}% "
          f"{r['cause_category_n']:>9,} {r['cause_input_n']:>9,} "
          f"{r['fvl_sensitive_pct']:>7.1f}% {r['sens_exact_pct']:>8.2f}%")
    return r


print(f"\n=== End-to-end agreement with the published grade, by category class "
      f"(n={total['n']:,}) ===")
print(f"  {'class':30} {'n':>9} {'exact':>8} {'within 1':>9} {'cat/cutoff':>9} "
      f"{'input':>9} {'FVL-det':>8} {'exact|FVL-det':>9}")
for c in CLASSES:
    if agg[c]["n"]:
        out["classes"].append(fmt(c, agg[c]))
out["total"] = fmt("ALL", total)

with open(OUTJSON, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print(f"\n[written] {OUTJSON}")
