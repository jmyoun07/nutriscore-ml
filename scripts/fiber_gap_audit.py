#!/usr/bin/env python3
"""
Why does end-to-end agreement with the published grade differ by fiber availability
(97.5% where fiber is reported, 94.6% where it is not)? (Reviewer 2, comment 4.)

Same population and scoring as the end-to-end check in study_flow_audit.py: every
non-obsolete snapshot product with a published grade A-E and score and the nutrients the
scorer consumes; an unreported fiber value contributes zero fiber points, as under the
operator's convention. For each product the script records the category class, whether
fiber is reported per 100 g, whether a fiber value exists in another form (as sold per
serving or as entered, or for the prepared product), the basis of the nutrition table,
and the recomputed and published score and grade. It then reports

  1. agreement by fiber stratum (reproducing the manuscript figures);
  2. agreement by category class within each stratum, and the gap after direct
     standardization of the not-reported stratum to the class mix of the reported one
     (how much of the gap is category mix);
  3. the direction of the score difference among disagreements (published minus
     recomputed): a published score lower than the recomputed one is what an unseen
     positive input, such as a fiber value the scorer did not receive, would produce;
  4. the share of not-reported disagreements that 1 to 5 additional fiber points would
     reconcile exactly (score and grade), an upper bound on the part of the gap a fiber
     value unseen by the scorer could explain;
  5. fiber present in another field, and tags mentioning fiber, among the not-reported;
  6. the FVL value the operator takes from the product category. Where the operator has
     no entered or ingredient-estimated FVL value, it applies a category default (the
     taxonomy property nutriscore_category_override_for_fruits_vegetables_legumes, e.g.
     100 for olive oils and fruit juices) and records the category in a misc tag
     (en:nutrition-fruits-vegetables-legumes-from-category-<category>); that value is not
     stored among the nutriments, so the end-to-end check scored those products at zero
     FVL. Agreement is recomputed with the category value applied (taxonomy as fetched
     in ref/categories_full.json).

Run: PYTHONPATH=scripts python scripts/fiber_gap_audit.py [path-or-URL/to/food.parquet]
Writes data/fiber_gap_audit.json
"""
import sys, json
from collections import Counter, defaultdict
import duckdb
from nutriscore_2023 import (NutriInput, flags_from_categories,
                             compute_score_2023, compute_grade_2023)

sys.stdout.reconfigure(encoding="utf-8")
REV = "1855a5a9e906db6538c24c3b22c6631711430755"
PARQUET = sys.argv[1] if len(sys.argv) > 1 else (
    f"https://huggingface.co/datasets/openfoodfacts/product-database/resolve/{REV}/food.parquet")
con = duckdb.connect()
con.execute("PRAGMA threads=4")
if PARQUET.startswith("http"):
    con.execute("INSTALL httpfs; LOAD httpfs;")
try:
    con.execute("SET lambda_syntax='ENABLE_SINGLE_ARROW'")
except Exception:
    pass


def nut(name, f="100g"):
    return (f"list_extract(list_transform(list_filter(nutriments, x -> x.name='{name}'), "
            f"x -> x['{f}']),1)")


sql = f"""
SELECT nutriscore_grade, nutriscore_score, categories_tags,
  coalesce(with_non_nutritive_sweeteners,0) AS sweet,
  coalesce({nut('energy-kj')}, {nut('energy')}, {nut('energy-kcal')} * 4.184) AS energy_kj,
  {nut('sugars')} AS sugars, {nut('saturated-fat')} AS satfat, {nut('fat')} AS fat,
  coalesce({nut('salt')}, {nut('sodium')} * 2.5) AS salt,
  {nut('fiber')} AS fiber, {nut('proteins')} AS proteins,
  coalesce({nut('fruits-vegetables-legumes')}, {nut('fruits-vegetables-nuts')},
           {nut('fruits-vegetables-legumes-estimate-from-ingredients')},
           {nut('fruits-vegetables-nuts-estimate-from-ingredients')}, 0) AS fvl,
  coalesce({nut('fiber', 'value')}, {nut('fiber', 'serving')}) IS NOT NULL AS fiber_other,
  coalesce({nut('fiber', 'prepared_100g')}, {nut('fiber', 'prepared_value')}) IS NOT NULL AS fiber_prep,
  nutrition_data_per,
  list_filter(coalesce(misc_tags, []) || coalesce(data_quality_warnings_tags, [])
              || coalesce(data_quality_info_tags, []), t -> t LIKE '%fiber%') AS fib_tags,
  list_filter(coalesce(misc_tags, []),
              t -> t LIKE 'en:nutrition-fruits-vegetables-legumes-from-category-%') AS fvl_cat
FROM read_parquet('{PARQUET}')
WHERE NOT coalesce(obsolete,false)
  AND nutriscore_grade IN ('a','b','c','d','e') AND nutriscore_score IS NOT NULL
  AND {nut('sugars')} IS NOT NULL AND {nut('saturated-fat')} IS NOT NULL
  AND {nut('proteins')} IS NOT NULL
  AND (coalesce({nut('salt')}, {nut('sodium')})) IS NOT NULL
  AND (coalesce({nut('energy-kj')}, {nut('energy-kcal')}, {nut('energy')})) IS NOT NULL
"""
GRD = "abcde"
TAX = json.load(open("ref/categories_full.json", encoding="utf-8"))
PROP = "nutriscore_category_override_for_fruits_vegetables_legumes"


def cat_fvl(tags):
    """Category default FVL value named by the operator's from-category tag, if any."""
    for t in tags or []:
        rest = t.split("-from-category-", 1)[1]
        v = inherited(rest[:2] + ":" + rest[3:])
        if v is not None:
            return v
    return None


_memo = {}


def inherited(key):
    """Property value of a category or, as the operator resolves it, of its nearest ancestor."""
    if key in _memo:
        return _memo[key]
    seen, frontier, val = set(), [key], None
    while frontier and val is None:
        nxt = []
        for k in frontier:
            if k in seen:
                continue
            seen.add(k)
            e = TAX.get(k) or {}
            if PROP in e:
                val = float(e[PROP]["en"]); break
            nxt += e.get("parents", [])
        frontier = nxt
    _memo[key] = val
    return val



def cls_of(fl):
    if fl["is_water"]: return "Water"
    if fl["is_beverage"]: return "Beverages"
    if fl["is_cheese"]: return "Cheese"
    if fl["is_fat_oil_nuts_seeds"]: return "Fats, oils, nuts and seeds"
    if fl["is_red_meat_product"]: return "Red-meat products"
    return "General foods"


S = ("fiber_reported", "fiber_not_reported")
n = {s: Counter() for s in S}; ex = {s: Counter() for s in S}         # by class
diff = {s: Counter() for s in S}                                         # published - recomputed, disagreements
recon = Counter(); other = Counter(); tags = Counter(); per = {s: Counter() for s in S}
per_ex = {s: Counter() for s in S}
cat = {s: Counter() for s in S}         # category-default FVL: tagged, resolved, agreement
cur = con.execute(sql)
done = 0
while True:
    batch = cur.fetchmany(200000)
    if not batch:
        break
    for (off, off_s, cats, sweet, en, su, sf, fa, sa, fib, pr, fvl, f_oth, f_prep, ndp, ftags,
         fcat) in batch:
        fl = flags_from_categories(cats, sweet)
        x = NutriInput(energy=en, sugars=su, saturated_fat=sf, fat=fa, salt=sa, fiber=fib,
                       proteins=pr, fvl=fvl, **fl)
        sc = compute_score_2023(x)["score"]
        g = compute_grade_2023(sc, fl["is_beverage"], fl["is_water"], fl["is_fat_oil_nuts_seeds"])
        s = "fiber_reported" if fib is not None else "fiber_not_reported"
        c = cls_of(fl)
        n[s][c] += 1; ok = g == off; ex[s][c] += ok
        per[s][ndp or "missing"] += 1; per_ex[s][ndp or "missing"] += ok
        cv = cat_fvl(fcat) if fcat else None
        g_c = g
        if fcat:
            cat[s]["tagged"] += 1
            cat[s]["tagged_disagree"] += not ok
        if cv is not None:
            cat[s]["resolved"] += 1
            xc = NutriInput(energy=en, sugars=su, saturated_fat=sf, fat=fa, salt=sa, fiber=fib,
                            proteins=pr, fvl=cv, **fl)
            g_c = compute_grade_2023(compute_score_2023(xc)["score"], fl["is_beverage"],
                                     fl["is_water"], fl["is_fat_oil_nuts_seeds"])
        cat[s]["exact_with_category_fvl"] += g_c == off
        if not ok:
            d = off_s - sc
            diff[s]["0" if d == 0 else ("lower" if d < 0 else "higher")] += 1
            diff[s][f"d={max(-6, min(6, d))}"] += 1
            if s == "fiber_not_reported":
                # would k extra fiber points (k = 1..5) reproduce the published score and grade?
                fixed = False
                if 1 <= sc - off_s <= 5 and not fl["is_water"]:
                    g2 = compute_grade_2023(off_s, fl["is_beverage"], fl["is_water"],
                                            fl["is_fat_oil_nuts_seeds"])
                    fixed = g2 == off
                recon["reconcilable_by_1_5_fiber_points"] += fixed
                recon["disagreements"] += 1
                other["fiber_other_form"] += bool(f_oth); other["fiber_prepared"] += bool(f_prep)
        if s == "fiber_not_reported":
            other["n"] += 1
            other["fiber_other_form_all"] += bool(f_oth); other["fiber_prepared_all"] += bool(f_prep)
            for t in (ftags or []):
                tags[t] += 1
    done += len(batch)
    print(f"  scored {done:,}", flush=True)

OUT = {"strata": {}, "by_class": {}, "standardized": {}}
for s in S:
    N, E = sum(n[s].values()), sum(ex[s].values())
    OUT["strata"][s] = dict(n=N, exact=E, exact_pct=100 * E / N,
                            disagreements=N - E, score_diff=dict(diff[s]),
                            nutrition_data_per={k: dict(n=v, exact_pct=100 * per_ex[s][k] / v)
                                                for k, v in per[s].items()})
    OUT["by_class"][s] = {c: dict(n=n[s][c], share_pct=100 * n[s][c] / N,
                                  exact_pct=100 * ex[s][c] / n[s][c]) for c in n[s]}
R, M = "fiber_reported", "fiber_not_reported"
NR, NM = sum(n[R].values()), sum(n[M].values())
std_m = sum(n[R][c] / NR * ex[M][c] / n[M][c] for c in n[R] if n[M][c])
std_r = sum(n[M][c] / NM * ex[R][c] / n[R][c] for c in n[M] if n[R][c])
OUT["standardized"] = dict(
    not_reported_at_reported_mix_pct=100 * std_m, reported_at_not_reported_mix_pct=100 * std_r,
    crude_gap=OUT["strata"][R]["exact_pct"] - OUT["strata"][M]["exact_pct"],
    gap_at_reported_mix=OUT["strata"][R]["exact_pct"] - 100 * std_m,
    gap_at_not_reported_mix=100 * std_r - OUT["strata"][M]["exact_pct"])
OUT["not_reported_disagreements"] = dict(
    n=recon["disagreements"],
    reconcilable_by_1_5_fiber_points=recon["reconcilable_by_1_5_fiber_points"],
    reconcilable_pct=100 * recon["reconcilable_by_1_5_fiber_points"] / max(recon["disagreements"], 1),
    with_fiber_in_other_form=other["fiber_other_form"], with_prepared_fiber=other["fiber_prepared"])
for s in S:
    N = OUT["strata"][s]["n"]
    OUT["strata"][s]["category_fvl"] = dict(
        tagged=cat[s]["tagged"], tagged_pct=100 * cat[s]["tagged"] / N, resolved=cat[s]["resolved"],
        disagreements_tagged=cat[s]["tagged_disagree"],
        disagreements_tagged_pct=100 * cat[s]["tagged_disagree"] / OUT["strata"][s]["disagreements"],
        exact_pct_with_category_fvl=100 * cat[s]["exact_with_category_fvl"] / N)
OUT["gap_with_category_fvl"] = (OUT["strata"][R]["category_fvl"]["exact_pct_with_category_fvl"]
                                - OUT["strata"][M]["category_fvl"]["exact_pct_with_category_fvl"])
OUT["not_reported_all"] = dict(n=other["n"], fiber_other_form=other["fiber_other_form_all"],
                               fiber_prepared=other["fiber_prepared_all"],
                               fiber_tags=dict(tags.most_common(15)))
print(json.dumps(OUT, indent=1))
with open("data/fiber_gap_audit.json", "w", encoding="utf-8") as fh:
    json.dump(OUT, fh, indent=1)
print("[written] data/fiber_gap_audit.json")


# ---- derived: agreement once products with a category-default FVL are set aside ----------
def add_untagged(out):
    for s, v in out["strata"].items():
        cf = v["category_fvl"]
        n_u = v["n"] - cf["tagged"]
        dis_u = v["disagreements"] - cf["disagreements_tagged"]
        cf["untagged_n"] = n_u
        cf["untagged_exact_pct"] = 100 * (n_u - dis_u) / n_u
    out["gap_untagged"] = (out["strata"]["fiber_reported"]["category_fvl"]["untagged_exact_pct"]
                           - out["strata"]["fiber_not_reported"]["category_fvl"]["untagged_exact_pct"])
    return out


if __name__ == "__main__":
    J_ = json.load(open("data/fiber_gap_audit.json", encoding="utf-8"))
    json.dump(add_untagged(J_), open("data/fiber_gap_audit.json", "w", encoding="utf-8"), indent=1)
    print("untagged:", {s: round(v["category_fvl"]["untagged_exact_pct"], 2) for s, v in J_["strata"].items()})
