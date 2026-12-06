#!/usr/bin/env python3
"""
Processing-level (NOVA) profile of the FVL provenance buckets
(Reviewer 1, minor comment 3).

The processing comparison reported for the declared-FVL set was previously
summarized as a mean without stating the source field, the assignment method or
the completeness of that field. This script reports, for every provenance
bucket among complete-nutrient products, how many records carry a NOVA group at
all, the distribution across the four groups among those records, and the mean.

Source field: `nova_group` in the Open Food Facts export, an integer 1 to 4
assigned by the database operator from the ingredient list and the product
category according to the NOVA classification. The field is absent whenever the
operator cannot assign a group, and absent records are excluded from the
percentages and the mean, which are therefore conditional on an assigned group.

Run: python nova_profile.py [path/to/food.parquet] ; writes data/nova_profile.json
"""
import sys, json
sys.stdout.reconfigure(encoding="utf-8")
import duckdb

PARQUET = sys.argv[1] if len(sys.argv) > 1 else "data/food.parquet"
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


def nut(n):
    return (f"list_extract(list_transform(list_filter(nutriments, x -> x.name='{n}'), "
            f"x -> x['100g']),1)")


DECL = ("(list_contains(misc_tags,'en:nutrition-fruits-vegetables-nuts') OR "
        " list_contains(misc_tags,'en:nutrition-fruits-vegetables-legumes'))")
EST = ("(list_contains(misc_tags,'en:nutrition-fruits-vegetables-legumes-estimate-from-"
       "ingredients') OR list_contains(misc_tags,'en:nutrition-fruits-vegetables-nuts-"
       "estimate-from-ingredients'))")
FC = ("(len(list_filter(misc_tags, x -> x LIKE 'en:nutrition-fruits-vegetables-%-from-"
      "category%'))>0)")
COMPLETE = (f"({nut('saturated-fat')} IS NOT NULL AND {nut('sugars')} IS NOT NULL AND "
            f"{nut('proteins')} IS NOT NULL AND {nut('fiber')} IS NOT NULL AND "
            f"(coalesce({nut('salt')}, {nut('sodium')})) IS NOT NULL AND "
            f"(coalesce({nut('energy-kj')}, {nut('energy-kcal')}, {nut('energy')})) IS NOT NULL)")

con.execute(f"""
CREATE OR REPLACE TEMP VIEW v AS
SELECT CASE WHEN {DECL} THEN 'declared' WHEN {EST} THEN 'estimate_from_ingredients'
            WHEN {FC} THEN 'from_category' ELSE 'absent' END AS prov,
       nova_group AS nova
FROM read_parquet('{PARQUET}')
WHERE NOT coalesce(obsolete,false) AND {COMPLETE}
""")

rows = con.execute("""
  SELECT prov, count(*) n, count(nova) n_nova, avg(nova) mean_nova,
         sum((nova=1)::int) g1, sum((nova=2)::int) g2,
         sum((nova=3)::int) g3, sum((nova=4)::int) g4
  FROM v GROUP BY prov ORDER BY n DESC
""").fetchall()

OUT = {}
print(f"  {'provenance':28} {'n':>10} {'with NOVA':>10} {'%':>6} {'mean':>6}"
      f" {'1%':>6} {'2%':>6} {'3%':>6} {'4%':>6}")
for prov, n, nn, mean, g1, g2, g3, g4 in rows:
    d = max(nn, 1)
    OUT[prov] = dict(n=int(n), n_nova=int(nn), pct_nova=100 * nn / n,
                     mean_nova=(float(mean) if mean is not None else None),
                     pct_group={str(i): 100 * g / d for i, g in enumerate([g1, g2, g3, g4], 1)})
    print(f"  {prov:28} {n:>10,} {nn:>10,} {100*nn/n:>5.1f}% {mean:>6.2f}"
          f" {100*g1/d:>5.1f}% {100*g2/d:>5.1f}% {100*g3/d:>5.1f}% {100*g4/d:>5.1f}%")

with open("data/nova_profile.json", "w", encoding="utf-8") as f:
    json.dump(OUT, f, indent=1)
print("\n[written] data/nova_profile.json")
