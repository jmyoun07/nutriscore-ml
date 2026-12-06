#!/usr/bin/env python3
"""
Covariates of the target population (Reviewer 2, comment 9): every active product of the
pinned snapshot that is eligible on the same criteria as the modeling sample (complete
six-nutrient panel, usable ingredient text, published grade A-E) but carries NO declared
FVL value, i.e. the records the method is meant for. Read once from the pinned snapshot so
that the weighting analysis need not rescan the 7.5 GB file.

Also caches the same covariates for the declared-FVL products, read with the same
expressions, so that both sides of the propensity model are defined identically.

Run: python scripts/fetch_target_population.py [path-or-URL/to/food.parquet]
Writes data/target_population.parquet
"""
import sys
import duckdb

REV = "1855a5a9e906db6538c24c3b22c6631711430755"
PARQUET = sys.argv[1] if len(sys.argv) > 1 else (
    f"https://huggingface.co/datasets/openfoodfacts/product-database/resolve/{REV}/food.parquet")
con = duckdb.connect(); con.execute("PRAGMA threads=4")
if PARQUET.startswith("http"):
    con.execute("INSTALL httpfs; LOAD httpfs;")
try:
    con.execute("SET lambda_syntax='ENABLE_SINGLE_ARROW'")
except Exception:
    pass


def nut(n):
    return f"list_extract(list_transform(list_filter(nutriments, x -> x.name='{n}'), x -> x['100g']),1)"


DECL = ("(list_contains(misc_tags,'en:nutrition-fruits-vegetables-nuts') OR "
        " list_contains(misc_tags,'en:nutrition-fruits-vegetables-legumes'))")
EST = ("(list_contains(misc_tags,'en:nutrition-fruits-vegetables-legumes-estimate-from-ingredients') OR "
       " list_contains(misc_tags,'en:nutrition-fruits-vegetables-nuts-estimate-from-ingredients'))")
FC = "(len(list_filter(misc_tags, x -> x LIKE 'en:nutrition-fruits-vegetables-%-from-category%'))>0)"
COMPLETE = (f"({nut('saturated-fat')} IS NOT NULL AND {nut('sugars')} IS NOT NULL AND "
            f"{nut('proteins')} IS NOT NULL AND {nut('fiber')} IS NOT NULL AND "
            f"(coalesce({nut('salt')}, {nut('sodium')})) IS NOT NULL AND "
            f"(coalesce({nut('energy-kj')}, {nut('energy-kcal')}, {nut('energy')})) IS NOT NULL)")
ING_FLAT = ("coalesce(list_aggregate(list_transform(coalesce(ingredients_text, []), "
            "x -> coalesce(x.text,'')), 'string_agg', ' '),'')")

con.execute(f"""
COPY (
  SELECT code,
         CASE WHEN {DECL} THEN 'declared' WHEN {EST} THEN 'estimate'
              WHEN {FC} THEN 'from_category' ELSE 'absent' END            AS provenance,
         coalesce(list_extract(countries_tags, 1), '')                    AS country1,
         coalesce(lang, '')                                               AS lang,
         coalesce(list_extract(food_groups_tags, 1), '')                  AS food_group1,
         coalesce(list_extract(food_groups_tags, 2), '')                  AS food_group2,
         nova_group,
         nutriscore_grade                                                 AS grade_off,
         list_filter(coalesce(labels_tags, []), x -> x LIKE '%nutriscore%') AS nutriscore_labels
  FROM read_parquet('{PARQUET}')
  WHERE NOT coalesce(obsolete, false) AND {COMPLETE}
    AND nutriscore_grade IN ('a','b','c','d','e')
    AND length({ING_FLAT}) > 3
) TO 'data/target_population.parquet' (FORMAT PARQUET)""")
print(con.execute("SELECT provenance, count(*) FROM 'data/target_population.parquet' GROUP BY 1 ORDER BY 2 DESC")
      .fetchall())
print("[written] data/target_population.parquet")
