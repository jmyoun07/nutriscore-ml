#!/usr/bin/env python3
"""
Candidate pool for the independently verified sample of FVL-absent products (Reviewer 2,
comment 9). A seeded simple random sample of 60,000 products is drawn from the target
population (data/target_population.parquet: eligible products with NO declared FVL value),
and the model inputs and the fields a verifier needs are read for them from the pinned
snapshot with the same expressions as extract_declared.py.

Run: python scripts/fetch_verification_pool.py [path-or-URL/to/food.parquet]
Writes data/verification_pool.parquet
"""
import sys
import duckdb
import pandas as pd

REV = "1855a5a9e906db6538c24c3b22c6631711430755"
PARQUET = sys.argv[1] if len(sys.argv) > 1 else (
    f"https://huggingface.co/datasets/openfoodfacts/product-database/resolve/{REV}/food.parquet")
SEED, N_POOL = 20261205, 60_000

tp = pd.read_parquet("data/target_population.parquet", columns=["code", "provenance"])
tp = tp[tp.provenance != "declared"].drop_duplicates("code")
pool = tp.sample(n=N_POOL, random_state=SEED)[["code"]]
print(f"target population (distinct codes): {len(tp):,}; pool drawn: {len(pool):,}")

con = duckdb.connect(); con.execute("PRAGMA threads=4")
if PARQUET.startswith("http"):
    con.execute("INSTALL httpfs; LOAD httpfs; SET http_retries=20; SET http_retry_wait_ms=2000; "
                "SET http_timeout=120000")
try:
    con.execute("SET lambda_syntax='ENABLE_SINGLE_ARROW'")
except Exception:
    pass
con.register("pool_df", pool)
con.execute("CREATE TEMP TABLE pool AS SELECT * FROM pool_df")


def nut(n):
    return f"list_extract(list_transform(list_filter(nutriments, x -> x.name='{n}'), x -> x['100g']),1)"


ING = "list_aggregate(list_transform(coalesce(ingredients_text, []), x -> coalesce(x.text,'')), 'string_agg', ' ')"
con.execute(f"""
COPY (
  SELECT s.code,
    nutriscore_grade AS grade_off,
    coalesce({nut('energy-kj')}, {nut('energy')}, {nut('energy-kcal')} * 4.184) AS energy_kj,
    {nut('sugars')} AS sugars, {nut('saturated-fat')} AS satfat, {nut('fat')} AS fat,
    coalesce({nut('salt')}, {nut('sodium')} * 2.5) AS salt,
    {nut('fiber')} AS fiber, {nut('proteins')} AS proteins,
    {ING} AS ingredients_text,
    list_extract(categories_tags, -1) AS cat_leaf,
    list_extract(countries_tags, 1) AS country1,
    coalesce(with_non_nutritive_sweeteners,0) AS sweet,
    categories_tags,
    coalesce(lang,'') AS lang,
    list_aggregate(list_transform(coalesce(product_name, []), x -> coalesce(x.text,'')), 'string_agg', ' | ')
        AS product_name,
    brands, quantity, countries_tags,
    coalesce({nut('fruits-vegetables-legumes-estimate-from-ingredients')},
             {nut('fruits-vegetables-nuts-estimate-from-ingredients')},
             {nut('fruits-vegetables-legumes')}, {nut('fruits-vegetables-nuts')}) AS fvl_operator_value,
    list_filter(misc_tags, x -> x LIKE '%fruits-vegetables%') AS fvl_tags
  FROM read_parquet('{PARQUET}') s SEMI JOIN pool p ON s.code = p.code
  WHERE NOT coalesce(obsolete, false)
) TO 'data/verification_pool.parquet' (FORMAT PARQUET)""")
print("[written] data/verification_pool.parquet",
      con.execute("SELECT count(*) FROM 'data/verification_pool.parquet'").fetchone()[0])
