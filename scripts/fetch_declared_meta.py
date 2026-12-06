#!/usr/bin/env python3
"""
Cache the per-product markets and main language of every product carrying a declared
FVL provenance tag, read once from the pinned snapshot, so that declared_fvl_audit.py
and transport_partition.py need not rescan the 7.5 GB file.

Run: python scripts/fetch_declared_meta.py [path-or-URL/to/food.parquet]
Writes data/declared_meta.parquet (code, markets, lang)
"""
import sys
import duckdb

REV = "1855a5a9e906db6538c24c3b22c6631711430755"
PARQUET = sys.argv[1] if len(sys.argv) > 1 else (
    f"https://huggingface.co/datasets/openfoodfacts/product-database/resolve/{REV}/food.parquet")
con = duckdb.connect(); con.execute("PRAGMA threads=2")
if PARQUET.startswith("http"):
    con.execute("INSTALL httpfs; LOAD httpfs;")
con.execute(f"""
COPY (
  SELECT code, coalesce(countries_tags, []) AS markets, coalesce(lang, '') AS lang
  FROM read_parquet('{PARQUET}')
  WHERE NOT coalesce(obsolete, false)
    AND (list_contains(misc_tags,'en:nutrition-fruits-vegetables-nuts')
         OR list_contains(misc_tags,'en:nutrition-fruits-vegetables-legumes'))
) TO 'data/declared_meta.parquet' (FORMAT PARQUET)""")
print("[written] data/declared_meta.parquet",
      con.execute("SELECT count(*) FROM 'data/declared_meta.parquet'").fetchone()[0])
