#!/usr/bin/env python3
"""
Cache, for every product carrying a declared FVL provenance tag, the record fields
that link closely related products (Reviewer 1, comment 3): brand, packer
(establishment) code, and packaging, read once from the pinned snapshot.

Run: python scripts/fetch_related_meta.py [path-or-URL/to/food.parquet]
Writes data/related_meta.parquet
(code, brands_tags, emb_codes_tags, packaging_tags, packaging_shapes_tags, quantity)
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
  SELECT code,
         coalesce(brands_tags, [])           AS brands_tags,
         coalesce(emb_codes_tags, [])        AS emb_codes_tags,
         coalesce(packaging_tags, [])        AS packaging_tags,
         coalesce(packaging_shapes_tags, []) AS packaging_shapes_tags,
         coalesce(quantity, '')              AS quantity
  FROM read_parquet('{PARQUET}')
  WHERE NOT coalesce(obsolete, false)
    AND (list_contains(misc_tags,'en:nutrition-fruits-vegetables-nuts')
         OR list_contains(misc_tags,'en:nutrition-fruits-vegetables-legumes'))
) TO 'data/related_meta.parquet' (FORMAT PARQUET)""")
print("[written] data/related_meta.parquet",
      con.execute("SELECT count(*) FROM 'data/related_meta.parquet'").fetchone()[0])
