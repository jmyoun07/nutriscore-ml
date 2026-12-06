#!/usr/bin/env python3
"""
For the FDC label-complete records whose barcode also occurs in the pinned Open Food
Facts snapshot, read the OFF category tags and the non-nutritive-sweetener flag, so that
the keyword mapping of FDC branded_food_category to the Nutri-Score sub-table flags can
be checked against the OFF category taxonomy (Reviewer 1, comment 5).

Barcodes are matched after removal of leading zeros on both sides.

Run: python scripts/fetch_fdc_off_categories.py <fdc_usable.parquet> [path-or-URL/to/food.parquet]
Writes data/fdc_off_categories.parquet (code_norm, categories_tags, sweet)
"""
import sys
import duckdb
import pandas as pd

REV = "1855a5a9e906db6538c24c3b22c6631711430755"
FDC = sys.argv[1]
PARQUET = sys.argv[2] if len(sys.argv) > 2 else (
    f"https://huggingface.co/datasets/openfoodfacts/product-database/resolve/{REV}/food.parquet")
g = pd.read_parquet(FDC, columns=["gtin_upc"]).gtin_upc.astype("string").str.lstrip("0")
codes = pd.DataFrame({"code_norm": g.dropna().unique()})
con = duckdb.connect(); con.execute("PRAGMA threads=2")
if PARQUET.startswith("http"):
    con.execute("INSTALL httpfs; LOAD httpfs;")
con.register("fdc_codes", codes)
con.execute(f"""
COPY (
  SELECT ltrim(o.code, '0') AS code_norm,
         coalesce(o.categories_tags, [])          AS categories_tags,
         coalesce(o.with_non_nutritive_sweeteners, 0) AS sweet
  FROM read_parquet('{PARQUET}') o
  JOIN fdc_codes f ON ltrim(o.code, '0') = f.code_norm
  WHERE NOT coalesce(o.obsolete, false)
) TO 'data/fdc_off_categories.parquet' (FORMAT PARQUET)""")
print("[written] data/fdc_off_categories.parquet",
      con.execute("SELECT count(*), count(DISTINCT code_norm) FROM 'data/fdc_off_categories.parquet'").fetchone(),
      "of", len(codes), "distinct FDC barcodes")
