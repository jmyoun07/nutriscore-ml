#!/usr/bin/env python3
"""
Rebuild data/declared_dataset.parquet with the corrected FVL field rule, without
re-reading the 7.5 GB snapshot (revision, Reviewer 1 comments 1-2).

extract_declared.py (corrected) is the reference implementation. This script gives
the identical result from two files already extracted from the same pinned snapshot:

  data/v1_submitted/declared_dataset.parquet  every eligible product and its inputs,
                                              as built for the submitted version
  data/fvl_field_extract_all.parquet          for every product carrying a declared
                                              provenance tag: all fruits-vegetables*
                                              misc tags and nutriments, the
                                              fruits-vegetables* owner_fields, owner and
                                              data_sources_tags (query in FIELD_QUERY)

Eligibility is unchanged: every product carries a value under the corrected rule
(asserted below), so only the target value changes.

Field rule. The 2023 computation tags 'en:nutrition-fruits-vegetables-legumes' only
when it scored an entered legumes value; otherwise the product's legumes nutriment in
this snapshot is the operator's estimate from ingredients (tag
'...-legumes-estimate-from-ingredients'), and the entered value is the
'fruits-vegetables-nuts' nutriment (tag 'en:nutrition-fruits-vegetables-nuts', set by
the 2021 computation).

Run: python scripts/rebuild_declared_local.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd

FIELD_QUERY = """
SELECT code,
  list_filter(misc_tags, lambda t: t LIKE '%fruits-vegetables%') AS fv_tags,
  list_filter(nutriments, lambda x: x.name LIKE 'fruits-vegetables%') AS fv_nutr,
  list_transform(list_filter(owner_fields, lambda x: x.field_name LIKE 'fruits-vegetables%'),
                 lambda x: struct_pack(f := x.field_name, t := x.timestamp)) AS fv_owner,
  owner, data_sources_tags, created_t, last_modified_t, nutriscore_grade, nutriscore_score
FROM read_parquet('<pinned snapshot>')
WHERE list_contains(misc_tags,'en:nutrition-fruits-vegetables-nuts')
   OR list_contains(misc_tags,'en:nutrition-fruits-vegetables-legumes')
"""

old = pd.read_parquet("data/v1_submitted/declared_dataset.parquet")
ext = pd.read_parquet("data/fvl_field_extract_all.parquet")


def val(v, name):
    for x in (v if v is not None else []):
        if x["name"] == name:
            return x["100g"]
    return np.nan


ext["v_leg"] = [val(v, "fruits-vegetables-legumes") for v in ext.fv_nutr]
ext["v_nuts"] = [val(v, "fruits-vegetables-nuts") for v in ext.fv_nutr]
ext["v_leg_est"] = [val(v, "fruits-vegetables-legumes-estimate-from-ingredients") for v in ext.fv_nutr]
ext["v_nuts_est"] = [val(v, "fruits-vegetables-nuts-estimate-from-ingredients") for v in ext.fv_nutr]
tags = [set(t) if t is not None else set() for t in ext.fv_tags]
ext["tag_leg"] = [("en:nutrition-fruits-vegetables-legumes" in t) for t in tags]
ext["tag_leg_est"] = [("en:nutrition-fruits-vegetables-legumes-estimate-from-ingredients" in t)
                      for t in tags]
ext["fvl_entered"] = np.where(ext.tag_leg, ext.v_leg, ext.v_nuts)
ext["fvl_operator_estimate"] = np.where(
    ext.tag_leg_est, ext.v_leg_est.fillna(ext.v_leg), ext.v_leg_est.fillna(ext.v_nuts_est))
# the value the submitted extraction read: coalesce(legumes, nuts)
ext["fvl_v1"] = ext.v_leg.fillna(ext.v_nuts)
ext["owner_field_names"] = [[x["f"] for x in v] if v is not None else [] for v in ext.fv_owner]

# match rows: by code, and by the submitted value where a code is duplicated
key_old = old.code + "|" + old.fvl_declared.round(3).astype(str)
key_ext = ext.code + "|" + ext.fvl_v1.astype("float32").round(3).astype(str)
ext = ext.assign(key=key_ext.values).drop_duplicates("key").set_index("key")
assert key_old.isin(ext.index).all(), "unmatched rows"
m = ext.loc[key_old.values]

new = old.copy()
new["fvl_declared"] = m["fvl_entered"].values.astype("float32")
new["fvl_v1_submitted"] = old["fvl_declared"].values
new["fvl_operator_estimate"] = m["fvl_operator_estimate"].values.astype("float32")
new["fvl_tag_legumes_entered"] = m["tag_leg"].values
new["fvl_tag_legumes_estimate"] = m["tag_leg_est"].values
new["owner"] = m["owner"].values
new["owner_field_names"] = list(m["owner_field_names"].values)
new["data_sources_tags"] = list(m["data_sources_tags"].values)
assert new.fvl_declared.notna().all(), "a product has no entered value"
new.to_parquet("data/declared_dataset.parquet")

ms_old = old.fvl_declared.between(0, 100)
ms_new = new.fvl_declared.between(0, 100)
same = np.isclose(new.fvl_declared, old.fvl_declared)
print(f"[written] data/declared_dataset.parquet  ({len(new):,} rows)")
print(f"  modeling sample (0-100): submitted {ms_old.sum():,} -> corrected {ms_new.sum():,}")
print(f"  2023 computation scored an entered legumes value: {int(new.fvl_tag_legumes_entered.sum()):,}")
print(f"  2023 computation scored the operator's estimate:  {int(new.fvl_tag_legumes_estimate.sum()):,}")
print(f"  submitted target equals the entered value: {same.sum():,} of {len(new):,}")
print(f"  submitted target equals the operator estimate: "
      f"{np.isclose(old.fvl_declared, new.fvl_operator_estimate).sum():,}")
