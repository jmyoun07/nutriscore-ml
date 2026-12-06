#!/usr/bin/env python3
"""
FoodData Central barcodes that also carry an entered FVL value in Open Food Facts (Reviewer 2,
comment 14). These are the only FDC products for which an FVL reference exists, so they are
reported one by one.

  1. Overlap. Every FDC Branded Foods barcode (leading zeros removed) is matched against the
     barcodes of the 14,998 OFF products carrying an entered-value provenance tag, and against
     the modeling sample and its reported training partition.
  2. Records. For each overlapping barcode, the most recent FDC record (latest available date,
     then highest fdc_id) supplies the ingredient statement, the category, and the per-100 g
     nutrients, pivoted from food_nutrient.csv as in usda_profile.py.
  3. Grades on the FDC nutrient panel, with the OFF category flags of the same barcode: at the
     entered OFF value (reference), at zero, at the archived model's estimate from the FDC
     ingredient statement and nutrients, and at the operator's estimate stored in OFF.
  4. Check. The FVL value each FDC ingredient statement supports is determined in two blinded
     passes under the written rules of the reference sample (Verification_sample/AI_assisted/
     RULES.md), with adjudication of passes that differ in FVL point band or by more than 10
     points (FDC_overlap/). The grade from that value is compared with the grades above.

Run from "raw data":  PYTHONPATH=scripts python scripts/fdc_overlap.py prepare
                      PYTHONPATH=scripts python scripts/fdc_overlap.py analyze
prepare writes data/fdc_overlap_records.parquet and ../FDC_overlap/input/statements.tsv
analyze reads ../FDC_overlap/pass_A.tsv, pass_B.tsv, adjudication.tsv; writes data/fdc_overlap.json
"""
import sys, os, json, zipfile, io
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

MODE = sys.argv[1]
Z = "data/usda/_dl/fdc.zip"
DIR = "FoodData_Central_branded_food_csv_2026-04-30/"
OUTDIR = "../FDC_overlap"
GR = "abcde"
norm = lambda s: s.astype("string").str.strip().str.lstrip("0")
NUT = {1062: "energy_kj_d", 1008: "energy_kcal", 2000: "sugars_a", 1063: "sugars_b", 1258: "satfat",
       1004: "fat", 2033: "fiber_a", 1079: "fiber_b", 1003: "protein", 1093: "sodium_mg"}


def band(v):
    return np.select([v > 80, v > 60, v > 40], [3, 2, 1], 0)


if MODE == "prepare":
    ext = pd.read_parquet("data/fvl_field_extract_all.parquet")
    E = set(norm(ext.code))
    ms = pd.read_parquet("data/paired_predictions.parquet")
    M = set(norm(ms.code)); TR = set(norm(ms.code[~ms.in_reported_test_set]))
    z = zipfile.ZipFile(Z)
    keep, allmap = [], []
    with z.open(DIR + "branded_food.csv") as fh:
        for ch in pd.read_csv(fh, dtype=str, chunksize=200_000, keep_default_na=False,
                              usecols=["fdc_id", "brand_owner", "brand_name", "gtin_upc", "ingredients",
                                       "branded_food_category", "available_date", "market_country"]):
            ch["g"] = norm(ch.gtin_upc)
            ch = ch[ch.g.str.len() > 0]
            allmap.append(pd.DataFrame({"fdc_id": ch.fdc_id.astype(int).values, "g": ch.g.values}))
            keep.append(ch[ch.g.isin(E)])
    b = pd.concat(keep)
    allmap = pd.concat(allmap)
    b["fdc_id"] = b.fdc_id.astype(int)
    b = b.sort_values(["g", "available_date", "fdc_id"]).groupby("g").tail(1)
    ids = set(b.fdc_id)
    with z.open(DIR + "food.csv") as fh:
        desc = pd.concat(ch[ch.fdc_id.astype(int).isin(ids)] for ch in
                         pd.read_csv(fh, dtype=str, chunksize=500_000, usecols=["fdc_id", "description"]))
    desc["fdc_id"] = desc.fdc_id.astype(int)
    rows, with_nut = [], set()
    with z.open(DIR + "food_nutrient.csv") as fh:
        for ch in pd.read_csv(fh, chunksize=2_000_000, usecols=["fdc_id", "nutrient_id", "amount"]):
            ch = ch[ch.nutrient_id.isin(list(NUT))]
            with_nut |= set(ch.fdc_id.unique())
            rows.append(ch[ch.fdc_id.isin(ids)])
    # counts as in the manuscript: records with at least one Nutri-Score nutrient (the join of usda_profile.py),
    # and, for reference, every branded-food record with a barcode
    ov = {"entered_tag_products": len(E)}
    for lab, mp in (("all_records", allmap), ("records_with_nutrients", allmap[allmap.fdc_id.isin(with_nut)])):
        g = set(mp.g)
        ov[lab] = {"records": int(len(mp)), "distinct_barcodes": len(g), "overlap_entered": len(g & E),
                   "overlap_modeling_sample": len(g & M), "overlap_training_partition": len(g & TR)}
    print(ov)
    GN = set(allmap.g[allmap.fdc_id.isin(with_nut)])
    fn = pd.concat(rows).groupby(["fdc_id", "nutrient_id"]).amount.max().unstack()
    fn.columns = [NUT[c] for c in fn.columns]
    for c in NUT.values():
        if c not in fn:
            fn[c] = np.nan
    fn = fn.reset_index()
    fn["energy_kj"] = fn.energy_kj_d.fillna(fn.energy_kcal * 4.184)
    fn["sugars"] = fn.sugars_a.fillna(fn.sugars_b)
    fn["fiber"] = fn.fiber_a.fillna(fn.fiber_b)
    fn["salt"] = fn.sodium_mg / 1000.0 * 2.5
    r = b.merge(desc, on="fdc_id", how="left").merge(
        fn[["fdc_id", "energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "protein"]], on="fdc_id", how="left")
    r = r.rename(columns={"g": "code_norm"})
    r["fdc_record_with_nutrients"] = r.code_norm.isin(GN)
    r["in_modeling_sample"] = r.code_norm.isin(M)
    r["in_training_partition"] = r.code_norm.isin(TR)
    r = r.sort_values("code_norm").reset_index(drop=True)
    r["item"] = [f"F{i + 1:02d}" for i in range(len(r))]
    r.to_parquet("data/fdc_overlap_records.parquet", index=False)
    json.dump(ov, open("data/fdc_overlap_counts.json", "w"), indent=1)
    os.makedirs(f"{OUTDIR}/input", exist_ok=True)
    # blinded input: item id, product description, category, ingredient statement only
    r[["item", "description", "branded_food_category", "ingredients"]].to_csv(
        f"{OUTDIR}/input/statements.tsv", sep="\t", index=False)
    print(r[["item", "code_norm", "description", "in_modeling_sample", "in_training_partition", "energy_kj",
             "fiber"]].to_string())
    sys.exit()

# ============================================================================ analyze
import re, joblib, scipy.sparse as sp, lightgbm as lgb
from nutriscore_2023 import NutriInput, compute_score_2023, compute_grade_2023

r = pd.read_parquet("data/fdc_overlap_records.parquet")
n = len(r)
# OFF entered value and operator estimate of the same barcode, by the extraction rule of Table S4
ext = pd.read_parquet("data/fvl_field_extract_all.parquet")
ext["code_norm"] = norm(ext.code)


def val(v, name):
    if v is None:
        return np.nan
    for x in v:
        if x["name"] == name:
            return x["100g"] if x["100g"] is not None else np.nan
    return np.nan


tags = [set(t) if t is not None else set() for t in ext.fv_tags]
leg = np.array(["en:nutrition-fruits-vegetables-legumes" in t for t in tags])
leg_est = np.array(["en:nutrition-fruits-vegetables-legumes-estimate-from-ingredients" in t for t in tags])
v = {k: np.array([val(x, k) for x in ext.fv_nutr], float) for k in
     ("fruits-vegetables-legumes", "fruits-vegetables-nuts", "fruits-vegetables-legumes-estimate-from-ingredients",
      "fruits-vegetables-nuts-estimate-from-ingredients")}
ext["entered"] = np.where(leg, v["fruits-vegetables-legumes"], v["fruits-vegetables-nuts"])
le, ne = v["fruits-vegetables-legumes-estimate-from-ingredients"], v["fruits-vegetables-nuts-estimate-from-ingredients"]
ext["operator"] = np.where(leg_est, np.where(np.isnan(le), v["fruits-vegetables-legumes"], le),
                           np.where(np.isnan(le), ne, le))
ext = ext.drop_duplicates("code_norm").set_index("code_norm")
r["entered_off"] = ext.entered.reindex(r.code_norm).values
r["operator_off"] = ext.operator.reindex(r.code_norm).values

# the archived model (the reported estimator), applied to the FDC record
A = "../Zenodo_archive/model/"
tf = joblib.load(A + "tfidf_vectorizer.joblib"); bst = lgb.Booster(model_file=A + "fvl_lightgbm.txt")
NUM = ["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "protein"]
X = sp.hstack([sp.csr_matrix(r[NUM].astype(float).fillna(-1).values), tf.transform(r.ingredients.fillna(""))]).tocsr()
r["model"] = np.clip(bst.predict(X), 0, 100)
r["terms_matched"] = np.diff(tf.transform(r.ingredients.fillna("")).indptr)
fdc_rec = set(pd.read_parquet("data/fdc_records.parquet", columns=["code_norm"]).code_norm)
r["in_fdc_label_complete_set"] = r.code_norm.isin(fdc_rec)

# blinded passes and adjudication
FV = "fvl_pct"
pa = pd.read_csv(f"{OUTDIR}/pass_A.tsv", sep="\t", dtype={"sample_id": str}).set_index("sample_id")
pb = pd.read_csv(f"{OUTDIR}/pass_B.tsv", sep="\t", dtype={"sample_id": str}).set_index("sample_id")
assert list(pa.index) == list(r.item) == list(pb.index)
a, b = pa[FV].astype(float).values, pb[FV].astype(float).values
okv = (pa.verifiable.str.upper() == "Y").values & (pb.verifiable.str.upper() == "Y").values
need = okv & ~((band(np.nan_to_num(a)) == band(np.nan_to_num(b))) & (np.abs(a - b) <= 10))
adj = pd.read_csv(f"{OUTDIR}/adjudication.tsv", sep="\t", dtype={"sample_id": str}).set_index("sample_id") \
    if os.path.exists(f"{OUTDIR}/adjudication.tsv") else pd.DataFrame(columns=["adjudicated_fvl"])
missing = [i for i, nd in zip(r.item, need) if nd and i not in adj.index]
assert not missing, f"adjudication needed for {missing}"
r["checked"] = [(float(adj.loc[i, "adjudicated_fvl"]) if nd else (x + y) / 2) if ok else np.nan
                for i, ok, nd, x, y in zip(r.item, okv, need, a, b)]
r["pass_A"], r["pass_B"], r["adjudicated"] = a, b, need

# grades on the FDC nutrient panel, with the FDC category mapping of usda_readiness.py
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "usda_readiness.py"), encoding="utf-8").read()
ns = {"re": re}
exec(src[src.index("BEV = ("):src.index("# ============================ 3.")], ns)
flags = [ns["map_flags"](c, t) for c, t in zip(r.branded_food_category.fillna(""), r.ingredients.fillna(""))]
core = ["energy_kj", "sugars", "satfat", "fat", "salt", "protein"]
r["gradable"] = r[core].notna().all(axis=1)
r["fiber_missing"] = r.fiber.isna()


def grade(i, fvl):
    if not r.gradable.iloc[i] or np.isnan(fvl):
        return ""
    q = r.iloc[i]; bev, water, cheese, fat, red, sweet = flags[i]
    x = NutriInput(energy=q.energy_kj, sugars=q.sugars, saturated_fat=q.satfat, fat=q.fat, salt=q.salt,
                   fiber=0.0 if np.isnan(q.fiber) else q.fiber, proteins=q.protein, fvl=float(fvl),
                   is_beverage=bev, is_water=water, is_cheese=cheese, is_fat_oil_nuts_seeds=fat,
                   is_red_meat_product=red, has_non_nutritive_sweetener=sweet)
    return compute_grade_2023(compute_score_2023(x)["score"], bev, water, fat).upper()


for k in ("entered_off", "checked", "model", "operator_off"):
    r[f"grade_{k}"] = [grade(i, x) for i, x in enumerate(r[k].values)]
r["grade_zero"] = [grade(i, 0.0) for i in range(n)]
r["grade_100"] = [grade(i, 100.0) for i in range(n)]
r["fvl_dependent"] = (r.grade_zero != r.grade_100) & r.gradable
r.to_parquet("data/fdc_overlap_analysis.parquet", index=False)

O = json.load(open("data/fdc_overlap_counts.json"))
g = r[r.gradable]
same = lambda x, y, d=g: int((d[x] == d[y]).sum())
O.update({
    "n": n, "in_modeling_sample": int(r.in_modeling_sample.sum()), "in_training_partition": int(r.in_training_partition.sum()),
    "in_fdc_label_complete_set": int(r.in_fdc_label_complete_set.sum()),
    "gradable": int(len(g)), "gradable_fiber_missing": int(g.fiber_missing.sum()), "fvl_dependent": int(g.fvl_dependent.sum()),
    "verifiable_both_passes": int(okv.sum()), "adjudicated": int(need.sum()),
    "passes_mean_abs_diff": float(np.nanmean(np.abs(a - b))),
    "fvl_mae_vs_checked": {k: float(np.nanmean(np.abs(r[k] - r.checked))) for k in ("entered_off", "model", "operator_off")},
    "fvl_mae_vs_entered": {k: float(np.nanmean(np.abs(r[k] - r.entered_off))) for k in ("model", "operator_off", "checked")},
    "grade_equal_to_entered": {k: same(f"grade_{k}", "grade_entered_off") for k in ("zero", "model", "operator_off", "checked")},
    "grade_equal_to_checked": {k: same(f"grade_{k}", "grade_checked") for k in ("zero", "model", "operator_off", "entered_off")},
    "zero_text_match": int((r.terms_matched == 0).sum()),
})
dep = g[g.fvl_dependent]
O["fvl_dependent_grade_equal_to_entered"] = {k: same(f"grade_{k}", "grade_entered_off", dep) for k in ("zero", "model", "operator_off")}
O["fvl_dependent_grade_equal_to_checked"] = {k: same(f"grade_{k}", "grade_checked", dep) for k in ("zero", "model", "operator_off", "entered_off")}
out_of_sample = g[~g.in_training_partition]
O["not_in_training"] = {"n": int(len(out_of_sample)),
                        "model_equal_to_entered": same("grade_model", "grade_entered_off", out_of_sample),
                        "model_equal_to_checked": same("grade_model", "grade_checked", out_of_sample)}
json.dump(O, open("data/fdc_overlap.json", "w", encoding="utf-8"), indent=1)
pd.set_option("display.width", 250)
print(r[["item", "description", "in_training_partition", "gradable", "fiber_missing", "entered_off", "checked",
         "model", "operator_off", "grade_entered_off", "grade_checked", "grade_model", "grade_operator_off",
         "grade_zero", "fvl_dependent"]].round(1).to_string())
print(json.dumps(O, indent=1))
print("[written] data/fdc_overlap.json, data/fdc_overlap_analysis.parquet")
