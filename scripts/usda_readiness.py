#!/usr/bin/env python3
"""
FoodData Central (FDC) external data-readiness assessment (Reviewer 1, comment 2).

The submitted manuscript reported that forcing FVL to zero changed the grade for
9.4% of "a sampled FDC subset" without stating the FVL source, the sampling
procedure or the sample size. This script replaces that figure with a fully
specified, reproducible analysis:

  * no sampling: every label-complete FDC record is analyzed (n reported below);
  * the FVL source is stated and three sources are compared side by side --
    zero substitution, the ingredient-keyword rule of Table 3, and the trained
    LightGBM model of Table 3 applied to FDC inputs;
  * the category treatment is stated, and the analysis is run both with all
    records treated as general foods (as in the submitted version) and with a
    documented mapping of FDC branded_food_category to the Nutri-Score
    sub-table flags.

It also quantifies why a genuine external validation of grade recovery is not
possible on FDC: FDC carries no fruit, vegetable and legume field, so no
independent reference grade can be computed there.

Run: PYTHONPATH=scripts python scripts/usda_readiness.py <fdc_usable.parquet> [out.json]
"""
# The category-mean FVL feature was removed from the estimator: it put each
# training product's own declared value into the mean that product then received,
# and category_feature_audit.py shows the feature contributes nothing once that
# leak is removed. The category mean remains as an imputation BASELINE.
import sys, os, re, json, warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import lightgbm as lgb
from nutriscore_2023 import (NutriInput, flags_from_categories,
                             compute_score_2023, compute_grade_2023)

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

FDC = sys.argv[1]
OUTJSON = sys.argv[2] if len(sys.argv) > 2 else "data/usda_readiness_results.json"
RNG = 42
GR = "abcde"
G2I = {g: i for i, g in enumerate(GR)}
NUM_COLS = ["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "proteins"]
CHUNK = 150_000
out = {}

# ============================ 1. refit the published model ===================
print("## 1. Refitting the Table 3 full model on the OFF declared-FVL training partition")
off = pd.read_parquet("data/declared_dataset.parquet")
off = off[off["fvl_declared"].between(0, 100)].reset_index(drop=True)
off_flags = [flags_from_categories(ct, sw) for ct, sw in zip(off["categories_tags"], off["sweet"])]


def off_grade(i, fvl):
    r = off.iloc[i]
    fl = off_flags[i]
    x = NutriInput(energy=r.energy_kj, sugars=r.sugars, saturated_fat=r.satfat, fat=r.fat,
                   salt=r.salt, fiber=r.fiber, proteins=r.proteins, fvl=float(fvl), **fl)
    return compute_grade_2023(compute_score_2023(x)["score"], fl["is_beverage"],
                              fl["is_water"], fl["is_fat_oil_nuts_seeds"])


idx = np.arange(len(off))
y_fvl = off.fvl_declared.values
true_grade = np.array([off_grade(i, y_fvl[i]) for i in idx])
tr, te = train_test_split(idx, test_size=0.25, random_state=RNG, stratify=true_grade)

tfidf = TfidfVectorizer(min_df=5, max_features=4000, ngram_range=(1, 2), lowercase=True)
tfidf.fit(off.ingredients_text.iloc[tr])
off_num = off[["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "proteins"]].fillna(-1).values
cat_mean = off.iloc[tr].groupby("cat_leaf")["fvl_declared"].mean()
global_mean = float(off.fvl_declared.iloc[tr].mean())
off_cat = off.cat_leaf.map(cat_mean).fillna(global_mean).values.reshape(-1, 1)
Xtr = sp.hstack([sp.csr_matrix(off_num[tr]),
                 tfidf.transform(off.ingredients_text.iloc[tr])]).tocsr()
model = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8,
                          colsample_bytree=0.6, random_state=RNG, n_jobs=4, verbose=-1)
model.fit(Xtr, y_fvl[tr])
print(f"   training products: {len(tr):,}; the estimator uses the nutrient vector and the ingredient text only")

# keyword rule of Table 3, refitted on the same training partition
KW = (r"(fruit|vegetable|legume|tomato|apple|orange|carrot|potato|pea|bean|lentil|nut|almond|"
      r"fraise|pomme|tomate|légume|fruits|carotte|haricot|noiset|amande|olive|pomme de terre|"
      r"oignon|onion|spinach|épinard)")


def kw_density(t):
    t = (t or "").lower()
    toks = re.findall(r"[a-zà-ÿ]+", t)
    if not toks:
        return 0.0
    return len(re.findall(KW, t)) / max(len(toks), 1)


kwd_tr = np.array([kw_density(t) for t in off.ingredients_text.iloc[tr]])
kw_coef = np.polyfit(kwd_tr, y_fvl[tr], 1)
out["off_training_n"] = int(len(tr))
out["cat_mean_fallback"] = None   # the estimator no longer uses a category feature

# ============================ 2. FDC category -> flag mapping ================
# Explicit, auditable rules on the lowercased branded_food_category string.
# Beverage takes precedence over the fat/oil/nuts/seeds set, as in the OFF logic.
BEV = (r"drink|beverage|juice|soda|\bwater\b|\btea\b|teas\b|coffee|milk|nectar|cordial|"
       r"lemonade|smoothie|infusion|tisane")
BEV_NOT = r"additive|variety pack|frozen fruit|enhancer|soup"
WATER = r"^(water|packaged water)$"
CHEESE = r"cheese"
CHEESE_NOT = r"sauce|flavou?r"
FAT = (r"oils edible|cooking oil|vegetable & cooking|nut & seed butter|nuts/seeds|"
       r"butter & spread|butter/butter|^cream$|cream/cream|snack foods - nuts|nut bars|"
       r"fruit/nuts/seeds")
RED = r"bacon|sausage|salami|pepperoni|cold cuts|hotdog|brats|cured meat|\bbeef\b|\bpork\b|\blamb\b"
SWEETENER = (r"sucralose|aspartame|acesulfame|saccharin|steviol|stevia|neotame|advantame|"
             r"erythritol|sorbitol|maltitol|xylitol|sucralos")


def map_flags(cat, ing):
    c = (cat or "").lower()
    bev = bool(re.search(BEV, c)) and not bool(re.search(BEV_NOT, c))
    water = bool(re.search(WATER, c.strip()))
    cheese = bool(re.search(CHEESE, c)) and not bool(re.search(CHEESE_NOT, c))
    fat = bool(re.search(FAT, c)) and not bev
    red = bool(re.search(RED, c))
    sweet = bool(re.search(SWEETENER, (ing or "").lower())) if bev else False
    return bev, water, cheese, fat, red, sweet


# ============================ 3. load FDC usable set =========================
print("\n## 2. FDC label-complete set")
fdc = pd.read_parquet(FDC)
N = len(fdc)
print(f"   records analyzed: {N:,}  (no sampling: the entire label-complete set)")
out["fdc_n"] = int(N)
out["fdc_distinct_gtin"] = int(fdc.gtin_upc.astype("string").str.lstrip("0").nunique())

ing = fdc["ingredients"].fillna("").to_numpy()
cats = fdc["branded_food_category"].fillna("").to_numpy()
fnum = np.column_stack([fdc.energy_kj.values, fdc.sugars.values, fdc.satfat.values,
                        fdc.fat.values, fdc.salt.values, fdc.fiber.values,
                        fdc.protein.values]).astype(float)
fnum = np.nan_to_num(fnum, nan=-1.0)

print("   mapping branded_food_category to Nutri-Score sub-table flags...", flush=True)
flagmat = np.array([map_flags(c, t) for c, t in zip(cats, ing)], dtype=bool)
names = ["is_beverage", "is_water", "is_cheese", "is_fat_oil_nuts_seeds",
         "is_red_meat_product", "has_non_nutritive_sweetener"]
out["flag_counts"] = {}
for j, nm in enumerate(names):
    k = int(flagmat[:, j].sum())
    out["flag_counts"][nm] = k
    print(f"     {nm:30} {k:>9,} ({100*k/N:.2f}%)")

# ============================ 4. FVL estimates ===============================
print("\n## 3. FVL estimates on FDC inputs", flush=True)
fvl_model = np.empty(N)
nnz_text = np.empty(N, dtype=np.int32)
for s in range(0, N, CHUNK):
    e = min(s + CHUNK, N)
    Xt = tfidf.transform(ing[s:e])
    nnz_text[s:e] = np.diff(Xt.indptr)
    X = sp.hstack([sp.csr_matrix(fnum[s:e]), Xt]).tocsr()
    fvl_model[s:e] = np.clip(model.predict(X), 0, 100)
    print(f"     {e:,}/{N:,}", flush=True)

fvl_kw = np.clip(np.polyval(kw_coef, np.array([kw_density(t) for t in ing])), 0, 100)
zero_text = int((nnz_text == 0).sum())
print(f"   ingredient-text vocabulary transfer: {zero_text:,} records ({100*zero_text/N:.2f}%) "
      f"matched no training term; median matched terms {int(np.median(nnz_text))}")
out["text_transfer"] = dict(zero_match_n=zero_text, zero_match_pct=100 * zero_text / N,
                            median_terms=int(np.median(nnz_text)),
                            mean_terms=float(nnz_text.mean()))
for nm, v in [("model", fvl_model), ("keyword rule", fvl_kw)]:
    print(f"   FVL {nm:13} mean={v.mean():5.2f} median={np.median(v):5.2f} "
          f">=40: {100*(v>=40).mean():.2f}%  ==0: {100*(v<=0.0001).mean():.2f}%")
out["fvl_dist"] = {nm: dict(mean=float(v.mean()), median=float(np.median(v)),
                            ge40_pct=100 * float((v >= 40).mean()))
                   for nm, v in [("model", fvl_model), ("keyword", fvl_kw)]}

# ============================ 5. grades ======================================
def grades(fvl, use_flags):
    g = np.empty(N, dtype="<U1")
    for i in range(N):
        if use_flags:
            bev, water, cheese, fat, red, sweet = flagmat[i]
        else:
            bev = water = cheese = fat = red = sweet = False
        r = fnum[i]
        x = NutriInput(energy=r[0], sugars=r[1], saturated_fat=r[2], fat=r[3], salt=r[4],
                       fiber=r[5], proteins=r[6], fvl=float(fvl[i]),
                       is_beverage=bev, is_water=water, is_cheese=cheese,
                       is_fat_oil_nuts_seeds=fat, is_red_meat_product=red,
                       has_non_nutritive_sweetener=sweet)
        g[i] = compute_grade_2023(compute_score_2023(x)["score"], bev, water, fat)
    return g


def summarize(tag, g0, gx, fvl):
    i0 = np.array([G2I[c] for c in g0])
    ix = np.array([G2I[c] for c in gx])
    ch = i0 != ix
    better = (ix < i0) & ch
    hi = fvl >= 40
    d = dict(
        changed_n=int(ch.sum()), changed_pct=100 * float(ch.mean()),
        improved_share_of_changes=100 * float(better.sum() / max(ch.sum(), 1)),
        two_or_more_n=int((np.abs(ix - i0) >= 2).sum()),
        two_or_more_pct=100 * float((np.abs(ix - i0) >= 2).mean()),
        hi_fvl_n=int(hi.sum()), hi_fvl_pct=100 * float(hi.mean()),
        changed_within_hi_pct=100 * float(ch[hi].mean()) if hi.sum() else float("nan"),
        dist_zero={k: int(v) for k, v in zip(*np.unique(g0, return_counts=True))},
        dist_est={k: int(v) for k, v in zip(*np.unique(gx, return_counts=True))},
    )
    print(f"   [{tag}] grade changed for {d['changed_n']:,} of {N:,} ({d['changed_pct']:.2f}%); "
          f"{d['improved_share_of_changes']:.1f}% of changes improved the grade; "
          f"{d['two_or_more_pct']:.2f}% changed by two grades or more")
    print(f"        FVL>=40 for {d['hi_fvl_n']:,} ({d['hi_fvl_pct']:.2f}%); within those, "
          f"{d['changed_within_hi_pct']:.1f}% changed")
    print(f"        grade distribution, FVL=0  : " +
          "  ".join(f"{k.upper()} {100*v/N:.1f}%" for k, v in sorted(d['dist_zero'].items())))
    print(f"        grade distribution, estimate: " +
          "  ".join(f"{k.upper()} {100*v/N:.1f}%" for k, v in sorted(d['dist_est'].items())))
    return d


print("\n## 4. Grade impact of the withheld FVL value, all records treated as general foods",
      flush=True)
g0_gen = grades(np.zeros(N), False)
gm_gen = grades(fvl_model, False)
out["general"] = {}
out["general"]["model"] = summarize("general / model", g0_gen, gm_gen, fvl_model)
out["general"]["keyword"] = summarize("general / keyword", g0_gen, grades(fvl_kw, False), fvl_kw)

print("\n## 5. Same analysis with the documented category mapping applied", flush=True)
g0_map = grades(np.zeros(N), True)
gm_map = grades(fvl_model, True)
out["mapped"] = {}
out["mapped"]["model"] = summarize("mapped / model", g0_map, gm_map, fvl_model)
# per-record values for the category audit (fdc_category_audit.py, Reviewer 1 comment 5)
rec = pd.DataFrame({"code_norm": fdc.gtin_upc.astype("string").str.lstrip("0").values,
                    "fvl_model": fvl_model.astype("float32"),
                    "g0_general": g0_gen, "gm_general": gm_gen, "g0_mapped": g0_map,
                    "gm_mapped": gm_map})
for j, nm in enumerate(names):
    rec[f"map_{nm}"] = flagmat[:, j]
for c_ in ("energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "protein"):
    rec[c_] = fdc[c_].values
rec.to_parquet("data/fdc_records.parquet", index=False)
print("   [written] data/fdc_records.parquet")
out["mapped"]["keyword"] = summarize("mapped / keyword", g0_map, grades(fvl_kw, True), fvl_kw)

# ============================ 6. validation feasibility ======================
print("\n## 6. Feasibility of a genuine external validation on FDC")
print("   FDC nutrient table contains no fruit, vegetable and legume field, so no reference")
print("   grade can be computed from FDC records alone. The only independent reference values")
print("   available are the manufacturer-declared FVL values held in OFF, which overlap FDC")
print("   for 25 barcodes (counted and reported one by one by fdc_overlap.py; an earlier version")
print("   of this line gave 23). An FVL-reference external validation of grade")
print("   recovery is therefore not powered on these two databases.")
out["validation_feasibility"] = dict(fdc_fvl_fields=0, declared_overlap_barcodes=25)  # from fdc_overlap.py

with open(OUTJSON, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print(f"\n[written] {OUTJSON}")
