#!/usr/bin/env python3
"""
Build the archive deposited with a DOI (Reviewer 2, comment 7): the code, the GTIN list of
the modeling sample with every partition used in the paper, the modeling dataset, and the
trained FVL estimator exactly as reported.

  model/     the reported estimator, refitted on the reported training partition with the
             reported hyperparameters and seed; the refit is accepted only if it reproduces
             the stored held-out predictions (data/paired_predictions.parquet, 2 decimals)
             for every one of the held-out products, and the saved files are reloaded and
             checked again in the same way.
  data/      modeling_sample_gtins.csv: one row per product of the modeling sample, with the
             reported train/test partition, the FVL stratum, the product-level and
             brand-grouped cross-validation folds, the transport partition and the source of
             the entered FVL value;  modeling_dataset.parquet: the inputs and the target.
  code/      every analysis and build script, the category taxonomy files, requirements.txt.
  README.md, LICENSE files, CITATION.cff, .zenodo.json.

Run from "raw data":  PYTHONPATH=scripts python scripts/export_archive.py <outdir> [doi]
Writes <outdir>/... and data/archive_manifest.json (counts and checks, for the manuscript).
"""
import sys, os, re, json, shutil, hashlib, datetime
import numpy as np
import pandas as pd
import scipy.sparse as sp
import joblib
import sklearn, lightgbm as lgb
from sklearn.model_selection import train_test_split, StratifiedKFold, StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse.csgraph import connected_components
from nutriscore_2023 import NutriInput, flags_from_categories, compute_score_2023, compute_grade_2023

OUTDIR = sys.argv[1]
DOI = sys.argv[2] if len(sys.argv) > 2 else None
RNG, K = 42, 4
G2I = {g: i for i, g in enumerate("abcde")}
NUM_COLS = ["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "proteins"]
HP = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8,
          colsample_bytree=0.6, random_state=RNG, n_jobs=4, verbose=-1)
TF = dict(min_df=5, max_features=4000, ngram_range=(1, 2), lowercase=True)
for sub in ("model", "data", "code", "code/scripts", "code/ref"):
    os.makedirs(os.path.join(OUTDIR, sub), exist_ok=True)
MAN = {"built": datetime.date.today().isoformat()}

# ---- modeling sample, reference grade and reported split (as operator_paired_comparison.py)
df = pd.read_parquet("data/declared_dataset.parquet")
df = df[df["fvl_declared"].between(0, 100)].reset_index(drop=True)
n = len(df)
y = df.fvl_declared.values.astype(float)
flags = [flags_from_categories(ct, sw) for ct, sw in zip(df["categories_tags"], df["sweet"])]


def grade_of(i, fvl):
    r = df.iloc[i]; fl = flags[i]
    x = NutriInput(energy=r.energy_kj, sugars=r.sugars, saturated_fat=r.satfat, fat=r.fat,
                   salt=r.salt, fiber=r.fiber, proteins=r.proteins, fvl=float(fvl), **fl)
    return G2I[compute_grade_2023(compute_score_2023(x)["score"], fl["is_beverage"],
                                  fl["is_water"], fl["is_fat_oil_nuts_seeds"])]


idx = np.arange(n)
true = np.array([grade_of(i, y[i]) for i in idx])
g0 = np.array([grade_of(i, 0.0) for i in idx])
g100 = np.array([grade_of(i, 100.0) for i in idx])
tr, te = train_test_split(idx, test_size=0.25, random_state=RNG, stratify=np.array(list("abcde"))[true])
PP = pd.read_parquet("data/paired_predictions.parquet")
assert (PP.code.values == df.code.values).all()
assert set(te) == set(np.where(PP.in_reported_test_set.values)[0]), "split differs from the paper"
stratum = np.where(true != g0, "FVL-sensitive", np.where(g0 != g100, "Overestimation-exposed", "FVL-invariant"))
assert (stratum == PP.stratum.values).all()
GR = np.array(list("ABCDE"))
assert (GR[true] == PP.reference_grade.values).all()

# ---- the reported estimator ---------------------------------------------------------
Xnum = df[NUM_COLS].fillna(-1).values.astype(float)
tf = TfidfVectorizer(**TF).fit(df.ingredients_text.iloc[tr])
build = lambda vec, rows: sp.hstack([sp.csr_matrix(Xnum[rows]),
                                     vec.transform(df.ingredients_text.iloc[rows])]).tocsr()
model = lgb.LGBMRegressor(**HP).fit(build(tf, tr), y[tr])
hat = np.clip(model.predict(build(tf, te)), 0, 100)
stored = PP.model_fvl_heldout.values[te]
MAN["refit_reproduces_heldout"] = dict(n=int(len(te)), equal_2dp=int((np.round(hat, 2) == stored).sum()),
                                       max_abs_diff=float(np.abs(hat - stored).max()))
print("refit vs stored:", MAN["refit_reproduces_heldout"], flush=True)
assert MAN["refit_reproduces_heldout"]["equal_2dp"] == len(te), "refit does not reproduce the paper"

M = os.path.join(OUTDIR, "model")
model.booster_.save_model(os.path.join(M, "fvl_lightgbm.txt"))
joblib.dump(tf, os.path.join(M, "tfidf_vectorizer.joblib"))
json.dump(dict(feature_order=NUM_COLS + ["tfidf:" + t for t in tf.get_feature_names_out()],
               numeric_missing_value=-1, numeric_units="per 100 g; energy in kJ; salt in g",
               tfidf_params={k: (list(v) if isinstance(v, tuple) else v) for k, v in TF.items()},
               vocabulary={t: int(i) for t, i in tf.vocabulary_.items()}, idf=tf.idf_.tolist(),
               lightgbm_params=HP, output="predicted FVL percentage, clipped to 0-100, passed unrounded "
               "to the 2023 scorer"),
          open(os.path.join(M, "feature_spec.json"), "w", encoding="utf-8"))
# reload check: the saved files alone reproduce the stored predictions
tf2 = joblib.load(os.path.join(M, "tfidf_vectorizer.joblib"))
b2 = lgb.Booster(model_file=os.path.join(M, "fvl_lightgbm.txt"))
hat2 = np.clip(b2.predict(build(tf2, te)), 0, 100)
MAN["reloaded_reproduces_heldout"] = int((np.round(hat2, 2) == stored).sum())
assert MAN["reloaded_reproduces_heldout"] == len(te)
print("reloaded files reproduce", MAN["reloaded_reproduces_heldout"], "of", len(te), flush=True)

# ---- folds and partitions -------------------------------------------------------------
meta = pd.read_parquet("data/related_meta.parquet").drop_duplicates("code").set_index("code").reindex(df.code)
as_list = lambda v: [str(x) for x in v] if v is not None and not isinstance(v, float) else []
brand = [as_list(v)[:1] for v in meta["brands_tags"].values]
first, r_, c_ = {}, [], []
for i, ks in enumerate(brand):
    for k in ks:
        if k in first:
            r_.append(i); c_.append(first[k])
        else:
            first[k] = i
BRAND = connected_components(sp.coo_matrix((np.ones(len(r_)), (r_, c_)), shape=(n, n)), directed=False)[1]
fold_cv, fold_bcv = np.full(n, -1), np.full(n, -1)
for k, (_, ev) in enumerate(StratifiedKFold(K, shuffle=True, random_state=RNG).split(idx, true)):
    fold_cv[ev] = k + 1
for k, (_, ev) in enumerate(StratifiedGroupKFold(K, shuffle=True, random_state=RNG).split(idx, true, BRAND)):
    fold_bcv[ev] = k + 1
assert (fold_cv > 0).all() and (fold_bcv > 0).all()
is_fr = df.country1.fillna("").str.contains("france").values
FVL_FIELD = re.compile(r"^fruits-vegetables-(nuts|legumes)(_100g|_value|_unit|_serving)?$")
lst = lambda v: [] if v is None or (isinstance(v, float) and np.isnan(v)) else list(v)
owner = np.array([isinstance(o, str) and o.startswith("org-") for o in df["owner"].values])
from_owner = np.array([any(FVL_FIELD.match(str(f)) for f in lst(v)) for v in df["owner_field_names"].values])
src = np.where(from_owner, "manufacturer", np.where(owner, "contributor, on a manufacturer record", "contributor"))
gt = pd.DataFrame({
    "record": np.arange(1, n + 1), "gtin": df.code.astype(str).values,
    "reported_partition": np.where(np.isin(idx, te), "test", "train"),
    "fvl_stratum": stratum,
    "product_cv_fold": fold_cv, "brand_grouped_cv_fold": fold_bcv,
    "transport_partition": np.where(is_fr, "France (training)", "non-French (evaluation)"),
    "first_market": df.country1.values,
    "declared_fvl_source": src})
gt.to_csv(os.path.join(OUTDIR, "data", "modeling_sample_gtins.csv"), index=False, encoding="utf-8")
keep = ["code", "fvl_declared", "fvl_operator_estimate"] + NUM_COLS + [
    "ingredients_text", "categories_tags", "cat_leaf", "sweet", "country1", "grade_off", "score_off"]
df[keep].to_parquet(os.path.join(OUTDIR, "data", "modeling_dataset.parquet"), index=False)
MAN["gtins"] = dict(
    n=int(n), unique=int(gt.gtin.nunique()), train=int((gt.reported_partition == "train").sum()),
    test=int((gt.reported_partition == "test").sum()),
    test_sensitive=int(((gt.reported_partition == "test") & (gt.fvl_stratum == "FVL-sensitive")).sum()),
    transport_train=int(is_fr.sum()), transport_eval=int((~is_fr).sum()),
    source={s: int((src == s).sum()) for s in np.unique(src)})
print("GTIN list:", MAN["gtins"], flush=True)
dupl = gt[gt.gtin.duplicated(keep=False)]
MAN["gtins"]["duplicate_gtins"] = [dict(gtin=g_, records=[int(r) for r in d_.record],
                                        partitions=list(d_.reported_partition), strata=list(d_.fvl_stratum))
                                   for g_, d_ in dupl.groupby("gtin")]
print("duplicated GTINs:", MAN["gtins"]["duplicate_gtins"], flush=True)
# a barcode stored as two snapshot records is kept as two rows, as in the paper; none may be
# FVL-sensitive, or the duplicate would bear on the reported comparisons
assert all("FVL-sensitive" not in d["strata"] for d in MAN["gtins"]["duplicate_gtins"])

# ---- code -------------------------------------------------------------------------------
SKIP = {"build_response.py", "build_response_2.py"}       # response letters, not analysis
scripts = sorted(f for f in os.listdir("scripts") if f.endswith((".py", ".sh", ".js")) and f not in SKIP)
for f in scripts:
    shutil.copy2(os.path.join("scripts", f), os.path.join(OUTDIR, "code", "scripts", f))
for f in os.listdir("ref"):
    shutil.copy2(os.path.join("ref", f), os.path.join(OUTDIR, "code", "ref", f))
pk = ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "duckdb", "pyarrow", "joblib", "shap",
      "matplotlib", "python-docx", "pymupdf", "sentence-transformers", "torch"]
from importlib.metadata import version
open(os.path.join(OUTDIR, "code", "requirements.txt"), "w").write(
    f"# Python {sys.version.split()[0]}\n" + "".join(f"{p}=={version(p)}\n" for p in pk))
MAN["n_scripts"] = len(scripts)
MAN["scripts"] = scripts

# ---- predict example ------------------------------------------------------------------
open(os.path.join(OUTDIR, "model", "predict_fvl.py"), "w", encoding="utf-8").write('''#!/usr/bin/env python3
"""Load the archived FVL estimator, predict the FVL value of the held-out products of the
modeling sample, and grade them with the version-pinned 2023 scorer.
Run from the archive root:  PYTHONPATH=code/scripts python model/predict_fvl.py"""
import os, numpy as np, pandas as pd, scipy.sparse as sp, joblib, lightgbm as lgb
os.chdir("code")                      # the scorer reads ref/ relative to this folder
from nutriscore_2023 import NutriInput, flags_from_categories, compute_score_2023, compute_grade_2023
NUM = ["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "proteins"]
df = pd.read_parquet("../data/modeling_dataset.parquet")
part = pd.read_csv("../data/modeling_sample_gtins.csv", dtype={"gtin": str})
assert (part.gtin.values == df.code.astype(str).values).all()
te = np.where(part.reported_partition.values == "test")[0]
tf = joblib.load("../model/tfidf_vectorizer.joblib")
bst = lgb.Booster(model_file="../model/fvl_lightgbm.txt")
X = sp.hstack([sp.csr_matrix(df[NUM].fillna(-1).values[te].astype(float)),
               tf.transform(df.ingredients_text.iloc[te])]).tocsr()
fvl = np.clip(bst.predict(X), 0, 100)
def grade(i, v):
    r = df.iloc[i]; fl = flags_from_categories(r.categories_tags, r.sweet)
    x = NutriInput(energy=r.energy_kj, sugars=r.sugars, saturated_fat=r.satfat, fat=r.fat, salt=r.salt,
                   fiber=r.fiber, proteins=r.proteins, fvl=float(v), **fl)
    return compute_grade_2023(compute_score_2023(x)["score"], fl["is_beverage"], fl["is_water"],
                              fl["is_fat_oil_nuts_seeds"])
pred = np.array([grade(i, v) for i, v in zip(te, fvl)])
ref = np.array([grade(i, df.fvl_declared.iloc[i]) for i in te])
print(f"held-out products: {len(te)}; grade accuracy {np.mean(pred == ref):.3f}")
''')

# ---- descriptive files ----------------------------------------------------------------
ARTICLE = ("Estimating the Nutri-Score Grade of Packaged Foods from Incomplete Label Data: Development and "
           "Data-Readiness Assessment of a Machine Learning Model for Front-of-Pack Nutrient Profiling")
TITLE = ("Code, modeling-sample GTIN list, and trained model for: Estimating the Nutri-Score "
         "Grade of Packaged Foods from Incomplete Label Data")
AUTH = [("Back, Joung Hwan", "Daejeon University"), ("Kim, Donghan", "Daejeon University"),
        ("Jeong, Yewon", "Daejeon University"), ("Youn, Bo-Young", "Daejeon University")]
g = MAN["gtins"]
dup_note = " ".join(
    f"GTIN {d['gtin']} is stored as {len(d['records'])} separate records in the pinned snapshot "
    f"(records {', '.join(map(str, d['records']))} here), with slightly different nutrient values; both "
    f"records were kept, as in the article, and fell in the {' and '.join(d['partitions'])} partitions, "
    f"in the {d['strata'][0]} stratum, in which every method returns the reference grade."
    for d in MAN["gtins"]["duplicate_gtins"]) or "Every GTIN occurs once."
readme = f"""# {TITLE}

Archive accompanying the article "{ARTICLE}" (Nutrients, revision).
{"DOI of this archive: https://doi.org/" + DOI if DOI else ""}

## Contents

| Folder | Content |
|---|---|
| `data/modeling_sample_gtins.csv` | The {g['n']:,} records of the modeling sample ({g['unique']:,} distinct GTIN barcodes; see the note below), one row each, in the order of `modeling_dataset.parquet`, with the reported train/test partition ({g['train']:,} / {g['test']:,}), the FVL stratum (Section 2.5 of the article), the product-level and brand-grouped 4-fold cross-validation folds, the France-to-non-French transport partition ({g['transport_train']:,} / {g['transport_eval']:,}), the first market, and the source of the entered FVL value. |
| `data/modeling_dataset.parquet` | The inputs and target of the same products, read from the pinned Open Food Facts snapshot: entered FVL value, the operator's ingredient-based estimate, the seven per-100 g nutrients, ingredient statement, category tags, sweetener flag, first market, and the grade and score published by the operator. |
| `model/` | The reported FVL estimator (LightGBM, 400 trees, learning rate 0.05, 63 leaves, row subsampling 0.8, feature subsampling 0.6, seed 42) fitted on the {g['train']:,} training products, with its TF-IDF vectorizer (4,000 unigram and bigram features, minimum document frequency 5), the feature specification, and `predict_fvl.py`, which reproduces the held-out predictions and grades. The saved files reproduce the held-out predictions reported in the article for all {g['test']:,} test products. |
| `code/scripts/` | Every analysis and build script ({MAN['n_scripts']} files), including the version-pinned 2023 Nutri-Score scorer `nutriscore_2023.py`. |
| `code/ref/` | The Open Food Facts category taxonomy and the category-flag sets used by the scorer. |
| `code/requirements.txt` | Package versions used. |

## Note on duplicate barcodes

{dup_note}

## Source data

Open Food Facts snapshot: Hugging Face dataset `openfoodfacts/product-database`, file
`food.parquet`, commit 1855a5a9e906db6538c24c3b22c6631711430755 (Open Database License).
USDA FoodData Central Branded Foods, accessed 2026-06-11 (public domain).
The scripts read the snapshot remotely or from a local copy; `rerun_revision.sh` lists the order.

## Reproducing the held-out result

    PYTHONPATH=code/scripts python model/predict_fvl.py

## Licenses

Code (`code/`, `model/predict_fvl.py`): MIT License. Data (`data/`): derived from Open Food
Facts and distributed under the Open Database License 1.0 (ODbL); contents under the Database
Contents License. Trained model files (`model/`): Creative Commons Attribution 4.0; the model
is a Produced Work of the ODbL-licensed Open Food Facts database. See the LICENSE files.
"""
open(os.path.join(OUTDIR, "README.md"), "w", encoding="utf-8").write(readme)
yr = datetime.date.today().year
open(os.path.join(OUTDIR, "LICENSE-code.txt"), "w").write(
    f"MIT License\n\nCopyright (c) {yr} " + ", ".join(a.split(", ")[1] + " " + a.split(", ")[0] for a, _ in AUTH) +
    "\n\nPermission is hereby granted, free of charge, to any person obtaining a copy of this software and "
    "associated documentation files (the \"Software\"), to deal in the Software without restriction, including "
    "without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell "
    "copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the "
    "following conditions:\n\nThe above copyright notice and this permission notice shall be included in all "
    "copies or substantial portions of the Software.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF "
    "ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A "
    "PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY "
    "CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF "
    "OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.\n")
open(os.path.join(OUTDIR, "LICENSE-data.txt"), "w").write(
    "The files in data/ are derived from the Open Food Facts database (https://world.openfoodfacts.org), "
    "made available under the Open Database License v1.0: https://opendatacommons.org/licenses/odbl/1-0/ . "
    "Individual contents are under the Database Contents License: "
    "https://opendatacommons.org/licenses/dbcl/1-0/ . Attribution: Open Food Facts contributors.\n")
open(os.path.join(OUTDIR, "LICENSE-model.txt"), "w").write(
    "The trained model files in model/ are licensed under Creative Commons Attribution 4.0 International "
    "(https://creativecommons.org/licenses/by/4.0/). The model was trained on data from the Open Food Facts "
    "database, available under the Open Database License v1.0; attribution: Open Food Facts contributors.\n")
cff = ["cff-version: 1.2.0", "message: If you use this archive, please cite it as below.",
       f'title: "{TITLE}"', "version: revision-2", f"date-released: {MAN['built']}", "authors:"]
for a, aff in AUTH:
    fam, giv = a.split(", ")
    cff += [f'  - family-names: "{fam}"', f'    given-names: "{giv}"', f'    affiliation: "{aff}"']
if DOI:
    cff.append(f"doi: {DOI}")
open(os.path.join(OUTDIR, "CITATION.cff"), "w", encoding="utf-8").write("\n".join(cff) + "\n")
json.dump({"title": TITLE, "upload_type": "software", "version": "revision-2",
           "description": "Code, the GTIN list of the 12,565-product modeling sample with every partition "
           "used in the article, the modeling dataset, and the trained fruit, vegetable, and legume (FVL) "
           "estimator, for the article on recovering the 2023 Nutri-Score grade when the FVL percentage is missing. "
           "Licenses differ by part: the code is under the MIT License (the license field of this record); the "
           "data files are a Produced Work of the Open Food Facts database under the Open Database License v1.0, "
           "with the individual contents under the Database Contents License v1.0; the trained model files are "
           "under Creative Commons Attribution 4.0 International. See the LICENSE files.",
           "creators": [{"name": a, "affiliation": aff} for a, aff in AUTH],
           "license": "MIT", "keywords": ["Nutri-Score", "nutrient profiling", "Open Food Facts",
                                          "machine learning", "food composition database"],
           "related_identifiers": [{"identifier": "https://github.com/jmyoun07/nutriscore-ml",
                                    "relation": "isSupplementTo", "scheme": "url"}]},
          open(os.path.join(OUTDIR, ".zenodo.json"), "w", encoding="utf-8"), indent=1)

# ---- checksums --------------------------------------------------------------------------
sums = []
for root, _, files in os.walk(OUTDIR):
    for f in sorted(files):
        if f == "SHA256SUMS.txt":
            continue
        p = os.path.join(root, f)
        sums.append(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {os.path.relpath(p, OUTDIR).replace(os.sep, '/')}")
open(os.path.join(OUTDIR, "SHA256SUMS.txt"), "w").write("\n".join(sorted(sums, key=lambda s: s[66:])) + "\n")
MAN["n_files"] = len(sums)
MAN["doi"] = DOI
json.dump(MAN, open("data/archive_manifest.json", "w", encoding="utf-8"), indent=1)
print("[written]", OUTDIR, "and data/archive_manifest.json;", len(sums), "files")
