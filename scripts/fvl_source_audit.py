#!/usr/bin/env python3
"""
Who entered the "declared" FVL value, and does it matter? (Reviewer 1, comment 1)

The misc_tags en:nutrition-fruits-vegetables-legumes / -nuts record which
nutriment FIELD the operator's Nutri-Score computation read: the value entered
in the product's nutrition table, as opposed to the operator's own
estimate-from-ingredients or from-category values. They do not say WHO entered
that value. Open Food Facts accepts entries from two kinds of source:

  * the manufacturer, through the Producers Platform (direct upload or a GS1 /
    data-pool feed). Such a product has an `owner` (org-...) and the snapshot
    lists, in `owner_fields`, every field whose current value was imported from
    that owner;
  * any registered contributor, who usually transcribes the package.

This script classifies the source of the FVL value of every product in the
modeling sample from those two columns, then

  1. counts the sources;
  2. checks whether a value can be read off the ingredient statement (the value
     equals a percentage printed in the statement), i.e. whether a contributor
     could have transcribed it from the same text the model sees;
  3. scores the unchanged held-out predictions of the reported estimator
     separately for each source, with product-level bootstrap intervals.

Run: python fvl_source_audit.py [path-or-URL/to/food.parquet]
     (the pinned snapshot; only the code, owner and owner_fields columns are read)
Writes data/fvl_source_audit.json
"""
import sys, os, json, re, warnings
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import scipy.sparse as sp
import duckdb
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import lightgbm as lgb
from nutriscore_2023 import (NutriInput, flags_from_categories,
                             compute_score_2023, compute_grade_2023)

warnings.filterwarnings("ignore")
REV = "1855a5a9e906db6538c24c3b22c6631711430755"
DEFAULT = (f"https://huggingface.co/datasets/openfoodfacts/product-database/"
           f"resolve/{REV}/food.parquet")
PARQUET = sys.argv[1] if len(sys.argv) > 1 else (
    "data/food.parquet" if os.path.exists("data/food.parquet") else DEFAULT)
CACHE = "data/fvl_source_extract.parquet"
RNG, B = 42, 2000
GR = "abcde"
G2I = {g: i for i, g in enumerate(GR)}
NUM_COLS = ["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "proteins"]
HP = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8,
          colsample_bytree=0.6, random_state=RNG, n_jobs=4, verbose=-1)
OUT = {}

df = pd.read_parquet("data/declared_dataset.parquet")
df = df[df["fvl_declared"].between(0, 100)].reset_index(drop=True)
n = len(df)
y = df.fvl_declared.values

# ---- 1. source of the FVL value ---------------------------------------------
# owner and owner_fields are carried in the dataset (rebuild_declared_local.py /
# extract_declared.py); they are row-aligned with df, so no join is needed
meta = df[["owner", "owner_field_names"]]


def as_list(v):
    return [] if v is None or (isinstance(v, float) and np.isnan(v)) else list(v)


FVL_FIELD = re.compile(r"^fruits-vegetables-(nuts|legumes)(_100g|_value|_unit|_serving)?$")
owner = np.array([isinstance(o, str) and o.startswith("org-") for o in meta["owner"].values])
fvl_from_owner = np.array([any(FVL_FIELD.match(str(f)) for f in as_list(v))
                           for v in meta["owner_field_names"].values])
src = np.where(fvl_from_owner, "producer",
               np.where(owner, "producer record, contributor value", "contributor"))
all_owner_names = pd.Series([f for v in meta["owner_field_names"].values for f in as_list(v)
                             if str(f).startswith("fruits-vegetables")]).value_counts()
OUT["field_names_seen"] = {str(k): int(v) for k, v in all_owner_names.items()}
OUT["source_counts"] = {s: int((src == s).sum()) for s in
                        ("producer", "producer record, contributor value", "contributor")}
OUT["source_pct"] = {s: 100 * c / n for s, c in OUT["source_counts"].items()}
OUT["n"] = int(n)
print("source of the FVL value:", OUT["source_counts"])

# ---- 2. can the value be read off the ingredient statement? -----------------
PCT = re.compile(r"(\d{1,3}(?:[.,]\d+)?)\s*%")


def pcts(t):
    out = []
    for m in PCT.finditer(t or ""):
        try:
            v = float(m.group(1).replace(",", "."))
        except ValueError:
            continue
        if 0 < v <= 100:
            out.append(v)
    return out


P = [pcts(t) for t in df.ingredients_text]
has_pct = np.array([len(p) > 0 for p in P])
equals_pct = np.array([(yy > 0) and any(abs(yy - v) <= 0.5 for v in p) for yy, p in zip(y, P)])
OUT["ingredient_percentage"] = dict(
    statement_has_percentage=int(has_pct.sum()),
    statement_has_percentage_pct=100 * has_pct.mean(),
    value_equals_printed_percentage=int(equals_pct.sum()),
    value_equals_printed_percentage_pct=100 * equals_pct.mean(),
    by_source={s: dict(n=int((src == s).sum()),
                       equals_pct=float(100 * equals_pct[src == s].mean()) if (src == s).any() else None)
               for s in OUT["source_counts"]})
print("value equals a printed percentage:", int(equals_pct.sum()))

# ---- 3. performance of the reported estimator, by source ---------------------
flags_list = [flags_from_categories(ct, sw) for ct, sw in zip(df["categories_tags"], df["sweet"])]


def grade_of(i, fvl):
    r = df.iloc[i]; fl = flags_list[i]
    x = NutriInput(energy=r.energy_kj, sugars=r.sugars, saturated_fat=r.satfat, fat=r.fat,
                   salt=r.salt, fiber=r.fiber, proteins=r.proteins, fvl=float(fvl), **fl)
    return compute_grade_2023(compute_score_2023(x)["score"], fl["is_beverage"],
                              fl["is_water"], fl["is_fat_oil_nuts_seeds"])


idx = np.arange(n)
true_grade = np.array([grade_of(i, y[i]) for i in idx])
g0 = np.array([grade_of(i, 0.0) for i in idx])
sens = true_grade != g0
tr, te = train_test_split(idx, test_size=0.25, random_state=RNG, stratify=true_grade)
Xnum = df[NUM_COLS].fillna(-1).values.astype(float)
tf = TfidfVectorizer(min_df=5, max_features=4000, ngram_range=(1, 2), lowercase=True)
tf.fit(df.ingredients_text.iloc[tr])
Xt = tf.transform(df.ingredients_text)
build = lambda rows: sp.hstack([sp.csr_matrix(Xnum[rows]), Xt[rows]]).tocsr()
print("fitting ...", flush=True)
mdl = lgb.LGBMRegressor(**HP).fit(build(tr), y[tr])
hat = np.clip(mdl.predict(build(te)), 0, 100)
pred = np.array([G2I[grade_of(i, v)] for i, v in zip(te, hat)])
true = np.array([G2I[g] for g in true_grade[te]])
ok = pred == true
src_te, sens_te = src[te], sens[te]
OUT["test_overall"] = dict(n=int(len(te)), acc=float(ok.mean()),
                           n_sensitive=int(sens_te.sum()), acc_sensitive=float(ok[sens_te].mean()))


def boot(mask):
    rows = np.where(mask)[0]
    if len(rows) < 2:
        return None, None
    rng = np.random.RandomState(RNG)
    v = [ok[rng.choice(rows, len(rows), replace=True)].mean() for _ in range(B)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


OUT["test_by_source"] = {}
for s in OUT["source_counts"]:
    m = src_te == s
    ms = m & sens_te
    lo, hi = boot(ms)
    alo, ahi = boot(m)
    OUT["test_by_source"][s] = dict(
        n=int(m.sum()), acc=float(ok[m].mean()) if m.any() else None, acc_lo=alo, acc_hi=ahi,
        n_sensitive=int(ms.sum()), acc_sensitive=float(ok[ms].mean()) if ms.any() else None,
        acc_sensitive_lo=lo, acc_sensitive_hi=hi,
        fvl_mae=float(np.abs(hat[m] - y[te][m]).mean()) if m.any() else None)
    print(s, OUT["test_by_source"][s])

# products whose value is NOT a percentage printed in the statement
m = ~equals_pct[te]
lo, hi = boot(m & sens_te)
OUT["test_value_not_printed"] = dict(
    n=int(m.sum()), acc=float(ok[m].mean()), n_sensitive=int((m & sens_te).sum()),
    acc_sensitive=float(ok[m & sens_te].mean()), acc_sensitive_lo=lo, acc_sensitive_hi=hi)
print("value not printed in statement:", OUT["test_value_not_printed"])

# producer-supplied vs any contributor-entered value: paired-free difference
prod = src_te == "producer"
contr = ~prod
rng = np.random.RandomState(RNG)
rp, rc = np.where(prod & sens_te)[0], np.where(contr & sens_te)[0]
if len(rp) > 1 and len(rc) > 1:
    d = [ok[rng.choice(rp, len(rp))].mean() - ok[rng.choice(rc, len(rc))].mean()
         for _ in range(B)]
    OUT["sensitive_producer_minus_contributor"] = dict(
        delta=float(ok[rp].mean() - ok[rc].mean()),
        lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
        n_producer=int(len(rp)), n_contributor=int(len(rc)))
    print("difference", OUT["sensitive_producer_minus_contributor"])

with open("data/fvl_source_audit.json", "w", encoding="utf-8") as fh:
    json.dump(OUT, fh, indent=1)
print("[written] data/fvl_source_audit.json")
