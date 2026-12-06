#!/usr/bin/env python3
"""
How the France-to-non-French partitions were formed, how far apart they are, and
how precise the transport estimate is (Reviewer 2, comment 3).

Three questions are answered:

  1. Assignment. Each product is assigned to a partition by the FIRST market
     recorded for it in the database. A product sold in several markets is
     therefore assigned by one of them only, so the non-French partition can
     still contain products that are also sold in France. That overlap is
     counted here, and a strict partition that removes every such product is
     evaluated as a sensitivity analysis.

  2. Distance between the partitions, on the four dimensions the comment names:
     market, language of the ingredient text, product category, and reference
     grade. Each is reported as a distribution and, where the support allows, as
     a population stability index.

  3. Precision. Marginal and paired product-level bootstrap intervals for the
     FVL-sensitive accuracy of the transport evaluation, for the full model and
     for the strongest deterministic baseline, and for the strict partition.

Run: python transport_partition.py [path/to/food.parquet]
Writes data/transport_partition.json
"""
import sys, os, json, math, re, warnings
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import scipy.sparse as sp
import duckdb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score
import lightgbm as lgb
from nutriscore_2023 import (NutriInput, flags_from_categories,
                             compute_score_2023, compute_grade_2023)

warnings.filterwarnings("ignore")
PARQUET = sys.argv[1] if len(sys.argv) > 1 else "data/food.parquet"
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
flags_list = [flags_from_categories(ct, sw) for ct, sw in zip(df["categories_tags"], df["sweet"])]


def grade_of(i, fvl):
    r = df.iloc[i]; fl = flags_list[i]
    x = NutriInput(energy=r.energy_kj, sugars=r.sugars, saturated_fat=r.satfat, fat=r.fat,
                   salt=r.salt, fiber=r.fiber, proteins=r.proteins, fvl=float(fvl), **fl)
    return compute_grade_2023(compute_score_2023(x)["score"], fl["is_beverage"],
                              fl["is_water"], fl["is_fat_oil_nuts_seeds"])


true_grade = np.array([grade_of(i, y[i]) for i in range(n)])
g0 = np.array([grade_of(i, 0.0) for i in range(n)])
sens = true_grade != g0

# ---- 1. the assignment rule, and every market each product is sold in -------
con = duckdb.connect(); con.execute("PRAGMA threads=4")
if str(PARQUET).startswith('http'):
    con.execute('INSTALL httpfs; LOAD httpfs;')
try:
    con.execute("SET lambda_syntax='ENABLE_SINGLE_ARROW'")
except Exception:
    pass
try:
    con.execute("SET lambda_syntax='ENABLE_SINGLE_ARROW'")
except Exception:
    pass
print("reading markets and ingredient-text languages from the snapshot ...", flush=True)
# cached once from the pinned snapshot by fetch_declared_meta.py (same columns)
meta = pd.read_parquet("data/declared_meta.parquet")
meta = meta.drop_duplicates("code").set_index("code")
mk = meta["markets"].reindex(df["code"]).values
lg = meta["lang"].reindex(df["code"]).values
mk = [list(x) if x is not None and len(x) else [] for x in mk]
lg = [str(x) if isinstance(x, str) and x else "" for x in lg]

is_fr = df.country1.fillna("").str.contains("france").values          # the rule in use
lists_fr = np.array([any("france" in str(c) for c in m) for m in mk])  # France anywhere
n_markets = np.array([len(set(m)) for m in mk])

tr_f, te_f = np.where(is_fr)[0], np.where(~is_fr)[0]
also_fr = int(lists_fr[te_f].sum())
multi = int((n_markets > 1).sum())
print(f"France partition {len(tr_f):,}; non-French partition {len(te_f):,}")
print(f"products listing more than one market: {multi:,} ({100*multi/n:.1f}%)")
print(f"non-French-partition products that also list France anywhere: {also_fr:,} "
      f"({100*also_fr/len(te_f):.1f}%)")
OUT["assignment"] = dict(
    rule="first market recorded in countries_tags; France if that market is France",
    n_france=int(len(tr_f)), n_non_french=int(len(te_f)),
    multi_market_n=multi, multi_market_pct=100 * multi / n,
    non_french_also_listing_france=also_fr,
    non_french_also_listing_france_pct=100 * also_fr / len(te_f),
    france_also_listing_other=int((np.array([len(set(m)) > 1 for m in mk]))[tr_f].sum()))


def dist(labels, rows, top=None):
    s = pd.Series([labels[i] for i in rows]).value_counts()
    if top:
        s = s.head(top)
    return {str(k): {"n": int(v), "pct": float(100 * v / len(rows))} for k, v in s.items()}


def psi(a, b):
    keys = set(a) | set(b)
    out = 0.0
    for k in keys:
        pa = max(a.get(k, 0.0), 1e-6); pb = max(b.get(k, 0.0), 1e-6)
        out += (pa - pb) * math.log(pa / pb)
    return out


def shares(labels, rows):
    s = pd.Series([labels[i] for i in rows]).value_counts(normalize=True)
    return {str(k): float(v) for k, v in s.items()}


# ---- 2. distance between the partitions -------------------------------------
market = [str(df.country1.iloc[i] or "(not recorded)").replace("en:", "").replace("-", " ").title()
          for i in range(n)]
lang = [(lg[i] if lg[i] else "(not recorded)") for i in range(n)]
leaf = [str(df.cat_leaf.iloc[i] or "(none)") for i in range(n)]
grade = list(true_grade)

OUT["market"] = {"france": dist(market, tr_f, 6), "non_french": dist(market, te_f, 8),
                 "n_distinct_france": int(pd.Series([market[i] for i in tr_f]).nunique()),
                 "n_distinct_non_french": int(pd.Series([market[i] for i in te_f]).nunique())}
OUT["language"] = {"france": dist(lang, tr_f, 6), "non_french": dist(lang, te_f, 6),
                   "psi": psi(shares(lang, tr_f), shares(lang, te_f))}
OUT["grade"] = {"france": dist(grade, tr_f), "non_french": dist(grade, te_f),
                "psi": psi(shares(grade, tr_f), shares(grade, te_f))}

leaf_fr = set(leaf[i] for i in tr_f)
leaf_nf = set(leaf[i] for i in te_f)
covered = int(sum(1 for i in te_f if leaf[i] in leaf_fr))
OUT["category"] = dict(
    n_leaf_france=len(leaf_fr), n_leaf_non_french=len(leaf_nf),
    n_leaf_shared=len(leaf_fr & leaf_nf),
    jaccard=len(leaf_fr & leaf_nf) / max(len(leaf_fr | leaf_nf), 1),
    non_french_products_in_a_france_category=covered,
    non_french_products_in_a_france_category_pct=100 * covered / len(te_f),
    psi=psi(shares(leaf, tr_f), shares(leaf, te_f)))
fvl_band = [("0" if v <= 0 else "(0,40]" if v <= 40 else "(40,60]" if v <= 60
             else "(60,80]" if v <= 80 else "(80,100]") for v in y]
OUT["fvl_band"] = {"france": dist(fvl_band, tr_f), "non_french": dist(fvl_band, te_f),
                   "psi": psi(shares(fvl_band, tr_f), shares(fvl_band, te_f))}

print("\npartition distance")
for k in ("language", "grade", "fvl_band"):
    print(f"  {k:10} PSI = {OUT[k]['psi']:.3f}")
print(f"  category   PSI = {OUT['category']['psi']:.3f}; "
      f"{OUT['category']['n_leaf_shared']:,} shared leaf categories, "
      f"{OUT['category']['non_french_products_in_a_france_category_pct']:.1f}% of non-French "
      "products fall in a category the France partition also contains")

# ---- 3. precision ------------------------------------------------------------
Xnum = df[NUM_COLS].fillna(-1).values.astype(float)
KW = (r"(fruit|vegetable|legume|tomato|apple|orange|carrot|potato|pea|bean|lentil|nut|almond|"
      r"fraise|pomme|tomate|légume|fruits|carotte|haricot|noiset|amande|olive|pomme de terre|"
      r"oignon|onion|spinach|épinard)")


def evaluate(train_rows, eval_rows, label):
    tf = TfidfVectorizer(min_df=5, max_features=4000, ngram_range=(1, 2), lowercase=True)
    tf.fit(df.ingredients_text.iloc[train_rows])
    Xtxt = tf.transform(df.ingredients_text)
    cat_mean = df.iloc[train_rows].groupby("cat_leaf")["fvl_declared"].mean()
    gm = y[train_rows].mean()

    def build(rows):
        return sp.hstack([sp.csr_matrix(Xnum[rows]), Xtxt[rows]]).tocsr()

    m = lgb.LGBMRegressor(**HP).fit(build(train_rows), y[train_rows])
    pred = {
        "Full model": np.clip(m.predict(build(eval_rows)), 0, 100),
        "Category-mean imputation":
            df.cat_leaf.iloc[eval_rows].map(cat_mean).fillna(gm).values,
        "Zero substitution": np.zeros(len(eval_rows)),
    }
    g = {k: np.array([grade_of(i, f) for i, f in zip(eval_rows, v)]) for k, v in pred.items()}
    t = np.array([G2I[x] for x in true_grade[eval_rows]])
    gi = {k: np.array([G2I[x] for x in v]) for k, v in g.items()}
    sm = sens[eval_rows]
    rng = np.random.RandomState(RNG)
    draws = {k: [] for k in pred}
    dlt = []
    for _ in range(B):
        bs = rng.choice(np.arange(len(eval_rows)), size=len(eval_rows), replace=True)
        s = bs[sm[bs]]
        if len(s) < 2:
            continue
        for k in pred:
            draws[k].append((gi[k][s] == t[s]).mean())
        dlt.append((gi["Full model"][s] == t[s]).mean()
                   - (gi["Category-mean imputation"][s] == t[s]).mean())
    res = {"n_eval": int(len(eval_rows)), "n_sensitive": int(sm.sum()), "arms": {}}
    for k in pred:
        v = np.array(draws[k])
        res["arms"][k] = {
            "acc_sensitive": float((gi[k][sm] == t[sm]).mean()),
            "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5)),
            "acc_overall": float((gi[k] == t).mean()),
            "qwk_sensitive": float(cohen_kappa_score(t[sm], gi[k][sm], weights="quadratic"))}
    v = np.array(dlt)
    res["paired_full_minus_baseline"] = {
        "delta": res["arms"]["Full model"]["acc_sensitive"]
        - res["arms"]["Category-mean imputation"]["acc_sensitive"],
        "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}
    print(f"\n{label}: evaluation n={len(eval_rows):,}, FVL-sensitive n={int(sm.sum()):,}")
    for k, r in res["arms"].items():
        print(f"  {k:26} sensitive acc={r['acc_sensitive']:.3f} "
              f"[{r['lo']:.3f}, {r['hi']:.3f}]  overall={r['acc_overall']:.3f}")
    p = res["paired_full_minus_baseline"]
    print(f"  paired full - baseline      {p['delta']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}]")
    return res


OUT["transport_as_reported"] = evaluate(tr_f, te_f, "France to non-French, as reported")
strict = te_f[~lists_fr[te_f]]
OUT["transport_strict"] = evaluate(tr_f, strict,
                                   "France to non-French, strict (no product also sold in France)")

with open("data/transport_partition.json", "w", encoding="utf-8") as f:
    json.dump(OUT, f, indent=1)
print("\n[written] data/transport_partition.json")
