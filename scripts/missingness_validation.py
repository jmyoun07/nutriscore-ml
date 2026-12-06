#!/usr/bin/env python3
"""
Grade recovery under realistic nutrient missingness (Reviewer 1, comment 4).

The reported analysis withholds only the FVL value and requires the six
Nutri-Score nutrients to be present. This script evaluates the same held-out
test set after additionally withholding nutrients according to the empirical
joint missingness pattern measured in the development database by
missingness_profile.py, so that the degradation is induced by the real pattern
rather than an invented one.

The estimand is unchanged: every method is scored against the grade the official
algorithm returns from COMPLETE inputs. A missing nutrient contributes zero
points in the official algorithm, which is the operator's own fallback, so the
deterministic arms remain computable but biased.

Arms
  Z    official algorithm on the degraded panel with FVL set to zero
  C    official algorithm on the degraded panel with category-mean FVL
  TS   two-stage, FVL model trained on complete panels
  TSa  two-stage, FVL model trained with missingness augmentation
  D    direct multiclass classifier with category flags, trained on complete panels
  Da   direct multiclass classifier with category flags, trained with augmentation

Added for Reviewer 2, comment 16 (appended after the analyses above, which are unchanged):
  hybrid   two-stage model (trained complete) when fewer than t nutrients are withheld, augmented
           direct classifier otherwise; t = 1 and t = 2 fixed, and t selected by four-fold
           cross-validation within the training partition (never on the test set)
  MAR      the whole analysis repeated with each product's pattern drawn from the pattern
           distribution of its own first-level food group (data/missingness_by_group.json,
           missingness_by_group.py), so that missingness depends on the kind of product; the
           augmented arms are refitted on training products masked the same way

Run: PYTHONPATH=scripts python scripts/missingness_validation.py \
         data/missingness_profile.json [out.json]
"""
# The category-mean FVL feature was removed from the estimator: it put each
# training product's own declared value into the mean that product then received,
# and category_feature_audit.py shows the feature contributes nothing once that
# leak is removed. The category mean remains as an imputation BASELINE.
import sys, json, warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score
import lightgbm as lgb
from nutriscore_2023 import (NutriInput, flags_from_categories,
                             compute_score_2023, compute_grade_2023)

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

PROFILE = sys.argv[1] if len(sys.argv) > 1 else "data/missingness_profile.json"
OUTJSON = sys.argv[2] if len(sys.argv) > 2 else "data/missingness_validation.json"
RNG = 42
B = 2000
GR = "abcde"
G2I = {g: i for i, g in enumerate(GR)}
# scorer argument name per profile nutrient label
ARG = {"energy": "energy", "saturated fat": "saturated_fat", "sugars": "sugars",
       "salt": "salt", "fiber": "fiber", "protein": "proteins"}
# declared-dataset column per profile nutrient label
COL = {"energy": "energy_kj", "saturated fat": "satfat", "sugars": "sugars",
       "salt": "salt", "fiber": "fiber", "protein": "proteins"}
NUM_COLS = ["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "proteins"]
FLAG_KEYS = ["is_beverage", "is_water", "is_cheese", "is_fat_oil_nuts_seeds",
             "is_red_meat_product", "has_non_nutritive_sweetener"]

prof = json.load(open(PROFILE, encoding="utf-8"))
pop = prof["populations"]["deployment"]
KEYS = prof["nutrients"]
pats = pop["patterns"]
pat_missing = [p["missing"] for p in pats]
pat_prob = np.array([p["n"] for p in pats], dtype=float)
pat_prob /= pat_prob.sum()
print(f"empirical patterns: {len(pats)} distinct, deployment population n={pop['n']:,}")
print("  share with at least one of the six nutrients missing: "
      f"{100 - pop['missing_count'].get('0', {}).get('pct', 0):.1f}%")

df = pd.read_parquet("data/declared_dataset.parquet")
df = df[df["fvl_declared"].between(0, 100)].reset_index(drop=True)
n = len(df)
flags = [flags_from_categories(ct, sw) for ct, sw in zip(df["categories_tags"], df["sweet"])]
y_fvl = df.fvl_declared.values
base_vals = df[["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "proteins"]].values


def grade_of(i, fvl, drop=()):
    fl = flags[i]
    kw = dict(energy=base_vals[i, 0], sugars=base_vals[i, 1], saturated_fat=base_vals[i, 2],
              fat=base_vals[i, 3], salt=base_vals[i, 4], fiber=base_vals[i, 5],
              proteins=base_vals[i, 6])
    for k in drop:
        kw[ARG[k]] = None
    x = NutriInput(fvl=float(fvl), **kw, **fl)
    return compute_grade_2023(compute_score_2023(x)["score"], fl["is_beverage"],
                              fl["is_water"], fl["is_fat_oil_nuts_seeds"])


idx = np.arange(n)
true_grade = np.array([grade_of(i, y_fvl[i]) for i in idx])
grade0 = np.array([grade_of(i, 0.0) for i in idx])
sensitive = true_grade != grade0
y_idx = np.array([G2I[g] for g in true_grade])
tr, te = train_test_split(idx, test_size=0.25, random_state=RNG, stratify=true_grade)
print(f"train n={len(tr):,}  test n={len(te):,}  FVL-sensitive in test={sensitive[te].sum():,}")

# ----------------------- draw one empirical pattern per product -------------
rng = np.random.RandomState(RNG)
pick = rng.choice(len(pats), size=n, p=pat_prob)
drop_per_row = [tuple(pat_missing[k]) for k in pick]
nmiss = np.array([len(x) for x in drop_per_row])
print("\nmasked-nutrient counts in the test set:")
for k in range(7):
    c = int((nmiss[te] == k).sum())
    if c:
        print(f"  {k} masked: {c:>5,} ({100*c/len(te):5.1f}%)")

# ----------------------- features -------------------------------------------
Xnum_full = df[NUM_COLS].fillna(-1).values.astype(float)
Xnum_mask = Xnum_full.copy()
for i, drop in enumerate(drop_per_row):
    for k in drop:
        Xnum_mask[i, NUM_COLS.index(COL[k])] = np.nan

tfidf = TfidfVectorizer(min_df=5, max_features=4000, ngram_range=(1, 2), lowercase=True)
tfidf.fit(df.ingredients_text.iloc[tr])
Xtxt = tfidf.transform(df.ingredients_text)
cat_mean = df.iloc[tr].groupby("cat_leaf")["fvl_declared"].mean()
gm = float(df.fvl_declared.iloc[tr].mean())
catf = df.cat_leaf.map(cat_mean).fillna(gm).values.reshape(-1, 1)
Xflags = np.array([[float(fl[k]) for k in FLAG_KEYS] for fl in flags])


def build(rows, num, with_flags=False):
    blocks = [sp.csr_matrix(num[rows]), Xtxt[rows]]
    if with_flags:
        blocks.append(sp.csr_matrix(Xflags[rows]))
    return sp.hstack(blocks).tocsr()


HP = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8,
          colsample_bytree=0.6, random_state=RNG, n_jobs=4, verbose=-1)

print("\nfitting arms...", flush=True)
reg_complete = lgb.LGBMRegressor(**HP).fit(build(tr, Xnum_full), y_fvl[tr])
reg_aug = lgb.LGBMRegressor(**HP).fit(build(tr, Xnum_mask), y_fvl[tr])
clf_complete = lgb.LGBMClassifier(objective="multiclass", num_class=5, **HP).fit(
    build(tr, Xnum_full, True), y_idx[tr])
clf_aug = lgb.LGBMClassifier(objective="multiclass", num_class=5, **HP).fit(
    build(tr, Xnum_mask, True), y_idx[tr])

pred_cat_te = df.cat_leaf.iloc[te].map(cat_mean).fillna(gm).values
drop_te = [drop_per_row[i] for i in te]


def ts_grades(reg, num, drop_list):
    fvl = np.clip(reg.predict(build(te, num)), 0, 100)
    return np.array([grade_of(i, f, d) for i, f, d in zip(te, fvl, drop_list)])


def direct_grades(clf, num, with_flags=True):
    p = clf.predict(build(te, num, with_flags))
    return np.array([GR[int(k)] for k in p])


NODROP = [()] * len(te)
arms = {
    "Z  zero FVL, degraded panel":
        np.array([grade_of(i, 0.0, d) for i, d in zip(te, drop_te)]),
    "C  category-mean FVL, degraded panel":
        np.array([grade_of(i, f, d) for i, f, d in zip(te, pred_cat_te, drop_te)]),
    "TS two-stage, trained complete":
        ts_grades(reg_complete, Xnum_mask, drop_te),
    "TSa two-stage, trained augmented":
        ts_grades(reg_aug, Xnum_mask, drop_te),
    "D  direct, trained complete":
        direct_grades(clf_complete, Xnum_mask),
    "Da direct, trained augmented":
        direct_grades(clf_aug, Xnum_mask),
}
# reference condition: FVL alone withheld, nutrients intact (Table 3 / Table 4)
ref_arms = {
    "TS two-stage, FVL alone withheld": ts_grades(reg_complete, Xnum_full, NODROP),
    "D  direct, FVL alone withheld": direct_grades(clf_complete, Xnum_full),
}

ti = np.array([G2I[x] for x in true_grade[te]])
sm = sensitive[te]
nm_te = nmiss[te]


def summarize(name, g, store=None, mask=None):
    m = np.ones(len(te), dtype=bool) if mask is None else mask
    gi = np.array([G2I[x] for x in g])
    acc = float((gi[m] == ti[m]).mean())
    qwk = float(cohen_kappa_score(ti[m], gi[m], weights="quadratic", labels=list(range(5)))) \
        if len(set(ti[m])) > 1 else float("nan")
    gmae = float(np.abs(gi[m] - ti[m]).mean())
    off1 = float((np.abs(gi[m] - ti[m]) > 1).mean())
    ms = m & sm
    accs = float((gi[ms] == ti[ms]).mean()) if ms.sum() else float("nan")
    qwks = float(cohen_kappa_score(ti[ms], gi[ms], weights="quadratic",
                                   labels=list(range(5)))) if ms.sum() > 1 else float("nan")
    d = dict(name=name, n=int(m.sum()), acc=acc, qwk=qwk, gmae=gmae, off1=off1,
             n_sens=int(ms.sum()), acc_sens=accs, qwk_sens=qwks, gi=gi)
    print(f"  {name:38} n={d['n']:>5,} acc={acc:.3f} QWK={qwk:.3f} gMAE={gmae:.3f} "
          f"off>1={100*off1:.2f}% | SENS n={d['n_sens']:>4,} acc={accs:.3f} QWK={qwks:.3f}")
    if store is not None:
        store.append(d)
    return d


out = {}
print("\n=== reference condition: FVL alone withheld, nutrient panel complete ===")
ref = []
for k, v in ref_arms.items():
    summarize(k, v, ref)
out["reference"] = [{k: v for k, v in r.items() if k != "gi"} for r in ref]

print("\n=== realistic nutrient missingness applied to the same test set ===")
main = []
for k, v in arms.items():
    summarize(k, v, main)
out["realistic"] = [{k: v for k, v in r.items() if k != "gi"} for r in main]

print("\n=== stratified by the number of masked nutrients ===")
out["strata"] = {}
for lo, hi, lab in [(0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 5, "3 to 5"),
                    (6, 6, "all six")]:
    m = (nm_te >= lo) & (nm_te <= hi)
    if m.sum() < 5:
        continue
    print(f"\n  -- {lab} masked (n={m.sum():,}) --")
    rows = []
    for k, v in arms.items():
        summarize(k, v, rows, mask=m)
    out["strata"][lab] = [{a: b for a, b in r.items() if a != "gi"} for r in rows]

# ----------------------- bootstrap -----------------------------------------
print(f"\n=== bootstrap ({B} resamples) ===")
rb = np.random.RandomState(RNG)
gi_ref = np.array([G2I[x] for x in ref_arms["TS two-stage, FVL alone withheld"]])
gi_ts = np.array([G2I[x] for x in arms["TS two-stage, trained complete"]])
gi_tsa = np.array([G2I[x] for x in arms["TSa two-stage, trained augmented"]])
gi_da = np.array([G2I[x] for x in arms["Da direct, trained augmented"]])
drop_acc, d_aug, d_da = [], [], []
nt = len(te)
for _ in range(B):
    bs = rb.choice(np.arange(nt), size=nt, replace=True)
    a_ref = (gi_ref[bs] == ti[bs]).mean()
    a_ts = (gi_ts[bs] == ti[bs]).mean()
    a_tsa = (gi_tsa[bs] == ti[bs]).mean()
    a_da = (gi_da[bs] == ti[bs]).mean()
    drop_acc.append(a_ts - a_ref)
    d_aug.append(a_tsa - a_ts)
    d_da.append(a_da - a_tsa)


def ci(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


pt = {
    "drop_from_fvl_only_to_realistic": float((gi_ts == ti).mean() - (gi_ref == ti).mean()),
    "augmentation_gain": float((gi_tsa == ti).mean() - (gi_ts == ti).mean()),
    "direct_minus_two_stage_augmented": float((gi_da == ti).mean() - (gi_tsa == ti).mean()),
}
out["bootstrap"] = {
    "drop_from_fvl_only_to_realistic": dict(point=pt["drop_from_fvl_only_to_realistic"],
                                            ci=ci(drop_acc)),
    "augmentation_gain": dict(point=pt["augmentation_gain"], ci=ci(d_aug)),
    "direct_minus_two_stage_augmented": dict(point=pt["direct_minus_two_stage_augmented"],
                                             ci=ci(d_da)),
}
for k, v in out["bootstrap"].items():
    print(f"  {k:36} {v['point']:+.3f}  95% CI [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")

# ======================= Reviewer 2, comment 16 ==================================
from sklearn.model_selection import StratifiedKFold
import os


def ts_rows(reg, num, rows, drops):
    fvl = np.clip(reg.predict(build(rows, num)), 0, 100)
    return np.array([G2I[grade_of(i, f, d)] for i, f, d in zip(rows, fvl, drops)])


def hybrid(gts, gda, nm, t):
    return np.where(nm >= t, gda, gts)


# ---- threshold selected within the training partition (four-fold cross-validation) -----------
TMAX = 7                                         # t = 7: never switch (two-stage alone)
hits = np.zeros(TMAX + 1); tot = 0
for f, (a, b) in enumerate(StratifiedKFold(4, shuffle=True, random_state=RNG).split(tr, true_grade[tr])):
    itr, iev = tr[a], tr[b]
    r_in = lgb.LGBMRegressor(**HP).fit(build(itr, Xnum_full), y_fvl[itr])
    c_in = lgb.LGBMClassifier(objective="multiclass", num_class=5, **HP).fit(build(itr, Xnum_mask, True), y_idx[itr])
    g_ts = ts_rows(r_in, Xnum_mask, iev, [drop_per_row[i] for i in iev])
    g_da = c_in.predict(build(iev, Xnum_mask, True)).astype(int)
    for t in range(1, TMAX + 1):
        hits[t] += (hybrid(g_ts, g_da, nmiss[iev], t) == y_idx[iev]).sum()
    tot += len(iev)
inner = {str(t): float(hits[t] / tot) for t in range(1, TMAX + 1)}
T_SEL = max(range(1, TMAX + 1), key=lambda t: (round(hits[t] / tot, 6), t))
print(f"\nhybrid threshold selected in the training partition: t = {T_SEL}  (inner accuracy {inner})")


def hybrid_block(gts, gda, gtsa, nm, label):
    res = {"selected_threshold": T_SEL, "inner_cv_accuracy": inner, "arms": {}, "strata": {}, "bootstrap": {}}
    H = {f"Hybrid, t = {t}": hybrid(gts, gda, nm, t) for t in sorted({1, 2, T_SEL})}
    H["Two-stage, trained complete"] = gts; H["Two-stage, trained augmented"] = gtsa; H["Direct, trained augmented"] = gda
    print(f"\n=== {label}: hybrid rule ===")
    for k, g in H.items():
        d = summarize(k, np.array([GR[x] for x in g]))
        res["arms"][k] = {a: b for a, b in d.items() if a != "gi"}
    for lo, hi, lab in [(0, 0, "0"), (1, 1, "1"), (2, 6, "2 or more")]:
        m = (nm >= lo) & (nm <= hi)
        res["strata"][lab] = {k: float((g[m] == ti[m]).mean()) for k, g in H.items()}
        res["strata"][lab]["n"] = int(m.sum())
    rb2 = np.random.RandomState(RNG + 16)
    hs = H[f"Hybrid, t = {T_SEL}"]
    pairs = {"hybrid minus two-stage (trained complete)": gts, "hybrid minus two-stage (trained augmented)": gtsa,
             "hybrid minus direct (trained augmented)": gda}
    ch = (hs == ti).astype(float)
    dd = {k: (ch - (g == ti)) for k, g in pairs.items()}
    bs_ = {k: [] for k in pairs}
    for _ in range(B):
        bs = rb2.randint(0, nt, nt)
        for k in pairs:
            bs_[k].append(dd[k][bs].mean())
    for k in pairs:
        res["bootstrap"][k] = dict(point=float(dd[k].mean()), ci=ci(bs_[k]))
        print(f"  {k:44} {dd[k].mean():+.3f}  95% CI [{ci(bs_[k])[0]:+.3f}, {ci(bs_[k])[1]:+.3f}]")
    return res


gi_d = np.array([G2I[x] for x in arms["Da direct, trained augmented"]])
out["hybrid"] = hybrid_block(gi_ts, gi_d, gi_tsa, nm_te, "pooled patterns (as above)")

# ---- missingness that depends on the food group (MAR given the food group) -------------------
GROUPS = "data/missingness_by_group.json"
if os.path.exists(GROUPS):
    MG = json.load(open(GROUPS, encoding="utf-8"))
    TP = pd.read_parquet("data/target_population.parquet", columns=["code", "food_group1"]).drop_duplicates("code")
    fg = df.code.astype(str).map(TP.set_index("code").food_group1).fillna("").values
    MIN_N = 1000
    rng_g = np.random.RandomState(RNG + 160)
    drop_g = [None] * n
    used = {}
    for g in sorted(set(fg)):
        rows = np.flatnonzero(fg == g)
        src = MG["groups"].get(g)
        if src is None or src["n"] < MIN_N:
            pm, pp = pat_missing, pat_prob; used[g or "(none)"] = "pooled"
        else:
            pm = [q["missing"] for q in src["patterns"]]
            pp = np.array([q["n"] for q in src["patterns"]], float); pp /= pp.sum()
            used[g or "(none)"] = f"own group (n={src['n']:,})"
        for i, k in zip(rows, rng_g.choice(len(pm), size=len(rows), p=pp)):
            drop_g[i] = tuple(pm[k])
    nm_g = np.array([len(x) for x in drop_g])
    Xg = Xnum_full.copy()
    for i, d in enumerate(drop_g):
        for k in d:
            Xg[i, NUM_COLS.index(COL[k])] = np.nan
    reg_aug_g = lgb.LGBMRegressor(**HP).fit(build(tr, Xg), y_fvl[tr])
    clf_aug_g = lgb.LGBMClassifier(objective="multiclass", num_class=5, **HP).fit(build(tr, Xg, True), y_idx[tr])
    dte = [drop_g[i] for i in te]
    arms_g = {
        "Z  zero FVL, degraded panel": np.array([grade_of(i, 0.0, d) for i, d in zip(te, dte)]),
        "C  category-mean FVL, degraded panel": np.array([grade_of(i, f, d) for i, f, d in zip(te, pred_cat_te, dte)]),
        "TS two-stage, trained complete": ts_grades(reg_complete, Xg, dte),
        "TSa two-stage, trained augmented": ts_grades(reg_aug_g, Xg, dte),
        "D  direct, trained complete": direct_grades(clf_complete, Xg),
        "Da direct, trained augmented": direct_grades(clf_aug_g, Xg),
    }
    print("\n=== missingness drawn within the food group ===")
    mg_rows = []
    for k, v in arms_g.items():
        summarize(k, v, mg_rows)
    gg = lambda k: np.array([G2I[x] for x in arms_g[k]])
    out["mar_food_group"] = {
        "min_group_n": MIN_N, "pattern_source": used,
        "test_any_missing_pct": float(100 * (nm_g[te] > 0).mean()),
        "test_any_missing_pct_pooled": float(100 * (nm_te > 0).mean()),
        "mask_counts": {str(k): int((nm_g[te] == k).sum()) for k in range(7) if (nm_g[te] == k).sum()},
        "test_any_missing_by_group": {g or "(none)": float(100 * (nm_g[te][fg[te] == g] > 0).mean())
                                      for g in sorted(set(fg[te]))},
        "realistic": [{a: b for a, b in r.items() if a != "gi"} for r in mg_rows],
        "hybrid": hybrid_block(gg("TS two-stage, trained complete"), gg("Da direct, trained augmented"),
                               gg("TSa two-stage, trained augmented"), nm_g[te], "food-group patterns"),
    }

out["mask_counts"] = {str(k): int((nm_te == k).sum()) for k in range(7)
                      if (nm_te == k).sum()}
out["deployment_any_missing_pct"] = 100 - pop["missing_count"].get("0", {}).get("pct", 0)
out["test_n"] = int(len(te))
out["test_n_sens"] = int(sm.sum())

with open(OUTJSON, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print(f"\n[written] {OUTJSON}")
