#!/usr/bin/env python3
"""
Noise-injection sensitivity analysis of the entered FVL value (Reviewer 2, comment 11).

The entered FVL value is both the training target of the FVL estimator and the input from which
the reference grade is computed, so error in it can act in two places. Each scenario perturbs
the entered value and is applied
  (a) to the training partition only: the estimator and the category means are refitted on the
      perturbed values and evaluated against the reference grade of the values as entered;
  (b) to the held-out partition only: the reference grade is recomputed from the perturbed
      values and the predictions of the unperturbed fit are scored against it;
  (c) to both.
Scenarios:
  gauss5 / gauss10 / gauss20   additive Gaussian error, SD 5, 10, or 20 points, clipped to 0-100
  round10                      every value rounded to the nearest multiple of 10 (coarse entry)
  swap10 / swap25              for a random 10% or 25% of products the entered value is replaced by
                               the operator's ingredient-based estimate (a plausible alternative)
  empirical                    differences (entered minus reference value) resampled from the
                               record check of 250 entered values (entered_value_check_analysis.py),
                               subtracted from the entered value, i.e. the record-check error
                               distribution imposed a second time; skipped if that file is absent
Each scenario is repeated R = 20 times with fixed seeds; the mean and the 2.5th-97.5th percentile
range over repetitions are reported. The split, features and hyperparameters are those of
fvl_strata.py. Grades are computed from the FVL point band (0-40, >40-60, >60-80, >80), which is
exact because the official algorithm awards FVL points only at those thresholds (asserted).

Run: python scripts/noise_sensitivity.py
Reads data/declared_dataset.parquet, data/entered_value_check.json (optional)
Writes data/noise_sensitivity.json
"""
import sys, os, json, warnings
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import lightgbm as lgb
from nutriscore_2023 import NutriInput, flags_from_categories, compute_score_2023, compute_grade_2023

warnings.filterwarnings("ignore")
RNG, R = 42, 20
GR = "abcde"
NUM_COLS = ["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "proteins"]
df = pd.read_parquet("data/declared_dataset.parquet")
df = df[df["fvl_declared"].between(0, 100)].reset_index(drop=True)
n = len(df)
flags = [flags_from_categories(ct, sw) for ct, sw in zip(df["categories_tags"], df["sweet"])]
y = df.fvl_declared.values.astype(float)
op = df.fvl_operator_estimate.values.astype(float)
idx = np.arange(n)


def grade_of(i, fvl):
    r = df.iloc[i]; fl = flags[i]
    x = NutriInput(energy=r.energy_kj, sugars=r.sugars, saturated_fat=r.satfat, fat=r.fat,
                   salt=r.salt, fiber=r.fiber, proteins=r.proteins, fvl=float(fvl), **fl)
    return GR.index(compute_grade_2023(compute_score_2023(x)["score"], fl["is_beverage"],
                                       fl["is_water"], fl["is_fat_oil_nuts_seeds"]))


# grade by FVL point band, per product: 4 scorer calls instead of one per perturbed value
BAND_REP = (0.0, 50.0, 70.0, 90.0)
GB = np.array([[grade_of(i, v) for v in BAND_REP] for i in idx])
band = lambda v: np.select([v > 80, v > 60, v > 40], [3, 2, 1], 0)
gr = lambda rows, v: GB[rows, band(np.asarray(v))]
ref = gr(idx, y)
chk = np.random.default_rng(0).choice(n, 300, replace=False)
assert all(grade_of(i, y[i]) == ref[i] for i in chk), "band shortcut differs from the scorer"
g0, g100 = GB[:, 0], GB[:, 3]

tr, te = train_test_split(idx, test_size=0.25, random_state=RNG, stratify=ref)
dep = (g0 != g100)[te]
Xnum = df[NUM_COLS].fillna(-1).values.astype(float)
tfidf = TfidfVectorizer(min_df=5, max_features=4000, ngram_range=(1, 2), lowercase=True)
tfidf.fit(df.ingredients_text.iloc[tr])
Xtxt = tfidf.transform(df.ingredients_text)
X = sp.hstack([sp.csr_matrix(Xnum), Xtxt]).tocsr()
HP = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8,
          colsample_bytree=0.6, random_state=RNG, n_jobs=4, verbose=-1)


def fit_predict(ytr):
    """Two-stage and category-mean FVL estimates for the held-out products, fitted on ytr."""
    m = lgb.LGBMRegressor(**HP).fit(X[tr], ytr)
    hat = np.clip(m.predict(X[te]), 0, 100)
    cm = pd.Series(ytr).groupby(df.cat_leaf.iloc[tr].values).mean()
    cmh = df.cat_leaf.iloc[te].map(cm).fillna(ytr.mean()).values
    return hat, cmh


EMP = None
if os.path.exists("data/entered_value_check.json"):
    EMP = np.array(json.load(open("data/entered_value_check.json", encoding="utf-8"))["differences"])


def perturb(v, rows, sc, rng):
    v = v.copy()
    if sc.startswith("gauss"):
        v = v + rng.normal(0, float(sc[5:]), len(v))
    elif sc == "round10":
        v = np.round(v / 10) * 10
    elif sc.startswith("swap"):
        k = rng.random(len(v)) < float(sc[4:]) / 100
        alt = op[rows]
        k &= ~np.isnan(alt)
        v[k] = alt[k]
    elif sc == "empirical":
        v = v - rng.choice(EMP, len(v), replace=True)
    return np.clip(v, 0, 100)


print("clean fit ...", flush=True)
hat0, cm0 = fit_predict(y[tr])
ref_te = ref[te]


def scores(hat, cmh, reft):
    pm, pc, pz = gr(te, hat), gr(te, cmh), g0[te]
    out = {}
    for sname, m in (("all", np.ones(len(te), bool)), ("fvl_dependent", dep)):
        out[sname] = {"model": float((pm[m] == reft[m]).mean()), "category_mean": float((pc[m] == reft[m]).mean()),
                      "zero": float((pz[m] == reft[m]).mean())}
        out[sname]["model_minus_category_mean"] = out[sname]["model"] - out[sname]["category_mean"]
        out[sname]["model_minus_zero"] = out[sname]["model"] - out[sname]["zero"]
    out["fvl_mae_vs_entered"] = float(np.abs(hat - y[te]).mean())
    return out


OUT = {"repetitions": R, "seed": RNG, "n_train": int(len(tr)), "n_test": int(len(te)),
       "n_fvl_dependent_test": int(dep.sum()), "clean": scores(hat0, cm0, ref_te), "scenarios": {}}
SC = ["gauss5", "gauss10", "gauss20", "round10", "swap10", "swap25"] + (["empirical"] if EMP is not None else [])


def summ(lst):
    """mean and 2.5-97.5 percentile range over repetitions, for every leaf of the score dicts"""
    res = {}
    for k in lst[0]:
        if isinstance(lst[0][k], dict):
            res[k] = summ([x[k] for x in lst])
        else:
            a = np.array([x[k] for x in lst])
            res[k] = {"mean": float(a.mean()), "lo": float(np.percentile(a, 2.5)), "hi": float(np.percentile(a, 97.5))}
    return res


for sc in SC:
    reps = {"train": [], "test": [], "both": []}
    changed, value_mae = [], []
    for r in range(R if sc != "round10" else 1):
        rng = np.random.default_rng(1000 * (SC.index(sc) + 1) + r)
        ytr_n = perturb(y[tr], tr, sc, rng)
        yte_n = perturb(y[te], te, sc, rng)
        ref_n = gr(te, yte_n)
        changed.append(float((ref_n != ref_te).mean()))
        value_mae.append(float(np.abs(yte_n - y[te]).mean()))
        hat, cmh = fit_predict(ytr_n)
        reps["train"].append(scores(hat, cmh, ref_te))
        reps["test"].append(scores(hat0, cm0, ref_n))
        reps["both"].append(scores(hat, cmh, ref_n))
    OUT["scenarios"][sc] = {k: summ(v) for k, v in reps.items()}
    OUT["scenarios"][sc]["reference_grade_changed"] = {"mean": float(np.mean(changed)),
                                                       "lo": float(np.percentile(changed, 2.5)), "hi": float(np.percentile(changed, 97.5))}
    OUT["scenarios"][sc]["mean_abs_perturbation"] = float(np.mean(value_mae))
    s = OUT["scenarios"][sc]
    print(f"{sc:9} |pert| {s['mean_abs_perturbation']:5.1f}  ref changed {100 * s['reference_grade_changed']['mean']:4.1f}%  "
          + "  ".join(f"{k}: all {s[k]['all']['model']['mean']:.3f} dep {s[k]['fvl_dependent']['model']['mean']:.3f} "
                      f"d(cm) {s[k]['fvl_dependent']['model_minus_category_mean']['mean']:+.3f}" for k in ("train", "test", "both")),
          flush=True)
c = OUT["clean"]
print("clean     all", round(c["all"]["model"], 3), "dep", round(c["fvl_dependent"]["model"], 3),
      "d(cm) dep", round(c["fvl_dependent"]["model_minus_category_mean"], 3))
json.dump(OUT, open("data/noise_sensitivity.json", "w", encoding="utf-8"), indent=1)
print("[written] data/noise_sensitivity.json")
