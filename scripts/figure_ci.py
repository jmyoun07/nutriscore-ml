#!/usr/bin/env python3
"""
Per-bar uncertainty for the grade-recovery and transportability figures
(Reviewer 1, minor comment 4).

Recomputes the point estimates of both figures through the same pipeline and
seed as pilot_baseline.py and pilot_transport.py, adds a product-level
bootstrap confidence interval for every bar, records the number of products
behind every bar, and records the market composition of the non-French
evaluation partition. Redraws both figures with error bars.

Run: python figure_ci.py [out_dir] ; writes data/figure_ci.json and two JPEGs
"""
# The category-mean FVL feature was removed from the estimator: it put each
# training product's own declared value into the mean that product then received,
# and category_feature_audit.py shows the feature contributes nothing once that
# leak is removed. The category mean remains as an imputation BASELINE.
import sys, os, json, re
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nutriscore_2023 import (NutriInput, flags_from_categories,
                             compute_score_2023, compute_grade_2023)

OUTDIR = sys.argv[1] if len(sys.argv) > 1 else "."
RNG, B = 42, 2000
GR = "abcde"
G2I = {g: i for i, g in enumerate(GR)}

df = pd.read_parquet("data/declared_dataset.parquet")
df = df[df["fvl_declared"].between(0, 100)].reset_index(drop=True)
flags = [flags_from_categories(ct, sw) for ct, sw in zip(df["categories_tags"], df["sweet"])]
y = df.fvl_declared.values


def grade_of(i, fvl):
    r = df.iloc[i]; fl = flags[i]
    x = NutriInput(energy=r.energy_kj, sugars=r.sugars, saturated_fat=r.satfat, fat=r.fat,
                   salt=r.salt, fiber=r.fiber, proteins=r.proteins, fvl=float(fvl), **fl)
    return compute_grade_2023(compute_score_2023(x)["score"], fl["is_beverage"],
                              fl["is_water"], fl["is_fat_oil_nuts_seeds"])


idx = np.arange(len(df))
true_grade = np.array([grade_of(i, y[i]) for i in idx])
grade0 = np.array([grade_of(i, 0.0) for i in idx])
sensitive = true_grade != grade0
num = df[["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "proteins"]].fillna(-1).values

KW = (r"(fruit|vegetable|legume|tomato|apple|orange|carrot|potato|pea|bean|lentil|nut|almond|"
      r"fraise|pomme|tomate|légume|fruits|carotte|haricot|noiset|amande|olive|pomme de terre|"
      r"oignon|onion|spinach|épinard)")


def kw_density(t):
    t = (t or "").lower()
    toks = re.findall(r"[a-zà-ÿ]+", t)
    return len(re.findall(KW, t)) / max(len(toks), 1) if toks else 0.0


kwd = np.array([kw_density(t) for t in df.ingredients_text])


def fit_arms(tr, te):
    """Fit every method on `tr` and return the recovered grade for `te`."""
    tf = TfidfVectorizer(min_df=5, max_features=4000, ngram_range=(1, 2), lowercase=True)
    tf.fit(df.ingredients_text.iloc[tr])
    Xtxt = tf.transform(df.ingredients_text)
    cat_mean = df.iloc[tr].groupby("cat_leaf")["fvl_declared"].mean()
    gm = y[tr].mean()
    catf = df.cat_leaf.map(cat_mean).fillna(gm).values.reshape(-1, 1)

    def build(rows):
        return sp.hstack([sp.csr_matrix(num[rows]), Xtxt[rows]]).tocsr()

    def lgbm(X, yy):
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63,
                              subsample=0.8, colsample_bytree=0.6, random_state=RNG,
                              n_jobs=4, verbose=-1)
        m.fit(X, yy)
        return m

    full = lgbm(build(tr), y[tr])
    nutonly = lgbm(sp.csr_matrix(num[tr]), y[tr])
    a = np.clip(np.polyfit(kwd[tr], y[tr], 1), -1e6, 1e6)
    preds = {
        "Zero substitution": np.zeros(len(te)),
        "Ingredient-keyword rule": np.clip(np.polyval(a, kwd[te]), 0, 100),
        "Category-mean imputation": df.cat_leaf.iloc[te].map(cat_mean).fillna(gm).values,
        "Nutrients only (ML)": np.clip(nutonly.predict(sp.csr_matrix(num[te])), 0, 100),
        "Full model": np.clip(full.predict(build(te)), 0, 100),
    }
    grades = {k: np.array([grade_of(i, f) for i, f in zip(te, v)]) for k, v in preds.items()}
    maes = {k: float(np.abs(v - y[te]).mean()) for k, v in preds.items()}
    return grades, maes, preds


def metrics(t_codes, p_codes):
    acc = float((p_codes == t_codes).mean())
    qwk = (float(cohen_kappa_score(t_codes, p_codes, weights="quadratic"))
           if len(set(t_codes)) > 1 and len(set(p_codes)) > 1 else float("nan"))
    return acc, qwk


def bootstrap(te, gmap, names, ref="Full model", comp="Category-mean imputation"):
    """Product-level bootstrap of `te`; metrics evaluated on the FVL-sensitive rows.

    Each resample is paired: every method is scored on the same resampled
    products, so the difference between two methods is resampled jointly and its
    interval is not the overlap of the two marginal intervals.
    """
    rng = np.random.RandomState(RNG)
    ti = np.array([G2I[x] for x in true_grade[te]])
    gi = {k: np.array([G2I[x] for x in v]) for k, v in gmap.items()}
    sm = sensitive[te]
    n = len(te)
    draws = {k: {"acc": [], "qwk": []} for k in names}
    delta = {"acc": [], "qwk": []}
    for _ in range(B):
        bs = rng.choice(np.arange(n), size=n, replace=True)
        s = bs[sm[bs]]
        if len(s) < 2:
            continue
        per = {}
        for k in names:
            a, q = metrics(ti[s], gi[k][s])
            draws[k]["acc"].append(a)
            draws[k]["qwk"].append(q)
            per[k] = (a, q)
        delta["acc"].append(per[ref][0] - per[comp][0])
        delta["qwk"].append(per[ref][1] - per[comp][1])
    out = {}
    for k in names:
        a, q = metrics(ti[sm], gi[k][sm])
        aa, qa = metrics(ti, gi[k])      # whole evaluation partition, for Table 3
        res = {"acc": a, "qwk": q, "n": int(sm.sum()),
               "acc_overall": aa, "qwk_overall": qa, "n_overall": int(len(ti))}
        for m in ("acc", "qwk"):
            v = np.array(draws[k][m], dtype=float)
            v = v[~np.isnan(v)]
            res[m + "_lo"] = float(np.percentile(v, 2.5))
            res[m + "_hi"] = float(np.percentile(v, 97.5))
        out[k] = res
    d = {}
    for m in ("acc", "qwk"):
        v = np.array(delta[m], dtype=float)
        v = v[~np.isnan(v)]
        d[m] = metrics(ti[sm], gi[ref][sm])[0 if m == "acc" else 1] - \
            metrics(ti[sm], gi[comp][sm])[0 if m == "acc" else 1]
        d[m + "_lo"] = float(np.percentile(v, 2.5))
        d[m + "_hi"] = float(np.percentile(v, 97.5))
    out["_delta_full_minus_baseline"] = d
    return out



def mae_ci(block, preds, rows):
    """Point estimate and percentile interval of the FVL mean absolute error,
    bootstrapped over the whole evaluation partition rather than the subgroup."""
    rng = np.random.RandomState(RNG)
    truth = y[rows]
    draws = {k: [] for k in preds}
    for _ in range(B):
        bs = rng.choice(np.arange(len(rows)), size=len(rows), replace=True)
        for k, v in preds.items():
            draws[k].append(float(np.abs(v[bs] - truth[bs]).mean()))
    for k, v in preds.items():
        d = np.array(draws[k])
        block[k]["fvl_mae"] = float(np.abs(v - truth).mean())
        block[k]["fvl_mae_lo"] = float(np.percentile(d, 2.5))
        block[k]["fvl_mae_hi"] = float(np.percentile(d, 97.5))


NAMES = ["Zero substitution", "Ingredient-keyword rule", "Category-mean imputation",
         "Nutrients only (ML)", "Full model"]

print("random split ...", flush=True)
tr, te = train_test_split(idx, test_size=0.25, random_state=RNG, stratify=true_grade)
_g, MAE_RAND, _p = fit_arms(tr, te)
RAND = bootstrap(te, _g, NAMES)
mae_ci(RAND, _p, te)

print("France to non-French transport ...", flush=True)
is_fr = df.country1.fillna("").str.contains("france")
tr_fr = np.where(is_fr.values)[0]
te_nf = np.where(~is_fr.values)[0]
_g, MAE_TR, _p = fit_arms(tr_fr, te_nf)
TRANS = bootstrap(te_nf, _g, NAMES)
mae_ci(TRANS, _p, te_nf)

# market composition of the non-French evaluation partition
cc = (df.country1.iloc[te_nf].fillna("(not recorded)")
      .str.replace("^en:", "", regex=True).str.replace("-", " ").str.title())
comp = cc.value_counts()
MARKETS = [{"market": k, "n": int(v), "pct": float(100 * v / len(te_nf))}
           for k, v in comp.items()]

OUT = {
    "bootstrap_resamples": B, "seed": RNG,
    "random_split": {"test_n": int(len(te)), "sensitive_n": int(sensitive[te].sum()),
                     "arms": RAND},
    "transport": {"train_n": int(len(tr_fr)), "test_n": int(len(te_nf)),
                  "sensitive_n": int(sensitive[te_nf].sum()), "arms": TRANS,
                  "markets": MARKETS},
}
with open("data/figure_ci.json", "w", encoding="utf-8") as f:
    json.dump(OUT, f, indent=1)
print("[written] data/figure_ci.json\n")

for label, blk in (("random split", RAND), ("transport", TRANS)):
    print(f"=== {label} (FVL-sensitive subgroup) ===")
    for k in NAMES:
        r = blk[k]
        print(f"  {k:26} n={r['n']:>4}  acc={r['acc']:.3f} [{r['acc_lo']:.3f}, {r['acc_hi']:.3f}]"
              f"  QWK={r['qwk']:.3f} [{r['qwk_lo']:.3f}, {r['qwk_hi']:.3f}]")
    d = blk["_delta_full_minus_baseline"]
    print(f"  {'PAIRED full - baseline':26}        "
          f"acc={d['acc']:+.3f} [{d['acc_lo']:+.3f}, {d['acc_hi']:+.3f}]"
          f"  QWK={d['qwk']:+.3f} [{d['qwk_lo']:+.3f}, {d['qwk_hi']:+.3f}]")
print("\nnon-French markets (top 10):")
for m in MARKETS[:10]:
    print(f"  {m['market']:22} {m['n']:>6,}  {m['pct']:5.1f}%")

# ---------------------------------------------------------------- figures ---
ACCENT, ACCENT2, WARM, NEUTRAL = "#1A6FB0", "#9ECAE1", "#E07B39", "#B9C2CC"
INK, GRID = "#222831", "#E4E8EC"
plt.rcParams.update({
    "font.size": 11, "font.family": "DejaVu Sans", "axes.edgecolor": INK,
    "axes.linewidth": 0.8, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "figure.dpi": 300, "savefig.dpi": 300,
})


def despine(ax, left=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if not left:
        ax.spines["left"].set_visible(False)


def err(block, keys, metric):
    pt = np.array([block[k][metric] for k in keys])
    lo = np.array([block[k][metric + "_lo"] for k in keys])
    hi = np.array([block[k][metric + "_hi"] for k in keys])
    return pt, np.vstack([np.maximum(pt - lo, 0), np.maximum(hi - pt, 0)])


EB = dict(ecolor=INK, elinewidth=0.9, capsize=2.6, capthick=0.9, zorder=4)

# --- grade recovery, five methods
lab = ["Zero\nsubstitution", "Ingredient-\nkeyword rule", "Category-mean\nimputation",
       "Nutrients\nonly (ML)", "Full model\n(text +\nnutrients)"]
acc, acc_e = err(RAND, NAMES, "acc")
qwk, qwk_e = err(RAND, NAMES, "qwk")
x = np.arange(len(NAMES)); w = 0.40
fig, ax = plt.subplots(figsize=(7.4, 4.6))
ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
ax.set_axisbelow(True)
ax.bar(x - w / 2, acc, w, yerr=acc_e, error_kw=EB, label="Exact-match accuracy",
       color=[WARM if k == "Full model" else ACCENT for k in NAMES],
       edgecolor=INK, linewidth=0.6, zorder=3)
ax.bar(x + w / 2, qwk, w, yerr=qwk_e, error_kw=EB, label="Quadratic weighted kappa",
       color=ACCENT2, edgecolor=INK, linewidth=0.6, zorder=3)
ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=8.8)
ax.set_ylabel("Score in the FVL-sensitive subgroup")
ax.set_ylim(0, 1.05)
for xi, (v, e) in enumerate(zip(acc, acc_e.T)):
    ax.text(xi - w / 2, v + e[1] + 0.018, f"{v:.2f}", ha="center", fontsize=8.5)
for xi, (v, e) in enumerate(zip(qwk, qwk_e.T)):
    ax.text(xi + w / 2, v + e[1] + 0.018, f"{v:.2f}", ha="center", fontsize=8.5)
ax.legend(loc="upper left", frameon=False, fontsize=9.5)
despine(ax)
f1 = os.path.join(OUTDIR, "fig_grade_recovery_ci.jpg")
fig.savefig(f1, format="jpg", dpi=300, bbox_inches="tight", pad_inches=0.06,
            facecolor="white")
plt.close(fig)

# --- transportability, full model vs strongest deterministic baseline
BASE = "Category-mean imputation"
settings = [f"Random product split\n(FVL-sensitive n = {RAND['Full model']['n']:,})",
            "France → non-French transport\n"
            f"(FVL-sensitive n = {TRANS['Full model']['n']:,})"]
fm, fm_e = err({"a": RAND["Full model"], "b": TRANS["Full model"]}, ["a", "b"], "acc")
bl, bl_e = err({"a": RAND[BASE], "b": TRANS[BASE]}, ["a", "b"], "acc")
x = np.arange(2); w = 0.34
fig, ax = plt.subplots(figsize=(6.6, 4.6))
ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
ax.set_axisbelow(True)
ax.bar(x - w / 2, fm, w, yerr=fm_e, error_kw=EB, label="Full ML model",
       color=WARM, edgecolor=INK, linewidth=0.6, zorder=3)
ax.bar(x + w / 2, bl, w, yerr=bl_e, error_kw=EB,
       label="Strongest deterministic baseline (category-mean)",
       color=NEUTRAL, edgecolor=INK, linewidth=0.6, zorder=3)
ax.set_xticks(x); ax.set_xticklabels(settings, fontsize=9.2)
ax.set_ylabel("Accuracy in the FVL-sensitive subgroup")
ax.set_ylim(0, 1.05)
dl = [RAND["_delta_full_minus_baseline"], TRANS["_delta_full_minus_baseline"]]
for xi in range(2):
    ax.text(xi - w / 2, fm[xi] + fm_e[1][xi] + 0.018, f"{fm[xi]:.2f}", ha="center", fontsize=9)
    ax.text(xi + w / 2, bl[xi] + bl_e[1][xi] + 0.018, f"{bl[xi]:.2f}", ha="center", fontsize=9)
    ax.text(xi, 0.055,
            f"paired difference {dl[xi]['acc']:+.2f}\n"
            f"95% CI {dl[xi]['acc_lo']:.2f} to {dl[xi]['acc_hi']:.2f}",
            ha="center", va="center", fontsize=8.2, color=INK, linespacing=1.4,
            bbox=dict(facecolor="white", edgecolor=NEUTRAL, linewidth=0.6,
                      boxstyle="round,pad=0.3"))
ax.legend(loc="upper right", frameon=False, fontsize=9.0)
despine(ax)
f2 = os.path.join(OUTDIR, "fig_transportability_ci.jpg")
fig.savefig(f2, format="jpg", dpi=300, bbox_inches="tight", pad_inches=0.06,
            facecolor="white")
plt.close(fig)
print("\n[written]", f1, "\n[written]", f2)
