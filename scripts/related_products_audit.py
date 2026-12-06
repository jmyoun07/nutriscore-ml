#!/usr/bin/env python3
"""
Closely related products and the independence of the held-out set
(Reviewer 1, comment 3).

The reported partition is a product-level random split stratified by grade. Products
that share a recipe, a brand or a packer can then fall on both sides of it. This
script answers four questions.

  1. Overlap. For the reported 75:25 partition, how many held-out products have a
     related product in the training partition: an identical ingredient statement,
     a near-identical one (same recipe family), the same brand, the same packer
     (establishment) code, and the same packaging. The packaging fields record
     material and shape only, so they are reported but not used for grouping.

  2. Does overlap help? The unchanged held-out predictions of the reported
     estimator are scored separately for held-out products with and without a
     related training product.

  3. Grouped evaluation. Every product is placed in a group by three rules
     (recipe family; brand; packer), and each rule is evaluated by grouped,
     grade-stratified 4-fold cross-validation, so that no group is ever split
     across training and evaluation. Linking every product to every other through
     any of the three keys produces one component holding most of the sample
     (retailer brands carry many recipes, and one recipe is sold under several
     brands), which cannot be held out, so the strictest scheme is built instead as
     brand-grouped folds from whose evaluation fold every product with a
     recipe-family or packer link to the training folds is then removed
     ('brand-grouped, recipe and packer purged'). A product-level
     (ungrouped) 4-fold cross-validation with the same folds machinery is the
     reference, so the difference isolates the effect of grouping. All arms are
     refitted in every fold with unchanged hyperparameters: the full model
     (two-stage), category-mean imputation, zero substitution, the operator's
     ingredient-based estimate, and the strongest direct classifier (D3).

  4. Precision. Intervals come from a cluster bootstrap that resamples whole
     linked groups (recipe family and packer linked together), so that related products are never
     treated as independent evidence, for every scheme including the reference.

Recipe family: ingredient statements normalized (lower case, accents, digits,
percentages and punctuation removed) and linked when the cosine similarity of their
word unigram-bigram TF-IDF vectors is 0.90 or more; families are the connected
components. Brand: the first brands_tags entry, the brand under which the product
is recorded (linking on any shared entry merges retailer sub-brands into one group of
a quarter of the sample). Packer: products linked when they share an emb_codes_tags
entry that carries a digit and is not a forest-certification (fsc-) code, i.e. an
establishment or packer code.

Run: python scripts/related_products_audit.py
Needs data/related_meta.parquet (fetch_related_meta.py)
Writes data/related_products_audit.json
"""
import sys, os, json, re, unicodedata, warnings, time
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import train_test_split, StratifiedGroupKFold, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
import lightgbm as lgb
from nutriscore_2023 import (NutriInput, flags_from_categories,
                             compute_score_2023, compute_grade_2023)

warnings.filterwarnings("ignore")
RNG, B, K = 42, 2000, 4
SIM = 0.90
GR = "abcde"
G2I = {g: i for i, g in enumerate(GR)}
NUM_COLS = ["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "proteins"]
FLAG_KEYS = ["is_beverage", "is_water", "is_cheese", "is_fat_oil_nuts_seeds",
             "is_red_meat_product", "has_non_nutritive_sweetener"]
HP = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8,
          colsample_bytree=0.6, random_state=RNG, n_jobs=4, verbose=-1)
OUT = {"similarity_threshold": SIM, "folds": K, "bootstrap": B}
T0 = time.time()
log = lambda *a: print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

df = pd.read_parquet("data/declared_dataset.parquet")
df = df[df["fvl_declared"].between(0, 100)].reset_index(drop=True)
n = len(df)
y = df.fvl_declared.values.astype(float)
op = np.clip(df.fvl_operator_estimate.values.astype(float), 0, 100)  # stored values above 100 (or below 0) are clipped to the admissible range, as the model's are
op0 = np.where(np.isnan(op), 0.0, op)
flags_list = [flags_from_categories(ct, sw) for ct, sw in zip(df["categories_tags"], df["sweet"])]
Xflags = np.array([[float(fl[k]) for k in FLAG_KEYS] for fl in flags_list])


def grade_of(i, fvl):
    r = df.iloc[i]; fl = flags_list[i]
    x = NutriInput(energy=r.energy_kj, sugars=r.sugars, saturated_fat=r.satfat, fat=r.fat,
                   salt=r.salt, fiber=r.fiber, proteins=r.proteins, fvl=float(fvl), **fl)
    return G2I[compute_grade_2023(compute_score_2023(x)["score"], fl["is_beverage"],
                                  fl["is_water"], fl["is_fat_oil_nuts_seeds"])]


idx = np.arange(n)
true = np.array([grade_of(i, y[i]) for i in idx])
g0 = np.array([grade_of(i, 0.0) for i in idx])
g100 = np.array([grade_of(i, 100.0) for i in idx])
S1 = true != g0
DEP = g0 != g100
log(f"modeling sample {n:,}; FVL-sensitive {S1.sum():,}; FVL-dependent {DEP.sum():,}")

# ---- linking fields ----------------------------------------------------------
meta = pd.read_parquet("data/related_meta.parquet").drop_duplicates("code").set_index("code")
meta = meta.reindex(df["code"])
as_list = lambda v: [str(x) for x in v] if v is not None and not isinstance(v, float) else []
brands_all = [as_list(v) for v in meta["brands_tags"].values]
brands = [b[:1] for b in brands_all]
packers = [[p for p in as_list(v) if not p.startswith("fsc") and re.search(r"\d", p)]
           for v in meta["emb_codes_tags"].values]
packg = [tuple(sorted(as_list(v))) for v in meta["packaging_tags"].values]
OUT["fields_present"] = dict(
    brand=int(sum(1 for b in brands if b)), packer=int(sum(1 for p in packers if p)),
    packaging=int(sum(1 for p in packg if p)), n=int(n))
log("fields present:", OUT["fields_present"])


def norm(t):
    t = unicodedata.normalize("NFKD", str(t or "").lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"\d+([.,]\d+)?\s*%?", " ", t)
    t = re.sub(r"[^a-z]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


ntext = [norm(t) for t in df.ingredients_text]
V = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit_transform(ntext)
V = V.tocsr()

# near-identical pairs, in chunks
rows_, cols_, sims_ = [], [], []
for a in range(0, n, 1500):
    blk = (V[a:a + 1500] @ V.T).tocoo()
    keep = (blk.data >= SIM) & (blk.row + a != blk.col)
    rows_.append(blk.row[keep] + a); cols_.append(blk.col[keep]); sims_.append(blk.data[keep])
pr, pc = np.concatenate(rows_), np.concatenate(cols_)
log(f"near-identical ingredient pairs (cos >= {SIM}): {len(pr)//2:,}")


def components(pairs_r, pairs_c):
    A = sp.coo_matrix((np.ones(len(pairs_r)), (pairs_r, pairs_c)), shape=(n, n))
    return connected_components(A, directed=False)[1]


def key_pairs(keys):
    """Pairs linking each product to the first product carrying the same key."""
    first, r, c = {}, [], []
    for i, ks in enumerate(keys):
        for k in ks:
            if k in first:
                r.append(i); c.append(first[k])
            else:
                first[k] = i
    return np.array(r, int), np.array(c, int)


br_r, br_c = key_pairs(brands)
pk_r, pk_c = key_pairs(packers)
G = {
    "recipe family": components(pr, pc),
    "brand": components(br_r, br_c),
    "packer": components(pk_r, pk_c),
}
G["recipe family or packer"] = components(np.concatenate([pr, pk_r]), np.concatenate([pc, pk_c]))
# group labels, for the repeated grouped cross-validation of Reviewer 2, comment 12 (cv_comparators.py)
pd.DataFrame({"code": df.code.astype(str).values, **{k.replace(" ", "_"): v for k, v in G.items()}}).to_parquet(
    "data/product_groups.parquet", index=False)
if "--groups-only" in sys.argv:
    print("[written] data/product_groups.parquet"); sys.exit()
a_r, a_c = key_pairs(brands_all)
_all = components(np.concatenate([pr, a_r, pk_r]), np.concatenate([pc, a_c, pk_c]))
OUT["all_keys_linked_largest_component"] = int(pd.Series(_all).value_counts().iloc[0])
exact = pd.Series(ntext).map({t: k for k, t in enumerate(pd.unique(pd.Series(ntext)))}).values


def gstats(g):
    s = pd.Series(g).value_counts()
    return dict(n_groups=int(len(s)), singletons=int((s == 1).sum()),
                largest=int(s.iloc[0]), largest_pct=float(100 * s.iloc[0] / n),
                products_in_groups_of_2_or_more=int(s[s > 1].sum()),
                products_in_groups_of_2_or_more_pct=float(100 * s[s > 1].sum() / n))


OUT["groups"] = {k: gstats(v) for k, v in G.items()}
OUT["groups"]["identical ingredient statement"] = gstats(exact)
for k, v in OUT["groups"].items():
    log(f"  {k:32} groups {v['n_groups']:>6,}  largest {v['largest']:>5,} "
        f"({v['largest_pct']:.1f}%)  in shared groups {v['products_in_groups_of_2_or_more_pct']:.1f}%")

# ---- 1. overlap of the reported partition --------------------------------------
tr, te = train_test_split(idx, test_size=0.25, random_state=RNG, stratify=np.array(list(GR))[true])
in_tr = np.zeros(n, bool); in_tr[tr] = True


def overlap(groups):
    g_tr = set(groups[tr])
    hit = np.array([groups[i] in g_tr for i in te])
    return hit


# maximum similarity of each held-out statement to any training statement
maxsim = np.zeros(len(te))
Vtr = V[tr]
for a in range(0, len(te), 1500):
    maxsim[a:a + 1500] = (V[te[a:a + 1500]] @ Vtr.T).max(axis=1).toarray().ravel()
brand_tr = set(b for i in tr for b in brands[i])
brand_all_tr = set(b for i in tr for b in brands_all[i])
pack_tr = set(p for i in tr for p in packers[i])
packg_tr = set(packg[i] for i in tr if packg[i])
HIT = {
    "identical ingredient statement": overlap(exact),
    "near-identical ingredient statement (recipe family)": maxsim >= SIM,
    "same brand": np.array([any(b in brand_tr for b in brands[i]) for i in te]),
    "same packer code": np.array([any(p in pack_tr for p in packers[i]) for i in te]),
    "same packaging description": np.array([bool(packg[i]) and packg[i] in packg_tr for i in te]),
    "same brand, any brand tag": np.array([any(b in brand_all_tr for b in brands_all[i]) for i in te]),
    "same recipe family or packer group": overlap(G["recipe family or packer"]),
}
HIT["any of recipe family, brand or packer"] = (
    HIT["same recipe family or packer group"] | HIT["same brand"])
has = {"same brand": np.array([bool(brands[i]) for i in te]),
       "same packer code": np.array([bool(packers[i]) for i in te]),
       "same packaging description": np.array([bool(packg[i]) for i in te])}
OUT["overlap_reported_split"] = {}
for k, h in HIT.items():
    d = dict(n=int(h.sum()), pct=float(100 * h.mean()), test_n=int(len(te)),
             sensitive_n=int(h[S1[te]].sum()), sensitive_pct=float(100 * h[S1[te]].mean()))
    if k in has:
        d["test_with_field"] = int(has[k].sum())
        d["pct_of_test_with_field"] = float(100 * h.sum() / max(has[k].sum(), 1))
    OUT["overlap_reported_split"][k] = d
    log(f"  overlap {k:52} {d['n']:>5,} ({d['pct']:.1f}%)   FVL-sensitive {d['sensitive_pct']:.1f}%")
OUT["max_similarity_quantiles"] = {str(q): float(np.quantile(maxsim, q))
                                   for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
s = pd.Series([p for p in packg if p]).value_counts()
OUT["packaging_descriptions"] = dict(distinct=int(len(s)), most_common=" / ".join(s.index[0]),
                                     most_common_n=int(s.iloc[0]),
                                     top10_share_pct=float(100 * s.head(10).sum() / s.sum()))

# ---- model machinery -------------------------------------------------------------
Xnum = df[NUM_COLS].fillna(-1).values.astype(float)


def fit_predict(trn, evl):
    tf = TfidfVectorizer(min_df=5, max_features=4000, ngram_range=(1, 2), lowercase=True)
    tf.fit(df.ingredients_text.iloc[trn])
    Xt = tf.transform(df.ingredients_text)
    build = lambda r, fl=False: sp.hstack(
        [sp.csr_matrix(Xnum[r]), Xt[r]] + ([sp.csr_matrix(Xflags[r])] if fl else [])).tocsr()
    reg = lgb.LGBMRegressor(**HP).fit(build(trn), y[trn])
    clf = lgb.LGBMClassifier(objective="multiclass", num_class=5, **HP).fit(
        build(trn, True), true[trn])
    cm = df.iloc[trn].groupby("cat_leaf")["fvl_declared"].mean()
    gm = y[trn].mean()
    fv = {"Full model (two-stage)": np.clip(reg.predict(build(evl)), 0, 100),
          "Category-mean imputation": df.cat_leaf.iloc[evl].map(cm).fillna(gm).values,
          "Zero substitution": np.zeros(len(evl)),
          "Operator estimate": op0[evl]}
    pred = {k: np.array([grade_of(i, f) for i, f in zip(evl, v)]) for k, v in fv.items()}
    pred["Direct classifier (D3)"] = clf.predict(build(evl, True)).astype(int)
    return pred, fv["Full model (two-stage)"]


ARMS = ["Full model (two-stage)", "Category-mean imputation", "Zero substitution",
        "Operator estimate", "Direct classifier (D3)"]
CL = G["recipe family or packer"]


def cluster_boot(rows, ok, mask_all, pairs):
    """Cluster bootstrap over linked groups; returns CI per arm and per paired delta."""
    rng = np.random.RandomState(RNG)
    cl = CL[rows]
    uniq, inv = np.unique(cl, return_inverse=True)
    members = [[] for _ in uniq]
    for j, g in enumerate(inv):
        members[g].append(j)
    members = [np.array(m) for m in members]
    acc = {a: [] for a in ARMS}; dl = {p: [] for p in pairs}
    for _ in range(B):
        pick = rng.randint(0, len(uniq), len(uniq))
        s = np.concatenate([members[g] for g in pick])
        s = s[mask_all[s]]
        if len(s) < 2:
            continue
        for a in ARMS:
            acc[a].append(ok[a][s].mean())
        for p in pairs:
            dl[p].append(ok[p[0]][s].mean() - ok[p[1]][s].mean())
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {a: ci(acc[a]) for a in ARMS}, {f"{p[0]} minus {p[1]}": ci(dl[p]) for p in pairs}


PAIRS = [("Full model (two-stage)", "Category-mean imputation"),
         ("Full model (two-stage)", "Operator estimate"),
         ("Full model (two-stage)", "Direct classifier (D3)")]


def summarize(rows, pred, fvl_hat, label):
    t = true[rows]
    ok = {a: (pred[a] == t) for a in ARMS}
    res = {"n": int(len(rows)), "fvl_mae_full": float(np.abs(fvl_hat - y[rows]).mean())}
    for pop, m in (("fvl_sensitive", S1[rows]), ("fvl_dependent", DEP[rows]),
                   ("all", np.ones(len(rows), bool))):
        ci, dci = cluster_boot(rows, ok, m, PAIRS)
        res[pop] = {"n": int(m.sum()),
                    "acc": {a: float(ok[a][m].mean()) for a in ARMS}, "acc_ci": ci,
                    "delta": {f"{p[0]} minus {p[1]}": float(ok[p[0]][m].mean() - ok[p[1]][m].mean())
                              for p in PAIRS}, "delta_ci": dci}
    r = res["fvl_sensitive"]
    log(f"{label}: n={len(rows):,}; FVL-sensitive n={r['n']:,}; "
        + "; ".join(f"{a.split(' (')[0]} {r['acc'][a]:.3f}" for a in ARMS))
    for k, v in r["delta"].items():
        log(f"    {k:58} {v:+.3f} [{r['delta_ci'][k][0]:+.3f}, {r['delta_ci'][k][1]:+.3f}]")
    return res


# ---- 2. does overlap help? (reported partition, unchanged predictions) ----------
log("fitting the reported partition ...")
pred_te, fvl_te = fit_predict(tr, te)
OUT["reported_split"] = summarize(te, pred_te, fvl_te, "reported random split")
rel = HIT["any of recipe family, brand or packer"]
rec = HIT["near-identical ingredient statement (recipe family)"]
OUT["by_overlap"] = {}
for name, h in (("recipe family in training", rec), ("any linked product in training", rel)):
    for side, m in (("with", h), ("without", ~h)):
        rows = te[m]
        p = {a: pred_te[a][m] for a in ARMS}
        OUT["by_overlap"][f"{side} {name}"] = summarize(rows, p, fvl_te[m], f"  {side} {name}")

# ---- 3. grouped cross-validation -----------------------------------------------
OUT["cv"] = {}
strat = true
schemes = [("product-level (ungrouped)", None)] + [(k, G[k]) for k in
           ("recipe family", "brand", "packer")]
for name, grp in schemes:
    log(f"cross-validation: {name}")
    if grp is None:
        splits = StratifiedKFold(K, shuffle=True, random_state=RNG).split(idx, strat)
    else:
        splits = StratifiedGroupKFold(K, shuffle=True, random_state=RNG).split(idx, strat, grp)
    P = {a: np.zeros(n, int) for a in ARMS}; FV = np.zeros(n)
    fold_n, leak = [], []
    for trn, evl in splits:
        p, f = fit_predict(trn, evl)
        for a in ARMS:
            P[a][evl] = p[a]
        FV[evl] = f
        fold_n.append(int(len(evl)))
        if grp is not None:
            leak.append(int(len(set(grp[trn]) & set(grp[evl]))))
    OUT["cv"][name] = summarize(idx, P, FV, f"  {name}")
    OUT["cv"][name]["fold_sizes"] = fold_n
    OUT["cv"][name]["groups_split_across_folds"] = leak

# strictest: brand-grouped folds, evaluation purged of recipe-family/packer links
log("cross-validation: brand-grouped, recipe and packer purged")
RP = G["recipe family or packer"]
keep_all = np.zeros(n, bool)
P = {a: np.zeros(n, int) for a in ARMS}; FV = np.zeros(n)
for trn, evl in StratifiedGroupKFold(K, shuffle=True, random_state=RNG).split(idx, strat, G["brand"]):
    linked = set(RP[trn])
    ev = np.array([i for i in evl if RP[i] not in linked])
    keep_all[ev] = True
    p, f = fit_predict(trn, ev)
    for a in ARMS:
        P[a][ev] = p[a]
    FV[ev] = f
rows = np.where(keep_all)[0]
OUT["cv"]["brand-grouped, recipe and packer purged"] = summarize(
    rows, {a: P[a][rows] for a in ARMS}, FV[rows], "  brand-grouped, purged")
OUT["cv"]["brand-grouped, recipe and packer purged"]["purged_n"] = int(n - len(rows))

with open("data/related_products_audit.json", "w", encoding="utf-8") as fh:
    json.dump(OUT, fh, indent=1)
log("[written] data/related_products_audit.json")
