#!/usr/bin/env python3
"""
Independently verified sample of FVL-absent products (Reviewer 2, comment 9): sampling
and blinded verification sheets.

Frame. The candidate pool (data/verification_pool.parquet) is a seeded simple random sample
of the target population, i.e. eligible products of the pinned snapshot with no declared
FVL value. Within it, only FVL-dependent products are sampled: those whose grade at FVL 0
differs from the grade at FVL 100. For every other product no admissible FVL value changes
the grade, so its grade is correct by construction whatever the estimate, and verifying
its FVL value cannot change the grade-level result; the population share of such products
is reported from the pool.

Strata (2 x 2, 75 products each, 300 in all):
  market support    first market among the markets with at least 50 modeling-sample
                    products (the markets the weighting analysis can represent) or not
  predicted FVL     the archived estimator's prediction <= 40 or > 40 (the first point
                    threshold), so that products the model places above the threshold,
                    where most grade changes arise, are not left to chance
Within each stratum products are drawn by simple random sampling with a fixed seed. Each
stratum also has 15 reserve products, used in their listed order only to replace a sampled
product that the verifiers cannot verify (no legible ingredient list); every replacement is
reported. Sampling weights are the stratum size in the pool divided by the number verified.

Blinding. The verification sheets show only what a verifier needs to determine the FVL
value (identity, link to the product photographs, ingredient statement as recorded) in a
random order, and carry neither the stratum, the model prediction, the operator's estimate,
nor the nutrient panel. Those are kept in data/verification_key.parquet, whose SHA-256 is
printed in the protocol before verification starts, so that the predictions are fixed in
advance of the reference values.

Run: python scripts/verification_sample.py
Writes data/verification_key.parquet, data/verification_sample.json, and in
../../Verification_sample/: the two rater sheets and the adjudication sheet.
"""
import sys, os, json, hashlib
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import scipy.sparse as sp
import joblib
import lightgbm as lgb
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from nutriscore_2023 import NutriInput, flags_from_categories, compute_score_2023, compute_grade_2023

SEED = 20261205
N_PER, N_RES = 75, 15
NUM = ["energy_kj", "sugars", "satfat", "fat", "salt", "fiber", "proteins"]
ARCH = "../Zenodo_archive/model"
OUTDIR = "../Verification_sample"
os.makedirs(OUTDIR, exist_ok=True)
OUT = {}

pool = pd.read_parquet("data/verification_pool.parquet").drop_duplicates("code").reset_index(drop=True)
pool = pool[pool[NUM[1:]].notna().all(axis=1) & pool.energy_kj.notna()].reset_index(drop=True)
OUT["pool_n"] = len(pool)
supported = json.load(open("data/ipw_stratified.json", encoding="utf-8"))["ipw"]["supported_markets"]

# ---- grade band, prediction --------------------------------------------------------------
flags = [flags_from_categories(ct, sw) for ct, sw in zip(pool.categories_tags, pool.sweet)]


def grade(i, fvl):
    r, fl = pool.iloc[i], flags[i]
    x = NutriInput(energy=r.energy_kj, sugars=r.sugars, saturated_fat=r.satfat, fat=r.fat, salt=r.salt,
                   fiber=r.fiber, proteins=r.proteins, fvl=float(fvl), **fl)
    return compute_grade_2023(compute_score_2023(x)["score"], fl["is_beverage"], fl["is_water"],
                              fl["is_fat_oil_nuts_seeds"])


pool["grade_at_fvl_0"] = [grade(i, 0) for i in range(len(pool))]
pool["grade_at_fvl_100"] = [grade(i, 100) for i in range(len(pool))]
pool["fvl_dependent"] = pool.grade_at_fvl_0 != pool.grade_at_fvl_100
tf = joblib.load(f"{ARCH}/tfidf_vectorizer.joblib")
bst = lgb.Booster(model_file=f"{ARCH}/fvl_lightgbm.txt")
X = sp.hstack([sp.csr_matrix(pool[NUM].fillna(-1).values.astype(float)),
               tf.transform(pool.ingredients_text.fillna(""))]).tocsr()
pool["model_fvl"] = np.clip(bst.predict(X), 0, 100)
pool["grade_from_model"] = [grade(i, v) for i, v in enumerate(pool.model_fvl)]
pool["supported_market"] = pool.country1.isin(supported)
pool["pred_band"] = np.where(pool.model_fvl > 40, "predicted >40", "predicted <=40")
pool["stratum"] = np.where(pool.supported_market, "supported market", "unsupported market") + " | " + pool.pred_band
OUT["pool_fvl_dependent_n"] = int(pool.fvl_dependent.sum())
OUT["pool_fvl_dependent_share"] = float(pool.fvl_dependent.mean())
OUT["pool_supported_share"] = float(pool.supported_market.mean())
print(f"pool {len(pool):,}; FVL-dependent {pool.fvl_dependent.sum():,} ({100 * pool.fvl_dependent.mean():.1f}%)")

# ---- stratified draw ---------------------------------------------------------------------
frame = pool[pool.fvl_dependent].reset_index(drop=True)
rng = np.random.default_rng(SEED)
rows, OUT["strata"] = [], {}
for s in sorted(frame.stratum.unique()):
    f = frame[frame.stratum == s]
    assert len(f) >= N_PER + N_RES, (s, len(f))
    order = rng.permutation(len(f))[:N_PER + N_RES]
    pick = f.iloc[order].copy()
    pick["role"] = ["main"] * N_PER + [f"reserve {k + 1}" for k in range(N_RES)]
    pick["stratum_pool_n"] = len(f)
    rows.append(pick)
    OUT["strata"][s] = {"pool_n": int(len(f)), "main": N_PER, "reserve": N_RES}
    print(f"  {s:42} pool {len(f):>6,}  drawn {N_PER} + {N_RES} reserve")
key = pd.concat(rows, ignore_index=True)
key = key.iloc[rng.permutation(len(key))].reset_index(drop=True)
key.insert(0, "sample_id", [f"V{k + 1:03d}" for k in range(len(key))])
key["off_url"] = "https://world.openfoodfacts.org/product/" + key.code
key["product_name"] = key.product_name.fillna("").map(lambda s: " | ".join(dict.fromkeys(t.strip() for t in s.split("|") if t.strip())))
cols = ["sample_id", "role", "code", "off_url", "stratum", "stratum_pool_n", "supported_market", "country1",
        "lang", "grade_off", "grade_at_fvl_0", "grade_at_fvl_100", "model_fvl", "grade_from_model",
        "fvl_operator_value", "fvl_tags"] + NUM + ["categories_tags", "sweet", "ingredients_text",
                                                   "product_name", "brands", "quantity", "cat_leaf"]
key = key[cols]
OUT["n_main"], OUT["n_reserve"] = int((key.role == "main").sum()), int((key.role != "main").sum())
print(f"key: {len(key)} products")

# ---- blinded sheets ----------------------------------------------------------------------
SHOW = [("sample_id", "Sample ID", 9), ("list", "List", 16), ("code", "GTIN", 16),
        ("off_url", "Product page (photos)", 30), ("product_name", "Product name", 30),
        ("brands", "Brand", 16), ("quantity", "Quantity", 10), ("country1", "First market", 14),
        ("lang", "Language", 8), ("cat_leaf", "Category (as recorded)", 24),
        ("ingredients_text", "Ingredient statement (as recorded)", 60)]
FILL = [("Verifiable (Y/N)", 11), ("If N: reason", 18),
        ("Source used (photo / page text / manufacturer site)", 20),
        ("Percentages printed for FVL ingredients (all / some / none)", 18),
        ("FVL ingredients and amounts used (ingredient: % ; x2 if dried/concentrate)", 40),
        ("FVL %, 2023 definition (0-100)", 12), ("Confidence (high / medium / low)", 12), ("Notes", 30)]
# opaque replacement groups: a reserve may replace only a main product of the same group; the
# letters are assigned at random and their meaning is kept in the key, not in the sheets
GL = dict(zip(sorted(key.stratum.unique()), rng.permutation(list("ABCD"))))
key["replacement_group"] = key.stratum.map(GL)
key.to_parquet("data/verification_key.parquet")
OUT["key_sha256"] = hashlib.sha256(open("data/verification_key.parquet", "rb").read()).hexdigest()
blind = key.copy()
blind["list"] = np.where(blind.role == "main", "main, group " + blind.replacement_group,
                         "reserve, group " + blind.replacement_group + ", " + blind.role.str.replace("reserve ", "no. "))
blind["is_main"] = blind.role == "main"
# reserves are listed after the main sample, so that verifiers reach them only when needed
blind["rno"] = blind.role.str.extract(r"(\d+)$")[0].fillna(0).astype(int)
blind = pd.concat([blind[blind.is_main], blind[~blind.is_main].sort_values(["replacement_group", "rno"])],
                  ignore_index=True)
blind["country1"] = blind.country1.str.replace("en:", "", regex=False)
blind["cat_leaf"] = blind.cat_leaf.fillna("")


def sheet(path, title, extra=()):
    wb = Workbook(); ws = wb.active; ws.title = "Verification"
    heads = SHOW + [(h, w) if isinstance(h, str) else h for h, w in FILL] + list(extra)
    hdr = [h[1] if len(h) == 3 else h[0] for h in heads]
    ws.append(hdr)
    for c, h in enumerate(heads, 1):
        cell = ws.cell(row=1, column=c)
        cell.font = Font(bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        cell.fill = PatternFill("solid", fgColor="DDEBF7" if c <= len(SHOW) else "FFF2CC")
        ws.column_dimensions[cell.column_letter].width = h[2] if len(h) == 3 else h[1]
    for _, r in blind.iterrows():
        ws.append([r[k] if r[k] is not None else "" for k, _, _ in SHOW] + [""] * (len(heads) - len(SHOW)))
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        row[3].hyperlink = row[3].value
        row[3].font = Font(color="0563C1", underline="single")
    ws.freeze_panes = "B2"
    n = len(blind) + 1
    col = {h: i + 1 for i, h in enumerate(hdr)}
    from openpyxl.utils import get_column_letter as L
    for h, opts in (("Verifiable (Y/N)", '"Y,N"'),
                    ("Percentages printed for FVL ingredients (all / some / none)", '"all,some,none"'),
                    ("Confidence (high / medium / low)", '"high,medium,low"')):
        dv = DataValidation(type="list", formula1=opts, allow_blank=True)
        ws.add_data_validation(dv); dv.add(f"{L(col[h])}2:{L(col[h])}{n}")
    h = "FVL %, 2023 definition (0-100)"
    dv = DataValidation(type="decimal", operator="between", formula1="0", formula2="100", allow_blank=True)
    ws.add_data_validation(dv); dv.add(f"{L(col[h])}2:{L(col[h])}{n}")
    ws2 = wb.create_sheet("Read me")
    for line in (title, "", "Record the FVL value of each product under the 2023 definition in the protocol",
                 "(Verification_protocol.docx). Work through the 'main' list in order. Use a reserve product only",
                 "when a main product cannot be verified: take the lowest-numbered unused reserve of the same group",
                 "(column 'List'), and record the reason in 'If N: reason' of the main product.",
                 "Do not consult the other rater's sheet, the Open Food Facts nutrition panel or Nutri-Score,",
                 "or any FVL value shown on the product page, before the sheet is complete."):
        ws2.append([line])
    wb.save(path)


sheet(f"{OUTDIR}/Verification_rater1.xlsx", "Rater 1: independent FVL verification")
sheet(f"{OUTDIR}/Verification_rater2.xlsx", "Rater 2: independent FVL verification")
sheet(f"{OUTDIR}/Verification_adjudication.xlsx", "Adjudication: agreed FVL value where the raters differ",
      extra=[("Rater 1 FVL", 10), ("Rater 2 FVL", 10), ("Adjudicated FVL %", 12), ("Adjudication note", 30)])
json.dump(OUT, open("data/verification_sample.json", "w", encoding="utf-8"), indent=1)
print(f"[written] {OUTDIR}/Verification_rater1.xlsx, _rater2.xlsx, _adjudication.xlsx; data/verification_key.parquet")
