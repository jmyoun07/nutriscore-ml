#!/usr/bin/env python3
"""
Number-bearing manuscript text regenerated from the audit JSON files after the FVL
field-rule correction (Reviewer 1, comments 1-2). Imported by build_revision.py.

EDITS: (reviewer, paragraph anchor in MN_FINAL.docx, old substring or None for the
        whole paragraph, new text). Edits to one paragraph are applied in order to the
        original text; build_revision.py then highlights only the changed words.
GRIDS: (reviewer, table index, full cell grid) -- None leaves a cell untouched.
"""
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")
J = lambda name: json.load(open(os.path.join(DATA, name), encoding="utf-8"))

FS = J("fvl_strata.json")
FC = J("figure_ci.json")
DG = J("direct_grade_results.json")
RA = J("reference_grade_audit.json")
MV = J("missingness_validation.json")
CF = J("category_feature_audit.json")
US = J("usda_readiness_results.json")
SF = J("study_flow_audit.json")
SRC = J("fvl_source_audit.json")
OP = J("operator_estimate_baseline.json")
OPC = J("operator_paired_comparison.json")
_cov = OPC["coverage_all_declared"]

# ---- formatting ---------------------------------------------------------------
c = lambda k: f"{int(k):,}"
f1 = lambda x: f"{x:.1f}"
f2 = lambda x: f"{x:.2f}"
f3 = lambda x: f"{x:.3f}"
p1 = lambda x: f"{100 * x:.1f}"                    # share -> percent, 1 dp
sg2 = lambda x: ("+" if x >= 0 else "-") + f"{abs(x):.2f}"
sg3 = lambda x: ("+" if x >= 0 else "-") + f"{abs(x):.3f}"
m3 = lambda x: ("-" if x < 0 else "") + f"{abs(x):.3f}"     # signed only when negative
m2 = lambda x: ("-" if x < 0 else "") + f"{abs(x):.2f}"

# ---- values -------------------------------------------------------------------
AL = SF["allocation"]
N_MS, N_TR, N_TE = AL["modeling_sample"], AL["train"], AL["test"]
N_S, N_FR, N_NF, N_SNF = AL["sensitive_test"], AL["transport_train_france"], \
    AL["transport_test_nonfrance"], AL["sensitive_nonfrance"]
N_OUT = SF["single_criterion_losses"]["fvl_out_of_range"]

ST = FS["strata"]
S1, S2, S3, SD, SA = (ST["S1 zero-sensitive"], ST["S2 overestimation-exposed"],
                      ST["S3 FVL-invariant"], ST["S1 + S2 FVL-dependent"],
                      ST["All held-out products"])
ARMS = ["Zero substitution", "Ingredient-keyword rule", "Category-mean imputation",
        "Nutrients only (ML)", "Full model (two-stage)", "Direct classifier (D3)"]
A = lambda s, arm: s["arms"][arm]
D = lambda s, k: s["deltas"][f"Full model (two-stage) minus {k}"]
MECH = FS["s2_mechanism"]

R = FC["random_split"]["arms"]
RZ, RK, RC, RN, RF, RD = (R["Zero substitution"], R["Ingredient-keyword rule"],
                          R["Category-mean imputation"], R["Nutrients only (ML)"],
                          R["Full model"], R["_delta_full_minus_baseline"])
T = FC["transport"]["arms"]
TC, TF, TD = T["Category-mean imputation"], T["Full model"], T["_delta_full_minus_baseline"]
MK = FC["transport"]["markets"]

P, TP, NF, BT = DG["primary"], DG["transport"], DG["no_fiber"], DG["boot"]
TS, D1, D2, D3, D4 = P
DIRECT = P[1:]
best_t = max(TP[1:], key=lambda r: r["acc_s"])
best_nf = max(NF[1:], key=lambda r: r["acc_s"])
inadm = [r["inadm"] for r in DIRECT]
inadm_t = [r["inadm"] for r in TP[1:]]
bD3 = BT["arms"]["D3 direct multiclass + category flags"]
bTS = BT["arms"]["TS two-stage (FVL -> official scorer)"]

CBC = {r["klass"]: r for r in RA["concordance_by_class"]}
BYC = {r["label"]: r for r in RA["by_class"]} if isinstance(RA["by_class"], list) else RA["by_class"]
BC = RA["by_concordance"]
BOOT_RA = RA["bootstrap"]
BEVC = RA["beverages_concordant"]

REF, REAL, STR, MB = MV["reference"], MV["realistic"], MV["strata"], MV["bootstrap"]
n_masked = N_TE - MV["mask_counts"]["0"]

DI, ARM, DL, ATT, TR = (CF["diagnostics"], CF["arms"], CF["deltas_vs_A0"],
                        CF["attribution"], CF["transport"])
A0, A1, A2, A3 = (ARM["A0 as published"], ARM["A1 leave-one-out"],
                  ARM["A2 leave-one-out with shrinkage"], ARM["A3 no category feature"])
FT = CF["feature_target_correlation"]

GM, KW, MM = US["general"]["model"], US["general"]["keyword"], US["mapped"]["model"]
TT = US["text_transfer"]

src_c, ip = SRC["source_counts"], SRC["ingredient_percentage"]
tb = SRC["test_by_source"]
pr, pc, co = tb["producer"], tb["producer record, contributor value"], tb["contributor"]
dd, nv, to = SRC["sensitive_producer_minus_contributor"], SRC["test_value_not_printed"], \
    SRC["test_overall"]

df = pd.read_parquet(os.path.join(DATA, "declared_dataset.parquet"))
ms = df[df.fvl_declared.between(0, 100)]
n_leg_entered = int(ms.fvl_tag_legumes_entered.sum())
n_leg_est = int(ms.fvl_tag_legumes_estimate.sum())
n_nuts_read = N_MS - n_leg_entered

EDITS, GRIDS = [], []
ADDROWS = []   # (reviewer, table index, first-cell text of the row to insert below, cell values)
E = lambda anchor, old, new: EDITS.append((1, anchor, old, new))

# ---- Abstract -------------------------------------------------------------------
AB = "Methods: Development used Open Food Facts"
E(AB, "(accuracy 0.79 vs 0.60, +0.18 [95% CI 0.14-0.23]; QWK 0.90 vs 0.78), and 0.90 vs 0.84",
  f"(accuracy {f2(RF['acc'])} vs {f2(RC['acc'])}, {sg2(RD['acc'])} [95% CI "
  f"{f2(RD['acc_lo'])}-{f2(RD['acc_hi'])}]; QWK {f2(RF['qwk'])} vs {f2(RC['qwk'])}), and "
  f"{f2(A(SD, ARMS[4])['acc'])} vs {f2(A(SD, ARMS[2])['acc'])}")
E(AB, "Direct classification matched that subgroup but trailed overall (0.87 vs 0.94).",
  f"Direct classification led in that subgroup ({f2(D3['acc_s'])}) but trailed "
  f"overall ({f2(D3['acc'])} vs {f2(TS['acc'])}).")
E(AB, "accuracy fell to 0.80.", f"accuracy fell to {f2(REAL[2]['acc'])}.")

# ---- 3.1 -----------------------------------------------------------------------
P31 = "The version-pinned scorer reproduced the operator's component-level"
E(P31, "a further 128 records whose declared FVL value fell outside the admissible range of 0 "
       "to 100, leaving a modeling sample of 12,445 products.",
  f"a further {c(N_OUT)} records whose declared FVL value fell outside the admissible range of "
  f"0 to 100, leaving a modeling sample of {c(N_MS)} products.")
E(P31, "allocated 9,333 of those products to training and 3,112 to the held-out test set, of "
       "which 534 were FVL-sensitive; the transportability analysis partitioned the same 12,445 "
       "products by market instead, giving 8,411 French training and 4,034 non-French evaluation "
       "products, of which 528 were FVL-sensitive; and the nutrient-missingness analysis reused "
       "the 3,112 held-out products.",
  f"allocated {c(N_TR)} of those products to training and {c(N_TE)} to the held-out test set, of "
  f"which {c(N_S)} were FVL-sensitive; the transportability analysis partitioned the same "
  f"{c(N_MS)} products by market instead, giving {c(N_FR)} French training and {c(N_NF)} "
  f"non-French evaluation products, of which {c(N_SNF)} were FVL-sensitive; and the "
  f"nutrient-missingness analysis reused the {c(N_TE)} held-out products.")

# ---- 3.3 -----------------------------------------------------------------------
P33 = "Zero substitution already misgraded 17.2% of products"
E(P33, None,
  f"Zero substitution already misgraded {p1(N_S / N_TE)}% of products, and an admissible FVL "
  f"value could alter the grade of {p1(SD['n'] / N_TE)}%; overall accuracy was therefore high "
  f"across all methods, and differences among methods were concentrated in the products whose "
  f"grade the FVL value can move. Within that subgroup, the gradient-boosted ML model recovered "
  f"the grade more accurately than the strongest deterministic baseline (accuracy "
  f"{f2(RF['acc'])}, 95% CI {f2(RF['acc_lo'])}-{f2(RF['acc_hi'])}, vs {f2(RC['acc'])}, 95% CI "
  f"{f2(RC['acc_lo'])}-{f2(RC['acc_hi'])}; QWK {f2(RF['qwk'])}, 95% CI {f2(RF['qwk_lo'])}-"
  f"{f2(RF['qwk_hi'])}, vs {f2(RC['qwk'])}, 95% CI {f2(RC['qwk_lo'])}-{f2(RC['qwk_hi'])}), and "
  f"the nutrients-only model reached only the level of that baseline (accuracy "
  f"{f2(RN['acc'])}), which isolates the incremental contribution of ingredient text (Table 3; "
  f"Figure 3). From a product-level bootstrap of the held-out test set (2,000 resamples), the "
  f"model advantage over the strongest baseline was {sg2(RD['acc'])} in accuracy (95% CI "
  f"{f2(RD['acc_lo'])}-{f2(RD['acc_hi'])}) and {sg2(RD['qwk'])} in QWK (95% CI "
  f"{f2(RD['qwk_lo'])}-{f2(RD['qwk_hi'])}), both intervals excluding the null. The model also "
  f"predicted the FVL value more closely than the baselines, with an MAE of {f1(RF['fvl_mae'])} "
  f"(95% CI {f1(RF['fvl_mae_lo'])}-{f1(RF['fvl_mae_hi'])}) compared with "
  f"{f1(RC['fvl_mae'])} for category-mean imputation and {f1(RZ['fvl_mae'])} for zero "
  f"substitution; the ingredient-keyword rule, despite reading the same text, achieved only "
  f"{f2(RK['acc'])} accuracy in the FVL-sensitive subgroup, which indicates that the learned "
  f"text representation, rather than the presence of keywords alone, carried the recoverable "
  f"signal. The keyword rule is, however, a minimal construction rather than an established "
  f"ingredient-based method, and superiority over ingredient-based estimation was judged against "
  f"the operator's own estimator instead (Section 3.3).")
E("Table 3. Nutri-Score grade recovery under a withheld FVL value", "(n=3112; FVL-sensitive subgroup n=534)",
  f"(n={N_TE}; FVL-sensitive subgroup n={N_S})")
E("Figure 3. Nutri-Score grade recovery in the FVL-sensitive subgroup", "the same 534 products",
  f"the same {N_S} products")
E("A SHAP (Shapley additive explanations) analysis of the full model indicated",
  "while ingredient-text terms for water, juice, and fruit or vegetable content provided the text "
  "contribution (Figure 4);",
  "while ingredient-text terms for water, sugar, juice, wheat, salt, and coffee, in French and "
  "Spanish, provided the text contribution (Figure 4);")
E("Figure 5. Confusion matrix of true versus recovered", "n=3112", f"n={N_TE}")

row = lambda name, r: [name, f1(r["fvl_mae"]), f2(r["acc_overall"]), f2(r["qwk_overall"]),
                       f2(r["acc"]), f2(r["qwk"])]
GRIDS.append((1, 3, [[None] * 6,
                     row("Zero substitution", RZ), row("Category-mean imputation", RC),
                     row("Ingredient-keyword rule", RK), row("Nutrients only (ML)", RN),
                     row("Full model (text and nutrients)", RF)]))

# ---- strata (Table 4, paragraphs) ----------------------------------------------
E("Since grade is monotone in FVL, each product's possible grades form a band", None,
  f"Since grade is monotone in FVL, each product's possible grades form a band between the grade "
  f"at FVL=0 and the grade at FVL=100, and that band divides the held-out test set into three "
  f"strata (Table 4). For {c(S3['n'])} products ({p1(S3['n'] / N_TE)}%) the band is a single "
  f"grade, so no FVL value whatsoever can change the grade. For {c(S1['n'])} products "
  f"({p1(S1['n'] / N_TE)}%), zero substitution already returns the wrong grade, which is the "
  f"FVL-sensitive subgroup reported above. For the remaining {c(S2['n'])} products "
  f"({p1(S2['n'] / N_TE)}%), zero substitution returns the correct grade, and yet the band spans "
  f"more than one grade, so an estimate above the true value can still cross a threshold. The FVL "
  f"value can therefore determine the grade of {c(SD['n'])} products ({p1(SD['n'] / N_TE)}%), "
  f"not of the {c(S1['n'])} alone.")
dc, dz = D(SD, "Category-mean imputation"), D(SD, "Zero substitution")
E("The three strata are not interchangeable as evaluation populations",
  "the full model recovered the grade for 90.1% of products, against 84.1% for category-mean "
  "imputation (paired difference +0.060, 95% CI 0.045 to 0.076) and 73.1% for zero substitution "
  "(+0.170, 95% CI 0.150 to 0.191).",
  f"the full model recovered the grade for {p1(A(SD, ARMS[4])['acc'])}% of products, against "
  f"{p1(A(SD, ARMS[2])['acc'])}% for category-mean imputation (paired difference "
  f"{sg3(dc['delta'])}, 95% CI {f3(dc['lo'])} to {f3(dc['hi'])}) and "
  f"{p1(A(SD, ARMS[0])['acc'])}% for zero substitution ({sg3(dz['delta'])}, 95% CI "
  f"{f3(dz['lo'])} to {f3(dz['hi'])}).")
E("The error mode in the overestimation-exposed stratum", None,
  f"The error mode in the overestimation-exposed stratum is the one monotonicity predicts. The full "
  f"model misgraded {MECH['misgraded_by_full_model']} of the {c(MECH['n'])} products there; all "
  f"{MECH['misgraded_and_overestimated']} overestimated the FVL value and none underestimated; "
  f"the mean overestimate was {f1(MECH['mean_overestimate_among_misgraded'])} percentage points "
  f"against a mean true value of {f1(MECH['mean_true_fvl_among_misgraded'])}, and all "
  f"{MECH['misgraded_and_overestimated']} moved the product to a more favorable grade. An FVL "
  f"estimator applied to this stratum therefore carries a one-sided risk of grading products too "
  f"generously, which zero substitution avoids only at the cost of being wrong throughout the "
  f"FVL-sensitive subgroup.")
E("Within the FVL-invariant stratum, every method that scores", None,
  f"Within the FVL-invariant stratum, every method that scores through the official algorithm "
  f"returned the reference grade for all {c(S3['n'])} products, which is the only stratum in which "
  f"the statement that the FVL value cannot change the grade holds exactly. The direct classifier, "
  f"which does not pass through the algorithm, was exact for {p1(A(S3, ARMS[5])['acc'])}% of the "
  f"same products, so the {A(S3, ARMS[5])['misgraded']} it misgraded are errors that the two-stage "
  f"design cannot make.")
E("Table 4. Grade-recovery accuracy by stratum", "(n=3112)", f"(n={N_TE})")
hdr4 = [None, f"FVL-sensitive (n={c(S1['n'])})", f"Overestimation-exposed (n={c(S2['n'])})",
        f"FVL-invariant (n={c(S3['n'])})", f"FVL-dependent (n={c(SD['n'])})",
        f"All held out (n={c(SA['n'])})"]
names4 = ["Zero substitution", "Ingredient-keyword rule", "Category-mean imputation",
          "Nutrients only (ML)", "Full model (two-stage)", "Direct grade classifier"]
order4 = [0, 1, 2, 3, 4, 5]
GRIDS.append((1, 4, [hdr4] + [[names4[i]] + [f3(A(s, ARMS[i])["acc"]) for s in (S1, S2, S3, SD, SA)]
                              for i in order4]))

# ---- 3.4 direct prediction --------------------------------------------------------
dts = D(S1, "Direct classifier (D3)")
E("Since a tree-based learner can predict the grade directly, without the FVL value as an input "
  "feature, four direct variants", None,
  f"Since a tree-based learner can predict the grade directly, without the FVL value as an input "
  f"feature, four direct variants were evaluated on the same partition, the same predictors, and "
  f"the same hyperparameters as the two-stage model (Table 5). Within the FVL-sensitive subgroup "
  f"the strongest direct variant, a multiclass classifier that also received the category flags, "
  f"was more accurate than the two-stage model (accuracy {f2(TS['acc_s'])}, 95% CI "
  f"{f2(bTS['acc_ci'][0])}-{f2(bTS['acc_ci'][1])}, for the two-stage model vs "
  f"{f2(D3['acc_s'])}, 95% CI {f2(bD3['acc_ci'][0])}-{f2(bD3['acc_ci'][1])}, for the direct "
  f"variant, difference {sg2(TS['acc_s'] - D3['acc_s'])}, 95% CI {m2(BT['d_acc'][0])} to "
  f"{m2(BT['d_acc'][1])}; QWK {f2(TS['qwk_s'])}, 95% CI {f2(bTS['qwk_ci'][0])}-"
  f"{f2(bTS['qwk_ci'][1])}, vs {f2(D3['qwk_s'])}, 95% CI {f2(bD3['qwk_ci'][0])}-"
  f"{f2(bD3['qwk_ci'][1])}, difference {sg2(TS['qwk_s'] - D3['qwk_s'])}, 95% CI "
  f"{m2(BT['d_qwk'][0])} to {m2(BT['d_qwk'][1])}, each difference stated as the two-stage value "
  f"minus the direct value), and the ordinal variant with category flags attained the highest "
  f"FVL-sensitive QWK of any method ({f2(D4['qwk_s'])}). The intermediate FVL step therefore "
  f"conferred no advantage within the FVL-sensitive subgroup, where it cost accuracy. Over the "
  f"whole test set, by contrast, two-stage recovery was more accurate than every direct variant "
  f"(accuracy {f2(TS['acc'])} vs {f2(D3['acc'])}; QWK {f2(TS['qwk'])} vs {f2(D3['qwk'])} against "
  f"the strongest direct variant, no direct variant exceeding an overall accuracy of "
  f"{f2(max(r['acc'] for r in DIRECT))} or an overall QWK of {f2(max(r['qwk'] for r in DIRECT))}), "
  f"and the difference arose entirely outside the FVL-sensitive subgroup: among the "
  f"{c(TS['n_nonsens'])} products that zero substitution already grades correctly, the two-stage "
  f"pipeline recovered the grade for {p1(TS['acc_ns'])}%, against {p1(D3['acc_ns'])}% for the "
  f"strongest direct variant. For the {c(S3['n'])} of those products whose attainable band is a "
  f"single grade, the official algorithm fixes the grade from the nutrient panel alone, so the "
  f"two-stage design returns it by construction, while the other {c(S2['n'])} remain exposed to an "
  f"overestimate (Table 4); whereas a direct learner must reproduce the scoring arithmetic from "
  f"{c(N_TR)} training products and errs on products that require no prediction at all. Given "
  f"that the grade is monotone in the FVL value, the two-stage design returned no grade outside "
  f"the attainable interval (0 of {c(N_TE)} products), whereas the direct variants returned "
  f"algorithmically unattainable grades for {p1(min(inadm))}% to {p1(max(inadm))}% of test "
  f"products. Under France-to-non-French transport, the same pattern was wider (overall accuracy "
  f"{f2(TP[0]['acc'])} vs {f2(max(r['acc'] for r in TP[1:]))}; unattainable grades 0 vs "
  f"{p1(min(inadm_t))}% to {p1(max(inadm_t))}%), and the FVL-sensitive subgroup again ran the "
  f"other way, the strongest direct variant there exceeding the two-stage model (accuracy "
  f"{f2(TP[0]['acc_s'])} for the two-stage model vs {f2(best_t['acc_s'])}; QWK "
  f"{f2(TP[0]['qwk_s'])} vs {f2(best_t['qwk_s'])}). When the fiber value was additionally "
  f"withheld at test time, the gap within the FVL-sensitive subgroup widened (accuracy "
  f"{f2(best_nf['acc_s'])} for the strongest direct variant vs {f2(NF[0]['acc_s'])} for the "
  f"two-stage model; QWK {f2(best_nf['qwk_s'])} vs {f2(NF[0]['qwk_s'])}), indicating that the "
  f"overall two-stage advantage is contingent on a complete nutrient panel.")
E("Table 5. Direct Nutri-Score grade prediction compared", "(n=3112; FVL-sensitive subgroup n=534)",
  f"(n={N_TE}; FVL-sensitive subgroup n={N_S})")
names5 = ["Two-stage: FVL estimate, then official algorithm", "Direct multiclass classifier",
          "Direct ordinal model", "Direct multiclass classifier with category flags",
          "Direct ordinal model with category flags"]
GRIDS.append((1, 5, [[None] * 6] + [[nm, f2(r["acc"]), f2(r["qwk"]), f2(r["acc_s"]),
                                     f2(r["qwk_s"]), p1(r["inadm"])] for nm, r in zip(names5, P)]))

# ---- 3.5 transport ------------------------------------------------------------------
mk = lambda i: f"{MK[i]['name'] if 'name' in MK[i] else MK[i].get('market')}"
E("In a France-to-non-French transportability test", None,
  f"In a France-to-non-French transportability test, with {N_FR} training and {N_NF} test "
  f"products, model performance within the FVL-sensitive subgroup remained higher than the "
  f"strongest baseline (accuracy {f2(TF['acc'])}, 95% CI {f2(TF['acc_lo'])}-{f2(TF['acc_hi'])}, vs "
  f"{f2(TC['acc'])}, 95% CI {f2(TC['acc_lo'])}-{f2(TC['acc_hi'])}; QWK {f2(TF['qwk'])} vs "
  f"{f2(TC['qwk'])}), and the margin was not attenuated relative to the random split, although "
  f"the absolute accuracy of both methods was lower (Figure 6). The two intervals do not overlap, "
  f"and the bootstrap difference between the two methods on the same resampled products excludes "
  f"the null for both accuracy ({sg2(TD['acc'])}, 95% CI {f2(TD['acc_lo'])} to "
  f"{f2(TD['acc_hi'])}) and QWK ({sg2(TD['qwk'])}, 95% CI {f2(TD['qwk_lo'])} to "
  f"{f2(TD['qwk_hi'])}). The lower absolute accuracy indicates that part of the random-split "
  f"performance reflected within-distribution similarity, while the advantage over the baseline "
  f"persisted across the geographic shift. As French products dominate the declared-FVL set, the "
  f"non-French test partition, led by Spain at {f1(MK[0]['pct'])}% and Belgium at "
  f"{f1(MK[1]['pct'])}%, constitutes a meaningful change in the product mix and provides a "
  f"conservative, if preliminary, indication that the ingredient-text signal generalizes beyond "
  f"the training market.")
E("Precision is reported as a product-level bootstrap of the evaluation partition",
  "the 528 FVL-sensitive products the evaluation partition contains rather than by its 4,034 "
  "products in total.",
  f"the {N_SNF} FVL-sensitive products the evaluation partition contains rather than by its "
  f"{c(N_NF)} products in total.")
mkt = ", ".join(f"{m['name'] if 'name' in m else m['market']} ({f1(m['pct'])}%)" for m in MK[:5])
E("Figure 6. Grade-recovery accuracy in the FVL-sensitive subgroup", None, None)  # placeholder
EDITS.pop()
E("Figure 6. Grade-recovery accuracy in the FVL-sensitive subgroup", "n = 534 for the random split",
  f"n = {N_S} for the random split")
E("Figure 6. Grade-recovery accuracy in the FVL-sensitive subgroup", "and n = 528 for the transport",
  f"and n = {N_SNF} for the transport")
E("Figure 6. Grade-recovery accuracy in the FVL-sensitive subgroup",
  "it contains 4,034 products from 48 markets, led by Spain (60.8%), Belgium (13.6%), Germany "
  "(7.5%), Italy (3.9%), Austria (3.5%).",
  f"it contains {c(N_NF)} products from {len(MK)} markets, led by {mkt}.")

# ---- 3.6 FDC ------------------------------------------------------------------------
FDC = "FDC Branded Foods yielded 1,893,248 records"
E(FDC, "The model-estimated value changed the grade for 7.14% of records (107,262 of 1,502,136), "
       "all of which were improvements, and 0.61% of all records moved by two grades or more;",
  f"The model-estimated value changed the grade for {f2(GM['changed_pct'])}% of records "
  f"({c(GM['changed_n'])} of {c(US['fdc_n'])}), and "
  f"{f2(GM['two_or_more_pct'])}% of all records moved by two grades or more;")
E(FDC, "An estimated FVL value of 40% or more arose for 19.4% of records, and within that band the "
       "grade changed for 36.8%.",
  f"An estimated FVL value of 40% or more arose for {f1(GM['hi_fvl_pct'])}% of records, and within "
  f"that band the grade changed for {f1(GM['changed_within_hi_pct'])}%.")
E(FDC, "changed the grade for 6.80%", f"changed the grade for {f2(KW['changed_pct'])}%")
E(FDC, "gave 7.04%, so the finding does not depend on the category treatment.",
  f"gave {f2(MM['changed_pct'])}%.")
E(FDC, "1.31% of FDC records matched no term", f"{f2(TT['zero_match_pct'])}% of FDC records matched no term")
E(FDC, "the median number of matched terms was 20.", f"the median number of matched terms was {TT['median_terms']}.")

# ---- 3.7 reference grade ------------------------------------------------------------
ALL, BEV, FAT, GEN, CHE, RED, WAT = (CBC["ALL"], CBC["Beverages"],
                                     CBC["Fats, oils, nuts and seeds"], CBC["General foods"],
                                     CBC["Cheese"], CBC["Red-meat products"], CBC["Water"])
E("The declared-FVL development set, on which the model was trained and evaluated", None,
  f"The declared-FVL development set, on which the model was trained and evaluated, agrees less "
  f"closely with the published grade than the snapshot as a whole, for a reason specific to how it "
  f"was built: agreement was {f1(ALL['exact_pct'])}% exact and {f1(ALL['within1_pct'])}% within one "
  f"grade, with {c(ALL['discordant_n'])} discordant products of {c(ALL['n'])}, and every "
  f"discordance arose from the FVL input rather than from category routing. The operator's 2023 "
  f"computation reads only the fruits-vegetables-legumes field, which held an entered value for "
  f"{n_leg_entered} of these products, and for {c(n_leg_est)} of the rest it scored its own "
  f"ingredient-based estimate (Section 2.2), so the published grade of this set is, in effect, the grade of the operator's "
  f"estimate, whereas the reference grade used here is the grade of the declared value. A "
  f"discordance therefore marks a product whose declared value and operator estimate fall on "
  f"opposite sides of a grade threshold, and the published grade cannot serve as an independent "
  f"check of the declared value. Agreement was {f1(BEV['exact_pct'])}% for beverages and "
  f"{f1(FAT['exact_pct'])}% for fats, oils, nuts and seeds, the classes in which the FVL value "
  f"most often moves the grade, compared with {f1(GEN['exact_pct'])}% for general foods, "
  f"{f1(CHE['exact_pct'])}% for cheese, and {f1(RED['exact_pct'])}% for red-meat products and "
  f"water (Table 6).")
bB, bG, bF = BYC["Beverages"], BYC["General foods"], BYC["Fats, oils, nuts and seeds"]
E("The expectation that the FVL value matters more for beverages", None,
  f"The expectation that the FVL value matters more for beverages was confirmed and quantified: "
  f"the product fell in the FVL-sensitive subgroup, as defined in Table 4, for "
  f"{f1(BEV['fvl_sensitive_pct'])}% of declared-FVL beverages against "
  f"{f1(GEN['fvl_sensitive_pct'])}% of general foods and {f1(FAT['fvl_sensitive_pct'])}% of fats, "
  f"oils, nuts and seeds, for {f1(CHE['fvl_sensitive_pct'])}% of cheese, and for no red-meat or "
  f"water product, as the beverage sub-table scores the FVL value on its own scale. Grade recovery "
  f"in beverages was nonetheless at least as accurate as elsewhere, with an FVL-sensitive accuracy "
  f"of {f2(bB['acc_sens_full'])} (n={bB['n_sens']}) against {f2(bG['acc_sens_full'])} "
  f"(n={bG['n_sens']}) for general foods and {f2(bF['acc_sens_full'])} (n={bF['n_sens']}) for "
  f"fats, oils, nuts and seeds, while the category-mean baseline reached only "
  f"{f2(bB['acc_sens_cat'])} in beverages.")
cc, dsc = BC[1], BC[2]
E("The residual reference-grade error does not account for the reported performance", None,
  f"The discordance between the reference grade and the published grade does not inflate the "
  f"reported performance; it lowers it. Restricting the held-out test set to the {c(cc['n'])} of "
  f"{c(N_TE)} products whose reference grade matches the published grade raised the overall "
  f"accuracy from {f2(BC[0]['acc_full'])} to {f2(cc['acc_full'])} and the FVL-sensitive accuracy "
  f"from {f3(BOOT_RA['acc_all'])} to {f3(BOOT_RA['acc_conc'])}, a difference of "
  f"{sg3(BOOT_RA['diff'])} (95% CI {sg3(BOOT_RA['diff_ci'][0])} to {sg3(BOOT_RA['diff_ci'][1])}). "
  f"The {dsc['n']} discordant test products, whose declared value and operator estimate fall on "
  f"opposite sides of a grade threshold, are the harder ones, with an FVL-sensitive accuracy of "
  f"{f3(dsc['acc_sens_full'])} (n={dsc['n_sens']}), and restricting the beverage subgroup to a "
  f"concordant reference raised its FVL-sensitive accuracy from {f2(bB['acc_sens_full'])} to "
  f"{f2(BEVC['acc_sens_full'])}. The reported accuracy of {f2(BC[0]['acc_full'])} should therefore "
  f"be read as accuracy against the grade of the declared value, which differs from the grade the "
  f"operator published for {p1(dsc['n'] / N_TE)}% of the evaluated products, with every such "
  f"difference arising from the FVL input rather than from category routing.")
E("Agreement is exact-match agreement between the recomputed reference grade",
  "development-set agreement covers the declared-FVL products used for model fitting and evaluation.",
  "development-set agreement covers the declared-FVL products used for model fitting and "
  "evaluation, for which the operator's published grade was computed from its own "
  "ingredient-based FVL estimate rather than from the declared value (Section 2.2).")
snap = {  # snapshot-wide columns are unchanged
    "General foods": ("97.6 (1,029,268)", "98.5 (47,219)"),
    "Beverages": ("92.9 (118,552)", "99.3 (11,171)"),
    "Fats, oils, nuts and seeds": ("84.8 (79,011)", "99.1 (2,614)"),
    "Cheese": ("98.2 (69,347)", "91.3 (46)"),
    "Red-meat products": ("98.6 (15,887)", "100.0 (10)"),
    "Water": ("100.0 (3,173)", "Not applicable"),
    "All classes": ("96.5 (1,315,238)", "98.6 (61,060)")}
g6 = [[None] * 6]
for k in snap:
    r = CBC["ALL" if k == "All classes" else k]
    acc = (f2(BC[0]["acc_sens_full"]) if k == "All classes"
           else (f2(BYC[k]["acc_sens_full"]) if BYC[k]["n_sens"] else "Not applicable"))
    g6.append([k, snap[k][0], snap[k][1], f"{f1(r['exact_pct'])} ({c(r['n'])})",
               f1(r["fvl_sensitive_pct"]), acc])
GRIDS.append((1, 6, g6))

# ---- 3.8 missingness ---------------------------------------------------------------
E("The primary analysis withheld the FVL value from an otherwise complete nutrient panel",
  "withheld at least one nutrient from 1,129 of 3,112 products.",
  f"withheld at least one nutrient from {c(n_masked)} of {c(N_TE)} products.")
dr = MB["drop_from_fvl_only_to_realistic"]; ag = MB["augmentation_gain"]
dm = MB["direct_minus_two_stage_augmented"]
E("Under that degradation, every method lost accuracy", None,
  f"Under that degradation, every method lost accuracy (Table 7). Two-stage recovery fell from an "
  f"overall accuracy of {f2(REF[0]['acc'])} with the FVL value alone withheld to "
  f"{f2(REAL[2]['acc'])}, a drop of {f2(-dr['point'])} (95% CI {f2(-dr['ci'][1])} to "
  f"{f2(-dr['ci'][0])}), while quadratic weighted kappa fell from {f2(REF[0]['qwk'])} to "
  f"{f2(REAL[2]['qwk'])} and the share of products misgraded by more than one grade rose from "
  f"{p1(REF[0]['off1'])}% to {p1(REAL[2]['off1'])}%. Fitting the FVL model with missingness "
  f"augmentation did little to repair this: overall accuracy moved only from "
  f"{f3(REAL[2]['acc'])} to {f3(REAL[3]['acc'])} ({sg3(ag['point'])}, 95% CI "
  f"{sg3(ag['ci'][0])} to {sg3(ag['ci'][1])}), since the loss originates downstream of the "
  f"estimator, in an official algorithm that has fewer inputs to score rather than in a worse "
  f"FVL estimate.")
E("Augmentation helped the direct classifier, where the degraded inputs are actually used", None,
  f"Augmentation helped the direct classifier, where the degraded inputs are actually used: its "
  f"overall accuracy rose from {f2(REAL[4]['acc'])} to {f2(REAL[5]['acc'])}, and its quadratic "
  f"weighted kappa from {f2(REAL[4]['qwk'])} to {f2(REAL[5]['qwk'])}. Against the augmented "
  f"two-stage model the augmented classifier was indistinguishable on exact agreement "
  f"({sg3(dm['point'])}, 95% CI {sg3(dm['ci'][0])} to {sg3(dm['ci'][1])}) but markedly better on "
  f"the ordinal error that matters for a graded label, with a kappa of {f2(REAL[5]['qwk'])} "
  f"against {f2(REAL[3]['qwk'])} and {p1(REAL[5]['off1'])}% of products misgraded by more than one "
  f"grade against {p1(REAL[3]['off1'])}%. The advantage of the direct classifier seen when fiber "
  f"alone was withheld therefore holds under the database's own missingness pattern, and holds "
  f"more strongly on distance from the reference grade than on exact agreement.")
s0, s1, s2, s3, s6 = STR["0"], STR["1"], STR["2"], STR["3 to 5"], STR["all six"]
E("Stratifying by the number of withheld nutrients locates the loss", None,
  f"Stratifying by the number of withheld nutrients locates the loss and reveals a crossover. With "
  f"no nutrient withheld, the primary result was reproduced, the two-stage model retaining an "
  f"accuracy of {f2(s0[2]['acc'])} against {f2(s0[5]['acc'])} for the augmented classifier; with "
  f"one nutrient withheld, the ordering already reversed ({f2(s1[2]['acc'])} against "
  f"{f2(s1[5]['acc'])}), and the gap widened as more nutrients were withheld: "
  f"{f2(s2[2]['acc'])} against {f2(s2[5]['acc'])} with two withheld, {f2(s3[2]['acc'])} against "
  f"{f2(s3[5]['acc'])} with three to five, and {f2(s6[2]['acc'])} against {f2(s6[5]['acc'])} when "
  f"no nutrient at all is reported. The last stratum is instructive: with every nutrient absent, "
  f"the official algorithm scores an all-zero panel, placing every product in the most favorable "
  f"grade band regardless of the FVL value, so zero substitution, category-mean substitution, and "
  f"both two-stage variants returned identical grades and the same accuracy of "
  f"{f2(s6[0]['acc'])}. The direct classifier avoids that collapse only because the ingredient "
  f"text and the category feature remain available to it when the arithmetic has no inputs left. "
  f"Across the whole test set, the deterministic arms degraded the most, with zero-FVL "
  f"substitution reaching {f2(REAL[0]['acc'])} and category-mean substitution "
  f"{f2(REAL[1]['acc'])}.")
E("These results bound the claims made elsewhere in this report",
  "the two-stage design loses its advantage over direct classification once two or more nutrients "
  "are absent,",
  "the two-stage design loses its advantage over direct classification once any nutrient is absent,")
E("Table 7. Grade recovery on the held-out test set after additionally withholding",
  "(n=3,112; FVL-sensitive subgroup n=534)", f"(n={c(N_TE)}; FVL-sensitive subgroup n={N_S})")
row7 = lambda nm, r: [nm, f2(r["acc"]), f2(r["qwk"]), p1(r["off1"]), f2(r["acc_sens"]),
                      f2(r["qwk_sens"])]
GRIDS.append((1, 7, [[None] * 6,
                     row7("Two-stage, FVL value alone withheld", REF[0]),
                     row7("Zero FVL on the degraded panel", REAL[0]),
                     row7("Category-mean FVL on the degraded panel", REAL[1]),
                     row7("Two-stage, trained on complete panels", REAL[2]),
                     row7("Two-stage, trained with missingness augmentation", REAL[3]),
                     row7("Direct classifier, trained on complete panels", REAL[4]),
                     row7("Direct classifier, trained with missingness augmentation", REAL[5])]))

# ---- 3.9 category feature ----------------------------------------------------------
fa0, fa1, fa2 = (FT["A0 as published"], FT["A1 leave-one-out"],
                 FT["A2 leave-one-out with shrinkage"])
E("A category-mean FVL feature was part of an earlier specification", None,
  f"A category-mean FVL feature was part of an earlier specification of the estimator, where it "
  f"carried the largest attribution of any single predictor. Its construction gives a training "
  f"product partial access to its own target. The training partition held {c(DI['train_n'])} "
  f"products spread over {c(DI['n_leaf_categories_training'])} distinct leaf categories, so the "
  f"categories are small: {c(DI['singleton_training_rows'])} training products "
  f"({f1(DI['singleton_training_pct'])}%) were the only member of the leaf category, and for each "
  f"of those the feature equals the declared value the model is asked to predict. Averaged over "
  f"all training products, a product's own value carried a weight of "
  f"{f3(DI['mean_self_weight'])} in its category mean, with a median of "
  f"{f3(DI['median_self_weight'])}. A held-out product contributes nothing to the mean it "
  f"receives, so the feature is systematically more informative in training than in evaluation: "
  f"its correlation with the declared value was {f3(fa0['train'])} in the training partition "
  f"against {f3(fa0['test'])} in the held-out partition. The same gap would separate training from "
  f"deployment.")
E("The granularity of the leaf categories also leaves part of the evaluation population", None,
  f"The granularity of the leaf categories also leaves part of the evaluation population without a "
  f"category value. Of the {c(DI['test_n'])} held-out products, {DI['test_unseen_category']} "
  f"({f1(DI['test_unseen_pct'])}%) fell into a leaf category that does not occur in the training "
  f"partition and therefore received the training global mean of "
  f"{f1(DI['training_global_mean'])} rather than a category value, and another "
  f"{DI['test_singleton_category']} ({f1(DI['test_singleton_pct'])}%) fell into a category "
  f"represented by a single training product. The feature is thus precise for the common "
  f"categories and absent or noisy across the long tail, which is the condition that would prevail "
  f"on an independently curated database.")
d1, d2, d3 = (DL["A1 leave-one-out"], DL["A2 leave-one-out with shrinkage"],
              DL["A3 no category feature"])
td = TR["delta_A1_minus_A0_fvl_sensitive"]
E("Three leakage-free constructions were fitted on the identical partition", None,
  f"Three leakage-free constructions were fitted on the identical partition, seed, and remaining "
  f"predictors (Table 8). Removing the training product's own value from its category mean closed "
  f"the training-to-held-out correlation gap from {sg3(fa0['gap'])} to {sg3(fa1['gap'])} and did "
  f"not lower held-out performance: accuracy in the FVL-sensitive subgroup moved from "
  f"{f3(A0['acc_fvl_sensitive'])} to {f3(A1['acc_fvl_sensitive'])} (paired difference "
  f"{sg3(d1['fvl_sensitive']['delta'])}, 95% CI {m3(d1['fvl_sensitive']['lo'])} to "
  f"{m3(d1['fvl_sensitive']['hi'])}) and overall accuracy from {f3(A0['acc_all'])} to "
  f"{f3(A1['acc_all'])} ({sg3(d1['all']['delta'])}, 95% CI {m3(d1['all']['lo'])} to "
  f"{m3(d1['all']['hi'])}). Shrinkage toward the global mean raised FVL-sensitive accuracy "
  f"further, to {f3(A2['acc_fvl_sensitive'])} ({sg3(d2['fvl_sensitive']['delta'])}, 95% CI "
  f"{m3(d2['fvl_sensitive']['lo'])} to {m3(d2['fvl_sensitive']['hi'])}). Under the "
  f"France-to-non-French transport, the leave-one-out construction reached "
  f"{f3(TR['A1 leave-one-out']['acc_fvl_sensitive'])} against "
  f"{f3(TR['A0 as published']['acc_fvl_sensitive'])}, a paired difference of "
  f"{sg3(td['delta'])} (95% CI {m3(td['lo'])} to {m3(td['hi'])}), which includes the null. The "
  f"in-training contamination therefore does not inflate the reported held-out results, as the "
  f"held-out feature values were never contaminated.")
E("Removing the feature altogether did not degrade the estimator", None,
  f"Removing the feature altogether did not degrade the estimator; it improved it, as in the "
  f"specification reported everywhere else in this report. Accuracy in the FVL-sensitive subgroup "
  f"rose from {f3(A0['acc_fvl_sensitive'])} to {f3(A3['acc_fvl_sensitive'])} "
  f"({sg3(d3['fvl_sensitive']['delta'])}, 95% CI {m3(d3['fvl_sensitive']['lo'])} to "
  f"{m3(d3['fvl_sensitive']['hi'])}), overall accuracy from {f3(A0['acc_all'])} to "
  f"{f3(A3['acc_all'])} ({sg3(d3['all']['delta'])}, 95% CI {m3(d3['all']['lo'])} to "
  f"{m3(d3['all']['hi'])}), and the FVL mean absolute error fell from {f1(A0['fvl_mae'])} to "
  f"{f1(A3['fvl_mae'])}. The feature nonetheless remained the highest-attribution single "
  f"predictor under every construction, accounting for "
  f"{f1(ATT['A0 as published']['gain_share_pct'])}% of total split gain as published and "
  f"{f1(ATT['A1 leave-one-out']['gain_share_pct'])}% under the leave-one-out construction. "
  f"Attribution and usefulness are therefore not the same quantity here: the category mean is a "
  f"compact restatement of information the ingredient text already carries, and supplying it "
  f"concentrates attribution without adding predictive value.")
E("Two conclusions follow. The feature did not inflate the earlier held-out results",
  "since every leakage-free alternative reproduces the earlier values within the bootstrap "
  "interval, so the comparison with the deterministic baselines never rested on the leak.",
  "since no leakage-free alternative performed worse than the published construction, so the "
  "comparison with the deterministic baselines never rested on the leak.")
E("Table 8. Held-out performance of four constructions", "(n=3112)", f"(n={N_TE})")
row8 = lambda nm, a, ft: [nm, f"{a['fvl_mae']:.2f}", f3(a["acc_all"]), f3(a["acc_fvl_sensitive"]),
                          f3(a["acc_fvl_dependent"]),
                          f"{f3(ft['train'])} / {f3(ft['test'])}" if ft else "Not applicable"]
GRIDS.append((1, 8, [[None] * 6,
                     row8("As published: training category mean including the product's own value", A0, fa0),
                     row8("Leave-one-out: the product's own value removed from its category mean", A1, fa1),
                     row8("Leave-one-out shrunk toward the training global mean", A2, fa2),
                     row8("Category feature removed", A3, None)]))

# ---- Discussion and conclusions ---------------------------------------------------
PF = "The present study established a reproducible, leakage-aware framework"
E(PF, "and the advantage persisted, although attenuated, under geographic transport.",
  "and the advantage persisted under geographic transport.")
E(PF, "showed that the intermediate step is not what produces the subgroup advantage, as a direct "
      "classifier matched the two-stage model within the FVL-sensitive subgroup;",
  "showed that the intermediate step is not what produces the subgroup advantage, as a direct "
  "classifier was more accurate than the two-stage model within the FVL-sensitive subgroup;")
E(PF, "once two or more nutrients were absent,", "once any nutrient was absent,")
LIT = "Prior ML work on packaged-food labels has predicted the degree of processing"
E(LIT, "The circularity that this design avoids is not hypothetical.",
  f"The circularity that this design avoids is not hypothetical, and in the present database it "
  f"arises at the level of a single field: the nutriment that the 2023 computation reads holds the "
  f"operator's ingredient-based estimate for {c(n_leg_est)} of the {c(N_MS)} products whose FVL "
  f"value was entered, so selecting products by provenance tag but reading that field would have "
  f"trained the model on the operator's heuristic.")
E("The present results can also be set against studies that have computed the Nutri-Score",
  "a classifier of that kind matched the input-recovery design where the FVL value is decisive,",
  "a classifier of that kind was more accurate than the input-recovery design where the FVL value "
  "is decisive,")
E("A label-only grade-estimation method is most useful where the FVL value is unavailable",
  "where two or more nutrients are also absent,", "where any nutrient is also absent,")
SL = "Strengths include a validated, automatable reference grade"
E(SL, "Within the declared-FVL set actually used for fitting and evaluation, the two agree for 99.5% "
      "of products; no discordance arises from category routing, and restricting the held-out test "
      "set to products with a concordant reference leaves the reported metrics unchanged;",
  f"Within the declared-FVL set actually used for fitting and evaluation, the two agree for "
  f"{f1(ALL['exact_pct'])}% of products, because the operator graded these products from its own "
  f"ingredient-based FVL estimate rather than the declared value; no discordance arises from "
  f"category routing, and restricting the held-out test set to products with a concordant "
  f"reference raises rather than lowers the reported metrics;")
E(SL, "overall accuracy fell from 0.94 to 0.80,",
  f"overall accuracy fell from {f2(REF[0]['acc'])} to {f2(REAL[2]['acc'])},")
E(SL, "Within the FVL-sensitive subgroup, the intermediate FVL step offered no measurable advantage "
      "over a direct classifier, and the two-stage advantage reported here depends on a complete "
      "nutrient panel: when the fiber value was additionally withheld, a direct classifier "
      "recovered the grade more accurately than the two-stage model within that subgroup.",
  f"Within the FVL-sensitive subgroup, the intermediate FVL step was less accurate than a direct "
  f"classifier (difference {sg2(TS['acc_s'] - D3['acc_s'])}, 95% CI {m2(BT['d_acc'][0])} to "
  f"{m2(BT['d_acc'][1])}), and the two-stage advantage over the whole test set depends on a "
  f"complete nutrient panel: when the fiber value was additionally withheld, the direct "
  f"classifier's lead within that subgroup widened from {f2(D3['acc_s'] - TS['acc_s'])} to "
  f"{f2(best_nf['acc_s'] - NF[0]['acc_s'])}.")
E("Several caveats specific to the data and the target grade",
  "where the advantage over the strongest baseline is +0.060 (95% CI 0.045 to 0.076) rather than "
  "+0.184.",
  f"where the advantage over the strongest baseline is {sg3(dc['delta'])} (95% CI {f3(dc['lo'])} "
  f"to {f3(dc['hi'])}) rather than {sg3(RD['acc'])}.")
E("A transparent, provenance-aware grade-estimation model showed feasibility",
  "even though a direct classifier matched it where the FVL value is decisive.",
  "even though a direct classifier was more accurate where the FVL value is decisive.")


# ---- operator's own estimate as a comparator ------------------------------------
oa, osn, odp, oal = OP["agreement_modeling_sample"], OP["fvl_sensitive"], OP["fvl_dependent"], OP["all"]
E("A gradient-boosted decision-tree regressor (LightGBM) predicted the FVL value",
  "linearly mapped to an FVL value fitted on the training data. ",
  f"linearly mapped to an FVL value fitted on the training data. The operator's own "
  f"ingredient-based estimate, recorded beside the declared value for "
  f"{c(OP['operator_estimate_available'])} of the {c(N_MS)} products "
  f"({f1(OP['operator_estimate_available_pct'])}%), was evaluated as a further comparator through "
  f"the same scorer, with zero substituted where the operator recorded none. The estimate is "
  f"produced from the parsed ingredient list by the recipe estimator of the operator's "
  f"open-source server software, which runs on every product as it is updated, and it was used as "
  f"stored in the snapshot rather than re-executed; it is stored for {c(_cov['with_estimate'])} "
  f"of the {c(_cov['n'])} products that carry a declared value ({f1(_cov['pct'])}%), which bound "
  f"any paired comparison, and is absent by design where a legumes value was entered. Its "
  f"agreement with the declared value was assessed on every one of those products, with "
  f"Bland-Altman limits of agreement. The reported estimator was taken as superior to that "
  f"estimator if the paired difference in FVL-sensitive accuracy had a 95% confidence interval "
  f"lying above zero, and a difference of {f2(OPC['margin'])}, one FVL-sensitive product in "
  f"twenty, was taken as the smallest of practical relevance; the two were compared product by "
  f"product (discordant pairs, exact McNemar test) on the held-out test set and on the "
  f"out-of-fold predictions for every product of the modeling sample under product-level and "
  f"brand-grouped {OPC['folds']}-fold cross-validation, with the difference detectable at 80% "
  f"power reported alongside. ")
NEWP2 = [(1, "differences among methods were concentrated in the products whose grade",
  f"The operator's own ingredient-based estimate, computed by the operator from the same "
  f"ingredient statement, was the most demanding comparator; across the modeling sample it gave "
  f"the same grade as the declared value for {f1(oa['grade_agreement_pct'])}% of products "
  f"(Section 3.2). On the held-out test set, the reported estimator was closer "
  f"to the declared value (FVL MAE {f1(oal['fvl_mae_model'])} against "
  f"{f1(oal['fvl_mae_operator'])}) and recovered the grade more often, by {sg3(oal['delta'])} "
  f"overall (95% CI {sg3(oal['delta_ci'][0])} to {sg3(oal['delta_ci'][1])}) and by "
  f"{sg3(odp['delta'])} across the FVL-dependent population (95% CI {sg3(odp['delta_ci'][0])} to "
  f"{sg3(odp['delta_ci'][1])}); within the FVL-sensitive subgroup the difference, "
  f"{f3(osn['acc_model'])} against {f3(osn['acc_operator'])} ({sg3(osn['delta'])}, 95% CI "
  f"{sg3(osn['delta_ci'][0])} to {sg3(osn['delta_ci'][1])}), did not exclude the null. A model "
  f"trained on declared values therefore improves on the operator's heuristic by a small margin, "
  f"measurable across the FVL-dependent population but not within the smaller FVL-sensitive "
  f"subgroup alone, and under a random product split only: as shown next, that margin did not "
  f"survive holding out products of the same brand together.")]
E("Several caveats specific to the data and the target grade",
  "the operator's own ingredient-based estimator is a stronger comparator, and the planned direct "
  "comparison against that estimator, on the products that carry both a declared and an estimated "
  "value, will be the more demanding test of incremental value.",
  "the operator's own ingredient-based estimator is the stronger comparator, and against it the "
  "advantage of the reported estimator was small and, within the FVL-sensitive subgroup, did not "
  "exclude the null.")
E("The preliminary evidence supports a defined program of further work",
  "; an explicit comparison against the operator's own ingredient-based FVL estimator; and",
  "; and")

# ---- Methods: extraction logic (Reviewer 1, comment 2) ---------------------------
NEWP = [(1, "The provenance of the FVL value is central",
  f"The extraction followed the operator's own computation field by field (Table S4). The "
  f"snapshot stores each nutriment as a named entry with a value per 100 g, and the FVL value can "
  f"sit under two names: fruits-vegetables-nuts, the field read by the operator's 2021 "
  f"computation, and fruits-vegetables-legumes, the field read by the 2023 computation. When the "
  f"2023 computation finds no value entered under fruits-vegetables-legumes, it estimates one from "
  f"the ingredient list, writes the estimate under that same name, and tags the product "
  f"en:nutrition-fruits-vegetables-legumes-estimate-from-ingredients; it tags the product "
  f"en:nutrition-fruits-vegetables-legumes only when it scored an entered value. The 2021 "
  f"computation tags en:nutrition-fruits-vegetables-nuts when it scored the entered "
  f"fruits-vegetables-nuts value, a field the operator does not overwrite with an estimate. A "
  f"product was therefore taken as declared if it carried either entered-value tag, and its "
  f"declared value was read from fruits-vegetables-legumes when it carried "
  f"en:nutrition-fruits-vegetables-legumes (n={c(n_leg_entered)} in the modeling sample) and from "
  f"fruits-vegetables-nuts otherwise (n={c(n_nuts_read)}). Reading fruits-vegetables-legumes "
  f"whenever it is populated would instead return the operator's estimate for {c(n_leg_est)} of "
  f"the {c(N_MS)} products, which is the leakage the provenance restriction exists to prevent. The "
  f"source of the entered value was read from three further fields: owner, which names the "
  f"manufacturer account that manages the record; owner_fields, which lists every field whose "
  f"current value was imported from that account, with the time of import; and "
  f"data_sources_tags, which records the import channel, such as the producer platform or a GS1 "
  f"data pool. No field links the FVL value to a package image or to a manufacturer document, so "
  f"the link to packaging could be examined only indirectly, through the percentages printed in "
  f"the ingredient statement."),
] + NEWP2
E("Supplementary Materials: The following supporting information can be downloaded",
  "Table S3: Analysis and build scripts.",
  "Table S3: Analysis and build scripts; Table S4: Database fields, provenance tags, and selection "
  "rule used to identify and extract the declared FVL value.")

# ---- figure 3-6 image paths (regenerated by the local rerun) -----------------------
if __name__ == "__main__":
    for e in EDITS:
        print(e[1][:50], "|", (e[2] or "<whole>")[:40])
    print(len(EDITS), "edits;", len(GRIDS), "tables")

# ---- audits that read the snapshot metadata (declared_fvl_audit, transport_partition) --
DA, TPA = J("declared_fvl_audit.json"), J("transport_partition.json")
FRESH = DA["identification"]["n"] == N_MS and TPA["assignment"]["n_france"] == N_FR
if FRESH:
    ag, ep, inc = DA["agreement_with_operator_estimate"], DA["entry_pattern"], DA["inconsistency"]
    fl, cov, pf = DA["flag1_by_language"], DA["flag1_language_coverage"], DA["performance_by_flag"]
    smc, scr = DA["size_matched_control"], DA["screened_refit"]
    pct_ = lambda k: f1(100 * k / N_MS)
    E("The operator's own ingredient-based estimate is available alongside", None,
      f"Since a declared value is entered in the product record rather than measured, what can be "
      f"established from the data is its source and its internal consistency, not its truth. Of "
      f"the {c(N_MS)} products in the modeling sample, {c(src_c['producer'])} "
      f"({pct_(src_c['producer'])}%) carry an FVL value imported from the manufacturer through the "
      f"operator's producer platform, {c(src_c['producer record, contributor value'])} "
      f"({pct_(src_c['producer record, contributor value'])}%) carry a contributor-entered value "
      f"on a record otherwise supplied by the manufacturer, and {c(src_c['contributor'])} "
      f"({pct_(src_c['contributor'])}%) carry a value entered by a contributor on a record with no "
      f"manufacturer account; for {c(ip['value_equals_printed_percentage'])} products "
      f"({f1(ip['value_equals_printed_percentage_pct'])}%), the declared value equals a percentage "
      f"printed in the ingredient statement, consistent with transcription from the label. The "
      f"operator's own ingredient-based estimate is recorded alongside the declared value for "
      f"{c(ag['n_with_both'])} of the {c(N_MS)} products ({f1(ag['pct_with_both'])}%), and on "
      f"those the two agree only moderately: a mean absolute difference of "
      f"{f1(ag['mean_abs_diff'])} percentage points, a median of {f1(ag['median_abs_diff'])}, a "
      f"correlation of {f2(ag['pearson_r'])}, {f1(ag['within_10_pct'])}% of products within 10 "
      f"points, and {f1(ag['diff_at_least_25_pct'])}% 25 points or more apart. The declared values "
      f"are also coarse, as hand-entered values tend to be: {pct_(ep['exactly_0'])}% exactly zero, "
      f"{pct_(ep['exactly_100'])}% exactly 100, {pct_(ep['multiple_of_10'])}% a multiple of ten, "
      f"and {pct_(ep['integer'])}% a whole number. The grade computed from the declared value "
      f"matches the grade the operator published for {f1(ALL['exact_pct'])}% of the development "
      f"set (Table 6), and the shortfall has a known cause: the operator's 2023 computation scored "
      f"its own estimate rather than the declared value for {c(n_leg_est)} of these products. "
      f"Agreement with the published grade therefore confirms neither that a declared value is "
      f"correct nor that it originated with the manufacturer, and for this set it shows that the "
      f"operator's grade is largely the grade of its estimate.")
    lang_name = {"fr": "French", "es": "Spanish", "en": "English", "de": "German", "it": "Italian",
                 "pt": "Portuguese", "nl": "Dutch", "bg": "Bulgarian"}
    it_ = fl.get("it", {}); fr_ = fl["fr"]
    E("Three flags identified declared values that sit awkwardly", None,
      f"Three flags identified declared values that sit awkwardly beside the ingredient statement: "
      f"{c(inc['f1_declared_positive_text_silent'])} products declare 5 or more with no fruit, "
      f"vegetable, legume or nut term in the statement, "
      f"{c(inc['f2_declared_zero_estimate_substantial'])} declare zero where the operator's "
      f"estimate is 25 or more, and {c(inc['f3_far_from_operator_estimate'])} lie 25 points or "
      f"more from that estimate, so that {c(inc['any_flag'])} products "
      f"({f1(inc['any_flag_pct'])}%) carry at least one flag. Part of the first flag is a property "
      f"of the keyword list rather than of the declared value: the flag rate is "
      f"{f1(cov['covered_flag_rate_pct'])}% among products whose statement is in a language the "
      f"list covers and {f1(cov['uncovered_flag_rate_pct'])}% among the rest, ranging from "
      f"{f1(fr_['flag_rate_pct'])}% for French to {f1(it_.get('flag_rate_pct', float('nan')))}% "
      f"for Italian. Flagged products are nonetheless harder: within the held-out set, the model "
      f"recovered the grade for {f1(100 * pf['flagged']['acc_all'])}% of flagged products versus "
      f"{f1(100 * pf['not flagged']['acc_all'])}% of the rest.")
    better = smc["lo"] > 0
    E("Flagged records were retained, and that decision was tested", None,
      f"Flagged records were retained in the primary analysis, and the effect of that decision was "
      f"measured. Refitting on the {c(scr['n_train'])} unflagged training products and evaluating "
      f"on the {c(scr['n_eval'])} unflagged held-out products changed FVL-sensitive accuracy from "
      f"{f3(scr['acc_sensitive_unscreened_same_products'])} to "
      f"{f3(scr['acc_sensitive_screened'])}, a paired difference of {sg3(scr['delta'])} (95% CI "
      f"{sg3(scr['lo'])} to {sg3(scr['hi'])}). As screening also shrinks the training partition, a "
      f"size-matched control was fitted, drawing the same number of training products at random "
      f"from the unscreened partition and keeping the flagged ones: that control reached "
      f"{f3(smc['acc_sensitive_control'])}, so that the difference attributable to removing the "
      f"flagged records as such, rather than to the smaller training set, was "
      f"{sg3(smc['delta_screened_minus_control'])} (95% CI {sg3(smc['lo'])} to {sg3(smc['hi'])}). "
      + ("Declared values that disagree with the ingredient statement therefore act as noise for a "
         "text-based estimator. The comparison is, however, confined by construction to products "
         "whose declared value agrees with the ingredient statement, the condition under which a "
         "text-based estimator is expected to do well, and a declared value that disagrees with the "
         "statement is not necessarily wrong. The primary analysis therefore retains every record, "
         "so that the headline figures describe recovery of declared values as entered, "
         "inconsistencies included, and screening is reported as a sensitivity analysis indicating "
         "that cleaner training values would improve the estimator."
         if better else
         "Screening out the flagged records therefore did not measurably improve the estimator; "
         "those records were kept, and the flags are reported so the extent of the disagreement is "
         "visible."))
    asg, ts_, cat = TPA["assignment"], TPA["transport_strict"], TPA["category"]
    tsf, tsc, tsd = ts_["arms"]["Full model"], ts_["arms"]["Category-mean imputation"], \
        ts_["paired_full_minus_baseline"]
    E("The two partitions are disjoint by construction but not by exposure", None,
      f"The two partitions are disjoint by construction but not by exposure. Each product was "
      f"assigned by the first market recorded for it, and {f1(asg['multi_market_pct'])}% of the "
      f"modeling sample lists more than one market, so {c(asg['non_french_also_listing_france'])} "
      f"of the {c(asg['n_non_french'])} products in the evaluation partition "
      f"({f1(asg['non_french_also_listing_france_pct'])}%) are also sold in France. Restricting the "
      f"evaluation to the {c(ts_['n_eval'])} products that do not list France at all, of which "
      f"{ts_['n_sensitive']} are FVL-sensitive, left the comparison unchanged: accuracy "
      f"{f2(tsf['acc_sensitive'])} (95% CI {f2(tsf['lo'])} to {f2(tsf['hi'])}) for the full model "
      f"against {f2(tsc['acc_sensitive'])} (95% CI {f2(tsc['lo'])} to {f2(tsc['hi'])}) for the "
      f"strongest baseline, a paired difference of {sg2(tsd['delta'])} (95% CI {f2(tsd['lo'])} to "
      f"{f2(tsd['hi'])}). The transport estimate therefore does not rest on the products the "
      f"assignment rule leaves in both markets.")
    lf, lnf = TPA["language"]["france"], TPA["language"]["non_french"]
    top_nf = max(lnf, key=lambda k: lnf[k]["n"])
    E("The partitions differ along every dimension the transport is meant to stress", None,
      f"The partitions differ along every dimension the transport is meant to stress. The training "
      f"partition is French by construction, while the evaluation partition spans "
      f"{TPA['market']['n_distinct_non_french']} markets led by Spain at {f1(MK[0]['pct'])}% and "
      f"Belgium at {f1(MK[1]['pct'])}%. The language of the ingredient statement follows the "
      f"market: {f1(lf['fr']['pct'])}% of training products carry French text against "
      f"{f1(lnf['fr']['pct'])}% of evaluation products, the most common language in the "
      f"evaluation partition being {lang_name.get(top_nf, top_nf)} at {f1(lnf[top_nf]['pct'])}%, "
      f"with a population stability index of {f2(TPA['language']['psi'])}. Product categories "
      f"overlap only in part: the training partition spans {c(cat['n_leaf_france'])} distinct leaf "
      f"categories and the evaluation partition {c(cat['n_leaf_non_french'])}, of which "
      f"{c(cat['n_leaf_shared'])} are common to both, and "
      f"{f1(cat['non_french_products_in_a_france_category_pct'])}% of evaluation products fall in a "
      f"category the training partition also contains; a stability index is not quoted for "
      f"category, as the support is too sparse for one to be interpretable. The reference-grade "
      f"distribution shifts by {f2(TPA['grade']['psi'])} and the distribution of the FVL value "
      f"itself, which is the quantity the model recovers, by {f2(TPA['fvl_band']['psi'])}. The "
      f"evaluation partition is therefore a genuine change in the product mix rather than a "
      f"relabeling of the same products, which is what makes the transport result informative.")
else:
    print("[revision_edits] declared_fvl_audit / transport_partition not yet rerun: "
          "Sections 3.2 (checks) and 3.5 (partition) left unchanged")

# ---- closely related products (Reviewer 1, comment 3) ---------------------------------
RP = J("related_products_audit.json")
OV, CV, BO = RP["overlap_reported_split"], RP["cv"], RP["by_overlap"]
FM, CMI, OPE, D3K = ("Full model (two-stage)", "Category-mean imputation", "Operator estimate",
                     "Direct classifier (D3)")
dk = lambda b: f"{FM} minus {b}"
cvs = lambda k: CV[k]["fvl_sensitive"]
ci3 = lambda r, b: f"95% CI {sg3(r['delta_ci'][dk(b)][0])} to {sg3(r['delta_ci'][dk(b)][1])}"
dd = lambda r, b: f"{sg3(r['delta'][dk(b)])} ({ci3(r, b)})"
PL, RF_, BR, PK, PU = ("product-level (ungrouped)", "recipe family", "brand", "packer",
                       "brand-grouped, recipe and packer purged")
G_ = RP["groups"]
wr, wo = BO["with recipe family in training"]["fvl_sensitive"], \
    BO["without recipe family in training"]["fvl_sensitive"]
cm_deltas = [cvs(k)["delta"][dk(CMI)] for k in (RF_, BR, PK, PU)]
cm_lows = [cvs(k)["delta_ci"][dk(CMI)][0] for k in (RF_, BR, PK, PU)]
d3_all = all(cvs(k)["delta"][dk(D3K)] < 0 and CV[k]["all"]["delta"][dk(D3K)] > 0
             for k in (PL, RF_, BR, PK, PU))
ov = lambda k: f"{c(OV[k]['n'])} ({f1(OV[k]['pct'])}%)"

E("A gradient-boosted decision-tree regressor (LightGBM) predicted the FVL value",
  "thereby ensuring that no product appeared in both partitions.",
  "so that no product appeared in both partitions; closely related products could still fall "
  "on both sides, and that dependence was examined separately (Section 2.5).")
E("Missingness was treated as the substance of the task",
  "the present analysis otherwise reports estimates from a single development split as a "
  "feasibility step, and the full study will add repeated-split estimates and will power",
  "the headline estimates otherwise come from a single development split, checked by the "
  "product-level and grouped cross-validation described below, and the full study will power")
NEWP.append((1, "Missingness was treated as the substance of the task",
  f"Closely related products were examined because a product-level split does not make the "
  f"training and held-out sets independent: products that share a recipe, a brand or a packer "
  f"can fall on both sides of it. Three links were read from the pinned snapshot. Two products "
  f"were placed in the same recipe family when the ingredient statements of the two, normalized by "
  f"removing case, accents, digits, percentages and punctuation, had a cosine similarity of "
  f"{f2(RP['similarity_threshold'])} or more between word unigram-bigram TF-IDF vectors, the "
  f"families being the connected components; in the same brand when the first brand recorded "
  f"for each was the same; and in the same packer group when the two shared an establishment "
  f"(packer) code. The packaging fields record material and shape, such as a can or a glass jar, "
  f"rather than a product line, and were therefore reported but not used for grouping. For the "
  f"reported partition, the share of held-out products with a related training product was "
  f"counted for each link, and the unchanged held-out predictions were scored separately for "
  f"held-out products with and without a training product of the same recipe family. Each link "
  f"was then evaluated by grouped, grade-stratified {RP['folds']}-fold cross-validation, in which "
  f"no group is split between training and evaluation, against product-level "
  f"{RP['folds']}-fold cross-validation of the same sample as the reference, every arm being "
  f"refitted in each fold with unchanged hyperparameters. As linking products through any of "
  f"the three keys joins {c(RP['all_keys_linked_largest_component'])} of the {c(N_MS)} products "
  f"into a single component, which cannot be held out, the strictest scheme instead combined "
  f"brand-grouped folds with the removal, from each evaluation fold, of every product with a "
  f"recipe-family or packer link to its training folds. Intervals for these analyses came from "
  f"a cluster bootstrap ({c(RP['bootstrap'])} resamples) that draws whole recipe-family and "
  f"packer groups, so that near-identical products are not counted as independent evidence."))
NEWP.append((1, "was the most demanding comparator",
  f"Closely related products were common across the reported partition. Of the {c(N_TE)} "
  f"held-out products, {ov('identical ingredient statement')} had an identical ingredient "
  f"statement in the training partition and "
  f"{ov('near-identical ingredient statement (recipe family)')} a training product of the same "
  f"recipe family; {ov('same packer code')} shared a packer code with a training product, and "
  f"{ov('same brand')} shared a brand, as retailer brands each carry many products (the largest "
  f"holding {c(G_['brand']['largest'])} of the {c(N_MS)}). Within the FVL-sensitive subgroup, held-out "
  f"products with a training product of the same recipe family were recovered more accurately "
  f"({f3(wr['acc'][FM])}, n={c(wr['n'])}) than those without ({f3(wo['acc'][FM])}, "
  f"n={c(wo['n'])}), but the advantage over category-mean imputation was present in both, "
  f"{dd(wr, CMI)} and {dd(wo, CMI)}. Grouped cross-validation (Table S5) showed that the random "
  f"split overstates absolute accuracy: FVL-sensitive accuracy was {f3(cvs(PL)['acc'][FM])} "
  f"under product-level cross-validation, {f3(cvs(RF_)['acc'][FM])} with recipe families kept "
  f"together, {f3(cvs(PK)['acc'][FM])} with packer groups, {f3(cvs(BR)['acc'][FM])} with "
  f"brands, and {f3(cvs(PU)['acc'][FM])} under the strictest scheme (n={c(cvs(PU)['n'])} "
  f"FVL-sensitive products after removal of {c(CV[PU]['purged_n'])} linked products), and the "
  f"FVL MAE rose from {f1(CV[PL]['fvl_mae_full'])} to {f1(CV[BR]['fvl_mae_full'])} under brand "
  f"grouping. The advantage over the strongest deterministic baseline persisted under every "
  f"scheme, at {sg3(min(cm_deltas))} to {sg3(max(cm_deltas))} with every lower limit at "
  f"{sg3(min(cm_lows))} or above, because category-mean imputation lost accuracy alongside the "
  f"model. The margin over the operator's own estimate, which is not fitted to these data and so does "
  f"not depend on how the data are split, did not persist: present at {dd(cvs(PL), OPE)} under "
  f"product-level cross-validation, it fell to {dd(cvs(RF_), OPE)} with recipe families grouped, "
  f"{dd(cvs(BR), OPE)} with brands grouped, and {dd(cvs(PU), OPE)} under the strictest scheme. "
  + ("The direct classifier remained more accurate than the two-stage model within the "
     "FVL-sensitive subgroup, and less accurate over all products, under every scheme. "
     if d3_all else "")
  + "Part of the random-split accuracy, and the whole of the margin over the operator's "
  "estimate, therefore reflects products related to the training set, chiefly through brand, "
  "whereas the advantage over the deterministic substitutions does not."))
E("Several caveats specific to the data and the target grade",
  "is reported from a single development split rather than from repeated splits or nested "
  "resampling.",
  f"is reported from a single development split, checked by product-level and grouped "
  f"cross-validation but not by nested resampling. A product-level split also leaves closely "
  f"related products on both sides: {f1(OV['near-identical ingredient statement (recipe family)']['pct'])}% "
  f"of held-out products had a training product of the same recipe family and "
  f"{f1(OV['same brand']['pct'])}% one of the same brand, and holding out whole brands lowered "
  f"FVL-sensitive accuracy from {f3(cvs(PL)['acc'][FM])} to {f3(cvs(BR)['acc'][FM])}. The "
  f"headline accuracy therefore applies to products whose brand or recipe is already "
  f"represented in training, and the brand-grouped figure is the better guide for a brand the "
  f"model has not seen.")
E("Several caveats specific to the data and the target grade",
  "and, within the FVL-sensitive subgroup, did not exclude the null.",
  "and, within the FVL-sensitive subgroup, did not exclude the null, and it disappeared when "
  "products of the same brand were held out together.")
E("Methods: Development used Open Food Facts",
  "persisting under France-to-non-French transport.",
  "persisting under France-to-non-French transport and brand-grouped splits.")
E("Methods: Development used Open Food Facts", "it declared FVL for only 0.3%.",
  "only 0.3% carried declared FVL.")
E("Methods: Development used Open Food Facts", "across all FVL-dependent products",
  "across FVL-dependent products")
E("Methods: Development used Open Food Facts", "assessed on all label-complete",
  "assessed on label-complete")
E("Supplementary Materials: The following supporting information can be downloaded",
  "rule used to identify and extract the declared FVL value.",
  "rule used to identify and extract the declared FVL value; Table S5: Overlap of closely "
  "related products and grouped cross-validation.")

# ---- paired comparison with the operator's estimator (Reviewer 1, comment 4) -------------
AGA = OPC["fvl_agreement_all_declared"]
PH, PC, PB = (OPC["paired"][k]["fvl_sensitive"] for k in
              ("held-out test set", "product-level cross-validation", "brand-grouped cross-validation"))
pv = lambda p: "p < 0.001" if p < 0.001 else f"p = {p:.2g}"
dci4 = lambda r: f"{sg3(r['delta'])}, 95% CI {sg3(r['delta_ci'][0])} to {sg3(r['delta_ci'][1])}"
lows = [r["delta_ci"][0] for r in (PH, PC, PB)]
NEWP.append((1, "Closely related products were common across the reported partition",
  f"The comparison with the operator's estimate was also made product by product. On the "
  f"largest declared sample available, the {c(AGA['n'])} products with a declared value between "
  f"0 and 100 and a stored estimate, the estimate differed from the declared value by a mean of "
  f"{f1(AGA['mae'])} percentage points (median {f1(AGA['median_abs'])}; bias "
  f"{sg2(AGA['bias_estimate_minus_declared'])[0]}{f1(abs(AGA['bias_estimate_minus_declared']))}; "
  f"95% limits of agreement {f1(AGA['loa'][0])} to +{f1(AGA['loa'][1])}), with "
  f"{f1(AGA['within_10_pct'])}% within 10 points and {f1(AGA['at_least_25_pct'])}% 25 points or "
  f"more apart; the paired values for every product of the modeling sample are given in "
  f"Supplementary Data S1. Within the FVL-sensitive subgroup of the held-out test set "
  f"(n={c(PH['n'])}), the reported estimator alone recovered the grade for {PH['model_only']} "
  f"products and the operator's estimate alone for {PH['operator_only']} (exact McNemar "
  f"{pv(PH['mcnemar_exact_p'])}), a difference of {dci4(PH)}, whereas the smallest difference "
  f"that set could detect with 80% power was {f3(PH['mdd_80'])}. Out-of-fold predictions for all "
  f"{c(PC['n'])} FVL-sensitive products of the modeling sample lowered that detectable difference "
  f"to {f3(PC['mdd_80'])}, and gave {PC['model_only']} against {PC['operator_only']} discordant "
  f"products under product-level cross-validation ({dci4(PC)}; {pv(PC['mcnemar_exact_p'])}) and "
  f"{PB['model_only']} against {PB['operator_only']} under brand-grouped cross-validation "
  f"({dci4(PB)}; {pv(PB['mcnemar_exact_p'])}). By the criterion of Section 2.4, the model was "
  f"therefore superior to the operator's estimator only under a product-level split, and by less "
  f"than the {f2(OPC['margin'])} of practical relevance, and was not superior once brands were "
  f"held out; under every evaluation the lower confidence limit lay above "
  f"-{f2(OPC['margin'])} (lowest {sg3(min(lows))}). Within the FVL-sensitive subgroup the model was closer "
  f"to the declared value under every evaluation, with an FVL MAE of {f1(PB['mae_model'])} against "
  f"{f1(PB['mae_operator'])} even under brand grouping, but the closer value did not yield more "
  f"correct grades."))
E("Several caveats specific to the data and the target grade",
  "and it disappeared when products of the same brand were held out together.",
  f"and it disappeared when products of the same brand were held out together. A larger paired "
  f"sample is not available within the database: the operator's estimate is already stored for "
  f"{f1(_cov['pct'])}% of the {c(_cov['n'])} products that carry a declared value, and no other "
  f"database examined carries a declared value at all.")
E("Supplementary Materials: The following supporting information can be downloaded",
  "Table S5: Overlap of closely related products and grouped cross-validation.",
  "Table S5: Overlap of closely related products and grouped cross-validation; Data S1: "
  "Product-level paired values of the declared FVL value, the operator's estimate and the model "
  "prediction, with the grade each gives.")

# ---- FDC: favorable changes, not corrections; category rules (Reviewer 1, comment 5) ----
CA = J("fdc_category_audit.json")
CP = J("change_precision.json")
_cpb, _cph = CP["brand-grouped cross-validation"], CP["held-out test set"]
_cp_sentence = (
  f" In the development set, where the reference grade is known, "
  f"{f1(_cpb['corrections_pct'])}% of the grade changes the model made relative to zero "
  f"substitution under brand-grouped cross-validation were corrections and "
  f"{f1(_cpb['correct_replaced_pct'])}% replaced a correct grade with an incorrect one "
  f"({f1(_cph['corrections_pct'])}% and {f1(_cph['correct_replaced_pct'])}% on the held-out test "
  f"set), but these proportions describe the declared-FVL products of the development database "
  f"and cannot be assumed to hold on FDC.")
CD, CF_, CM_, FA = CA["development_set"], CA["fdc_all"], CA["matched_grades"], CA["flag_agreement"]
kp = lambda k: f2(FA[k]["kappa"])
E("Missingness was treated as the substance of the task",
  "as the estimator uses no category feature, nothing has to be substituted for the OFF category "
  "tags, which FDC does not carry.",
  "the estimator uses no category feature, but the grade computed from its estimate still depends "
  "on the category-specific rules of the algorithm, namely the beverage, water, cheese, fat, oil, "
  "nut and seed, and red-meat rules, and FDC carries no category in those terms.")
E("Missingness was treated as the substance of the task",
  "rather than agreement with an independent reference grade.",
  "rather than agreement with an independent reference grade, that is, disagreement with zero "
  "substitution rather than correction of it.")
E("Missingness was treated as the substance of the task",
  "Nutri-Score sub-table flags, reported as a sensitivity analysis.",
  "Nutri-Score sub-table flags, reported as a sensitivity analysis. The keyword mapping was checked "
  "against flags derived from the OFF category taxonomy on the FDC records whose barcode also "
  "occurs in the OFF snapshot, flag by flag and through the grade each treatment gives, and the "
  "dependence of the grade on the category rules was also measured in the development set by "
  "recomputing the reference grade with every product treated as a general food.")
E(FDC, "every change can only improve the grade, as the FVL value contributes positive points alone.",
  "every change is necessarily toward a more favorable grade, as the FVL value contributes positive "
  "points alone. As FDC carries no reference FVL value, these changes measure disagreement with "
  "zero substitution, not corrections of it: a change is an accuracy gain only where the estimate "
  "lies closer to the true value than zero does, which cannot be established there, and a more "
  "favorable grade is not by itself a more accurate one." + _cp_sentence)
_fdc_cat = (
  f" The rate of change is therefore similar under the two treatments, but the grades "
  f"depend on the category rules: at the model estimate, the general-food treatment and the keyword "
  f"mapping gave different grades for {f2(CF_['grade_differs_at_estimate_pct'])}% of records "
  f"({f1(CF_['grade_differs_at_estimate_pct_among_mapped'])}% of the "
  f"{f1(CF_['mapped_any_flag_pct'])}% to which the mapping assigns a category flag), and in the "
  f"development set treating every product as a general food changed the reference grade for "
  f"{f1(CD['grade_differs_pct'])}% of products. The keyword mapping was therefore checked against "
  f"the OFF category taxonomy on the {c(CA['matched']['n'])} FDC records "
  f"({f1(CA['matched']['pct_of_fdc'])}%) whose barcode also occurs in the OFF snapshot with "
  f"category tags. It reproduced the taxonomy closely for beverages (kappa {kp('is_beverage')}) and "
  f"cheese ({kp('is_cheese')}), less closely for fats, oils, nuts and seeds "
  f"({kp('is_fat_oil_nuts_seeds')}; sensitivity {f2(FA['is_fat_oil_nuts_seeds']['sensitivity'])}), "
  f"and poorly for water and red-meat products, which it assigned far more often than the taxonomy "
  f"(positive predictive value "
  + (f"{f2(FA['is_water']['ppv'])} for both" if f2(FA['is_water']['ppv']) == f2(FA['is_red_meat_product']['ppv'])
     else f"{f2(FA['is_water']['ppv'])} and {f2(FA['is_red_meat_product']['ppv'])}")
  + f"). Grades at the model estimate under the mapping equaled "
  f"those under the taxonomy flags for {f1(CM_['mapped_equals_taxonomy_pct'])}% of these records, "
  f"against {f1(CM_['general_equals_taxonomy_pct'])}% under the general-food treatment, and the "
  f"share of records whose grade the estimate changed relative to zero substitution was "
  f"{f2(CM_['changed_vs_zero_pct_mapped'])}% under the mapping and "
  f"{f2(CM_['changed_vs_zero_pct_taxonomy'])}% under the taxonomy flags, the changed records "
  f"coinciding for {f1(CM_['changed_same_product_mapped_vs_taxonomy_pct'])}%. The rate at which an "
  f"estimated FVL value changes the grade is therefore robust to the category treatment, whereas "
  f"the grade itself is not, and on FDC it is only as good as the category assignment.")
for k_, e_ in enumerate(EDITS):
    if e_[1] == FDC and e_[2] == "gave 7.04%, so the finding does not depend on the category treatment.":
        EDITS[k_] = (e_[0], e_[1], e_[2], e_[3] + _fdc_cat)
        break
else:
    raise AssertionError("FDC category edit not found")
E(FDC, "and that a zero-substitution reference would systematically misgrade an "
       "ingredient-identifiable slice of products;",
  "and that an ingredient-informed estimate and zero substitution disagree on the grade of an "
  "ingredient-identifiable slice of products, without establishing which of the two is correct;")
E("The direction of the residual error also has implications",
  "In the overestimation-exposed stratum, every misgraded product was moved to a more favorable "
  "grade, and on the external dataset every grade change produced by an estimated FVL value was an "
  "improvement; an FVL estimator therefore shifts errors toward leniency rather than distributing "
  "errors symmetrically.",
  "In the overestimation-exposed stratum, every misgraded product was moved to a more favorable "
  "grade, so an FVL estimator shifts errors toward leniency rather than distributing errors "
  "symmetrically. On the external dataset every grade change produced by an estimated FVL value "
  "was likewise toward a more favorable grade, as it must be, but there it cannot be said which of "
  "those changes are errors.")
E("Several caveats specific to the data and the target grade",
  "rather than a taxonomy closure of the kind available in the development database.",
  f"rather than a taxonomy closure of the kind available in the development database; it agreed "
  f"with that taxonomy closely for beverages and cheese but poorly for water and red-meat products, "
  f"and as the grade depends on these rules, a grade computed on FDC carries the error of the "
  f"category assignment as well as that of the FVL estimate.")

# ---- abstract: modeling sample and test set sizes (Reviewer 1, comment 7) ---------------
for _a, _b in [
    ("as most records lack the required fruit,", "as most records lack the fruit,"),
    ("A machine learning model was developed to recover the grade with that percentage withheld.",
     "A machine learning model was developed to recover the grade without it."),
    ("scored by the version-pinned official 2023 algorithm", "scored by the official 2023 algorithm"),
    ("to prevent feature-to-target leakage.",
     f"to prevent feature-to-target leakage: a {c(N_MS)}-product modeling sample ({c(N_TR)} "
     f"training, {c(N_TE)} test)."),
    ("and direct grade classifiers", "and direct classifiers"),
    ("The scorer reproduced the published grade for 96.5% of 1,315,238 products; only 0.3% carried "
     "declared FVL.",
     "The scorer reproduced 96.5% of 1,315,238 published grades; 0.3% of products had declared FVL."),
    ("In the FVL-sensitive subgroup, the model", f"Among {c(N_S)} FVL-sensitive test products, the model"),
    ("where the FVL percentage is the only missing input", "where FVL is the only missing input"),
]:
    E("Methods: Development used Open Food Facts", _a, _b)

# =========================================================================================
# Reviewer 2
# =========================================================================================
E2 = lambda anchor, old, new: EDITS.append((2, anchor, old, new))

# ---- comment 1: population-level result in the abstract, no unexplained abbreviations ----
_SAc, _SAd = A(SA, ARMS[2]), SA["deltas"]["Full model (two-stage) minus Category-mean imputation"]
E2(AB, "restricted to declared FVL values (entered, not operator-estimated) to prevent "
       "feature-to-target leakage:",
   "restricted to declared, not operator-estimated, FVL values:")
E2(AB, " by accuracy and quadratic weighted kappa (QWK); data readiness was assessed on label-complete "
       "FoodData Central (FDC) records.",
   ".")
E2(AB, "Among 627 FVL-sensitive test products, the model beat the strongest baseline (accuracy 0.77 vs "
       "0.66, +0.11 [95% CI 0.06-0.15]; QWK 0.87 vs 0.78), and 0.90 vs 0.84 across FVL-dependent "
       "products, persisting under France-to-non-French transport and brand-grouped splits. Direct "
       "classification led in that subgroup (0.81) but trailed overall (0.88 vs 0.93). Under empirical "
       "nutrient-missingness patterns, accuracy fell to 0.82.",
   f"Across all {c(N_TE)} test products, accuracy was {f2(TS['acc'])} vs {f2(_SAc['acc'])} (best "
   f"baseline; {sg2(_SAd['delta'])}, 95% confidence interval [CI] {f2(_SAd['lo'])}-"
   f"{f2(_SAd['hi'])}); among the {c(N_S)} products misgraded at zero FVL, {f2(RF['acc'])} vs "
   f"{f2(RC['acc'])} ({sg2(RD['acc'])}, CI {f2(RD['acc_lo'])}-{f2(RD['acc_hi'])}), persisting on "
   f"non-French products and held-out brands. A direct classifier led in that subgroup "
   f"({f2(D3['acc_s'])}) but trailed overall ({f2(D3['acc'])}). With realistic nutrient gaps, overall "
   f"accuracy fell to {f2(REAL[2]['acc'])}. In {c(US['fdc_n'])} label-complete FoodData Central "
   f"records, the model changed {GM['changed_pct']:.1f}% of zero-FVL grades, of unverifiable correctness.")
E2(AB, "A provenance-aware label-only model can recover the grade where FVL is the only missing input; "
       "FDC is label-complete but lacks an FVL reference.",
   "Label nutrients and ingredient text can recover the grade when only FVL is missing; FoodData "
   "Central has the required fields but no FVL reference.")

# ---- comment 2: rounding of the predicted FVL value and errors near the FVL thresholds -------
TE_ = J("fvl_threshold_errors.json")
_th, _dec = TE_["sets"]["held-out test set"], TE_["declared"]
_thc, _thb = TE_["sets"]["product-level cross-validation"], TE_["sets"]["brand-grouped cross-validation"]
_e, _ro = _th["errors"], _th["rounding"]
_pc = lambda d: f"{d['pct']:.1f}%"
E2("A gradient-boosted decision-tree regressor (LightGBM) predicted the FVL value",
   "and the predicted value was clipped to the valid range of 0 to 100 before grading.",
   "and the predicted value was clipped to the valid range of 0 to 100 and passed to the scorer "
   "unrounded, so that, as for a declared value, FVL points were awarded only when the value "
   "strictly exceeded a threshold of 40%, 60%, or 80%; the effect of rounding the prediction to a "
   "whole percentage, as FVL is printed on labels, was examined as a sensitivity analysis.")
NEWP.append((2, "Within the FVL-invariant stratum, every method that scores",
    f"As the FVL value enters the grade only through the thresholds at 40%, 60%, and 80%, every grade "
    f"error of the full model arose from a predicted value lying on the other side of at least one "
    f"threshold from the declared value. Of the {c(_e['n'])} errors on the held-out test set, "
    f"{_e['declared_within_k']['5']['n']} ({_pc(_e['declared_within_k']['5'])}) had a declared value "
    f"within 5 percentage points of the threshold crossed, against "
    f"{_e['base_rate_declared_within_k_pct']['5']:.1f}% of all test products and "
    f"{_e['base_rate_declared_within_k_pct_dependent']['5']:.1f}% of FVL-dependent products, and "
    f"{_e['declared_exactly_on_threshold']['n']} had a declared value lying exactly on a threshold, "
    f"where the strict inequality of the algorithm awards no point; products near a threshold were "
    f"therefore over-represented among the errors. The errors were nevertheless rarely narrow misses: "
    f"only {_e['narrow_miss_within_k']['5']['n']} ({_pc(_e['narrow_miss_within_k']['5'])}) had an FVL "
    f"error of 5 points or less, the median FVL error among misgraded products was "
    f"{_e['median_abs_fvl_error']:.1f} points, and {_e['multiple_thresholds_crossed']['n']} "
    f"({_pc(_e['multiple_thresholds_crossed'])}) crossed more than one threshold. The same pattern "
    f"held in the out-of-fold predictions for all {c(N_MS)} products, with "
    f"{_pc(_thc['errors']['declared_within_k']['5'])} and {_pc(_thb['errors']['declared_within_k']['5'])} "
    f"of errors within 5 points of the threshold crossed under product-level and brand-grouped "
    f"cross-validation, against a base rate of "
    f"{_thc['errors']['base_rate_declared_within_k_pct']['5']:.1f}%, and narrow misses of "
    f"{_pc(_thc['errors']['narrow_miss_within_k']['5'])} and "
    f"{_pc(_thb['errors']['narrow_miss_within_k']['5'])}. Rounding the prediction to a whole "
    f"percentage changed {_ro['grades_changed']} of {c(_th['n'])} grades ({_ro['corrected']} corrected, "
    f"{_ro['broken']} newly misgraded), lowering overall accuracy from {f3(_ro['acc'])} to "
    f"{f3(_ro['acc_rounded'])} and FVL-sensitive accuracy from {f3(_ro['acc_sensitive'])} to "
    f"{f3(_ro['acc_sensitive_rounded'])}, so rounding would not have improved the reported results. Among the declared values, "
    f"{_dec['integer_pct']:.1f}% were whole percentages and {c(_dec['exactly_on_threshold'])} "
    f"({100 * _dec['exactly_on_threshold'] / _dec['n']:.1f}%) lay exactly on a threshold."))

# ---- comment 3: edge cases in the component-level (API) check -------------------------------
AV = J("api_validation_edge.json")
_av, _avr = AV["sets"]["combined"], AV["sets"]["replication"]
_ae = _av["edge"]
_mon = {"01": "January", "02": "February", "03": "March", "04": "April", "05": "May", "06": "June",
        "07": "July", "08": "August", "09": "September", "10": "October", "11": "November",
        "12": "December"}
_avd = f"{_mon[AV['run_date'][5:7]]} {AV['run_date'][:4]}"
E2("Retrieval was purposive and category-stratified rather than random",
   "yielding the 260 products reported in the Results.",
   "yielding the 260 products reported in the Results. The number of edge cases in that set was "
   f"not recorded and its product list was not archived, so the check was repeated in {_avd}, "
   "with every retrieved record archived, using the same eight queries and thirteen further "
   "queries aimed at the edge cases (artificially sweetened beverages, sodas, waters, fruit "
   "juices, plant-based drinks, beef, pork, sausages, butters, olive oils, margarines, seeds, and "
   "peanut butters), and the products in each edge case were counted: beverages, waters, "
   "beverages with a non-nutritive sweetener, red-meat products and those for which the "
   "red-meat cap changed the protein points counted, fats, oils, nuts, and seeds, cheeses, and "
   "products whose proteins were not counted.")
E2("reproduced the operator's component-level computation exactly",
   "for 260 of 260 products.",
   f"for 260 of 260 products. The repeated check agreed in the same way for all {c(_av['n'])} "
   f"products retrieved ({c(_avr['n'])} from the original eight queries), spanning "
   f"{_ae['beverage']['n']} beverages, including {_ae['water']['n']} waters and "
   f"{_ae['sweetener']['n']} beverages with a non-nutritive sweetener; {_ae['red_meat']['n']} "
   f"red-meat products, for {_ae['cap_binds']['n']} of which the protein cap was in force; "
   f"{_ae['fat_oil_nuts_seeds']['n']} fats, oils, nuts, and seeds; {_ae['cheese']['n']} cheeses; "
   f"and {_ae['proteins_not_counted']['n']} products whose proteins were not counted.")
E2("Flow of records from the pinned Open Food Facts snapshot",
   "used 260 products retrieved from the database operator's application programming interface,",
   f"used 260 products retrieved from the database operator's application programming interface "
   f"(repeated on {c(_av['n'])} products with the edge cases counted),")

# ---- comment 4: the fiber-availability gap in end-to-end agreement --------------------------
FG = J("fiber_gap_audit.json")
_fr, _fm = FG["strata"]["fiber_reported"], FG["strata"]["fiber_not_reported"]
_frc, _fmc = _fr["category_fvl"], _fm["category_fvl"]
E2("reproduced the operator's component-level computation exactly",
   "against 94.6% where it was not.",
   f"against 94.6% where it was not. That gap does not arise from the fiber rule itself, which the "
   f"operator applies in the same way, tagging {c(FG['not_reported_all']['fiber_tags']['en:nutriscore-missing-fiber'])} "
   f"of the products without a fiber value as missing fiber, and no fiber value was present for these products in "
   f"any other field; nor does it arise from the category mix, as standardizing the not-reported "
   f"stratum to the category-class mix of the reported one left a gap of "
   f"{FG['standardized']['gap_at_reported_mix']:.1f} percentage points. It arises mainly from FVL "
   f"values that the operator takes from the product category where no entered or ingredient-"
   f"estimated value exists (for example, 100% for olive oils and 0% for crisps and flours), which are "
   f"recorded only as a tag and not among the nutriments, so the end-to-end check scored those "
   f"products at the stored FVL value. Such products made up {_fmc['tagged_pct']:.1f}% of the "
   f"products without fiber against {_frc['tagged_pct']:.1f}% of those with fiber, and accounted for "
   f"{_fmc['disagreements_tagged_pct']:.1f}% of the disagreements without fiber against "
   f"{_frc['disagreements_tagged_pct']:.1f}%; applying the category values that the category taxonomy "
   f"resolves raised agreement to {_frc['exact_pct_with_category_fvl']:.1f}% and "
   f"{_fmc['exact_pct_with_category_fvl']:.1f}%, and setting all such products aside left "
   f"{_frc['untagged_exact_pct']:.1f}% against {_fmc['untagged_exact_pct']:.1f}%. The modeling "
   f"sample is not affected, as its reference grade uses the declared FVL value and every product "
   f"in it reports fiber.")

# ---- comment 5: strata defined once in Methods with a schematic; NOVA passage shortened -----
NEWFIG = []
E2("Missingness was treated as the substance of the task",
   "Accuracy and QWK were reported both overall and within the FVL-sensitive subgroup, defined as "
   "products for which the grade computed from the true FVL value differed from the grade computed "
   "with zero FVL, while the FVL MAE was reported overall.",
   "Accuracy and QWK were reported overall and by stratum, and the FVL MAE overall; the strata are "
   "defined here, once, and used with these meanings throughout (Figure 3).")
E2("Missingness was treated as the substance of the task",
   "That subgroup is not, however, the whole of the population whose grade the FVL value can "
   "determine. Since the grade",
   "Since the grade")
E2("Missingness was treated as the substance of the task",
   "and that band separates three strata. A product whose band is a single grade is FVL-invariant, "
   "and no FVL estimate can alter its grade. A product whose band spans more than one grade is "
   "FVL-dependent, and the FVL-dependent products divide again: the FVL-sensitive subgroup holds "
   "those that zero substitution already misgrades, and the remainder are graded correctly by zero "
   "substitution yet can still be misgraded by an estimate that exceeds the true value far enough to "
   "cross a threshold.",
   "and that band separates three strata. FVL-invariant products are those whose band is a single "
   "grade, so that no FVL value can change the grade. FVL-dependent products are those whose band "
   "spans more than one grade, and these divide by the grade at an FVL value of zero. The "
   "FVL-sensitive subgroup holds the FVL-dependent products whose grade at the declared value differs "
   "from the grade at zero, so that zero substitution misgrades every such product. The "
   "overestimation-exposed stratum holds the remainder, which zero substitution grades correctly but "
   "an estimate exceeding the declared value far enough to cross a threshold can still misgrade.")
E2("Missingness was treated as the substance of the task",
   "Accuracy was therefore reported for each of the three strata, for the FVL-dependent population "
   "that unites the first two, and for the whole test set.",
   "Accuracy was reported for each of the three strata, for the FVL-dependent population, and for "
   "the whole test set.")
# placed after Figure 2, which is now also cited in Section 2.2, so that figures are cited in order
E2("The provenance of the FVL value is central",
   "The provenance of the FVL value is central to the present design.",
   "The provenance of the FVL value is central to the present design (Figure 2).")
NEWFIG.append((2, "Provenance of the fruit, vegetable, and legume (FVL) value across", os.path.join(
    os.path.dirname(os.path.dirname(HERE)), "fig_strata_schematic_R2.jpg"), "Figure 3.",
    "Definition of the three FVL strata. For each product, the official algorithm is evaluated at every "
    "FVL value from 0 to 100; as the grade is monotone in the FVL value, the attainable grades form a "
    "band between the grade at 0 and the grade at 100, changing only at the thresholds of 40%, 60%, "
    "and 80%. FVL-invariant: the band is a single grade, so no FVL value changes the grade. "
    "FVL-dependent: the band spans more than one grade; it comprises the FVL-sensitive subgroup, in "
    "which the grade at the declared value differs from the grade at zero, so that zero substitution "
    "misgrades the product, and the overestimation-exposed stratum, in which zero substitution gives "
    "the correct grade but an estimate above the declared value can cross a threshold and misgrade the "
    "product. The three bars are illustrative general foods scored by the implementation used "
    "throughout; downward triangles mark the declared value, open triangles zero substitution. "
    "Abbreviations: FVL, fruit, vegetable, and legume."))
# Results 3.3: counts only, by reference to the definitions
E2("Since grade is monotone in FVL, each product's possible grades form a band", None,
   f"In the held-out test set, {c(S3['n'])} products ({100 * S3['n'] / N_TE:.1f}%) were FVL-invariant, "
   f"{c(S1['n'])} ({100 * S1['n'] / N_TE:.1f}%) FVL-sensitive, and {c(S2['n'])} "
   f"({100 * S2['n'] / N_TE:.1f}%) overestimation-exposed (Table 4; Figure 3), so the FVL value can "
   f"determine the grade of {c(SD['n'])} products ({100 * SD['n'] / N_TE:.1f}%), not of the "
   f"{c(S1['n'])} FVL-sensitive products alone.")
E2("Values are exact-match accuracy against the reference grade",
   "FVL-invariant products have a single attainable grade; FVL-sensitive products are those that zero "
   "substitution already misgrades; overestimation-exposed products are graded correctly by zero "
   "substitution but have more than one attainable grade; the FVL-dependent population unites the "
   "last two.",
   "Strata are as defined in Section 2.5 and Figure 3.")
E2("Agreement is exact-match agreement between the recomputed reference grade",
   "FVL-sensitive products are those for which the grade computed from the available FVL value "
   "differs from the grade computed with zero FVL; products outside that subgroup are not thereby "
   "insensitive to the FVL value, as Table 4 sets out.",
   "FVL-sensitive is as defined in Section 2.5 and Figure 3.")
E2("Several caveats specific to the data and the target grade also apply",
   "The FVL-sensitive subgroup is not the whole of the population whose grade the FVL value can "
   "determine, since a product that zero substitution grades correctly can still be misgraded by an "
   "overestimate; results are therefore reported for that wider FVL-dependent population as well "
   "(Table 4), where",
   "Results are also reported for the wider FVL-dependent population (Table 4), where")
# renumbering: the schematic becomes Figure 3, and Figures 3-6 become Figures 4-7
E2("Zero substitution already misgraded", "(Table 3; Figure 3)", "(Table 3; Figure 4)")
E2("Nutri-Score grade recovery in the FVL-sensitive subgroup of the held-out", "Figure 3. ", "Figure 4. ")
E2("Nutri-Score grade recovery in the FVL-sensitive subgroup of the held-out",
   "defined in Table 4", "defined in Section 2.5 (Figure 3)")
E2("A SHAP (Shapley additive explanations) analysis of the full model", "(Figure 5)", "(Figure 6)")
E2("A SHAP (Shapley additive explanations) analysis of the full model", "(Figure 4)", "(Figure 5)")
E2("beeswarm for the full FVL-recovery model", "Figure 4. ", "Figure 5. ")
E2("Confusion matrix of true versus recovered", "Figure 5. ", "Figure 6. ")
E2("In a France-to-non-French transportability test", "(Figure 6)", "(Figure 7)")
E2("Precision is reported as a product-level bootstrap of the evaluation partition", "Figure 6",
   "Figure 7")
E2("under a random product split and under a France-to-non-French transport", "Figure 6. ", "Figure 7. ")
# Introduction: NOVA / ultra-processed passage shortened
E2("Front-of-pack (FOP) nutrient profiling responds",
   "[8], and ultra-processed food status, a related and complementary signal associated with adverse "
   "outcomes across many endpoints [9], is treated in the present work as an exploratory rather than a "
   "primary target; the NOVA processing group enters the present analysis only as one descriptor of "
   "the composition of the development set, and not as an outcome to be predicted.",
   "[8]; ultra-processed food status [9] is a complementary signal outside the scope of the present "
   "work, and the NOVA processing group serves only to describe the development set.")
# ---- Reviewer 2, comment 6: references on Nutri-Score limitations, ingredient-based quantity
# estimation, and crowd-sourced database quality. Cited first in the caveats paragraph (after
# the last existing first citation, [38]), so they are numbered [39]-[45] and nothing else moves.
E2("Several caveats specific to the data and the target grade also apply",
   "not against the physical product. The external dataset",
   "not against the physical product. Food data that depend on supplied or contributed entries are "
   "known to carry errors that are difficult to detect: the curators of open repositories of barcoded "
   "products cannot ensure the validity of the supplied data [39]. The nutrient "
   "calculations of consumer nutrition applications have also deviated from reference values for some "
   "nutrients [40,41]. The target grade is itself open to question: the evidence that the Nutri-Score "
   "label leads to healthier purchases has been judged insufficient under the standard applied to "
   "health claims in the EU [42]. The grade also does not consider the degree of processing, with "
   "ultra-processed products found in every grade [43]. The external dataset")
E2("Several caveats specific to the data and the target grade also apply",
   "when products of the same brand were held out together.",
   "when products of the same brand were held out together. Estimating ingredient quantities that "
   "are not declared is approximate by construction, whether by rules and category defaults [44] or "
   "by optimization against the declared nutrient values [45].")
REFS_R2 = [  # (authors and title, journal, year, volume, rest): journal and volume italic, year bold
 ("Lazzari, G.; Jaquet, Y.; Kebaili, D.J.; Symul, L.; Salathé, M. FoodRepo: An Open Food Repository "
  "of Barcoded Food Products. ", "Front. Nutr.", "2018", "5", ", 57. https://doi.org/10.3389/fnut.2018.00057"),
 ("Griffiths, C.; Harnack, L.; Pereira, M.A. Assessment of the accuracy of nutrient calculations of "
  "five popular nutrition tracking applications. ", "Public Health Nutr.", "2018", "21",
  ", 1495–1502. https://doi.org/10.1017/S1368980018000393"),
 ("Evenepoel, C.; Clevers, E.; Deroover, L.; Van Loo, W.; Matthys, C.; Verbeke, K. Accuracy of "
  "Nutrient Calculations Using the Consumer-Focused Online App MyFitnessPal: Validation Study. ",
  "J. Med. Internet Res.", "2020", "22", ", e18237. https://doi.org/10.2196/18237"),
 ("Peters, S.; Verhagen, H. An Evaluation of the Nutri-Score System along the Reasoning for "
  "Scientific Substantiation of Health Claims in the EU—A Narrative Review. ", "Foods", "2022", "11",
  ", 2426. https://doi.org/10.3390/foods11162426"),
 ("Romero Ferreiro, C.; Lora Pablos, D.; Gómez de la Cámara, A. Two Dimensions of Nutritional "
  "Value: Nutri-Score and NOVA. ", "Nutrients", "2021", "13", ", 2783. https://doi.org/10.3390/nu13082783"),
 ("Vergeer, L.; Ahmed, M.; Franco-Arellano, B.; Mulligan, C.; Dickinson, K.; Bernstein, J.T.; "
  "Labonté, M.-È.; L’Abbé, M.R. Methodology for the Determination of Fruit, Vegetable, Nut and "
  "Legume Points for Food Supplies without Quantitative Ingredient Declarations and Its Application "
  "to a Large Canadian Packaged Food and Beverage Database. ", "Foods", "2020", "9",
  ", 1127. https://doi.org/10.3390/foods9081127"),
 ("Ng, S.W.; Bricker, G.; Li, K.-P.; Yoon, E.F.; Kang, J.; Westrich, B. Estimating added sugars in US "
  "consumer packaged goods: An application to beverages in 2007–08. ", "J. Food Compos. Anal.", "2015",
  "43", ", 7–17. https://doi.org/10.1016/j.jfca.2015.04.004"),
]
ref_text = lambda r: r[0] + r[1] + " " + r[2] + ", " + r[3] + r[4]
# each entry goes after the previous one (the first after ref 38), copying the reference style;
# build_revision then splits each into runs with the journal/year/volume formatting
_prev = "Vickers, A.J.; Elkin, E.B. Decision curve analysis"
for _r in REFS_R2:
    NEWP.append((2, _prev, ref_text(_r)))
    _prev = ref_text(_r)[:60]
# ---- Reviewer 2, comment 7: archive with a DOI, and cross-references aligned -------------
# The DOI is reserved on Zenodo before publication; until then this placeholder is used and
# build_revision.py warns.
ZENODO_DOI = "10.5281/zenodo.24883583"
# the authors' repository (the submitted text cited an earlier copy under another account)
GITHUB_URL = "https://github.com/jmyoun07/nutriscore-ml"
AR = J("archive_manifest.json")
E2("Data Availability Statement: Open Food Facts",
   "are available in a public GitHub repository (https://github.com/iynsu457-png/nutriscore-ml).",
   f"are available in a public GitHub repository ({GITHUB_URL}). The "
   "code, the trained fruit, vegetable, and legume estimator, which reproduces the reported held-out "
   f"predictions, and the list of the {c(AR['gtins']['n'])} products of the modeling sample by Global "
   "Trade Item Number, with the training and test partition, the cross-validation folds, and the "
   f"transport partition of each, are archived on Zenodo (https://doi.org/{ZENODO_DOI}), together "
   "with the modeling dataset.")
E2("The present study was a prediction-model development study",
   "and the analysis and build scripts are listed in Table S3.",
   "and the analysis and build scripts are listed in Table S3 and archived with the trained model "
   "(Data Availability Statement).")
# statements left from the specification with the category-mean feature, and a stale
# cross-reference to the strata definition
E2("Predictors were restricted to information realistically present",
   "which used the text representation, nutrient vector, and category feature alone.",
   "which used the text representation and the nutrient vector alone.")
E2("The expectation that the FVL value matters more for beverages",
   "as defined in Table 4,", "as defined in Section 2.5,")
E2("The present study established a reproducible, leakage-aware framework",
   "isolable from that of nutrients and category,", "isolable from that of nutrients,")
E2("A transparent, provenance-aware grade-estimation model showed feasibility",
   "added value beyond nutrient and category information", "added value beyond nutrient information")
E2("Stratifying by the number of withheld nutrients locates the loss",
   "the ingredient text and the category feature remain available", "the ingredient text and the category flags remain available")

C8_START = len(EDITS)   # first edit of Reviewer 2, comment 8 (read by the response letter)
# ---- Reviewer 2, comment 8: generative AI statement, and very long sentences shortened ----
# Sentences are split at their connectives; any number in a new string also occurs in the old
# one, so a change in the underlying data makes the edit fail rather than go stale.
AI_TOOLS = ("Claude (Anthropic; Claude Opus 5.5, used through Claude Code)",
            "OpenAI Codex (version not recorded)")
E2("The present study was a prediction-model development study",
   "archived with the trained model (Data Availability Statement).",
   "archived with the trained model (Data Availability Statement). Generative AI tools were used in the "
   f"conduct and reporting of the study: {AI_TOOLS[0]} wrote and ran analysis and document-build scripts "
   "under the instruction and review of the authors, drafted revised text, and determined the reference FVL "
   "values of the sample of products without a declared value (Section 2.5) and of the record check of "
   "entered values (Section 2.2), and "
   f"{AI_TOOLS[1]} gave an independent critique of the feasibility assessment during study design. "
   "No reported number requires the tools to be rerun, as every number is produced by the archived "
   "scripts (Acknowledgments).")
NEWP.append((2, "Data Availability Statement: Open Food Facts",
   "Acknowledgments: During the preparation of this study and its revision, the authors used "
   f"{AI_TOOLS[0]} for the purposes of writing, running, and debugging the analysis and document-build "
   "scripts, checking references, determining under a written protocol the reference FVL values of the sample "
   "of products without a declared value and of the record check of entered values, and drafting and editing "
   "manuscript text and the responses to the "
   f"reviewers, and {AI_TOOLS[1]} for the purposes of an independent critique of the feasibility "
   "assessment during study design. The prompts used were interactive instructions, in Korean and English, "
   "describing each analysis, check, or text change; every number reported is produced by scripts "
   "archived with the code (Data Availability Statement), so that it can be regenerated without the tools. "
   "The authors have reviewed and edited the output and take full responsibility for the content of this "
   "publication."))
# Section 3.2
E2("Although adequate in size for model fitting", ", respectively, and the set spanned", ", respectively. The set spanned")
E2("Although adequate in size for model fitting", "designed to recover; this pattern", "designed to recover. This pattern")
E2("The operator's own ingredient-based estimate is available alongside", "producer platform, ", "producer platform. Of the rest, ")
E2("The operator's own ingredient-based estimate is available alongside", "manufacturer account; for ", "manufacturer account. For ")
E2("The operator's own ingredient-based estimate is available alongside", "), and on those the two agree only moderately:",
   "). On those products, the two agree only moderately:")
E2("The operator's own ingredient-based estimate is available alongside", "(Table 6), and the shortfall has a known cause:",
   "(Table 6). The shortfall has a known cause:")
E2("Three flags identified declared values", "from that estimate, so that ", "from that estimate. In all, ")
E2("Three flags identified declared values", "among the rest, ranging from ", "among the rest. By language, it ranged from ")
E2("a size-matched control was fitted", "keeping the flagged ones: that control reached",
   "keeping the flagged ones. That control reached")
E2("a size-matched control was fitted", "expected to do well, and a declared value that disagrees",
   "expected to do well. A declared value that disagrees")
E2("The source of the declared value mattered", "where the manufacturer supplied the value, ",
   "where the manufacturer supplied the value. It was ")
E2("The source of the declared value mattered",
   "manufacturer account, a difference between manufacturer-supplied and contributor-entered values of",
   "manufacturer account. Manufacturer-supplied and contributor-entered values therefore differed by")
# Section 3.4
_a = "Since a tree-based learner can predict the grade directly"
E2(_a, "was more accurate than the two-stage model (accuracy 0.77, 95% CI 0.74-0.80, for the two-stage model vs "
       "0.81, 95% CI 0.78-0.84, for the direct variant, difference -0.04, 95% CI -0.08 to -0.01; QWK 0.87, 95% CI "
       "0.84-0.89, vs 0.89, 95% CI 0.86-0.91, difference -0.02, 95% CI -0.03 to 0.00, each difference stated as the "
       "two-stage value minus the direct value), and the ordinal variant",
   "was more accurate than the two-stage model. Accuracy was 0.77 (95% CI 0.74-0.80) for the two-stage model "
   "against 0.81 (95% CI 0.78-0.84) for the direct variant, a difference of -0.04 (95% CI -0.08 to -0.01), each "
   "difference being stated as the two-stage value minus the direct value. QWK was 0.87 (95% CI 0.84-0.89) "
   "against 0.89 (95% CI 0.86-0.91), a difference of -0.02 (95% CI -0.03 to 0.00), and the ordinal variant")
E2(_a, "of 0.96), and the difference arose entirely outside", "of 0.96). The difference arose entirely outside")
E2(_a, "exposed to an overestimate (Table 4); whereas a direct learner must",
   "exposed to an overestimate (Table 4). A direct learner, by contrast, must")
E2(_a, "5.5% to 10.8%), and the FVL-sensitive subgroup again", "5.5% to 10.8%). The FVL-sensitive subgroup again")
E2(_a, "QWK 0.84 vs 0.63), indicating that the overall two-stage advantage is contingent",
   "QWK 0.84 vs 0.63). The overall two-stage advantage is therefore contingent")
# Section 3.8
E2("Under that degradation, every method lost accuracy", "(95% CI 0.10 to 0.13), while quadratic weighted kappa fell",
   "(95% CI 0.10 to 0.13). Quadratic weighted kappa fell")
E2("Under that degradation, every method lost accuracy", "+0.014), since the loss originates", "+0.014). The loss originates")
E2("Augmentation helped the direct classifier", "+0.024) but markedly better on the ordinal error",
   "+0.024). It was markedly better on the ordinal error")
E2("Stratifying by the number of withheld nutrients locates the loss",
   "for the augmented classifier; with one nutrient withheld, the ordering already reversed (0.77 against 0.84), and the gap widened",
   "for the augmented classifier. With one nutrient withheld, the ordering already reversed (0.77 against 0.84). The gap widened")
E2("Stratifying by the number of withheld nutrients locates the loss",
   "regardless of the FVL value, so zero substitution, category-mean substitution, and both two-stage variants returned",
   "regardless of the FVL value. Zero substitution, category-mean substitution, and both two-stage variants therefore returned")
E2("All rows but the first were evaluated", "development database; the first row is", "development database. The first row is")
# Section 4.4
_s = "Strengths include a validated, automatable reference grade"
E2(_s, "(99.4% within one grade); thus, a small residual target-generation error propagates",
   "(99.4% within one grade). A small residual target-generation error therefore propagates")
E2(_s, "rather than the declared value; no discordance arises", "rather than the declared value. No discordance arises")
E2(_s, "lowers the reported metrics; across the snapshot", "lowers the reported metrics. Across the snapshot")
E2(_s, "category routing, and improving that derivation", "category routing. Improving that derivation")
E2(_s, "rather than a complete validation; calibration [37]", "rather than a complete validation. Calibration [37]")
E2(_s, "(Table 7), and the headline figures", "(Table 7). The headline figures")
E2(_s, "in general; under broader nutrient missingness, overall accuracy fell from 0.93 to 0.82, and missingness-augmented",
   "in general. Under broader nutrient missingness, overall accuracy fell from 0.93 to 0.82. Missingness-augmented")
E2(_s, "degraded less.  The comparison", "degraded less. The comparison")
E2(_s, "95% CI -0.08 to -0.01), and the two-stage advantage", "95% CI -0.08 to -0.01). The two-stage advantage")
_c = "Several caveats specific to the data and the target grade also apply"
E2(_c, "as the training target, a value entered rather than measured, supplied by the manufacturer",
   "as the training target. That value is entered rather than measured; it was supplied by the manufacturer")
E2(_c, "recovered less accurately, and verifiable only for", "recovered less accurately. It can be verified only for")
E2(_c, "so the estimator reported here excludes it; a category-level summary",
   "so the estimator reported here excludes it. A category-level summary")
E2(_c, "without an FVL value; the operator's own ingredient-based estimator is the stronger comparator, and against it "
       "the advantage of the reported estimator was small and, within the FVL-sensitive subgroup, did not exclude the "
       "null, and it disappeared",
   "without an FVL value. The operator's own ingredient-based estimator is the stronger comparator. Against it, the "
   "advantage of the reported estimator was small, did not exclude the null within the FVL-sensitive subgroup, and "
   "disappeared")
E2(_c, "not agreement with an independent reference, and the category mapping",
   "not agreement with an independent reference. The category mapping")
E2(_c, "available in the development database; it agreed with that taxonomy closely for beverages and cheese but "
       "poorly for water and red-meat products, and as the grade depends",
   "available in the development database. It agreed with that taxonomy closely for beverages and cheese but "
   "poorly for water and red-meat products. As the grade depends")

C9_START = len(EDITS)   # first edit of Reviewer 2, comment 9 (read by the response letter)
# ---- Reviewer 2, comment 9: accuracy by stratum and reweighted to the products without a declared value ----
IP = J("ipw_stratified.json")
_ST, _I = IP["stratified"], IP["ipw"]
_FT, _SP = _I["full_target"], _I["supported_target"]
_M, _ZS, _OE = "Two-stage model", "Zero substitution", "Operator estimate"
_cil = lambda r, n=False: f"{f3(r['acc'])} (95% CI {f3(r['lo'])}-{f3(r['hi'])}" + (f"; n={c(r['n'])})" if n else ")")
_W = {k: w for k, w in enumerate("zero one two three four five six seven eight nine ten".split())}
_sen = lambda grp, lv: _ST[grp][lv]["zero_sensitive"][_M]
_dep = lambda grp, lv: _ST[grp][lv]["fvl_dependent"]
_NA = ("en:united-states", "en:united-kingdom", "en:canada")
_na_t = sum(_I["target_share_by_market"].get(m, 0) for m in _NA)
_na_s = sum(_ST["market"][m]["all"][_M]["n"] for m in ("United States", "United Kingdom", "Canada"))
_sup_names = {"en:austria": "Austria", "en:belgium": "Belgium", "en:bulgaria": "Bulgaria", "en:france": "France",
              "en:germany": "Germany", "en:italy": "Italy", "en:portugal": "Portugal", "en:spain": "Spain"}
_sup = [_sup_names[m] for m in _I["supported_markets"]]
_fg_sen = {lv: r["zero_sensitive"][_M] for lv, r in _ST["food_group"].items()
           if r["zero_sensitive"][_M] and r["zero_sensitive"][_M]["n"] >= 50}
_lo_fg = sorted(_fg_sen, key=lambda k: _fg_sen[k]["acc"])[:2]
_hi_fg = max(_fg_sen, key=lambda k: _fg_sen[k]["acc"])
assert _lo_fg == ["Composite foods", "Fats and sauces"] and _hi_fg == "Beverages", (_lo_fg, _hi_fg)
_gr_sen = {lv: r["zero_sensitive"][_M] for lv, r in _ST["reference_grade"].items() if r["zero_sensitive"][_M]}
assert min(_gr_sen, key=lambda k: _gr_sen[k]["acc"]) == "B"
_worse = [lv for lv, r in _ST["food_group"].items()
          if r["fvl_dependent"][_M] and r["fvl_dependent"][_M]["acc"] < r["fvl_dependent"][_ZS]["acc"]]
_near1 = all(_dep("food_group", lv)[_ZS]["acc"] >= 0.99 for lv in _worse)
assert _near1 and set(_worse) <= {"Fish, meat, and eggs", "Milk and dairy products"}, _worse
_oe_cf = _ST["food_group"]["Composite foods"]["zero_sensitive"][_OE]
_oe_fs = _ST["food_group"]["Fats and sauces"]["zero_sensitive"][_OE]
assert _oe_cf["lo"] > _fg_sen["Composite foods"]["acc"] and _oe_fs["acc"] > _fg_sen["Fats and sauces"]["acc"]
_bal_max = max(v["psi_weighted"] for v in _SP["balance"].values())
_bal_un = max(v["psi_unweighted"] for v in _SP["balance"].values())
_pd = lambda R, s: R["weighted_paired_difference"][s]

NEWP.append((2, "Closely related products were examined because a product-level split",
  f"Performance in the population the method is meant for was examined in two further ways, since the "
  f"modeling sample differs from the products that carry no declared FVL value (Section 3.2). First, grade "
  f"accuracy was reported with 95% CIs by food group, market, and reference grade, for all products, for the "
  f"FVL-dependent products, and for the FVL-sensitive subgroup (Table S6). These estimates use the "
  f"out-of-fold predictions of product-level {OPC['folds']}-fold cross-validation, so that every product of the modeling sample is "
  f"evaluated once. Second, accuracy was reweighted by inverse-probability weighting to the "
  f"{c(IP['n_target'])} products of the snapshot that meet the eligibility criteria of the modeling sample "
  f"but carry no declared FVL value. A logistic model of membership in the modeling sample, on market, food "
  f"group, published grade, NOVA group, and ingredient-text language, gave each product of the modeling "
  f"sample the weight (1 - p)/p, truncated at the 99th percentile. Covariate balance was assessed with the "
  f"population stability index, and precision with a product-level bootstrap of {c(IP['bootstrap'])} "
  f"resamples in which each product keeps its weight. As the modeling sample holds few products from "
  f"several large markets of that population, the weighting was repeated on the markets with at least "
  f"{_I['support_threshold']} products in the modeling sample."))

NEWP.append((2, "Precision is reported as a product-level bootstrap of the evaluation partition",
  f"Accuracy differed across strata of the modeling sample (Table S6). Within the FVL-sensitive subgroup, "
  f"under product-level cross-validation, it was lowest for composite foods, "
  f"{_cil(_fg_sen['Composite foods'], True)}, and for fats and sauces, "
  f"{_cil(_fg_sen['Fats and sauces'])}, and highest for beverages, {_cil(_fg_sen['Beverages'])}. By market it "
  f"was {_cil(_sen('market', 'France'), True)} for France and {_cil(_sen('market', 'Spain'), True)} for "
  f"Spain, and by reference grade it was lowest for grade B, "
  f"{_cil(_gr_sen['B'])}. In composite foods and in fats and sauces, the operator's estimate was more accurate "
  f"than the two-stage model, {_cil(_oe_cf)} and {_cil(_oe_fs)}. Among the FVL-dependent products, the two-stage model was at least as accurate as "
  f"zero substitution in every food group except fish, meat, and eggs and milk and dairy products, where "
  f"both methods exceeded 0.99."))
NEWP.append((2, "Accuracy differed across strata of the modeling sample (Table S6).",
  f"Reweighting to all {c(IP['n_target'])} products without a declared value could not balance the market "
  f"distribution. Products from the United States, the United Kingdom, and Canada make up {100 * _na_t:.0f}% of "
  f"that population but {_na_s} products of the modeling sample. The stability index of the market "
  f"distribution therefore fell only from {f2(_FT['balance']['market']['psi_unweighted'])} to "
  f"{f2(_FT['balance']['market']['psi_weighted'])}. Restricted to the {_W[len(_sup)]} markets the modeling sample "
  f"supports ({', '.join(_sup[:-1])}, and {_sup[-1]}), which hold "
  f"{100 * _SP['target_share_of_full_target']:.1f}% of that population, the weights balanced every covariate. "
  f"The largest stability index fell from {f3(_bal_un)} to {f3(_bal_max)}, with an effective sample size of "
  f"{c(round(_SP['effective_sample_size']))}. There, the reweighted accuracy of the two-stage model was "
  f"{_cil(_SP['weighted']['all'][_M])} for all products and {_cil(_SP['weighted']['fvl_dependent'][_M])} for "
  f"the FVL-dependent products, against {f3(_SP['weighted']['fvl_dependent'][_ZS]['acc'])} for zero "
  f"substitution (difference {sg3(_pd(_SP, 'fvl_dependent')['acc'])}, 95% CI "
  f"{sg3(_pd(_SP, 'fvl_dependent')['lo'])} to {sg3(_pd(_SP, 'fvl_dependent')['hi'])}). In the FVL-sensitive "
  f"subgroup it was {_cil(_SP['weighted']['zero_sensitive'][_M])}, against "
  f"{f3(_SP['unweighted']['zero_sensitive'][_M]['acc'])} unweighted, whereas the operator's estimate fell from "
  f"{f3(_SP['unweighted']['zero_sensitive'][_OE]['acc'])} to {_cil(_SP['weighted']['zero_sensitive'][_OE])}. "
  f"Across all products without a declared value, where balance was not reached, the corresponding figures "
  f"for the two-stage model were {f3(_FT['weighted']['all'][_M]['acc'])}, "
  f"{f3(_FT['weighted']['fvl_dependent'][_M]['acc'])}, and {f3(_FT['weighted']['zero_sensitive'][_M]['acc'])}. "
  f"Reweighting on these covariates therefore leaves the estimates from declared values unchanged within the "
  f"markets the sample represents; for the "
  f"remaining {100 * (1 - _SP['target_share_of_full_target']):.1f}% of the products, led by the United States, "
  f"no reweighting of the present sample can stand in for data from those markets."))

E2("Although adequate in size for model fitting",
   "This pattern is the empirical basis for the reweighting and stratified reporting planned for the full study.",
   "This pattern is the empirical basis for the stratified and reweighted results reported in Section 3.5 "
   "(Table S6).")
E2(_s, "skewed toward European, higher-FVL products; hence, transportability to the broader database "
       "distribution requires inverse-probability weighting and stratified reporting in the full study.",
   f"skewed toward European, higher-FVL products. Reweighted to the products without a declared value in the "
   f"markets the sample represents, accuracy was essentially unchanged (Table S6). Those markets, however, hold "
   f"{100 * _SP['target_share_of_full_target']:.1f}% of such products. For the rest, led by the United States, "
   f"the sample holds too few products for weighting to apply, and accuracy there remains unestimated.")
E2(_s, "A formal subgroup fairness audit, across markets and product categories, was not undertaken in this "
       "feasibility step and is planned for the full study.",
   "Accuracy is reported by market, food group, and grade (Table S6), but a formal subgroup fairness audit was "
   "not undertaken in this feasibility step and is planned for the full study.")
E2("The preliminary evidence supports a defined program of further work",
   "; inverse-probability weighting and stratified, subgroup-resolved transportability analysis to address the "
   "declared-FVL selection bias;",
   "; independently verified FVL values for products of the markets the declared-FVL set does not represent, "
   "to estimate accuracy where reweighting cannot;")
E2("Supplementary Materials: The following supporting information can be downloaded",
   "grouped cross-validation; Data S1:",
   "grouped cross-validation; Table S6: Grade-recovery accuracy by food group, market, and reference grade, and "
   "reweighted to the products without a declared FVL value and against a reference sample of such products; Data S1:")

# ---- comment 9: reference sample of products without a declared FVL value -------------------
VR, VS_ = J("verification_results.json"), J("verification_sample.json")
_vd, _vs = VR["fvl_dependent"], VR["zero_sensitive"]
_vsu, _vun = VR["supported_market"], VR["unsupported_market"]
_w = lambda R, arm: R[arm]["weighted"]
_dd = lambda R, arm: R[f"Two-stage model minus {arm}"]
_wci = lambda r: f"{f3(r['est'])} (95% CI {f3(r['lo'])}-{f3(r['hi'])})"
_dci = lambda r: f"{sg3(r['est'])}, 95% CI {sg3(r['lo'])} to {sg3(r['hi'])}"
_dcp = lambda r: f"{sg3(r['est'])} (95% CI {sg3(r['lo'])} to {sg3(r['hi'])})"
_nrep = sum(g["main_not_verifiable"] for g in VR["replacements"].values())
_ag, _pa = VR["agreement"], VR["population_accuracy"]
assert _dd(_vd, _OE)["hi"] < 0 < _dd(_vd, _ZS)["hi"] and _dd(_vd, _ZS)["lo"] < 0.005

NEWP.append((2, "Performance in the population the method is meant for was examined",
  f"A reference sample of products without a declared FVL value was also drawn, from a seeded random pool of "
  f"{c(VS_['pool_n'])} products of that population. The {c(VS_['pool_fvl_dependent_n'])} "
  f"({p1(VS_['pool_fvl_dependent_share'])}%) whose grade depends on the FVL value were divided into four strata: "
  f"markets represented in the modeling sample or not, crossed with a predicted FVL value of at most 40% or above "
  f"it. From each stratum, {list(VS_['strata'].values())[0]['main']} products were drawn, with reserves "
  f"replacing products without a usable ingredient statement. The reference FVL value was determined from the "
  f"recorded ingredient statement under the 2023 definition, following a written protocol archived with the "
  f"code. It was determined in two independent passes by a generative AI tool (Section 2.1), each blinded to "
  f"the other pass, to the model, and to the operator's estimate. Values that differed in FVL point band or by "
  f"more than 10 points were adjudicated in a third review. The model predictions were held in a key whose "
  f"hash was recorded before any reference value was determined. Accuracy was weighted to the FVL-dependent "
  f"products of the target population, with a stratified bootstrap of {c(IP['bootstrap'])} resamples."))

NEWP.append((2, "Reweighting to all",
  f"On the reference sample, {_nrep} of the {VS_['n_main']} drawn products had no usable ingredient statement "
  f"and were replaced from the reserves. The two passes agreed closely (intraclass correlation "
  f"{f3(_ag['icc_2_1'])}; same FVL point band for {p1(_ag['band_agreement'])}% of products), and "
  f"{_ag['adjudicated_n']} products were adjudicated. Of the {VR['n_verified']} products, "
  f"{VR['reference_zero_n']} had a reference value of 0 and {VR['reference_band']['3']} a value above 80. "
  f"Weighted to the FVL-dependent products of the target population, the grade accuracy of the two-stage model "
  f"was {_wci(_w(_vd, _M))}. Zero substitution reached {f3(_w(_vd, _ZS)['est'])} (difference "
  f"{_dci(_dd(_vd, _ZS))}), and the operator's estimate {f3(_w(_vd, _OE)['est'])} (difference "
  f"{_dci(_dd(_vd, _OE))}). The advantage over zero substitution was {_dcp(_dd(_vsu, _ZS))} in the markets "
  f"represented in the modeling sample and {_dcp(_dd(_vun, _ZS))} in the others. The mean absolute error of the "
  f"predicted FVL value was {f1(_vd['fvl_mae'])} points, against {f1(_vd['fvl_mae_operator'])} for the "
  f"operator's estimate. Counting the FVL-invariant products as correct, accuracy across all products without "
  f"a declared value was {f3(_pa['est'])} for the two-stage model, {f3(_pa[_ZS]['est'])} for zero substitution, "
  f"and {f3(_pa[_OE]['est'])} for the operator's estimate. The reference is read from the same ingredient "
  f"statement as the operator's estimate, which may favor that estimate. Even so, the advantage measured on "
  f"declared values did not carry over to products without one."))

E2(_s, "and accuracy there remains unestimated.",
   f"and accuracy there remains unestimated. A reference sample of products without a declared value was "
   f"valued from the recorded ingredient statement by a generative AI tool, not from package photographs by "
   f"human raters. On it, the two-stage model was less accurate than the operator's estimate and only marginally "
   f"more accurate than zero substitution (Section 3.5).")

# ---- comment 9: abstract and conclusions restated with the reference-sample result ----------
_v2 = lambda arm: f2(_w(_vd, arm)["est"])
E2(AB, "The Nutri-Score grade (A-E) cannot be applied across food-composition databases, as most records lack",
   "The Nutri-Score grade (A-E) cannot be computed for most food-composition records, which lack")
E2(AB, f"A direct classifier led in that subgroup ({f2(D3['acc_s'])}) but trailed overall ({f2(D3['acc'])}). "
       f"With realistic nutrient gaps, overall accuracy fell to {f2(REAL[2]['acc'])}.",
   f"Realistic nutrient gaps lowered overall accuracy to {f2(REAL[2]['acc'])}. In {VR['n_verified']} FVL-absent "
   f"products, accuracy against ingredient-derived references was {_v2(_M)}, vs {_v2(_ZS)} at zero FVL and "
   f"{_v2(_OE)} for the operator's estimate.")
E2(AB, "of zero-FVL grades, of unverifiable correctness.", "of zero-FVL grades (correctness unverifiable).")
E2(AB, "Label nutrients and ingredient text can recover the grade when only FVL is missing; FoodData "
       "Central has the required fields but no FVL reference.",
   "Nutrients and ingredient text recovered the grade where FVL was declared, but not better than the "
   "operator's estimate where it was not.")
_cc = "A transparent, provenance-aware grade-estimation model showed feasibility"
E2(_cc, "where a direct grade model degraded less. ",
   f"where a direct grade model degraded less. That feasibility rests on products with a declared FVL value. "
   f"On a reference sample of products without one, valued from the ingredient statement, the advantage over "
   f"zero substitution was marginal ({_v2(_M)} against {_v2(_ZS)}), and the operator's ingredient-based "
   f"estimate was more accurate ({_v2(_OE)}). ")
E2(_cc, "Completion of the planned multimodal model, bias-corrected transportability analysis, and calibrated "
        "external validation will determine",
   "Completion of the planned multimodal model, verification of the FVL value against package information "
   "for products without a declared value, and calibrated external validation will determine")

C10_START = len(EDITS)   # first edit of Reviewer 2, comment 10 (read by the response letter)
# ---- Reviewer 2, comment 10: population-level results first, outcome-defined subgroup, per-grade metrics ----
PG = J("per_grade_metrics.json")
_pa, _pd_ = PG["all"], PG["fvl_dependent"]
_Dd = SD["deltas"]["Full model (two-stage) minus Category-mean imputation"]
_Da = SA["deltas"]["Full model (two-stage) minus Category-mean imputation"]
_rec = lambda R, g, a="Two-stage model": R["grades"][g][a]["recall"]
_mf = lambda R, a: R["macro_f1"][a]["est"]
_mfd = lambda R: R["macro_f1_difference_vs_category_mean"]
_ed = lambda R: R["error_direction"]["Two-stage model"]
_lowest = min(_pd_["grades"], key=lambda g: _rec(_pd_, g))
assert _lowest in ("A", "B")

E2("Missingness was treated as the substance of the task",
   "as an estimate below the true value lies inside the band the true value already occupies.",
   "as an estimate below the true value lies inside the band the true value already occupies. The FVL-sensitive "
   "subgroup is defined by the reference FVL value, "
   "the quantity the model replaces, and so cannot be identified when the method is used. It is an analytic "
   "stratum that locates where the methods differ, not a population to which an estimate applies. The "
   "FVL-dependent products, by contrast, can be identified from the nutrient panel and category alone, by "
   "scoring each product at FVL values of 0 and 100. Results for all products and for the FVL-dependent "
   "products are therefore the ones that describe the method in use, and are reported first. Per-grade "
   "recall, precision, and F1, with the macro-averaged F1 across the five grades, were also reported (Table S7).")
E2("Zero substitution already misgraded", "Within that subgroup, the gradient-boosted ML model recovered",
   f"Across all {c(N_TE)} held-out products, the two-stage model was more accurate than the strongest "
   f"deterministic baseline, category-mean imputation ({f3(A(SA, ARMS[4])['acc'])} against "
   f"{f3(A(SA, ARMS[2])['acc'])}; difference {sg3(_Da['delta'])}, 95% CI {sg3(_Da['lo'])} to "
   f"{sg3(_Da['hi'])}). Across the {c(SD['n'])} FVL-dependent products, which can be identified without the FVL "
   f"value, it reached {f3(A(SD, ARMS[4])['acc'])} against {f3(A(SD, ARMS[2])['acc'])} (difference "
   f"{sg3(_Dd['delta'])}, 95% CI {sg3(_Dd['lo'])} to {sg3(_Dd['hi'])}). Within the FVL-sensitive subgroup, "
   f"which is defined by the reference value and cannot be identified in use, the gradient-boosted ML model "
   f"recovered")
E2("A SHAP (Shapley additive explanations) analysis of the full model",
   "fewer than 1% of held-out test products were misgraded by more than one grade (Figure 6).",
   f"fewer than 1% of held-out test products were misgraded by more than one grade (Figure 6). By reference "
   f"grade (Table S7), the recall of the two-stage model on the held-out test set ranged from "
   f"{f3(min(_rec(_pa, g) for g in _pa['grades']))} for grade {min(_pa['grades'], key=lambda g: _rec(_pa, g))} "
   f"to {f3(max(_rec(_pa, g) for g in _pa['grades']))} for grade {max(_pa['grades'], key=lambda g: _rec(_pa, g))}, "
   f"and the macro-averaged F1 was {f3(_mf(_pa, 'Two-stage model'))} against "
   f"{f3(_mf(_pa, 'Category-mean imputation'))} for category-mean imputation. Among the FVL-dependent products, "
   f"recall was lowest for grade {_lowest} ({f3(_rec(_pd_, _lowest))}), and the macro-averaged F1 was "
   f"{f3(_mf(_pd_, 'Two-stage model'))} against {f3(_mf(_pd_, 'Category-mean imputation'))} (difference "
   f"{sg3(_mfd(_pd_)['est'])}, 95% CI {sg3(_mfd(_pd_)['lo'])} to {sg3(_mfd(_pd_)['hi'])}).")
E2("The FVL-sensitive subgroup comprises products for which the grade from the true FVL value differs",
   "differs from the grade computed with zero FVL.",
   "differs from the grade computed with zero FVL; it is defined by the reference value and cannot be "
   "identified in use.")
E2("The present study established a reproducible, leakage-aware framework",
   "Third, within the FVL-sensitive subgroup, a gradient-boosted ML model",
   f"Third, across all held-out products and across the FVL-dependent products, which can be identified "
   f"without the FVL value, the two-stage model was more accurate than deterministic imputation "
   f"({sg3(_Da['delta'])} and {sg3(_Dd['delta'])}); within the FVL-sensitive subgroup, an outcome-defined "
   f"stratum, a gradient-boosted ML model")
E2(AB, f"among the {c(N_S)} products misgraded at zero FVL, {f2(RF['acc'])} vs {f2(RC['acc'])} "
       f"({sg2(RD['acc'])}, CI {f2(RD['acc_lo'])}-{f2(RD['acc_hi'])}), persisting on non-French products and "
       f"held-out brands.",
   f"among the {c(SD['n'])} products whose grade the FVL value can change, identifiable without it, "
   f"{f2(A(SD, ARMS[4])['acc'])} vs {f2(A(SD, ARMS[2])['acc'])} ({sg2(_Dd['delta'])}, CI {f2(_Dd['lo'])}-"
   f"{f2(_Dd['hi'])}).")
E2("Supplementary Materials: The following supporting information can be downloaded",
   "against a reference sample of such products; Data S1:",
   "against a reference sample of such products; Table S7: Per-grade recall, precision, and F1 of grade "
   "recovery; Data S1:")

# ---------------------------------------------------------------------------------------------
# Reviewer 2, comment 11: entered status inferred from tags; label noise quantified by a record
# check of 250 entered values (entered_value_check_*.py) and by noise injection (noise_sensitivity.py)
# ---------------------------------------------------------------------------------------------
C11_START = len(EDITS)   # first edit of Reviewer 2, comment 11 (read by the response letter)
q1 = lambda x: f"{x:.1f}"                     # value already in percent or points
EC = J("entered_value_check.json")
NS = J("noise_sensitivity.json")
_ec, _ecd, _eo = EC["entered_vs_reference"]["all"], EC["entered_vs_reference"]["fvl_dependent"], EC["operator_vs_reference"]["all"]
assert _ec["grade_differs"] == _ecd["grade_differs"], "every grade change lies among FVL-dependent records"
_ns, _nc = NS["scenarios"], NS["clean"]
_m = lambda sc, part, k="model": _ns[sc][part]["fvl_dependent"][k]["mean"]
_rc = lambda sc: 100 * _ns[sc]["reference_grade_changed"]["mean"]
_dall = [_ns[s][p]["fvl_dependent"]["model_minus_category_mean"]["mean"] for s in _ns for p in ("train", "test", "both")]
_dmin, _dmax = min(_dall), max(_dall)
assert min(_ns[s][p]["fvl_dependent"]["model_minus_category_mean"]["lo"] for s in _ns for p in ("train", "test", "both")) > 0
NOISE_RESULTS = (
  f" In the noise-injection analysis, refitting on training values with Gaussian error of SD 20 points changed "
  f"FVL-dependent accuracy from {f3(_nc['fvl_dependent']['model'])} to {f3(_m('gauss20', 'train'))}. Perturbing the "
  f"reference values instead, at an SD of 10 points, changed {q1(_rc('gauss10'))}% of held-out reference grades "
  f"and gave a measured FVL-dependent accuracy of {f3(_m('gauss10', 'test'))}. Imposing the record-check "
  f"differences on both partitions changed {q1(_rc('empirical'))}% of reference grades. The FVL-dependent "
  f"advantage over category-mean imputation was then {sg3(_m('empirical', 'both', 'model_minus_category_mean'))}, "
  f"against {sg3(_nc['fvl_dependent']['model_minus_category_mean'])} without perturbation. Across all scenarios, "
  f"that advantage stayed between {sg3(_dmin)} and {sg3(_dmax)}, so label noise lowered absolute accuracy more "
  f"than it changed the comparison between methods.")
NOISE_LIMIT = (
  f" With noise of that size injected again, the FVL-dependent advantage over category-mean imputation was "
  f"{sg3(_m('empirical', 'both', 'model_minus_category_mean'))} (Table S8).")
E2("The provenance of the FVL value is central",
   "The term declared is therefore used here in that operational sense only:",
   "The status is inferred from these tags and was not verified against any manufacturer document. The term "
   "entered, rather than a term implying a declaration by the manufacturer, is therefore used here in that "
   "operational sense only:")
NEWP.append((2, "The extraction followed the operator's own computation field by field",
  f"Label noise in the entered value was quantified in two ways. First, {EC['n_drawn']} records drawn at random "
  f"from the modeling sample were checked against the recorded ingredient statement. The FVL value was "
  f"determined under the 2023 definition in two independent passes, blinded to the entered value and to the "
  f"operator's estimate. Records whose passes differed in FVL point band or by more than 10 points were "
  f"adjudicated. As for the reference sample of Section 2.5, the passes were made by a generative AI tool, not "
  f"from package photographs. Second, a noise-injection analysis perturbed the entered value in the training "
  f"partition, in the held-out partition, or in both, refitting the estimator whenever training values changed, "
  f"and repeated each scenario {NS['repetitions']} times. The scenarios were Gaussian error with a standard "
  f"deviation of 5, 10, or 20 points and rounding to the nearest ten. Further scenarios replaced 10% or 25% of "
  f"values by the operator's estimate or imposed the differences found in the record check (Table S8)."))
NEWP.append((2, "Transcription of a printed percentage does not account for the result",
  f"Label noise was also quantified directly, in {EC['n_drawn']} randomly drawn records (Table S8). The two "
  f"passes agreed (intraclass correlation {EC['agreement']['icc_2_1']:.3f}), and "
  f"{EC['agreement']['adjudicated_n']} records were adjudicated. The entered value lay a mean of "
  f"{q1(_ec['mean_abs_diff'])} points from the value the ingredient statement supports (median "
  f"{q1(_ec['median_abs_diff'])}; correlation {_ec['pearson_r']:.2f}). Of the entered values, "
  f"{q1(_ec['within_10_pct'])}% were within 10 points of it, {q1(_ec['diff_25_or_more_pct'])}% were 25 points "
  f"or more apart, and {q1(_ec['same_band_pct'])}% fell in the same FVL point band. The grade computed from the "
  f"entered value differed from the grade of the checked value for {_ec['grade_differs']} records "
  f"({q1(_ec['grade_differs_pct'])}%, 95% CI {q1(_ec['grade_differs_wilson'][0])}-"
  f"{q1(_ec['grade_differs_wilson'][1])}), {_ec['grade_entered_more_favorable']} more favorable and "
  f"{_ec['grade_entered_less_favorable']} less favorable. All were among the {_ecd['n']} FVL-dependent records "
  f"({q1(_ecd['grade_differs_pct'])}%). The operator's estimate, read from the same statement, gave a different "
  f"grade for {q1(_eo['grade_differs_pct'])}%." + NOISE_RESULTS))
E2("Several caveats specific to the data and the target grade also apply",
   "It can be verified only for its source and internal consistency, not against the physical product.",
   f"It can be verified for its source, its internal consistency, and its agreement with the ingredient "
   f"statement, but not against the physical product. Checked against the statement, the entered value "
   f"changed the grade of {q1(_ec['grade_differs_pct'])}% of randomly drawn records (Table S8)." + NOISE_LIMIT)
E2("Supplementary Materials: The following supporting information can be downloaded",
   "Table S7: Per-grade recall, precision, and F1 of grade recovery; Data S1:",
   "Table S7: Per-grade recall, precision, and F1 of grade recovery; Table S8: Label noise in the entered "
   "FVL value: record check and noise-injection sensitivity analysis; Data S1:")

# ---------------------------------------------------------------------------------------------
# Reviewer 2, comment 12: repeated and nested grouped cross-validation; linear and multilingual-
# embedding comparators (embed_ingredients.py, cv_comparators.py, Table S9)
# ---------------------------------------------------------------------------------------------
C12_START = len(EDITS)   # first edit of Reviewer 2, comment 12 (read by the response letter)
CVR = J("cv_comparators.json")
_TS, _LT, _EL, _EB, _DL = ("Two-stage gradient boosting (reported)", "Linear, TF-IDF", "Multilingual embedding, linear",
                           "Multilingual embedding, boosting", "Direct linear classifier")
_CMN, _OPE = "Category-mean imputation", "Operator estimate"
_cv = lambda sch, a, k="fvl_dependent": CVR["repeated"][sch][a][k]["mean"]
_spread = max(CVR["repeated"][s][a]["fvl_dependent"]["max"] - CVR["repeated"][s][a]["fvl_dependent"]["min"]
              for s in CVR["repeated"] for a in (_TS, _LT, _EL, _EB, _DL))
_tune = {a: CVR["nested"][a]["tuned"]["fvl_dependent"] - CVR["nested"][a]["untuned_same_folds"]["fvl_dependent"]
         for a in CVR["nested"]}
# the reported model is the most accurate fitted arm under both schemes
assert all(_cv(s, _TS) > _cv(s, a) for s in CVR["repeated"] for a in (_LT, _EL, _EB, _DL, _CMN))
assert _cv("brand-grouped", _TS) < _cv("brand-grouped", _OPE) < _cv("product-level", _TS)
# The embedding model is cited in the notes to Table S9 rather than in the reference list, whose numbering
# follows first citation and would otherwise shift references 23 to 45.
E2("A gradient-boosted decision-tree regressor (LightGBM) predicted the FVL value",
   "therefore, the reported performance reflects an untuned configuration.",
   "therefore, the reported performance reflects an untuned configuration. Whether tuning would change it was "
   "examined by nested cross-validation (Section 2.5).")
NEWP.append((2, "A gradient-boosted decision-tree regressor (LightGBM) predicted the FVL value",
  f"Linear and multilingual-embedding comparators were also fitted. A ridge regression used the same features, the "
  f"standardized nutrients and the TF-IDF features. Two further comparators replaced the TF-IDF features by a "
  f"sentence embedding of the ingredient statement from a pretrained multilingual model "
  f"(paraphrase-multilingual-MiniLM-L12-v2 of the Sentence-Transformers library; 384 dimensions; no fine-tuning; "
  f"Table S9), fitted by ridge regression or "
  f"by gradient boosting. A multinomial logistic regression on the standardized nutrients, the TF-IDF features, and "
  f"the category flags predicted the grade directly. These comparators were evaluated by the repeated and nested "
  f"cross-validation of Section 2.5."))
NEWP.append((2, "Closely related products were examined because a product-level split",
  f"The single split and the untuned configuration were also checked by repeated and nested cross-validation "
  f"(Table S9). Five-fold cross-validation was repeated {CVR['repeats']} times with different seeds, with "
  f"product-level folds stratified by reference grade and with brand-grouped folds. Every arm, including the "
  f"text vocabulary, the scaler, and the category means, was refitted on the training folds only. In nested "
  f"cross-validation, a brand-grouped {CVR['inner_folds']}-fold inner loop within each brand-grouped outer training "
  f"set selected the hyperparameters of each fitted arm by FVL-dependent accuracy. The selected configuration was "
  f"then refitted and scored on the outer fold."))
NEWP.append((2, "Closely related products were common across the reported partition",
  f"Repeated cross-validation gave the same ordering of the fitted methods (Table S9). Under brand-grouped folds, "
  f"FVL-dependent accuracy was {f3(_cv('brand-grouped', _TS))} for the two-stage model, "
  f"{f3(_cv('brand-grouped', _EB))} for gradient boosting on the multilingual embedding, "
  f"{f3(_cv('brand-grouped', _LT))} for ridge regression on the same features, and "
  f"{f3(_cv('brand-grouped', _CMN))} for category-mean imputation. Ridge regression on the embedding reached "
  f"{f3(_cv('brand-grouped', _EL))}, and the direct linear classifier {f3(_cv('brand-grouped', _DL))}. Across "
  f"repetitions, FVL-dependent accuracy varied by at most {f3(_spread)} for any fitted method. Brand grouping "
  f"lowered the two-stage model from {f3(_cv('product-level', _TS))} under product-level folds, below the "
  f"{f3(_cv('brand-grouped', _OPE))} of the operator's estimate, which is not fitted to these data. Nested tuning "
  f"changed FVL-dependent accuracy by {sg3(_tune[_TS])} for the two-stage model and by at most "
  f"{sg3(max(_tune.values()))} for any fitted method."))
E2("The mapping of external product categories to the Nutri-Score sub-tables is approximate",
   "checked by product-level and grouped cross-validation but not by nested resampling.",
   "checked by repeated and nested cross-validation (Table S9). With brands held out, the model was less "
   "accurate than the operator's estimate.")
E2("Supplementary Materials: The following supporting information can be downloaded",
   "record check and noise-injection sensitivity analysis; Data S1:",
   "record check and noise-injection sensitivity analysis; Table S9: Repeated and nested cross-validation with "
   "linear and multilingual-embedding comparators; Data S1:")

# ---------------------------------------------------------------------------------------------
# Reviewer 2, comment 13: the operator's ingredient-based estimator as the incumbent -- FVL MAE,
# accuracy, and QWK on every evaluation (operator_paired_comparison.py, verification_analysis.py,
# Table S10, operator rows in Tables 3 and 4); contribution reframed, as the incumbent is not beaten
# ---------------------------------------------------------------------------------------------
C13_START = len(EDITS)   # first edit of Reviewer 2, comment 13 (read by the response letter)
_HP, _PC, _BC = (OPC["paired"][k] for k in ("held-out test set", "product-level cross-validation",
                                            "brand-grouped cross-validation"))
_RQ = VR["fvl_dependent"]["qwk_weighted"]
_ci3 = lambda lo, hi: f"95% CI {sg3(lo)} to {sg3(hi)}"
_s1 = lambda x: ("+" if x >= 0 else "-") + f"{abs(x):.1f}"
_INC = 100 * SF["provenance_counts"]["estimate_from_ingredients"] / sum(SF["provenance_counts"].values())
# what the text below states
assert all(_X[p]["delta_ci"][0] > 0 for _X in (_HP, _PC) for p in ("all", "fvl_dependent"))
assert _BC["fvl_dependent"]["delta_ci"][0] < 0 < _BC["fvl_dependent"]["delta_ci"][1]
assert _BC["fvl_dependent"]["qwk_diff_ci"][0] < 0 < _BC["fvl_dependent"]["qwk_diff_ci"][1]
assert all(_X[p]["mae_diff_ci"][1] < 0 for _X in (_HP, _PC) for p in ("all", "fvl_dependent", "fvl_sensitive"))
assert PB["mae_diff_ci"][1] < 0 and _BC["fvl_sensitive"]["mae_diff_ci"][1] < 0 and _BC["fvl_dependent"]["mae_diff_ci"][0] < 0 < _BC["fvl_dependent"]["mae_diff_ci"][1]
assert _BC["fvl_dependent"]["operator_only"] > _BC["fvl_dependent"]["model_only"]
assert _dd(_vd, _OE)["hi"] < 0 and _RQ["model minus operator"]["lo"] < 0 < _RQ["model minus operator"]["hi"]
assert _vd["fvl_mae_operator"] < _vd["fvl_mae"]
# the held-out values in Section 3.3 are those of the product-level bootstrap of operator_estimate_baseline.py;
# they are restated from the cluster bootstrap that Section 3.3 already uses for the paired comparison
assert abs(oal["acc_operator"] - _HP["all"]["acc_operator"]) < 1e-12 and abs(oal["fvl_mae_operator"] - _HP["all"]["mae_operator"]) < 1e-9
_NP2 = "The operator's own ingredient-based estimate, computed by the operator from the same"
E2(_NP2,
   f"by {sg3(oal['delta'])} overall (95% CI {sg3(oal['delta_ci'][0])} to {sg3(oal['delta_ci'][1])}) and by "
   f"{sg3(odp['delta'])} across the FVL-dependent population (95% CI {sg3(odp['delta_ci'][0])} to "
   f"{sg3(odp['delta_ci'][1])}); within the FVL-sensitive subgroup the difference, "
   f"{f3(osn['acc_model'])} against {f3(osn['acc_operator'])} ({sg3(osn['delta'])}, 95% CI "
   f"{sg3(osn['delta_ci'][0])} to {sg3(osn['delta_ci'][1])}), did not exclude the null.",
   f"by {sg3(_HP['all']['delta'])} overall ({_ci3(*_HP['all']['delta_ci'])}) and by "
   f"{sg3(_HP['fvl_dependent']['delta'])} across the FVL-dependent population ({_ci3(*_HP['fvl_dependent']['delta_ci'])}); "
   f"within the FVL-sensitive subgroup the difference, {f3(_HP['fvl_sensitive']['acc_model'])} against "
   f"{f3(_HP['fvl_sensitive']['acc_operator'])} ({sg3(_HP['fvl_sensitive']['delta'])}, "
   f"{_ci3(*_HP['fvl_sensitive']['delta_ci'])}), did not exclude the null. By QWK, the differences were "
   f"{sg3(_HP['all']['qwk_diff'])} overall ({_ci3(*_HP['all']['qwk_diff_ci'])}), "
   f"{sg3(_HP['fvl_dependent']['qwk_diff'])} across the FVL-dependent population "
   f"({_ci3(*_HP['fvl_dependent']['qwk_diff_ci'])}), and {sg3(_HP['fvl_sensitive']['qwk_diff'])} within the "
   f"FVL-sensitive subgroup ({_ci3(*_HP['fvl_sensitive']['qwk_diff_ci'])}; Tables 3 and 4).")
E2("A gradient-boosted decision-tree regressor (LightGBM) predicted the FVL value",
   "power reported alongside.",
   "power reported alongside. The paired difference in QWK was estimated in the same bootstrap, and the "
   "reference sample of Section 2.5 extended the comparison to products without an entered value (Table S10).")
_bd, _rm = _BC["fvl_dependent"], VR["fvl_dependent"]
NEWP.append((2, "The comparison with the operator's estimate was also made product by product",
  f"Table S10 brings the comparison with the operator's estimator together by FVL MAE, accuracy, and QWK. Under "
  f"brand-grouped cross-validation, the two were equally accurate by QWK across the FVL-dependent products, "
  f"{f3(_bd['qwk_model'])} against {f3(_bd['qwk_operator'])} (difference {sg3(_bd['qwk_diff'])}, "
  f"{_ci3(*_bd['qwk_diff_ci'])}). Grade accuracy was {f3(_bd['acc_model'])} against {f3(_bd['acc_operator'])} "
  f"({sg3(_bd['delta'])}, {_ci3(*_bd['delta_ci'])}). By the exact McNemar test, which ignores the clustering of "
  f"related products, the operator's estimate alone was correct for more products, {_bd['operator_only']} against "
  f"{_bd['model_only']} (p = {_bd['mcnemar_exact_p']:.3f}). The two were equally close to the entered value, "
  f"with an FVL MAE of {f1(_bd['mae_model'])} against {f1(_bd['mae_operator'])} points (difference "
  f"{_s1(_bd['mae_diff'])}, 95% CI {_s1(_bd['mae_diff_ci'][0])} to {_s1(_bd['mae_diff_ci'][1])}). On the reference sample "
  f"of products without an entered value, the operator's estimate was more accurate and closer to the "
  f"reference value (Section 3.5). The QWK there was "
  f"{f3(_RQ['op_grade']['est'])} against {f3(_RQ['grade_from_model']['est'])} (model minus operator "
  f"{sg3(_RQ['model minus operator']['est'])}, {_ci3(_RQ['model minus operator']['lo'], _RQ['model minus operator']['hi'])}). "
  f"Outside a product-level split, the reported estimator therefore did not recover the grade better than the "
  f"operator's estimator."))
ADDROWS.append((2, 3, "Full model (text and nutrients)",
                ["Operator's ingredient-based estimate", f1(_HP["all"]["mae_operator"]), f2(_HP["all"]["acc_operator"]),
                 f2(_HP["all"]["qwk_operator"]), f2(_HP["fvl_sensitive"]["acc_operator"]),
                 f2(_HP["fvl_sensitive"]["qwk_operator"])]))
ADDROWS.append((2, 4, "Full model (two-stage)",
                ["Operator's ingredient-based estimate"] + [f3(_HP[p]["acc_operator"]) for p in
                 ("fvl_sensitive", "overestimation_exposed", "fvl_invariant", "fvl_dependent", "all")]))
assert f3(_HP["fvl_dependent"]["acc_model"]) == f3(A(SD, ARMS[4])["acc"])   # same held-out products as Table 4
# ---- reframing
E2(AB, "Nutrients and ingredient text recovered the grade where FVL was declared, but not better than the "
       "operator's estimate where it was not.",
   "Nutrients and ingredient text recovered the grade, but no better than the operator's estimate for unseen "
   "brands or products without entered FVL.")
E2("The present study, therefore, had three aims",
   "The third was to evaluate grade-recovery accuracy against deterministic imputation baselines, including",
   f"The third was to evaluate grade-recovery accuracy against deterministic imputation baselines and against "
   f"the incumbent, the operator's own ingredient-based FVL estimator, which supplies the FVL value scored for "
   f"{f1(_INC)}% of the database's products (Table 2), including")
E2("The present study, therefore, had three aims",
   "Reporting followed the Transparent Reporting",
   "A learned estimator adds value only where it improves on that incumbent. Reporting followed the "
   "Transparent Reporting")
E2(PF, "and the advantage persisted under geographic transport.",
   "and the advantage persisted under geographic transport. Against the operator's own ingredient-based "
   "estimator, however, the advantage was small and held only under a product-level split. With brands held "
   "out, the model was not more accurate, and on products without an entered value the operator's estimate was more "
   "accurate (Table S10).")
E2("A label-only grade-estimation method is most useful where the FVL value is unavailable",
   "in products whose FVL content is decisive for the grade.",
   "in products whose FVL content is decisive for the grade. It does not recover the grade better than the "
   "operator's own ingredient-based estimate, which should therefore be preferred wherever that estimate can "
   "be computed. The learned estimator is a candidate only for records that the operator's estimator cannot "
   "process, a setting the present data do not evaluate.")
E2("A label-only grade-estimation method is most useful where the FVL value is unavailable",
   "the contribution is a transparent, transportable estimation method and a preliminary feasibility "
   "assessment.",
   "the contribution is a provenance-aware evaluation design, a benchmark for ingredient-based FVL estimators, "
   "and a preliminary feasibility assessment, rather than an estimator that supersedes the operator's.")
E2(_cc, f"the operator's ingredient-based estimate was more accurate ({_v2(_OE)}).",
   f"the operator's ingredient-based estimate was more accurate ({_v2(_OE)}). With brands held out, the model "
   f"was no more accurate than that estimate either. The contribution is therefore a provenance-aware "
   f"evaluation design and benchmark, not an estimator that improves on the operator's.")
E2("The preliminary evidence supports a defined program of further work",
   "a multimodal model that jointly encodes ingredient text and the available nutrients;",
   "a multimodal model that jointly encodes ingredient text and the available nutrients and takes the "
   "operator's estimate as an input, so that the incumbent is extended rather than replaced;")
E2(_NP2, "measurable across the FVL-dependent population", "measurable in accuracy across the FVL-dependent population")
E2("A label-only grade-estimation method is most useful where the FVL value is unavailable",
   "That result applies to records whose nutrient panel", "The advantage over deterministic substitution applies to "
   "records whose nutrient panel")
E2("The FVL-sensitive subgroup comprises products for which the grade from the true FVL value differs",
   "it is defined by the reference value and cannot be identified in use.",
   "it is defined by the reference value and cannot be identified in use. The operator's ingredient-based "
   "estimate is the FVL value stored by the database operator, not fitted to these data, and passed to the same "
   "scorer (Section 2.4).")
assert f3(_HP["fvl_invariant"]["acc_operator"]) == "1.000"
E2("Values are exact-match accuracy against the reference grade.",
   "equals the reference grade.",
   "equals the reference grade. The operator's ingredient-based estimate passes through the same scorer and "
   "therefore also scores 1.000 in the FVL-invariant stratum.")
E2("Supplementary Materials: The following supporting information can be downloaded",
   "linear and multilingual-embedding comparators; Data S1:",
   "linear and multilingual-embedding comparators; Table S10: Comparison with the operator's ingredient-based "
   "FVL estimator by FVL mean absolute error, accuracy, and quadratic weighted kappa; Data S1:")

# ---------------------------------------------------------------------------------------------
# Reviewer 2, comment 14: "External" removed from the title; FDC results labeled descriptive; the FDC
# barcodes that carry an entered FVL value in OFF reported one by one (fdc_overlap.py, Table S11)
# ---------------------------------------------------------------------------------------------
C14_START = len(EDITS)   # first edit of Reviewer 2, comment 14 (read by the response letter)
FO = J("fdc_overlap.json")
_fon = FO["records_with_nutrients"]
assert _fon["overlap_entered"] == FO["n"] and FO["adjudicated"] == 0
# what the text below states: on every gradable record, every method but zero substitution gave the grade of
# the entered value, and the checked value gave the same grade
_ge = FO["grade_equal_to_entered"]
assert _ge["model"] == _ge["operator_off"] == _ge["checked"] == FO["gradable"] > _ge["zero"]
assert FO["gradable_fiber_missing"] == 0
E2("Estimating the Nutri-Score Grade of Packaged Foods from Incomplete Label Data",
   "Development and External Data-Readiness Assessment", "Development and Data-Readiness Assessment")
E2("The present study, therefore, had three aims",
   "and an external-dataset feasibility assessment,", "and a descriptive data-readiness assessment of a second "
   "database,")
E2("The present study was a prediction-model development study",
   "with a preliminary external-dataset feasibility assessment,",
   "with a descriptive data-readiness assessment of a second database,")
E2("The present study was a prediction-model development study",
   "the development and external datasets were held separate", "the development dataset and FDC were held separate")
E2("The present study was a prediction-model development study",
   "An external-dataset feasibility assessment used", "A descriptive data-readiness assessment used")
E2("Missingness was treated as the substance of the task",
   "An external data-readiness assessment characterized", "A descriptive data-readiness assessment characterized")
E2("Missingness was treated as the substance of the task",
   "that is, disagreement with zero substitution rather than correction of it.",
   "that is, disagreement with zero substitution rather than correction of it. The FDC barcodes that also carry an "
   "entered FVL value in OFF, the only FDC products with an FVL reference, were reported one by one (Table S11). "
   "For each, the FVL value the FDC ingredient statement supports was determined in two blinded passes, as for "
   "the reference sample.")
E2("3.6. External data readiness", "External data readiness", "Data readiness of FoodData Central (descriptive)")
E2("FDC Branded Foods yielded 1,893,248 records",
   "FDC Branded Foods yielded 1,893,248 records",
   "The results in this section are descriptive: as FDC carries no FVL value, the section characterizes the data "
   "and the behavior of the estimator there, not its accuracy. FDC Branded Foods yielded 1,893,248 records")
E2("FDC Branded Foods yielded 1,893,248 records",
   "whereas only 0.01% appeared in the declared-FVL training set;",
   f"whereas only {_fon['overlap_entered']} ({100 * _fon['overlap_entered'] / _fon['distinct_barcodes']:.3f}%) "
   f"carried an entered FVL value in OFF, including {_fon['overlap_training_partition']} in the training partition;")
E2("FDC Branded Foods yielded 1,893,248 records",
   "can support a contamination-controlled external analysis", "can support a contamination-controlled "
   "cross-database analysis")
E2("FDC Branded Foods yielded 1,893,248 records",
   "and these overlap FDC for 23 barcodes.",
   f"and these overlap FDC for {FO['n']} barcodes (Table S11).")
NEWP.append((2, "FDC Branded Foods yielded 1,893,248 records",
  f"The {FO['n']} overlapping barcodes cannot serve as a validation set. In all, {FO['in_training_partition']} "
  f"were in the training partition, so the model had already been fitted to the entered values of those products. The most recent FDC "
  f"record carried a complete Nutri-Score nutrient panel for {FO['gradable']}, of which {FO['fvl_dependent']} were "
  f"FVL-dependent. On these {FO['gradable']}, the model estimate, the operator's estimate, and the value checked "
  f"against the FDC ingredient statement all gave the grade of the entered value, and zero substitution differed "
  f"for {FO['gradable'] - _ge['zero']} (Table S11). The two blinded passes differed by "
  f"{f1(FO['passes_mean_abs_diff'])} points on average, and none needed adjudication. Across all {FO['n']}, "
  f"the entered OFF value lay a mean of {f1(FO['fvl_mae_vs_checked']['entered_off'])} points from the checked "
  f"value and the operator's estimate {f1(FO['fvl_mae_vs_checked']['operator_off'])}. Part of that gap is "
  f"definitional: values entered for nut products follow the earlier definition, which counted nuts."))
E2("A label-only grade-estimation method is most useful where the FVL value is unavailable",
   "Second, the external-dataset feasibility assessment indicates",
   "Second, the descriptive FDC assessment indicates")
E2("The direction of the residual error also has implications",
   "On the external dataset every grade change", "On FDC every grade change")
E2(SL, "and the external analysis is a feasibility assessment rather than a complete validation.",
   "and the FDC analysis is descriptive rather than a validation.")
E2("Several caveats specific to the data and the target grade",
   "The external dataset, although geographically distinct,", "The FDC dataset, although geographically distinct,")
E2("Several caveats specific to the data and the target grade",
   "The mapping of external product categories", "The mapping of FDC product categories")
E2("Several caveats specific to the data and the target grade",
   "overlap FDC for 23 barcodes, far too few to estimate grade-recovery accuracy.",
   f"overlap FDC for {FO['n']} barcodes, far too few to estimate grade-recovery accuracy. Only "
   f"{FO['gradable']} carried a complete nutrient panel in FDC, and on these every method but zero substitution "
   f"gave the grade of the entered value (Table S11).")
E2("Supplementary Materials: The following supporting information can be downloaded",
   "accuracy, and quadratic weighted kappa; Data S1:",
   "accuracy, and quadratic weighted kappa; Table S11: FoodData Central barcodes with an entered FVL value in Open "
   "Food Facts; Data S1:")
E2("FDC Branded Foods yielded 1,893,248 records", "indicating that the external setting is",
   "indicating that the FDC setting is")
C14_END = len(EDITS)

# ---------------------------------------------------------------------------------------------
# Reviewer 2, comment 15: results by language of the ingredient statement, a language-transfer analysis
# with the multilingual embedding as the language-independent alternative (language_analysis.py,
# Table S12), and the language of the text features in the SHAP figure legend
# ---------------------------------------------------------------------------------------------
C15_START = len(EDITS)   # first edit of Reviewer 2, comment 15 (read by the response letter)
LA = J("language_analysis.json")
_LS = LA["composition"]["training_partition"]["share"]
_LH, _LB, _LGT = LA["held_out"], LA["brand_grouped_cv"], LA["language_transfer"]
_LEP, _LEB, _LV = LA["embedding_product-level"], LA["embedding_brand-grouped"], LA["vocabulary_coverage"]
_TFA, _EMA = "TF-IDF, boosting (reported)", "Multilingual embedding, boosting"
_ld = lambda x, a="Two-stage model": x["fvl_dependent"][a]
_lci = lambda d: f"{sg3(d['diff'])}, 95% CI {f3(d['lo'])} to {f3(d['hi'])}"
_mc = lambda l: _LH[l]["Two-stage model minus Category-mean imputation"]["fvl_dependent"]
_mo = lambda x: x["Two-stage model minus Operator estimate"]["fvl_dependent"]
_et = lambda x: x[f"{_EMA} minus {_TFA}"]["fvl_dependent"]
# what the text below states
assert all(_mc(l)["lo"] > 0 for l in ("fr", "es", "en"))
assert _ld(_LH["other"], "Operator estimate") > _ld(_LH["other"]) and _mo(_LH["other"])["lo"] < 0 < _mo(_LH["other"])["hi"]
assert _mo(_LB["es"])["hi"] < 0 and _mo(_LB["en"])["lo"] > 0
assert _ld(_LGT["es"], _TFA) < _ld(_LEB["es"], _TFA) and _ld(_LGT["es"], "Operator estimate") > _ld(_LGT["es"], _TFA)
assert _et(_LGT["es"])["lo"] < 0 < _et(_LGT["es"])["hi"]
assert _et(_LEP["all_languages"])["diff"] < 0 and _et(_LEB["all_languages"])["diff"] < 0
E2("Predictors were restricted to information realistically present",
   "content; translation was reserved for a sensitivity analysis in the full study.",
   "content. The vocabulary was fitted on the training partition, so its terms follow the languages of that "
   "partition (Section 3.5; Table S12).")
NEWP.append((2, "The single split and the untuned configuration were also checked by repeated and nested",
  "Accuracy was also reported by the language of the ingredient statement: French, Spanish, English, and the "
  "other languages together (Table S12). It was reported on the held-out test set and under brand-grouped "
  "cross-validation. A language-transfer analysis fitted the model on the products with a French statement "
  "alone and evaluated it on all others, so that the TF-IDF vocabulary held French terms only. In both "
  "settings, the TF-IDF features were also replaced by the multilingual sentence embedding of Section 2.4, "
  "which places statements in every language in one space. Machine translation of the statements was not "
  "performed; the embedding served as the language-independent alternative. Intervals came from the cluster "
  "bootstrap described above."))
NEWP.append((2, "Precision is reported as a product-level bootstrap of the evaluation partition",
  f"The reported vocabulary was fitted on a training partition whose statements were {p1(_LS['fr'])}% French, "
  f"{p1(_LS['es'])}% Spanish, and {p1(_LS['en'])}% English (Table S12). On the held-out test set, FVL-dependent "
  f"accuracy was {f3(_ld(_LH['fr']))} for French, {f3(_ld(_LH['es']))} for Spanish, {f3(_ld(_LH['en']))} for "
  f"English, and {f3(_ld(_LH['other']))} for the other languages (n = {_LH['other']['n_fvl_dependent']}). The "
  f"advantage over category-mean imputation held for French, Spanish, and English. In the other languages, "
  f"the operator's estimate scored {f3(_ld(_LH['other'], 'Operator estimate'))} ({_lci(_mo(_LH['other']))}). "
  f"With brands held out, the operator's estimate was more accurate for Spanish statements "
  f"({_lci(_mo(_LB['es']))}) and less accurate for English ones ({_lci(_mo(_LB['en']))}). Fitted on French "
  f"statements alone, the model reached an FVL-dependent accuracy of {f3(_ld(_LGT['es'], _TFA))} on Spanish "
  f"statements, against {f3(_ld(_LEB['es'], _TFA))} under brand-grouped cross-validation with every language "
  f"in training. The French vocabulary matched a median of {_LV['french_only_vocabulary']['es']['median_terms']:.0f} "
  f"terms in a Spanish statement, against {_LV['reported_vocabulary']['es']['median_terms']:.0f} for the "
  f"reported one. The multilingual embedding did not restore accuracy ({f3(_ld(_LGT['es'], _EMA))}; "
  f"{_lci(_et(_LGT['es']))}), and the operator's estimate reached {f3(_ld(_LGT['es'], 'Operator estimate'))}. "
  f"With every language in training, the embedding was slightly less accurate than TF-IDF "
  f"({sg3(_et(_LEP['all_languages'])['diff'])} product-level and {sg3(_et(_LEB['all_languages'])['diff'])} "
  f"brand-grouped). The text signal therefore depends on training statements in the same language, and the "
  f"multilingual embedding did not remove that dependence."))
E2("beeswarm for the full FVL-recovery model",
   "Abbreviations: FVL, fruit, vegetable, and legume; SHAP",
   "The text features are untranslated terms of the ingredient statement, mostly French: “eau” (water), "
   "“sucre” (sugar), “jus” (juice), “blé” (wheat), and “sel” (salt); “agua” is the Spanish for water, and “de” "
   "(of) and “café” (coffee) occur in both languages. Abbreviations: FVL, fruit, vegetable, and legume; SHAP")
E2(SL, "skewed toward European, higher-FVL products.",
   "skewed toward European, higher-FVL products. Its text features are also language-specific: fitted on "
   "French statements alone, the model lost accuracy on Spanish statements, and a multilingual embedding did "
   "not restore it (Table S12).")
E2("Supplementary Materials: The following supporting information can be downloaded",
   "with an entered FVL value in Open Food Facts; Data S1:",
   "with an entered FVL value in Open Food Facts; Table S12: Grade-recovery accuracy by language of the "
   "ingredient statement, with a multilingual-embedding sensitivity analysis; Data S1:")
C15_END = len(EDITS)

# ---------------------------------------------------------------------------------------------
# Reviewer 2, comment 16: direction of errors across the FVL-dependent population (fvl_error_direction.py),
# the missingness mechanism stated and a food-group-dependent variant, the hybrid rule evaluated
# (missingness_validation.py), Table S13; title and abstract aligned with FVL-only missingness
# ---------------------------------------------------------------------------------------------
C16_START = len(EDITS)   # first edit of Reviewer 2, comment 16 (read by the response letter)
ED16 = J("fvl_error_direction.json")
MV16 = J("missingness_validation.json")
_eh = ED16["held-out test set"]; _ebg = ED16["brand-grouped cross-validation"]
_edm = _eh["fvl_dependent"]["Two-stage model"]; _esm = _eh["fvl_sensitive"]["Two-stage model"]
_eem = _eh["overestimation_exposed"]["Two-stage model"]; _ebm = _ebg["fvl_dependent"]["Two-stage model"]
_HY = MV16["hybrid"]; _HT = _HY["selected_threshold"]
_ha = lambda k: _HY["arms"][k]
_hk = f"Hybrid, t = {_HT}"
_hb = lambda k: _HY["bootstrap"][k]
_ci16 = lambda d: f"{sg3(d['point'])}, 95% CI {sg3(d['ci'][0])} to {sg3(d['ci'][1])}"
_MG16 = MV16["mar_food_group"]
_mga = lambda k: _MG16["hybrid"]["arms"][k]
assert _MG16["hybrid"]["selected_threshold"] == _HT
assert all(v["ci"][0] > 0 for v in _MG16["hybrid"]["bootstrap"].values())
_es_less = round(_esm["less_favorable"]["est"] * _esm["n"])
_se = _edm["signed_fvl_error"]; _mf = _edm["more_minus_less_favorable"]
# what the text below states
assert _eem["less_favorable"]["est"] == 0 and _eem["misgraded"] == MECH["misgraded_by_full_model"]
assert _se["lo"] < 0 < _se["hi"] and _mf["hi"] < 0
assert _ebm["more_minus_less_favorable"]["hi"] < 0
assert _HT == 1 and all(_hb(k)["ci"][0] > 0 for k in _HY["bootstrap"])
assert _ha(_hk)["acc"] > max(_ha("Two-stage, trained augmented")["acc"], _ha("Direct, trained augmented")["acc"])
E2(AB, "A gradient-boosted model on nutrients and ingredient text",
   "A gradient-boosted model on complete nutrient panels and ingredient text")
E2(AB, "Realistic nutrient gaps lowered overall accuracy to", "Additional missing nutrients lowered accuracy to")
E2("The error mode in the overestimation-exposed stratum",
   "The error mode in the overestimation-exposed stratum is the one monotonicity predicts.",
   "The error mode in the overestimation-exposed stratum follows from how the stratum is defined.")
E2("The error mode in the overestimation-exposed stratum",
   "An FVL estimator applied to this stratum therefore carries a one-sided risk of grading products too "
   "generously, which zero substitution avoids only at the cost of being wrong throughout the FVL-sensitive "
   "subgroup.",
   f"Zero substitution grades every product of this stratum correctly, so an estimate can misgrade one only "
   f"by exceeding the entered value. In the FVL-sensitive subgroup the reverse holds: of the "
   f"{_esm['misgraded']} products the model misgraded there, {_es_less} received a less favorable grade. "
   f"Neither stratum alone shows the direction of the errors. Across all {c(_edm['n'])} FVL-dependent "
   f"products, the mean signed FVL error was {sg2(_se['est'])} points (95% CI {sg2(_se['lo'])} to "
   f"{sg2(_se['hi'])}). The estimate exceeded the entered value for {p1(_edm['share_over'])}% of these "
   f"products and fell below it for {p1(_edm['share_under'])}%. The model also moved "
   f"{p1(_edm['more_favorable']['est'])}% of these products to a more favorable grade and "
   f"{p1(_edm['less_favorable']['est'])}% to a less favorable one (difference {sg3(_mf['est'])}, 95% CI "
   f"{sg3(_mf['lo'])} to {sg3(_mf['hi'])}; Table S13). With brands held out, the shares were "
   f"{p1(_ebm['more_favorable']['est'])}% and {p1(_ebm['less_favorable']['est'])}%.")
E2("The direction of the residual error also has implications",
   "In the overestimation-exposed stratum, every misgraded product was moved to a more favorable grade, so an "
   "FVL estimator shifts errors toward leniency rather than distributing errors symmetrically.",
   "In the overestimation-exposed stratum, every misgraded product was moved to a more favorable grade, but "
   "that follows from how the stratum is defined. Across all FVL-dependent products, the errors of the model "
   "leaned the other way, toward less favorable grades, and the mean signed FVL error was close to zero "
   "(Section 3.3).")
E2("The direction of the residual error also has implications",
   "On FDC every grade change produced by an estimated FVL value was likewise toward a more favorable grade",
   "On FDC every grade change produced by an estimated FVL value was toward a more favorable grade")
E2("The direction of the residual error also has implications",
   "That asymmetry matters most when grades", "The direction of errors matters most when grades")
E2("The direction of the residual error also has implications",
   "a systematic drift toward favorable grades among estimated records would bias such comparisons in the "
   "direction of apparent improvement.",
   "a systematic drift in either direction among estimated records would bias such comparisons, toward "
   "apparent improvement or apparent decline.")
E2("Missingness was treated as the substance of the task",
   "so that the degradation reflects the observed pattern rather than an assumed mechanism,",
   "so that the degradation reflects the observed pattern; as the draw ignores the product, the mechanism is "
   "missing completely at random,")
E2("Missingness was treated as the substance of the task",
   "Results were reported overall and stratified by the number of withheld nutrients.",
   "Results were reported overall and stratified by the number of withheld nutrients. A sensitivity analysis "
   "drew each product's pattern from the distribution within its own first-level food group, so that "
   "missingness depended on the kind of product. A hybrid rule was also evaluated: the two-stage model when "
   "fewer than t nutrients are withheld, and the augmented direct classifier otherwise. The threshold t was "
   "selected by four-fold cross-validation within the training partition (Table S13).")
_HY16P = (f"A hybrid rule combines the two. Selected within the training partition, the threshold was a single "
          f"withheld nutrient: the two-stage model grades complete panels, and the augmented direct classifier "
          f"grades the rest. On the held-out test set, the hybrid reached an overall accuracy of "
          f"{f3(_ha(_hk)['acc'])}, against {f3(_ha('Two-stage, trained augmented')['acc'])} for the augmented "
          f"two-stage model ({_ci16(_hb('hybrid minus two-stage (trained augmented)'))}). Against the augmented "
          f"classifier alone ({f3(_ha('Direct, trained augmented')['acc'])}), the difference was "
          f"{_ci16(_hb('hybrid minus direct (trained augmented)'))} (Table S13). Its quadratic weighted kappa was "
          f"{f2(_ha(_hk)['qwk'])}, and {f1(100 * _ha(_hk)['off1'])}% of products were misgraded by more than one "
          f"grade. A threshold of two withheld nutrients gave {f3(_ha('Hybrid, t = 2')['acc'])}. With patterns drawn "
          f"within each product's food group, at least one nutrient was withheld from "
          f"{f1(_MG16['test_any_missing_pct'])}% of held-out products, against "
          f"{f1(_MG16['test_any_missing_pct_pooled'])}% with the pooled distribution. The hybrid again led, at "
          f"{f3(_mga(_hk)['acc'])} against {f3(_mga('Two-stage, trained augmented')['acc'])} for the augmented "
          f"two-stage model ({_ci16(_MG16['hybrid']['bootstrap']['hybrid minus two-stage (trained augmented)'])}) "
          f"and {f3(_mga('Direct, trained augmented')['acc'])} for the augmented classifier.")
NEWP.append((2, "Stratifying by the number of withheld nutrients locates the loss", _HY16P))
E2("A label-only grade-estimation method is most useful where the FVL value is unavailable",
   "is the better instrument.",
   f"is the better instrument. A hybrid that passes such records to the direct model recovered the grade for "
   f"{p1(_ha(_hk)['acc'])}% of held-out products under the database's missingness pattern (Section 3.8).")
E2("Supplementary Materials: The following supporting information can be downloaded",
   "with a multilingual-embedding sensitivity analysis; Data S1:",
   "with a multilingual-embedding sensitivity analysis; Table S13: Direction of the FVL and grade errors, and a "
   "hybrid of the two-stage model and the direct classifier under nutrient missingness; Data S1:")
C16_END = len(EDITS)

# ---------------------------------------------------------------------------------------------
# Reviewer 2, comment 17: deferrals to a "full study" replaced by what this report delivers or
# states; the untested calibrated confidence withdrawn from Section 4.3; Section 3.9 and Table 8
# moved to Table S14 (make_table_s14.py) with one paragraph left in the text; Section 2.3 no longer
# describes the excluded category feature among the predictors.
# ---------------------------------------------------------------------------------------------
C17_START = len(EDITS)   # first edit of Reviewer 2, comment 17 (read by the response letter)
_D17 = CF["deltas_vs_A0"]
E2("A category-level mean FVL feature was evaluated as a candidate predictor and excluded.",
   "A category-level mean FVL feature was evaluated as a candidate predictor and excluded. That feature is the "
   "mean declared FVL value of the training products sharing the product's leaf category, so the mean of a "
   "training category is taken over declared values that include the training product's own, and a training "
   "product therefore contributes to the feature it then receives, while a held-out or deployment product never "
   "does. The Results quantify that asymmetry, together with the effect of the leaf granularity, and shows that "
   "the feature adds no predictive value once the asymmetry is removed; the estimator reported throughout uses "
   "the nutrient vector and the ingredient text alone. The category mean is retained only as one of the "
   "deterministic imputation baselines, where it is a method under comparison rather than a predictor.",
   "No other predictor was used. The category mean of the FVL value is not a predictor; it serves only as one "
   "of the deterministic imputation baselines (Section 2.4), and its evaluation as a candidate predictor is "
   "summarized in Section 3.9.")
E2("will power external-validation estimates using established sample-size guidance",
   "and the full study will power external-validation estimates using established sample-size guidance for the "
   "external validation of clinical prediction models [24].",
   "and the smallest difference detectable with 80% power is reported for the comparison with the operator's "
   "estimate (Section 3.3). No external validation is reported, so the sample-size guidance for externally "
   "validating clinical prediction models [24] was not applied.")
E2("indicating a characterizable selection bias that the full study must address",
   "a characterizable selection bias that the full study must address through reweighting and stratified "
   "reporting.",
   "a characterizable selection bias, which Section 3.5 examines through reweighting and stratified reporting "
   "(Table S6).")
E2(_s, "but a formal subgroup fairness audit was not undertaken in this feasibility step and is planned for the "
       "full study.",
   "but no formal fairness criterion was set or tested across those subgroups.")
E2("A label-only grade-estimation method is most useful where the FVL value is unavailable",
   "could assign a calibrated Nutri-Score grade, together with a per-grade confidence and a short rationale, "
   "to the large fraction",
   "could assign an estimated Nutri-Score grade, flagged as estimated and accompanied by the estimated FVL "
   "value, to the large fraction")
E2("A label-only grade-estimation method is most useful where the FVL value is unavailable",
   "and policy evaluation [12,13,33–35].",
   "and policy evaluation [12,13,33–35]. The method does not yet attach a confidence to such a grade, as its "
   "calibration was not tested (Section 4.4).")
E2("The direction of the residual error also has implications",
   "and each estimate should be accompanied by a calibrated measure of uncertainty [37] rather than presented "
   "as a point value.",
   "and each estimate would need a calibrated measure of uncertainty [37], which the present model does not "
   "provide, before it could be reported as more than a point value.")
E2("A SHAP (Shapley additive explanations) analysis of the full model",
   "An earlier specification of the estimator also carried a training-set category-mean FVL feature, which "
   "dominated the attribution; the audit that led to its exclusion is reported below (Table 8).",
   "A training-set category-mean FVL feature, evaluated as a candidate predictor, dominated the attribution "
   "when included; Section 3.9 summarizes why it was excluded.")
E2("Several caveats specific to the data and the target grade also apply",
   "An earlier specification of the estimator included a category-mean FVL feature computed on the training "
   "partition;",
   "A category-mean FVL feature computed on the training partition was evaluated as a candidate predictor;")
E2("Several caveats specific to the data and the target grade also apply",
   "The audit of that feature (Table 8) shows", "The audit of that feature (Section 3.9; Table S14) shows")
# Section 3.9: one paragraph in the text; the full account and the former Table 8 are Table S14
E2("A category-mean FVL feature was part of an earlier specification", None,
   f"A category-mean FVL feature, the mean entered FVL value of the training products in the same leaf "
   f"category, was evaluated as a candidate predictor and excluded (Table S14). For a training product, the "
   f"mean includes the product's own value, with a mean weight of {f3(DI['mean_self_weight'])}, whereas a "
   f"held-out product never contributes to the mean it receives. The feature therefore correlated with the "
   f"entered value at {f3(FT['A0 as published']['train'])} in training against "
   f"{f3(FT['A0 as published']['test'])} in the held-out partition, and {f1(DI['test_unseen_pct'])}% of "
   f"held-out products fell into a leaf category absent from training. Removing the product's own value "
   f"closed that gap without lowering held-out accuracy (FVL-sensitive difference "
   f"{sg3(_D17['A1 leave-one-out']['fvl_sensitive']['delta'])}, 95% CI "
   f"{m3(_D17['A1 leave-one-out']['fvl_sensitive']['lo'])} to "
   f"{m3(_D17['A1 leave-one-out']['fvl_sensitive']['hi'])}). Removing the feature altogether raised "
   f"FVL-sensitive accuracy from {f3(A0['acc_fvl_sensitive'])} to {f3(A3['acc_fvl_sensitive'])} "
   f"({sg3(_D17['A3 no category feature']['fvl_sensitive']['delta'])}, 95% CI "
   f"{m3(_D17['A3 no category feature']['fvl_sensitive']['lo'])} to "
   f"{m3(_D17['A3 no category feature']['fvl_sensitive']['hi'])}) and overall accuracy from "
   f"{f3(A0['acc_all'])} to {f3(A3['acc_all'])}. The feature nonetheless carried "
   f"{f1(ATT['A0 as published']['gain_share_pct'])}% of total split gain, so its attribution did not "
   f"reflect predictive value. The estimator reported throughout uses the nutrient vector and the ingredient "
   f"text alone.")
E2("Supplementary Materials: The following supporting information can be downloaded",
   "hybrid of the two-stage model and the direct classifier under nutrient missingness; Data S1:",
   "hybrid of the two-stage model and the direct classifier under nutrient missingness; Table S14: Evaluation "
   "of a category-mean FVL feature as a candidate predictor; Data S1:")
GRIDS.append((2, 1, [[None] * 3, [None] * 3, [None] * 3,
                     [None, None, "Evaluated and excluded: the training-set category mean places each training "
                                  "product's own declared value in the feature that product then receives, and "
                                  "contributes nothing once that leak is removed (Section 3.9; Table S14)"],
                     [None] * 3]))
C17_END = len(EDITS)
# paragraphs and the table removed from the main text (moved to Table S14); anchors in the final text
DELP = ["The granularity of the leaf categories also leaves part of the evaluation population",
        "Three leakage-free constructions were fitted on the identical partition",
        "Removing the feature altogether did not degrade the estimator",
        "Two conclusions follow. The feature did not inflate",
        "Table 8. Held-out performance of four constructions",
        "Only the category feature differs across the four constructions"]
DELTAB = ["Construction of the category feature"]   # first header cell of the removed table

# ---------------------------------------------------------------------------------------------
# Final pre-submission corrections (consistency review after the last comment). Applied by
# build_revision.py to the FINAL text of each paragraph (after the comment-11 rename), so the
# strings below use "entered"; each must occur exactly once in the manuscript. Green.
# ---------------------------------------------------------------------------------------------
_PPc = pd.read_parquet(os.path.join(DATA, "paired_predictions.parquet"), columns=["operator_estimate_fvl"])
N_OP_OVER = int((_PPc.operator_estimate_fvl > 100).sum())
POLISH = [
 ("with zero substituted where the operator recorded none.",
  f"with zero substituted where the operator recorded none; stored estimates above 100, present for "
  f"{N_OP_OVER} products of the modeling sample, were clipped to 100, as the model's estimates are, wherever "
  f"the estimate was compared with an entered or reference value, except in the record-level checks of "
  f"Section 3.2, which describe the stored values."),
 ("Donghan Kim 2 , Yewon", "Donghan Kim 2, Yewon"),
 ("2	Department of Healthcare Management", "3	Department of Healthcare Management"),
 ("(the stepwise validation progression is detailed in the Supplementary Materials)",
  "(the stepwise validation progression is detailed in Section 2 of the Supplementary Materials, with Tables S2 "
  "and S3)"),
 ("for 92.0% of products (Section 3.2).", "for 92.0% of products."),
 ("Differences against the published construction were quantified with the same product-level bootstrap.",
  "Differences against the inclusive construction, which retains each training product's own value, were "
  "quantified with the same product-level bootstrap; the reported estimator omits the feature (Section 3.9)."),
 ("the six product-category flags that select", "the seven product-category flags that select"),
 ("nutrient-missingness patterns is now reported as a secondary analysis",
  "nutrient-missingness patterns is reported as a secondary analysis"),
 ("although now accompanied by bootstrap confidence intervals", "although accompanied by bootstrap confidence intervals"),
 ("gradient-boosted text-and-nutrient pipeline rather than the planned multimodal architecture, and",
  "gradient-boosted text-and-nutrient pipeline, a multimodal model being left to further work (Section 4.5), and"),
 ("lies instead in exactness on the products whose grade the nutrient panel already fixes, which is the "
  "FVL-invariant stratum rather than the whole of the complement (Table 4), which is most products, and in",
  "lies instead in exactness on the FVL-invariant products, whose grade the nutrient panel already fixes "
  "(Table 4), and in"),
 ("The reference grade is a pre-computation of the official", "The reference grade is a recomputation by the official"),
 ("Nutri-Score grade, specifically the withheld FVL percentage, which is the condition under which",
  "Nutri-Score grade under a withheld FVL percentage, the condition under which"),
 ("none of the methods evaluated here can grade a record with no reported nutrient information.",
  "none of the methods evaluated here grades a record with no reported nutrient information reliably."),
 ("based on evidence from the fiber-withheld analysis reported here.",
  "based on the missingness and hybrid analyses reported here (Section 3.8)."),
 ("indication that the ingredient-text signal generalizes beyond the training market.",
  "indication that the advantage over the deterministic baselines persists beyond the training market, although "
  "absolute accuracy fell."),
 ("every method but zero substitution gave the grade of the entered value (Table S11).",
  "every method but zero substitution gave the grade of the entered value; zero substitution differed for one "
  "(Table S11)."),
 ("which would supply measured FVL values for a sample", "which would supply package-verified FVL values for a sample"),
 ("All were among the 147 FVL-dependent records (8.2%).",
  "All 12 were among the 147 FVL-dependent records, a grade change for 8.2% of those records."),
 ("reduced central feature-to-target leakage risk", "reduced the central feature-to-target leakage risk"),
 ("lacks fruit, vegetable, and legume reference, so", "lacks a fruit, vegetable, and legume reference value, so"),
 ("Completion of the planned multimodal model,", "Development of a multimodal model,"),
 ("The modeling sample also excludes the 1,054", "The modeling sample excludes the 1,054"),
 ("The paired difference in QWK was estimated in the same bootstrap,",
  "The paired difference in QWK was estimated with the bootstrap used for the accuracy difference,"),
 ("no separate study protocol was prepared beyond the analysis plan described here,",
  "no separate study protocol was prepared beyond the analysis plan and the valuation protocol described here,"),
 ("Gaussian error of SD 20 points", "Gaussian error with a standard deviation (SD) of 20 points"),
 ("health claims in the EU [42]", "health claims in the European Union [42]"),
 ("and USDA FoodData Central (https://fdc.nal.usda.gov)",
  "and the United States Department of Agriculture (USDA) FoodData Central (https://fdc.nal.usda.gov)"),
]
# duplicate of the leave-one-out plan in Section 4.5; the Comment 8 letter table restores it for its "before" state
_POLISH_DUP = ("so the estimator reported here excludes it. A category-level summary remains attractive and will have to be "
               "rebuilt leave-one-out if it is reintroduced.", "so the estimator reported here excludes it.")
POLISH_REVERT_BEFORE_C8 = [_POLISH_DUP]
POLISH += [
 _POLISH_DUP,
 ("capped at 4000-word unigram", "capped at 4,000-word unigram"),
 ("(up to 4000 features)", "(up to 4,000 features)"),
 ("The set spanned 3119 distinct", "The set spanned 3,119 distinct"),
 ("with 8516 training and 4049 test products", "with 8,516 training and 4,049 test products"),
 ("evaluation partition with 2000 resamples", "evaluation partition with 2,000 resamples"),
 ("held-out test set (2000 resamples), rep", "held-out test set (2,000 resamples), rep"),
 ("by method, on the entered-FVL held-out test set (n=3142;", "by method, on the entered-FVL held-out test set (n=3,142;"),
 ("(full model; entered-FVL test set, n=3142)", "(full model; entered-FVL test set, n=3,142)"),
 ("can affect the grade, on the entered-FVL held-out test set (n=3142).", "can affect the grade, on the entered-FVL held-out test set (n=3,142)."),
 ("official algorithm, on the entered-FVL held-out test set (n=3142;", "official algorithm, on the entered-FVL held-out test set (n=3,142;"),
]

# ---------------------------------------------------------------------------------------------
# Reviewer 2, comment 11: the term "declared" is replaced throughout by "entered". The status is
# inferred from the database's provenance tags, which record that the value was entered in the
# nutrition table of the product record, not that a manufacturer declared it. Applied by
# build_revision.py to the final text of every paragraph, table cell and caption (the renamed
# words take the Reviewer 2 color); the response letters apply it to their line-number anchors.
# Uses of "declare" that concern nutrients, packaging or conflicts of interest are kept.
# ---------------------------------------------------------------------------------------------
import re as _re
_KEEP = ("declared nutrient", "declared label", "declared per-100 g", "declare no conflicts", "Declarations", "are not declared",
         "declared packaging")
_VERB = (("products declare 5 or more", "products carry 5 or more"),        # same length as before (Comment 8)
         ("427 declare zero where", "427 carry zero where"))


def rename_term(t):
    if "eclare" not in t:
        return t
    for a, b in _VERB:
        t = t.replace(a, b)
    hold = {}
    for k, s in enumerate(_KEEP):
        while s in t:
            tok = f"\x00{k}\x00"
            hold[tok] = s
            t = t.replace(s, tok, 1)
    t = _re.sub(r"\b([Aa]) declared\b", lambda m: ("An" if m.group(1) == "A" else "an") + " entered", t)
    t = _re.sub(r"\bDeclared\b", "Entered", t)
    t = _re.sub(r"\bdeclared\b", "entered", t)        # file names such as extract_declared.py are kept
    for x, y_ in (("Entered (entered in record)", "Entered in the product record"),
                  ("separate entered FVL, entered in the product record, from text-estimated FVL",
                   "separate FVL values entered in the product record from text-estimated FVL values"),
                  ("Since an entered value is entered in the product record rather than measured",
                   "Since an entered value is typed into the product record rather than measured"),
                  ("recovery of entered values as entered, inconsistencies included",
                   "recovery of the values as entered, inconsistencies included"),
                  ("only the entered provenance (0.3%)", "only the entered-value provenance (0.3%)"),
                  ("taken as entered if it carried", "classed as entered if it carried")):
        t = t.replace(x, y_)
    for tok, s in hold.items():
        t = t.replace(tok, s)
    return t


def rename_doc_runs(doc):
    """Comment 11 rename applied run by run to a supplementary document built from scratch."""
    pars = list(doc.paragraphs) + [p for t in doc.tables for row in t.rows for cl in row.cells for p in cl.paragraphs]
    for p in pars:
        for r in p.runs:
            r.text = rename_term(r.text)
