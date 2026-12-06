#!/usr/bin/env python3
"""
Table S1 (TRIPOD+AI checklist) aligned with the revised manuscript (Reviewer 2, comments 7 and 9).
The submitted file is never modified; the revised copy marks every changed word in green.
Each location entry is restated against the final section, table, figure, and reference
numbering, and every number in a revised entry is checked against the text of the revised
manuscript (or the archive manifest), so that the checklist cannot drift from the paper.

Run from "raw data":  PYTHONPATH=scripts python scripts/revise_table_s1.py
Writes "../TRIPOD_AI_NutriScore_Table_S1_marked copy.docx"
"""
import re, json, sys
import docx
from docx.enum.text import WD_COLOR_INDEX
from marking import rewrite, clear_highlights, rename_pass
from revision_edits import ZENODO_DOI, GITHUB_URL

GREEN = WD_COLOR_INDEX.BRIGHT_GREEN
SRC, OUT = "../TRIPOD_AI_NutriScore_Table_S1.docx", "../TRIPOD_AI_NutriScore_Table_S1_marked copy.docx"
MS = "\n".join(p.text for p in docx.Document("../MN_FINAL_marked copy.docx").paragraphs)
MAN = json.load(open("data/archive_manifest.json", encoding="utf-8"))
DOI = f"https://doi.org/{ZENODO_DOI}"
ARCH = (f"an archive with a digital object identifier ({DOI}) holds the code, the trained model, and the "
        f"GTIN list of the modeling sample with every partition used (Data Availability Statement)")

NEW = {  # TRIPOD+AI item -> revised "Reported on" entry
"5a": "Section 2.1 (Study design and data source) (development: Open Food Facts, >4.5 million products, Open "
      "Database License bulk Parquet; descriptive data-readiness assessment: USDA FoodData Central Branded Foods, "
      "public domain; sources and pinned identifiers in Table S2). Representativeness limits addressed in Section "
      "3.2 (Composition and bias of the entered-FVL set), Section 3.5 (Table S6), and Section 4.4 (Strengths and "
      "limitations)",
"6a": "Section 2.1 (Study design and data source) (units are packaged-food product records, not persons; Open "
      "Food Facts is a worldwide community-maintained database and FoodData Central compiles US manufacturer label "
      "data). No clinical centers",
"15": "Sections 2.3 (Predictors and outcome) and 2.4 (Model development and baselines) (the model outputs a "
      "continuous FVL estimate clipped to 0–100, which the deterministic 2023 scorer maps to the categorical "
      "Nutri-Score grade A–E); Section 4.3 (Implications) describes an estimated grade flagged as estimated and "
      "accompanied by the estimated FVL value, without a confidence, as calibration was not tested (Section 4.4, "
      "Strengths and limitations)",
"18c": "Institutional Review Board Statement (no separate study protocol was prepared beyond the analysis plan and "
       "the valuation protocol described in Section 2); further work is outlined in Section 4.5 (Future work)",
"27b": "Section 4.3 (Implications) (positioned as a label-only method for database curators and researchers, not "
       "a consumer-facing tool; inputs are read from food-composition records; an estimated grade would be flagged "
       "as estimated and accompanied by the estimated FVL value, without a confidence, as calibration was not "
       "tested; the operator's own estimate is preferred wherever it can be computed; uses for food-supply "
       "surveillance, reformulation monitoring, and open release are supported by References 10–13 and 31–36, and "
       "any consumer-facing use is stated to be unevaluated)",
"4": "Section 1 (Introduction), final paragraph (three aims: develop a label-only model predicting the grade "
     "from incomplete inputs; separate declared FVL, entered in the product record, from text-estimated FVL to "
     "prevent leakage; evaluate grade-recovery accuracy, geographic transportability, and a descriptive "
     "data-readiness assessment of a second database). Development plus preliminary evaluation",
"5b": "Section 2.1 (Study design and data source) and Table S2 (the Open Food Facts snapshot was pinned to a "
      "single commit revision, 1855a5a9e906db6538c24c3b22c6631711430755; FoodData Central accessed 11 June 2026; "
      "both sources cited with access dates, References 21–22); Section 2.2 (the component-level check against "
      "the operator's application programming interface was repeated in December 2026, with every retrieved "
      "record archived). No participant accrual or follow-up: units are product records, not persons",
"6b": "Section 2.2 (Reference grade and provenance of the target) and Figure 1 (eligibility applied as an "
      "ordered sequence: a non-obsolete record; a declared FVL value, entered in the product record rather than "
      "derived by the operator, identified as set out in Table S4; all six Nutri-Score nutrients; an ingredient "
      "statement; a grade published by the operator; and a declared value inside the admissible range of 0 to "
      "100)",
"7": "Sections 2.2 (Reference grade and provenance of the target), 2.3 (Predictors and outcome), and 2.4 (Model "
     "development and baselines) (category assignment derived from Open Food Facts taxonomy closures; ingredient "
     "text represented as TF-IDF features; predicted FVL clipped to 0–100 and passed to the scorer unrounded; "
     "all preprocessing fitted on the training partition only and applied unchanged to held-out and "
     "transportability data); a category-mean FVL feature was evaluated and excluded (Section 3.9; Table S14)",
"8b": "Not applicable; the outcome is computed deterministically by the official algorithm and requires no "
      "subjective assessor interpretation. Computation fidelity is validated in Section 3.1 (Reference-grade "
      "validity and data availability): the version-pinned scorer reproduced the operator's component-level "
      "computation on 260/260 matched products, and on all 882 products of the repeated check with the edge "
      "cases counted, and agreed end-to-end with the published grade for 96.5% of the 1,315,238 products on "
      "which the comparison is possible, with no sampling applied (99.4% within one grade); the stepwise "
      "validation progression is given in the Supplementary Materials, Section 2",
"9a": "Section 2.3 (Predictors and outcome; Table 1): the predictors are the per-100 g nutrients realistically "
      "present in a food-composition record and the ingredient statement (TF-IDF word unigrams and bigrams); the "
      "FVL value is deliberately excluded, and a category-mean FVL feature was evaluated as a candidate and "
      "excluded (Section 3.9; Table S14). Engineered ingredient-list-length and additive-mention indicators were "
      "available but not used in this feasibility model, which used the text representation and the nutrient "
      "vector alone; the text vocabulary was capped at 4,000 features",
"9b": "Section 2.3 (Predictors and outcome; Table 1): all predictors defined with measurement context (declared "
      "label nutrients and multilingual, untranslated ingredient text, the vocabulary fitted on a training "
      "partition whose statements were 67.2% French, 21.9% Spanish, and 6.4% English; Section 3.5, Table S12); the withheld FVL value is the recovery target and is "
      "excluded from predictors, preventing predictor–outcome overlap",
"10": "Sections 2.4 (Model development and baselines) and 2.5 (Missing data and statistical analysis); Section "
      "3.1 (Figure 1): the declared-FVL modeling sample of 12,565 products, whose flow from the snapshot is given "
      "in Figure 1, was partitioned 75:25 at the product level, stratified by grade (training n = 9,423; held-out "
      "test n = 3,142; FVL-sensitive subgroup n = 627); transportability split 8,516 train/4,049 test (Section "
      "3.5). The headline estimates come from a single split with bootstrap 95% confidence intervals, checked by "
      "product-level and grouped 4-fold cross-validation (Section 2.5; Table S5), and the smallest difference "
      "detectable with 80% power is reported for the comparison with the operator's estimate (Section 3.3); "
      "no external validation is reported, so sample-size guidance for external validation (Reference 24) was not "
      "applied",
"11": "Section 2.5 (Missing data and statistical analysis) (missingness is the substance of the task; "
      "eligibility required a complete nutrient panel, so the primary degradation is the withheld FVL value; a "
      "secondary analysis withheld nutrients according to the empirical joint missingness pattern of the "
      "development database, with and without missingness-augmented training, guided by missing-data best "
      "practice [Reference 23] rather than naive case deletion; the pattern is drawn independently of the "
      "product, so the mechanism is missing completely at random, and a sensitivity analysis drew it within each "
      "food group; a hybrid of the two-stage model and the augmented direct classifier, with its threshold "
      "selected by cross-validation within the training partition, reached 0.885; results in Section 3.8, Table "
      "7, and Table S13)",
"12a": "Section 2.4 (Model development and baselines) (data partitioned at the product level into 75% training "
       "and 25% held-out test, stratified by grade, with no product in more than one partition; training "
       "partition used for fitting and feature construction, held-out test used only for evaluation); Section "
       "2.5 (closely related products examined, and product-level and grouped 4-fold cross-validation by recipe "
       "family, packer, and brand; Table S5); repeated 5-fold cross-validation (5 repetitions) with product-level "
       "and brand-grouped folds, and nested brand-grouped cross-validation (Section 2.5; Table S9)",
"12b": "Sections 2.3 (Predictors and outcome) and 2.4 (Model development and baselines) (nutrients used as "
       "declared per-100 g values; ingredient text vectorized as TF-IDF unigrams and bigrams capped at 4,000 "
       "features; predicted FVL clipped to 0–100 and passed to the scorer unrounded, with rounding examined as a "
       "sensitivity analysis; the gradient-boosted tree learner requires no standardization)",
"12c": "Section 2.4 (Model development and baselines) (a LightGBM gradient-boosted decision-tree regressor [400 "
       "trees, learning rate 0.05, up to 63 leaves, row subsampling 0.8, feature subsampling 0.6, seed 42, "
       "4,000-feature TF-IDF vocabulary with minimum document frequency 5] predicts FVL, which the version-pinned "
       "scorer converts to the grade; no further hyperparameter tuning was performed, so reported performance "
       "reflects an untuned configuration; internal evaluation via a grade-stratified held-out split, checked by "
       "product-level and grouped cross-validation and by repeated and nested cross-validation, in which tuning "
       "changed FVL-dependent accuracy by +0.001 (Sections 2.5 and 3.3; Table S9); direct grade classifiers fitted "
       "as comparators on the same partition and predictors, Table 5; ridge regression on the TF-IDF features or "
       "on multilingual sentence embeddings, gradient boosting on the embeddings, and a multinomial logistic "
       "classifier added as comparators, Table S9)",
"12d": "Sections 2.4 (Model development and baselines) and 2.5 (Missing data and statistical analysis); Section "
       "3.5 (Geographic transportability) (heterogeneity across geography assessed by a France-to-non-French "
       "transportability split, and across brands, recipe families, and packers by grouped cross-validation "
       "(Section 3.3; Table S5), rather than cluster-level random effects; across food groups, markets, and "
       "reference grades by stratified accuracy with 95% confidence intervals; and between the modeling sample and "
       "the 695,587 eligible products without a declared FVL value by inverse-probability weighting on market, "
       "food group, published grade, NOVA group, and ingredient-text language, with covariate balance and "
       "effective sample size reported (Sections 2.5 and 3.5; Table S6); no formal multi-cluster modeling in this "
       "feasibility step)",
"12e": "Section 2.5 (Missing data and statistical analysis) (performance evaluated by exact-match accuracy and "
       "quadratic weighted kappa against the reference grade, overall and by stratum, the strata being defined "
       "once in Section 2.5 and illustrated in Figure 3, and by mean absolute error of the predicted FVL value; "
       "Table 3 and Figure 4 compare the methods, Table 4 reports accuracy by stratum, a confusion matrix "
       "(Figure 6) shows the grade-level error structure, and a SHAP feature-attribution summary is reported "
       "(Figure 5); the comparison with the operator's estimate is paired, product by product, with an exact "
       "McNemar test (Section 2.4)); per-grade recall, precision, and F1 with the macro-averaged F1 (Section 3.3; "
       "Table S7); accuracy by food group, market, and reference grade, and reweighted to the "
       "products without a declared FVL value, with bootstrap 95% confidence intervals (Section 3.5; Table S6); "
       "calibration and decision-curve net benefit (References 37–38) were not evaluated (Section 4.4), and "
       "estimated grades are therefore not presented with a confidence (Section 4.3)",
"12g": "Sections 2.3 (Predictors and outcome) and 2.4 (Model development and baselines) (for evaluation, each "
       "method's predicted FVL value was passed through the identical version-pinned 2023 scorer to produce the "
       "grade, so methods differ only in the FVL estimate); the scorer implementation, category-flag taxonomy, "
       "scripts, and dataset revision identifiers are available in a public GitHub repository "
       f"({GITHUB_URL}; Table S3), and " + ARCH,
"16": "Sections 2.1 (Study design and data source) and 2.5 (Missing data and statistical analysis); Section 3.6 "
      "(Data readiness of FoodData Central (descriptive)) (differences between the Open Food Facts development "
      "data and USDA FoodData Central in setting [community-maintained worldwide vs US mandatory labeling], "
      "nutrient completeness [Open Food Facts 33.3% vs FoodData Central 79.3%; FoodData Central comprised "
      "1,893,248 records across 441,819 barcodes, of which 1,502,136 (79.3%) were label-complete], and barcode "
      "overlap are described; the trained model was applied to all 1,502,136 label-complete records and changed "
      "the grade relative to zero substitution for 9.04% of those records, but FoodData Central carries no fruit, "
      "vegetable, and legume field, so no reference grade can be computed there and the analysis is a "
      "descriptive data-readiness assessment, not an external validation; the 25 FoodData Central barcodes that "
      "carry an entered FVL value in Open Food Facts, 11 of which are in the training partition, are reported one by "
      "one in Table S11)",
"18e": "Data Availability Statement (Open Food Facts, https://world.openfoodfacts.org/data, is available under "
       "the Open Database License and USDA FoodData Central, https://fdc.nal.usda.gov, is in the public domain; "
       "both are cited with access dates, References 21–22; dataset revision identifiers in Table S2; the GTIN "
       "list of the modeling sample, with the training and test partition, the cross-validation folds, and the "
       "transport partition, and the modeling dataset are archived with a digital object identifier, "
       f"{DOI}; product-level paired values in Supplementary Data S1)",
"18f": "Data Availability Statement and Supplementary Materials (Table S3) (the version-pinned 2023 Nutri-Score "
       "implementation, the category-flag taxonomy, the analysis scripts, the package environment, and the "
       "dataset revision identifiers are available in a public GitHub repository, "
       f"{GITHUB_URL}, and, with the trained model, in an archive with a digital "
       f"object identifier, {DOI})",
"20a": "Section 3.1 (Reference-grade validity and data availability; Table 2; Figure 1 gives the complete flow "
       "and Figure 2 the provenance breakdown): from 4,529,349 non-obsolete development products, 1,506,185 "
       "report a complete six-nutrient panel (33.3%), of which 844,318 are accompanied by an FVL value of a "
       "non-absent provenance (18.6% of the snapshot); 14,998 carry a leakage-free declared FVL value, entered in "
       "the product record (0.3%), of which 13,793 also report a complete nutrient panel and 13,627 of those also "
       "carry an ingredient statement; a further 1,054 records carry no published Nutri-Score grade A to E and 8 "
       "a declared FVL value outside the admissible 0 to 100 range, leaving a modeling sample of 12,565. "
       "Allocation: training 9,423 and held-out test 3,142 (FVL-sensitive subgroup 627) under the stratified "
       "75:25 split; 8,516 French training and 4,049 non-French evaluation products for transportability; the "
       "same 3,142 held-out products for the nutrient-missingness analysis. Provenance breakdown in Table 2. No "
       "human follow-up",
"20b": "Section 3.2 (Composition and bias of the declared-FVL set) (narrative): characteristics of the "
       "declared-FVL set reported, including market distribution (France 66%, Spain 20%, Belgium 5%), category "
       "coverage (3,119 vs 40,870 leaf categories), grade distribution (grade A 22.2% vs 14.5%), and processing "
       "level, taken from the NOVA group recorded in the database and reported conditional on an assigned group, "
       "present for 93.4% of declared and 87.5% of text-estimated products (mean group 3.18 against 3.36; "
       "ultra-processed, group 4, 52.8% against 64.0%), with differences across provenance groups; provenance "
       "counts are in Table 2, and the source of the declared value (manufacturer-supplied for 76.9% of the "
       "modeling sample) and its consistency with the ingredient statement are reported in Section 3.2",
"21": "Sections 3.3 (Grade recovery under withheld FVL; Tables 3 and 4) and 3.5 (Geographic transportability): "
      "held-out declared-FVL test n = 3,142 (FVL-sensitive subgroup n = 627; FVL-dependent population n = "
      "2,026, 64.5%); transportability split 8,516 training/4,049 test (FVL-sensitive n = 688); out-of-fold "
      "predictions for all 12,565 products under cross-validation (Table S5), also used for the stratified and "
      "reweighted results (Section 3.5; Table S6: target population of 695,587 products without a declared FVL "
      "value, 41.5% of which are in the eight markets the modeling sample supports; effective sample size 4,327)",
"22": "Section 2.4 (Model development and baselines) specifies the model class and fixed hyperparameters "
      "(LightGBM gradient-boosted decision-tree regressor; 400 trees, learning rate 0.05, up to 63 leaves, row "
      "subsampling 0.8, feature subsampling 0.6, seed 42, 4,000-feature TF-IDF vocabulary with minimum document "
      "frequency 5) and the deterministic 2023 scorer that converts FVL to grade; the implementation and scripts "
      "are listed in Table S3 and are freely available in a public GitHub repository "
      f"({GITHUB_URL}), and the trained model, which reproduces the reported "
      f"held-out predictions, is archived with a digital object identifier ({DOI}; Data Availability Statement)",
"23a": "Sections 3.3 (Grade recovery under withheld FVL; Tables 3 and 4; Figures 4 and 6; results for all held-out "
       "products and the FVL-dependent products, which can be identified without the FVL value, are given first, "
       "the FVL-sensitive subgroup being defined by the reference value; per-grade macro-averaged F1 0.932 against "
       "0.896, Table S7), 3.4 (Direct grade "
       "prediction; Table 5), and 3.5 (Geographic transportability; Figure 7): accuracy and quadratic weighted "
       "kappa overall, within the FVL-sensitive subgroup and across the FVL-dependent population, that is the "
       "64.5% of products whose grade some admissible FVL value changes (Table 4: full model 89.9% against 84.3% "
       "for the strongest baseline), and FVL mean absolute error, for the full model vs baselines (FVL-sensitive "
       "accuracy 0.77 vs 0.66; QWK 0.87 vs 0.78; full-model FVL MAE 9.9, 95% CI 9.4 to 10.4, vs 15.0 for "
       "category-mean and 36.6 for zero substitution); transportability subgroup accuracy 0.66 vs 0.51 and QWK "
       "0.85 vs 0.72, with a paired bootstrap difference of +0.14 in accuracy (95% CI 0.10 to 0.19). Bootstrap 95% "
       "confidence intervals are reported for the headline FVL-sensitive comparisons (full vs baseline accuracy "
       "delta +0.11, 95% CI 0.06 to 0.15; QWK delta +0.09, 95% CI 0.06 to 0.13); product-level and grouped "
       "cross-validation estimates are given in Section 3.3 and Tables S5 and S9, and the comparison with the "
       "operator's own estimate, by FVL mean absolute error, accuracy, and quadratic weighted kappa, in Section 3.3, "
       "Tables 3 and 4, and Table S10; reweighted to the products without a declared FVL value in the markets the "
       "sample supports, accuracy was 0.939 (95% CI 0.931-0.946) overall, 0.900 (95% CI 0.888-0.911) for the "
       "FVL-dependent products, and 0.760 (95% CI 0.728-0.789) in the FVL-sensitive subgroup (Section 3.5; "
       "Table S6); on a reference sample of 300 FVL-dependent products without a declared value, valued from the "
       "ingredient statement, weighted accuracy was 0.896 (95% CI 0.871-0.919) against 0.865 for zero "
       "substitution and 0.948 for the operator's estimate (Section 3.5; Table S6)",
"23b": "Sections 3.3 and 3.5 (Geographic transportability) (heterogeneity across the France-to-non-French "
       "geographic shift reported as a persistent advantage with lower absolute accuracy, and across brands, "
       "recipe families, and packers by grouped cross-validation, Table S5; across food groups, markets, and "
       "reference grades in Section 3.5 and Table S6, where FVL-sensitive accuracy was lowest for composite foods, "
       "0.511 (95% CI 0.442-0.579), for which the operator's estimate was more accurate, and for Spain, 0.606 (95% "
       "CI 0.549-0.665); across languages of the ingredient statement in Section 3.5 and Table S12, where "
       "FVL-dependent held-out accuracy was 0.898 for French, 0.918 for Spanish, 0.911 for English, and 0.805 for "
       "the other languages, and a model fitted on French statements alone reached 0.849 on Spanish statements, "
       "a multilingual sentence embedding not restoring it; no further multi-cluster modeling in this "
       "feasibility step)",
"26": "Section 4.4 (Strengths and limitations) (small, geographically skewed leakage-free training set; an "
      "entered FVL value, typed rather than measured, whose grade differed from that of the value the ingredient "
      "statement supports for 4.8% of 250 randomly drawn records, with label noise quantified by noise injection "
      "(Sections 2.2 and 3.2; Table S8); approximate deterministic baselines, and a small margin "
      "over the operator's own estimator that did not persist with brands held out or on products without an "
      "entered value (Table S10); descriptive FoodData Central "
      "analysis with record-level overlap requiring GTIN deduplication; a single development split, checked by "
      "repeated and nested cross-validation (Table S9); related products on both sides "
      "of the split; accuracy unestimated for the 58.5% of products without a declared FVL value whose markets "
      "the modeling sample does not represent, led by the United States, which reweighting cannot reach; on a "
      "reference sample of products without a declared value, valued from the ingredient statement by a "
      "generative AI tool rather than from package photographs, less accurate than the operator's estimate and "
      "only marginally more accurate than zero substitution; the "
      "subgroup focus narrows the effective sample; calibration and decision-analytic utility "
      "not yet evaluated; residual reference-grade target error and sensitivity to nutrient rounding)",
"27a": "Sections 4.3 (Implications) and 4.5 (Future work); Sections 2.5 and 3.8 (the method is designed precisely "
       "for the missing-FVL case; performance under the empirical nutrient-missingness pattern is reported in "
       "Section 3.8 and Table 7, where a direct grade model degraded less, and a hybrid that passes such records to "
       "the direct model in Table S13; an estimated grade would be flagged as estimated and accompanied by the "
       "estimated FVL value, but without a confidence, as calibration was not tested (Section 4.3); Section 4.3 "
       "recommends that grades derived from an estimated FVL value be reported separately from grades computed "
       "from declared inputs and notes that a calibrated measure of uncertainty, Reference 37, is not yet provided)",
"27c": "Section 4.5 (Future work) (a category-level summary, if reintroduced, built leave-one-out and shrunk "
       "toward the global mean; multimodal model; independently verified FVL values for products of the markets the "
       "declared-FVL set does not represent, to estimate accuracy where reweighting cannot; deduplicated external validation reporting discrimination, calibration, and "
       "decision-curve net benefit with bootstrap confidence intervals; a manually adjudicated audit of "
       "failure-prone categories; manual adjudication of a stratified FoodData Central sample to supply reference "
       "FVL values; a direct grade model and multiple imputation for records with an incomplete nutrient panel; "
       "and pre-registration of the full analysis plan before external data are accessed)",
"14": "No formal fairness or subgroup-equity audit was performed, as stated in Section 4.4 (Strengths and "
      "limitations). The geographic and compositional selection bias of the declared-FVL set is quantified in "
      "Section 3.2 (population stability index 0.146 for grade and 0.279 for FVL). Accuracy is reported by food "
      "group, market, reference grade, and language of the ingredient statement with 95% confidence intervals "
      "(Tables S6 and S12), and reweighted by inverse-probability "
      "weighting to the products without a declared FVL value; balance was reached for the eight markets the "
      "modeling sample supports but not for the full target, in which the United States, the United Kingdom, and "
      "Canada make up 47% of products (Sections 2.5, 3.5, and 4.4; Table S6)",
"20c": "Sections 3.2 (Composition and bias of the declared-FVL set), 3.5 (Geographic transportability), and 3.6 "
       "(Data readiness of FoodData Central (descriptive)) (distribution comparison between the declared and text-estimated sets via "
       "population stability index [grade 0.146; FVL 0.279]; covariate balance between the modeling sample and the "
       "products without a declared FVL value before and after inverse-probability weighting [market 3.90 to 1.87 "
       "for the full target; at most 0.025 after weighting in the supported markets; Table S6]; and between Open "
       "Food Facts and FoodData Central for nutrient completeness and barcode overlap [85.1% overlap with the full "
       "database; 25 barcodes (0.006%) with an entered FVL value, 11 in the training partition; Table S11])",
}
LEGEND_OLD = "GTIN: Global Trade Item Number;"
LEGEND_NEW = "GTIN: Global Trade Item Number; CI: confidence interval; DOI: digital object identifier; MAE: mean absolute error;"

NUM = re.compile(r"\d[\d,.]*\d|\d")
known = MS + json.dumps(MAN) + "1855a5a9e906db6538c24c3b22c6631711430755 2026 11 June 21 22 23 24 37 38 " + DOI
bad = {}
for item, text in NEW.items():
    miss = [x for x in NUM.findall(text) if x not in known and x.rstrip(".,") not in known]
    if miss:
        bad[item] = miss
assert not bad, f"numbers not found in the revised manuscript: {bad}"

d = docx.Document(SRC)
print("pre-existing highlights cleared:", clear_highlights(d))
t = d.tables[0]
done = set()
for row in t.rows:
    cells = row.cells
    item = cells[1].text.strip()
    if item in NEW and cells[0].text != cells[4].text:
        assert cells[4]._tc is cells[5]._tc and len(cells[4].paragraphs) == 1
        rewrite(cells[4].paragraphs[0], NEW[item], GREEN)
        done.add(item)
assert done == set(NEW), set(NEW) - done
leg = [p for p in d.paragraphs if LEGEND_OLD in p.text]
assert len(leg) == 1
rewrite(leg[0], leg[0].text.replace(LEGEND_OLD, LEGEND_NEW), GREEN)
cap = [p for p in d.paragraphs if p.text.startswith("TABLE S1.")]
assert len(cap) == 1
rewrite(cap[0], cap[0].text.replace("TABLE S1.", "Table S1.", 1), GREEN)
# every remaining citation of the repository points to the authors' repository
_url = 0
for q in list(d.paragraphs) + [q for t_ in d.tables for r_ in t_.rows for c_ in r_.cells for q in c_.paragraphs]:
    if "github.com/iynsu457-png/nutriscore-ml" in q.text:
        rewrite(q, q.text.replace("https://github.com/iynsu457-png/nutriscore-ml", GITHUB_URL), GREEN); _url += 1
print("repository URL updated in", _url, "paragraphs")
print("renamed (declared -> entered):", rename_pass(d, GREEN))
d.save(OUT)
print(f"[written] {OUT}: {len(done)} entries revised; numbers checked against the manuscript")
