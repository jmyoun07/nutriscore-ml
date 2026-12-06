#!/usr/bin/env python3
"""
Supplementary Materials (Tables S2 and S3) aligned with the revised manuscript and the
archive deposited with a DOI (Reviewer 2, comment 7). The submitted file is never modified;
the revised copy marks every change in green.
  Table S2   the archive added as a source with its identifier
  Table S3   every script of the archive listed (rows added in green)
  Section 2  validation figures aligned with the revised manuscript
  Section 3  the archive described

Run from "raw data":  PYTHONPATH=scripts python scripts/revise_supp_s2s3.py
(after export_archive.py, whose manifest lists the archived scripts)
Writes "../Supplementary_Materials_Table_S2S3_marked copy.docx"
"""
import json, copy
import docx
from docx.enum.text import WD_COLOR_INDEX
from marking import rewrite, clear_highlights, rename_pass
from revision_edits import ZENODO_DOI, GITHUB_URL

GREEN = WD_COLOR_INDEX.BRIGHT_GREEN
SRC = "../Supplementary_Materials_Table_S2S3.docx"
OUT = "../Supplementary_Materials_Table_S2S3_marked copy.docx"
MAN = json.load(open("data/archive_manifest.json", encoding="utf-8"))
RA = json.load(open("data/validate_bulk_by_category.json", encoding="utf-8"))["total"]
AV = json.load(open("data/api_validation_edge.json", encoding="utf-8"))["sets"]["combined"]
DOI = f"https://doi.org/{ZENODO_DOI}"

PURPOSE = {
 "bootstrap_ci.py": "Product-level bootstrap 95% confidence intervals for the headline grade-recovery metrics",
 "build_revision.py": "Build the revised manuscript, with every number-bearing passage regenerated from the analysis outputs",
 "revision_edits.py": "Text of the revised manuscript passages, generated from the analysis outputs",
 "marking.py": "Word-level marking of revised text in the supplementary tables",
 "revise_table_s1.py": "Revised TRIPOD+AI checklist (Table S1), with every number checked against the manuscript",
 "revise_supp_s2s3.py": "Revised Tables S2 and S3",
 "change_precision.py": "Share of the grade changes made relative to zero substitution that are corrections",
 "download_off.py": "Download of the pinned Open Food Facts snapshot",
 "export_archive.py": "Build the archive: trained model (checked to reproduce the held-out predictions), GTIN list with every partition, modeling dataset, and code",
 "fdc_category_audit.py": "Dependence of the FoodData Central grade on the category rules; keyword mapping checked against the OFF taxonomy",
 "fetch_declared_meta.py": "Cache of markets and ingredient language of the declared-FVL products, read from the pinned snapshot",
 "fetch_fdc_off_categories.py": "OFF category tags of the FoodData Central records whose barcode occurs in the snapshot",
 "fetch_related_meta.py": "Cache of brand, packer code, and packaging of the declared-FVL products, read from the pinned snapshot",
 "fiber_gap_audit.py": "End-to-end agreement by fiber availability, and the category-default FVL values behind the gap",
 "fvl_source_audit.py": "Source of the declared FVL value (manufacturer or contributor) and accuracy by source",
 "fvl_threshold_errors.py": "Rounding of the predicted FVL value and grade errors near the FVL thresholds",
 "make_data_s1.py": "Supplementary Data S1: product-level paired values",
 "make_strata_schematic.py": "Schematic of the FVL strata (Figure 3)",
 "make_table_s4.py": "Supplementary Table S4: fields, provenance tags, and selection rule for the declared FVL value",
 "make_table_s5.py": "Supplementary Table S5: closely related products and grouped cross-validation",
 "make_table_s7.py": "Supplementary Table S7: per-grade recall, precision, and F1 of grade recovery",
 "per_grade_metrics.py": "Per-grade recall, precision, F1, macro-averaged F1, and error direction on the held-out test set",
 "entered_value_check_sample.py": "Random sample of 250 entered FVL values for the record check, with batch files for two blinded passes and a key",
 "entered_value_check_analysis.py": "Agreement of the two passes and comparison of the entered value and the operator's estimate with the checked FVL value and grade",
 "noise_sensitivity.py": "Noise-injection sensitivity analysis: entered FVL values perturbed in training, reference, or both, with refitting",
 "embed_ingredients.py": "Multilingual sentence embeddings of the ingredient statements (pretrained model, no fine-tuning)",
 "cv_comparators.py": "Repeated product-level and brand-grouped cross-validation and nested cross-validation, with linear and multilingual-embedding comparators",
 "make_table_s9.py": "Supplementary Table S9: repeated and nested cross-validation with linear and embedding comparators",
 "make_table_s10.py": "Supplementary Table S10: comparison with the operator's ingredient-based FVL estimator by FVL mean absolute error, accuracy, and quadratic weighted kappa",
 "fdc_overlap.py": "FoodData Central barcodes that also carry an entered FVL value in Open Food Facts: blinded check of the FVL value against the FoodData Central ingredient statement, archived-model and operator estimates, and grades",
 "make_table_s11.py": "Supplementary Table S11: the FoodData Central barcodes with an entered FVL value in Open Food Facts",
 "language_analysis.py": "Accuracy by language of the ingredient statement, and a language-transfer analysis comparing TF-IDF with a multilingual sentence embedding",
 "make_table_s12.py": "Supplementary Table S12: accuracy by language of the ingredient statement, with a multilingual-embedding sensitivity analysis",
 "fvl_error_direction.py": "Signed FVL error and direction of grade errors across the FVL-dependent population, by stratum and evaluation",
 "missingness_by_group.py": "Joint nutrient-missingness patterns of the development database within each first-level food group",
 "make_table_s13.py": "Supplementary Table S13: direction of errors, and the hybrid rule under pooled and food-group missingness patterns",
 "build_cover_letter.py": "Cover letter for the revision, with every number checked against the revised manuscript",
 "make_table_s14.py": "Supplementary Table S14: evaluation of a category-mean FVL feature as a candidate predictor (formerly Table 8 of the main text)",
 "make_table_s8.py": "Supplementary Table S8: record check and noise-injection sensitivity analysis of the entered FVL value",
 "make_table_s6.py": "Supplementary Table S6: accuracy by food group, market, and grade, and reweighted to the products without a declared FVL value",
 "fetch_target_population.py": "Eligible products of the pinned snapshot without a declared FVL value (target population), with market, food group, grade, NOVA group, and language",
 "ipw_stratified.py": "Accuracy by food group, market, and grade, and inverse-probability weighting to the target population, with covariate balance and bootstrap intervals",
 "fetch_verification_pool.py": "Seeded random pool of target-population products, with the nutrient panel and ingredient statement, for the verified sample",
 "verification_sample.py": "Stratified verified sample of FVL-dependent products without a declared value, blinded rater sheets, and sealed key",
 "make_verification_protocol.py": "Protocol for the verified sample: 2023 FVL definition, calculation, blinding, and adjudication",
 "verification_analysis.py": "Agreement of the two passes and grade accuracy and weighted quadratic kappa against the reference FVL values of the sample of products without a declared value",
 "verification_ai_sheets.py": "Collection of the two independent passes and the adjudicated values into the reference-sample sheets",
 "operator_estimate_baseline.py": "The operator's ingredient-based FVL estimate as a comparator through the same scorer",
 "operator_paired_comparison.py": "Paired comparison with the operator's estimate (accuracy, quadratic weighted kappa, FVL error) on the held-out set and in product-level and brand-grouped cross-validation",
 "rebuild_declared_local.py": "Rebuild of the declared-FVL modeling dataset with the field rule of Table S4, from cached snapshot fields",
 "related_products_audit.py": "Closely related products across the split (recipe family, brand, packer) and grouped cross-validation",
 "rerun_revision.sh": "Order in which the analyses are re-run",
 "study_flow_local.py": "Update of the study-flow counts from cached snapshot fields",
 "usda_external.py": "GTIN deduplication of FoodData Central against OFF and the grade effect of a zero FVL value",
 "validate_bulk_v2.py": "Intermediate end-to-end validation stage of the reference-grade progression (Section 2)",
 "validate_live_edge.py": "Repeated component-level check against the OFF API, with every record archived and the edge cases counted",
}
CHANGED = {"declared_fvl_audit.py": "Identification, verification and ingredient-statement consistency of the "
                                    "declared FVL values",
           "validate_live.py": "Scorer agreement against the OFF API computation (original 260-product check)",
           "build_docx.js": "Build manuscript Word files from markdown (submitted version)",
           "build_tripod.js": "Build the TRIPOD+AI checklist Word file (submitted version)"}

d = docx.Document(SRC)
print("pre-existing highlights cleared:", clear_highlights(d))
P = d.paragraphs


def par(start):
    hits = [p for p in P if p.text.startswith(start)]
    assert len(hits) == 1, start
    return hits[0]


def add_row(table, values):
    tr = copy.deepcopy(table.rows[-1]._tr)
    table._tbl.append(tr)
    row = table.rows[-1]
    for cell, v in zip(row.cells, values):
        p = cell.paragraphs[0]
        for r in p.runs[1:]:
            r._r.getparent().remove(r._r)
        p.runs[0].text = v
        p.runs[0].font.highlight_color = GREEN


# ---- Table S2: the archive --------------------------------------------------------------
add_row(d.tables[0], ["Archive of the present study (code, trained model, GTIN list, modeling dataset)",
                      "Reproducibility", "MIT (code); Open Database License (data); CC BY 4.0 (model)",
                      f"DOI {ZENODO_DOI}", "Zenodo"])
# ---- Table S3: every archived script ----------------------------------------------------
t = d.tables[1]
have = {r.cells[0].text for r in t.rows}
for r in t.rows:
    if r.cells[0].text in CHANGED:
        rewrite(r.cells[1].paragraphs[0], CHANGED[r.cells[0].text], GREEN)
missing = [s for s in MAN["scripts"] if s not in have]
assert set(missing) <= set(PURPOSE), f"no purpose given for {set(missing) - set(PURPOSE)}"
for s in missing:
    add_row(t, [s, PURPOSE[s]])
listed = {r.cells[0].text for r in t.rows} - {"Script"}
assert set(MAN["scripts"]) <= listed, set(MAN["scripts"]) - listed
# ---- Section 2: validation figures ------------------------------------------------------
p = par("The reference Nutri-Score grade was computed by a single")
ex, w1 = f"{RA['exact_pct']:.1f}", f"{RA['within1_pct']:.1f}"
new = p.text.replace(
    "(260 of 260).", f"(260 of 260), and did so again for all {AV['n']} products of a repeated check in which "
    f"the edge cases were counted (beverages, waters, non-nutritive sweeteners, red-meat products, fats, oils, "
    f"nuts and seeds, cheeses, and products whose proteins are not counted).").replace(
    "and 96.4% after adding the taxonomy-closure category detection and the 2023 configuration (99.4% within one "
    "grade)", f"and {ex}% after adding the taxonomy-closure category detection and the 2023 configuration "
    f"({w1}% within one grade, on all {RA['n']:,} eligible products of the pinned snapshot)")
assert new != p.text and "96.4%" not in new
rewrite(p, new, GREEN)
# ---- Section 3: the archive -------------------------------------------------------------
p = par("Processing used Python with DuckDB")
new = p.text.replace(
    "The Word deliverables were generated from source markdown with a Node.js builder.",
    "The submitted Word deliverables were generated from source markdown with a Node.js builder, and the "
    "revised ones with python-docx scripts.").replace(
    "are available in a public GitHub repository (https://github.com/iynsu457-png/nutriscore-ml).",
    f"are available in a public GitHub repository ({GITHUB_URL}) and are "
    f"archived on Zenodo ({DOI}) together with the trained FVL estimator, the list of the "
    f"{MAN['gtins']['n']:,} products of the modeling sample by GTIN with the training and test partition, "
    "the cross-validation folds, and the transport partition of each, the modeling dataset, and SHA-256 "
    f"checksums; the archived model reproduces the reported held-out predictions for all {MAN['gtins']['test']:,} "
    "test products.")
assert new != p.text
rewrite(p, new, GREEN)
p = par("Abbreviations: FDC, FoodData Central;")
rewrite(p, p.text.replace("Abbreviations: FDC,", "Abbreviations: DOI, digital object identifier; FDC,"), GREEN)
# ---- final wording corrections (pre-submission review) ----------------------------------
FIX = [("because their terms prohibit retention", "because the terms of service prohibit retention"),
       ("Implementation of fidelity was established", "Implementation fidelity was established"),
       ("3. Analysis of scripts and software", "3. Analysis scripts and software"),
       ("FVL, fruit, vegetables, and legume;", "FVL, fruit, vegetable, and legume;"),
       ("External-dataset feasibility", "Descriptive data-readiness assessment"),
       ("The external-dataset feasibility assessment used", "The descriptive data-readiness assessment used"),
       ("USDA external-dataset feasibility profiling", "USDA FoodData Central descriptive profiling"),
       ("FoodData Central external data-readiness assessment", "FoodData Central descriptive data-readiness assessment"),
       ("TABLE S2 Dataset sources and pinned identifiers", "Table S2. Dataset sources and pinned identifiers."),
       ("TABLE S3 Analysis and build scripts", "Table S3. Analysis and build scripts.")]
_pars = list(d.paragraphs) + [q for t_ in d.tables for r_ in t_.rows for c_ in r_.cells for q in c_.paragraphs]
for old, new in FIX:
    hit = [q for q in _pars if old in q.text]
    assert hit, f"S2S3 fix not found: {old}"
    for q in hit:
        rewrite(q, q.text.replace(old, new), GREEN)
print("renamed (declared -> entered):", rename_pass(d, GREEN))
d.save(OUT)
print(f"[written] {OUT}: Table S3 now lists {len(listed)} scripts ({len(missing)} added)")
