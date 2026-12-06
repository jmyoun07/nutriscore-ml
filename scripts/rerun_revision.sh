#!/bin/bash
# Re-run every analysis that depends on the declared-FVL target after the
# field-rule correction in extract_declared.py (revision, Reviewer 1 comments 1-2).
# Run from "raw data":  bash scripts/rerun_revision.sh <local|remote> [FIGDIR] [FDCDIR]
set -u
PY=/c/Users/jimmy/AppData/Local/Programs/Python/Python311/python.exe
export PYTHONIOENCODING=utf-8 PYTHONPATH=scripts
SNAP=https://huggingface.co/datasets/openfoodfacts/product-database/resolve/1855a5a9e906db6538c24c3b22c6631711430755/food.parquet
FIG=${2:-figures_rev}; FDC=${3:-}
mkdir -p logs "$FIG"
run() { local name=$1; shift; echo "[start] $name $(date +%T)"; "$PY" "$@" > "logs/$name.log" 2>&1; echo "[done ] $name rc=$? $(date +%T)"; }
if [ "$1" = local ]; then
  run fvl_strata            scripts/fvl_strata.py
  run figure_ci             scripts/figure_ci.py "$FIG"
  run direct_grade_baseline scripts/direct_grade_baseline.py
  run reference_grade_audit scripts/reference_grade_audit.py
  run missingness_valid     scripts/missingness_validation.py
  run category_feature      scripts/category_feature_audit.py
  run interpretability      scripts/make_interpretability.py "$FIG"
  run bootstrap_ci          scripts/bootstrap_ci.py
  run pilot_baseline        scripts/pilot_baseline.py
  run pilot_transport       scripts/pilot_transport.py
  run fvl_source_audit      scripts/fvl_source_audit.py
  run entered_value_check   scripts/entered_value_check_analysis.py
  run noise_sensitivity     scripts/noise_sensitivity.py
  run product_groups        scripts/related_products_audit.py --groups-only
  run embed_ingredients     scripts/embed_ingredients.py
  run cv_comparators        scripts/cv_comparators.py
  run language_analysis     scripts/language_analysis.py
  run fvl_error_direction   scripts/fvl_error_direction.py
  [ -n "$FDC" ] && run usda_readiness scripts/usda_readiness.py "$FDC"
  run fdc_overlap           scripts/fdc_overlap.py analyze   # "prepare" needs data/usda/_dl/fdc.zip; passes in ../FDC_overlap/
else
  run declared_fvl_audit    scripts/declared_fvl_audit.py "$SNAP"
  run transport_partition   scripts/transport_partition.py "$SNAP"
  run study_flow_audit      scripts/study_flow_audit.py "$SNAP"
  run missingness_by_group  scripts/missingness_by_group.py "$SNAP"   # read by missingness_validation.py (run "local" afterwards)
fi
echo ALLDONE
