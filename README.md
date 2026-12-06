# NutriScore ML

Code for the article "Estimating the Nutri-Score Grade of Packaged Foods from Incomplete Label Data:
Development and Data-Readiness Assessment of a Machine Learning Model for Front-of-Pack Nutrient
Profiling" (Nutrients, revision 2).

When a product's fruit, vegetable, and legume (FVL) percentage is missing, a LightGBM model estimates
it from the nutrient panel and the ingredient text, and a version-pinned 2023 Nutri-Score scorer then
assigns the grade from the completed input. The model is developed on the FVL values entered in Open
Food Facts product records; USDA FoodData Central is profiled descriptively for data readiness.

## Archived release

The code, the list of the 12,565 products of the modeling sample with every partition used in the
article, the modeling dataset, and the trained FVL estimator are archived on Zenodo:
https://doi.org/10.5281/zenodo.24883583

The data and model files are kept in the Zenodo archive only; this repository holds the code.

## Repository layout

```
scripts/            every analysis and build script (88 files), including
  nutriscore_2023.py      the version-pinned official 2023 Nutri-Score scorer
  rerun_revision.sh       the order in which the revision analyses are run
ref/
  category_flags.json     category-flag sets used by the scorer
  VALIDATION.md           scorer validation record
requirements.txt    Python package versions used
package.json        Node dependencies for the original Word builders
```

Table S3 of the Supplementary Materials gives the purpose of each script.

## Source data

Open Food Facts snapshot: Hugging Face dataset `openfoodfacts/product-database`, file `food.parquet`,
commit 1855a5a9e906db6538c24c3b22c6631711430755 (Open Database License). USDA FoodData Central Branded
Foods, accessed 2026-06-11 (public domain). The Open Food Facts category taxonomy used by the scripts is
included in the Zenodo archive (`code/ref/`).

## Reproducing the held-out result

Download the Zenodo archive and run, from its root:

    PYTHONPATH=code/scripts python model/predict_fvl.py

## License

Code: MIT License (see `LICENSE`). The data and model files in the Zenodo archive carry their own
licenses (ODbL for the data, CC BY 4.0 for the model).
