# Predicting Academic Resilience with Machine Learning (TIMSS 2019)

Which student, teacher, and school factors predict science success among students
from disadvantaged homes? This project studies TIMSS 2019 Grade 8 students in
Hong Kong, with Hong Kong–Singapore and cross-country extensions.

## Run the analysis

Use Python 3.9 and open Jupyter from the repository root:

```bash
conda create -n resilience python=3.9
conda activate resilience
pip install -r requirements.txt
jupyter notebook
```

Put the input CSVs in `data/`, open a notebook, review its configuration cell, and
run all cells in order. Generated files go into a notebook-specific subdirectory
of `outputs/`, which is ignored by Git. No intermediate files need to be renamed
or copied back into `data/`.

| Notebook | Input CSV(s) | Purpose |
|----------|--------------|---------|
| [`RL_ML_HK.ipynb`](RL_ML_HK.ipynb) | `1-HK_machine learning .csv` | Main Hong Kong classification analysis, ROC curves, SHAP, and partial dependence |
| [`RL_ML_HK SG.ipynb`](RL_ML_HK%20SG.ipynb) | `1-Raw HK & SG.csv` | Same workflow, selecting both Hong Kong (344) and Singapore (702) by default |
| [`RL_ML_Full country.ipynb`](RL_ML_Full%20country.ipynb) | `1-Mixed -Used Variables_WC.csv`, `Country_level Data.csv`, `GDP.csv`, `GDP per capital.csv`, `GINI.csv`, `HDI.csv` | Merge country indicators, tune a baseline forest, and visualize an example tree |
| [`Exploratory_HK.ipynb`](Exploratory_HK.ipynb) | `1-HK_machine learning .csv` | Missing-value summaries and gender-code group effect sizes |
| [`ML_reading_hk.ipynb`](ML_reading_hk.ipynb) | `imputed_3.csv` | Separate exploratory regression analysis predicting `PV1MATH` |

Historical input filenames, including spaces, are retained. Change `INPUT_FILE`
and `SELECTED_COUNTRIES` in the configuration cell when using a different export.
The cross-country notebook also provides the original country-group code lists.

## Data preparation

Each classification input needs `IDCNTRY`, `BSBGHER` (SES), `BSSSCI01` (science
plausible value 1), and the historical contiguous predictor block from `BTBS14`
through `ITSEX`. The notebook prints the predictor list: check it against your CSV
schema when changing exports. Science outcomes, country identifiers, and the
resilience label cannot occur inside that predictor block.

Blank strings and CSV nulls become missing values. **Configure
`MISSING_CODES_BY_COLUMN` using the source codebook** if your export uses numeric
missing codes. A numeric value such as `9` is not automatically removed, because
it may be valid for another variable. The same configuration is needed in the
exploratory notebook. Predictor values must be numeric after cleaning.

Country indicator CSVs need `Country` and `2019`; the country lookup needs
`Country` and `IDCNTRY`. Merge keys must be unique. The extension includes GDP per
capita, GINI, and HDI as predictors and retains the original exclusion of total
GDP. Missing indicator values are handled by training-only imputation; entirely
missing training predictors raise an error so a failed merge is visible.

## Resilience definition

Within each country, use students with observed SES and science scores:

1. Select `floor(n × 0.25)` students with the lowest `BSBGHER`. Resolve SES ties in
   input order to keep an exact-sized group.
2. Find the science score of the `floor(n × 0.25)`-th highest-scoring student in
   that country's observed cohort.
3. Label selected low-SES students at or above that science cutoff `1` (resilient),
   and the rest `0`. Include science-score ties at the cutoff.

The notebooks report how many students are excluded for missing label-defining
values. SES and achievement are not imputed to construct the outcome. These are
cohort-relative definitions; the thresholds are computed before model splitting,
not learned as a prospective classification rule for future students. Student row
indices are preserved so exploratory summaries can match original records.

## Training and evaluation

All three classification notebooks use the same sequence:

1. Configure, load, validate, clean, and define the country-specific cohort.
2. Hold out 25% of students with a stratified split and a fixed random seed.
3. Compare classifiers using stratified training cross-validation (10 folds by
   default). Every fold fits its own preprocessing and resampling pipeline.
4. Fit an iterative random-forest imputer on training predictors, select features
   when requested, apply SMOTETomek to training rows, and train the classifier.
5. Select the number of predictors using training folds. Relearn feature rankings
   inside each fold; do not rank on the full dataset before cross-validation.
6. Evaluate the baseline and selected forest on the held-out data, using class
   predictions for accuracy/recall and probabilities for ROC AUC and ROC curves.

`resilience_utils.py` contains cleaning, validation, and cohort definitions.
`resilience_modeling.py` contains pipeline construction, training cross-validation,
feature selection, and metrics. The notebooks contain configuration, analysis
steps, tables, and plots.

The imputer now uses scikit-learn `IterativeImputer` with
`RandomForestRegressor`, replacing `missingpy.MissForest` and its private import
workaround. This is a different implementation, so imputed values may change.
The cross-country baseline is tuned separately; incremental feature-count
selection uses the shared default forest, rather than claiming joint tuning of
both hyperparameters and feature count.

Default SMOTE needs at least six minority-class examples in each training fold.
Reduce `CV_SPLITS` for smaller cohorts; the helper checks sample counts before
training. Forest imputation and testing every feature count can be slow.

## Interpretation and limits

SHAP values and partial dependence describe model associations, not causal
contributions. The retained numeric treatment of category codes and SMOTE can
produce interpolated category values; evaluate a categorical-aware approach
before treating those values as substantive measurements.

The random split measures student-level prediction within the chosen cohort.
It does not estimate performance at unseen schools or countries. The current
workflow uses one plausible value and does not implement TIMSS survey weights,
replicate weights, or school-grouped evaluation. Those require a separate
research-method decision.

The math regression side analysis starts from an externally imputed CSV whose
preprocessing is unknown. Its table is exploratory. MSE and RMSE are now computed
separately with the correct units.

## Historical results

The original analysis reported approximately 0.88 accuracy and 0.88 ROC AUC for a
10-predictor Hong Kong model. These are historical figures, **not validated results
for the refactored workflow**. The old code resampled before splitting, calculated
AUC from class labels, and used different label cutoffs and imputation. Rerun the
notebooks with the source data to obtain new results. Saved notebook outputs have
been cleared to avoid presenting old figures as current results.

## Checks

Run the helper and synthetic-pipeline tests after installing dependencies:

```bash
python -m unittest discover -s tests -v
```

These tests do not substitute for running the real-data analysis. The source data
is not included in the repository.

## Data sources

- [TIMSS 2019 International Database](https://timss2019.org/international-database/)
- [IEA Data Repository](https://www.iea.nl/data-tools/repository/timss)
- [World Bank Open Data](https://data.worldbank.org/) for GDP, GDP per capita, GINI
- [UNDP Human Development Reports](https://hdr.undp.org/data-center) for HDI

## Author and license

Created by [@karrieFF](https://github.com/karrieFF) as a 2022 research project on
academic resilience and educational equity. Code is released under the
[MIT License](LICENSE); TIMSS data is subject to the
[IEA's terms of use](https://www.iea.nl/data-tools/repository).
