# Predicting Academic Resilience with Machine Learning (TIMSS 2019)

Which school, teacher, and student factors help students from disadvantaged homes
succeed in science? This project uses machine learning on **TIMSS 2019 Grade 8** data
to identify *academically resilient* students and the factors that predict their
success. The main case study is **Hong Kong**, with comparisons to **Singapore** and
groups of other countries.

## What is "academic resilience" here?

A student counts as **academically resilient** when they are:

1. in the **bottom 25% of socioeconomic status** within their country (measured by
   the TIMSS *Home Educational Resources* scale, `BSBGHER`), **and**
2. in the **top 25% of science achievement** within their country (first plausible
   value, `BSSSCI01`).

Low-SES students below that science cut-off count as non-resilient. The model
predicts which of the two groups a low-SES student belongs to.

## Method

| Step | What happens | Tools |
|------|--------------|-------|
| 1. Cleaning | TIMSS missing codes (9, 99, 996, 9999, …) are converted to `NaN` | pandas |
| 2. Imputation | Missing values are filled with a random-forest imputer | `missingpy.MissForest` |
| 3. Class balancing | Resilient students are a minority, so the classes are rebalanced | `imblearn` SMOTETomek |
| 4. Model comparison | Random Forest, Gradient Boosting, AdaBoost, XGBoost, LightGBM | scikit-learn, xgboost, lightgbm |
| 5. Feature selection | Gini importance ranking plus incremental 10-fold cross-validation (ROC AUC) | scikit-learn |
| 6. Interpretation | SHAP values and partial dependence plots | shap, scikit-learn |

## Key results (Hong Kong)

A Random Forest trained on **10 selected predictors** reached about **0.88 accuracy
and 0.88 ROC AUC** on the held-out test set. That is comparable to the model with all
21 candidate variables, so the smaller model is easier to interpret at little cost.

The 10 predictors kept in the final model:

- Students Confident in Science (`BSBGSCS`)
- Students Like Learning Science (`BSBGSLS`)
- Students Value Science (`BSBGSVS`)
- Home Resources for Learning (`BSBGHER`)
- Instructional Clarity in Science Lessons (`BSBGICS`)
- Instructional Time in Science (`BTBS14`)
- Percentage of Students Taught Biology Topics (`BTDSBIO`)
- Students' Sense of School Belonging (`BSBGSSB`)
- School Emphasis on Academic Success (`BCBGEAS`)
- Percentage of Students Taught Physical Science Topics (`BTDSPHY`)

Student attitudes toward science (confidence, enjoyment, valuing science) and school
emphasis on academic success were consistently among the strongest predictors.

## Repository contents

| Notebook | Description |
|----------|-------------|
| [`RL_ML_HK.ipynb`](RL_ML_HK.ipynb) | **Main analysis for Hong Kong.** Imputation, resilience labels, SMOTETomek, model comparison, feature selection, ROC curves, SHAP, and partial dependence plots. |
| [`RL_ML_HK SG.ipynb`](RL_ML_HK%20SG.ipynb) | The same pipeline applied to Hong Kong and Singapore data. |
| [`RL_ML_Full country.ipynb`](RL_ML_Full%20country.ipynb) | Cross-country extension. Merges country-level indicators (GDP, GDP per capita, GINI, HDI), groups countries by cultural region (English-speaking, Confucian, Southeast Asian, Africa and Middle East), tunes hyperparameters, and visualizes a decision tree. |
| [`ML_reading_hk.ipynb`](ML_reading_hk.ipynb) | Exploratory side analysis comparing regression models (GBM, AdaBoost, Extra Trees, RF, XGBoost, LightGBM, SVR, Lasso) for predicting math scores from a PISA-style dataset. |

## Data

The data is **not included** in this repository. TIMSS 2019 data is publicly available
from the IEA:

- TIMSS 2019 International Database: <https://timss2019.org/international-database/>
- IEA Data Repository: <https://www.iea.nl/data-tools/repository/timss>

Country-level indicators (GDP, GDP per capita, GINI) come from the
[World Bank Open Data](https://data.worldbank.org/), and HDI from the
[UNDP Human Development Reports](https://hdr.undp.org/data-center).

To rerun the notebooks, export the relevant TIMSS variables to CSV and put the files in
a `data/` folder next to the notebooks. The notebooks read from `data/<file name>.csv`;
the expected file names are in each notebook's `pd.read_csv(...)` calls.

## Setup

The analysis ran on **Python 3.8**. `missingpy` only works with older scikit-learn
releases, so use the pinned versions:

```bash
conda create -n resilience python=3.8
conda activate resilience
pip install -r requirements.txt
jupyter notebook
```

## Author

Created by [@karrieFF](https://github.com/karrieFF) as a 2022 research project on
academic resilience and educational equity.

## License

Code is released under the [MIT License](LICENSE). TIMSS data is subject to the
[IEA's terms of use](https://www.iea.nl/data-tools/repository).
