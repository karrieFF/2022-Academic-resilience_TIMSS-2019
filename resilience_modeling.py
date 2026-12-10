"""Training-only preprocessing, feature selection, and classification metrics."""

import numpy as np
import pandas as pd
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score


def make_pipeline(classifier=None, feature_count=None, random_state=0):
    """Build a pipeline that refits every learned step inside each CV fold.

    IterativeImputer with random forests replaces the legacy MissForest API.
    It learns on training predictors only, without SES/score-derived labels.
    SMOTE needs at least six minority-class training examples with its default
    five neighbors; use fewer neighbors explicitly when studying small cohorts.
    """
    steps = [("imputer", IterativeImputer(
        estimator=RandomForestRegressor(n_estimators=50, random_state=random_state),
        max_iter=5,
        keep_empty_features=True,
        random_state=random_state,
    ))]
    if feature_count is not None:
        steps.append(("selector", SelectFromModel(
            RandomForestClassifier(random_state=random_state),
            threshold=-np.inf,
            max_features=feature_count,
        )))
    steps.extend([
        ("resampler", SMOTETomek(
            random_state=random_state,
            smote=SMOTE(random_state=random_state),
        )),
        ("classifier", classifier if classifier is not None else
         RandomForestClassifier(random_state=random_state)),
    ])
    return Pipeline(steps)


def training_cv(target, n_splits=10, random_state=0):
    """Return stratified folds after checking class and SMOTE sample counts."""
    counts = target.value_counts()
    if len(counts) != 2:
        raise ValueError("Training requires both resilient and non-resilient students")
    minority = int(counts.min())
    if n_splits < 2 or minority < n_splits:
        raise ValueError("Reduce CV_SPLITS: each class needs at least that many students")
    if minority - int(np.ceil(minority / n_splits)) < 6:
        raise ValueError("Too few minority-class training students for SMOTE in each fold")
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def select_feature_count(features, target, cv, random_state=0):
    """Compare feature counts on training folds, refitting rankings in each fold."""
    rows = []
    for count in range(1, features.shape[1] + 1):
        scores = cross_val_score(
            make_pipeline(feature_count=count, random_state=random_state),
            features, target, cv=cv, scoring="roc_auc", error_score="raise",
        )
        rows.append({"feature_count": count, "mean_auc": scores.mean(),
                     "std_auc": scores.std()})
    return pd.DataFrame(rows)


def classification_metrics(model, features, target):
    """Evaluate classes with accuracy/recall and probabilities with ROC AUC."""
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]
    return {
        "accuracy": accuracy_score(target, predictions),
        "recall": recall_score(target, predictions, zero_division=0),
        "roc_auc": roc_auc_score(target, probabilities),
    }


def feature_importance(model, feature_names):
    """Return named importances for a fitted pipeline, including its selector."""
    names = np.asarray(feature_names)
    imputer = model.named_steps["imputer"]
    if hasattr(imputer, "feature_names_in_"):
        names = np.asarray(imputer.get_feature_names_out())
    if "selector" in model.named_steps:
        names = names[model.named_steps["selector"].get_support()]
    values = model.named_steps["classifier"].feature_importances_
    if len(names) != len(values):
        raise ValueError("Imputation dropped empty columns; check predictor missingness")
    return pd.Series(values, index=names, name="importance").sort_values(ascending=False)
