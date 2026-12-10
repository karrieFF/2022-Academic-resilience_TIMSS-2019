"""Synthetic integration checks; no TIMSS microdata is needed."""

import unittest

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from resilience_modeling import (
    classification_metrics, feature_importance, make_pipeline,
    select_feature_count, training_cv,
)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        values, labels = make_classification(
            n_samples=120, n_features=3, n_informative=2, n_redundant=0,
            weights=[0.65, 0.35], random_state=12,
        )
        cls.features = pd.DataFrame(values, columns=["a", "b", "c"])
        cls.features.loc[::7, "a"] = np.nan
        cls.target = pd.Series(labels)

    def test_pipeline_imputes_and_resamples_training_only(self):
        train, test, y_train, y_test = train_test_split(
            self.features, self.target, stratify=self.target, random_state=0,
        )
        model = make_pipeline(feature_count=2)
        model.set_params(imputer__estimator__n_estimators=3, imputer__max_iter=2,
                         classifier__n_estimators=10)
        model.fit(train, y_train)
        initial_means = model.named_steps["imputer"].initial_imputer_.statistics_.copy()
        np.testing.assert_allclose(initial_means, train.mean().values)
        self.assertEqual(len(model.predict(test)), len(test))
        model.predict(test.fillna(1000) + 1000)
        np.testing.assert_array_equal(
            initial_means, model.named_steps["imputer"].initial_imputer_.statistics_,
        )
        self.assertEqual(len(feature_importance(model, train.columns)), 2)
        self.assertEqual(set(classification_metrics(model, test, y_test)),
                         {"accuracy", "recall", "roc_auc"})

    def test_training_cv_and_feature_selection_run_with_missing_predictors(self):
        cv = training_cv(self.target, n_splits=2)
        scores = select_feature_count(self.features, self.target, cv)
        self.assertEqual(scores["feature_count"].tolist(), [1, 2, 3])
        self.assertTrue(scores["mean_auc"].between(0, 1).all())

    def test_auc_uses_probabilities_instead_of_class_labels(self):
        class ProbabilityModel:
            def predict(self, features):
                return np.array([0, 0, 0, 0])

            def predict_proba(self, features):
                positive = np.array([0.1, 0.2, 0.3, 0.4])
                return np.column_stack([1 - positive, positive])

        metrics = classification_metrics(ProbabilityModel(), np.zeros((4, 1)), [0, 0, 1, 1])
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["roc_auc"], 1.0)

    def test_too_small_minority_class_raises_before_cross_validation(self):
        with self.assertRaisesRegex(ValueError, "SMOTE"):
            training_cv(pd.Series([0] * 30 + [1] * 6), n_splits=2)


if __name__ == "__main__":
    unittest.main()
