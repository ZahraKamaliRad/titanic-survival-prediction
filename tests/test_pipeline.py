"""Regression checks for the training/inference boundary and saved demo model."""

import unittest

import joblib
import numpy as np
import pandas as pd

from titanic_ml.paths import MODEL_PATH, REPORTS_DIR
from titanic_ml.preprocessing import TitanicPreprocessor, split_dataset


def sample_passengers():
    rows = []
    for i in range(24):
        female = i % 2 == 0
        rows.append({
            "PassengerId": i + 1,
            "Survived": i % 2,
            "Pclass": 1 + i % 3,
            "Name": f"Example, {'Mrs' if female else 'Mr'}. Passenger {i}",
            "Sex": "female" if female else "male",
            "Age": float(18 + i),
            "SibSp": i % 3,
            "Parch": i % 2,
            "Fare": float(10 + 3 * i),
            "Embarked": ["S", "C", "Q"][i % 3],
        })
    return pd.DataFrame(rows)


class PreprocessingTests(unittest.TestCase):
    def test_stratified_split_keeps_passenger_ids_disjoint(self):
        raw = sample_passengers()
        train, test, y_train, y_test = split_dataset(raw)
        self.assertFalse(set(train.PassengerId) & set(test.PassengerId))
        self.assertEqual(len(train) + len(test), len(raw))
        self.assertEqual(len(y_train) + len(y_test), len(raw))
        self.assertEqual(set(y_train), {0, 1})
        self.assertEqual(set(y_test), {0, 1})

    def test_imputation_and_transform_use_only_training_statistics(self):
        raw = sample_passengers()
        train = raw.drop(columns="Survived")
        preprocessor = TitanicPreprocessor(min_title_count=2).fit(train)
        expected_age = train.groupby(["Pclass", "Sex"])["Age"].median()
        pd.testing.assert_series_equal(preprocessor.age_medians_, expected_age)
        before_scaler = preprocessor.encoder_.named_transformers_["scale"].mean_.copy()
        before_titles = list(preprocessor.frequent_titles_)

        new = train.iloc[[0]].copy()
        new["Name"] = "Example, Dr. New Passenger"
        new["Age"] = np.nan
        new["Fare"] = np.nan
        new["Embarked"] = None
        imputed = preprocessor.impute(new)
        self.assertEqual(imputed.iloc[0].Age, expected_age.loc[(1, "female")])
        self.assertEqual(imputed.iloc[0].Fare, train.Fare.median())
        self.assertEqual(preprocessor.engineer(new).iloc[0].Title, "Rare")
        transformed = preprocessor.transform(new)
        self.assertEqual(list(transformed.columns), list(preprocessor.get_feature_names_out()))
        self.assertFalse(transformed.isna().any().any())
        np.testing.assert_array_equal(before_scaler, preprocessor.encoder_.named_transformers_["scale"].mean_)
        self.assertEqual(before_titles, preprocessor.frequent_titles_)

    def test_saved_pipeline_predicts_raw_passenger(self):
        model = joblib.load(MODEL_PATH)
        passenger = sample_passengers().iloc[[0]].drop(columns=["Survived", "PassengerId"])
        probabilities = model.predict_proba(passenger)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))
        self.assertIn(model.predict(passenger)[0], [0, 1])
        self.assertIsInstance(model.named_steps["preprocessor"], TitanicPreprocessor)

    def test_aggregate_reports_match_and_model_selection_is_cv_based(self):
        summary = pd.read_csv(REPORTS_DIR / "passenger_summary.csv")
        self.assertEqual(summary.Passengers.sum(), 891)
        self.assertEqual(summary.Survivors.sum(), 342)
        metrics = pd.read_csv(REPORTS_DIR / "model_metrics.csv")
        self.assertEqual(int(metrics.Selected.sum()), 1)
        self.assertTrue(metrics.loc[metrics.CV_f1.idxmax(), "Selected"])


if __name__ == "__main__":
    unittest.main()
