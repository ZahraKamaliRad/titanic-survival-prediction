"""Train, compare, evaluate and reuse Titanic classification models."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay,
    f1_score, make_scorer, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .preprocessing import (
    RANDOM_STATE, TitanicPreprocessor, export_preprocessed,
    load_dataset, save_plot, split_dataset,
)
from .paths import FIGURES_DIR, MODEL_PATH, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR
import matplotlib.pyplot as plt
import seaborn as sns


def candidate_models():
    return {
        "Baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=6, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def compare_models(X_train, y_train):
    """Use identical training-only CV folds; fit preprocessing separately in each."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scorers = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    pipelines = {}
    rows = []
    for name, estimator in candidate_models().items():
        pipeline = Pipeline([
            ("preprocessor", TitanicPreprocessor()),
            ("classifier", estimator),
        ])
        scores = cross_validate(pipeline, X_train, y_train, cv=folds, scoring=scorers, error_score="raise")
        row = {"Model": name}
        for metric in scorers:
            row[f"CV_{metric}"] = scores[f"test_{metric}"].mean()
            row[f"CV_{metric}_std"] = scores[f"test_{metric}"].std()
        rows.append(row)
        pipelines[name] = pipeline
        print(f"{name:20s} CV F1={row['CV_f1']:.3f} | ROC AUC={row['CV_roc_auc']:.3f}")

    metrics = pd.DataFrame(rows).sort_values(["CV_f1", "CV_roc_auc"], ascending=False).reset_index(drop=True)
    # Freeze model selection using only CV results, before touching the holdout.
    best_name = metrics.iloc[0]["Model"]
    metrics["Selected"] = metrics["Model"] == best_name
    return pipelines, metrics, best_name


def evaluate_model(pipeline, X_test, y_test):
    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    return {
        "Test_accuracy": accuracy_score(y_test, predictions),
        "Test_precision": precision_score(y_test, predictions, zero_division=0),
        "Test_recall": recall_score(y_test, predictions, zero_division=0),
        "Test_f1": f1_score(y_test, predictions, zero_division=0),
        "Test_roc_auc": roc_auc_score(y_test, probabilities),
    }, predictions, probabilities


def plot_evaluation(metrics, outcomes, best_name, y_test):
    sns.set_theme(style="whitegrid")
    names = metrics["Model"].tolist()
    positions = np.arange(len(names))
    colors = ["#267c73" if name == best_name else "#8ca3b5" for name in names]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].barh(positions, metrics["CV_f1"], xerr=metrics["CV_f1_std"], color=colors, capsize=4)
    axes[0].set_yticks(positions, names)
    axes[0].invert_yaxis()
    axes[0].set_title("Model selection - 5-fold CV F1 (mean +/- SD)")
    axes[0].set_xlim(0, 1)
    axes[0].set_xlabel("F1 score")

    axes[1].barh(positions - 0.18, metrics["Test_accuracy"], height=0.36, label="Accuracy", color="#4c78a8")
    axes[1].barh(positions + 0.18, metrics["Test_f1"], height=0.36, label="F1", color="#f28e2b")
    axes[1].set_yticks(positions, names)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 1)
    axes[1].set_title("Holdout evaluation - after model selection")
    axes[1].legend(loc="lower right")
    save_plot(fig, "model_comparison.png", FIGURES_DIR)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    predictions, _ = outcomes[best_name]
    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    ConfusionMatrixDisplay(cm, display_labels=["Not survived", "Survived"]).plot(
        ax=axes[0], cmap="Blues", colorbar=False,
    )
    axes[0].grid(False)
    axes[0].set_title(f"Confusion matrix - {best_name}")
    for name in names:
        _, probabilities = outcomes[name]
        fpr, tpr, _ = roc_curve(y_test, probabilities)
        auc = roc_auc_score(y_test, probabilities)
        axes[1].plot(fpr, tpr, label=f"{name} ({auc:.3f})", linewidth=2 if name == best_name else 1.4)
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.5)
    axes[1].set_xlabel("False positive rate")
    axes[1].set_ylabel("True positive rate")
    axes[1].set_title("ROC curves - holdout set")
    axes[1].legend(loc="lower right", fontsize=8)
    save_plot(fig, "model_evaluation.png", FIGURES_DIR)


def train_and_evaluate():
    for directory in (REPORTS_DIR, PROCESSED_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test = split_dataset(load_dataset())
    print(f"Raw train: {len(X_train)} | Raw test: {len(X_test)}")
    pipelines, metrics, best_name = compare_models(X_train, y_train)
    print(f"\nSelected by training CV F1: {best_name}")

    # Evaluate each fixed candidate on the same independent holdout, once.
    outcomes = {}
    test_rows = []
    for name, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)
        test_metrics, predictions, probabilities = evaluate_model(pipeline, X_test, y_test)
        test_rows.append({"Model": name, **test_metrics})
        outcomes[name] = predictions, probabilities
    metrics = metrics.merge(pd.DataFrame(test_rows), on="Model", validate="one_to_one")
    metrics.to_csv(REPORTS_DIR / "model_metrics.csv", index=False, float_format="%.6f")

    best = pipelines[best_name]
    predictions, probabilities = outcomes[best_name]
    report = classification_report(y_test, predictions, labels=[0, 1], output_dict=True, zero_division=0)
    class_metrics = {name: values for name, values in report.items() if isinstance(values, dict)}
    pd.DataFrame.from_dict(class_metrics, orient="index").to_csv(
        REPORTS_DIR / "classification_report.csv", index_label="Class", float_format="%.6f",
    )
    pd.DataFrame({
        "PassengerId": X_test["PassengerId"].to_numpy(),
        "Survived_actual": y_test.to_numpy(),
        "Survived_predicted": predictions,
        "Survival_probability": probabilities,
    }).to_csv(PROCESSED_DIR / "test_predictions.csv", index=False)

    # Save the whole pipeline so future passengers receive exactly the same transforms.
    joblib.dump(best, MODEL_PATH)
    export_preprocessed(best.named_steps["preprocessor"], X_train, X_test, y_train, y_test)
    plot_evaluation(metrics, outcomes, best_name, y_test)

    print("\nModel comparison:")
    columns = ["Model", "CV_f1", "Test_accuracy", "Test_precision", "Test_recall", "Test_f1", "Test_roc_auc"]
    print(metrics[columns].round(4).to_string(index=False))
    print("\nSelected model classification report:")
    print(classification_report(y_test, predictions, labels=[0, 1], zero_division=0))
    print(f"Saved trained pipeline: {MODEL_PATH.name}")


def predict_file(input_path, output_path):
    """Predict survival for new raw passenger records using the saved pipeline."""
    raw = pd.read_csv(input_path)
    model = joblib.load(MODEL_PATH)
    predicted = model.predict(raw)
    probability = model.predict_proba(raw)[:, 1]
    identifiers = {"PassengerId": raw["PassengerId"]} if "PassengerId" in raw.columns else {"Row": np.arange(1, len(raw) + 1)}
    results = pd.DataFrame({
        **identifiers,
        "Survived_predicted": predicted,
        "Survival_probability": probability,
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    print(f"Saved {len(results)} predictions to {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", type=Path, help="Raw passenger CSV for inference using best_model.joblib")
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR / "predictions.csv", help="Output CSV for --predict")
    args = parser.parse_args()
    if args.predict is None:
        train_and_evaluate()
    else:
        predict_file(args.predict, args.output)


if __name__ == "__main__":
    main()
