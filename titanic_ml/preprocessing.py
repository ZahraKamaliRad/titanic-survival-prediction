"""Leakage-safe Titanic data preparation and diagnostic plots."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from .paths import FIGURES_DIR, PROCESSED_DIR, RAW_DATA_PATH

RANDOM_STATE = 42
TARGET = "Survived"
RAW_FEATURES = ["Pclass", "Name", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
SCALE_COLUMNS = ["Age", "Fare", "FamilySize"]


def load_dataset(path=RAW_DATA_PATH):
    """Remove true duplicate source rows while preserving individual passengers."""
    try:
        data = pd.read_csv(path)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Titanic data not found at {path}. See data/README.md for acquisition instructions."
        ) from error
    required = {"PassengerId", TARGET, *RAW_FEATURES}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing dataset columns: {sorted(missing)}")

    data = data.drop_duplicates().reset_index(drop=True)
    if data["PassengerId"].isna().any() or not data["PassengerId"].is_unique:
        raise ValueError("Every passenger must have a unique, non-missing PassengerId.")
    if data[TARGET].isna().any() or set(data[TARGET].unique()) != {0, 1}:
        raise ValueError("Survived must contain both binary classes (0 and 1).")
    return data


def split_dataset(data):
    """Split raw passengers before fitting any preprocessing statistics."""
    return train_test_split(
        data.drop(columns=[TARGET]), data[TARGET],
        test_size=0.2, random_state=RANDOM_STATE, stratify=data[TARGET],
    )


class TitanicPreprocessor(TransformerMixin, BaseEstimator):
    """Learn imputation, encoding, scaling and feature selection from training data."""

    def __init__(self, min_title_count=10, correlation_threshold=0.90):
        self.min_title_count = min_title_count
        self.correlation_threshold = correlation_threshold

    @staticmethod
    def raw_features(X):
        missing = set(RAW_FEATURES).difference(X.columns)
        if missing:
            raise ValueError(f"Missing passenger features: {sorted(missing)}")
        return X.loc[:, RAW_FEATURES].copy()

    @staticmethod
    def extract_titles(names):
        return names.astype("string").str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()

    def fit(self, X, y=None):
        raw = self.raw_features(X)

        # All learned statistics come from the training partition (or CV fold).
        self.age_medians_ = raw.groupby(["Pclass", "Sex"])["Age"].median()
        self.age_median_ = raw["Age"].median()
        self.embarked_mode_ = raw["Embarked"].mode().iloc[0]
        self.fare_median_ = raw["Fare"].median()
        fare = raw["Fare"].fillna(self.fare_median_)
        q1, q3 = fare.quantile([0.25, 0.75])
        iqr = q3 - q1
        self.fare_bounds_ = (max(0, q1 - 1.5 * iqr), q3 + 1.5 * iqr)

        title_counts = self.extract_titles(raw["Name"]).value_counts()
        self.frequent_titles_ = title_counts[title_counts >= self.min_title_count].index.tolist()

        engineered = self.engineer(raw)
        self.encoder_ = ColumnTransformer(
            [
                ("scale", StandardScaler(), SCALE_COLUMNS),
                ("embarked", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), ["Embarked"]),
                ("title", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Title"]),
            ],
            remainder="passthrough",
            verbose_feature_names_out=False,
        ).set_output(transform="pandas")
        encoded = self.encoder_.fit_transform(engineered)

        # Prefer original passenger characteristics over highly correlated derived
        # features. Low linear target correlation alone does not imply irrelevance.
        original_columns = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]
        ordered_columns = original_columns + [c for c in encoded.columns if c not in original_columns]
        correlation = encoded.corr().abs()
        self.selected_features_ = []
        self.dropped_features_ = []
        for column in ordered_columns:
            if encoded[column].nunique() <= 1:
                self.dropped_features_.append(column)
            elif (correlation.loc[self.selected_features_, column] > self.correlation_threshold).any():
                self.dropped_features_.append(column)
            else:
                self.selected_features_.append(column)
        return self

    def impute(self, X):
        raw = self.raw_features(X)
        groups = pd.MultiIndex.from_frame(raw[["Pclass", "Sex"]])
        group_ages = pd.Series(self.age_medians_.reindex(groups).to_numpy(), index=raw.index)
        raw["Age"] = raw["Age"].fillna(group_ages).fillna(self.age_median_)
        raw["Embarked"] = raw["Embarked"].fillna(self.embarked_mode_)
        raw["Fare"] = raw["Fare"].fillna(self.fare_median_)
        return raw

    def engineer(self, X):
        """Create features using the statistics learned in fit()."""
        raw = self.impute(X)
        features = raw.drop(columns=["Name"]).copy()

        # Keep valid extreme ages and cap fares within the training IQR bounds.
        features["Fare"] = np.log1p(raw["Fare"].clip(*self.fare_bounds_))
        # Age has only mild skew on the training data, so keep its original scale
        # before standardization. The original square-root step increased its skew.
        features["Sex"] = raw["Sex"].map({"female": 0, "male": 1})

        title = self.extract_titles(raw["Name"])
        features["Title"] = title.where(title.isin(self.frequent_titles_), "Rare")
        features["FamilySize"] = raw["SibSp"] + raw["Parch"] + 1
        features["IsAlone"] = (features["FamilySize"] == 1).astype(int)
        # Fixed, ordered intervals in actual years.
        features["AgeBin"] = pd.cut(
            raw["Age"], bins=[0, 13, 26, 60, np.inf], labels=False, right=False,
        ).astype(int)
        return features

    def transform(self, X):
        check_is_fitted(self, "selected_features_")
        encoded = self.encoder_.transform(self.engineer(X))
        return encoded.loc[:, self.selected_features_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "selected_features_")
        return np.asarray(self.selected_features_, dtype=object)


def save_plot(fig, filename, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_dir / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_preprocessing(preprocessor, X_train, y_train, y_test, output_dir):
    """All preprocessing diagnostics use training data only."""
    sns.set_theme(style="whitegrid")
    raw = preprocessor.raw_features(X_train)
    imputed = preprocessor.impute(X_train)
    engineered = preprocessor.engineer(X_train)
    encoded = preprocessor.encoder_.transform(engineered)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, frame, title in zip(axes, [raw, imputed], ["Before imputation", "After imputation"]):
        sns.heatmap(frame.isna(), cbar=False, yticklabels=False, cmap="viridis", ax=ax)
        ax.set_title(f"Training data - {title}")
    save_plot(fig, "step3_missing.png", output_dir)

    numeric_columns = ["Age", "Fare", "SibSp", "Parch"]
    capped = imputed.copy()
    capped["Fare"] = capped["Fare"].clip(*preprocessor.fare_bounds_)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for col_index, column in enumerate(numeric_columns):
        for row_index, frame in enumerate([imputed, capped]):
            ax = axes[row_index, col_index]
            sns.boxplot(y=frame[column], ax=ax, color="steelblue" if row_index == 0 else "lightcoral")
            ax.set_title(f"{column} - {'before' if row_index == 0 else 'after'}")
    save_plot(fig, "step4_boxplots.png", output_dir)

    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for col_index, column in enumerate(["Age", "Fare"]):
        for row_index, frame in enumerate([capped, engineered]):
            ax = axes[row_index, col_index]
            values = frame[column]
            ax.hist(values, bins=25, color="steelblue" if row_index == 0 else "coral", edgecolor="white")
            stage = "before" if row_index == 0 else "unchanged" if column == "Age" else "log1p"
            ax.set_title(f"{column} {stage} (skew={values.skew():.2f})")
    save_plot(fig, "step5_skewness.png", output_dir)

    corr = encoded.assign(Survived=y_train).corr()
    fig, ax = plt.subplots(figsize=(13, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation matrix - training data only")
    save_plot(fig, "step8_correlation.png", output_dir)

    fig, axes = plt.subplots(1, len(SCALE_COLUMNS), figsize=(12, 4))
    for ax, column in zip(axes, SCALE_COLUMNS):
        values = encoded[column]
        ax.hist(values, bins=25, color="mediumpurple", edgecolor="white")
        ax.set_title(f"{column}\nmean={values.mean():.2f}, std={values.std():.2f}")
    save_plot(fig, "step9_scaling.png", output_dir)

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, labels, name in zip(axes, [y_train, y_test], ["Train", "Test"]):
        counts = labels.value_counts().reindex([0, 1], fill_value=0)
        bars = ax.bar(["Not survived", "Survived"], counts, color=["salmon", "steelblue"])
        ax.bar_label(bars, padding=3)
        ax.set_title(f"{name} (n={len(labels)})")
        ax.set_ylabel("Passengers")
        ax.set_ylim(0, max(counts) * 1.15)
    save_plot(fig, "step10_train_test_split.png", output_dir)


def export_preprocessed(preprocessor, X_train, X_test, y_train, y_test,
                        output_dir=PROCESSED_DIR, figure_dir=FIGURES_DIR):
    train = preprocessor.transform(X_train)
    test = preprocessor.transform(X_test)
    if train.isna().any().any() or test.isna().any().any():
        raise ValueError("Preprocessing left missing values in the model inputs.")

    output_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(output_dir / "X_train.csv", index=False)
    test.to_csv(output_dir / "X_test.csv", index=False)
    y_train.to_csv(output_dir / "y_train.csv", index=False)
    y_test.to_csv(output_dir / "y_test.csv", index=False)
    combined = pd.concat([train, test]).sort_index()
    labels = pd.concat([y_train, y_test]).sort_index()
    combined.insert(0, TARGET, labels)
    combined.to_csv(output_dir / "titanic_preprocessed.csv", index=False)
    plot_preprocessing(preprocessor, X_train, y_train, y_test, figure_dir)

    print(f"Passengers: {len(train) + len(test)} | Train: {len(train)} | Test: {len(test)}")
    print(f"Selected features ({len(train.columns)}): {', '.join(train.columns)}")
    print(f"Dropped constant/highly correlated features: {preprocessor.dropped_features_}")
    print("Missing model values: 0")


def main():
    data = load_dataset()
    X_train, X_test, y_train, y_test = split_dataset(data)
    preprocessor = TitanicPreprocessor().fit(X_train, y_train)
    export_preprocessed(preprocessor, X_train, X_test, y_train, y_test)


if __name__ == "__main__":
    main()
