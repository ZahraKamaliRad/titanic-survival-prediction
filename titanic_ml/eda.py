"""Explore the raw Titanic dataset and export reproducible statistical figures."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .paths import FIGURES_DIR, REPORTS_DIR
from .preprocessing import load_dataset, save_plot


AGE_BANDS = ["Under 13", "13-25", "26-59", "60+", "Unknown"]


def describe_dataset(data):
    print("\n=== First five passengers ===")
    print(data.head())
    print("\n=== Last five passengers ===")
    print(data.tail())
    print(f"\nShape: {data.shape[0]} rows, {data.shape[1]} columns")
    print("Columns:", data.columns.tolist())
    print("\n=== Data types and non-null counts ===")
    data.info()
    print(data.dtypes)
    print("\n=== Numeric summary ===")
    print(data.describe())
    print("\n=== Categorical summary ===")
    print(data.select_dtypes(exclude=np.number).describe())
    print("\n=== Missing values ===")
    print(data.isna().sum())
    missing_pct = data.isna().mean().mul(100)
    print(missing_pct[missing_pct > 0].sort_values(ascending=False).round(2))
    print("\n=== Unique values and duplicate rows ===")
    print(data.nunique())
    print("Duplicate rows:", data.duplicated().sum())
    for column in ["Survived", "Pclass", "Sex", "Embarked"]:
        print(f"\n=== {column} counts ===")
        print(data[column].value_counts())
    print("\n=== Pearson correlations ===")
    print(data.select_dtypes(include=np.number).corr().round(2))


def save_passenger_summary(data):
    """Export grouped counts so the dashboard works without individual records."""
    age_band = pd.cut(data["Age"], bins=[0, 13, 26, 60, np.inf],
                      labels=AGE_BANDS[:-1], right=False)
    summary = (
        data.assign(AgeBand=age_band.astype("string").fillna("Unknown"))
        .groupby(["Pclass", "Sex", "AgeBand"], observed=True)
        .agg(Passengers=("Survived", "size"), Survivors=("Survived", "sum"))
        .reset_index()
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(REPORTS_DIR / "passenger_summary.csv", index=False)
    return summary


def plot_eda(data):
    sns.set_theme(style="whitegrid", palette="muted")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(data.isna(), cbar=True, yticklabels=False, cmap="viridis", ax=ax)
    ax.set_title("Missing values by passenger and feature")
    save_plot(fig, "01_missing_heatmap.png", FIGURES_DIR)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(data["Age"].dropna(), bins=30, color="#247f78", edgecolor="white")
    ax.set(title="Passenger age distribution", xlabel="Age (years)", ylabel="Passengers")
    save_plot(fig, "02_age_distribution.png", FIGURES_DIR)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x="Sex", y="Survived", hue="Sex", data=data, ax=ax,
                palette=["#56778d", "#247f78"], legend=False, seed=42)
    ax.set(title="Survival rate by sex", xlabel="Sex", ylabel="Survival rate", ylim=(0, 1))
    save_plot(fig, "03_survival_by_sex.png", FIGURES_DIR)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x="Pclass", y="Survived", hue="Pclass", data=data, ax=ax,
                palette="crest", legend=False, seed=42)
    ax.set(title="Survival rate by passenger class", xlabel="Passenger class",
           ylabel="Survival rate", ylim=(0, 1))
    save_plot(fig, "04_survival_by_class.png", FIGURES_DIR)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(x="Pclass", y="Fare", hue="Pclass", data=data, ax=ax,
                palette="Set2", legend=False)
    ax.set(title="Fare distribution by passenger class", xlabel="Passenger class", ylabel="Fare")
    save_plot(fig, "05_fare_by_class.png", FIGURES_DIR)

    fig, ax = plt.subplots(figsize=(8, 6))
    correlation = data.select_dtypes(include=np.number).corr()
    sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1,
                vmax=1, center=0, ax=ax)
    ax.set_title("Pearson correlation matrix")
    save_plot(fig, "06_correlation_heatmap.png", FIGURES_DIR)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.countplot(x="Embarked", hue="Embarked", data=data, ax=ax,
                  palette="deep", legend=False)
    ax.set(title="Passengers by embarkation port", xlabel="Port (C, Q, S)", ylabel="Passengers")
    save_plot(fig, "07_embarked_count.png", FIGURES_DIR)


def main():
    data = load_dataset()
    describe_dataset(data)
    save_passenger_summary(data)
    plot_eda(data)
    print(f"\nEDA figures and aggregate summary saved to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
