# Titanic Survival Lab

An end-to-end binary classification project built with Python, scikit-learn, and Streamlit. The model predicts whether a hypothetical Titanic passenger would survive based on ticket class, sex, age, fare, family information, and embarkation port.

The project covers exploratory data analysis, leakage-safe preprocessing, feature engineering, model comparison, holdout evaluation, and interactive inference.

## Results

The selected model is **Logistic Regression**, chosen by its mean F1 score across five stratified cross-validation folds within the training set.

| Model | CV F1 | Holdout accuracy | Holdout F1 | Holdout ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| **Logistic Regression** | **0.768** | **84.92%** | **0.803** | **0.873** |
| Random Forest | 0.754 | 81.56% | 0.744 | 0.852 |
| Gradient Boosting | 0.747 | 80.45% | 0.724 | 0.852 |
| Decision Tree | 0.731 | 82.12% | 0.765 | 0.840 |
| Majority-class baseline | 0.000 | 61.45% | 0.000 | 0.500 |

- 891 labeled passengers, 712 training records, and 179 holdout records.
- 16 engineered model features and no remaining missing values in the processed inputs.
- The selected model classified 152 of the 179 holdout passengers correctly.

![Model comparison](reports/figures/model_comparison.png)

![Selected model confusion matrix and ROC curves](reports/figures/model_evaluation.png)

## Run the Streamlit dashboard

The dashboard includes a survival predictor, a filterable cohort explorer, and model evaluation. It uses the saved model pipeline and aggregate reports, so individual passenger records are not needed to run the demo.

Use Python 3.13 to reproduce the provided model environment.

```bash
python -m venv .venv
```

Activate the virtual environment.

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS or Linux
source .venv/bin/activate
```

Install dependencies and launch the app.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`. For Streamlit Community Cloud, select `app.py` as the entry point, use the Python version documented above, and let the platform install `requirements.txt`.

## Project structure

```text
.
├── app.py                         # Streamlit dashboard
├── titanic_ml/
│   ├── eda.py                     # Descriptive statistics, aggregate reports, figures
│   ├── preprocessing.py           # Custom fit/transform pipeline and feature engineering
│   ├── modeling.py                # CV, model training, holdout evaluation, CLI prediction
│   └── paths.py                   # Shared file locations
├── data/
│   ├── README.md                  # Data sources, terms, and acquisition instructions
│   ├── raw/                       # Local source CSV (Git-ignored)
│   └── processed/                 # Local train/test exports and predictions (Git-ignored)
├── models/
│   └── best_model.joblib           # Fitted model and preprocessing pipeline
├── reports/
│   ├── model_metrics.csv           # CV and holdout metrics for every candidate
│   ├── classification_report.csv   # Selected model's class-level metrics
│   ├── passenger_summary.csv       # Aggregated cohort counts
│   └── figures/                   # EDA, preprocessing, and model evaluation plots
├── examples/
│   └── passengers.csv              # Synthetic example inputs
├── tests/                         # Pipeline and dashboard regression checks
├── .github/workflows/ci.yml         # Automated repository checks
├── .streamlit/config.toml           # Dashboard theme
├── requirements.txt
└── LICENSE
```

## Reproduce the analysis and training

Obtain the labeled training dataset under its applicable data-source terms and save it as `data/raw/titanic.csv`. Follow the [data documentation](data/README.md) for source links and setup details.

```bash
python -m titanic_ml.eda
python -m titanic_ml.preprocessing
python -m titanic_ml.modeling
```

The modeling command performs the complete train/evaluate/export workflow, including preprocessing. Running the standalone preprocessing command is useful for inspecting its CSV and plot outputs independently.

### Methodology

1. Validate the raw schema and preserve individual passengers by checking unique IDs. Remove only identical source records.
2. Reserve a stratified 20% holdout before learning any preprocessing parameters. Use the fixed random state `42`.
3. Learn age medians by passenger class and sex, with a global fallback. Impute the embarkation port with its mode and fare with its median.
4. Cap extreme fares using training-only IQR bounds, apply `log1p`, extract titles, and engineer family size, solo travel, and age bands.
5. Encode categorical values and standardize Age, Fare, and FamilySize. Remove constant or highly correlated features when appropriate.
6. Fit each complete preprocessing/classification pipeline in five stratified training-only cross-validation folds. Compare Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and a majority-class baseline.
7. Select by mean CV F1 (ROC-AUC breaks ties), refit fixed candidates on the full training set, and evaluate on the independent holdout.
8. Persist the selected pipeline and export reports, figures, and local predictions.

Training and holdout metrics are available in [`reports/model_metrics.csv`](reports/model_metrics.csv). All reported results come from the stated fixed split; they are educational results on a small historical dataset. The predictions reflect historical correlations and should not be used for real-world safety decisions. No hyperparameter search was performed.

## Predict with the command line

The included example CSV contains only synthetic passengers and can be used without the raw dataset.

```bash
python -m titanic_ml.modeling --predict examples/passengers.csv --output data/processed/example_predictions.csv
```

Use these input fields for new passengers: `Pclass`, `Name`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, and `Embarked`. An optional `PassengerId` is preserved in the prediction output. Age, fare, and embarkation port may be missing; the fitted preprocessing pipeline applies its learned imputation rules.

The output contains the predicted survival class and its estimated probability. Only load trusted model artifacts. The saved pipeline uses the scikit-learn version pinned in `requirements.txt`; retrain after changing incompatible dependency versions.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover stratified splitting, train-only preprocessing, missing values and unseen titles, the saved model, aggregate reports, and interactive app behavior. The GitHub Actions workflow runs the test suite without the private local dataset.

## Data attribution and license

The data for the original implementation came from the [Data Science Dojo Titanic CSV](https://github.com/datasciencedojo/datasets/blob/master/titanic.csv). The [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic/data) provides the corresponding labeled dataset. See [data/README.md](data/README.md) for the applicable terms and redistribution considerations.

Passenger-level input and derived CSVs are excluded from Git. The included model contains learned preprocessing statistics and model parameters, and the published reports contain aggregate results.

Original project source code and documentation are licensed under the [MIT License](LICENSE). Third-party data is governed by its source terms.
