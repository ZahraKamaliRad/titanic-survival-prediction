"""Interactive Titanic survival dashboard backed by the saved scikit-learn pipeline."""

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from titanic_ml.paths import FIGURES_DIR, MODEL_PATH, REPORTS_DIR


AGE_BANDS = ["Under 13", "13-25", "26-59", "60+", "Unknown"]
PORTS = {
    "Southampton": "S",
    "Cherbourg": "C",
    "Queenstown": "Q",
    "Unknown": None,
}
@st.cache_data(show_spinner=False, max_entries=12)
def read_report(path, modified_ns):
    return pd.read_csv(path)


@st.cache_resource(show_spinner="Loading the prediction model...", max_entries=1)
def read_model(path, modified_ns):
    return joblib.load(path)


def report(name):
    path = REPORTS_DIR / name
    if path.is_file():
        return read_report(str(path), path.stat().st_mtime_ns)
    return None


def render_header(metrics, summary):
    st.title("Titanic Survival Lab")
    st.caption("Explore the passenger cohort, compare machine-learning models, and estimate survival for a hypothetical passenger.")

    selected = None
    if metrics is not None:
        selected_rows = metrics.loc[metrics["Selected"]]
        if not selected_rows.empty:
            selected = selected_rows.iloc[0]

    passengers = f"{summary['Passengers'].sum():,}" if summary is not None else "Unavailable"
    with st.grid(4, min_column_width=200, gap="small"):
        st.metric("Passenger records", passengers, border=True)
        st.metric("Holdout accuracy", f"{selected['Test_accuracy']:.1%}" if selected is not None else "—", border=True)
        st.metric("Holdout F1 score", f"{selected['Test_f1']:.3f}" if selected is not None else "—", border=True)
        st.metric("Holdout ROC-AUC", f"{selected['Test_roc_auc']:.3f}" if selected is not None else "—", border=True)


def predict_passenger(model, passenger):
    features = pd.DataFrame([passenger])
    prediction = int(model.predict(features)[0])
    probability = float(model.predict_proba(features)[0, 1])
    return {"prediction": prediction, "probability": probability, "profile": passenger}


def render_prediction(model, model_name):
    st.subheader("Estimate a passenger's survival")
    if model is None:
        st.info("The trained model is unavailable. Follow the data setup instructions, then run `python -m titanic_ml.modeling`.")
        return

    form_column, result_column = st.columns([1.3, 1], gap="large")
    with form_column:
        with st.form("passenger_profile"):
            st.markdown("#### Passenger profile")
            left, right = st.columns(2)
            with left:
                ticket_class = st.selectbox("Ticket class", [1, 2, 3], format_func=lambda value: f"Class {value}", key="ticket_class")
                sex = st.selectbox("Sex", ["female", "male"], format_func=str.title, key="sex")
                age = st.number_input("Age (years)", 0.0, 100.0, 30.0, step=1.0, key="age")
                age_unknown = st.checkbox("Age unknown", key="age_unknown")
                siblings_spouses = st.number_input("Siblings / spouses aboard", 0, 20, 0, key="siblings_spouses")
            with right:
                title = st.selectbox("Title", ["Mrs", "Miss", "Mr", "Master", "Rare"], key="title")
                port = st.selectbox("Embarkation port", list(PORTS), key="port")
                fare = st.number_input("Fare", 0.0, 1000.0, 50.0, step=1.0, key="fare")
                fare_unknown = st.checkbox("Fare unknown", key="fare_unknown")
                parents_children = st.number_input("Parents / children aboard", 0, 20, 0, key="parents_children")
            submitted = st.form_submit_button("Estimate survival", key="estimate_survival", type="primary", width="stretch")

    profile = {
        "Pclass": ticket_class,
        "Name": f"Example, {title}. Passenger",
        "Sex": sex,
        "Age": np.nan if age_unknown else age,
        "SibSp": siblings_spouses,
        "Parch": parents_children,
        "Fare": np.nan if fare_unknown else fare,
        "Embarked": PORTS[port],
    }
    if submitted or "latest_prediction" not in st.session_state:
        st.session_state.latest_prediction = predict_passenger(model, profile)

    result = st.session_state.latest_prediction
    probability = result["probability"]
    with result_column:
        with st.container(border=True):
            st.markdown("#### Estimated survival")
            st.metric("Probability of survival", f"{probability:.1%}")
            st.progress(probability)
            if result["prediction"] == 1:
                st.success("Predicted class: Survived")
            else:
                st.info("Predicted class: Did not survive")
            last_profile = result["profile"]
            age_label = "Unknown" if pd.isna(last_profile["Age"]) else f"{last_profile['Age']:g} years"
            fare_label = "Unknown" if pd.isna(last_profile["Fare"]) else f"{last_profile['Fare']:g}"
            st.caption(
                f"Last submitted profile: Class {last_profile['Pclass']} · {last_profile['Sex'].title()} · "
                f"Age {age_label} · Fare {fare_label}"
            )
            st.caption(f"Model: {model_name}. Predictions use historical patterns and are intended for learning.")


def render_survival_chart(summary, column, label, order):
    grouped = summary.groupby(column, as_index=False)[["Passengers", "Survivors"]].sum()
    grouped["Survival rate"] = grouped["Survivors"] / grouped["Passengers"]
    grouped["Group"] = grouped[column].astype(str)
    grouped["Order"] = grouped["Group"].map({name: index for index, name in enumerate(order)})
    chart_data = grouped.sort_values("Order")[["Group", "Survival rate", "Passengers", "Survivors"]]
    chart_data = chart_data.rename(columns={"Group": label})
    highest = chart_data.loc[chart_data["Survival rate"].idxmax()]
    st.echarts_chart(
        {
            "dataset": {"source": chart_data},
            "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
            "xAxis": {"type": "category"},
            "yAxis": {"min": 0, "max": 1, "axisLabel": {"formatter": "percent"}},
            "series": [{
                "type": "bar", "name": "Survival rate", "barMaxWidth": 78,
                "encode": {"x": label, "y": "Survival rate", "tooltip": ["Survival rate"]},
                "label": {"show": True, "position": "top", "formatter": "percent"},
            }],
        },
        key=f"survival_{column}", height=265, width="stretch",
        alt=f"Historical survival by {label.lower()}; highest for {highest[label]} at {highest['Survival rate']:.1%} in the selected cohort.",
    )


def render_explorer(summary):
    st.subheader("Explore the passenger cohort")
    if summary is None:
        st.info("The cohort summary is unavailable. Run `python -m titanic_ml.eda` to create the report.")
        return

    left, middle, right = st.columns(3)
    classes = left.multiselect("Ticket classes", [1, 2, 3], default=[1, 2, 3], key="filter_class")
    sexes = middle.multiselect("Sex", ["female", "male"], default=["female", "male"], format_func=str.title, key="filter_sex")
    ages = right.multiselect("Age groups", AGE_BANDS, default=AGE_BANDS, key="filter_age")
    filtered = summary.loc[
        summary["Pclass"].isin(classes) & summary["Sex"].isin(sexes) & summary["AgeBand"].isin(ages)
    ].copy()
    if filtered.empty:
        st.info("No passengers match the selected filters.")
        return

    passengers = int(filtered["Passengers"].sum())
    survivors = int(filtered["Survivors"].sum())
    with st.grid(3, min_column_width=180, gap="small"):
        st.metric("Filtered passengers", f"{passengers:,}", border=True)
        st.metric("Survivors", f"{survivors:,}", border=True)
        st.metric("Historical survival rate", f"{survivors / passengers:.1%}", border=True)

    filtered["Sex"] = filtered["Sex"].str.title()
    first, second = st.columns(2, gap="large")
    with first:
        st.markdown("#### Survival by ticket class")
        render_survival_chart(filtered, "Pclass", "Passenger class", ["1", "2", "3"])
    with second:
        st.markdown("#### Survival by sex")
        render_survival_chart(filtered, "Sex", "Sex", ["Female", "Male"])
    st.markdown("#### Survival by age group")
    render_survival_chart(filtered, "AgeBand", "Age group", AGE_BANDS)

    with st.expander("View grouped passenger counts"):
        counts = filtered.rename(columns={"Pclass": "Ticket class", "AgeBand": "Age group"})
        counts["Survival rate"] = counts["Survivors"] / counts["Passengers"]
        st.dataframe(counts, hide_index=True, width="stretch", alt="Passenger and survivor counts grouped by class, sex, and age band for the selected cohort.", column_config={
            "Survival rate": st.column_config.NumberColumn(format="percent"),
        })
    st.caption("Charts use grouped historical counts covering the 891 labeled passengers. No individual records are distributed with the dashboard.")


def render_evaluation(metrics):
    st.subheader("Compare classifier performance")
    if metrics is None:
        st.info("The performance report is unavailable. Run `python -m titanic_ml.modeling` to generate it.")
        return

    st.caption("Models are ranked by mean F1 in five training-only cross-validation folds. Holdout metrics were measured after selection.")
    table = metrics[["Model", "Selected", "CV_f1", "Test_accuracy", "Test_precision", "Test_recall", "Test_f1", "Test_roc_auc"]].copy()
    table = table.rename(columns={
        "CV_f1": "CV F1", "Test_accuracy": "Accuracy", "Test_precision": "Precision",
        "Test_recall": "Recall", "Test_f1": "Test F1", "Test_roc_auc": "ROC-AUC",
    })
    st.dataframe(table, hide_index=True, width="stretch", alt="Candidate classifiers ranked by cross-validation F1 with independent holdout metrics.", column_config={
        "CV F1": st.column_config.NumberColumn(format="%.3f"),
        "Accuracy": st.column_config.NumberColumn(format="percent"),
        "Precision": st.column_config.NumberColumn(format="percent"),
        "Recall": st.column_config.NumberColumn(format="percent"),
        "Test F1": st.column_config.NumberColumn(format="%.3f"),
        "ROC-AUC": st.column_config.NumberColumn(format="%.3f"),
    })
    figures = {
        "model_comparison.png": "Cross-validation F1 ranking and holdout accuracy and F1 for all candidate models.",
        "model_evaluation.png": "Selected model's confusion matrix and receiver operating characteristic curves for each candidate.",
    }
    for filename, description in figures.items():
        path = FIGURES_DIR / filename
        if path.is_file():
            st.image(str(path), width="stretch", alt=description)
    class_report = report("classification_report.csv")
    if class_report is not None:
        with st.expander("Selected model classification report"):
            st.dataframe(class_report, hide_index=True, width="stretch", alt="Class-level precision, recall, F1, and number of holdout examples.")


def main():
    st.set_page_config(page_title="Titanic Survival Lab", page_icon="⛴️", layout="wide")
    metrics = report("model_metrics.csv")
    summary = report("passenger_summary.csv")
    render_header(metrics, summary)

    model_name = "Saved classifier"
    if metrics is not None and metrics["Selected"].any():
        model_name = str(metrics.loc[metrics["Selected"], "Model"].iloc[0])
    model = read_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns) if MODEL_PATH.is_file() else None

    predict_tab, explore_tab, evaluation_tab = st.tabs(["Survival predictor", "Data explorer", "Model evaluation"])
    with predict_tab:
        render_prediction(model, model_name)
    with explore_tab:
        render_explorer(summary)
    with evaluation_tab:
        render_evaluation(metrics)


if __name__ == "__main__":
    main()
