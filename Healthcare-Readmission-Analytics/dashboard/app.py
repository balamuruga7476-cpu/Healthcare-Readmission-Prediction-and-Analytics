from pathlib import Path
import json
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "diabetes_encounters_clean.csv"
METRICS_PATH = ROOT / "reports" / "model_metrics.json"

st.set_page_config(page_title="Healthcare Readmission Analytics",
                   page_icon="🏥", layout="wide")

st.title("Healthcare Readmission Analytics")
st.caption("Exploratory analysis of a de-identified historical hospital encounters dataset.")

if not DATA_PATH.exists():
    st.error("Processed data not found. Run `python run_pipeline.py` from the project root first.")
    st.stop()

data = pd.read_csv(DATA_PATH, low_memory=False)
target = "readmitted_within_dataset"

st.sidebar.header("Dashboard filters")
if "age" in data.columns:
    age_values = sorted(data["age"].dropna().unique().tolist())
    selected_ages = st.sidebar.multiselect("Age groups", age_values, default=age_values)
    data = data[data["age"].isin(selected_ages)]

if "race" in data.columns:
    race_values = sorted(data["race"].dropna().unique().tolist())
    selected_races = st.sidebar.multiselect("Race categories", race_values, default=race_values)
    data = data[data["race"].isin(selected_races)]

total = len(data)
readmitted = int(data[target].sum()) if total else 0
rate = (readmitted / total * 100) if total else 0

c1, c2, c3 = st.columns(3)
c1.metric("Filtered encounters", f"{total:,}")
c2.metric("Readmitted encounters", f"{readmitted:,}")
c3.metric("Readmission encounter rate", f"{rate:.1f}%")

left, right = st.columns(2)
with left:
    outcome = data[target].map({0: "Not readmitted", 1: "Readmitted"}).value_counts().reset_index()
    outcome.columns = ["Outcome", "Encounters"]
    st.plotly_chart(px.bar(outcome, x="Outcome", y="Encounters",
                           title="Readmission outcome distribution"), use_container_width=True)

with right:
    if "age" in data.columns:
        age_data = data.groupby("age", observed=False)[target].agg(["count", "mean"]).reset_index()
        age_data["Readmission rate (%)"] = age_data["mean"] * 100
        st.plotly_chart(px.bar(age_data, x="age", y="Readmission rate (%)",
                               title="Readmission rate by age group"), use_container_width=True)

if "time_in_hospital" in data.columns:
    stay = data.groupby(target)["time_in_hospital"].median().reset_index()
    stay[target] = stay[target].map({0: "Not readmitted", 1: "Readmitted"})
    st.plotly_chart(px.bar(stay, x=target, y="time_in_hospital",
                           title="Median length of stay by readmission outcome",
                           labels={target: "Outcome", "time_in_hospital": "Median hospital days"}),
                    use_container_width=True)

st.subheader("Model evaluation")
if METRICS_PATH.exists():
    metrics = json.loads(METRICS_PATH.read_text())
    metric_cols = st.columns(5)
    for col, key, label in zip(
        metric_cols,
        ["accuracy", "precision", "recall", "f1_score", "roc_auc"],
        ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    ):
        col.metric(label, f"{metrics[key]:.3f}")
    st.caption("Metrics are from the fixed patient-grouped holdout split. They are not clinical validation.")
else:
    st.info("Run the analysis pipeline to generate model evaluation metrics.")

st.subheader("Filtered encounter sample")
st.dataframe(data.head(100), use_container_width=True, hide_index=True)

st.warning(
    "Research and educational use only. This historical dataset and model are not intended "
    "for diagnosis, treatment, clinical triage, or real-time patient monitoring."
)
