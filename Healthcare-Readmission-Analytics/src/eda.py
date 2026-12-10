from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "reports" / "figures"
REPORTS = ROOT / "reports"

sns.set_theme(style="whitegrid", context="notebook")

def create_eda_outputs(data: pd.DataFrame) -> dict:
    FIGURES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    target = "readmitted_within_dataset"
    summary = {
        "encounters_after_cleaning": int(len(data)),
        "features_after_cleaning": int(data.shape[1] - 1),
        "readmitted_encounter_count": int(data[target].sum()),
        "not_readmitted_encounter_count": int((data[target] == 0).sum()),
        "readmitted_encounter_rate_percent": round(float(data[target].mean() * 100), 2),
        "missing_values_remaining": int(data.isna().sum().sum()),
    }
    (REPORTS / "eda_summary.json").write_text(json.dumps(summary, indent=2))

    # Readmission outcome distribution.
    fig, ax = plt.subplots(figsize=(7, 5))
    counts = data[target].map({0: "Not readmitted", 1: "Readmitted"}).value_counts()
    ax.bar(counts.index.astype(str), counts.values)
    ax.set(title="Hospital Encounter Readmission Outcome",
           xlabel="Outcome", ylabel="Number of encounters")
    fig.tight_layout()
    fig.savefig(FIGURES / "readmission_distribution.png", dpi=180)
    plt.close(fig)

    # Age-group distribution.
    if "age" in data.columns:
        age_counts = data["age"].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(age_counts.index.astype(str), age_counts.values)
        ax.set(title="Patient Age-Group Distribution",
               xlabel="Age group", ylabel="Number of encounters")
        ax.tick_params(axis="x", rotation=35)
        fig.tight_layout()
        fig.savefig(FIGURES / "age_group_distribution.png", dpi=180)
        plt.close(fig)

    # Length of stay by readmission outcome.
    if "time_in_hospital" in data.columns:
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.boxplot(data=data, x=target, y="time_in_hospital", ax=ax)
        ax.set(title="Length of Stay by Readmission Outcome",
               xlabel="Readmitted (0 = No, 1 = Yes)",
               ylabel="Days in hospital")
        fig.tight_layout()
        fig.savefig(FIGURES / "length_of_stay_by_readmission.png", dpi=180)
        plt.close(fig)

    # Correlation heatmap for numeric variables.
    numeric = data.select_dtypes(include="number")
    if numeric.shape[1] >= 2:
        corr = numeric.corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(11, 8))
        sns.heatmap(corr, cmap="vlag", center=0, ax=ax, linewidths=0.25)
        ax.set_title("Correlation Matrix: Numeric Features")
        fig.tight_layout()
        fig.savefig(FIGURES / "numeric_correlation_heatmap.png", dpi=180)
        plt.close(fig)

    return summary
