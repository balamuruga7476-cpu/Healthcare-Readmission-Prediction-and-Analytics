# Healthcare Readmission Analytics & Predictive Modeling

**An end-to-end healthcare data science project using de-identified hospital encounter records to investigate diabetes-related readmission patterns and build an interpretable machine-learning baseline.**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Domain](https://img.shields.io/badge/Domain-Healthcare-167D8D)
![ML](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)
![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B)
![Data](https://img.shields.io/badge/Data-UCI%20Repository-green)

## Project overview

Hospital readmission is an important healthcare quality and resource-planning topic. This project explores historical diabetes-related hospital encounters, identifies patterns associated with readmission, and evaluates a machine-learning model for classifying whether an encounter was followed by a recorded readmission.

The repository is designed as a reproducible, modular workflow rather than a single notebook. Each component has one responsibility: data preparation, exploratory analysis, model development, or dashboard presentation.

> **Important:** This is an educational and analytical project. The dataset is historical and de-identified. The model is not a medical device and must not be used to make diagnosis, treatment, discharge, or patient-care decisions.

## Dataset

**Diabetes 130-US Hospitals for Years 1999–2008**

- Source: UCI Machine Learning Repository.
- Original study: records from 130 US hospitals and integrated delivery networks.
- Dataset size: 101,766 hospital encounters.
- Original schema: 50 columns.
- Study period: 1999–2008.
- Unit of observation: hospital encounter; multiple encounters may belong to the same patient.
- Main outcome field: `readmitted`, with values `NO`, `<30`, and `>30`.

The repository includes the original `diabetic_data.csv` and `IDS_mapping.csv` supplied for this project in `data/raw/`.

**Data source:** [UCI Machine Learning Repository — Diabetes 130-US Hospitals](https://archive.ics.uci.edu/dataset/296/diabetes%2B130-u)

### Target definition

The pipeline creates `readmitted_within_dataset`:

| Original value | Binary target | Interpretation |
|---|---:|---|
| `NO` | 0 | No recorded readmission in the dataset's outcome field |
| `<30` | 1 | Readmission recorded within 30 days |
| `>30` | 1 | Readmission recorded after 30 days |

This is a binary classification simplification. It combines early and later readmissions and should not be interpreted as a 30-day readmission prediction task.

## Business and analytical questions

1. How are hospital encounters distributed across patient age groups?
2. What proportion of encounters have a recorded readmission?
3. How does length of stay vary by readmission outcome?
4. Which numerical variables show relationships with one another?
5. How well can a baseline model classify the combined readmission outcome on encounters from patients excluded from training?

## Results generated from the supplied dataset

The pipeline has been executed against the included original CSV. The figures below are generated outputs included in `reports/figures/` (not placeholders).

| Measure | Executed result |
|---|---:|
| Original encounters | 101,766 |
| Encounters after cleaning | 101,766 |
| Features after cleaning (excluding target) | 43 |
| Readmitted encounters in combined target | 46,902 |
| Combined readmission encounter rate | 46.09% |
| Patient-grouped test encounters | 20,153 |
| Baseline ROC-AUC | 0.6749 |

These are dataset-specific exploratory and holdout results, not evidence of clinical performance or suitability.

### Readmission outcome distribution

![Readmission outcome distribution](reports/figures/readmission_distribution.png)

### Patient age-group distribution

![Patient age-group distribution](reports/figures/age_group_distribution.png)

### Length of stay by readmission outcome

![Length of stay by readmission outcome](reports/figures/length_of_stay_by_readmission.png)

### Numeric feature correlation heatmap

![Numeric correlation heatmap](reports/figures/numeric_correlation_heatmap.png)

### Model evaluation — confusion matrix

![Confusion matrix](reports/figures/confusion_matrix.png)

### Model evaluation — ROC curve

![ROC curve](reports/figures/roc_curve.png)

## Workflow

```text
Original UCI files
       |
       v
Data validation and cleaning
       |
       +------> Clean encounter-level analytical data
       |
       +------> Exploratory analysis and figures
       |
       v
Patient-grouped train/test split
       |
       v
Preprocessing pipeline
(imputation, scaling, one-hot encoding)
       |
       v
Logistic Regression baseline
       |
       v
Evaluation reports and model artifact
       |
       v
Streamlit analytics dashboard
```

## Repository structure

```text
Healthcare-Readmission-Analytics/
│
├── data/
│   └── raw/
│       ├── diabetic_data.csv
│       └── IDS_mapping.csv
│
├── src/
│   ├── __init__.py
│   ├── data_processing.py
│   ├── eda.py
│   └── modeling.py
│
├── dashboard/
│   └── app.py
│
├── reports/
│   ├── figures/
│   │   ├── readmission_distribution.png
│   │   ├── age_group_distribution.png
│   │   ├── length_of_stay_by_readmission.png
│   │   ├── numeric_correlation_heatmap.png
│   │   ├── confusion_matrix.png
│   │   └── roc_curve.png
│   ├── eda_summary.json
│   ├── model_metrics.json
│   └── classification_report.txt
│
├── artifacts/
│   └── readmission_pipeline.joblib
│
├── run_pipeline.py
├── requirements.txt
├── .gitignore
└── README.md
```

The included reports, figures, metrics, and fitted model are outputs from an executed pipeline. The reproducible cleaned CSV is regenerated locally and excluded from version control to avoid duplicating the original source data.

## Technology stack

| Technology | Application |
|---|---|
| Python | End-to-end implementation |
| Pandas, NumPy | Data handling and numerical operations |
| Matplotlib, Seaborn | Statistical and exploratory visualizations |
| Scikit-learn | Preprocessing, model training and evaluation |
| Joblib | Model artifact serialization |
| Streamlit, Plotly | Interactive dashboard |

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/Healthcare-Readmission-Analytics.git
cd Healthcare-Readmission-Analytics
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use:

```powershell
.venv\Scripts\activate.bat
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the complete pipeline

From the repository root:

```bash
python run_pipeline.py
```

The pipeline will:
- Load the original encounter records.
- Standardize the dataset's `?` missing-value markers.
- remove identifier fields from model features.
- Remove fields with more than 85% missing values and constant fields.
- Create the binary readmission outcome.
- Save the cleaned encounter-level dataset.
- Generate exploratory figures and summary statistics.
- Train and evaluate a logistic regression baseline.
- Save model metrics, classification report, figures, and the fitted pipeline.

### 5. Launch the dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard reads the processed dataset and model metrics generated by the pipeline. Run step 4 before launching it.

## Model development and evaluation

The initial model is **Logistic Regression with class weighting**. The preprocessing pipeline:
- Imputes numeric missing values using the median.
- Scales numeric features.
- Imputes categorical missing values using the most frequent value.
- One-hot encodes categorical variables.
- Ignores unseen categories at inference time.

### Leakage-aware evaluation

The train/test split uses `GroupShuffleSplit` with `patient_nbr` as the grouping variable. This keeps encounters belonging to the same patient together across the split. Patient identifiers are used only for grouping and are excluded from model features.

The evaluation reports:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix
- ROC curve

The results should be interpreted in light of class imbalance, the historical study period, the binary target simplification, and the limitations of the available features. A single holdout evaluation is a baseline, not evidence of clinical readiness.

## Generated outputs

After running the pipeline:

| Output | Description |
|---|---|
| `data/processed/diabetes_encounters_clean.csv` | Cleaned encounter-level data |
| `reports/eda_summary.json` | Dataset and outcome summary |
| `reports/model_metrics.json` | Holdout evaluation metrics |
| `reports/classification_report.txt` | Per-class precision, recall and F1 |
| `reports/figures/readmission_distribution.png` | Outcome distribution |
| `reports/figures/age_group_distribution.png` | Age-group distribution |
| `reports/figures/length_of_stay_by_readmission.png` | Length-of-stay comparison |
| `reports/figures/numeric_correlation_heatmap.png` | Numeric correlation matrix |
| `reports/figures/confusion_matrix.png` | Model confusion matrix |
| `reports/figures/roc_curve.png` | ROC curve |
| `artifacts/readmission_pipeline.joblib` | Fitted preprocessing and model pipeline |

## Data governance and limitations

- The source is a historical, de-identified dataset; it is not a live hospital feed.
- Encounter rows are not equivalent to unique patients.
- The model predicts the dataset's combined readmission label, not a clinically defined 30-day outcome.
- The original data uses age bands rather than exact ages.
- Missingness is substantial in some source fields; the cleaning rule is documented in code.
- The model is a research baseline and has not been externally validated.
- No claim of causal relationship should be inferred from descriptive associations.
- Do not attempt to re-identify individuals or combine this data with identifying information.

## Potential future improvements

- Compare regularized logistic regression, tree ensembles, and calibrated models.
- Evaluate class-specific performance and precision-recall curves.
- Add cross-validation with patient-level grouping.
- Perform feature importance and model explainability analysis.
- Investigate early versus later readmission as separate outcomes.
- Add data drift and subgroup performance analysis.
- Validate any future model on an independent, appropriately governed dataset.

## Author

**Bala Murugan**  
BCA Data Science | SRM Institute of Science and Technology

This project demonstrates practical skills in data preparation, exploratory analysis, machine learning, model evaluation, and dashboard development.

## Acknowledgement

Dataset: Strack, B. et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records.* BioMed Research International.

Original dataset distributed through the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes%2B130-u).

## Cleaned Excel Dataset

A formatted Excel workbook is included at:

`data/processed/Healthcare_Readmission_Cleaned_Data.xlsx`

The workbook contains the complete cleaned encounter-level dataset and supporting documentation worksheets:

- `Cleaned_Data` — cleaned records for analysis.
- `Data_Quality_Summary` — dataset quality and cleaning summary.
- `Data_Dictionary` — descriptions of dataset fields.
- `Missing_Value_Audit` — missing-value review.
- `Workbook_Guide` — workbook usage notes and dataset context.

The workbook is provided as a convenient analysis deliverable. The Python pipeline remains the reproducible source for generating the processed data. This historical, de-identified dataset is for educational and research use only; the model is not clinically validated and must not be used for medical decisions.
