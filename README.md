# Clinical Diabetes Risk Stratification & Glycemic Threshold Classifier

**Project 19 – Python Programming**

## 1. Project Overview

This project focuses on analysing diabetes-related clinical data to identify patterns, risk factors, and relationships associated with diabetes.

The project uses Python libraries such as Pandas, NumPy, Matplotlib, Seaborn, and Plotly to perform data ingestion, preprocessing, statistical analysis, data visualisation, and interactive dashboard development.

The overall workflow includes data validation, cleaning, clinical threshold analysis, demographic analysis, statistical modelling, and visualisation.

## 2. Dataset

The project uses the **Diabetes Prediction Dataset** obtained from Kaggle.

The dataset contains the following features:

- Gender
- Age
- Hypertension
- Heart disease
- Smoking history
- BMI (Body Mass Index)
- HbA1c level
- Blood glucose level
- Diabetes status

The dataset is used to explore relationships between clinical measurements, demographic characteristics, and diabetes prevalence.

## 3. Project Objectives

- Load and validate the raw diabetes dataset.
- Clean the dataset and handle missing or invalid records.
- Generate an audit log during data ingestion.
- Analyse clinical features associated with diabetes.
- Evaluate HbA1c and blood glucose thresholds.
- Perform statistical analysis and regression modelling.
- Investigate diabetes prevalence across demographic groups.
- Examine the relationship between age and BMI categories.
- Identify patients with elevated clinical biomarker values.
- Visualise distributions, trends, and feature correlations.
- Develop an interactive 3D dashboard for data exploration.

## 4. Project Structure

```text
Clinical-Diabetes-Risk-Stratification-Glycemic-Threshold-Classifier-team-19/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│
├── reports/
│   ├── figures/
│   └── interactive_dashboard.html
│
├── src/
│   ├── __init__.py
│   ├── ingestion.py
│   ├── analysis.py
│   └── visualisation.py
│
├── run_pipeline.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 5. Technologies Used

- **Python** – Main programming language
- **Pandas** – Data manipulation and analysis
- **NumPy** – Numerical computations and statistical modelling
- **Matplotlib** – Data visualisation
- **Seaborn** – Statistical visualisation
- **Plotly** – Interactive charts and dashboard development
- **Git and GitHub** – Version control and collaborative development

## 6. Installation

### Clone the repository

```bash
git clone https://github.com/jasjafin9/Clinical-Diabetes-Risk-Stratification-Glycemic-Threshold-Classifier-team-19.git
```

### Navigate to the project directory

```bash
cd Clinical-Diabetes-Risk-Stratification-Glycemic-Threshold-Classifier-team-19
```

### Install dependencies

```bash
pip install -r requirements.txt
```

## 7. Running the Project

Execute the main pipeline:

```bash
python run_pipeline.py
```

The pipeline performs the data ingestion, preprocessing, analysis, and visualisation stages according to the project implementation.

If command-line arguments are required, provide them as specified in `run_pipeline.py`.

## 8. Analysis Modules

### Data Ingestion

- Load the dataset.
- Validate the dataset structure and required columns.
- Handle missing and invalid data.
- Generate an ingestion audit log.
- Save the processed dataset.

### Data Analysis (Q4–Q9)

The analysis module performs the following tasks:

- **Q4 – Composite Risk Scoring:** Normalises selected clinical features and calculates a weighted composite score for exploratory risk ranking.
- **Q5 – Glycemic Threshold Analysis:** Evaluates HbA1c and blood glucose thresholds and examines their overlap with diabetes, hypertension, and heart disease.
- **Q6 – Regression Analysis:** Uses NumPy least-squares regression to examine the relationship between HbA1c, blood glucose, BMI, and diabetes status.
- **Q7 – Demographic Analysis:** Examines diabetes prevalence across gender, smoking history, and age groups.
- **Q8 – Age and BMI Analysis:** Compares diabetes prevalence across age categories and BMI classifications.
- **Q9 – High-Risk Patient Analysis:** Identifies and ranks patients based on elevated clinical biomarker values and composite scores.

### Visualisation

- Clinical feature distributions.
- Diabetes prevalence comparisons.
- Correlation heatmaps.
- Threshold and sensitivity-related visualisations.
- Interactive 3D visualisation.
- Dashboard-based data exploration.

## 9. Expected Outputs

The project generates analytical and visual outputs, including:

- Cleaned and processed clinical dataset.
- Data ingestion audit log.
- Composite risk scores.
- Glycemic threshold statistics.
- Regression coefficients and model evaluation results.
- Demographic prevalence summaries.
- Age and BMI prevalence comparison tables.
- High-risk patient analysis.
- Clinical feature distribution plots.
- Correlation heatmaps.
- Interactive Plotly dashboard.

Visualisation outputs are stored in the `reports/` directory.

## 10. Team Members

**Team 19 – Project Contributors**

- **muhammed jafinjas** – Team Lead and Visualisation
- **Vyshnav p s** – Data Ingestion
- **Pranav** – Data Analysis 

## 11. Disclaimer

This project is developed for academic and educational purposes.

The composite risk scores, regression analysis, and clinical threshold evaluations are exploratory analyses of the dataset. They are not clinically validated diagnostic models and should not be used as a substitute for professional medical advice, diagnosis, or treatment.
