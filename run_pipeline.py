
import os
import pandas as pd

from src.ingestion import load_and_clean_data, DiabetesRiskStratifier
from src.analysis import DiabetesAnalyzer
from src.visualisation import generate_visualisations


RAW_FILE = "data/raw/diabetes_prediction_dataset.csv"
CLEAN_FILE = "data/processed/clean_diabetes_clinical.csv"
AUDIT_FILE = "data/processed/diabetes_ingestion_audit.log"


def main():

    print("\n================================")
    print("CLINICAL DIABETES RISK PROJECT")
    print("================================")

    # STEP 1: DATA INGESTION
    print("\nSTEP 1: DATA INGESTION")

    load_and_clean_data(
        RAW_FILE,
        CLEAN_FILE,
        AUDIT_FILE
    )

    # STEP 2: THRESHOLD SUMMARY
    print("\nSTEP 2: THRESHOLD SUMMARY")

    stratifier = DiabetesRiskStratifier()
    stratifier.load_from_csv(CLEAN_FILE)
    stratifier.summary_report()

    # STEP 3: DATA ANALYSIS
    print("\nSTEP 3: DATA ANALYSIS")

    data = pd.read_csv(CLEAN_FILE)
    analyzer = DiabetesAnalyzer(data)

    print("\nQ4 - COMPOSITE RISK SCORE")
    print(analyzer.calculate_risk_score().head())

    print("\nQ5 - HIGH-RISK COHORTS")
    print(analyzer.analyze_high_risk_cohorts())

    print("\nQ6 - REGRESSION")
    print(analyzer.perform_regression())

    print("\nQ7 - DEMOGRAPHICS")
    grouped, age_results, gender_balance = (
        analyzer.demographic_analysis()
    )
    print(grouped)
    print(age_results)
    print(gender_balance)

    print("\nQ8 - AGE AND BMI ANALYSIS")
    print(analyzer.age_bmi_analysis())

    print("\nQ9 - BIOMARKER RANKING")
    long_data, top_five = analyzer.biomarker_ranking()
    print(top_five.head(15))

    # STEP 4: VISUALISATION
    print("\nSTEP 4: VISUALISATION")

    generate_visualisations(analyzer.df)

    print("\n================================")
    print("PROJECT PIPELINE COMPLETED")
    print("================================")


if __name__ == "__main__":
    main()
