# Predictive modelling of clinical outcomes in Major Depressive Disorder 

**USI CIS 477 & CS483 Capstone — Fall 2026**
**Client:** Holmusk (NeuroBlu Platform)

---

## Project Overview

This project builds a machine learning pipeline to predict 90-day hospitalisation risk in adult patients diagnosed with Major Depressive Disorder (MDD). The target outcome is any (all-cause) inpatient admission within 90 days after a patient's first MDD diagnosis.

---

## How to Use

The pipeline reads its data directly from NeuroBlu, so you need an account with access to the NeuroBlu platform to run it.

1. **Get the code.** Download or clone this repository.
2. **Upload it to NeuroBlu.** Open the Code Studio application on NeuroBlu and upload the four Python files: `Main.py`, `Queries.py`, `Models.py` and `Plots.py`. Keep them in the same folder, since `Main.py` imports the other three.
3. **Run the pipeline.** Run `Main.py`. It builds the cohort, trains and evaluates every model, and prints the results tables as it goes.
4. **Expect a slow first run.** The first time, the SQL queries run against the full NeuroBlu data and their results are saved as two dataframes, `MDD_Hosp90_Features` and `MDD_Hosp90_Labels`. Later runs load these saved dataframes instead, so they start much faster. If you change a query in `Queries.py`, delete the saved dataframe it produces so the next run rebuilds it.
5. **Find the results.** When the run finishes, the graphs are saved as `.png` files in the Data Files section. They include the ROC curves, confusion matrices, accuracy comparison, calibration and hospitalization-rate-over-time charts, plus SHAP feature-importance graphs (`mdd_hosp90_shap_<model>_bar.png` and `_dot.png`) for the model with the best validation score.

Settings such as the split type, the train/validation fractions and whether to tune hyperparameters are at the top of `Main.py`.

---

## Team

| Name | Role |
|---|---|
| Jakobie Brown | Team Lead, Documentation + Model Engineer + Research + SQL |
| Kateryna Saienko | Documentation + Model Engineer + Research + SQL |
| Aaron Sather | Documentation + Model Engineer + Research + SQL |

---

## Research Question

> Among adult patients diagnosed with Major Depressive Disorder, which clinical variables (medications, lab values, diagnoses, procedures, and demographics) are predictive of inpatient hospitalisation within 90 days of their first MDD diagnosis?

---

# Data

This project uses the **OMOP Common Data Model** via the NeuroBlu platform. Key tables include:

| Table | Purpose |
|---|---|
| `person` | Demographics (age, sex, race/ethnicity) |
| `condition_occurrence` | Diagnoses - define the cohort, gather data for variables  |
| `measurement` | Gather variables from PHQ-9 and C-SSRS |
| `measurement_lookup` | Concept definitions for measurement values and units |
| `visit_occurrence` | Gather previous psychiatric inpatient visits (features) and inpatient admissions after the index date (outcome) |
| `care_site` | Determine a previous inpatient visit was with a psychiatric unit (features only) |
| `observation_period` | Check each patient has enough history before and follow-up after the index date |
| `diagnosis_lookup` | Concept definitions for diagnoses |

### Cohort Definition

- **Inclusion:** Patients with diagnosis for MDD 
- **Index Date:** First diagnosis date
- **Requirements:** Minimum Age 18 at diagnosis; at least 12 months of observation before the index date and 90 days after it
- **Exclusion:** Patients already in an inpatient stay on the index date

### Outcome (`hospitalized_90d`)

- **1** if the patient has any inpatient admission (`visit_concept_id = 9201`) that starts after the index date and no later than 90 days after it; **0** otherwise.
- This counts all inpatient admissions, not only psychiatric ones, which is the outcome Holmusk asked for. We first tried psychiatric-only admissions; all-cause also gave higher ROC-AUC and PR-AUC for every model. Results should be read as all-cause hospitalisation risk.
- The hospitalisation rate drops sharply from 2019 onward (about 3–4% per year before, about 0.5–0.6% after).

### Features

- **Psychiatric Inpatient Visits:** Frequency, Recency
- **PHQ-9 Data:** Total score, Severity, Item 9 response
- **Substance Use Disorder Diagnoses:** Active, History
- **Personality Disorder:** Active
- **C-SSRS Data:** Responses to `Wish to be Dead`, `Non-Specific Active Suicidal Thoughts`, `Active Suicidal Ideation with Any Methods (Not Plan) without Intent to Act`, `Active Suicidal Ideation with Some Intent to Act without Specific Plan`, and `Active Suicidal Ideation with Specific Plan and Intent`, as well as Most Severe Ideation score.

---

## Project Timeline

| Phase | Time Period | Activities |
|---|---|---|
| Discovery | Sept. 7 - Sept. 20 | Data sources, preprocessing, and Cohort Definition |
| Preparation | Sept. 21 - Oct. 11 | Data cleaning and Feature Engineering |
| Development | Oct. 12 - Nov. 8 | Modeling and Pipeline Implementation |
| Finalization | Nov. 9 - Nov. 22 | Visualization and Reporting |

---

## Background

This project is part of a multi-semester research collaboration between USI and Holmusk:

- **Fall 2024 (CS483):** Drug lookup tool, SQL query exploration, OMOP data model research
- **Spring 2025 (CS461/CS483):** ML model to detect and clean invalid `days_supply` values in drug records using Isolation Forest
- **Fall 2025:** Software development iteration, anomaly detection on lab measurements (temperature, BMI, systolic BP, pulse rate)
- **Spring 2026 (CS483):** Identifying outcome drivers in cognitive decline
- **Fall 2026 (CS483):** Predicting hospitalization within 90 days for patients with MDD - current semester