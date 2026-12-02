# Spinal Metastasis Risk Stratification in Breast Cancer
This repository provides scripts for risk stratification of spinal metastasis in patients diagnosed with breast cancer.

> **Note.** These models were developed and internally validated in a single-center cohort (n=245) as a proof of concept.
> The recalibration parameters were estimated in the development set and have not been externally validated.
> The predicted probabilities are intended for research use and should not be used for individual clinical decisions before external validation and recalibration in the target population.

# File Structure
```
src/
  |- baseline_cumulative_hazard_compact.csv
  |- baseline_cumulative_hazard_complex.csv
  |- baseline_cumulative_hazard_compact_original.csv
  |- baseline_cumulative_hazard_complex_original.csv
  |- recalibration_params.csv
  |- model_compact.pth
  |- model_complex.pth
  |- sample_data.csv
output/
  |- compact/  (example output of the Compact model: {PID}.csv, summary.csv, png/{PID}.png)
  |- complex/  (example output of the Complex model)
requirements.txt
risk_stratification_xgb.ipynb
risk_stratification_xgb.py
survival_curve_visualization.py
sample_survival_curve_output.png
```
`src/baseline_cumulative_hazard_{suffix}.csv`
* These CSV files contain the **recalibrated** baseline cumulative hazard ($CH_{0}^{\ast}(t)$) of the compact and complex models, on a monthly grid from time zero up to 120 months (used by default).
* 95% confidence intervals were generated using bootstrap resampling (n=5000).

`src/baseline_cumulative_hazard_{suffix}_original.csv`
* Baseline cumulative hazard of the original (uncalibrated) models, estimated in the same way (`--calibration original`).

`src/recalibration_params.csv`
* Recalibration slope (`beta`) and the mean log HR score of the development set (`lp_mean_tval`) for each model.

`src/model_{suffix}.pth`
* Each model file is a `dict` object containing five distinct XGBoost regressors trained for each cross-validation fold.

`src/sample_data.csv`
* This CSV file contains six synthesized patients (not real patients).
* Brief characteristics of the sample patients are summarized in the following sections.

`requirements.txt`
* This file includes python libraries to build the virtual environment.

`risk_stratification_xgb.ipynb`
* This Jupyter Notebook file contains script for predicting survival curves of each sample patient with both models.

# Sample Data Description

## Column Names
Demographic Features
* `PID`: patient ID
* `AGE`: age in years
* `SEX`: male(`M`) or female(`F`)
* `BMI`: body mass index in $kg/m^2$
* `KPS`: Karnofsky performance status, coded as `1` or `2` <!-- TODO: state the KPS cut-off of codes 1/2 -->
* `CHARLSON`: Charlson comorbidity index

Classical Tumor Features
* `CANCER_TYPE`: histological subtype categorized into invasive ductal carcinoma (`IDC`), invasive lobular carcinoma (`ILC`), and other (any other value)
* `T_STAGE`: `Tis`, `T1`, `T2`, `T3`, `T4`
* `N_STAGE`: `N0`, `N1`, `N2`, `N3`
* `M_STAGE`: `M0`, `M1`
* `CANCER_STAGE`: clinical stage at the time of initial diagnosis (`0`, `IA`, `IB`, `IIA`, `IIB`, `IIIA`, `IIIB`, `IIIC`, `IV`)

Molecular Tumor Features
* `ER`, `PR`, `HER2`: receptor status (0-negative/1-positive)
* `KI67_HIGH`: Ki-67 > 20% (0/1)
* `SUV_MAX`: maximum standardized uptake value at initial PET/CT, if available

Initial Treatment Features - Surgical
* `NEOADJ_RT`: neoadjuvant radiotherapy (0/1)
* `NEOADJ_CT`: neoadjuvant chemotherapy (0/1)
* `OP_RESECTION`: whether the patient has undergone surgical resection of the primary tumor (0/1)

Initial Treatment Features - Systemic Therapy and Radiotherapy
* `CTX`: cytotoxic chemotherapy (0/1)
* `HORMONE_TX`: hormone therapy (0/1)
* `ANTI_HER2_TX`: anti-HER2 therapy (0/1)
* `RT`: radiotherapy (0/1)

Initial Treatment Response
* `RECIST`: response to initial treatment (`CR`, `PR`, `SD`, `PD`)

Missing values may be left blank; XGBoost handles them natively. Numeric codes (e.g., `2` for `T2`) are also accepted for the staging columns.

## Sample Case Description
| **Case** | **Age/Sex** | **Clinical Staging** | **Molecular Features** | **Initial Treatment** | **Response** |
| :---: | :---: | :---: | :--- | :--- | :--- |
| #1 | 68/F | Stage IA (T1N0M0) IDC | ER+/PR+/HER2-, Ki-67 low | Surgical resection, hormone therapy, RT | CR |
| #2 | 47/F | Stage IIB (T2N1M0) IDC | ER+/PR+/HER2+, Ki-67 high | Neoadjuvant chemotherapy, resection, chemotherapy, hormone & anti-HER2 therapy, RT | PR |
| #3 | 56/F | Stage IIIA (T2N2M0) ILC | ER+/PR-/HER2-, Ki-67 low | Surgical resection, chemotherapy, hormone therapy, RT | SD |
| #4 | 41/F | Stage IIIC (T3N3M0) IDC | ER-/PR-/HER2- (triple negative), Ki-67 high | Neoadjuvant chemotherapy, resection, chemotherapy, RT | PD |
| #5 | 62/F | Stage IV (T4N2M1) IDC | ER+/PR+/HER2-, Ki-67 low | Hormone therapy | PR |
| #6 | 49/F | Stage IV (T2N1M1) IDC | ER-/PR-/HER2+, Ki-67 high | Chemotherapy, anti-HER2 therapy | PD |

# Risk Stratification
## Model Description
* Input features are defined as follows:
  * _Compact Model_: Demographics + Classical & Molecular Tumor Features (15 features)
  * _Complex Model_: Compact Model features + Initial Treatment & Response (23 features)
* Each model file is a Python `dict` object of five distinct XGBoost regressors (`objective='survival:cox'`) trained off each cross-validation fold.
* For each patient, `predict()` of each regressor returns the relative hazard $\exp(\hat{f}_{i}(x))$; the five relative hazards are averaged.
* Time zero is defined as one month after the initial diagnosis of breast cancer; time is measured in months.

## Survival Curve Estimation
* The HR score is obtained by averaging the relative hazards of the five fold models, where $K=5$ is the number of fold models and $\hat{f}_{i}(x)$ denotes the log relative hazard of the XGBoost regressor trained from each fold.

```math
HR(x) = \frac{1}{K}\sum_{i=1}^{K} \exp\left(\hat{f}_{i}(x)\right)
```

* **Recalibration.** The original HR scores have a narrow range, so predicted probabilities of the original models hardly differ between patients. The HR score was therefore recalibrated by a Cox regression of the outcome on $\log HR(x)$ in the development (training/validation) set, which gives the recalibration slope $\beta$. The recalibrated baseline cumulative hazard $CH_{0}^{\ast}(t)$ was then estimated with Breslow's method in the same set.

```math
HR^{\ast}(x) = \exp\left(\beta \cdot \left(\log HR(x) - \overline{\log HR}_{dev}\right)\right)
```

```math
CH(t|x) = CH_{0}^{\ast}(t) \cdot HR^{\ast}(x)
```

```math
S(t|x) = \exp(-CH(t|x))
```

* Recalibration is a monotone transformation of the HR score, so it does not change the ranking of patients (C-index and time-dependent AUROC are unchanged).
* `S(t|x)` is the predicted probability of remaining free of spinal metastasis at `t` months after time zero; `1 - S(t|x)` is the predicted risk.
* The confidence band reflects the uncertainty of $CH_{0}^{\ast}(t)$ only (bootstrap, n=5000), not the uncertainty of $\beta$ or of the XGBoost models.
* With `--calibration original`, $HR(x)$ and the original baseline cumulative hazard are used instead.

## Sample Survival Curves
* Recalibrated survival curves of the sample cases (shaded: 95% CI of the baseline cumulative hazard) are shown below:
![Survival Curves](sample_survival_curve_output.png)

---
# Usage Instructions
## 1. Prepare Environment (`python=3.12.9`)
```bash
pip install -r requirements.txt
```

## 2. Prepare Patient Data
* Prepare patient data in the format described above, similar to `src/sample_data.csv`.

## 3. Risk Stratification
* Run the following script to generate survival curves for each `PID`.

* This creates an output folder that contains one CSV file per patient (cumulative hazard and survival probability as a function of time) and `summary.csv` (HR score, recalibrated relative hazard and predicted risk at 12, 24, 36 and 60 months for every patient).

```bash
python3 risk_stratification_xgb.py --model_type complex --data_csv path/to/patient/data.csv --output_dir path/to/output
```

* Add `--calibration original` to obtain the uncalibrated model output.

## 4. Survival Curve Visualization
* Run the following script to generate survival curve plots for an output CSV file, or for every CSV file in an output folder.

```bash
python3 survival_curve_visualization.py --data path/to/output --output_dir path/to/output/png
```
