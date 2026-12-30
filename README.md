# Wadi Fitness Clubs — Membership Non-Renewal Prediction

**AE-201 Capstone Project | Machine Learning | SDAIA Academy**

## 1. Project Overview

This project uses machine learning to predict which Wadi Fitness Clubs members are at risk of not renewing their memberships before the expiry month. It supports proactive retention decisions by prioritizing members for contact while accounting for operational capacity and expected business value.

The original synthetic dataset contains **12,000 membership-expiry records and 16 columns**. Each row represents one membership expiry; all supplied rows are assumed eligible. The task is supervised binary classification:

- `0` — Membership renewed.
- `1` — Membership not renewed (`lapsed`).

### Business assumptions

| Parameter | Value |
| --- | ---: |
| Cost per retention call | SAR 25 |
| Loss per non-renewal | SAR 600 |
| Assumed intervention success rate | 25% |
| Maximum monthly contact capacity | 20% |

The aim is to identify an effective retention policy, not simply to maximize predictive accuracy.

## 2. Key Features

- Data quality checks: missing values, unique values, and duplicate rows.
- Feature and target definition, chronological data splitting, and expanding-window cross-validation.
- Data preprocessing using imputation, categorical encoding, and scaling for the linear model.
- Data leakage audit and exclusion of outcome-derived features.
- Baseline comparison, Logistic Regression, and Histogram-based Gradient Boosting.
- Model evaluation, probability calibration, retention threshold selection, and error analysis by membership plan.
- Feature engineering, paired model comparison with uncertainty intervals, and final holdout test evaluation.
- Reproducible reporting, visualizations, and a dependency lock file.

## 3. System Workflow

```mermaid
flowchart TD
    A[Membership expiry dataset] --> B[Data quality checks]
    B --> C[Chronological split]
    C --> D[Development data]
    C --> E[Holdout test data]
    D --> F[Feature selection and leakage audit]
    F --> G[Training-fold preprocessing]
    G --> H[Baseline and ML models]
    H --> I[Cross-validation and model evaluation]
    I --> J[Threshold selection and error analysis]
    J --> K[Feature engineering and uncertainty analysis]
    K --> L[Freeze model and decision policy]
    L --> M[Final test evaluation]
    E --> M
    M --> N[Retention recommendations]
    M --> O[Results and documentation]
```

## 4. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Google Colab
- GitHub

## 5. Methodology

### 5.1 Data preparation and validation

IDs, age, dates used for splitting, and the two outcome-derived fields were excluded from the model inputs. Numerical missing values were imputed using the training-fold median; categorical variables used most-frequent imputation and one-hot encoding. Numerical scaling was applied to the linear model. Preprocessing was fitted separately within each training fold to avoid leakage.

The dataset was divided chronologically into development months and untouched test months. Four expanding monthly cross-validation folds were used with a one-month gap. The final test block covers March–June 2026 and was opened at `2026-12-29T23:30:18.131042+00:00` (UTC).

### 5.2 Baseline models

Two baseline strategies were used to establish whether machine learning provides additional value: no proactive contact, and a simple rule for members with five or fewer recent visits, subject to the monthly capacity limit.

| Baseline | Mean AP | Mean expected saving (SAR/expiry) |
| --- | ---: | ---: |
| Low visits rule | 0.406599 | 8.632348 |
| No action | 0.229723 | 0.000000 |

### 5.3 Data leakage audit

The exit-survey score was suspected to be available after the predicted outcome, and the member lapse rate was suspected to contain outcome-derived information. Both fields were examined using development data only and excluded from subsequent model training.

| Audit stage | Mean ROC AUC | Standard deviation | Change |
| --- | ---: | ---: | ---: |
| Both suspect fields | 0.999943 | 0.000073 | — |
| Remove exit survey | 0.912290 | 0.005852 | -0.087653 |
| Remove both fields | 0.778939 | 0.011494 | -0.133352 |

The substantial decrease following removal of the suspicious features supports the decision to use only features expected to be available at prediction time.

## 6. Model Performance and Selection

### 6.1 Cross-validation results

| Model | Mean AP | AP SD | Mean AUC | AUC SD | Mean saving (SAR/expiry) | Saving SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** | **0.522178** | 0.022747 | **0.778939** | 0.011494 | **10.469259** | 1.422166 |
| Gradient Boosting | 0.485328 | 0.037764 | 0.759638 | 0.015614 | 9.584258 | 1.295324 |
| Low visits rule | 0.406599 | 0.041500 | 0.721512 | 0.013234 | 8.632348 | 1.389932 |
| No action | 0.229723 | 0.025060 | 0.500000 | 0.000000 | 0.000000 | 0.000000 |

The table compares validation-fold metrics using the supplied baseline and decision policy. AP means average precision; AUC means area under the receiver operating characteristic curve; SD means standard deviation.

### 6.2 Error analysis and feature engineering

The weakest membership plan for the selected linear model was **monthly**. Its approximate descriptive recall interval was 0.141–0.233. To investigate potential improvement, the decline between visits in the previous and most recent 30-day periods was added as a new feature to the tree model. The following matched validation results compare the original and enhanced tree policies by plan.

| Membership plan | Records | Original recall | New recall | Recall change | Original FPR | New FPR | Original AP | New AP | Original saving (SAR/expiry) | New saving (SAR/expiry) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Annual | 1,364 | 0.377163 | 0.401384 | 0.024221 | 0.137674 | 0.128372 | 0.431600 | 0.430859 | 7.276393 | 8.101173 |
| Monthly | 1,378 | 0.215328 | 0.208029 | -0.007299 | 0.039855 | 0.048007 | 0.441895 | 0.428934 | 4.553701 | 4.208999 |
| Quarterly | 1,363 | 0.337079 | 0.325843 | -0.011236 | 0.093066 | 0.090328 | 0.439416 | 0.437607 | 6.382876 | 6.162876 |
| Student | 1,308 | 0.645084 | 0.664269 | 0.019185 | 0.291807 | 0.285073 | 0.572700 | 0.585209 | 20.737768 | 21.616972 |

### 6.3 Model comparison with uncertainty

A paired member-level bootstrap was used to compare expected savings against the linear model. A challenger had to exceed the predefined minimum worthwhile improvement of **SAR 2 per expiry** using its adjusted lower confidence bound.

| Challenger | Mean effect (SAR/expiry) | 95% lower | 95% upper | Adjusted lower | Adjusted upper |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gradient Boosting | -0.886754 | -1.512938 | -0.305073 | -1.602087 | -0.218214 |
| Enhanced Gradient Boosting | -0.609643 | -1.211802 | -0.027669 | -1.296032 | 0.074420 |

**Selected model: Logistic Regression.** Neither challenger met the predefined improvement criterion, so the simpler and stronger-performing linear model was retained.

### 6.4 Decision threshold and final test results

The final threshold was frozen at 0.3182051282051282 (31.82%), compared with the theoretical break-even threshold of approximately 0.1667. The chosen policy was evaluated once on the held-out test period.

| Final test metric | Result |
| --- | ---: |
| Test membership-expiry records | 2,533 |
| ROC AUC | 0.755882 |
| Average precision | 0.548760 |
| Contact coverage | 19.94% |
| Precision | 57.62% |
| Recall | 38.54% |
| False positive rate | 12.04% |
| False positives | 214 |
| False negatives | 464 |
| Brier score | 0.180416 |
| Expected saving per expiry | SAR 12.25 |
| **Total expected incremental savings** | **SAR 31,025** |
| Expected cost under the selected policy | SAR 421,975 |

The selected policy remains within the 20% monthly contact capacity. Savings are model-based estimates under the stated business assumptions, not observed or guaranteed savings. See [final.json](results/final.json) for the full-precision values.

## 7. Results Visualizations

### Precision–Recall Curve

![Precision–Recall Curve](results/precision_recall.png)

### Calibration Curve

![Calibration Curve](results/calibration.png)

### Threshold Selection

![Expected Savings by Threshold](results/threshold.png)

## 8. Project Files

| File | Description |
| --- | --- |
| [Project notebook](Copy_of_Wadi_Capstone_Demo_Student_TODO_2.ipynb) | Complete machine learning workflow and experiment outputs |
| [final.json](results/final.json) | Final holdout test metrics and selected policy |
| [fold_metrics.csv](results/fold_metrics.csv) | Model evaluation across validation folds |
| [leakage.csv](results/leakage.csv) | Leakage audit results |
| [paired.csv](results/paired.csv) | Paired comparison and uncertainty analysis |
| [slices_change.csv](results/slices_change.csv) | Changes in performance by membership plan |
| [test_slices.csv](results/test_slices.csv) | Test performance by membership plan |
| [run_log.json](results/run_log.json) | Experiment metadata, seed, dependency versions, and dataset fingerprint |
| [requirements-lock.txt](requirements-lock.txt) | Python dependency versions |

## 9. Setup and Run

### Google Colab

1. Open the [project notebook](Copy_of_Wadi_Capstone_Demo_Student_TODO_2.ipynb) and select **Open in Colab**.
2. Connect to the runtime and run all notebook cells in order.
3. The data-loading cell downloads the supplied dataset if it is not already available.
4. Review the generated charts, evaluation metrics, and files in `results/`.

### Local environment

From the repository directory, use a compatible Python/Jupyter environment:

```bash
python -m pip install -r requirements-lock.txt
jupyter nbconvert --to notebook --execute Copy_of_Wadi_Capstone_Demo_Student_TODO_2.ipynb --output Wadi_Capstone_Executed.ipynb
```

The experiment uses random seed `42`. See [run_log.json](results/run_log.json) for the original execution environment and data hash. The original Colab dependency lock may require adjustment for a different local environment.

## 10. Responsible AI and Limitations

- Missed cases may result in lost retention opportunities; unnecessary contact may waste staff time or inconvenience members.
- The data is synthetic, the timing of input availability requires real-world verification, and the modeled intervention benefits are not causal estimates.
- Repeated members and temporal dependence limit generalization to new members or future periods.
- Member identifiers and age are excluded from model inputs. Predictions should support human decisions, not be used to deny renewal or change prices.
- The policy and uncertainty intervals are conditional on the validation-selected models and thresholds.

## 11. Future Improvements

- Validate the selected model on real-world data and future membership periods.
- Investigate performance differences across membership plans and new versus returning members.
- Monitor prediction calibration, data drift, and performance after deployment.
- Develop an authorized staff dashboard displaying risk scores, prioritized retention contact lists, and intervention outcomes.
- Evaluate the actual effectiveness of retention calls through a controlled intervention study.

## 12. Acknowledgment

This project was developed as part of the Machine Learning Foundations and Model Evaluation (AE-201) training program at [SDAIA Academy](https://sdaiaacademy.github.io/ae-201/).
