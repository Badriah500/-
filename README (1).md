# Wadi Fitness Clubs — Membership Non-Renewal Prediction

**Student:** Badriah Ammash Althaqil (بدرية عماش الثقيل)  
**Training programme:** SDAIA Academy — AI Engineering Track  
**Course:** AE-201 — Machine Learning Foundations and Model Evaluation  
**Project:** Individual capstone | Tabular binary classification

## 1. Project Overview

The project predicts whether an expiring membership will lapse, before the next expiry month. The prediction unit is one membership expiry, the target is `lapsed` (1 = non-renewal, 0 = renewal), and all supplied rows are assumed eligible.

The retention team can contact at most 20% of expiring memberships each month. A call costs SAR 25; a lapse costs SAR 600; a call is assumed to prevent 25% of would-be lapses. The objective is to rank eligible memberships and maximize expected net savings within capacity.

### Dataset

The synthetic course dataset contains 12,000 rows. The development block consists of 9,467 expiries (January 2025–February 2026); the independent test block has 2,533 expiries (March–June 2026).

## 2. Features

- Predict the probability of membership non-renewal before the next expiry month.
- Assess data quality and detect outcome-derived data leakage before model development.
- Compare a no-action baseline, a low-visits rule, regularized logistic regression and gradient boosting.
- Use training-only preprocessing and four expanding chronological validation folds.
- Select a cost-aware threshold and prioritize retention calls within the monthly 20% capacity.
- Evaluate precision-recall, calibration, error slices and statistical uncertainty.
- Generate reproducible evaluation outputs, plots, an environment lock and a run log.

## 3. System Workflow

```mermaid
flowchart TD
    A[Load synthetic membership data] --> B[Quality and leakage checks]
    B --> C[Chronological train-validation-test split]
    C --> D[Preprocessing and model training]
    D --> E[Compare baselines and classifiers]
    E --> F[Threshold tuning and monthly contact policy]
    F --> G[Slice analysis and paired bootstrap]
    G --> H[Freeze selected model and threshold]
    H --> I[Evaluate on held-out test]
    I --> J[Export results and run log]
```

### Baseline policies

The notebook checks missing values, unique values, duplicates, identifiers and valid target/date values. The baselines are:
- **No action:** contact nobody; use training prevalence as a constant risk score.
- **Low visits rule:** prioritize members with five or fewer visits in the previous 30 days, subject to the same monthly contact limit.

### Pipeline and validation

Four expanding chronological validation folds with a one-month gap simulate prediction on later months. Imputation, encoding and scaling are fitted within each training fold only. Numerical features use median imputation; categorical features use most-frequent imputation and one-hot encoding with unknown categories ignored. Scaling is used for logistic regression.

Nine features are retained: club, plan, joined channel, payment method, tenure, current and previous 30-day visits, price, and complaints in the previous 90 days. IDs, raw dates, age, the target and outcome-derived fields are excluded as model features. The final model is fitted on the development block excluding its last month as a gap before the held-out test.

## 4. Technologies Used

- Python — project implementation
- pandas and NumPy — data preparation, numerical calculations and analysis
- scikit-learn — pipelines, preprocessing, classifiers, validation and evaluation metrics
- matplotlib — charts, precision-recall and calibration visualizations
- Google Colab / Jupyter Notebook — interactive development and reproducible execution
- GitHub and Markdown — version control, technical documentation and project delivery

## 5. Setup and Run

### Option A — Google Colab

1. Download the completed `.ipynb` notebook from this repository.
2. Open [Google Colab](https://colab.research.google.com/) and upload the notebook.
3. Select **Runtime → Run all**. Execute the cells in order, including the results and environment-lock cells.
4. The notebook uses `wadi_renewals.csv` if present; otherwise it attempts to download the supplied dataset from the course source.
5. Review the validation tables, PR/calibration plots, threshold, slice analysis and final test results.

### Option B — Local environment

Use Python and Jupyter in a clean virtual environment compatible with the recorded runtime. From the repository directory, with the environment lock file present:

```bash
python -m pip install -r requirements-lock.txt
jupyter nbconvert --to notebook --execute "COMPLETED_NOTEBOOK.ipynb" --output executed.ipynb
```

Replace `COMPLETED_NOTEBOOK.ipynb` with the actual uploaded notebook filename, leaving the quotes if it contains spaces. If Jupyter/nbconvert is not available in the environment, use Colab or install the compatible tooling. A complete `pip freeze` from Colab may require platform-specific dependencies; clean-environment reproducibility should be checked before submission.

The fixed seed is **42**. The notebook writes the data SHA-256, environment versions, selected features, test months and results to `results/run_log.json`.

### Expected repository contents

- Completed runnable `.ipynb` notebook
- `README.md` — project overview and rerun instructions
- `TECHNICAL_DOCUMENTATION.md` — implementation details, decision logic and evaluation
- `requirements-lock.txt` — dependency versions generated by the notebook
- `results/` — evaluation tables, figures, final metrics and run log

The results and environment lock should be generated by the completed notebook and committed to the repository. See the [technical documentation](TECHNICAL_DOCUMENTATION.md) for the output filenames and verification checklist. The notebook’s report-generation cell writes a local README; retain this enhanced version in the repository when collecting fresh outputs.

## 6. Evaluation and Results

### Data leakage audit

Development-only cross-tabulation showed that `exit_survey_score` perfectly separated renewals from lapses. The supplied `member_lapse_rate` also appeared to incorporate the outcome: it matched the row's label for 89.08% of 824 members with a single development record.

| Audit stage | Mean validation ROC-AUC |
|---|---:|
| Both suspect features | 0.999943 |
| Remove exit survey | 0.912290 |
| Remove both | 0.778939 |

Both suspect features are excluded from all valid model comparisons and final predictions.

### Model comparison

Results are mean ± standard deviation over the same four validation folds. Savings are calculated under the break-even threshold and monthly capacity.

| Model | Average precision | ROC-AUC | Expected saving (SAR/expiry) |
|---|---:|---:|---:|
| No action | 0.2297 ± 0.0251 | 0.5000 ± 0.0000 | 0.00 ± 0.00 |
| Low visits rule | 0.4066 ± 0.0415 | 0.7215 ± 0.0132 | 8.63 ± 1.39 |
| Regularized logistic regression | **0.5222 ± 0.0227** | **0.7789 ± 0.0115** | **10.47 ± 1.42** |
| Histogram gradient boosting | 0.4853 ± 0.0378 | 0.7596 ± 0.0156 | 9.58 ± 1.30 |

Logistic regression also had lower validation Brier score (0.1453 vs 0.1506) and log loss (0.4483 vs 0.4641).

### Operating threshold and final test

The theoretical break-even probability is 25/(600 × 0.25) = 16.67%. The threshold was selected using validation data only while enforcing the 20% monthly contact limit. The frozen logistic regression policy uses threshold **0.318205 (31.82%)**. Pooled validation coverage was 19.97%, with expected savings of SAR 10.50 per expiry.

The held-out test was evaluated after freezing the model, features and threshold.

| Final test metric | Result |
|---|---:|
| Test records | 2,533 |
| ROC-AUC | 0.7559 |
| Average precision | 0.5488 |
| Precision | 57.62% |
| Recall | 38.54% |
| Contact coverage | 19.94% |
| Brier score | 0.1804 |
| Expected savings per expiry | SAR 12.25 |
| Total expected savings | **SAR 31,025** |
| Expected cost without action | SAR 453,000 |
| Expected cost with policy | SAR 421,975 |
| Expected cost reduction | 6.85% |

There were 505 selected contacts: 291 would-be lapses and 214 renewals. The results are modeled expectations based on the course assumptions, not measured causal savings.

### Error analysis by membership plan

Validation recall for the selected model was 42.21% (annual, n=1,364), 18.25% (monthly, n=1,378), 37.08% (quarterly, n=1,363) and 69.06% (student, n=1,308). Monthly memberships were the weakest slice.

A visit-decline feature (previous 30-day visits minus recent 30-day visits) was tested using gradient boosting. Monthly recall changed from 21.53% to 20.80%; the feature improved annual and student recall but reduced monthly and quarterly recall. The change was not adopted.

### Comparison with uncertainty

Paired member-cluster bootstrap (3,000 draws) compared expected savings on matched validation rows. The predefined minimum worthwhile improvement is SAR 2 per expiry.

| Challenger vs logistic regression | Effect (SAR/expiry) | 95% CI | Adjusted lower bound |
|---|---:|---:|---:|
| Gradient boosting | -0.887 | [-1.513, -0.305] | -1.602 |
| Gradient boosting with visit decline | -0.610 | [-1.212, -0.028] | -1.296 |

Neither challenger met the adoption criterion. The selected model is regularized logistic regression.

## 7. Limitations

False negatives may lead to missed retention opportunities; false positives use staff resources and may inconvenience members. Predictions should support human outreach, not denial of renewal or unfair pricing. The data are synthetic, pre-decision feature availability is assumed, and intervention effectiveness is assumed rather than measured. Returning-member performance does not establish performance on new members. Monitor calibration, capacity, outcomes and subgroup errors before deployment.

## 8. Future Improvements

- Confirm pre-decision feature availability and validate the model on real membership data.
- Investigate the monthly membership plan's low recall and assess targeted improvements without sacrificing overall savings.
- Assess generalization to new members and later periods; monitor data drift, calibration and subgroup errors.
- Conduct a controlled field evaluation to measure the effectiveness of retention calls and realized savings.
- Develop a decision-support interface for monthly prioritization and human review.

## 9. Acknowledgment

This project was developed by Badriah Ammash Althaqil as part of the **Machine Learning Foundations and Model Evaluation (AE-201)** training programme within the **AI Engineering Track** at [SDAIA Academy](https://github.com/SDAIAAcademy).

Thanks to SDAIA Academy for the educational course resources, starter notebook and synthetic dataset.

- SDAIA Academy GitHub: https://github.com/SDAIAAcademy
- [AE-201 course repository](https://github.com/SDAIAAcademy/ae-201)
- [Course dataset source used by the notebook](https://raw.githubusercontent.com/SDAIAAcademy/ae-201/main/labs/capstone/gym_renewals.csv)

For implementation details, see [Technical Documentation](TECHNICAL_DOCUMENTATION.md). Results in this README are reported from the completed project execution; clean-environment reproducibility remains to be verified.
