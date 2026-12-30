# AE-201 Capstone — Wadi Fitness Clubs

## Membership Non-Renewal Prediction

**Student:** Badriah Ammash Althaqil  
**Program:** SDAIA Academy – AI Engineering Track  
**Course:** AE-201 – Machine Learning Foundations and Model Evaluation

## 1. Project Objective
Develop a machine learning system to predict membership non-renewal and support proactive retention decisions.

## 2. Dataset
- Total records: 12,000
- Development records: 9,467
- Test records: 2,533
- Target: lapsed
- Prediction type: Binary classification
- Random seed: 42

## 3. Business Decision
- Retention call cost: SAR 25
- Membership lapse cost: SAR 600
- Intervention success rate: 25%
- Maximum monthly contact capacity: 20%

## 4. Methodology
- Exploratory data analysis
- Data quality assessment
- Chronological validation with four folds
- One-month validation gap
- Missing value imputation
- One-hot encoding
- Feature scaling for logistic regression
- Data leakage prevention
- Cost-aware threshold selection

## 5. Data Leakage Audit
Two leakage features were identified and excluded:
- exit_survey_score
- member_lapse_rate

Mean validation ROC-AUC:
- Before removing leakage: 0.9999
- After removing exit survey: 0.9123
- After removing both features: 0.7789

## 6. Model Comparison

| Model | Mean AP | Mean ROC-AUC | Saving per row (SAR) |
|---|---:|---:|---:|
| No Action | 0.2297 | 0.5000 | 0.00 |
| Low Visits Rule | 0.4066 | 0.7215 | 8.63 |
| Logistic Regression | 0.5222 | 0.7789 | 10.47 |
| Gradient Boosting | 0.4853 | 0.7596 | 9.58 |

Selected model: Logistic Regression.

## 7. Decision Threshold
- Break-even probability: 16.67%
- Selected threshold: 31.82%
- Validation coverage: 19.97%

## 8. Error Analysis
Performance was evaluated across annual, monthly,
quarterly and student membership plans.

Monthly memberships showed the lowest recall.
An additional visit-decline feature was tested,
but the change was not adopted.

## 9. Statistical Comparison
Paired bootstrap confidence intervals were used
to compare models on matched validation records.

The minimum worthwhile improvement was defined
as SAR 2 per membership.

Neither gradient boosting challenger achieved
the required improvement over logistic regression.

## 10. Final Test Results
- ROC-AUC: 0.7559
- Average Precision: 0.5488
- Precision: 57.62%
- Recall: 38.54%
- Contact coverage: 19.94%
- Expected saving per membership: SAR 12.25
- Total expected savings: SAR 31,025
- Expected cost reduction: 6.85%

## 11. Responsible AI
Outcome-derived features and unnecessary personal
data were excluded. The model supports human
retention decisions and requires monitoring
across membership groups.

The dataset is synthetic, and financial savings
are expected estimates, not observed savings.

## 12. Reproducibility
Open the submitted IPYNB notebook in Google Colab
and run all cells in order using random seed 42.

The dependency lock file and generated evaluation
outputs should accompany the notebook.

## Conclusion
Logistic Regression provides the best overall
validation performance and expected economic
benefit under the specified contact capacity.
