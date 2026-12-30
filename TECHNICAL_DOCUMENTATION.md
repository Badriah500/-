# Technical Documentation — AE-201 Wadi Fitness Clubs

**Author:** Badriah Ammash Althaqil (بدرية عماش الثقيل)  
**Training programme:** [SDAIA Academy](https://github.com/SDAIAAcademy) — AI Engineering Track  
**Course:** AE-201 — Machine Learning Foundations and Model Evaluation

## 1. System scope and workflow

This notebook-based decision-support prototype predicts the probability of membership non-renewal before the next expiry month and prioritizes retention calls under a monthly capacity constraint. It is not a live production service.

```mermaid
flowchart TD
    A[Read synthetic membership records] --> B[Quality and leakage checks]
    B --> C[Chronological development and test split]
    C --> D[Fold-wise preprocessing and model fitting]
    D --> E[Out-of-fold probabilities and model comparison]
    E --> F[Threshold and monthly capacity selection]
    F --> G[Slice analysis and paired comparison]
    G --> H[Freeze model, features and threshold]
    H --> I[Final held-out test]
    I --> J[Save metrics, plots and run log]
```

## 2. Data contract and feature availability

| Field | Role |
|---|---|
| `row_id` | Unique expiry record; sorting, alignment and duplicate checks only |
| `member_id` | Member identifier for overlap and cluster bootstrap; excluded as predictor |
| `period_end` / derived `month` | Time ordering, validation split and monthly call limit |
| `lapsed` | Binary target (1 = lapse; 0 = renewal) |
| `club`, `plan`, `joined_channel`, `payment_method` | Categorical predictors |
| `tenure_months`, `visits_last_30d`, `visits_prev_30d`, `price_sar`, `complaints_90d` | Numerical predictors |
| `exit_survey_score`, `member_lapse_rate` | Removed as suspected outcome-derived leakage |
| Age | Excluded for data minimization |
| `visit_decline` | Experimental engineered feature; not part of selected model |

The input is the course's synthetic `wadi_renewals.csv` or the source downloaded by the notebook. All supplied rows are treated as eligible. Verify that the nine allowed predictors are available before the decision in a real deployment. Do not use future values, outcome-derived aggregates or the target at inference time.

## 3. Validation and leakage safeguards

- Ordered monthly development block: January 2025–February 2026 (9,467 rows).
- Held-out test: March–June 2026 (2,533 rows).
- Development validation: four expanding `TimeSeriesSplit` folds on unique months, with `gap=1`.
- Final model is fit on the development block excluding the last development month; test does not drive model, feature or policy selection.
- Repeated members can occur across time blocks; this resembles recurring membership decisions and does not validate generalization to new members.
- Each pipeline learns preprocessing and model parameters on training rows only. The leakage diagnostic uses development data, not test outcomes.

| Fold | Training rows | Validation rows |
|---|---:|---:|
| 1 | 3,365 | 1,292 |
| 2 | 4,706 | 1,344 |
| 3 | 6,017 | 1,367 |
| 4 | 7,361 | 1,410 |

`exit_survey_score` identifies outcomes perfectly in the development cross-tab (7,351 renewals score zero; 2,116 lapses have scores 1–5). Among 824 members with one development record, the supplied `member_lapse_rate` equals the observed label for 89.08%; it also matches the development member mean (within rounding tolerance) in 53.21% of rows. This strongly suggests own-label/future-label information. Sequential removal reduces average fold AUC from 0.999943 to 0.912290 to 0.778939.

## 4. Implementation

The notebook uses Python, pandas, NumPy, matplotlib and scikit-learn. The fixed random seed is 42.

| Function or component | Responsibility |
|---|---|
| `pipeline(features, kind)` | Builds a training-only preprocessing and classifier pipeline |
| `predict_folds(frame, features, kind)` | Generates out-of-fold predictions on chronological validation rows |
| `rule(d)` | Low-visits baseline risk ranking |
| `actions(frame, scores, threshold)` | Applies score threshold, descending rank and 20% capacity per month |
| `saving(y, a)` | Calculates modeled per-expiry incremental savings |
| `metrics(y, p, a)` | Evaluates ranking, coverage, precision, recall, FPR, error counts and costs |
| `choose_threshold(d)` | Chooses the threshold on pooled validation predictions based on savings |
| `slices(d, t)` | Evaluates the same policy separately by membership plan |
| `add_feature(d)` | Computes `visit_decline` for challenger experiment |
| `paired(d1, t1, d2, t2)` | Compares expected savings on matched rows via member-cluster bootstrap |

### Preprocessing and model configuration

Numerical: median imputer with missingness indicators; standard scaling for the linear model. Categorical: most-frequent imputer and one-hot encoding with `handle_unknown="ignore"`. The example training-fold transformation produces 25 encoded features from the nine retained fields.

- Logistic regression: L2-regularized, `C=0.1`, `max_iter=1000`, fixed seed.
- Histogram gradient boosting: `max_iter=120`, `max_leaf_nodes=15`, `l2_regularization=2`, `early_stopping=False`, fixed seed.
- Baselines: no action and low recent visits (five or fewer), capacity constrained.

## 5. Decision logic and economics

For a predicted lapse probability p, call cost C=25 SAR, lapse loss L=600 SAR, and assumed success probability s=0.25:

```text
Expected net benefit of a call = p × L × s − C = 150p − 25
Break-even probability = 25 / 150 = 0.166667
Observed-label modeled saving per expiry = action × (150 × label − 25)
Expected policy cost = sum(600 × label − saving)
```

The validation sweep compares thresholds under the same monthly capacity. The chosen operating threshold for the selected logistic regression model is 0.3182051282051282. Within each month, sort scores descending; call only memberships at or above threshold, up to floor(0.20 × eligible memberships that month). Ties use stable sorting on the input row order. The ranking score is a predicted probability; the low-visits baseline is a rank score, not a calibrated probability.

## 6. Validation metrics and model selection

| Model | AP mean ± SD | AUC mean ± SD | Saving mean ± SD (SAR/expiry) |
|---|---:|---:|---:|
| No action | 0.229723 ± 0.025060 | 0.500000 ± 0.000000 | 0.000000 ± 0.000000 |
| Low visits rule | 0.406599 ± 0.041500 | 0.721512 ± 0.013234 | 8.632348 ± 1.389932 |
| Logistic regression | 0.522178 ± 0.022747 | 0.778939 ± 0.011494 | 10.469259 ± 1.422166 |
| Gradient boosting | 0.485328 ± 0.037764 | 0.759638 ± 0.015614 | 9.584258 ± 1.295324 |

The table uses fold-wise policies with the break-even threshold (or the baseline rule). Pooled validation threshold tuning gives logistic regression coverage 0.199704 and saving SAR 10.497875 per expiry. The policy is selected for measured performance and economics, not ROC-AUC alone. Lower Brier loss and log loss support logistic regression's relative probability quality. PR curves and calibration plots are generated in the notebook.

## 7. Slice analysis

| Plan | Validation size | Lapses | Logistic recall | Tree recall before | Tree recall after |
|---|---:|---:|---:|---:|---:|
| Annual | 1,364 | 289 | 42.21% | 37.72% | 40.14% |
| Monthly | 1,378 | 274 | 18.25% | 21.53% | 20.80% |
| Quarterly | 1,363 | 267 | 37.08% | 33.71% | 32.58% |
| Student | 1,308 | 417 | 69.06% | 64.51% | 66.43% |

Monthly plans have the weakest logistic recall (approximate Wilson interval 14.12%–23.25%, under an independence approximation). The visit-decline experiment offered no consistent improvement: monthly tree recall fell by 0.73 percentage points; annual and student recall increased; quarterly recall fell. Slice metrics are descriptive, not proof of fairness or disparity causation.

## 8. Uncertainty and frozen decision

The paired bootstrap uses member clusters so repeated expiries for a member are sampled together. It resamples clusters 3,000 times with seed 42 and reports the 2.5% and 97.5% percentiles, plus conservative 1.25% and 98.75% percentiles for two challengers. Adopt a challenger only if its adjusted lower bound exceeds SAR 2 per expiry.

| Challenger | Mean effect, SAR/expiry | 95% CI | Conservative bounds |
|---|---:|---:|---:|
| Tree | -0.886754 | [-1.512938, -0.305073] | [-1.602087, -0.218214] |
| Tree + visit decline | -0.609643 | [-1.211802, -0.027669] | [-1.296032, 0.074420] |

Neither qualifies. Freeze logistic regression with the nine allowed predictors and threshold 0.3182051282051282. These intervals are conditional on the validation policies and do not cover all temporal or selection uncertainty.

## 9. Final held-out test

| Actual outcome | Not selected | Selected |
|---|---:|---:|
| Renewed (0) | 1,564 (TN) | 214 (FP) |
| Lapsed (1) | 464 (FN) | 291 (TP) |

- N = 2,533; lapse count = 755; 505 contacts (coverage 19.94%).
- AP = 0.548760; ROC-AUC = 0.755882; precision = 0.576238; recall = 0.385430; FPR = 0.120360; Brier = 0.180416.
- No-action cost = 755 × SAR 600 = SAR 453,000.
- Net expected saving = 291 × SAR 125 − 214 × SAR 25 = SAR 31,025.
- Expected remaining cost = SAR 421,975; expected reduction = 6.85%.

Final test recall by plan: annual 37.95% (n=629), monthly 17.49% (n=598), quarterly 29.93% (n=664), student 61.30% (n=642).

## 10. Rerun and evidence

Run the submitted completed notebook in order in Google Colab or a compatible Python/Jupyter environment. The initial cells load the dataset (with a course-hosted download fallback) and the final cells generate the evidence and record package versions, timestamp, input hash and final output. The repository should include the locked environment created by `pip freeze`. This documentation does not itself guarantee that the lock is portable to every OS.

Expected generated files:
- `results/leakage.csv`
- `results/fold_metrics.csv`
- `results/precision_recall.png`
- `results/calibration.png`
- `results/threshold.png`
- `results/slices_change.csv`
- `results/paired.csv`
- `results/final.json`
- `results/test_slices.csv`
- `results/run_log.json`
- `requirements-lock.txt`
- `README.md`

The notebook's report-generation cell may overwrite a local README when rerun; preserve this enhanced README in the repository when collecting fresh execution outputs.

**Submission verification:** check that the public repository has the completed .ipynb, this documentation, README, actual lock and generated results; that the notebook opens and executes from a clean clone; and that the documented source, data hash, saved metrics and commit history match the submission. Do not claim independent rerun success until this is verified.

## 11. Responsible operation

Use human review for outreach, avoid unnecessary personal information, and monitor subgroup performance, calibration, drift and call capacity. Missed lapses lose retention opportunities; unnecessary outreach can inconvenience members and waste resources. A controlled field evaluation would be required to substantiate the assumed 25% intervention effectiveness and realized savings.

## 12. Source and programme attribution

This technical documentation is based on the completed project printout and the supplied AE-201 course notebook. The numerical results are reported from that project execution; the documentation was not produced by an independent rerun.

- [SDAIA Academy on GitHub](https://github.com/SDAIAAcademy)
- [AE-201 course repository](https://github.com/SDAIAAcademy/ae-201)
- [Dataset referenced by the notebook](https://raw.githubusercontent.com/SDAIAAcademy/ae-201/main/labs/capstone/gym_renewals.csv)
