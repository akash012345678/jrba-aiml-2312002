# What the model does

This model predicts whether a Malligai Fibernet broadband customer is likely to churn (`churned = 1`) or remain active (`churned = 0`). Its intended purpose is to support customer retention outreach—such as proactive service checks or retention offers—rather than automated enforcement. The primary candidate model is a class-balanced logistic regression classifier (`LogisticRegression(max_iter=1000, class_weight="balanced")`) wrapped in a scikit-learn preprocessing pipeline (`SimpleImputer(strategy="median")` and `StandardScaler` for numeric features; `OneHotEncoder(handle_unknown="ignore")` for categorical features).

# Data

The dataset originates from `data/customers.csv` (621 raw records), cleaned by `prep.py` into 600 valid customer records with an overall churn rate of 26.3% (158 churned customers) and 31 missing `avg_speed_mbps` values. Records are split with a stratified 75/25 split (`450` training rows / `150` test rows, `random_state=42`). Normal models use 8 features:

- **Numeric:** `tenure_months`, `monthly_fee`, `avg_speed_mbps`, `outages_last_3m`, `support_calls_last_3m`, `late_payments_last_6m`
- **Categorical:** `plan`, `payment_mode`

`customer_id`, `area`, and `area_type` are excluded from all models, and `final_bill_raised` is excluded from normal models because it is a post-churn leakage variable. All preprocessing is fitted exclusively on the training split.

# Results

| Model | Accuracy | Precision | Recall | F1 | Confusion `[[TN, FP], [FN, TP]]` |
|---|---|---|---|---|---|
| `baseline` | 0.733 | 0.000 | 0.000 | 0.000 | `[[110, 0], [40, 0]]` |
| `logistic` | 0.800 | 0.750 | 0.375 | 0.500 | `[[105, 5], [25, 15]]` |
| `logistic_balanced` | 0.680 | 0.429 | 0.600 | 0.500 | `[[78, 32], [16, 24]]` |
| `tree` | 0.747 | 0.571 | 0.200 | 0.296 | `[[104, 6], [32, 8]]` |
| `leakage` (experiment) | 0.993 | 1.000 | 0.975 | 0.987 | `[[110, 0], [1, 39]]` |

On the 450 training rows, 5-fold stratified cross-validation F1 for `logistic_balanced` is `0.527 +/- 0.055`. Adding `final_bill_raised` in the separate leakage experiment inflates F1 to `0.987` because a final bill is raised after a customer churns, confirming why it must not be deployed.

# Fairness check

Evaluating `logistic_balanced` test predictions across `area_type` (which is never used as an input feature) yields:

| Group | Customers | Actual Churn % | Predicted Churn % | Recall |
|---|---|---|---|---|
| `Rural` | 68 | 26.5% | 36.8% | 0.500 |
| `Urban` | 82 | 26.8% | 37.8% | 0.682 |

Both groups have nearly identical actual churn rates (26.5% vs. 26.8%) and similar predicted churn rates (36.8% vs. 37.8%), yet recall is lower for Rural customers (0.500) than Urban customers (0.682). Even without `area_type` as a feature, proxy differences in correlated features—such as plan mix, payment mode (`Cash` vs. `AutoPay`/`UPI`), outage/support-call behavior, or speed measurements—can cause the model to miss more Rural churners. In addition, the Rural test subgroup has only 18 actual churners (vs. 22 in Urban), so small count differences noticeably affect recall.

# Limitations and safe use

- **Moderate predictive power:** With a test F1 of `0.500` and precision of `0.429`, `logistic_balanced` produces many false positives (`32` on the 150-row test set) and misses `40%` of actual churners.
- **Sample size and missingness:** Results are based on 600 cleaned records (`150` test rows) and median-imputed `avg_speed_mbps` values (`31` missing overall).
- **Safe use policy:** This model must **not** be used to deny service, discriminate against customers (including by rural/urban location), or make automatic decisions without human review. Predictions should only inform voluntary, supportive retention outreach reviewed by staff.
