# Malligai Fibernet – Churn & Support Ticket ML

## Commands

| Command | Description |
|---|---|
| `python prep.py` | Cleans `data/customers.csv` using rules R1–R8, exports `out/customers_clean.csv`, saves side-by-side churn charts to `out/eda.png`, and prints summary counts. |
| `python train.py` | Trains and evaluates churn models (`baseline`, `logistic`, `logistic_balanced`, `tree`), runs 5-fold CV and the leakage experiment, prints the Rural/Urban fairness report, and writes `out/metrics.json`. |
| `python tickets.py "ticket text"` | Trains the TF-IDF + Multinomial Naive Bayes classifier on `data/tickets.csv` and predicts the ticket category (or `needs_human` when confidence is below `0.5`). |
