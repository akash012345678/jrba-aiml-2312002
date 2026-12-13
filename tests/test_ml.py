import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733

# ---- my own tests below ----


def test_encode_labels_normalizes_case_and_spaces():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]


def test_encode_labels_invalid_raises_keyerror():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])


def test_split_and_scale_fits_scaler_on_training_rows_only():
    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12
    a, b, c, d, s = ml_utils.split_and_scale(X, y)
    assert len(a) == 30
    assert len(b) == 10
    assert sum(d) == 3
    assert a.mean(axis=0) == pytest.approx([0.0, 0.0], abs=1e-6)


def test_apply_threshold_inclusive_and_custom_threshold():
    assert ml_utils.apply_threshold([0.2, 0.5, 0.71]) == [0, 1, 1]
    assert ml_utils.apply_threshold([0.3, 0.29], 0.3) == [1, 0]


def test_confusion_counts_returns_correct_order():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]

    assert ml_utils.confusion_counts(y_true, y_pred) == (3, 1, 2, 2)


def test_precision_recall_handles_zero_denominators():
    assert ml_utils.precision_recall([1, 1, 0], [0, 0, 0]) == (0.0, 0.0)


def test_f1_uses_harmonic_mean():
    assert ml_utils.f1(1.0, 0.5) == 0.667
    assert ml_utils.f1(0.667, 0.5) == 0.572


def test_f1_handles_both_zero():
    assert ml_utils.f1(0.0, 0.0) == 0.0


def test_clean_customers_does_not_mutate_input():
    raw = prep.load_raw("data/customers.csv")
    raw_copy = raw.copy(deep=True)
    prep.clean_customers(raw)
    assert raw.equals(raw_copy)


def test_clean_customers_drops_invalid_churn_and_tenure():
    raw = pd.DataFrame([
        {
            "customer_id": "C001", "area": "Adyar", "area_type": "urban",
            "plan": "basic", "monthly_fee": "Rs 499", "tenure_months": "12",
            "avg_speed_mbps": "50.0", "outages_last_3m": "1",
            "support_calls_last_3m": "0", "late_payments_last_6m": "0",
            "payment_mode": "UPI", "final_bill_raised": "No", "churned": " yes ",
        },
        {
            "customer_id": "C002", "area": "Adyar", "area_type": "urban",
            "plan": "basic", "monthly_fee": "499", "tenure_months": "10",
            "avg_speed_mbps": "", "outages_last_3m": "0",
            "support_calls_last_3m": "0", "late_payments_last_6m": "0",
            "payment_mode": "Cash", "final_bill_raised": "No", "churned": "maybe",
        },
        {
            "customer_id": "C003", "area": "Melur", "area_type": "rural",
            "plan": "pro", "monthly_fee": "899", "tenure_months": "0",
            "avg_speed_mbps": "40.0", "outages_last_3m": "2",
            "support_calls_last_3m": "1", "late_payments_last_6m": "0",
            "payment_mode": "AutoPay", "final_bill_raised": "No", "churned": "No",
        },
        {
            "customer_id": "C004", "area": "Melur", "area_type": "rural",
            "plan": "pro", "monthly_fee": "899", "tenure_months": "-3",
            "avg_speed_mbps": "40.0", "outages_last_3m": "2",
            "support_calls_last_3m": "1", "late_payments_last_6m": "0",
            "payment_mode": "AutoPay", "final_bill_raised": "No", "churned": "No",
        },
    ])
    clean = prep.clean_customers(raw)
    assert len(clean) == 1
    assert clean.loc[0, "customer_id"] == "C001"
    assert clean.loc[0, "monthly_fee"] == 499
    assert clean.loc[0, "churned"] == 1
    assert clean.loc[0, "tenure_months"] == 12


def test_churn_rate_by_payment_mode(customers):
    rates = prep.churn_rate_by(customers, "payment_mode")
    assert list(rates.index) == ["AutoPay", "Cash", "UPI"]
    assert rates.to_dict() == {"AutoPay": 15.9, "Cash": 37.9, "UPI": 23.8}


def test_prep_main_zero_clean_rows_with_tmp_path(tmp_path, monkeypatch, capsys):
    raw = prep.load_raw("data/customers.csv").iloc[[0]].copy()
    raw["churned"] = "invalid"
    csv_path = tmp_path / "empty_after_clean.csv"
    raw.to_csv(csv_path, index=False)

    monkeypatch.chdir(tmp_path)
    exit_code = prep.main([str(csv_path)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Raw rows: 1" in captured.out
    assert "Clean rows: 0" in captured.out
    assert "Churn rate: 0.0%" in captured.out
    assert "Missing avg_speed_mbps: 0" in captured.out
    assert (tmp_path / "out" / "customers_clean.csv").exists()
    assert (tmp_path / "out" / "eda.png").exists()


def test_split_data_is_reproducible(customers):
    X_tr1, X_te1, y_tr1, y_te1 = train.split_data(customers)
    X_tr2, X_te2, y_tr2, y_te2 = train.split_data(customers)
    assert len(X_tr1) == 450 and len(X_te1) == 150
    assert X_tr1.equals(X_tr2)
    assert X_te1.equals(X_te2)
    assert y_tr1.equals(y_tr2)
    assert y_te1.equals(y_te2)


def test_group_report_returns_expected_groups_and_zero_churn_recall():
    y_true = [0, 0, 1, 0]
    y_pred = [1, 0, 1, 0]
    groups = ["Rural", "Rural", "Urban", "Urban"]
    report = train.group_report(y_true, y_pred, groups)

    assert list(report.index) == ["Rural", "Urban"]
    assert list(report.columns) == [
        "customers",
        "actual_churn_pct",
        "predicted_churn_pct",
        "recall",
    ]
    assert report.loc["Rural", "recall"] == 0.0
    assert report.loc["Urban", "recall"] == 1.0


def test_predict_ticket_valid_and_needs_human():
    df = pd.read_csv("data/tickets.csv")
    model = tickets.build_text_model().fit(df["text"], df["category"])

    cat_ok, prob_ok = tickets.predict_ticket(model, "Net not working since morning")
    assert cat_ok == "no_connection"
    assert prob_ok >= 0.5

    cat_low, prob_low = tickets.predict_ticket(model, "hello")
    assert cat_low == "needs_human"
    assert prob_low < 0.5


def test_tickets_main_no_args_prints_usage_to_stderr(capsys):
    exit_code = tickets.main([])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert 'Usage: python tickets.py "<ticket text>"' in captured.err







