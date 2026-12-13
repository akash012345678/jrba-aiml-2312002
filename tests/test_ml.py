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






