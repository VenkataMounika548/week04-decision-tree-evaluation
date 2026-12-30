"""Automated verification for Week 4 decision tree evaluation and metrics."""
import numpy as np
from sklearn.metrics import precision_score, recall_score, mean_absolute_error
from tree_evaluation_lab import run_wine_depth_comparison, run_regression_metrics_example


def run_tests() -> None:
    # TC-01: Wine split & confusion matrix total equals held-out test size
    wine_res = run_wine_depth_comparison()
    dev_n, test_n = wine_res["split_sizes"]
    assert (dev_n, test_n) == (142, 36)
    assert wine_res["total_cm_count"] == test_n
    assert wine_res["test_macro_f1"] >= 0.85
    print(f"TC-01 PASS: CM total={wine_res['total_cm_count']} matches test size={test_n}, Macro F1={wine_res['test_macro_f1']:.4f}.")

    # TC-02: Regression metrics match exact manual calculation
    reg_res = run_regression_metrics_example()
    # errors = [2, -2, 5, -3] -> |e| = [2, 2, 5, 3] -> sum=12 -> MAE=3.0; e^2 = [4, 4, 25, 9] -> sum=42 -> MSE=10.5
    assert np.isclose(reg_res["mae"], 3.0)
    assert np.isclose(reg_res["mse"], 10.5)
    assert np.isclose(reg_res["rmse"], np.sqrt(10.5))
    print(f"TC-02 PASS: Regression MAE={reg_res['mae']:.4f}, MSE={reg_res['mse']:.4f}, RMSE={reg_res['rmse']:.4f}.")

    # TC-03: Boundary - zero positive predictions handled safely with zero_division=0
    actual_b = [0, 0, 1, 1]
    pred_b = [0, 0, 0, 0]
    p = precision_score(actual_b, pred_b, zero_division=0)
    r = recall_score(actual_b, pred_b, zero_division=0)
    assert p == 0.0 and r == 0.0
    print(f"TC-03 PASS: Zero-positive-prediction boundary handled safely (precision={p}, recall={r}).")


if __name__ == "__main__":
    run_tests()
