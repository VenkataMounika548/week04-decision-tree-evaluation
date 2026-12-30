"""Reproduces Sheet 3 Hands-On Code Walkthrough examples for Week 4."""
import numpy as np
from sklearn.datasets import load_iris, load_wine
from sklearn.model_selection import train_test_split, GridSearchCV, cross_validate
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def run_lesson() -> None:
    print("=== 1. lesson.py (GridSearchCV on Iris) ===")
    X, y = load_iris(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=42, stratify=y)
    search = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        {"max_depth": [1, 2, 3, 5]},
        cv=5,
        scoring="f1_macro",
    )
    search.fit(X_tr, y_tr)
    pred = search.predict(X_te)
    print("  Best params:", search.best_params_)
    print("  Confusion matrix:\n", confusion_matrix(y_te, pred))
    print(classification_report(y_te, pred, zero_division=0))


def run_metrics_workshop() -> None:
    print("=== 2. metrics_workshop.py (Classification & Regression Metrics) ===")
    actual = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    predicted = [0, 0, 0, 1, 0, 1, 1, 1, 0, 1]
    cm = confusion_matrix(actual, predicted, labels=[0, 1])
    print("  Confusion matrix (labels=[0, 1]):\n", cm)
    print(classification_report(actual, predicted, labels=[0, 1], zero_division=0))

    true = np.array([12.0, 18.0, 24.0, 30.0])
    estimate = np.array([10.0, 20.0, 22.0, 34.0])
    print(f"  MAE:  {mean_absolute_error(true, estimate):.4f}")
    print(f"  RMSE: {np.sqrt(mean_squared_error(true, estimate)):.4f}")
    print(f"  R2:   {r2_score(true, estimate):.4f}\n")


def run_tree_depth() -> None:
    print("=== 3. tree_depth.py (Wine Depth Comparison: 5-fold CV) ===")
    X, y = load_wine(return_X_y=True)
    X_dev, _, y_dev, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    for depth in [1, 2, 4, None]:
        model = DecisionTreeClassifier(max_depth=depth, random_state=42)
        scores = cross_validate(
            model, X_dev, y_dev, cv=5, scoring="f1_macro", return_train_score=True
        )
        print(
            f"  depth={str(depth):4s} | train_f1={scores['train_score'].mean():.3f} | "
            f"val_f1={scores['test_score'].mean():.3f}"
        )


if __name__ == "__main__":
    run_lesson()
    run_metrics_workshop()
    run_tree_depth()
