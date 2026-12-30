"""Independent Lab: Evaluate a Shallow Decision Tree on Wine + Small Regression Metric Check."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_validate, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def run_wine_depth_comparison() -> dict:
    """Compare DecisionTreeClassifier depths [1, 3, 5, None] on Wine development folds, then tune grid."""
    wine = load_wine()
    X, y = wine.data, wine.target
    target_names = list(wine.target_names)

    # Stratified split: 80% dev (142 rows), 20% untouched held-out test (36 rows)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    depth_results = {}
    for depth in [1, 3, 5, None]:
        model = DecisionTreeClassifier(max_depth=depth, random_state=42)
        cv_scores = cross_validate(
            model, X_dev, y_dev, cv=5, scoring="f1_macro", return_train_score=True
        )
        train_mean = float(cv_scores["train_score"].mean())
        val_mean = float(cv_scores["test_score"].mean())
        val_std = float(cv_scores["test_score"].std())
        depth_results[str(depth)] = {
            "train_f1": round(train_mean, 4),
            "val_f1": round(val_mean, 4),
            "val_std": round(val_std, 4),
            "gap": round(train_mean - val_mean, 4),
        }

    # Small grid search on development folds ONLY
    param_grid = {
        "max_depth": [1, 3, 5],
        "min_samples_leaf": [1, 2, 4],
    }
    search = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        param_grid=param_grid,
        cv=5,
        scoring="f1_macro",
    )
    search.fit(X_dev, y_dev)

    best_model = search.best_estimator_
    y_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    report_str = classification_report(
        y_test, y_pred, target_names=target_names, zero_division=0
    )

    # Identify misclassified rows on held-out test for error review
    errors = []
    for idx in range(len(y_test)):
        if y_test[idx] != y_pred[idx]:
            errors.append(
                {
                    "test_index": int(idx),
                    "actual_class": target_names[int(y_test[idx])],
                    "predicted_class": target_names[int(y_pred[idx])],
                }
            )

    return {
        "split_sizes": (int(len(y_dev)), int(len(y_test))),
        "target_names": target_names,
        "depth_results": depth_results,
        "best_params": search.best_params_,
        "best_cv_f1": round(float(search.best_score_), 4),
        "test_macro_f1": round(macro_f1, 4),
        "confusion_matrix": cm,
        "classification_report": report_str,
        "errors": errors,
        "total_cm_count": int(cm.sum()),
    }


def run_regression_metrics_example() -> dict:
    """Compute MAE, MSE, RMSE, and R2 on a small numeric example."""
    actual = np.array([10.0, 20.0, 30.0, 40.0])
    predicted = np.array([12.0, 18.0, 35.0, 37.0])
    mae = float(mean_absolute_error(actual, predicted))
    mse = float(mean_squared_error(actual, predicted))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(actual, predicted))
    return {
        "actual": actual.tolist(),
        "predicted": predicted.tolist(),
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }


def plot_depth_and_cm(wine_res: dict, output_path: str = "tree_evaluation.png") -> None:
    """Create side-by-side chart: Train vs Val Macro F1 by Tree Depth & Held-Out Confusion Matrix."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))

    labels = list(wine_res["depth_results"].keys())
    train_scores = [wine_res["depth_results"][k]["train_f1"] for k in labels]
    val_scores = [wine_res["depth_results"][k]["val_f1"] for k in labels]
    x = np.arange(len(labels))
    width = 0.35

    ax1.bar(x - width / 2, train_scores, width, label="Train Macro F1", color="#2b5c8f")
    ax1.bar(x + width / 2, val_scores, width, label="5-Fold CV Val Macro F1", color="#e76f51")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"depth={k}" for k in labels])
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("Macro F1 Score")
    ax1.set_title("Decision Tree: Train vs Validation F1 (Wine Dev Set)", fontsize=10.5)
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    cm = wine_res["confusion_matrix"]
    im = ax2.imshow(cm, cmap="Blues")
    ax2.set_xticks([0, 1, 2])
    ax2.set_yticks([0, 1, 2])
    ax2.set_xticklabels(wine_res["target_names"], fontsize=9)
    ax2.set_yticklabels(wine_res["target_names"], fontsize=9)
    ax2.set_xlabel("Predicted Class")
    ax2.set_ylabel("Actual Class")
    ax2.set_title(
        f"Held-Out Test Confusion Matrix (F1={wine_res['test_macro_f1']:.3f})", fontsize=10.5
    )
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            color = "white" if val > cm.max() / 2 else "black"
            ax2.text(j, i, str(val), ha="center", va="center", color=color, fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    wine_res = run_wine_depth_comparison()
    print("=== 1. Wine Decision Tree Depth Comparison (Stratified 80/20 Split) ===")
    print(f"  Split sizes: dev={wine_res['split_sizes'][0]}, held-out test={wine_res['split_sizes'][1]}")
    for depth_key, metrics in wine_res["depth_results"].items():
        print(
            f"  max_depth={depth_key:4s} | train_f1={metrics['train_f1']:.4f} | "
            f"val_f1={metrics['val_f1']:.4f} (+/- {metrics['val_std']:.4f}) | gap={metrics['gap']:.4f}"
        )

    print(f"\n  GridSearchCV best params: {wine_res['best_params']}")
    print(f"  Best CV Macro F1: {wine_res['best_cv_f1']:.4f}")
    print(f"  Held-out Test Macro F1: {wine_res['test_macro_f1']:.4f}")
    print("  Labeled Confusion Matrix (rows=actual, cols=predicted):")
    print(" ", wine_res["target_names"])
    print(wine_res["confusion_matrix"])
    print(f"  Total samples in confusion matrix: {wine_res['total_cm_count']}")
    print("\n  Per-class Classification Report:\n" + wine_res["classification_report"])
    print(f"  Misclassified test examples ({len(wine_res['errors'])}): {wine_res['errors']}")

    reg_res = run_regression_metrics_example()
    print("\n=== 2. Small Numeric Regression Metrics Check ===")
    print(f"  Actual:    {reg_res['actual']}")
    print(f"  Predicted: {reg_res['predicted']}")
    print(f"  MAE={reg_res['mae']:.4f}, MSE={reg_res['mse']:.4f}, RMSE={reg_res['rmse']:.4f}, R2={reg_res['r2']:.4f}")

    plot_depth_and_cm(wine_res, "tree_evaluation.png")
    assert Path("tree_evaluation.png").exists()
    print("\nSaved plot: tree_evaluation.png")


if __name__ == "__main__":
    main()
