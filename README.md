# Week 04 Deliverable: Decision Trees, Model Evaluation & Feature Engineering

## Purpose & Why the Test Set Is Not a Tuning Dataset
This project reproduces the Week 4 walkthrough examples (`lesson.py`, `metrics_workshop.py`, `tree_depth.py`) and completes the independent `load_wine` decision tree depth and evaluation lab.

**Why the final test set must never be used for tuning:**
Hyperparameters (`max_depth`, `min_samples_leaf`) and model selection decisions must be made strictly on development cross-validation folds. If you repeatedly inspect the test set to pick the best depth or threshold, information from the test set leaks into your modeling choices—turning the test set into another validation set and producing an overly optimistic estimate of performance on truly unseen data.

---

## Key Observations, Error Review & Limitations
* **Underfitting vs. Overfitting Across Depths (5-Fold CV on Wine Dev Split):**
  * `max_depth=1`: Train F1 = `0.5221`, Val F1 = `0.5029` (underfits—a single split cannot separate 3 wine cultivars).
  * `max_depth=3`: Train F1 = `0.9965`, Val F1 = `0.9266` (`gap=0.0700`—best single-depth CV score).
  * `max_depth=5` and `max_depth=None`: Train F1 = `1.0000`, Val F1 = `0.9203` (`gap=0.0797`—memorizes training folds with no CV gain).
* **GridSearchCV Winner & Held-Out Confusion Matrix:** Tuning `max_depth=[1, 3, 5]` and `min_samples_leaf=[1, 2, 4]` via 5-fold CV selected `{'max_depth': 3, 'min_samples_leaf': 2}` (CV Macro F1 = `0.9331`). Evaluated once on the untouched 36-row test set, it achieved Macro F1 = `1.0000` (`[[12, 0, 0], [0, 14, 0], [0, 0, 10]]`).
* **Class Error Review (Walkthrough Comparison):** On the small `Iris` walkthrough (`lesson.py`), the `max_depth=3` tree misclassified **3 class-2 examples as class-1** and **1 class-1 example as class-2** (class-2 recall = `0.77`). On the `Wine` dataset, **zero** errors occurred on this specific 36-row test split, which highlights a key limitation: with only 36 test samples, even a single misclassified row changes accuracy by `~2.8%`.

---

## Data Provenance & Split Strategy
* **Classification Data:** Built-in `sklearn.datasets.load_wine()` dataset (`178` samples, `13` numeric chemical features, `3` cultivar classes: `class_0`, `class_1`, `class_2`). Stratified split: `142` development rows (`80%`) / `36` held-out test rows (`20%`), `random_state=42`.
* **Regression Example Data:** Small self-created synthetic arrays (`actual=[10, 20, 30, 40]`, `predicted=[12, 18, 35, 37]`) inside `tree_evaluation_lab.py`.

---

## Environment Setup
1. Open a terminal inside `week04-decision-tree-evaluation/`.
2. Create and activate a virtual environment:
   * **Windows:**
     ```bash
     python -m venv .venv
     .venv\Scripts\activate
     ```
   * **macOS / Linux:**
     ```bash
     python -m venv .venv
     source .venv/bin/activate
     ```
3. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```

---

## Execution Order
1. **Reproduce Sheet 3 walkthroughs (`lesson.py`, `metrics_workshop.py`, `tree_depth.py`):**
   ```bash
   python walkthrough_reproduction.py
   ```
2. **Run independent Wine tree depth comparison, GridSearchCV & regression metrics:**
   ```bash
   python tree_evaluation_lab.py
   ```
3. **Run automated test suite:**
   ```bash
   python test_tree_evaluation.py
   ```

---

## Generated Files
* `tree_evaluation.png`: Side-by-side chart of Train vs. Validation Macro F1 across depths (`1, 3, 5, None`) and the held-out test confusion matrix heatmap.
* `TEST_REPORT.md`: Verification table covering normal and boundary test cases (`TC-01` to `TC-03`).
