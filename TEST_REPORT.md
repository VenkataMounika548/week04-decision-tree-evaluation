# Test Report — Week 04 Decision Tree Evaluation & Metrics

| Case ID | Scenario / Input | Expected Behavior | Actual Behavior | Result |
| :--- | :--- | :--- | :--- | :--- |
| **TC-01** | Built-in `wine` stratified 80/20 split (`142 dev / 36 test`), `GridSearchCV` over `max_depth=[1,3,5]` and `min_samples_leaf=[1,2,4]` | Confusion matrix total equals `36`; held-out Macro F1 >= `0.85` | Selected `max_depth=3, min_samples_leaf=2` (CV Macro F1 `0.9331`). CM total = `36`, test Macro F1 = `1.0000` | **PASS** |
| **TC-02** | Small numeric regression check: `actual=[10,20,30,40]`, `pred=[12,18,35,37]` | Exact match with manual calculation: MAE=`3.0`, MSE=`10.5`, RMSE=`3.2404`, R2=`0.9160` | MAE=`3.0000`, MSE=`10.5000`, RMSE=`3.2404`, R2=`0.9160` | **PASS** |
| **TC-03** | Boundary: zero positive predictions (`actual=[0,0,1,1]`, `pred=[0,0,0,0]`) | `zero_division=0` prevents `ZeroDivisionError` / warning and returns `0.0` | `precision=0.0`, `recall=0.0` | **PASS** |
