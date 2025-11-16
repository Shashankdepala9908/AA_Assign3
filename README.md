# GBM Week 3 — Disease Diagnosis (V2)


## Overview
This project trains a Gradient Boosting model to predict breast cancer diagnosis. The code is designed for VS Code and GitHub (no notebooks). It uses `sklearn.datasets.load_breast_cancer()` by default, with an option to load a Kaggle CSV if you download it into `data/raw/`.


### Files
- `src/main.py` — entry point: runs EDA, preprocessing, trains GBM, evaluates, and saves figures.
- `src/preprocessing.py` — Pipeline and ColumnTransformer setup.
- `src/model_gbm.py` — model training and CV utilities.
- `src/evaluate.py` — metrics, plots (confusion matrix, ROC), feature importance.
- `src/utils.py` — helper functions (save/load, set seed).


### How to run
1. Create & activate virtual env (VS Code): `python -m venv .venv` and activate.
2. Install: `pip install -r requirements.txt`.
3. (Optional) place `breast_cancer.csv` from Kaggle into `data/raw/`.
4. Run: `python src/main.py --data external` to use external CSV, or `python src/main.py` to use sklearn dataset.


### Decisions & notes
- Train/test split: 80/20 stratified with `random_state=42`.
- Preprocessing: no scaling (tree-based). Uses `StandardScaler` only in an experiment branch and commented with explanation.
- Model: `GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=42, n_iter_no_change=10, validation_fraction=0.1)` — chosen to tradeoff bias/variance and enable early stopping.
- Evaluation: hold-out metrics + 5-fold stratified CV.
- Responsible modeling: sensitive attributes avoided; explain feature importances in plain language.


### References
- scikit-learn GradientBoostingClassifier documentation. (APA style in slides.)