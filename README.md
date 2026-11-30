# Predictive Maintenance Classifier

Predicts whether an industrial machine is about to fail from its sensor readings, using the UCI AI4I 2020 Predictive Maintenance dataset. Final project for Machine Learning and Robotics.

![Results](images/results.png)

## Problem

Unplanned machine failures stop production lines and are expensive to fix. If a model can flag machines that are likely to fail, maintenance can be scheduled before the breakdown. The hard part is that failures are rare: only 3.4% of the machines in this dataset fail, so a model that always says "no failure" is 96.6% accurate and completely useless. Because a missed failure costs more than an extra inspection, models are judged mainly by **recall** (the share of real failures caught), with precision and PR-AUC as secondary scores.

## Dataset

[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (Matzka, 2020), UCI Machine Learning Repository. Saved in `data/ai4i2020.csv`.

- 10,000 rows, no missing values
- Features: product `Type` (L/M/H), air temperature, process temperature, rotational speed, torque, tool wear
- Target: `Machine failure` (339 failures, 3.4%)
- Dropped: `UDI` and `Product ID` (identifiers) and `TWF, HDF, PWF, OSF, RNF` (failure-mode labels, only known after a failure, so using them would be data leakage)

## Approach

1. **EDA** (`notebooks/01_eda.ipynb`): class balance, feature distributions, failure rate by Type, correlations.
2. **Preprocessing**: drop IDs and leakage columns, one-hot encode `Type`, stratified 80/20 train/test split (`random_state=42`).
3. **Models** (`notebooks/02_models.ipynb`), all with `class_weight="balanced"`:
   - Logistic regression (with `StandardScaler`) as the baseline
   - Random forest, 200 trees, default settings
   - Random forest tuned with 5-fold cross-validation on the training set over `min_samples_leaf`, scored by F2 (weights recall twice as much as precision). Best: `min_samples_leaf=3`.
4. **Evaluation** on the held-out test set (2,000 machines, 68 failures): recall, precision, F1, PR-AUC, confusion matrices, feature importances.

## Results

| Model | Recall | Precision | F1 | PR-AUC | Failures caught | False alarms |
|---|---|---|---|---|---|---|
| Logistic regression | 0.824 | 0.142 | 0.242 | 0.382 | 56 / 68 | 338 |
| Random forest (default) | 0.647 | 0.721 | 0.682 | 0.757 | 44 / 68 | 17 |
| **Random forest (tuned)** | **0.809** | **0.505** | **0.621** | **0.725** | **55 / 68** | **54** |

- **The tuned random forest is the best overall.** It catches 81% of failures, about the same as logistic regression, with roughly 6x fewer false alarms.
- **Logistic regression** catches failures but floods the floor with false alarms, because the failure patterns are not linear (failures happen at both very high and very low torque and speed).
- **Class weights alone weren't enough for the random forest.** Fully grown trees memorize the training failures, so the default forest stayed cautious and missed a third of failures. Requiring at least 3 samples per leaf let the class weights take effect.
- **Most important features:** torque (0.31), rotational speed (0.30) and tool wear (0.21). Product Type barely matters once the sensor readings are known.

## How to run locally

    git clone https://github.com/alexlee123-cloud/predictive-maintenance-classifier.git
    cd predictive-maintenance-classifier
    pip install -r requirements.txt
    jupyter notebook

Then open `notebooks/01_eda.ipynb` and `notebooks/02_models.ipynb` and choose Run All. The notebooks find the data whether Jupyter is started from the repo root or from `notebooks/`. The results chart is saved to `images/results.png`.

## Limitations and future work

- The dataset is synthetic (modeled on a real milling process), so real factory data would be noisier.
- The decision threshold is the default 0.5; moving it would trade recall against false alarms.
- Next steps: gradient boosting, SHAP values to explain single predictions, and a small Streamlit demo app.

## Reference

Matzka, S. (2020). Explainable Artificial Intelligence for Predictive Maintenance Applications. *2020 Third International Conference on Artificial Intelligence for Industries (AI4I)*, 69-74.
