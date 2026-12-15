# Machine Failure Analyser: Comparing Classification Model Predictions

An investigation into which machine learning models best predict manufacturing machine failure from process and sensor data.

## Overview

Six models are trained on the same prepared dataset and compared on ROC AUC, accuracy, precision, recall and F1. Recall is the main metric used to rank the models, because a missed failure is usually costlier than a false alarm.

In this use case, it is very important to prioritise failure incidents over false alarm because the former is usually more costly. Therefore, recall is the best metric to be used for measuring performance.

The definition of recall is:

$$
\text{Recall (TPR)} = \frac{\text{correctly classified actual positives}}{\text{all actual positives}} = \frac{TP}{TP + FN}
$$

In simpler terms, recall cares about reducing False Negatives (FN). In this use case, it says: "When a machine has failed (or going to fail), you want the model to find them and not miss them".


## Data

This project uses an extended version of the machine failure dataset from Kaggle.

The original dataset is not included in this repository. Please login to Kaggle and download it from:

https://www.kaggle.com/datasets/dineshmanikanta/machine-failure-predictions/?select=machine+failure.csv

All rights and licensing remain with the original publisher.

- **Source:** machine failure 2.csv
- **Size:** 136,429 records, with no missing values
- **Features:** product type (L/M/H), air temperature, process temperature, rotational speed, torque, tool wear, and five failure-mode flags (TWF, HDF, PWF, OSF, RNF)
- **Target:** `Machine failure` (1 = failed). Only 2,148 records (about 1.6%) are failures, so the classes are heavily imbalanced.

## Approach

1. **Exploratory analysis:** feature distributions by outcome, class balance, categorical counts, pairplots and a correlation heatmap.
2. **Handling imbalance:** the majority class is randomly downsampled to match the 2,148 failures, giving a balanced dataset of 4,296 records.
3. **Pre-processing:** one-hot encoding of product type, then min-max scaling followed by a power transform to reduce skew (notably in rotational speed).
4. **Split:** 67% train / 33% test (about 1,418 test records), `random_state=42`.
5. **Models compared:**
   - Logistic Regression
   - Random Forest (100 trees, balanced class weights)
   - XGBoost (1,000 trees)
   - Tuned XGBoost (grid search, 3-fold cross-validation on ROC AUC over 150 combinations; best: learning rate 0.01, max depth 5, 500 trees)
   - Feed-forward neural network (64-32-16-8-1, Adam, early stopping)
   - Bagging of 5 decision trees

## Results

Model's performance sorted by recall:

| Model                | ROC AUC | Accuracy | Precision | Recall | F1    |
|----------------------|---------|----------|-----------|--------|-------|
| Random Forest        | 0.967   | 0.919    | 0.935     | 0.892  | 0.913 |
| XGBoost              | 0.957   | 0.894    | 0.886     | 0.892  | 0.889 |
| Bagging/DecisionTree | 0.942   | 0.903    | 0.908     | 0.887  | 0.897 |
| Feed-forward NN      | 0.913   | 0.914    | 0.936     | 0.881  | 0.907 |
| Tuned XGBoost        | 0.967   | 0.917    | 0.949     | 0.873  | 0.910 |
| Logistic Regressor   | 0.946   | 0.915    | 0.988     | 0.834  | 0.904 |

Based on the above result, the best model for the use case of detecting machine failure is **Random Forest**.

Best performing model by metric:

| ROC AUC   | Accuracy      | Precision          | Recall        | F1            |
|-----------|---------------|--------------------|---------------|---------------|
| Tuned XGB | Random Forest | Logistic Regressor | Random Forest | Random Forest |

If it is very important NOT to have false alarm, then, Logistic Regressor would be the best model.

The definition of precision is:

$$
\text{Precision} = \frac{\text{correctly classified actual positives}}{\text{everything classified as positives}} = \frac{TP}{TP + FP}
$$

In simpler terms, precision cares about reducing False Positives (FP). In this use case, it says: "When the model says a machine is failing, you want it to really be true".


**Key findings**
- Random Forest and XGBoost tie for the highest recall (0.892); Random Forest also has a strong ROC AUC, and tuned XGBoost has the highest at very small scale (0.9674).
- Logistic Regression has the highest precision (0.988) but the lowest recall, so it misses the most failures.
- The neural network's results vary slightly between runs which is expected with GPU training and early stopping. The tree-based models and Logistic Regression are fixed by random_state, so they stayed the same.
- Differences between the top models are small, and on a test set of about 1,400 records they may be within noise.

![Model Performance Compared on recall](images/model_perf_by_recall.jpg)

![Best Performing Model: Random Forest - Confusion Matrix](images/best_model_confusion_matrix_rf.jpg)


## Getting started

```bash
git clone [repo URL]
cd [repo name]
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook machine_failure_models_v2.ipynb
```

The notebook expects `machine failure 2.csv` in the same folder; Running it also writes `perf.csv` (model comparison) and `xgb.pkl` (tuned XGBoost model).

**Main libraries:** scikit-learn, XGBoost, TensorFlow/Keras, Pandas, NumPy, Matplotlib, Seaborn, Plotly.

## Limitations

- The five failure-mode flags (TWF, HDF, PWF, OSF, RNF) are used as features. They describe how a machine failed, so they would not be known in advance in a real deployment, and they likely make the scores optimistic.
- The test set is balanced, so accuracy and precision do not reflect the real failure rate of about 1.6%; precision would be lower on realistic data.
- Models are compared on a single train/test split, and the neural network's early stopping monitors the test split.
- Scaling is fitted on the full dataset before the split.

## Possible next steps

- Retrain without the failure-mode flags to see how well failures are predicted from sensor data alone.
- Evaluate on an untouched, realistically imbalanced test set, using class weights or threshold tuning instead of downsampling.
- Use cross-validation for all models, and compare precision-recall curves.

## Licence

© 2026 Swee Hing Lee (All rights reserved)

This repository is publicly viewable for portfolio and evaluation purposes only; it is not open source.

