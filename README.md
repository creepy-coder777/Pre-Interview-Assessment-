# Pre-Interview Assessment — Predicting Candidate Acceptance

## 1. Introduction

Companies increasingly use AI-powered screening tools to decide which candidates
should move forward to an interview. As pre-employment assessments become more
important, AI can make recruitment more efficient, reliable, and cost-effective
by evaluating candidates using data such as skills, aptitude, personality,
demographics, and cultural fit. AI-based assessments can also replace lengthy
questionnaires with engaging formats such as games and video interviews, helping
recruiters understand a candidate's potential while improving the candidate
experience.

The project's goal is to predict whether a candidate will be **accepted for the interview** based on simple demographic and employment data:

- `Age`
- `BusinessTravel`
- `Education`
- `MaritalStatus` 
- `OverTime` 
- `DailyRate`
- `Gender`

`EmployeeNumber` is excluded because it is an identifier, not a predictive feature.

Target column: **`accepted for the interview`** (`True` / `False`).

### Data observations

- The raw dataset has 1492 rows and 9 columns.
- There are no missing values.
- The target is imbalanced: 1335 candidates are `"False"` and 157 are `"True"`.
- `EmployeeNumber` is an identifier rather than a meaningful feature and is
  removed before modeling.
- The 80/20 stratified split produces 1193 training candidates and 299 test
  candidates.

## 2. Getting started

### Requirements
- Python 3.9+
- `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `jupyter`

Install everything with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### Files
- `logatta.csv` — the raw dataset (1492 rows, 9 columns)
- `pre-interview-assessment.ipynb` — the full notebook (this project)
- `README.md` — this file

## 3. How to run and test the project

1. Place `logatta.csv` in the same folder as the notebook.
2. Launch Jupyter:
   ```bash
   jupyter notebook pre-interview-assessment.ipynb
   ```
3. Run all cells from top to bottom (`Kernel → Restart & Run All`).
4. The notebook will:
   - Load and inspect the data
   - Encode/scale the features
   - Show exploratory visualizations
   - Train Logistic Regression, Naive Bayes, and KNN
   - Print `model.score()` accuracy for train/test
   - Print `classification_report` / `confusion_matrix` for each model
   - Predict on 3 example candidates using `model.predict()`
   - Plot a bar chart comparing the 3 models' accuracy (saved as `model_comparison.png`)

## 4. Libraries and functions used, and why

| Library / Function | Purpose |
|---|---|
| `pandas` | Loading and manipulating the tabular dataset |
| `numpy` | Numeric helpers (arrays, positions for bar chart) |
| `matplotlib` / `seaborn` | Visualizing distributions, class balance, and model comparisons |
| `sklearn.preprocessing.OrdinalEncoder` | Converts the 4 text categorical columns (`BusinessTravel`, `MaritalStatus`, `OverTime`, `Gender`) into integers, since scikit-learn models require numeric input. It is fitted on training rows only. |
| `sklearn.preprocessing.StandardScaler` | Standardizes numeric columns (`Age`, `DailyRate`) to zero mean/unit variance so no single feature dominates due to its raw scale (this matters especially for KNN and Logistic Regression, which are scale-sensitive). It is fitted on training rows only. |
| `sklearn.model_selection.train_test_split` | Splits data into train (80%) / test (20%) sets, stratified on the target so both sets keep the same class ratio |
| `sklearn.linear_model.LogisticRegression` | A linear baseline classifier; interpretable and fast |
| `sklearn.naive_bayes.GaussianNB` | A probabilistic classifier assuming features are conditionally independent given the class; very fast and a good baseline for imbalanced data |
| `sklearn.neighbors.KNeighborsClassifier` | A non-parametric, instance-based classifier that captures non-linear feature interactions |
| `model.score()` | Computes accuracy (fraction of correct predictions) for train/test sets |
| `model.predict()` | Produces class predictions, used both on the test set and on 3 hand-built example candidates |
| `sklearn.metrics.classification_report` | Reports precision, recall, and F1-score per class — critical here because the target is imbalanced |
| `sklearn.metrics.confusion_matrix` / `ConfusionMatrixDisplay` | Shows the breakdown of true/false positives/negatives for each model |


## 5. Results

### Accuracy (`model.score()`)

| Model | Train Accuracy | Test Accuracy |
|---|---|---|
| Logistic Regression | 0.9019 | 0.9130 |
| Naive Bayes | 0.8894 | 0.8896 |
| **KNN (k=5)** | 0.9765 | **0.9599** |

### Test accuracy comparison

![Model accuracy comparison](model_comparison.png)

### Classification report (test set, 299 candidates: 268 "Not Accepted", 31 "Accepted")

**Logistic Regression**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Not Accepted | 0.93 | 0.98 | 0.95 |
| Accepted | 0.65 | 0.35 | 0.46 |

Confusion matrix:
```
[[262   6]
 [ 20  11]]
```

**Naive Bayes**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Not Accepted | 1.00 | 0.88 | 0.93 |
| Accepted | 0.48 | 0.97 | 0.65 |

Confusion matrix:
```
[[236  32]
 [  1  30]]
```

**KNN (k=5)**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Not Accepted | 0.96 | 1.00 | 0.98 |
| Accepted | 0.95 | 0.65 | 0.77 |

Confusion matrix:
```
[[267   1]
 [ 11  20]]
```

### Predictions on 3 example candidates

The notebook builds 3 example candidates and predicts them with all three models
using `model.predict()`. In the current run, all three models predict "Accepted"
(`1`) for candidate 1 and "Not Accepted" (`0`) for candidates 2 and 3.

| Candidate | Logistic Regression | Naive Bayes | KNN |
|---|---|---|---|
| 1 | Accepted (`1`) | Accepted (`1`) | Accepted (`1`) |
| 2 | Not Accepted (`0`) | Not Accepted (`0`) | Not Accepted (`0`) |
| 3 | Not Accepted (`0`) | Not Accepted (`0`) | Not Accepted (`0`) |

## 6. Why KNN was chosen

All three models were evaluated with the same preprocessing (ordinal encoding +
standard scaling) and the same 80/20 stratified train/test split so the comparison
is fair.

- **Naive Bayes** has the best *recall* on the minority "Accepted" class (0.97) —
  it almost never misses a true acceptance — but at the cost of many false
  positives (32 candidates wrongly flagged as "Accepted"), giving it the lowest
  overall accuracy (0.8896) and the lowest precision on "Accepted" (0.48).
- **Logistic Regression** improves overall accuracy (0.9130) but its recall on
  "Accepted" drops to 0.35, meaning it misses most real acceptances.
- **KNN (k=5)** achieved the **highest test accuracy (0.9599)** and the highest
  precision on the "Accepted" class (0.95), with recall of 0.65 — a better balance
  between catching genuine "Accepted" candidates and
  not over-flagging "Not Accepted" ones. Its confusion matrix also shows the
  fewest false positives (1) among all three models.

**Conclusion:** Given that overall accuracy and precision on the rare class both
matter for a recruiter **KNN (k=5)** was selected as the best-performing model for this dataset,
with a **test accuracy of 95.99%**. If the priority instead were to *never miss* a
potentially accepted candidate (maximize recall) even at the cost of more manual
review, **Naive Bayes** would be the preferred alternative since it catches 30 out
of 31 true "Accepted" cases.

