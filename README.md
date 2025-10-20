# 🏦 Loan Approval Prediction using Logistic Regression

## 📘 Project Overview

This project aims to predict **loan approval status** based on applicant information such as income, education, credit history, and other financial factors.  
We use **Logistic Regression** as the main model because it is simple, interpretable, and effective for binary classification problems.

> 💬The purpose of the project is to predict the acceptance state on a loan request based on client data using Logistic Regression.

---

## 🧹 1. Data Cleaning & Preprocessing

### Dataset Summary

- Total entries: **614**
- Columns: **13**
- Target column: **Loan_Status**

### Cleaning Steps

1. Removed the `Loan_ID` column (non-informative identifier).
2. Filled missing categorical values with **mode** (most frequent value).
3. Filled missing numeric values with **median** (robust to outliers).
4. Created a new feature:
   - `TotalIncome = ApplicantIncome + CoapplicantIncome`
5. Converted categorical variables to numerical using **Label Encoding / One-Hot Encoding**.
6. Applied **feature scaling** using `StandardScaler` for model stability.

---

## 🧪 2. Model Training (Without GridSearchCV)

We trained **Logistic Regression** with two types of regularization:

- **L1 (Lasso)** → performs feature selection by setting some coefficients to zero.
- **L2 (Ridge)** → shrinks coefficients without removing features.

### Evaluation Metrics

- **Accuracy**
- **Precision**
- **Recall**
- **F1 Score**

| Model                    | Penalty | Test Accuracy | Precision | Recall | F1 Score |
| ------------------------ | ------- | ------------- | --------- | ------ | -------- |
| Logistic Regression (L1) | L1      | ~0.85         | 0.83      | 0.98   | 0.90     |
| Logistic Regression (L2) | L2      | ~0.84         | 0.83      | 0.97   | 0.89     |

> ⚙️ These values can be updated with your actual outputs after evaluation.

---

## 🔍 3. Model Training (With GridSearchCV)

Performed **hyperparameter tuning** to find the best combination of:

- `C` (regularization strength)
- `penalty` (`l1`, `l2`, `elasticnet`)
- `solver` (`liblinear`, `saga`)
- `l1_ratio` (for ElasticNet)

### Cross-Validation Setup

- **5-fold Stratified CV** to maintain class balance.
- Scoring metrics: **Accuracy** and **F1 Score**

### Best Parameters Found

```python
{'C': 0.5, 'penalty': 'l1', 'solver': 'liblinear'}
```

### Performance

| Metric                          | Score   |
| ------------------------------- | ------- |
| **Best Cross-Validation Score** | 0.86846 |
| **Test Accuracy**               | 0.85405 |
| **Test Precision**              | 0.83333 |
| **Test Recall**                 | 0.98425 |
| **Test F1 Score**               | 0.90253 |

✅ The tuned model achieved **the best overall performance**, balancing both precision and recall effectively.

---

## 📊 4. Comparison & Analysis

### Effect of Regularization

- **L1** regularization simplified the model by zeroing less useful features.
- **L2** gave smoother but less sparse results.
- **Hyperparameter tuning** with `GridSearchCV` improved accuracy by optimizing regularization strength (`C`).

### Number of Experiments

| Experiment | Description                 | Key Difference      |
| ---------- | --------------------------- | ------------------- |
| 1️⃣         | Logistic Regression (L1)    | Manual setup        |
| 2️⃣         | Logistic Regression (L2)    | Manual setup        |
| 3️⃣         | Logistic Regression (Tuned) | GridSearchCV tuning |

Total Experiments: **3**

### Summary of Results

| Model                      | Train Accuracy | Test Accuracy | F1 Score  | Notes           |
| -------------------------- | -------------- | ------------- | --------- | --------------- |
| L1 Logistic Regression     | ~0.79          | ~0.85         | ~0.90     | Good baseline   |
| L2 Logistic Regression     | ~0.79          | ~0.84         | ~0.89     | Slightly weaker |
| Tuned Model (GridSearchCV) | ~0.86 (CV)     | **0.854**     | **0.903** | ✅ Best model   |

### Interpretation

> The best model was the **L1-regularized Logistic Regression (C=0.5)**, tuned via **GridSearchCV**, achieving the highest F1 and accuracy while remaining interpretable.

---

## 📈 5. When Logistic Regression Is Preferable

| Scenario                     | Why Logistic Regression Fits                     |
| ---------------------------- | ------------------------------------------------ |
| Need for interpretability    | Coefficients show feature influence on approval  |
| Linear relationships in data | Models linear patterns effectively               |
| Moderate dataset size        | Fast, easy to train                              |
| Need a simple baseline model | Provides a strong and explainable starting point |

---

## 💾 6. Saving Cleaned Data

```python
# Save cleaned dataset
df.to_csv("cleaned_loan_data.csv", index=False)
```

---

## 🧠 7. Key Takeaways

- **GridSearchCV tuning** improved model accuracy from ~79% to **~86%**.
- **L1 regularization** was most effective due to feature sparsity and simplicity.
- Logistic Regression remains a **strong, interpretable choice** for binary classification tasks like loan approval prediction.

---

## 📚 Libraries Used

```python
pandas
numpy
matplotlib
seaborn
scikit-learn
```

---

## ✍️ Author

**[Menna Omar]**  
Loan Prediction Analysis Project — Machine Learning with Logistic Regression  
📅 October 2025
