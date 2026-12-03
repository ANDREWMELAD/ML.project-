# Telco Customer Churn — Machine Learning Capstone

## Project Overview

This project analyzes the Telco Customer Churn dataset and applies machine learning to three tasks:

1. **Regression:** predict `MonthlyCharges` using Linear Regression.
2. **Classification:** predict whether a customer will churn (`Churn`) using Logistic Regression.
3. **Clustering:** discover customer segments using K-Means without using the churn label.

The notebook includes data inspection, cleaning, exploratory data analysis (EDA), preprocessing, model training, evaluation, and visualizations.

## Dataset

The project uses the **Telco Customer Churn** dataset.

The notebook expects a CSV file containing customer information, including columns such as:

- `customerID`
- `tenure`
- `MonthlyCharges`
- `TotalCharges`
- `Churn`

**Dataset note:** The notebook's current loading cell reads:

`/content/WA_Fn-UseC_-Telco-Customer-Churn (1).csv`

Make sure the CSV is uploaded to the Colab runtime at that path, or update the `pd.read_csv()` path to match the location and filename of your dataset. The dataset is not included in this repository unless you add it yourself.

## Project Workflow

1. Load the dataset.
2. Inspect dimensions, data types, missing values, duplicates, and descriptive statistics.
3. Clean the data:
   - Convert `TotalCharges` to numeric.
   - Convert `Churn` to a binary target (`0 = No`, `1 = Yes`) when needed.
   - Remove duplicate rows.
   - Keep `customerID` for identification only, not as a model feature.
4. Perform EDA:
   - Churn distribution.
   - Numerical feature distributions and outlier inspection.
   - Churn patterns across customer characteristics.
   - Tenure and charges analysis.
   - Correlation analysis.
5. Preprocess numerical and categorical features.
6. Train and evaluate the regression, classification, and clustering models.
7. Compare the results using task-appropriate metrics.

## Machine Learning Models

### 1. Linear Regression — Regression

- **Target:** `MonthlyCharges`
- **Excluded from predictors:** `MonthlyCharges`, `customerID`, `Churn`, and `TotalCharges`
- **Evaluation metrics:** MAE, MSE, RMSE, and R²

### 2. Logistic Regression — Classification

- **Target:** `Churn` (`0 = Stayed`, `1 = Churned`)
- Uses a stratified train/test split.
- Uses `class_weight="balanced"` to account for class imbalance.
- **Evaluation metrics:** Accuracy, Precision, Recall, F1-score, and Confusion Matrix.

Recall is particularly useful in churn prediction because it measures how many actual churn cases the model identifies.

### 3. K-Means — Clustering

- Groups customers without using the `Churn` target.
- Uses the Elbow Method to suggest the number of clusters (`K`).
- Evaluates clustering with the Silhouette Score and Inertia.
- Visualizes clusters using `tenure` and `MonthlyCharges` when both are available.

## Preprocessing

The notebook builds preprocessing pipelines using scikit-learn:

- Numerical features: median imputation and `StandardScaler`.
- Categorical features: most-frequent imputation and `OneHotEncoder`.
- For supervised models, preprocessing is fitted on the training data through a pipeline to help prevent data leakage.

## Technologies and Libraries

- Python
- NumPy
- pandas
- Matplotlib
- Seaborn
- scikit-learn
- Jupyter Notebook / Google Colab

## How to Run

### Option 1: Google Colab

1. Upload `Telco_Churn_ML_Capstone_same_load.ipynb` to Google Colab.
2. Upload the Telco Customer Churn CSV dataset to the Colab runtime.
3. Check that the CSV filename and path match the `pd.read_csv()` line in the notebook.
4. Run the notebook cells from top to bottom.

### Option 2: Run Locally

1. Clone or download this repository.
2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Place the dataset CSV in the project folder.
4. Update the CSV path in the notebook if necessary.
5. Open the notebook with Jupyter and run all cells.

## Repository Structure

```text
Telco-Customer-Churn/
├── Telco_Churn_ML_Capstone_same_load.ipynb
├── README.md
├── requirements.txt
└── WA_Fn-UseC_-Telco-Customer-Churn.csv   # optional; add the dataset if permitted
```

## Results

The notebook displays the evaluation metrics and plots after execution. Results are intentionally not hard-coded in this README because they depend on the dataset version and the actual notebook run.

Regression, classification, and clustering metrics measure different aspects of model performance and should not be compared directly.

## Future Improvements

- Tune Logistic Regression hyperparameters and decision threshold.
- Compare classification performance using Precision, Recall, and F1-score, not Accuracy alone.
- Experiment with additional regression models and compare them using MAE, RMSE, and R².
- Investigate feature engineering and feature selection.
- Compare different values of `K` and inspect cluster profiles.

## Project Purpose

This project was developed for educational purposes as a Machine Learning capstone project.
