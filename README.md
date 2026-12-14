# Loan Default Prediction Using K-Nearest Neighbors

## Project Overview
This individual project focused on evaluating K-Nearest Neighbors (KNN) models to predict whether a bank customer would default on a loan. The objective was to compare different model configurations, evaluate classification performance, and understand the financial implications of incorrect predictions.

**Course:** Data Mining and Predictive Analytics

## Tools and Skills

**Tools:** Python, Google Colab, Pandas, Scikit-learn, Matplotlib

**Skills:**
- Exploratory data analysis
- Data preprocessing and feature scaling
- Supervised machine learning
- Hyperparameter tuning
- Model comparison and selection
- Confusion matrix interpretation
- Financial risk analysis

## Dataset Overview

The project used a synthetic dataset containing 600 bank customer observations.

| Feature | Description |
|---|---|
| CreditScore | Customer's credit score |
| AnnualIncome | Customer's annual income |
| DebtToIncomeRatio | Customer's debt-to-income ratio |
| AccountAgeYears | Length of account history in years |
| CreditInquiries | Number of credit inquiries |
| Default | Target variable indicating loan default |

### Target Variable Distribution

| Class | Observations | Percentage |
|---|---:|---:|
| No Default (0) | 410 | 68.33% |
| Default (1) | 190 | 31.67% |
| Total | 600 | 100% |

The dataset was moderately imbalanced, with more non-defaulting customers than defaulting customers. This could cause the model to favor predictions of the majority class.

## Methodology

### 1. Exploratory Data Analysis

Examined the distribution of the target variable and predictor features to identify class imbalance and differences in feature scales.

Annual income ranged from approximately $20,000 to $300,000, while features such as credit inquiries ranged from 0 to 9. Since KNN is a distance-based algorithm, feature scaling was necessary to prevent larger numerical values from dominating distance calculations.

### 2. Data Preprocessing

- Separated predictor features from the target variable.
- Divided the dataset into 70% training and 30% testing data.
- Applied StandardScaler to standardize predictor features.
- Fitted the scaler on training data only to prevent data leakage.

### 3. Model Comparison

Compared ten initial KNN configurations using different values of K and two distance metrics: Minkowski and Manhattan.

Training and testing accuracy were examined to understand how different configurations affected model performance.

![Model Comparison](results/model_comparison.png)

### 4. Hyperparameter Tuning

Further examined different K values to identify a model configuration with stronger testing performance.

#### Minkowski Distance

![Minkowski K Tuning](results/minkowski_k_tuning.png)

#### Manhattan Distance

![Manhattan K Tuning](results/manhattan_k_tuning.png)

The selected model used K = 29 with the Minkowski distance metric.

## Model Evaluation

### Selected Model Performance

| Metric | Result |
|---|---:|
| K Value | 29 |
| Distance Metric | Minkowski |
| Training Accuracy | 73.33% |
| Testing Accuracy | 70.00% |
| Train-Test Accuracy Gap | 3.33 percentage points |

The relatively small difference between training and testing accuracy suggests that the model did not perform substantially worse on the test data. However, accuracy alone does not provide a complete understanding of classification performance.

### Training Confusion Matrix

![Training Confusion Matrix](results/training_confusion_matrix.png)

### Testing Confusion Matrix

![Testing Confusion Matrix](results/test_confusion_matrix.png)

| Classification Outcome | Count |
|---|---:|
| True Negatives | 104 |
| True Positives | 22 |
| False Positives | 13 |
| False Negatives | 41 |
| Total | 180 |

## Key Findings

- The selected KNN model achieved 70% testing accuracy, correctly classifying 126 out of 180 observations.
- False negatives were the most common classification error, accounting for 41 incorrect predictions.
- The model correctly identified approximately 34.9% of actual loan defaults.
- Despite relatively consistent training and testing accuracy, the model struggled to identify customers who actually defaulted.

## Business Implications

In the context of loan default prediction, false negatives can be particularly costly because a bank may classify a high-risk customer as low-risk and approve a loan that is not repaid.

False positives can also affect the business by incorrectly identifying reliable customers as high-risk, potentially resulting in lost lending opportunities.

The results demonstrate why accuracy alone is insufficient when evaluating predictive models for financial risk.

## Limitations and Future Improvements

- The dataset is synthetic and may not reflect real-world lending conditions.
- Class imbalance may have contributed to the model's difficulty identifying defaults.
- The test data was used during model selection, so an independent evaluation would be needed to confirm performance.
- Future analysis could explore cross-validation, class balancing techniques, and alternative classification algorithms.
- Recall, precision, and the financial cost of classification errors could be considered alongside accuracy when selecting a model.

## Project Files

| File | Description |
|---|---|
| [Python Notebook](loan_default_knn.ipynb) | Executed notebook containing data exploration, preprocessing, modeling, and evaluation |
| [Results](results/) | Model comparison, hyperparameter tuning, and confusion matrix visualizations |
