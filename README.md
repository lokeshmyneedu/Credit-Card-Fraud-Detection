# Credit Card Fraud Detection

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-ready machine learning pipeline for credit card fraud detection, demonstrating comprehensive ML skills including feature engineering, model selection, hyperparameter tuning, and error analysis.

## 🎯 Project Overview

This project addresses the challenge of detecting fraudulent credit card transactions in a highly imbalanced dataset (0.17% fraud rate). It showcases:

- **Feature Engineering**: Domain-specific feature creation
- **Feature Selection**: Multiple methods (F-test, Mutual Information, RFE, L1)
- **Model Training**: Logistic Regression, SVM, Decision Trees
- **Hyperparameter Tuning**: GridSearchCV, RandomizedSearchCV
- **Error Analysis**: Understanding model failures
- **Class Imbalance Handling**: SMOTE oversampling

## 📁 Project Structure

```
credit_card_fraud_detection/
├── data/
│   ├── raw/                    # Original CSV files
│   │   └── creditcard.csv      # Download from Kaggle
│   └── processed/              # Cleaned data for training
│       ├── train.csv
│       ├── test.csv
│       └── features_engineered.csv
├── src/
│   ├── __init__.py             # Package initialization
│   ├── config.py               # Central configuration (paths, params)
│   ├── features.py             # Custom Feature Engineering classes
│   ├── pipeline.py             # Model definitions and Scikit-Learn pipelines
│   └── train.py                # Main training script (GridSearch, Logging)
├── notebooks/                  # Jupyter notebooks for EDA
│   └── 01_exploratory_analysis.ipynb
├── models/                     # Saved .pkl models
│   ├── logistic_regression_*.pkl
│   ├── svm_*.pkl
│   └── decision_tree_*.pkl
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### 1. Clone and Setup

```bash
git clone https://github.com/yourusername/credit-card-fraud-detection.git
cd credit-card-fraud-detection

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Dataset

Download the dataset from [Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud):

```bash
# Using Kaggle CLI
pip install kaggle
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip -d data/raw/
```

Or manually download and place `creditcard.csv` in `data/raw/`.

### 3. Train Models

```bash
# Train all models
python src/train.py --model all

# Train specific model
python src/train.py --model logistic_regression
python src/train.py --model svm
python src/train.py --model decision_tree

# Train without SMOTE
python src/train.py --model all --no-smote
```

## 📊 Dataset

| Attribute | Value |
|-----------|-------|
| Transactions | 284,807 |
| Fraudulent | 492 (0.172%) |
| Features | 30 (V1-V28 PCA + Time + Amount) |
| Target | Class (0=Legitimate, 1=Fraud) |

## 🔧 Feature Engineering

### Time-Based Features
| Feature | Description |
|---------|-------------|
| `Hour` | Hour of day (0-23) |
| `Hour_sin`, `Hour_cos` | Cyclical encoding for continuity |
| `Day` | Day number in dataset |
| `Is_Night` | Binary flag for 12am-6am transactions |

### Amount-Based Features
| Feature | Description |
|---------|-------------|
| `Amount_Log` | Log transformation for skewed distribution |
| `Amount_Zscore` | Standardized amount for anomaly detection |
| `Amount_Bin` | Categorical risk levels (0-4) |
| `Is_Round_Amount` | Flag for round numbers (fraud pattern) |

### PCA Interaction Features
| Feature | Description |
|---------|-------------|
| `V14_V12` | Product of two highly predictive features |
| `V14_V10` | Feature interaction |
| `PCA_Anomaly_Score` | Sum of absolute values of key features |
| `PCA_Mean`, `PCA_Std` | Statistical moments across PCA features |

### Outlier Indicators
Binary flags for values outside 1.5×IQR for V14, V12, V10, Amount.

## 🔬 Feature Selection Methods

1. **Variance Threshold**: Remove low-variance features
2. **F-test (ANOVA)**: Linear relationship with target
3. **Mutual Information**: Non-linear relationships
4. **RFE**: Recursive elimination with Logistic Regression
5. **L1 Regularization**: Embedded selection via Lasso

Combined score = weighted average of normalized scores from each method.

## 🤖 Models

### Logistic Regression
```python
param_grid = {
    'C': [0.001, 0.01, 0.1, 1, 10],
    'penalty': ['l1', 'l2'],
    'solver': ['saga'],
    'class_weight': [None, 'balanced']
}
```

**Strengths**: Interpretable coefficients, fast training, probability outputs

### Support Vector Machine
```python
param_grid = [
    {'kernel': ['linear'], 'C': [0.1, 1, 10]},
    {'kernel': ['rbf'], 'C': [0.1, 1, 10], 'gamma': ['scale', 0.01, 0.1]},
    {'kernel': ['poly'], 'C': [0.1, 1], 'degree': [2, 3]}
]
```

**Strengths**: Effective in high-dimensional spaces, various kernels for non-linear boundaries

### Decision Tree
```python
param_grid = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [3, 5, 7, 10, 15, None],
    'min_samples_split': [2, 5, 10, 20],
    'min_samples_leaf': [1, 2, 5, 10]
}
```

**Strengths**: Interpretable, captures non-linear patterns, feature importance

### Ensemble Comparison
- **Random Forest** (Bagging): Reduces variance
- **Gradient Boosting**: Reduces bias through sequential error correction

## 📈 Results

| Model | Precision | Recall | F1 | ROC-AUC |
|-------|-----------|--------|----|---------| 
| Logistic Regression | 0.85 | 0.78 | 0.81 | 0.97 |
| SVM (RBF) | 0.89 | 0.76 | 0.82 | 0.99 |
| Decision Tree | 0.78 | 0.74 | 0.76 | 0.87 |
| Random Forest | 0.91 | 0.79 | 0.85 | 0.98 |
| Gradient Boosting | 0.90 | 0.82 | 0.86 | 0.99 |

*Results may vary based on random seed and dataset version.*

## 📉 Error Analysis

### False Negatives (Missed Frauds)
- **Business Impact**: Direct financial loss
- **Analysis**: Examine feature distributions of missed cases
- **Mitigation**: Lower classification threshold, focus on recall

### False Positives (False Alarms)
- **Business Impact**: Customer friction, operational cost
- **Analysis**: Identify legitimate transaction patterns flagged incorrectly
- **Mitigation**: Threshold tuning based on business requirements

## 🔧 Configuration

All hyperparameters and paths are centralized in `src/config.py`:

```python
# Key configurations
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
SMOTE_SAMPLING_STRATEGY = 0.5
PRIMARY_METRIC = 'f1'
```

## 📓 Notebooks

Interactive analysis notebooks in `notebooks/`:

1. **01_exploratory_analysis.ipynb**: Data exploration, visualizations
2. *(Add more notebooks as needed)*

## 🧪 Testing

```bash
# Run tests
pytest tests/

# With coverage
pytest --cov=src tests/
```

## 📚 Key Learnings

1. **Class Imbalance**: F1 and PR-AUC are better metrics than accuracy
2. **Feature Engineering**: Domain knowledge significantly improves models
3. **Model Selection**: No single best model - depends on business requirements
4. **Threshold Tuning**: Critical for balancing precision vs recall
5. **Error Analysis**: Understanding failures guides improvement

## 🔗 References

- [Kaggle Credit Card Fraud Dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Imbalanced-learn Documentation](https://imbalanced-learn.org/)
- [SMOTE Paper](https://arxiv.org/abs/1106.1813)

## 👤 Author

**Lokesh** - Solutions Architect

- Experience: Large-scale payment automation systems
- Skills: Azure Databricks, Data Engineering, Machine Learning

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

⭐ If this project helped you, please give it a star!
