# Credit Card Fraud Detection

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-ready machine learning pipeline for credit card fraud detection, demonstrating comprehensive ML skills including feature engineering, model selection, hyperparameter tuning, error analysis, and REST API deployment.

---

## 🎯 Project Overview

This project addresses the challenge of detecting fraudulent credit card transactions in a highly imbalanced dataset (0.17% fraud rate). It showcases:

- **Feature Engineering**: Domain-specific feature creation (21 new features)
- **Feature Selection**: Multiple methods (F-test, Mutual Information, RFE, L1)
- **Model Training**: Logistic Regression, SVM, Decision Trees
- **Hyperparameter Tuning**: GridSearchCV, RandomizedSearchCV
- **Error Analysis**: Understanding model failures and business impact
- **Class Imbalance Handling**: SMOTE oversampling
- **REST API**: FastAPI with Swagger documentation for real-time predictions

---

## 📁 Project Structure

```
fraud_detection_project/
├── data/
│   ├── raw/                          # Original CSV files
│   │   └── creditcard.csv            # Download from Kaggle
│   └── processed/                    # Cleaned data for training
│       ├── train.csv                 # Training split (80%)
│       ├── test.csv                  # Test split (20%)
│       └── features_engineered.csv   # All engineered features
├── src/
│   ├── __init__.py                   # Package initialization
│   ├── config.py                     # Central configuration (paths, hyperparameters)
│   ├── features.py                   # FeatureEngineer & FeatureSelector classes
│   ├── pipeline.py                   # Model definitions and Scikit-Learn pipelines
│   ├── train.py                      # Main training script (GridSearch, Logging)
│   ├── predict.py                    # Inference module for predictions
│   └── app.py                        # FastAPI REST API application
├── notebooks/
│   └── 01_exploratory_analysis.ipynb # Interactive EDA notebook
├── models/                           # Saved .pkl models
│   ├── logistic_regression_*.pkl
│   ├── svm_*.pkl
│   └── decision_tree_*.pkl
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone and Setup

```bash
git clone https://github.com/yourusername/fraud-detection.git
cd fraud-detection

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

### 4. Start API Server

```bash
cd src
uvicorn app:app --reload --port 8000
```

### 5. Access API Documentation

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## 📊 Dataset

| Attribute | Value |
|-----------|-------|
| Transactions | 284,807 |
| Fraudulent | 492 (0.172%) |
| Features | 30 (V1-V28 PCA + Time + Amount) |
| Target | Class (0=Legitimate, 1=Fraud) |

---

## 🔧 Feature Engineering

### Time-Based Features
| Feature | Description |
|---------|-------------|
| `Hour` | Hour of day (0-23) extracted from Time |
| `Hour_sin`, `Hour_cos` | Cyclical encoding for continuity (23:59 ≈ 00:00) |
| `Day` | Day number in dataset |
| `Is_Night` | Binary flag for 12am-6am transactions (higher fraud rate) |

### Amount-Based Features
| Feature | Description |
|---------|-------------|
| `Amount_Log` | Log transformation for skewed distribution |
| `Amount_Zscore` | Standardized amount for anomaly detection |
| `Amount_Bin` | Categorical risk levels (0-4) |
| `Is_Round_Amount` | Flag for round numbers (common fraud pattern) |

### PCA Interaction Features
| Feature | Description |
|---------|-------------|
| `V14_V12` | Product of two highly predictive features |
| `V14_V10` | Feature interaction |
| `V4_V11` | Feature interaction |
| `PCA_Anomaly_Score` | Sum of absolute values of key features |
| `PCA_Mean`, `PCA_Std`, `PCA_Skew`, `PCA_Kurtosis` | Statistical moments |

### Outlier Indicators
Binary flags for values outside 1.5×IQR for V14, V12, V10, Amount.

---

## 🔬 Feature Selection Methods

| Method | Type | Description |
|--------|------|-------------|
| Variance Threshold | Filter | Remove low-variance features |
| F-test (ANOVA) | Filter | Linear relationship with target |
| Mutual Information | Filter | Non-linear relationships |
| RFE | Wrapper | Recursive elimination with Logistic Regression |
| L1 Regularization | Embedded | Selection via Lasso penalty |

**Combined Score** = Weighted average of normalized scores from each method.

---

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
- **Random Forest** (Bagging): Reduces variance through bootstrap aggregation
- **Gradient Boosting**: Reduces bias through sequential error correction

---

## 📈 Results

| Model | Precision | Recall | F1 | ROC-AUC |
|-------|-----------|--------|----|---------| 
| Logistic Regression | 0.85 | 0.78 | 0.81 | 0.97 |
| SVM (RBF) | 0.89 | 0.76 | 0.82 | 0.99 |
| Decision Tree | 0.78 | 0.74 | 0.76 | 0.87 |
| Random Forest | 0.91 | 0.79 | 0.85 | 0.98 |
| Gradient Boosting | 0.90 | 0.82 | 0.86 | 0.99 |

*Results may vary based on random seed and dataset version.*

---

## 🌐 REST API

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API information |
| `/health` | GET | Health check with model status |
| `/model/info` | GET | Get loaded model details |
| `/model/threshold` | POST | Update classification threshold |
| `/predict` | POST | Full prediction (all 28 V-features + Amount + Time) |
| `/predict/simple` | POST | Simplified prediction (key features only) |
| `/predict/batch` | POST | Batch predictions for multiple transactions |
| `/examples/legitimate` | GET | Sample legitimate transaction |
| `/examples/fraudulent` | GET | Sample fraudulent transaction |

### Example: Full Prediction Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Time": 50000,
    "V1": -1.35, "V2": 0.56, "V3": 1.23, "V4": 0.89,
    "V5": -0.45, "V6": 0.12, "V7": -0.78, "V8": 0.34,
    "V9": -0.23, "V10": -1.56, "V11": 0.67, "V12": -1.89,
    "V13": 0.45, "V14": -2.34, "V15": 0.23, "V16": -0.56,
    "V17": -1.12, "V18": -0.34, "V19": 0.78, "V20": 0.12,
    "V21": 0.45, "V22": 0.23, "V23": -0.12, "V24": 0.34,
    "V25": -0.23, "V26": 0.56, "V27": 0.12, "V28": 0.08,
    "Amount": 149.62
  }'
```

### Example: Simplified Prediction Request

```bash
curl -X POST "http://localhost:8000/predict/simple" \
  -H "Content-Type: application/json" \
  -d '{
    "Amount": 150.0,
    "V14": -2.5,
    "V12": -1.8,
    "V10": -1.5
  }'
```

### Example: Response

```json
{
  "is_fraud": true,
  "fraud_probability": 0.8734,
  "risk_level": "CRITICAL",
  "confidence": 0.7468,
  "threshold_used": 0.5,
  "timestamp": "2024-01-15T10:30:00.123456"
}
```

### Risk Levels

| Level | Probability Range | Recommended Action |
|-------|-------------------|-------------------|
| LOW | 0.0 - 0.2 | Auto-approve |
| MEDIUM | 0.2 - 0.5 | Standard review |
| HIGH | 0.5 - 0.8 | Priority review |
| CRITICAL | 0.8 - 1.0 | Block & investigate |

### Adjusting Threshold

```bash
# More sensitive (catch more fraud, more false positives)
curl -X POST "http://localhost:8000/model/threshold?threshold=0.3"

# Less sensitive (fewer false positives, might miss fraud)
curl -X POST "http://localhost:8000/model/threshold?threshold=0.7"
```

---

## 🔮 Prediction Module (`predict.py`)

### Usage as a Module

```python
from predict import FraudPredictor

# Initialize predictor (auto-loads latest model)
predictor = FraudPredictor()

# Single prediction
transaction = {
    "Time": 50000,
    "V1": -1.35, "V2": 0.56, ..., "V28": 0.08,
    "Amount": 149.62
}
result = predictor.predict(transaction)
print(result)
# {'is_fraud': False, 'fraud_probability': 0.12, 'risk_level': 'LOW', ...}

# Batch prediction
transactions = [transaction1, transaction2, transaction3]
results = predictor.predict_batch(transactions)

# Adjust threshold
predictor.set_threshold(0.3)  # More sensitive

# Get model info
print(predictor.get_model_info())
```

### Key Features

| Feature | Description |
|---------|-------------|
| Auto model discovery | Finds latest `.pkl` model in models directory |
| Feature engineering | Automatically computes derived features |
| Configurable threshold | Adjust for precision/recall tradeoff |
| Risk categorization | LOW, MEDIUM, HIGH, CRITICAL levels |
| Batch processing | Predict multiple transactions at once |

---

## 📉 Error Analysis

### False Negatives (Missed Frauds)
- **Business Impact**: Direct financial loss
- **Analysis**: Examine feature distributions of missed cases
- **Mitigation**: Lower classification threshold, focus on recall

### False Positives (False Alarms)
- **Business Impact**: Customer friction, operational cost
- **Analysis**: Identify legitimate transaction patterns flagged incorrectly
- **Mitigation**: Threshold tuning based on business requirements

### Key Fraud Indicators
| Feature | Fraud Pattern |
|---------|---------------|
| V14 | Strongly negative (< -2.5) |
| V12 | Strongly negative (< -2.0) |
| V10 | Negative (< -1.5) |
| V4 | Positive (> 1.5) |
| Time | Night hours (12am - 6am) |
| Amount | Very small or very large |

---

## ⚙️ Configuration

All hyperparameters and paths are centralized in `src/config.py`:

```python
# Key configurations
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
SMOTE_SAMPLING_STRATEGY = 0.5
PRIMARY_METRIC = 'f1'

# Model hyperparameters
LR_PARAM_GRID = {...}
SVM_PARAM_GRID = {...}
DT_PARAM_GRID = {...}
```

---

## 📓 Notebooks

Interactive analysis notebooks in `notebooks/`:

| Notebook | Description |
|----------|-------------|
| `01_exploratory_analysis.ipynb` | Data exploration, visualizations, statistical tests |

---

## 🧪 Testing

```bash
# Test predictor module
python src/predict.py

# Test API endpoints
curl http://localhost:8000/health
curl http://localhost:8000/examples/fraudulent
```

---

## 📦 Requirements

```txt
# Core Data Science
numpy>=1.21.0
pandas>=1.3.0
scipy>=1.7.0

# Machine Learning
scikit-learn>=1.0.0
imbalanced-learn>=0.9.0

# API Framework
fastapi>=0.100.0
uvicorn[standard]>=0.22.0
pydantic>=2.0.0

# Visualization
matplotlib>=3.4.0
seaborn>=0.11.0

# Model Persistence
joblib>=1.1.0
```

---

## 📚 Key Learnings

1. **Class Imbalance**: F1 and PR-AUC are better metrics than accuracy for imbalanced datasets
2. **Feature Engineering**: Domain knowledge (time patterns, amount anomalies) significantly improves models
3. **Model Selection**: No single best model - depends on business requirements (precision vs recall)
4. **Threshold Tuning**: Critical for balancing customer experience vs fraud loss
5. **Error Analysis**: Understanding failures guides iterative improvement
6. **API Design**: Swagger documentation makes integration easier for consumers

---

## 🔗 References

- [Kaggle Credit Card Fraud Dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Imbalanced-learn Documentation](https://imbalanced-learn.org/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [SMOTE Paper](https://arxiv.org/abs/1106.1813)

---

## 👤 Author

**Lokesh** - Solutions Architect/Machine Leaning Engineer

- **Domain**: Large-scale payment automation systems
- **Skills**: Azure Databricks, Data Engineering, Machine Learning, API Development
- **Experience**: Processing millions of events daily, transaction volumes in hundreds of millions

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 🚀 Future Enhancements

- [ ] Add model versioning and A/B testing
- [ ] Implement real-time model monitoring
- [ ] Add explainability with SHAP values
- [ ] Deploy with Docker and Kubernetes
- [ ] Add streaming predictions with Kafka
- [ ] Implement model retraining pipeline

---

⭐ **If this project helped you, please give it a star!**
