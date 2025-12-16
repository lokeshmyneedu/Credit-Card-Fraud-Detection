"""
Configuration Module
====================
Central configuration for paths, model parameters, and feature settings.
"""

import os
from pathlib import Path

# =============================================================================
# PATH CONFIGURATION
# =============================================================================

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Model paths
MODELS_DIR = PROJECT_ROOT / "models"

# Ensure directories exist
for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# =============================================================================
# DATA CONFIGURATION
# =============================================================================

# Raw data file
RAW_DATA_FILE = RAW_DATA_DIR / "creditcard.csv"

# Processed data files
TRAIN_DATA_FILE = PROCESSED_DATA_DIR / "train.csv"
TEST_DATA_FILE = PROCESSED_DATA_DIR / "test.csv"
FEATURE_ENGINEERED_FILE = PROCESSED_DATA_DIR / "features_engineered.csv"

# Target column
TARGET_COLUMN = "Class"

# =============================================================================
# FEATURE ENGINEERING CONFIGURATION
# =============================================================================

# PCA features from original dataset
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]

# Original features
ORIGINAL_FEATURES = ["Time", "Amount"]

# High correlation features for interaction terms
HIGH_CORR_FEATURES = ["V14", "V12", "V10", "V17", "V4", "V11", "V3"]

# Features to create outlier indicators for
OUTLIER_FEATURES = ["V14", "V12", "V10", "Amount"]

# Amount bins for categorical encoding
AMOUNT_BINS = [0, 50, 200, 500, 1000, float("inf")]
AMOUNT_LABELS = [0, 1, 2, 3, 4]

# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# SMOTE configuration
SMOTE_SAMPLING_STRATEGY = 0.5  # Minority class = 50% of majority class

# Logistic Regression hyperparameters
LR_PARAM_GRID = {
    "C": [0.001, 0.01, 0.1, 1, 10],
    "penalty": ["l1", "l2"],
    "solver": ["saga"],
    "class_weight": [None, "balanced"],
    "max_iter": [2000],
}

# SVM hyperparameters
SVM_PARAM_GRID = [
    {"kernel": ["linear"], "C": [0.1, 1, 10], "class_weight": ["balanced"]},
    {
        "kernel": ["rbf"],
        "C": [0.1, 1, 10],
        "gamma": ["scale", "auto", 0.01, 0.1],
        "class_weight": ["balanced"],
    },
    {
        "kernel": ["poly"],
        "C": [0.1, 1],
        "degree": [2, 3],
        "gamma": ["scale"],
        "class_weight": ["balanced"],
    },
]

# Decision Tree hyperparameters
DT_PARAM_GRID = {
    "criterion": ["gini", "entropy"],
    "max_depth": [3, 5, 7, 10, 15, None],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 2, 5, 10],
    "class_weight": ["balanced", None],
    "max_features": ["sqrt", "log2", None],
}

# Number of iterations for RandomizedSearchCV
DT_N_ITER = 50

# SVM sample size for hyperparameter tuning (SVM is O(n²))
SVM_SAMPLE_SIZE = 10000

# =============================================================================
# EVALUATION CONFIGURATION
# =============================================================================

# Primary metric for optimization (F1 is better for imbalanced data)
PRIMARY_METRIC = "f1"

# Threshold range for optimization
THRESHOLD_RANGE = (0.1, 0.9, 0.05)  # start, stop, step

# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================

LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_LEVEL = "INFO"

# =============================================================================
# VISUALIZATION CONFIGURATION
# =============================================================================

FIGURE_DPI = 150
FIGURE_SIZE = (12, 8)

# Color palette
COLORS = {
    "legitimate": "#2ecc71",
    "fraud": "#e74c3c",
    "primary": "#3498db",
    "secondary": "#9b59b6",
}
