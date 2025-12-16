"""
Credit Card Fraud Detection Package
====================================
A production-ready ML pipeline for fraud detection demonstrating:
- Feature Engineering
- Feature Selection
- Model Training (Logistic Regression, SVM, Decision Trees)
- Hyperparameter Tuning
- Error Analysis
"""

from .config import *
from .features import FeatureEngineer, FeatureSelector
from .pipeline import FraudDetectionPipeline

__version__ = "1.0.0"
__author__ = "Lokesh"
