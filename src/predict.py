# src/predict.py
"""
Prediction Module for Credit Card Fraud Detection
==================================================
Handles model loading and inference for fraud detection.

Usage:
    from predict import FraudPredictor
    predictor = FraudPredictor()
    result = predictor.predict(transaction_data)
"""

import pandas as pd
import numpy as np
import joblib
import logging
from pathlib import Path
from typing import Dict, Union, Optional

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

try:
    from .config import MODELS_DIR, RANDOM_STATE
except ImportError:
    from config import MODELS_DIR, RANDOM_STATE


class FraudPredictor:
    """
    Fraud Detection Predictor Class.
    
    Loads a trained model and provides inference capabilities.
    
    Parameters
    ----------
    model_path : str or Path, optional
        Path to the saved model file (.pkl)
        If None, loads the latest model from models directory
        
    Attributes
    ----------
    model : sklearn estimator
        The loaded ML model
    scaler : sklearn scaler
        The fitted scaler for feature normalization
    feature_names : list
        List of expected feature names
    threshold : float
        Classification threshold (default 0.5)
        
    Examples
    --------
    >>> predictor = FraudPredictor()
    >>> result = predictor.predict({
    ...     "V1": -1.5, "V2": 0.5, ..., "Amount": 150.0, "Time": 50000
    ... })
    >>> print(result)
    {'is_fraud': False, 'fraud_probability': 0.12, 'risk_level': 'LOW'}
    """
    
    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        self.model_path = model_path or self._find_latest_model()
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.threshold = 0.5
        self._load_model()
        
    def _find_latest_model(self) -> Path:
        """Find the most recent model file in the models directory."""
        model_files = list(MODELS_DIR.glob("*.pkl"))
        
        if not model_files:
            raise FileNotFoundError(f"No model files found in {MODELS_DIR}")
        
        # Sort by modification time and return the latest
        latest_model = max(model_files, key=lambda p: p.stat().st_mtime)
        logger.info(f"Found latest model: {latest_model}")
        return latest_model
    
    def _load_model(self):
        """Load the trained model and associated artifacts."""
        try:
            logger.info(f"Loading model from {self.model_path}")
            saved_data = joblib.load(self.model_path)
            
            # Handle both dict format and direct model format
            if isinstance(saved_data, dict):
                self.model = saved_data.get("model")
                self.scaler = saved_data.get("scaler")
                self.feature_names = saved_data.get("feature_names")
                self.threshold = saved_data.get("optimal_threshold", 0.5)
            else:
                # Direct model object
                self.model = saved_data
                self.scaler = None
                self.feature_names = None
            
            logger.info("Model loaded successfully")
            logger.info(f"Model type: {type(self.model).__name__}")
            
            if self.feature_names:
                logger.info(f"Expected features: {len(self.feature_names)}")
                
        except FileNotFoundError:
            logger.error(f"Model file not found at {self.model_path}")
            raise
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def _prepare_features(self, input_data: Dict) -> pd.DataFrame:
        """
        Prepare input features for prediction.
        
        Handles feature engineering for raw transaction data.
        """
        df = pd.DataFrame([input_data])
        
        # If we have feature names, ensure all required columns exist
        if self.feature_names:
            for col in self.feature_names:
                if col not in df.columns:
                    # Try to compute derived features
                    if col == "Hour" and "Time" in df.columns:
                        df["Hour"] = (df["Time"] / 3600) % 24
                    elif col == "Hour_sin" and "Time" in df.columns:
                        hour = (df["Time"] / 3600) % 24
                        df["Hour_sin"] = np.sin(2 * np.pi * hour / 24)
                    elif col == "Hour_cos" and "Time" in df.columns:
                        hour = (df["Time"] / 3600) % 24
                        df["Hour_cos"] = np.cos(2 * np.pi * hour / 24)
                    elif col == "Day" and "Time" in df.columns:
                        df["Day"] = (df["Time"] / 86400).astype(int)
                    elif col == "Is_Night" and "Time" in df.columns:
                        hour = (df["Time"] / 3600) % 24
                        df["Is_Night"] = ((hour >= 0) & (hour < 6)).astype(int)
                    elif col == "Amount_Log" and "Amount" in df.columns:
                        df["Amount_Log"] = np.log1p(df["Amount"])
                    elif col == "Amount_Zscore" and "Amount" in df.columns:
                        # Use a default z-score (would need population stats for accurate calc)
                        df["Amount_Zscore"] = (df["Amount"] - 88.35) / 250.12
                    elif col == "Amount_Bin" and "Amount" in df.columns:
                        amount = df["Amount"].iloc[0]
                        if amount <= 50:
                            df["Amount_Bin"] = 0
                        elif amount <= 200:
                            df["Amount_Bin"] = 1
                        elif amount <= 500:
                            df["Amount_Bin"] = 2
                        elif amount <= 1000:
                            df["Amount_Bin"] = 3
                        else:
                            df["Amount_Bin"] = 4
                    elif col == "Is_Round_Amount" and "Amount" in df.columns:
                        df["Is_Round_Amount"] = (df["Amount"] % 10 == 0).astype(int)
                    elif col == "V14_V12" and all(c in df.columns for c in ["V14", "V12"]):
                        df["V14_V12"] = df["V14"] * df["V12"]
                    elif col == "V14_V10" and all(c in df.columns for c in ["V14", "V10"]):
                        df["V14_V10"] = df["V14"] * df["V10"]
                    elif col == "V4_V11" and all(c in df.columns for c in ["V4", "V11"]):
                        df["V4_V11"] = df["V4"] * df["V11"]
                    elif col == "PCA_Anomaly_Score":
                        pca_cols = [f"V{i}" for i in [14, 12, 10, 17, 4, 11, 3] if f"V{i}" in df.columns]
                        if pca_cols:
                            df["PCA_Anomaly_Score"] = df[pca_cols].abs().sum(axis=1)
                        else:
                            df["PCA_Anomaly_Score"] = 0
                    elif col.startswith("PCA_"):
                        pca_cols = [f"V{i}" for i in range(1, 29) if f"V{i}" in df.columns]
                        if col == "PCA_Mean" and pca_cols:
                            df["PCA_Mean"] = df[pca_cols].mean(axis=1)
                        elif col == "PCA_Std" and pca_cols:
                            df["PCA_Std"] = df[pca_cols].std(axis=1)
                        elif col == "PCA_Skew" and pca_cols:
                            df["PCA_Skew"] = df[pca_cols].skew(axis=1)
                        elif col == "PCA_Kurtosis" and pca_cols:
                            df["PCA_Kurtosis"] = df[pca_cols].kurtosis(axis=1)
                        else:
                            df[col] = 0
                    elif col.endswith("_Outlier"):
                        df[col] = 0  # Default to not outlier
                    else:
                        df[col] = 0  # Default value for missing features
            
            # Select only required features in correct order
            df = df[self.feature_names]
        
        return df
    
    def predict(self, input_data: Dict) -> Dict:
        """
        Predict fraud probability for a transaction.
        
        Parameters
        ----------
        input_data : dict
            Transaction data with keys like 'V1', 'V2', ..., 'V28', 'Amount', 'Time'
            
        Returns
        -------
        dict
            Prediction result containing:
            - is_fraud: bool
            - fraud_probability: float (0-1)
            - risk_level: str ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL')
            - confidence: float
        """
        # Prepare features
        df = self._prepare_features(input_data)
        
        # Apply scaling if available
        if self.scaler is not None:
            X = self.scaler.transform(df)
        else:
            X = df.values
        
        # Get prediction
        prediction = self.model.predict(X)[0]
        
        # Get probability if available
        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(X)[0]
            fraud_probability = float(probabilities[1])
        else:
            fraud_probability = float(prediction)
        
        # Determine risk level
        if fraud_probability < 0.2:
            risk_level = "LOW"
        elif fraud_probability < 0.5:
            risk_level = "MEDIUM"
        elif fraud_probability < 0.8:
            risk_level = "HIGH"
        else:
            risk_level = "CRITICAL"
        
        # Apply threshold for final decision
        is_fraud = fraud_probability >= self.threshold
        
        # Calculate confidence
        confidence = abs(fraud_probability - 0.5) * 2  # 0-1 scale
        
        result = {
            "is_fraud": bool(is_fraud),
            "fraud_probability": round(fraud_probability, 4),
            "risk_level": risk_level,
            "confidence": round(confidence, 4),
            "threshold_used": self.threshold
        }
        
        logger.info(f"Prediction: {result}")
        return result
    
    def predict_batch(self, transactions: list) -> list:
        """
        Predict fraud for multiple transactions.
        
        Parameters
        ----------
        transactions : list of dict
            List of transaction data dictionaries
            
        Returns
        -------
        list of dict
            List of prediction results
        """
        return [self.predict(txn) for txn in transactions]
    
    def set_threshold(self, threshold: float):
        """
        Set classification threshold.
        
        Lower threshold = catch more fraud (higher recall, more false positives)
        Higher threshold = fewer false alarms (higher precision, might miss fraud)
        
        Parameters
        ----------
        threshold : float
            Classification threshold (0-1)
        """
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1")
        
        self.threshold = threshold
        logger.info(f"Threshold set to {threshold}")
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model."""
        return {
            "model_type": type(self.model).__name__,
            "model_path": str(self.model_path),
            "feature_count": len(self.feature_names) if self.feature_names else "unknown",
            "threshold": self.threshold,
            "has_scaler": self.scaler is not None
        }


# Convenience function for quick predictions
def predict_fraud(transaction: Dict, model_path: Optional[str] = None) -> Dict:
    """
    Quick prediction function.
    
    Parameters
    ----------
    transaction : dict
        Transaction data
    model_path : str, optional
        Path to model file
        
    Returns
    -------
    dict
        Prediction result
    """
    predictor = FraudPredictor(model_path)
    return predictor.predict(transaction)


if __name__ == "__main__":
    # Test the predictor
    print("=" * 60)
    print("FRAUD DETECTION PREDICTOR TEST")
    print("=" * 60)
    
    try:
        predictor = FraudPredictor()
        
        print(f"\nModel Info: {predictor.get_model_info()}")
        
        # Test transaction (legitimate)
        test_legitimate = {
            "Time": 50000,
            "V1": 0.5, "V2": -0.3, "V3": 0.8, "V4": 0.1,
            "V5": -0.2, "V6": 0.4, "V7": -0.1, "V8": 0.2,
            "V9": 0.3, "V10": -0.5, "V11": 0.6, "V12": -0.4,
            "V13": 0.1, "V14": 0.2, "V15": -0.3, "V16": 0.4,
            "V17": -0.2, "V18": 0.5, "V19": -0.1, "V20": 0.3,
            "V21": -0.4, "V22": 0.2, "V23": -0.3, "V24": 0.1,
            "V25": -0.2, "V26": 0.4, "V27": -0.1, "V28": 0.2,
            "Amount": 150.0
        }
        
        print("\n--- Test 1: Legitimate Transaction ---")
        result = predictor.predict(test_legitimate)
        print(f"Result: {result}")
        
        # Test transaction (suspicious - typical fraud pattern)
        test_fraud = {
            "Time": 3600,  # 1am (night)
            "V1": -2.5, "V2": 1.8, "V3": -3.0, "V4": 2.5,
            "V5": -1.2, "V6": 0.4, "V7": -2.1, "V8": 0.2,
            "V9": -1.3, "V10": -2.5, "V11": 1.6, "V12": -3.4,
            "V13": 0.1, "V14": -4.2, "V15": -0.3, "V16": -2.4,
            "V17": -2.2, "V18": -1.5, "V19": 0.8, "V20": 0.3,
            "V21": 0.7, "V22": 0.2, "V23": -0.3, "V24": 0.1,
            "V25": -0.2, "V26": 0.4, "V27": 1.1, "V28": 0.5,
            "Amount": 1.00  # Small amount
        }
        
        print("\n--- Test 2: Suspicious Transaction ---")
        result = predictor.predict(test_fraud)
        print(f"Result: {result}")
        
        print("\n✅ Predictor test completed successfully!")
        
    except FileNotFoundError as e:
        print(f"\n⚠️  No trained model found. Please run training first:")
        print("   python train.py --model logistic_regression")
    except Exception as e:
        print(f"\n❌ Error: {e}")