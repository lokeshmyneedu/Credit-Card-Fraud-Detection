"""
Pipeline Module
===============
Model definitions and Scikit-Learn pipeline construction.

Contains:
- FraudDetectionPipeline: Main pipeline class
- Model factories for LR, SVM, Decision Tree
- Evaluation utilities
"""

import numpy as np
import pandas as pd
import joblib
from datetime import datetime

from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    learning_curve,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
)
from sklearn.pipeline import Pipeline

from imblearn.over_sampling import SMOTE

from . import config


class FraudDetectionPipeline:
    """
    End-to-end fraud detection pipeline.
    
    Handles data preprocessing, model training, evaluation, and persistence.
    
    Parameters
    ----------
    model_type : str
        Type of model: "logistic_regression", "svm", or "decision_tree"
        
    Attributes
    ----------
    model : estimator
        Trained model
    scaler : RobustScaler
        Fitted scaler for feature normalization
    results : dict
        Evaluation results and metrics
        
    Examples
    --------
    >>> pipeline = FraudDetectionPipeline("logistic_regression")
    >>> pipeline.fit(X_train, y_train)
    >>> results = pipeline.evaluate(X_test, y_test)
    """
    
    def __init__(self, model_type="logistic_regression"):
        self.model_type = model_type
        self.model = None
        self.scaler = RobustScaler()
        self.results = {}
        self.grid_search = None
        self.feature_names = None
        
    def fit(self, X, y, use_smote=True):
        """
        Fit the pipeline with optional SMOTE resampling.
        
        Parameters
        ----------
        X : pd.DataFrame
            Training features
        y : array-like
            Target variable
        use_smote : bool, default=True
            Whether to apply SMOTE for class imbalance
            
        Returns
        -------
        self
        """
        self.feature_names = X.columns.tolist() if hasattr(X, "columns") else None
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Apply SMOTE if requested
        if use_smote:
            smote = SMOTE(
                random_state=config.RANDOM_STATE,
                sampling_strategy=config.SMOTE_SAMPLING_STRATEGY
            )
            X_resampled, y_resampled = smote.fit_resample(X_scaled, y)
            print(f"SMOTE applied: {len(y)} -> {len(y_resampled)} samples")
        else:
            X_resampled, y_resampled = X_scaled, y
        
        # Train model with hyperparameter tuning
        if self.model_type == "logistic_regression":
            self._train_logistic_regression(X_resampled, y_resampled)
        elif self.model_type == "svm":
            self._train_svm(X_resampled, y_resampled)
        elif self.model_type == "decision_tree":
            self._train_decision_tree(X_resampled, y_resampled)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        return self
    
    def _train_logistic_regression(self, X, y):
        """Train Logistic Regression with GridSearchCV."""
        print("\n" + "=" * 60)
        print("Training Logistic Regression")
        print("=" * 60)
        
        cv = StratifiedKFold(
            n_splits=config.CV_FOLDS,
            shuffle=True,
            random_state=config.RANDOM_STATE
        )
        
        model = LogisticRegression(random_state=config.RANDOM_STATE)
        
        self.grid_search = GridSearchCV(
            model,
            config.LR_PARAM_GRID,
            cv=cv,
            scoring=config.PRIMARY_METRIC,
            n_jobs=-1,
            verbose=1,
            refit=True
        )
        
        self.grid_search.fit(X, y)
        self.model = self.grid_search.best_estimator_
        
        print(f"\nBest Parameters: {self.grid_search.best_params_}")
        print(f"Best CV {config.PRIMARY_METRIC}: {self.grid_search.best_score_:.4f}")
        
        # Store feature coefficients
        if self.feature_names:
            self.results["coefficients"] = pd.DataFrame({
                "Feature": self.feature_names,
                "Coefficient": self.model.coef_[0],
                "Abs_Coefficient": np.abs(self.model.coef_[0])
            }).sort_values("Abs_Coefficient", ascending=False)
    
    def _train_svm(self, X, y):
        """Train SVM with GridSearchCV on sampled data."""
        print("\n" + "=" * 60)
        print("Training Support Vector Machine")
        print("=" * 60)
        
        # Sample for faster tuning (SVM is O(n²))
        sample_size = min(config.SVM_SAMPLE_SIZE, len(X))
        if sample_size < len(X):
            np.random.seed(config.RANDOM_STATE)
            indices = np.random.choice(len(X), sample_size, replace=False)
            X_sample = X[indices]
            y_sample = y.iloc[indices] if hasattr(y, "iloc") else y[indices]
            print(f"Using {sample_size} samples for hyperparameter tuning")
        else:
            X_sample, y_sample = X, y
        
        cv = StratifiedKFold(
            n_splits=3,  # Fewer folds for SVM
            shuffle=True,
            random_state=config.RANDOM_STATE
        )
        
        model = SVC(probability=True, random_state=config.RANDOM_STATE)
        
        self.grid_search = GridSearchCV(
            model,
            config.SVM_PARAM_GRID,
            cv=cv,
            scoring=config.PRIMARY_METRIC,
            n_jobs=-1,
            verbose=1,
            refit=True
        )
        
        self.grid_search.fit(X_sample, y_sample)
        
        print(f"\nBest Parameters: {self.grid_search.best_params_}")
        print(f"Best CV {config.PRIMARY_METRIC}: {self.grid_search.best_score_:.4f}")
        
        # Retrain on full data with best parameters
        print("\nRetraining on full dataset...")
        best_params = self.grid_search.best_params_
        self.model = SVC(**best_params, probability=True, random_state=config.RANDOM_STATE)
        self.model.fit(X, y)
    
    def _train_decision_tree(self, X, y):
        """Train Decision Tree with RandomizedSearchCV."""
        print("\n" + "=" * 60)
        print("Training Decision Tree")
        print("=" * 60)
        
        cv = StratifiedKFold(
            n_splits=config.CV_FOLDS,
            shuffle=True,
            random_state=config.RANDOM_STATE
        )
        
        model = DecisionTreeClassifier(random_state=config.RANDOM_STATE)
        
        self.grid_search = RandomizedSearchCV(
            model,
            config.DT_PARAM_GRID,
            n_iter=config.DT_N_ITER,
            cv=cv,
            scoring=config.PRIMARY_METRIC,
            n_jobs=-1,
            verbose=1,
            random_state=config.RANDOM_STATE,
            refit=True
        )
        
        self.grid_search.fit(X, y)
        self.model = self.grid_search.best_estimator_
        
        print(f"\nBest Parameters: {self.grid_search.best_params_}")
        print(f"Best CV {config.PRIMARY_METRIC}: {self.grid_search.best_score_:.4f}")
        
        # Store feature importance
        if self.feature_names:
            self.results["feature_importance"] = pd.DataFrame({
                "Feature": self.feature_names,
                "Importance": self.model.feature_importances_
            }).sort_values("Importance", ascending=False)
        
        # Tree structure info
        self.results["tree_info"] = {
            "depth": self.model.get_depth(),
            "n_leaves": self.model.get_n_leaves(),
            "n_nodes": self.model.tree_.node_count
        }
    
    def predict(self, X):
        """Generate predictions."""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X):
        """Generate probability predictions."""
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)
    
    def evaluate(self, X, y):
        """
        Comprehensive model evaluation.
        
        Parameters
        ----------
        X : pd.DataFrame
            Test features
        y : array-like
            True labels
            
        Returns
        -------
        dict
            Dictionary containing all evaluation metrics
        """
        print("\n" + "=" * 60)
        print(f"Evaluating {self.model_type.replace('_', ' ').title()}")
        print("=" * 60)
        
        y_pred = self.predict(X)
        y_prob = self.predict_proba(X)[:, 1]
        
        # Calculate metrics
        metrics = {
            "accuracy": accuracy_score(y, y_pred),
            "precision": precision_score(y, y_pred),
            "recall": recall_score(y, y_pred),
            "f1": f1_score(y, y_pred),
            "roc_auc": roc_auc_score(y, y_prob),
            "pr_auc": average_precision_score(y, y_prob),
        }
        
        # Confusion matrix
        cm = confusion_matrix(y, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        metrics["confusion_matrix"] = cm
        metrics["true_negatives"] = tn
        metrics["false_positives"] = fp
        metrics["false_negatives"] = fn
        metrics["true_positives"] = tp
        metrics["false_positive_rate"] = fp / (fp + tn)
        metrics["false_negative_rate"] = fn / (fn + tp)
        
        # Store predictions for further analysis
        metrics["y_pred"] = y_pred
        metrics["y_prob"] = y_prob
        
        # Print report
        print(f"\nClassification Metrics:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1 Score:  {metrics['f1']:.4f}")
        print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
        print(f"  PR-AUC:    {metrics['pr_auc']:.4f}")
        
        print(f"\nConfusion Matrix:")
        print(f"  TN: {tn:,}  FP: {fp:,}")
        print(f"  FN: {fn:,}  TP: {tp:,}")
        
        print(f"\nBusiness Metrics:")
        print(f"  False Positive Rate: {metrics['false_positive_rate']:.4f}")
        print(f"  False Negative Rate: {metrics['false_negative_rate']:.4f}")
        
        print(f"\nClassification Report:")
        print(classification_report(y, y_pred, target_names=["Legitimate", "Fraud"]))
        
        self.results["evaluation"] = metrics
        return metrics
    
    def error_analysis(self, X, y):
        """
        Analyze model errors to understand failure modes.
        
        Parameters
        ----------
        X : pd.DataFrame
            Test features
        y : array-like
            True labels
            
        Returns
        -------
        dict
            Error analysis results
        """
        print("\n" + "=" * 60)
        print("Error Analysis")
        print("=" * 60)
        
        y_pred = self.predict(X)
        y_prob = self.predict_proba(X)[:, 1]
        
        # Identify errors
        y_array = y.values if hasattr(y, "values") else y
        
        false_negatives = (y_array == 1) & (y_pred == 0)
        false_positives = (y_array == 0) & (y_pred == 1)
        
        fn_count = false_negatives.sum()
        fp_count = false_positives.sum()
        
        print(f"\nFalse Negatives (Missed Frauds): {fn_count}")
        print(f"False Positives (False Alarms): {fp_count}")
        
        # Analyze prediction confidence for errors
        if fn_count > 0:
            fn_probs = y_prob[false_negatives]
            print(f"\nMissed Frauds - Prediction Confidence:")
            print(f"  Mean fraud probability: {fn_probs.mean():.4f}")
            print(f"  Max fraud probability:  {fn_probs.max():.4f}")
        
        if fp_count > 0:
            fp_probs = y_prob[false_positives]
            print(f"\nFalse Alarms - Prediction Confidence:")
            print(f"  Mean fraud probability: {fp_probs.mean():.4f}")
            print(f"  Min fraud probability:  {fp_probs.min():.4f}")
        
        return {
            "false_negatives": fn_count,
            "false_positives": fp_count,
            "fn_indices": np.where(false_negatives)[0],
            "fp_indices": np.where(false_positives)[0],
        }
    
    def optimize_threshold(self, X, y):
        """
        Find optimal classification threshold.
        
        Parameters
        ----------
        X : pd.DataFrame
            Validation features
        y : array-like
            True labels
            
        Returns
        -------
        tuple
            (optimal_threshold, threshold_metrics_df)
        """
        print("\n" + "=" * 60)
        print("Threshold Optimization")
        print("=" * 60)
        
        y_prob = self.predict_proba(X)[:, 1]
        
        start, stop, step = config.THRESHOLD_RANGE
        thresholds = np.arange(start, stop, step)
        
        metrics_list = []
        for thresh in thresholds:
            y_pred = (y_prob >= thresh).astype(int)
            
            metrics_list.append({
                "threshold": thresh,
                "precision": precision_score(y, y_pred, zero_division=0),
                "recall": recall_score(y, y_pred, zero_division=0),
                "f1": f1_score(y, y_pred, zero_division=0),
                "false_negatives": ((y == 1) & (y_pred == 0)).sum(),
                "false_positives": ((y == 0) & (y_pred == 1)).sum(),
            })
        
        threshold_df = pd.DataFrame(metrics_list)
        
        # Find optimal thresholds
        optimal_f1_idx = threshold_df["f1"].idxmax()
        optimal_threshold = threshold_df.loc[optimal_f1_idx, "threshold"]
        
        print(f"\nOptimal threshold (max F1): {optimal_threshold:.2f}")
        print(f"  F1: {threshold_df.loc[optimal_f1_idx, 'f1']:.4f}")
        print(f"  Recall: {threshold_df.loc[optimal_f1_idx, 'recall']:.4f}")
        print(f"  False Negatives: {threshold_df.loc[optimal_f1_idx, 'false_negatives']}")
        
        self.results["threshold_optimization"] = threshold_df
        self.results["optimal_threshold"] = optimal_threshold
        
        return optimal_threshold, threshold_df
    
    def save(self, filepath=None):
        """
        Save the trained pipeline.
        
        Parameters
        ----------
        filepath : str, optional
            Path to save the model. If None, uses default path.
        """
        if filepath is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = config.MODELS_DIR / f"{self.model_type}_{timestamp}.pkl"
        
        save_dict = {
            "model": self.model,
            "scaler": self.scaler,
            "model_type": self.model_type,
            "feature_names": self.feature_names,
            "results": self.results,
            "best_params": self.grid_search.best_params_ if self.grid_search else None,
        }
        
        joblib.dump(save_dict, filepath)
        print(f"\nModel saved to: {filepath}")
        
        return filepath
    
    @classmethod
    def load(cls, filepath):
        """
        Load a trained pipeline.
        
        Parameters
        ----------
        filepath : str
            Path to the saved model
            
        Returns
        -------
        FraudDetectionPipeline
            Loaded pipeline
        """
        save_dict = joblib.load(filepath)
        
        pipeline = cls(model_type=save_dict["model_type"])
        pipeline.model = save_dict["model"]
        pipeline.scaler = save_dict["scaler"]
        pipeline.feature_names = save_dict["feature_names"]
        pipeline.results = save_dict["results"]
        
        print(f"Model loaded from: {filepath}")
        return pipeline


def compare_with_ensembles(X_train, y_train, X_test, y_test, dt_params):
    """
    Compare Decision Tree with ensemble methods.
    
    Parameters
    ----------
    X_train, y_train : Training data
    X_test, y_test : Test data
    dt_params : dict
        Best parameters from Decision Tree tuning
        
    Returns
    -------
    dict
        Comparison results
    """
    print("\n" + "=" * 60)
    print("Ensemble Comparison: Bagging vs Boosting")
    print("=" * 60)
    
    cv = StratifiedKFold(
        n_splits=config.CV_FOLDS,
        shuffle=True,
        random_state=config.RANDOM_STATE
    )
    
    results = {}
    
    # Random Forest (Bagging)
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=dt_params.get("max_depth"),
        min_samples_split=dt_params.get("min_samples_split", 2),
        class_weight="balanced",
        random_state=config.RANDOM_STATE,
        n_jobs=-1
    )
    rf_scores = cross_val_score(rf_model, X_train, y_train, cv=cv, scoring="f1")
    rf_model.fit(X_train, y_train)
    
    print(f"\nRandom Forest (Bagging):")
    print(f"  CV F1: {rf_scores.mean():.4f} ± {rf_scores.std():.4f}")
    
    y_pred_rf = rf_model.predict(X_test)
    results["random_forest"] = {
        "model": rf_model,
        "cv_f1_mean": rf_scores.mean(),
        "cv_f1_std": rf_scores.std(),
        "test_f1": f1_score(y_test, y_pred_rf),
    }
    
    # Gradient Boosting
    gb_model = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=min(dt_params.get("max_depth") or 5, 5),
        random_state=config.RANDOM_STATE
    )
    gb_scores = cross_val_score(gb_model, X_train, y_train, cv=cv, scoring="f1")
    gb_model.fit(X_train, y_train)
    
    print(f"\nGradient Boosting:")
    print(f"  CV F1: {gb_scores.mean():.4f} ± {gb_scores.std():.4f}")
    
    y_pred_gb = gb_model.predict(X_test)
    results["gradient_boosting"] = {
        "model": gb_model,
        "cv_f1_mean": gb_scores.mean(),
        "cv_f1_std": gb_scores.std(),
        "test_f1": f1_score(y_test, y_pred_gb),
    }
    
    return results
