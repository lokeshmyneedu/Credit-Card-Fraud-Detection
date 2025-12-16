"""
Feature Engineering Module
==========================
Custom feature engineering and selection classes compatible with Scikit-Learn pipelines.

Demonstrates:
- Time-based feature extraction
- Amount transformations
- PCA feature interactions
- Outlier detection
- Multiple feature selection methods
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import (
    SelectKBest,
    VarianceThreshold,
    RFE,
    SelectFromModel,
    f_classif,
    mutual_info_classif,
)
from sklearn.linear_model import LogisticRegression

from . import config


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom feature engineering transformer for fraud detection.
    
    Creates domain-specific features including:
    - Time-based features (cyclical encoding, day/night)
    - Amount transformations (log, z-score, binning)
    - PCA feature interactions
    - Statistical moments
    - Outlier indicators
    
    Attributes
    ----------
    feature_names_ : list
        Names of all features after transformation
    n_features_created_ : int
        Number of new features created
        
    Examples
    --------
    >>> fe = FeatureEngineer()
    >>> X_transformed = fe.fit_transform(X)
    """
    
    def __init__(self):
        self.feature_names_ = None
        self.n_features_created_ = 0
        self._amount_stats = {}
        self._outlier_bounds = {}
    
    def fit(self, X, y=None):
        """
        Fit the feature engineer to the data.
        
        Computes statistics needed for transformations:
        - Amount mean/std for z-score
        - IQR bounds for outlier detection
        
        Parameters
        ----------
        X : pd.DataFrame
            Input features
        y : array-like, optional
            Target variable (not used)
            
        Returns
        -------
        self
        """
        df = self._ensure_dataframe(X)
        
        # Compute amount statistics for z-score
        self._amount_stats = {
            "mean": df["Amount"].mean(),
            "std": df["Amount"].std(),
        }
        
        # Compute outlier bounds for specified features
        for col in config.OUTLIER_FEATURES:
            if col in df.columns:
                q1, q3 = df[col].quantile([0.25, 0.75])
                iqr = q3 - q1
                self._outlier_bounds[col] = {
                    "lower": q1 - 1.5 * iqr,
                    "upper": q3 + 1.5 * iqr,
                }
        
        return self
    
    def transform(self, X):
        """
        Apply feature engineering transformations.
        
        Parameters
        ----------
        X : pd.DataFrame
            Input features
            
        Returns
        -------
        pd.DataFrame
            Transformed features with new columns added
        """
        df = self._ensure_dataframe(X).copy()
        original_cols = df.columns.tolist()
        
        # 1. TIME-BASED FEATURES
        df = self._create_time_features(df)
        
        # 2. AMOUNT-BASED FEATURES
        df = self._create_amount_features(df)
        
        # 3. PCA INTERACTION FEATURES
        df = self._create_pca_interactions(df)
        
        # 4. STATISTICAL MOMENT FEATURES
        df = self._create_statistical_features(df)
        
        # 5. OUTLIER INDICATOR FEATURES
        df = self._create_outlier_features(df)
        
        # Track created features
        self.feature_names_ = df.columns.tolist()
        new_cols = [c for c in df.columns if c not in original_cols]
        self.n_features_created_ = len(new_cols)
        
        return df
    
    def _ensure_dataframe(self, X):
        """Convert input to DataFrame if necessary."""
        if isinstance(X, pd.DataFrame):
            return X
        return pd.DataFrame(X)
    
    def _create_time_features(self, df):
        """
        Create time-based features.
        
        - Hour: Extract hour of day from timestamp
        - Hour_sin/Hour_cos: Cyclical encoding for continuity
        - Day: Day number in dataset
        - Is_Night: Binary flag for nighttime transactions (12am-6am)
        """
        if "Time" not in df.columns:
            return df
            
        # Convert time to hours
        df["Hour"] = (df["Time"] / 3600) % 24
        
        # Cyclical encoding (preserves continuity: 23:59 close to 00:00)
        df["Hour_sin"] = np.sin(2 * np.pi * df["Hour"] / 24)
        df["Hour_cos"] = np.cos(2 * np.pi * df["Hour"] / 24)
        
        # Day indicator
        df["Day"] = (df["Time"] / 86400).astype(int)
        
        # Night indicator (typically higher fraud rate)
        df["Is_Night"] = ((df["Hour"] >= 0) & (df["Hour"] < 6)).astype(int)
        
        return df
    
    def _create_amount_features(self, df):
        """
        Create amount-based features.
        
        - Amount_Log: Log transformation for skewed distribution
        - Amount_Zscore: Standardized amount for anomaly detection
        - Amount_Bin: Categorical risk levels
        - Is_Round_Amount: Flag for round numbers (fraud pattern)
        """
        if "Amount" not in df.columns:
            return df
            
        # Log transform (handles right skew)
        df["Amount_Log"] = np.log1p(df["Amount"])
        
        # Z-score normalization
        if self._amount_stats:
            df["Amount_Zscore"] = (
                (df["Amount"] - self._amount_stats["mean"]) 
                / self._amount_stats["std"]
            )
        else:
            df["Amount_Zscore"] = stats.zscore(df["Amount"])
        
        # Categorical binning
        df["Amount_Bin"] = pd.cut(
            df["Amount"],
            bins=config.AMOUNT_BINS,
            labels=config.AMOUNT_LABELS,
        ).astype(int)
        
        # Round amount indicator (fraud often uses round numbers)
        df["Is_Round_Amount"] = (df["Amount"] % 10 == 0).astype(int)
        
        return df
    
    def _create_pca_interactions(self, df):
        """
        Create interaction features between highly predictive PCA components.
        
        V14, V12, V10 are typically most correlated with fraud.
        """
        # Pairwise products
        if all(c in df.columns for c in ["V14", "V12"]):
            df["V14_V12"] = df["V14"] * df["V12"]
        
        if all(c in df.columns for c in ["V14", "V10"]):
            df["V14_V10"] = df["V14"] * df["V10"]
        
        if all(c in df.columns for c in ["V4", "V11"]):
            df["V4_V11"] = df["V4"] * df["V11"]
        
        # Anomaly score: sum of absolute values of high-correlation features
        available_high_corr = [c for c in config.HIGH_CORR_FEATURES if c in df.columns]
        if available_high_corr:
            df["PCA_Anomaly_Score"] = df[available_high_corr].abs().sum(axis=1)
        
        return df
    
    def _create_statistical_features(self, df):
        """
        Create statistical moment features across PCA components.
        
        Captures overall distribution characteristics of each transaction.
        """
        pca_cols = [c for c in config.PCA_FEATURES if c in df.columns]
        
        if pca_cols:
            df["PCA_Mean"] = df[pca_cols].mean(axis=1)
            df["PCA_Std"] = df[pca_cols].std(axis=1)
            df["PCA_Skew"] = df[pca_cols].skew(axis=1)
            df["PCA_Kurtosis"] = df[pca_cols].kurtosis(axis=1)
        
        return df
    
    def _create_outlier_features(self, df):
        """
        Create binary outlier indicator features.
        
        Uses IQR method: outlier if value < Q1 - 1.5*IQR or > Q3 + 1.5*IQR
        """
        for col in config.OUTLIER_FEATURES:
            if col in df.columns and col in self._outlier_bounds:
                bounds = self._outlier_bounds[col]
                df[f"{col}_Outlier"] = (
                    (df[col] < bounds["lower"]) | (df[col] > bounds["upper"])
                ).astype(int)
        
        return df
    
    def get_feature_names_out(self, input_features=None):
        """Get output feature names for transformation."""
        return self.feature_names_


class FeatureSelector(BaseEstimator, TransformerMixin):
    """
    Comprehensive feature selection using multiple methods.
    
    Combines results from:
    - Variance Threshold
    - Univariate Selection (F-test)
    - Mutual Information
    - Recursive Feature Elimination (RFE)
    - L1 Regularization (Lasso)
    
    Parameters
    ----------
    n_features : int, default=25
        Number of features to select
    methods : list, default=["variance", "f_test", "mutual_info", "rfe", "l1"]
        Feature selection methods to use
        
    Attributes
    ----------
    selected_features_ : list
        Names of selected features
    feature_importance_ : pd.DataFrame
        Importance scores from each method
    """
    
    def __init__(self, n_features=25, methods=None):
        self.n_features = n_features
        self.methods = methods or ["variance", "f_test", "mutual_info", "rfe", "l1"]
        self.selected_features_ = None
        self.feature_importance_ = None
        self._method_results = {}
    
    def fit(self, X, y):
        """
        Fit feature selector by running all selection methods.
        
        Parameters
        ----------
        X : pd.DataFrame
            Input features
        y : array-like
            Target variable
            
        Returns
        -------
        self
        """
        df = self._ensure_dataframe(X)
        feature_names = df.columns.tolist()
        X_array = df.values
        
        scores = pd.DataFrame({"Feature": feature_names})
        
        # 1. Variance Threshold
        if "variance" in self.methods:
            var_selector = VarianceThreshold(threshold=0.01)
            var_selector.fit(X_array)
            scores["Variance_Pass"] = var_selector.get_support().astype(int)
            self._method_results["variance"] = var_selector
        
        # 2. F-test (ANOVA)
        if "f_test" in self.methods:
            f_selector = SelectKBest(score_func=f_classif, k="all")
            f_selector.fit(X_array, y)
            scores["F_Score"] = f_selector.scores_
            scores["F_Score_Norm"] = scores["F_Score"] / scores["F_Score"].max()
            self._method_results["f_test"] = f_selector
        
        # 3. Mutual Information
        if "mutual_info" in self.methods:
            mi_selector = SelectKBest(score_func=mutual_info_classif, k="all")
            mi_selector.fit(X_array, y)
            scores["MI_Score"] = mi_selector.scores_
            scores["MI_Score_Norm"] = scores["MI_Score"] / scores["MI_Score"].max()
            self._method_results["mutual_info"] = mi_selector
        
        # 4. Recursive Feature Elimination
        if "rfe" in self.methods:
            base_estimator = LogisticRegression(
                max_iter=1000, 
                solver="saga", 
                random_state=config.RANDOM_STATE,
                n_jobs=-1
            )
            rfe_selector = RFE(
                estimator=base_estimator,
                n_features_to_select=min(15, len(feature_names)),
                step=5
            )
            rfe_selector.fit(X_array, y)
            scores["RFE_Rank"] = rfe_selector.ranking_
            max_rank = scores["RFE_Rank"].max()
            scores["RFE_Score"] = 1 - (scores["RFE_Rank"] - 1) / (max_rank - 1)
            self._method_results["rfe"] = rfe_selector
        
        # 5. L1 Regularization
        if "l1" in self.methods:
            l1_model = LogisticRegression(
                penalty="l1",
                solver="saga",
                max_iter=1000,
                C=0.1,
                random_state=config.RANDOM_STATE
            )
            l1_selector = SelectFromModel(l1_model, prefit=False)
            l1_selector.fit(X_array, y)
            scores["L1_Selected"] = l1_selector.get_support().astype(int)
            self._method_results["l1"] = l1_selector
        
        # Compute combined score
        score_cols = []
        if "F_Score_Norm" in scores.columns:
            score_cols.append("F_Score_Norm")
        if "MI_Score_Norm" in scores.columns:
            score_cols.append("MI_Score_Norm")
        if "RFE_Score" in scores.columns:
            score_cols.append("RFE_Score")
        if "L1_Selected" in scores.columns:
            score_cols.append("L1_Selected")
        
        if score_cols:
            scores["Combined_Score"] = scores[score_cols].mean(axis=1)
            scores = scores.sort_values("Combined_Score", ascending=False)
        
        self.feature_importance_ = scores
        self.selected_features_ = scores.head(self.n_features)["Feature"].tolist()
        
        return self
    
    def transform(self, X):
        """
        Select features based on fitted selection.
        
        Parameters
        ----------
        X : pd.DataFrame
            Input features
            
        Returns
        -------
        pd.DataFrame
            DataFrame with only selected features
        """
        df = self._ensure_dataframe(X)
        available = [f for f in self.selected_features_ if f in df.columns]
        return df[available]
    
    def _ensure_dataframe(self, X):
        """Convert input to DataFrame if necessary."""
        if isinstance(X, pd.DataFrame):
            return X
        return pd.DataFrame(X)
    
    def get_feature_names_out(self, input_features=None):
        """Get output feature names."""
        return self.selected_features_
    
    def get_selection_report(self):
        """
        Generate a detailed feature selection report.
        
        Returns
        -------
        str
            Formatted report string
        """
        if self.feature_importance_ is None:
            return "Feature selector not fitted yet."
        
        report = []
        report.append("=" * 60)
        report.append("FEATURE SELECTION REPORT")
        report.append("=" * 60)
        report.append(f"\nTotal features analyzed: {len(self.feature_importance_)}")
        report.append(f"Features selected: {len(self.selected_features_)}")
        report.append(f"\nSelected features: {self.selected_features_}")
        report.append("\nTop 10 by Combined Score:")
        report.append(
            self.feature_importance_.head(10)[
                ["Feature", "Combined_Score"]
            ].to_string(index=False)
        )
        
        return "\n".join(report)
