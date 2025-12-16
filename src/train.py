#!/usr/bin/env python
"""
Training Script
===============
Main entry point for training fraud detection models.

Usage:
    python train.py --model logistic_regression
    python train.py --model svm
    python train.py --model decision_tree
    python train.py --model all

Features:
- Command-line interface
- Logging to file and console
- Model comparison
- Automatic saving of results
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

import config
from config import (
    RAW_DATA_FILE,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    TARGET_COLUMN,
    RANDOM_STATE,
    TEST_SIZE,
    LOG_FORMAT,
    LOG_LEVEL,
    FIGURE_DPI,
    COLORS,
)

# Fix imports for features and pipeline to work with config
import importlib.util
spec = importlib.util.spec_from_file_location("features", Path(__file__).parent / "features.py")
features_module = importlib.util.module_from_spec(spec)

# Manually set config in features module namespace before loading
import sys
sys.modules['features'] = features_module

# Now load with config available
exec(open(Path(__file__).parent / "features.py").read().replace("from . import config", "import config"), features_module.__dict__)
FeatureEngineer = features_module.FeatureEngineer
FeatureSelector = features_module.FeatureSelector

# Similarly for pipeline
spec2 = importlib.util.spec_from_file_location("pipeline", Path(__file__).parent / "pipeline.py")
pipeline_module = importlib.util.module_from_spec(spec2)
sys.modules['pipeline'] = pipeline_module
exec(open(Path(__file__).parent / "pipeline.py").read().replace("from . import config", "import config"), pipeline_module.__dict__)
FraudDetectionPipeline = pipeline_module.FraudDetectionPipeline
compare_with_ensembles = pipeline_module.compare_with_ensembles

from sklearn.model_selection import train_test_split


def setup_logging(log_file=None):
    """Configure logging to file and console."""
    handlers = [logging.StreamHandler(sys.stdout)]
    
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL),
        format=LOG_FORMAT,
        handlers=handlers,
    )
    
    return logging.getLogger(__name__)


def load_data(filepath):
    """Load and perform initial data exploration."""
    logger = logging.getLogger(__name__)
    
    logger.info(f"Loading data from {filepath}")
    
    if not filepath.exists():
        logger.warning(f"Data file not found: {filepath}")
        logger.info("Creating synthetic dataset for demonstration...")
        df = create_synthetic_data()
        df.to_csv(filepath, index=False)
    else:
        df = pd.read_csv(filepath)
    
    logger.info(f"Dataset shape: {df.shape}")
    logger.info(f"Class distribution:\n{df[TARGET_COLUMN].value_counts()}")
    
    return df


def create_synthetic_data(n_samples=10000):
    """Create synthetic fraud dataset for demonstration."""
    np.random.seed(RANDOM_STATE)
    
    n_fraud = int(n_samples * 0.017)
    
    # Generate PCA-like features
    data = {f"V{i}": np.random.randn(n_samples) for i in range(1, 29)}
    data["Time"] = np.random.uniform(0, 172800, n_samples)
    data["Amount"] = np.abs(np.random.exponential(100, n_samples))
    data["Class"] = np.zeros(n_samples)
    
    # Add fraud patterns
    fraud_indices = np.random.choice(n_samples, n_fraud, replace=False)
    data["Class"][fraud_indices] = 1
    
    for idx in fraud_indices:
        data["V14"][idx] = np.random.randn() - 3
        data["V12"][idx] = np.random.randn() - 2
        data["V10"][idx] = np.random.randn() - 1.5
    
    return pd.DataFrame(data)


def run_eda(df, output_dir):
    """Run exploratory data analysis and save visualizations."""
    logger = logging.getLogger(__name__)
    logger.info("Running EDA...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Class distribution
    ax1 = axes[0, 0]
    df[TARGET_COLUMN].value_counts().plot(
        kind="bar", 
        color=[COLORS["legitimate"], COLORS["fraud"]],
        ax=ax1,
        edgecolor="black"
    )
    ax1.set_title("Class Distribution")
    ax1.set_yscale("log")
    
    # Amount distribution
    ax2 = axes[0, 1]
    df[df[TARGET_COLUMN] == 0]["Amount"].hist(
        bins=50, alpha=0.7, label="Legitimate", 
        color=COLORS["legitimate"], ax=ax2
    )
    df[df[TARGET_COLUMN] == 1]["Amount"].hist(
        bins=50, alpha=0.7, label="Fraud",
        color=COLORS["fraud"], ax=ax2
    )
    ax2.set_title("Amount Distribution")
    ax2.set_xlim(0, 2500)
    ax2.legend()
    
    # Time distribution
    ax3 = axes[1, 0]
    df[df[TARGET_COLUMN] == 0]["Time"].hist(
        bins=48, alpha=0.7, label="Legitimate",
        color=COLORS["legitimate"], ax=ax3
    )
    df[df[TARGET_COLUMN] == 1]["Time"].hist(
        bins=48, alpha=0.7, label="Fraud",
        color=COLORS["fraud"], ax=ax3
    )
    ax3.set_title("Time Distribution")
    ax3.legend()
    
    # Correlation with target
    ax4 = axes[1, 1]
    correlations = df.corr()[TARGET_COLUMN].drop(TARGET_COLUMN).abs().sort_values(ascending=False)
    correlations.head(10).plot(kind="barh", ax=ax4, color=COLORS["primary"])
    ax4.set_title("Top 10 Feature Correlations with Target")
    ax4.invert_yaxis()
    
    plt.tight_layout()
    
    eda_path = output_dir / "eda_visualizations.png"
    plt.savefig(eda_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()
    
    logger.info(f"EDA visualization saved to {eda_path}")
    
    return correlations


def train_model(model_type, X_train, y_train, X_test, y_test):
    """Train a single model and return results."""
    logger = logging.getLogger(__name__)
    logger.info(f"Training {model_type}...")
    
    pipeline = FraudDetectionPipeline(model_type=model_type)
    pipeline.fit(X_train, y_train, use_smote=True)
    
    # Evaluate
    metrics = pipeline.evaluate(X_test, y_test)
    
    # Error analysis
    errors = pipeline.error_analysis(X_test, y_test)
    
    # Threshold optimization
    optimal_thresh, thresh_df = pipeline.optimize_threshold(X_test, y_test)
    
    # Save model
    model_path = pipeline.save()
    
    return {
        "pipeline": pipeline,
        "metrics": metrics,
        "errors": errors,
        "optimal_threshold": optimal_thresh,
        "model_path": model_path,
    }


def plot_model_comparison(results, output_dir):
    """Create comparison visualizations for all models."""
    logger = logging.getLogger(__name__)
    logger.info("Creating model comparison plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    model_names = list(results.keys())
    
    # 1. Metrics comparison
    ax1 = axes[0, 0]
    metrics = ["accuracy", "precision", "recall", "f1"]
    x = np.arange(len(model_names))
    width = 0.2
    
    for i, metric in enumerate(metrics):
        values = [results[m]["metrics"][metric] for m in model_names]
        ax1.bar(x + i * width, values, width, label=metric.capitalize())
    
    ax1.set_ylabel("Score")
    ax1.set_title("Model Comparison: Classification Metrics")
    ax1.set_xticks(x + width * 1.5)
    ax1.set_xticklabels([m.replace("_", "\n") for m in model_names])
    ax1.legend(loc="lower right")
    ax1.set_ylim(0, 1.1)
    
    # 2. ROC-AUC comparison
    ax2 = axes[0, 1]
    roc_aucs = [results[m]["metrics"]["roc_auc"] for m in model_names]
    bars = ax2.barh(model_names, roc_aucs, color=COLORS["primary"])
    ax2.set_xlabel("ROC-AUC")
    ax2.set_title("ROC-AUC Comparison")
    ax2.set_xlim(0, 1.1)
    for bar, val in zip(bars, roc_aucs):
        ax2.text(val + 0.02, bar.get_y() + bar.get_height()/2, 
                f"{val:.3f}", va="center")
    
    # 3. False Negative Rate (critical metric)
    ax3 = axes[1, 0]
    fn_rates = [results[m]["metrics"]["false_negative_rate"] for m in model_names]
    bars = ax3.barh(model_names, fn_rates, color=COLORS["fraud"])
    ax3.set_xlabel("False Negative Rate")
    ax3.set_title("False Negative Rate (Lower is Better)")
    for bar, val in zip(bars, fn_rates):
        ax3.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center")
    
    # 4. Summary table
    ax4 = axes[1, 1]
    ax4.axis("off")
    
    table_data = []
    for name in model_names:
        m = results[name]["metrics"]
        table_data.append([
            name.replace("_", " ").title()[:20],
            f"{m['precision']:.3f}",
            f"{m['recall']:.3f}",
            f"{m['f1']:.3f}",
            f"{m['roc_auc']:.3f}",
        ])
    
    table = ax4.table(
        cellText=table_data,
        colLabels=["Model", "Precision", "Recall", "F1", "ROC-AUC"],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)
    ax4.set_title("Performance Summary", y=0.8)
    
    plt.tight_layout()
    
    comparison_path = output_dir / "model_comparison.png"
    plt.savefig(comparison_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()
    
    logger.info(f"Comparison plot saved to {comparison_path}")


def main():
    """Main training entry point."""
    parser = argparse.ArgumentParser(
        description="Train fraud detection models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python train.py --model logistic_regression
    python train.py --model all
    python train.py --model decision_tree --no-smote
        """
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["logistic_regression", "svm", "decision_tree", "all"],
        default="all",
        help="Model type to train (default: all)",
    )
    parser.add_argument(
        "--no-smote",
        action="store_true",
        help="Disable SMOTE resampling",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Path to log file",
    )
    
    args = parser.parse_args()
    
    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = args.log_file or MODELS_DIR / f"training_{timestamp}.log"
    logger = setup_logging(log_file)
    
    logger.info("=" * 60)
    logger.info("FRAUD DETECTION MODEL TRAINING")
    logger.info("=" * 60)
    logger.info(f"Model(s): {args.model}")
    logger.info(f"SMOTE: {not args.no_smote}")
    
    # Load data
    df = load_data(RAW_DATA_FILE)
    
    # Run EDA
    correlations = run_eda(df, MODELS_DIR)
    
    # Feature Engineering
    logger.info("Applying feature engineering...")
    feature_engineer = FeatureEngineer()
    df_engineered = feature_engineer.fit_transform(df)
    logger.info(f"Created {feature_engineer.n_features_created_} new features")
    
    # Save engineered features
    engineered_path = PROCESSED_DATA_DIR / "features_engineered.csv"
    df_engineered.to_csv(engineered_path, index=False)
    logger.info(f"Engineered features saved to {engineered_path}")
    
    # Feature Selection
    logger.info("Running feature selection...")
    feature_cols = [c for c in df_engineered.columns if c != TARGET_COLUMN]
    X = df_engineered[feature_cols]
    y = df_engineered[TARGET_COLUMN]
    
    feature_selector = FeatureSelector(n_features=25)
    feature_selector.fit(X, y)
    X_selected = feature_selector.transform(X)
    
    logger.info(feature_selector.get_selection_report())
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    
    logger.info(f"Training set: {len(X_train)} samples")
    logger.info(f"Test set: {len(X_test)} samples")
    
    # Save processed data
    train_df = X_train.copy()
    train_df[TARGET_COLUMN] = y_train.values
    train_df.to_csv(PROCESSED_DATA_DIR / "train.csv", index=False)
    
    test_df = X_test.copy()
    test_df[TARGET_COLUMN] = y_test.values
    test_df.to_csv(PROCESSED_DATA_DIR / "test.csv", index=False)
    
    logger.info("Processed data saved to data/processed/")
    
    # Train models
    models_to_train = (
        ["logistic_regression", "svm", "decision_tree"]
        if args.model == "all"
        else [args.model]
    )
    
    results = {}
    for model_type in models_to_train:
        results[model_type] = train_model(
            model_type, X_train, y_train, X_test, y_test
        )
    
    # Ensemble comparison (if decision tree was trained)
    if "decision_tree" in results:
        dt_pipeline = results["decision_tree"]["pipeline"]
        if dt_pipeline.grid_search:
            X_train_scaled = dt_pipeline.scaler.transform(X_train)
            X_test_scaled = dt_pipeline.scaler.transform(X_test)
            
            ensemble_results = compare_with_ensembles(
                X_train_scaled, y_train,
                X_test_scaled, y_test,
                dt_pipeline.grid_search.best_params_
            )
            results["ensemble_comparison"] = ensemble_results
    
    # Create comparison plots
    if len(results) > 1:
        # Filter out non-model results
        model_results = {k: v for k, v in results.items() if k != "ensemble_comparison"}
        plot_model_comparison(model_results, MODELS_DIR)
    
    # Final summary
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)
    
    best_model = max(
        [k for k in results.keys() if k != "ensemble_comparison"],
        key=lambda k: results[k]["metrics"]["f1"]
    )
    best_f1 = results[best_model]["metrics"]["f1"]
    
    logger.info(f"Best model: {best_model}")
    logger.info(f"Best F1 Score: {best_f1:.4f}")
    logger.info(f"\nModels saved to: {MODELS_DIR}")
    
    return results


if __name__ == "__main__":
    main()
