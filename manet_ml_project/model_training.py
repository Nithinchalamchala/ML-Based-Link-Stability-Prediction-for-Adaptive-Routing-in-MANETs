"""
model_training.py - Random Forest Link Stability Prediction Model

Trains a RandomForestClassifier to predict whether a wireless link will remain
stable over the next K timesteps. Reports accuracy, precision, recall, and
confusion matrix. Saves the trained model for use in routing.
"""

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    confusion_matrix, classification_report
)


# Feature columns used by the model
FEATURE_COLS = ['distance', 'relative_speed', 'signal_strength',
                'link_duration', 'node_degree',
                'movement_angle', 'link_break_count',
                'degree_difference', 'distance_change_rate']


def train_model(dataset_path="results/dataset.csv",
                model_save_path="results/rf_model.joblib",
                test_size=0.2, random_state=42, verbose=True):
    """
    Train a Random Forest classifier for link stability prediction.

    Args:
        dataset_path: Path to the generated CSV dataset
        model_save_path: Path to save the trained model
        test_size: Fraction of data for testing
        random_state: Random seed for reproducibility
        verbose: Print detailed results

    Returns:
        tuple: (trained_model, accuracy, results_dict)
    """
    if verbose:
        print("\n" + "=" * 60)
        print("  MACHINE LEARNING MODEL TRAINING")
        print("=" * 60)

    # Load dataset
    df = pd.read_csv(dataset_path)
    if verbose:
        print(f"\n[Model] Loaded dataset: {len(df)} samples")
        print(f"  Features: {FEATURE_COLS}")
        print(f"  Label distribution: {dict(df['label'].value_counts())}")

    X = df[FEATURE_COLS].values
    y = df['label'].values

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    if verbose:
        print(f"  Training samples: {len(X_train)}")
        print(f"  Testing samples:  {len(X_test)}")

    # Train Random Forest
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    conf_matrix = confusion_matrix(y_test, y_pred)

    results = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'confusion_matrix': conf_matrix
    }

    if verbose:
        print(f"\n{'─' * 40}")
        print(f"  MODEL PERFORMANCE RESULTS")
        print(f"{'─' * 40}")
        print(f"  Accuracy:  {accuracy:.4f}  ({accuracy*100:.1f}%)")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"\n  Confusion Matrix:")
        print(f"    Predicted:   0     1")
        print(f"    Actual 0: {conf_matrix[0][0]:5d} {conf_matrix[0][1]:5d}")
        print(f"    Actual 1: {conf_matrix[1][0]:5d} {conf_matrix[1][1]:5d}")
        print(f"\n  Classification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))

        # Feature importance
        importances = model.feature_importances_
        print(f"  Feature Importances:")
        for feat, imp in sorted(zip(FEATURE_COLS, importances),
                                 key=lambda x: x[1], reverse=True):
            bar = '█' * int(imp * 40)
            print(f"    {feat:20s} {imp:.4f} {bar}")

    # Save model
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    joblib.dump(model, model_save_path)
    if verbose:
        print(f"\n[Model] Saved trained model to: {model_save_path}")

    return model, accuracy, results
