"""
ml_visualizations.py - Publication-Quality ML Analysis Plots

Generates comprehensive ML analysis visualizations:
    - Confusion Matrix Heatmap
    - ROC Curve with AUC Score
    - Precision-Recall Curve with AP Score
    - Learning Curves (training size vs accuracy)
    - Feature Importance Horizontal Bar Chart
"""

import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score
)

from model_training import FEATURE_COLS


def generate_ml_visualizations(dataset_path="results/dataset.csv",
                                output_dir="results/ml_analysis",
                                test_size=0.2, random_state=42, verbose=True):
    """
    Generate all ML analysis visualizations.

    Args:
        dataset_path: Path to the dataset CSV
        output_dir: Directory to save plots
        test_size: Test split fraction
        random_state: Random seed
        verbose: Print progress

    Returns:
        dict with model performance info
    """
    if verbose:
        print("\n" + "=" * 60)
        print("  ML ANALYSIS VISUALIZATIONS")
        print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)

    # Load and split data
    df = pd.read_csv(dataset_path)
    X = df[FEATURE_COLS].values
    y = df['label'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Train model
    model = RandomForestClassifier(
        n_estimators=100, max_depth=15,
        min_samples_split=5, min_samples_leaf=2,
        random_state=random_state, n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    if verbose:
        print(f"\n  Dataset: {len(df)} samples")
        print(f"  Generating visualizations...")

    # 1. Confusion Matrix Heatmap
    _plot_confusion_matrix(y_test, y_pred, output_dir, verbose)

    # 2. ROC Curve
    _plot_roc_curve(y_test, y_proba, output_dir, verbose)

    # 3. Precision-Recall Curve
    _plot_pr_curve(y_test, y_proba, output_dir, verbose)

    # 4. Learning Curves
    _plot_learning_curves(X_train, y_train, output_dir, random_state, verbose)

    # 5. Feature Importance
    _plot_feature_importance(model, output_dir, verbose)

    if verbose:
        print(f"\n[ML Viz] All plots saved to: {output_dir}")

    return {'output_dir': output_dir}


def _plot_confusion_matrix(y_test, y_pred, output_dir, verbose):
    """Generate confusion matrix heatmap."""
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(7, 6))

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Unstable (0)', 'Stable (1)'],
                yticklabels=['Unstable (0)', 'Stable (1)'],
                ax=ax, linewidths=2, linecolor='white',
                annot_kws={'size': 18, 'fontweight': 'bold'},
                cbar_kws={'shrink': 0.8})

    ax.set_xlabel('Predicted Label', fontsize=13, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=13, fontweight='bold')
    ax.set_title('Confusion Matrix — Link Stability Prediction',
                 fontsize=14, fontweight='bold', pad=15)

    # Add accuracy annotation
    total = cm.sum()
    correct = cm[0][0] + cm[1][1]
    accuracy = correct / total
    ax.text(0.5, -0.12, f'Overall Accuracy: {accuracy:.1%}  |  '
            f'Total Samples: {total}',
            transform=ax.transAxes, ha='center', fontsize=11,
            style='italic', color='#555')

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'confusion_matrix.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    if verbose:
        print(f"  ✓ Confusion matrix heatmap")


def _plot_roc_curve(y_test, y_proba, output_dir, verbose):
    """Generate ROC curve with AUC score."""
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(8, 7))

    # Fill under curve
    ax.fill_between(fpr, tpr, alpha=0.15, color='#2196F3')
    ax.plot(fpr, tpr, color='#2196F3', linewidth=2.5,
            label=f'Random Forest (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5,
            label='Random Classifier (AUC = 0.5)')

    ax.set_xlabel('False Positive Rate', fontsize=13, fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontsize=13, fontweight='bold')
    ax.set_title('ROC Curve — Link Stability Prediction',
                 fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='lower right', fontsize=12, framealpha=0.9)
    ax.grid(alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])

    # AUC annotation box
    ax.annotate(f'AUC = {roc_auc:.4f}',
                xy=(0.4, 0.6),
                fontsize=20, fontweight='bold', color='#1565C0',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='#E3F2FD',
                          edgecolor='#2196F3', alpha=0.9))

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'roc_curve.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    if verbose:
        print(f"  ✓ ROC curve (AUC = {roc_auc:.4f})")


def _plot_pr_curve(y_test, y_proba, output_dir, verbose):
    """Generate Precision-Recall curve with AP score."""
    precision, recall, thresholds = precision_recall_curve(y_test, y_proba)
    ap_score = average_precision_score(y_test, y_proba)

    fig, ax = plt.subplots(figsize=(8, 7))

    ax.fill_between(recall, precision, alpha=0.15, color='#4CAF50')
    ax.plot(recall, precision, color='#4CAF50', linewidth=2.5,
            label=f'Random Forest (AP = {ap_score:.4f})')

    # Baseline
    baseline = y_test.sum() / len(y_test)
    ax.axhline(y=baseline, color='#999', linestyle='--', linewidth=1,
               label=f'Baseline (P = {baseline:.3f})')

    ax.set_xlabel('Recall', fontsize=13, fontweight='bold')
    ax.set_ylabel('Precision', fontsize=13, fontweight='bold')
    ax.set_title('Precision-Recall Curve — Link Stability Prediction',
                 fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='lower left', fontsize=12, framealpha=0.9)
    ax.grid(alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([0, 1.05])

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'precision_recall_curve.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    if verbose:
        print(f"  ✓ Precision-Recall curve (AP = {ap_score:.4f})")


def _plot_learning_curves(X_train, y_train, output_dir, random_state, verbose):
    """Generate learning curves (training size vs accuracy)."""
    model = RandomForestClassifier(
        n_estimators=100, max_depth=15,
        min_samples_split=5, min_samples_leaf=2,
        random_state=random_state, n_jobs=-1
    )

    train_sizes_frac = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    train_sizes, train_scores, val_scores = learning_curve(
        model, X_train, y_train,
        train_sizes=train_sizes_frac,
        cv=5, scoring='accuracy', n_jobs=-1
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                    alpha=0.15, color='#2196F3')
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                    alpha=0.15, color='#E91E63')

    ax.plot(train_sizes, train_mean, 'o-', color='#2196F3',
            linewidth=2, markersize=7, label='Training Score')
    ax.plot(train_sizes, val_mean, 'o-', color='#E91E63',
            linewidth=2, markersize=7, label='Validation Score')

    ax.set_xlabel('Training Set Size', fontsize=12, fontweight='bold')
    ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax.set_title('Learning Curves — Random Forest',
                 fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='lower right', fontsize=11, framealpha=0.9)
    ax.grid(alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    # Final score annotation
    ax.annotate(f'Final: {val_mean[-1]:.4f}',
                xy=(train_sizes[-1], val_mean[-1]),
                xytext=(train_sizes[-1] * 0.8, val_mean[-1] - 0.04),
                fontsize=11, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#E91E63', lw=2),
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#FCE4EC',
                          edgecolor='#E91E63', alpha=0.9))

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'learning_curves.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    if verbose:
        print(f"  ✓ Learning curves")


def _plot_feature_importance(model, output_dir, verbose):
    """Generate feature importance horizontal bar chart."""
    importances = model.feature_importances_
    indices = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(10, 7))

    # Color gradient based on importance
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(FEATURE_COLS)))
    sorted_colors = colors[np.argsort(np.argsort(importances))]

    bars = ax.barh(range(len(FEATURE_COLS)),
                   importances[indices],
                   color=sorted_colors[indices],
                   edgecolor='white', linewidth=1.5, height=0.7)

    feature_labels = {
        'distance': 'Distance',
        'relative_speed': 'Relative Speed',
        'signal_strength': 'Signal Strength',
        'link_duration': 'Link Duration',
        'node_degree': 'Avg Node Degree',
        'movement_angle': 'Movement Angle ★',
        'link_break_count': 'Link Break Count ★',
        'degree_difference': 'Degree Difference ★',
        'distance_change_rate': 'Distance Change Rate ★'
    }

    labels = [feature_labels.get(FEATURE_COLS[i], FEATURE_COLS[i]) for i in indices]
    ax.set_yticks(range(len(FEATURE_COLS)))
    ax.set_yticklabels(labels, fontsize=11)

    # Add value labels
    for bar, val in zip(bars, importances[indices]):
        ax.text(val + 0.003, bar.get_y() + bar.get_height()/2,
                f'{val:.4f} ({val*100:.1f}%)',
                va='center', fontsize=10, fontweight='bold')

    ax.set_xlabel('Feature Importance (Gini)', fontsize=12, fontweight='bold')
    ax.set_title('Feature Importance — Random Forest\n(★ = New Features)',
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_xlim(0, max(importances) * 1.25)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'feature_importance.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    if verbose:
        print(f"  ✓ Feature importance chart")


if __name__ == "__main__":
    generate_ml_visualizations()
