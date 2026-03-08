"""
model_comparison.py - Multi-Model Comparison for Link Stability Prediction

Trains and compares 5 different ML models on the same dataset:
    - Random Forest
    - Gradient Boosting
    - Support Vector Machine (RBF kernel)
    - Logistic Regression
    - K-Nearest Neighbors

Generates comparison table, bar charts, and saves results.
"""

import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

from model_training import FEATURE_COLS


def compare_models(dataset_path="results/dataset.csv",
                   output_dir="results/model_comparison",
                   test_size=0.2, random_state=42, verbose=True):
    """
    Train and compare multiple ML models for link stability prediction.

    Args:
        dataset_path: Path to the dataset CSV
        output_dir: Directory to save comparison results
        test_size: Test split fraction
        random_state: Random seed
        verbose: Print progress

    Returns:
        dict: Model names -> performance metrics
    """
    if verbose:
        print("\n" + "=" * 60)
        print("  MULTI-MODEL COMPARISON")
        print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)

    # Load dataset
    df = pd.read_csv(dataset_path)
    X = df[FEATURE_COLS].values
    y = df['label'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Scale features for SVM and Logistic Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    if verbose:
        print(f"\n  Dataset: {len(df)} samples, {len(FEATURE_COLS)} features")
        print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

    # Define models
    models = {
        'Random Forest': (
            RandomForestClassifier(n_estimators=100, max_depth=15,
                                   min_samples_split=5, min_samples_leaf=2,
                                   random_state=random_state, n_jobs=-1),
            False  # No scaling needed
        ),
        'Gradient Boosting': (
            GradientBoostingClassifier(n_estimators=100, max_depth=5,
                                       learning_rate=0.1,
                                       random_state=random_state),
            False
        ),
        'SVM (RBF)': (
            SVC(kernel='rbf', C=1.0, gamma='scale',
                probability=True, random_state=random_state),
            True  # Needs scaling
        ),
        'Logistic Regression': (
            LogisticRegression(max_iter=1000, random_state=random_state),
            True
        ),
        'KNN (k=5)': (
            KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
            True
        )
    }

    results = {}

    for name, (model, needs_scaling) in models.items():
        if verbose:
            print(f"\n  Training {name}...", end=" ")

        if needs_scaling:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, n_jobs=-1)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, n_jobs=-1)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()

        results[name] = {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'CV Mean': cv_mean,
            'CV Std': cv_std
        }

        if verbose:
            print(f"Acc={acc:.4f}, F1={f1:.4f}, CV={cv_mean:.4f}±{cv_std:.4f}")

    # Print comparison table
    if verbose:
        print(f"\n{'─' * 75}")
        print(f"  {'Model':<22} {'Accuracy':>10} {'Precision':>10} "
              f"{'Recall':>8} {'F1':>8} {'CV(5-fold)':>12}")
        print(f"  {'─' * 72}")
        for name, metrics in results.items():
            print(f"  {name:<22} {metrics['Accuracy']:>10.4f} "
                  f"{metrics['Precision']:>10.4f} {metrics['Recall']:>8.4f} "
                  f"{metrics['F1-Score']:>8.4f} "
                  f"{metrics['CV Mean']:>6.4f}±{metrics['CV Std']:.4f}")

    # Save comparison CSV
    rows = []
    for name, metrics in results.items():
        row = {'Model': name}
        row.update(metrics)
        rows.append(row)
    comparison_df = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, 'model_comparison.csv')
    comparison_df.to_csv(csv_path, index=False)

    # Generate comparison plots
    _generate_comparison_charts(results, output_dir)

    if verbose:
        print(f"\n[Model Comparison] Results saved to: {output_dir}")

    return results


def _generate_comparison_charts(results, output_dir):
    """Generate bar charts comparing model performance."""
    model_names = list(results.keys())
    short_names = ['RF', 'GB', 'SVM', 'LR', 'KNN']

    metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63', '#9C27B0']

    # 1. Grouped bar chart of all metrics
    fig, ax = plt.subplots(figsize=(12, 7))
    x = np.arange(len(metrics_to_plot))
    width = 0.15

    for idx, (name, short) in enumerate(zip(model_names, short_names)):
        values = [results[name][m] for m in metrics_to_plot]
        bars = ax.bar(x + idx * width, values, width, label=short,
                      color=colors[idx], edgecolor='white', linewidth=0.5)

    ax.set_xlabel('Metric', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Multi-Model Performance Comparison', fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(metrics_to_plot, fontsize=11)
    ax.legend(loc='lower right', fontsize=10, framealpha=0.9)
    ax.set_ylim(0, 1.05)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'model_comparison_grouped.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 2. Accuracy ranking horizontal bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    accuracies = [(name, results[name]['Accuracy']) for name in model_names]
    accuracies.sort(key=lambda x: x[1])

    names_sorted = [a[0] for a in accuracies]
    vals_sorted = [a[1] for a in accuracies]
    color_map = {n: c for n, c in zip(model_names, colors)}
    bar_colors = [color_map[n] for n in names_sorted]

    bars = ax.barh(names_sorted, vals_sorted, color=bar_colors,
                   edgecolor='white', linewidth=1.5, height=0.6)

    for bar, val in zip(bars, vals_sorted):
        ax.text(val + 0.005, bar.get_y() + bar.get_height()/2,
                f'{val:.4f}', va='center', fontweight='bold', fontsize=11)

    ax.set_xlabel('Accuracy', fontsize=12, fontweight='bold')
    ax.set_title('Model Accuracy Ranking', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlim(0, max(vals_sorted) * 1.12)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'accuracy_ranking.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 3. Cross-validation comparison with error bars
    fig, ax = plt.subplots(figsize=(10, 5))
    cv_means = [results[n]['CV Mean'] for n in model_names]
    cv_stds = [results[n]['CV Std'] for n in model_names]

    ax.bar(short_names, cv_means, yerr=cv_stds, color=colors,
           edgecolor='white', linewidth=1.5, capsize=8, error_kw={'linewidth': 2})

    for idx, (mean, std) in enumerate(zip(cv_means, cv_stds)):
        ax.text(idx, mean + std + 0.01, f'{mean:.4f}',
                ha='center', fontweight='bold', fontsize=11)

    ax.set_xlabel('Model', fontsize=12, fontweight='bold')
    ax.set_ylabel('CV Accuracy', fontsize=12, fontweight='bold')
    ax.set_title('5-Fold Cross-Validation Comparison', fontsize=14, fontweight='bold', pad=15)
    ax.set_ylim(0, 1.05)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'cv_comparison.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"  Comparison charts saved to: {output_dir}")


if __name__ == "__main__":
    compare_models()
