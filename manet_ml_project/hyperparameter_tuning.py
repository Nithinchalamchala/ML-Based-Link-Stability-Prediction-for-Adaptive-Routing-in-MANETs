"""
hyperparameter_tuning.py - GridSearchCV Hyperparameter Optimization

Uses GridSearchCV to systematically find the optimal Random Forest
hyperparameters for link stability prediction. Generates validation
curves showing how each parameter affects model performance.
"""

import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, validation_curve, train_test_split
from sklearn.ensemble import RandomForestClassifier

from model_training import FEATURE_COLS


def tune_hyperparameters(dataset_path="results/dataset.csv",
                         output_dir="results/hyperparameter_tuning",
                         random_state=42, verbose=True):
    """
    Perform GridSearchCV to find optimal Random Forest hyperparameters.

    Args:
        dataset_path: Path to the dataset CSV
        output_dir: Directory to save tuning results
        random_state: Random seed
        verbose: Print progress

    Returns:
        dict: Best parameters and cross-validation results
    """
    if verbose:
        print("\n" + "=" * 60)
        print("  HYPERPARAMETER TUNING (GridSearchCV)")
        print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)

    # Load dataset
    df = pd.read_csv(dataset_path)
    X = df[FEATURE_COLS].values
    y = df['label'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    if verbose:
        print(f"\n  Dataset: {len(df)} samples, Training: {len(X_train)}")

    # Define parameter grid
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, 15, 20, None],
        'min_samples_split': [2, 5, 10],
    }

    if verbose:
        total_combos = 1
        for values in param_grid.values():
            total_combos *= len(values)
        print(f"  Grid: {total_combos} parameter combinations × 5 folds")
        print(f"  Parameters: {list(param_grid.keys())}")

    # Run GridSearchCV
    rf = RandomForestClassifier(
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1
    )

    grid_search = GridSearchCV(
        rf, param_grid, cv=5, scoring='accuracy',
        n_jobs=-1, verbose=1 if verbose else 0,
        return_train_score=True
    )
    grid_search.fit(X_train, y_train)

    # Results
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_
    test_score = grid_search.score(X_test, y_test)

    if verbose:
        print(f"\n{'─' * 50}")
        print(f"  BEST PARAMETERS FOUND")
        print(f"{'─' * 50}")
        for param, value in best_params.items():
            print(f"  {param}: {value}")
        print(f"\n  Best CV Accuracy:   {best_score:.4f} ({best_score*100:.1f}%)")
        print(f"  Test Set Accuracy:  {test_score:.4f} ({test_score*100:.1f}%)")

    # Save GridSearch results
    cv_results_df = pd.DataFrame(grid_search.cv_results_)
    cv_results_df = cv_results_df.sort_values('rank_test_score')
    cols_to_save = ['params', 'mean_test_score', 'std_test_score',
                    'mean_train_score', 'rank_test_score']
    cv_results_df[cols_to_save].to_csv(
        os.path.join(output_dir, 'grid_search_results.csv'), index=False)

    # Generate validation curves
    _generate_validation_curves(X_train, y_train, output_dir, random_state, verbose)

    # Save summary
    summary = {
        'best_params': best_params,
        'best_cv_score': best_score,
        'test_score': test_score
    }

    if verbose:
        print(f"\n[Tuning] Results saved to: {output_dir}")

    return summary


def _generate_validation_curves(X_train, y_train, output_dir, random_state, verbose):
    """Generate validation curves for key hyperparameters."""
    if verbose:
        print(f"\n  Generating validation curves...")

    params_config = [
        ('n_estimators', [25, 50, 75, 100, 150, 200, 300],
         'Number of Trees', {'max_depth': 15, 'min_samples_split': 5}),
        ('max_depth', [3, 5, 7, 10, 15, 20, 25],
         'Max Depth', {'n_estimators': 100, 'min_samples_split': 5}),
        ('min_samples_split', [2, 3, 5, 7, 10, 15, 20],
         'Min Samples Split', {'n_estimators': 100, 'max_depth': 15}),
    ]

    colors = {'train': '#2196F3', 'test': '#E91E63'}

    for param_name, param_range, xlabel, fixed_params in params_config:
        if verbose:
            print(f"    Curve for {param_name}...")

        rf = RandomForestClassifier(
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
            **fixed_params
        )

        train_scores, test_scores = validation_curve(
            rf, X_train, y_train,
            param_name=param_name,
            param_range=param_range,
            cv=5, scoring='accuracy',
            n_jobs=-1
        )

        train_mean = train_scores.mean(axis=1)
        train_std = train_scores.std(axis=1)
        test_mean = test_scores.mean(axis=1)
        test_std = test_scores.std(axis=1)

        fig, ax = plt.subplots(figsize=(9, 6))

        ax.fill_between(range(len(param_range)),
                        train_mean - train_std, train_mean + train_std,
                        alpha=0.15, color=colors['train'])
        ax.fill_between(range(len(param_range)),
                        test_mean - test_std, test_mean + test_std,
                        alpha=0.15, color=colors['test'])

        ax.plot(range(len(param_range)), train_mean, 'o-',
                color=colors['train'], linewidth=2,
                markersize=7, label='Training Score')
        ax.plot(range(len(param_range)), test_mean, 'o-',
                color=colors['test'], linewidth=2,
                markersize=7, label='Validation Score')

        ax.set_xticks(range(len(param_range)))
        ax.set_xticklabels([str(v) for v in param_range], fontsize=10)
        ax.set_xlabel(xlabel, fontsize=12, fontweight='bold')
        ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
        ax.set_title(f'Validation Curve — {xlabel}',
                     fontsize=14, fontweight='bold', pad=15)
        ax.legend(loc='lower right', fontsize=11, framealpha=0.9)
        ax.grid(alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)

        # Mark best point
        best_idx = np.argmax(test_mean)
        ax.annotate(f'Best: {test_mean[best_idx]:.4f}\n({param_name}={param_range[best_idx]})',
                    xy=(best_idx, test_mean[best_idx]),
                    xytext=(best_idx + 0.5, test_mean[best_idx] - 0.03),
                    fontsize=10, fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color='#4CAF50', lw=2),
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='#E8F5E9',
                              edgecolor='#4CAF50', alpha=0.9))

        plt.tight_layout()
        fig.savefig(os.path.join(output_dir, f'validation_curve_{param_name}.png'),
                    dpi=150, bbox_inches='tight')
        plt.close(fig)

    print(f"  Validation curves saved to: {output_dir}")


if __name__ == "__main__":
    tune_hyperparameters()
