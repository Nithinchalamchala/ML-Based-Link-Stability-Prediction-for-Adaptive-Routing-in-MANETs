"""
main.py - Entry Point for ML-Based Link Stability Prediction in MANETs

Orchestrates the complete pipeline:
    1. Run MANET simulation with Random Waypoint mobility
    2. Generate feature dataset from link history (9 features)
    3. Train Random Forest link stability prediction model
    4. Evaluate baseline vs. ML-based routing across multiple rounds
    5. Generate ML analysis visualizations (ROC, PR, confusion matrix)
    6. Run multi-model comparison (RF, GB, SVM, LR, KNN)
    7. Hyperparameter tuning with GridSearchCV
    8. Generate network topology visualizations
    9. Run scalability analysis across parameter sweeps

Usage:
    python main.py              # Full pipeline
    python main.py --quick      # Steps 1-5 only (faster)
    python dashboard/app.py     # Launch web dashboard (separate)
"""

import os
import sys
import time

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from simulation import MANETSimulation
from dataset_generator import generate_dataset
from model_training import train_model
from evaluation import evaluate_routing


def main():
    """Run the complete ML-based MANET routing pipeline."""
    print("╔" + "═" * 62 + "╗")
    print("║  ML-Based Link Stability Prediction for Adaptive Routing   ║")
    print("║              in Mobile Ad Hoc Networks (MANETs)            ║")
    print("║                    ── Extended Edition ──                   ║")
    print("╚" + "═" * 62 + "╝")
    print()

    quick_mode = '--quick' in sys.argv
    start_time = time.time()

    # Set working directory to project root
    project_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(project_dir)

    # ── Step 1: Run MANET Simulation ──────────────────────────────────
    print("━" * 60)
    print("  STEP 1: MANET SIMULATION")
    print("━" * 60)

    sim = MANETSimulation(
        num_nodes=30,
        area_size=500.0,
        comm_range=100.0,
        num_timesteps=200,
        seed=42
    )
    sim.run(verbose=True)

    # ── Step 2: Generate Dataset ──────────────────────────────────────
    print("\n" + "━" * 60)
    print("  STEP 2: DATASET GENERATION (9 Features)")
    print("━" * 60)

    dataset_path = os.path.join("results", "dataset.csv")
    df = generate_dataset(sim, K=5, output_path=dataset_path, verbose=True)

    # ── Step 3: Train ML Model ────────────────────────────────────────
    print("\n" + "━" * 60)
    print("  STEP 3: ML MODEL TRAINING")
    print("━" * 60)

    model_path = os.path.join("results", "rf_model.joblib")
    model, accuracy, model_results = train_model(
        dataset_path=dataset_path,
        model_save_path=model_path,
        verbose=True
    )

    # ── Step 4: Evaluate Routing Approaches ───────────────────────────
    print("\n" + "━" * 60)
    print("  STEP 4: ROUTING EVALUATION")
    print("━" * 60)

    eval_results = evaluate_routing(
        num_rounds=10,
        packets_per_round=20,
        model_path=model_path,
        output_dir="results",
        verbose=True
    )

    # ── Step 5: ML Analysis Visualizations ────────────────────────────
    print("\n" + "━" * 60)
    print("  STEP 5: ML ANALYSIS VISUALIZATIONS")
    print("━" * 60)

    from ml_visualizations import generate_ml_visualizations
    generate_ml_visualizations(
        dataset_path=dataset_path,
        output_dir="results/ml_analysis",
        verbose=True
    )

    if quick_mode:
        elapsed = time.time() - start_time
        print(f"\n{'━' * 60}")
        print(f"  Quick pipeline completed in {elapsed:.1f} seconds")
        print(f"{'━' * 60}")
        _print_outputs(quick=True)
        return

    # ── Step 6: Multi-Model Comparison ────────────────────────────────
    print("\n" + "━" * 60)
    print("  STEP 6: MULTI-MODEL COMPARISON")
    print("━" * 60)

    from model_comparison import compare_models
    compare_models(
        dataset_path=dataset_path,
        output_dir="results/model_comparison",
        verbose=True
    )

    # ── Step 7: Hyperparameter Tuning ─────────────────────────────────
    print("\n" + "━" * 60)
    print("  STEP 7: HYPERPARAMETER TUNING")
    print("━" * 60)

    from hyperparameter_tuning import tune_hyperparameters
    tune_hyperparameters(
        dataset_path=dataset_path,
        output_dir="results/hyperparameter_tuning",
        verbose=True
    )

    # ── Step 8: Network Topology Visualization ────────────────────────
    print("\n" + "━" * 60)
    print("  STEP 8: NETWORK TOPOLOGY VISUALIZATION")
    print("━" * 60)

    from network_visualization import generate_network_visualizations
    generate_network_visualizations(
        model_path=model_path,
        output_dir="results/network_viz",
        verbose=True
    )

    # ── Step 9: Scalability Analysis ──────────────────────────────────
    print("\n" + "━" * 60)
    print("  STEP 9: SCALABILITY ANALYSIS")
    print("━" * 60)

    from scalability_analysis import run_scalability_analysis
    run_scalability_analysis(
        output_dir="results/scalability",
        num_rounds=3,
        packets_per_round=15,
        verbose=True
    )

    # ── Summary ───────────────────────────────────────────────────────
    elapsed = time.time() - start_time
    print(f"\n{'━' * 60}")
    print(f"  Full pipeline completed in {elapsed:.1f} seconds")
    print(f"{'━' * 60}")
    _print_outputs(quick=False)


def _print_outputs(quick=False):
    """Print summary of generated outputs."""
    print(f"\n  Output files:")
    print(f"    ├── results/dataset.csv")
    print(f"    ├── results/rf_model.joblib")
    print(f"    ├── results/metrics.csv")
    print(f"    ├── results/graphs/")
    print(f"    │   ├── pdr_comparison.png")
    print(f"    │   ├── route_breaks_comparison.png")
    print(f"    │   ├── delay_comparison.png")
    print(f"    │   └── path_lifetime_comparison.png")
    print(f"    ├── results/ml_analysis/")
    print(f"    │   ├── confusion_matrix.png")
    print(f"    │   ├── roc_curve.png")
    print(f"    │   ├── precision_recall_curve.png")
    print(f"    │   ├── learning_curves.png")
    print(f"    │   └── feature_importance.png")

    if not quick:
        print(f"    ├── results/model_comparison/")
        print(f"    │   ├── model_comparison_grouped.png")
        print(f"    │   ├── accuracy_ranking.png")
        print(f"    │   └── cv_comparison.png")
        print(f"    ├── results/hyperparameter_tuning/")
        print(f"    │   ├── validation_curve_n_estimators.png")
        print(f"    │   ├── validation_curve_max_depth.png")
        print(f"    │   └── validation_curve_min_samples_split.png")
        print(f"    ├── results/network_viz/")
        print(f"    │   ├── topology_t0.png ... topology_t150.png")
        print(f"    │   └── topology_evolution.png")
        print(f"    └── results/scalability/")
        print(f"        ├── scalability_overview.png")
        print(f"        └── [parameter]_[metric].png")

    print(f"\n  To launch the web dashboard:")
    print(f"    python dashboard/app.py")
    print(f"    Then open http://localhost:5000")
    print()


if __name__ == "__main__":
    main()
