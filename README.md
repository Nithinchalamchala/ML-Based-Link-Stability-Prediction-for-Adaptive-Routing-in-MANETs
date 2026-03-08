# ML-Based Link Stability Prediction for Adaptive Routing in MANETs

A machine learning approach to improve routing reliability in Mobile Ad Hoc Networks by predicting link stability and integrating predictions into path selection.

---

## Overview

Traditional MANET routing protocols (AODV, DSR, OLSR) select shortest paths based on hop count, ignoring link quality. In mobile scenarios, these paths frequently break as nodes move apart, causing packet loss and route re-discovery overhead.

This project trains a Random Forest classifier on simulation-derived features to predict whether a wireless link will remain active in the near future. Stability predictions are integrated into Dijkstra's algorithm as edge weights, causing the router to prefer paths composed of stable links -- even if they are longer.

**Key result**: ML-based routing delivers 15.6% more packets, reduces route breaks by 32.3%, and extends path lifetimes by 35.3% compared to baseline shortest-path routing.

---

## Architecture

```
main.py (9-step pipeline)
  |
  |-- simulation.py              MANET simulation (Random Waypoint mobility)
  |-- dataset_generator.py       Feature extraction + labeling
  |-- model_training.py          Random Forest training and evaluation
  |-- routing.py                 Baseline and ML-based routing
  |-- evaluation.py              Performance comparison across rounds
  |
  |-- model_comparison.py        Multi-model comparison (RF, GB, SVM, LR, KNN)
  |-- hyperparameter_tuning.py   GridSearchCV optimization
  |-- ml_visualizations.py       ROC, PR curve, confusion matrix, feature importance
  |-- network_visualization.py   Topology snapshots and evolution
  |-- scalability_analysis.py    Parameter sweep (nodes, speed, range)
  |
  |-- dashboard/
       |-- app.py                Flask backend
       |-- templates/index.html  Interactive web dashboard
```

---

## Feature Engineering

Nine features are extracted for each active link at every simulation timestep:

| Feature | Description |
|---------|-------------|
| Distance | Euclidean distance between the two nodes |
| Relative Speed | Magnitude of velocity difference |
| Signal Strength | Inverse-distance propagation estimate |
| Link Duration | Consecutive timesteps the link has been active |
| Node Degree | Average degree of both endpoints |
| Movement Angle | Angle between velocity vectors |
| Link Break Count | Historical break frequency for this node pair |
| Degree Difference | Absolute difference in endpoint degrees |
| Distance Change Rate | Rate at which inter-node distance is changing |

**Label**: A link is labeled stable (1) if it remains active for the next K=5 timesteps, unstable (0) otherwise.

---

## ML-Based Routing

For each link in the network graph:

1. Extract the 9 features from current simulation state.
2. Predict stability probability using the trained model.
3. Assign edge weight = 1 - stability (stable links get lower weight).

Dijkstra's algorithm then finds the minimum-weight path, which naturally selects the most stable route.

---

## Results

### Model Performance

| Metric | Value |
|--------|-------|
| Accuracy | 96.8% |
| Precision | 98.5% |
| Recall | 97.7% |
| AUC | 0.9910 |

### Routing Comparison (averaged over 10 rounds, 20 packets per round)

| Metric | Baseline | ML-Based | Change |
|--------|----------|----------|--------|
| Packet Delivery Ratio | 67.5% | 78.0% | +15.6% |
| Route Breaks (per round) | 6.5 | 4.4 | -32.3% |
| Path Lifetime (timesteps) | 8.9 | 12.0 | +35.3% |
| End-to-End Delay (hops) | 2.7 | 3.3 | +24.5% |

The slight increase in delay is expected -- the ML router selects longer but more reliable paths.

---

## Simulation Parameters

| Parameter | Value |
|-----------|-------|
| Nodes | 30 |
| Area | 500 m x 500 m |
| Communication Range | 100 m |
| Mobility Model | Random Waypoint |
| Speed | 1 - 10 m/s |
| Timesteps | 200 |
| Look-ahead Window (K) | 5 |

---

## Project Structure

```
manet_ml_project/
|
|-- main.py                     Pipeline orchestrator
|-- simulation.py               MANET simulation engine
|-- dataset_generator.py        Feature extraction and labeling
|-- model_training.py           Random Forest training
|-- routing.py                  Routing algorithms
|-- evaluation.py               Evaluation framework
|
|-- model_comparison.py         Multi-model comparison
|-- hyperparameter_tuning.py    Hyperparameter optimization
|-- ml_visualizations.py        ML analysis plots
|-- network_visualization.py    Topology visualization
|-- scalability_analysis.py     Scalability analysis
|
|-- dashboard/
|   |-- app.py                  Flask web dashboard
|   |-- templates/
|       |-- index.html          Dashboard frontend
|
|-- docs/
|   |-- methodology.md          Technical methodology
|   |-- literature_review.tex   Literature review (LaTeX)
|
|-- requirements.txt            Python dependencies
```

All generated outputs (dataset, model, graphs, metrics) are saved to `results/` when the pipeline runs. This directory is git-ignored since outputs are fully reproducible.

---

## Installation

```bash
cd manet_ml_project
pip install -r requirements.txt
```

Requires Python 3.8 or higher.

## Usage

```bash
# Full pipeline (all 9 steps)
python3 main.py

# Quick mode (core steps only)
python3 main.py --quick

# Web dashboard
python3 dashboard/app.py
# Open http://localhost:5000

# Individual modules
python3 model_comparison.py
python3 hyperparameter_tuning.py
python3 ml_visualizations.py
python3 network_visualization.py
python3 scalability_analysis.py
```

---

## Dependencies

- NumPy
- pandas
- scikit-learn
- NetworkX
- Matplotlib
- seaborn
- joblib
- Flask

---

## Documentation

- [Methodology](manet_ml_project/docs/methodology.md) -- simulation model, feature definitions, training process, routing logic, and evaluation protocol.
- [Literature Review](manet_ml_project/docs/literature_review.tex) -- survey of related work in link stability prediction and ML-based routing (LaTeX source).
