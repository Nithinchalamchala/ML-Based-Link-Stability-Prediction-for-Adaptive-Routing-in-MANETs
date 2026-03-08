# Methodology: ML-Based Link Stability Prediction for Adaptive Routing

## 1. System Model

### Network Configuration

| Parameter | Value |
|-----------|-------|
| Simulation Area | 500m × 500m |
| Number of Nodes | 30 |
| Communication Range | 100m |
| Mobility Model | Random Waypoint |
| Node Speed | 1–10 m/s (uniform) |
| Pause Time | 0–5 timesteps |
| Simulation Duration | 200 timesteps |
| Look-ahead Window (K) | 5 timesteps |

### Network Topology

At each timestep, the network topology is modeled as an **undirected graph** G(t) = (V, E(t)), where:
- **V** = set of 30 mobile nodes
- **E(t)** = set of links at time t; edge (i,j) ∈ E(t) iff distance(i,j) ≤ 100m

### Random Waypoint Mobility Model

Each node follows the Random Waypoint (RWP) model:

```
1. Node picks a random destination (x_d, y_d) uniformly in [0, 500]²
2. Node picks a random speed v ∈ [1, 10] m/s
3. Node moves in a straight line toward (x_d, y_d) at speed v
4. Upon arrival, node pauses for t_pause ∈ [0, 5] timesteps
5. Repeat from step 1
```

This model captures realistic node mobility in scenarios like battlefield, disaster recovery, or vehicular networks.

---

## 2. Feature Description

For each active link (i, j) at timestep t, we extract the following five features:

| Feature | Symbol | Formula | Rationale |
|---------|--------|---------|-----------|
| **Distance** | d(i,j) | √((x_i − x_j)² + (y_i − y_j)²) | Closer nodes have stronger links |
| **Relative Speed** | v_rel | √((vx_i − vx_j)² + (vy_i − vy_j)²) | Higher relative speed → more instability |
| **Signal Strength** | S | 1 / d(i,j) | Inverse-distance propagation model |
| **Link Duration** | τ | Count of consecutive active timesteps | Longer links tend to persist |
| **Node Degree** | deg | (deg(i) + deg(j)) / 2 | Higher connectivity → more route options |

### Label Generation

For each link sample, the label is binary:

```
label = 1  if link (i,j) remains active at timesteps t+1, t+2, ..., t+K
label = 0  if link breaks at any point within the next K timesteps
```

where K = 5 (configurable).

---

## 3. Machine Learning Model

### Random Forest Classifier

We use `sklearn.ensemble.RandomForestClassifier` with the following hyperparameters:

| Hyperparameter | Value | Rationale |
|----------------|-------|-----------|
| n_estimators | 100 | Sufficient ensemble size for accuracy |
| max_depth | 15 | Prevents overfitting while capturing patterns |
| min_samples_split | 5 | Minimum samples to split an internal node |
| min_samples_leaf | 2 | Minimum samples in a leaf node |
| n_jobs | -1 | Parallel training using all CPU cores |

### Training Process

```
1. Load dataset from CSV (auto-generated from simulation)
2. Split: 80% training, 20% testing (stratified by label)
3. Train Random Forest on training set
4. Evaluate on test set:
   - Accuracy
   - Precision (for class 1: stable link)
   - Recall (for class 1: stable link)
   - Confusion matrix
5. Save model to disk (joblib format)
```

### Why Random Forest?

| Advantage | Description |
|-----------|-------------|
| **Ensemble Method** | Combines multiple decision trees to reduce variance |
| **Feature Importance** | Provides built-in feature importance ranking |
| **Low Latency** | Fast inference suitable for real-time routing |
| **Robust** | Handles non-linear relationships and feature interactions |
| **No Normalization** | Does not require feature scaling |

---

## 4. Routing Logic

### Baseline: Shortest-Path Routing

Standard minimum hop-count routing using Dijkstra's algorithm:

```
input:  Graph G(t), source s, destination d
output: Path with minimum number of hops
method: nx.shortest_path(G, s, d)
```

**Limitation**: Ignores link quality — may select fragile links that break soon.

### ML-Based: Stability-Aware Routing

Uses the trained model to predict stability probability for each edge:

```
For each edge (u, v) in G(t):
    1. Extract features: [distance, relative_speed, signal_strength,
                          link_duration, node_degree]
    2. Predict: p = model.predict_proba(features)[1]  (probability of stability)
    3. Set weight: w(u,v) = 1 / max(p, 0.01)

Find path: nx.shortest_path(G, s, d, weight='weight')
```

**Effect**: Edges with higher predicted stability get **lower weights**, so the shortest weighted path naturally **prefers stable links**.

### Routing Comparison Diagram

```
   Source ──── A ──── B ──── Destination     (Baseline: 3 hops, shortest)
      \                   /                    Stability: [0.3, 0.2, 0.4]
       \─── C ──── D ───/                   (ML-Based: 4 hops, but stable)
            \    /                             Stability: [0.9, 0.85, 0.8, 0.9]
             E ─┘
```

The baseline picks the 3-hop path (fragile). The ML-based router picks the 4-hop path because it has much higher predicted link stability.

---

## 5. Evaluation Methodology

### Metrics

| Metric | Definition | Better |
|--------|-----------|--------|
| **PDR** | (Packets delivered / Packets sent) × 100% | Higher |
| **Route Break Count** | Number of times a route fails during delivery | Lower |
| **Avg Path Lifetime** | Mean timesteps a selected path remains fully connected | Higher |
| **Avg E2E Delay** | Mean timesteps to deliver a packet from source to destination | Lower |

### Evaluation Protocol

```
For each of 10 simulation rounds:
    1. Create a new MANET simulation (different random seed)
    2. Run simulation to build link history
    3. For 20 random (source, destination) pairs:
        a. Compute baseline path and simulate delivery
        b. Compute ML-based path and simulate delivery
        c. Record metrics for both
    4. Average metrics for this round

Final results = Average across all 10 rounds
```

This multi-round approach provides **statistically robust** comparisons that are not biased by a single random topology.
