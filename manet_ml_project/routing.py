"""
routing.py - Baseline and ML-Based Routing for MANETs

Implements two routing strategies:
1. Baseline: Traditional shortest-path (minimum hop count) routing
2. ML-Based: Stability-aware routing using Random Forest predictions,
   where edge weights are inversely proportional to predicted link stability

The ML-based approach prefers routes with higher predicted stability,
leading to fewer route breaks and better packet delivery.
"""

import numpy as np
import networkx as nx
from model_training import FEATURE_COLS


def extract_edge_features(graph, i, j, positions, velocities,
                          active_links_per_step, timestep):
    """
    Extract features for a single edge (i, j) at a given timestep for
    live prediction during routing.

    Args:
        graph: Current networkx graph
        i, j: Node IDs
        positions: {node_id: (x,y)} dict
        velocities: {node_id: (vx,vy)} dict
        active_links_per_step: Simulation link history
        timestep: Current timestep

    Returns:
        numpy array of 9 features in FEATURE_COLS order
    """
    pos_i = positions.get(i, (0, 0))
    pos_j = positions.get(j, (0, 0))

    # Distance
    dx = pos_i[0] - pos_j[0]
    dy = pos_i[1] - pos_j[1]
    distance = np.sqrt(dx**2 + dy**2)

    # Relative speed
    vel_i = velocities.get(i, (0, 0))
    vel_j = velocities.get(j, (0, 0))
    dvx = vel_i[0] - vel_j[0]
    dvy = vel_i[1] - vel_j[1]
    relative_speed = np.sqrt(dvx**2 + dvy**2)

    # Signal strength
    signal_strength = 1.0 / max(distance, 1.0)

    # Link duration
    link = (min(i, j), max(i, j))
    duration = 0
    t = timestep
    while t >= 0:
        if link in active_links_per_step.get(t, set()):
            duration += 1
            t -= 1
        else:
            break
    link_duration = duration

    # Node degree
    degree_i = graph.degree(i) if i in graph else 0
    degree_j = graph.degree(j) if j in graph else 0
    node_degree = (degree_i + degree_j) / 2.0

    # --- NEW FEATURES ---

    # Movement angle: cosine of angle between relative velocity and position
    pos_dx = pos_j[0] - pos_i[0]
    pos_dy = pos_j[1] - pos_i[1]
    pos_mag = np.sqrt(pos_dx**2 + pos_dy**2)
    rel_dvx = vel_j[0] - vel_i[0]
    rel_dvy = vel_j[1] - vel_i[1]
    vel_mag = np.sqrt(rel_dvx**2 + rel_dvy**2)
    if pos_mag < 1e-6 or vel_mag < 1e-6:
        movement_angle = 0.0
    else:
        movement_angle = np.clip(
            (pos_dx * rel_dvx + pos_dy * rel_dvy) / (pos_mag * vel_mag), -1.0, 1.0)

    # Link break count
    breaks = 0
    was_active = False
    for bt in range(0, timestep):
        is_active = link in active_links_per_step.get(bt, set())
        if was_active and not is_active:
            breaks += 1
        was_active = is_active
    link_break_count = breaks

    # Degree difference
    degree_difference = abs(degree_i - degree_j)

    # Distance change rate
    if distance < 1e-6:
        distance_change_rate = 0.0
    else:
        distance_change_rate = (pos_dx * rel_dvx + pos_dy * rel_dvy) / distance

    return np.array([distance, relative_speed, signal_strength,
                     link_duration, node_degree,
                     movement_angle, link_break_count,
                     degree_difference, distance_change_rate])


def baseline_routing(graph, source, destination):
    """
    Baseline shortest-path routing using minimum hop count.

    Args:
        graph: networkx Graph
        source: source node ID
        destination: destination node ID

    Returns:
        list of node IDs forming the path, or None if no path exists
    """
    try:
        path = nx.shortest_path(graph, source=source, target=destination)
        return path
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None


def ml_routing(graph, source, destination, model, positions, velocities,
               active_links_per_step, timestep):
    """
    ML-based stability-aware routing.

    For each edge in the graph, predicts the stability probability using the
    trained Random Forest model. Edge weight is set to 1/probability, so
    that the shortest weighted path prefers more stable links.

    Args:
        graph: networkx Graph
        source: source node ID
        destination: destination node ID
        model: trained RandomForest model
        positions: {node_id: (x,y)} dict
        velocities: {node_id: (vx,vy)} dict
        active_links_per_step: Simulation link history
        timestep: Current timestep

    Returns:
        list of node IDs forming the path, or None if no path exists
    """
    if source not in graph or destination not in graph:
        return None

    # Create a weighted copy of the graph
    weighted_graph = graph.copy()

    for u, v in weighted_graph.edges():
        features = extract_edge_features(
            graph, u, v, positions, velocities,
            active_links_per_step, timestep
        )

        # Predict stability probability
        features_2d = features.reshape(1, -1)
        try:
            proba = model.predict_proba(features_2d)[0]
            # proba[1] = probability that link is stable
            stability_prob = proba[1] if len(proba) > 1 else proba[0]
        except Exception:
            stability_prob = 0.5

        # Edge weight: inverse of stability probability
        # Lower weight → preferred in shortest path
        stability_prob = max(stability_prob, 0.01)  # Avoid division by zero
        weighted_graph[u][v]['weight'] = 1.0 / stability_prob

    try:
        path = nx.shortest_path(weighted_graph, source=source,
                                target=destination, weight='weight')
        return path
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None


def get_path_stability_score(graph, path, model, positions, velocities,
                             active_links_per_step, timestep):
    """
    Compute the average predicted stability score for a given path.

    Returns:
        float: average stability probability (0 to 1)
    """
    if path is None or len(path) < 2:
        return 0.0

    stabilities = []
    for idx in range(len(path) - 1):
        u, v = path[idx], path[idx + 1]
        features = extract_edge_features(
            graph, u, v, positions, velocities,
            active_links_per_step, timestep
        )
        features_2d = features.reshape(1, -1)
        try:
            proba = model.predict_proba(features_2d)[0]
            stability_prob = proba[1] if len(proba) > 1 else proba[0]
        except Exception:
            stability_prob = 0.5
        stabilities.append(stability_prob)

    return np.mean(stabilities) if stabilities else 0.0
