"""
dataset_generator.py - Feature Extraction and Dataset Generation

Extracts link-level features from the MANET simulation and generates a labeled
dataset for training the link stability prediction model.

Features per link (i, j) at timestep t:
    - distance: Euclidean distance between nodes
    - relative_speed: magnitude of velocity difference
    - signal_strength: estimated as 1/distance
    - link_duration: how many consecutive timesteps the link has existed
    - node_degree: average degree of the two endpoint nodes

Label:
    - 1 if the link remains active for the next K timesteps
    - 0 if the link breaks within the next K timesteps
"""

import numpy as np
import pandas as pd
import os


def compute_relative_speed(vel_i, vel_j):
    """Compute the relative speed between two nodes given their velocity vectors."""
    dvx = vel_i[0] - vel_j[0]
    dvy = vel_i[1] - vel_j[1]
    return np.sqrt(dvx**2 + dvy**2)


def compute_link_duration_at(link, timestep, active_links_per_step):
    """
    Compute how many consecutive past timesteps a link has been active
    up to and including the given timestep.
    """
    duration = 0
    t = timestep
    while t >= 0:
        if link in active_links_per_step.get(t, set()):
            duration += 1
            t -= 1
        else:
            break
    return duration


def compute_link_break_count(link, timestep, active_links_per_step):
    """
    Count the number of times a link has broken in the past (before timestep).
    A break = transition from active to inactive.
    """
    breaks = 0
    was_active = False
    for t in range(0, timestep):
        is_active = link in active_links_per_step.get(t, set())
        if was_active and not is_active:
            breaks += 1
        was_active = is_active
    return breaks


def compute_movement_angle(pos_i, pos_j, vel_i, vel_j):
    """
    Compute the cosine of the angle between the relative velocity vector
    and the position difference vector.

    Returns:
        float: -1 (approaching) to +1 (diverging), 0 if stationary
    """
    # Position difference (j relative to i)
    dx = pos_j[0] - pos_i[0]
    dy = pos_j[1] - pos_i[1]
    pos_mag = np.sqrt(dx**2 + dy**2)

    # Relative velocity (j relative to i)
    dvx = vel_j[0] - vel_i[0]
    dvy = vel_j[1] - vel_i[1]
    vel_mag = np.sqrt(dvx**2 + dvy**2)

    if pos_mag < 1e-6 or vel_mag < 1e-6:
        return 0.0

    # Cosine of angle: dot product / (magnitudes)
    cos_angle = (dx * dvx + dy * dvy) / (pos_mag * vel_mag)
    return np.clip(cos_angle, -1.0, 1.0)


def compute_distance_change_rate(pos_i, pos_j, vel_i, vel_j):
    """
    Compute the rate of change of distance between two nodes.

    Positive = nodes moving apart, Negative = nodes approaching.
    """
    dx = pos_j[0] - pos_i[0]
    dy = pos_j[1] - pos_i[1]
    dist = np.sqrt(dx**2 + dy**2)

    if dist < 1e-6:
        return 0.0

    dvx = vel_j[0] - vel_i[0]
    dvy = vel_j[1] - vel_i[1]

    # Rate of distance change = (dx*dvx + dy*dvy) / distance
    return (dx * dvx + dy * dvy) / dist


def check_link_stable(link, timestep, K, active_links_per_step, max_timestep):
    """
    Check if a link remains active for the next K timesteps.

    Returns:
        1 if the link stays active for all of the next K timesteps
        0 if it breaks at any point within the next K timesteps
    """
    for future_t in range(timestep + 1, min(timestep + K + 1, max_timestep)):
        active = active_links_per_step.get(future_t, set())
        if link not in active:
            return 0
    return 1


def generate_dataset(simulation, K=5, output_path="results/dataset.csv", verbose=True):
    """
    Generate the ML dataset from a completed MANET simulation.

    Args:
        simulation: A completed MANETSimulation instance
        K: Number of future timesteps to check for stability
        output_path: Path to save the CSV dataset
        verbose: Print progress

    Returns:
        pandas DataFrame with features and labels
    """
    if verbose:
        print(f"\n[Dataset] Generating dataset with K={K} look-ahead...")

    records = []
    max_timestep = simulation.num_timesteps

    # Sample every other timestep for efficiency, avoid last K timesteps
    timesteps_to_process = range(0, max_timestep - K, 2)

    for t in timesteps_to_process:
        active_links = simulation.get_active_links_at(t)
        positions = simulation.get_node_positions_at(t)
        velocities = simulation.velocities_per_step.get(t, {})
        graph = simulation.get_graph_at(t)

        for (i, j) in active_links:
            # --- Feature extraction ---
            pos_i = positions[i]
            pos_j = positions[j]

            # Distance
            distance = np.sqrt((pos_i[0] - pos_j[0])**2 + (pos_i[1] - pos_j[1])**2)

            # Relative speed
            vel_i = velocities.get(i, (0, 0))
            vel_j = velocities.get(j, (0, 0))
            relative_speed = compute_relative_speed(vel_i, vel_j)

            # Signal strength (inverse distance model)
            signal_strength = 1.0 / max(distance, 1.0)

            # Link duration
            link_duration = compute_link_duration_at((i, j), t,
                                                      simulation.active_links_per_step)

            # Node degree (average of both endpoints)
            degree_i = graph.degree(i) if i in graph else 0
            degree_j = graph.degree(j) if j in graph else 0
            node_degree = (degree_i + degree_j) / 2.0

            # --- NEW FEATURES ---

            # Movement angle: cosine of angle between relative velocity and position
            movement_angle = compute_movement_angle(pos_i, pos_j, vel_i, vel_j)

            # Link break count: how many times this link has broken before
            link_break_count = compute_link_break_count(
                (i, j), t, simulation.active_links_per_step)

            # Degree difference: topology asymmetry
            degree_difference = abs(degree_i - degree_j)

            # Distance change rate: rate of distance change
            distance_change_rate = compute_distance_change_rate(
                pos_i, pos_j, vel_i, vel_j)

            # --- Label ---
            label = check_link_stable((i, j), t, K,
                                       simulation.active_links_per_step, max_timestep)

            records.append({
                'timestep': t,
                'node_i': i,
                'node_j': j,
                'distance': round(distance, 4),
                'relative_speed': round(relative_speed, 4),
                'signal_strength': round(signal_strength, 6),
                'link_duration': link_duration,
                'node_degree': round(node_degree, 2),
                'movement_angle': round(movement_angle, 4),
                'link_break_count': link_break_count,
                'degree_difference': degree_difference,
                'distance_change_rate': round(distance_change_rate, 4),
                'label': label
            })

        if verbose and (t + 1) % 50 == 0:
            print(f"  Processed timestep {t+1}, records so far: {len(records)}")

    df = pd.DataFrame(records)

    # Save to CSV
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    if verbose:
        print(f"[Dataset] Generated {len(df)} samples")
        print(f"  Features: 9 (5 original + 4 new)")
        print(f"  Label distribution: {dict(df['label'].value_counts())}")
        print(f"  Saved to: {output_path}")

    return df
