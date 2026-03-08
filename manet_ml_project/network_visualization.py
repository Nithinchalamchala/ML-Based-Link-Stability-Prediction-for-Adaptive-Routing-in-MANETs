"""
network_visualization.py - MANET Topology Visualization

Generates static network topology snapshots showing:
    - Node positions with ID labels
    - Links color-coded by predicted stability
    - Overlay of ML-selected route vs baseline route
    - Topology evolution grid
"""

import numpy as np
import os
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from simulation import MANETSimulation
from routing import baseline_routing, ml_routing, extract_edge_features


def generate_network_visualizations(model_path="results/rf_model.joblib",
                                     output_dir="results/network_viz",
                                     timesteps=None, seed=42, verbose=True):
    """Generate MANET topology visualization snapshots."""
    if verbose:
        print("\n" + "=" * 60)
        print("  NETWORK TOPOLOGY VISUALIZATION")
        print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)
    if timesteps is None:
        timesteps = [0, 50, 100, 150]

    sim = MANETSimulation(num_nodes=30, seed=seed)
    sim.run(verbose=False)
    model = joblib.load(model_path)

    saved_paths = []
    for t in timesteps:
        if verbose:
            print(f"\n  Generating snapshot at t={t}...")
        path = _generate_snapshot(sim, model, t, output_dir, verbose)
        saved_paths.append(path)

    if verbose:
        print(f"\n  Generating topology evolution grid...")
    _generate_evolution_grid(sim, model, timesteps, output_dir, verbose)

    if verbose:
        print(f"\n[Network Viz] All visualizations saved to: {output_dir}")
    return saved_paths


def _predict_link_stability(model, sim, t, i, j):
    """Predict stability probability for a single link."""
    positions = sim.get_node_positions_at(t)
    velocities = sim.velocities_per_step.get(t, {})
    graph = sim.get_graph_at(t)
    features = extract_edge_features(graph, i, j, positions, velocities,
                                     sim.active_links_per_step, t)
    try:
        proba = model.predict_proba(features.reshape(1, -1))[0]
        return proba[1] if len(proba) > 1 else proba[0]
    except Exception:
        return 0.5


def _stability_color(stability, alpha=0.5):
    """Return RGBA color from red (unstable) to green (stable)."""
    if stability < 0.5:
        return (1.0, stability * 2, 0.3, alpha)
    return (2.0 * (1.0 - stability), 1.0, 0.3, alpha)


def _generate_snapshot(sim, model, timestep, output_dir, verbose):
    """Generate a single timestep topology snapshot."""
    positions = sim.get_node_positions_at(timestep)
    velocities = sim.velocities_per_step.get(timestep, {})
    graph = sim.get_graph_at(timestep)
    active_links = sim.get_active_links_at(timestep)

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.set_facecolor('#1a1a2e')
    fig.patch.set_facecolor('#16213e')

    # Draw links with stability coloring
    for (i, j) in active_links:
        stab = _predict_link_stability(model, sim, timestep, i, j)
        pi, pj = positions[i], positions[j]
        ax.plot([pi[0], pj[0]], [pi[1], pj[1]],
                color=_stability_color(stab, 0.5),
                linewidth=0.5 + stab * 2, zorder=1)

    # Route overlay
    nodes_list = list(graph.nodes())
    if len(nodes_list) >= 2:
        np.random.seed(timestep)
        source, dest = nodes_list[0], nodes_list[-1]

        b_path = baseline_routing(graph, source, dest)
        if b_path and len(b_path) >= 2:
            for k in range(len(b_path) - 1):
                pu, pv = positions[b_path[k]], positions[b_path[k+1]]
                ax.plot([pu[0], pv[0]], [pu[1], pv[1]],
                        color='#FF5722', linewidth=3, linestyle='--', alpha=0.8, zorder=3)

        ml_path = ml_routing(graph, source, dest, model, positions, velocities,
                             sim.active_links_per_step, timestep)
        if ml_path and len(ml_path) >= 2:
            for k in range(len(ml_path) - 1):
                pu, pv = positions[ml_path[k]], positions[ml_path[k+1]]
                ax.plot([pu[0], pv[0]], [pu[1], pv[1]],
                        color='#00E5FF', linewidth=3.5, alpha=0.9, zorder=4)

    # Draw nodes
    for nid, (x, y) in positions.items():
        deg = graph.degree(nid) if nid in graph else 0
        nc = plt.cm.plasma(min(deg / 15.0, 1.0))
        is_src = len(nodes_list) >= 2 and nid == nodes_list[0]
        is_dst = len(nodes_list) >= 2 and nid == nodes_list[-1]

        if is_src:
            ax.scatter(x, y, s=250, color='#00E676', edgecolors='white',
                       linewidths=2, zorder=6, marker='s')
        elif is_dst:
            ax.scatter(x, y, s=250, color='#FF1744', edgecolors='white',
                       linewidths=2, zorder=6, marker='D')
        else:
            ax.scatter(x, y, s=80+deg*15, color=nc, edgecolors='#ffffff44',
                       linewidths=0.5, zorder=5)
        ax.text(x+3, y+3, str(nid), fontsize=7, color='white',
                fontweight='bold', zorder=7, alpha=0.8)

    ax.set_xlim(-10, sim.area_size+10)
    ax.set_ylim(-10, sim.area_size+10)
    ax.set_xlabel('X Position (m)', fontsize=12, color='white', fontweight='bold')
    ax.set_ylabel('Y Position (m)', fontsize=12, color='white', fontweight='bold')
    ax.set_title(f'MANET Topology — Timestep {timestep}\n'
                 f'{len(active_links)} active links  |  {graph.number_of_nodes()} nodes',
                 fontsize=14, fontweight='bold', pad=15, color='white')
    ax.tick_params(colors='white')

    legend_elements = [
        mpatches.Patch(color='#4CAF50', label='Stable Link'),
        mpatches.Patch(color='#F44336', label='Unstable Link'),
        plt.Line2D([0],[0], color='#FF5722', lw=2, ls='--', label='Baseline Route'),
        plt.Line2D([0],[0], color='#00E5FF', lw=2.5, label='ML Route'),
        plt.Line2D([0],[0], marker='s', color='w', markerfacecolor='#00E676',
                   markersize=10, label='Source', ls='None'),
        plt.Line2D([0],[0], marker='D', color='w', markerfacecolor='#FF1744',
                   markersize=10, label='Destination', ls='None'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=9,
              facecolor='#0a0a1a', edgecolor='#333', labelcolor='white')

    plt.tight_layout()
    filepath = os.path.join(output_dir, f'topology_t{timestep}.png')
    fig.savefig(filepath, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    if verbose:
        print(f"    Saved: {filepath}")
    return filepath


def _generate_evolution_grid(sim, model, timesteps, output_dir, verbose):
    """Generate a 2x2 grid showing topology evolution."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    fig.patch.set_facecolor('#16213e')

    for ax, t in zip(axes.flat, timesteps[:4]):
        positions = sim.get_node_positions_at(t)
        graph = sim.get_graph_at(t)
        active_links = sim.get_active_links_at(t)
        ax.set_facecolor('#1a1a2e')

        for (i, j) in active_links:
            stab = _predict_link_stability(model, sim, t, i, j)
            pi, pj = positions[i], positions[j]
            ax.plot([pi[0], pj[0]], [pi[1], pj[1]],
                    color=_stability_color(stab, 0.4), linewidth=0.8, zorder=1)

        for nid, (x, y) in positions.items():
            deg = graph.degree(nid) if nid in graph else 0
            ax.scatter(x, y, s=30+deg*8, color=plt.cm.plasma(min(deg/15.0,1.0)),
                       edgecolors='#ffffff44', linewidths=0.3, zorder=2)

        ax.set_xlim(-10, sim.area_size+10)
        ax.set_ylim(-10, sim.area_size+10)
        ax.set_title(f't = {t}  |  {len(active_links)} links',
                     fontsize=12, fontweight='bold', color='white', pad=8)
        ax.tick_params(colors='#666', labelsize=8)

    fig.suptitle('MANET Topology Evolution', fontsize=16,
                 fontweight='bold', color='white', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    filepath = os.path.join(output_dir, 'topology_evolution.png')
    fig.savefig(filepath, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    if verbose:
        print(f"    Saved: {filepath}")


if __name__ == "__main__":
    generate_network_visualizations()
