"""
app.py - Flask-based Real-Time MANET Dashboard

Runs the MANET simulation on startup and provides a web interface for
visualizing network topology, link stability predictions, and routing
performance metrics interactively.

Usage:
    python dashboard/app.py
    Then open http://localhost:5000 in your browser.
"""

import sys
import os
import json
import warnings
import numpy as np

# Suppress sklearn warnings that slow down computation
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, render_template, jsonify
from simulation import MANETSimulation
from routing import baseline_routing, ml_routing, extract_edge_features
from evaluation import simulate_packet_delivery, compute_path_lifetime
from model_training import train_model, FEATURE_COLS
from dataset_generator import generate_dataset
import joblib

app = Flask(__name__)

# Global simulation data (loaded once on startup)
SIM_DATA = {}


def initialize():
    """Run simulation and prepare all data for the dashboard."""
    print("[Dashboard] Initializing simulation...")

    # Check if model exists, if not, run training pipeline
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(project_dir, "results", "rf_model.joblib")
    dataset_path = os.path.join(project_dir, "results", "dataset.csv")

    sim = MANETSimulation(num_nodes=30, seed=42)
    sim.run(verbose=True)

    if not os.path.exists(model_path):
        print("[Dashboard] No model found. Training...")
        generate_dataset(sim, K=5, output_path=dataset_path, verbose=True)
        model, _, _ = train_model(dataset_path=dataset_path,
                                   model_save_path=model_path, verbose=True)
    else:
        model = joblib.load(model_path)
        print(f"[Dashboard] Loaded model from {model_path}")

    # Pre-compute all timestep data
    print("[Dashboard] Pre-computing timestep data...")
    timestep_data = {}

    for t in range(sim.num_timesteps):
        if t % 20 == 0:
            print(f"  Processing timestep {t}/{sim.num_timesteps}...")

        positions = sim.get_node_positions_at(t)
        velocities = sim.velocities_per_step.get(t, {})
        graph = sim.get_graph_at(t)
        active_links = sim.get_active_links_at(t)

        # Node data
        nodes = []
        for nid in range(sim.num_nodes):
            pos = positions.get(nid, (0, 0))
            deg = graph.degree(nid) if nid in graph else 0
            nodes.append({
                'id': nid,
                'x': round(pos[0], 2),
                'y': round(pos[1], 2),
                'degree': deg
            })

        # Link data with stability predictions — batch predict for speed
        links = []
        if active_links:
            feature_list = []
            link_pairs = []
            for (i, j) in active_links:
                try:
                    features = extract_edge_features(
                        graph, i, j, positions, velocities,
                        sim.active_links_per_step, t)
                    feature_list.append(features)
                    link_pairs.append((i, j))
                except Exception:
                    links.append({'source': i, 'target': j, 'stability': 0.5})

            if feature_list:
                # Batch prediction — much faster than one-by-one
                feature_matrix = np.array(feature_list)
                try:
                    probas = model.predict_proba(feature_matrix)
                    stabilities = probas[:, 1] if probas.shape[1] > 1 else probas[:, 0]
                except Exception:
                    stabilities = np.full(len(feature_list), 0.5)

                for idx, (i, j) in enumerate(link_pairs):
                    links.append({
                        'source': i,
                        'target': j,
                        'stability': round(float(stabilities[idx]), 4)
                    })

        # Compute routes for a fixed source-destination pair
        nodes_list = list(graph.nodes())
        route_data = {'baseline': None, 'ml': None}
        if len(nodes_list) >= 2:
            src, dst = 0, sim.num_nodes - 1
            bp = baseline_routing(graph, src, dst)
            if bp:
                route_data['baseline'] = bp
            mp = ml_routing(graph, src, dst, model, positions, velocities,
                           sim.active_links_per_step, t)
            if mp:
                route_data['ml'] = mp

        timestep_data[t] = {
            'nodes': nodes,
            'links': links,
            'routes': route_data,
            'num_links': len(active_links),
            'avg_stability': round(
                np.mean([l['stability'] for l in links]) if links else 0, 4)
        }

    # Compute overall metrics
    print("[Dashboard] Computing metrics...")
    metrics = _compute_dashboard_metrics(sim, model)

    SIM_DATA['timesteps'] = timestep_data
    SIM_DATA['total_timesteps'] = sim.num_timesteps
    SIM_DATA['num_nodes'] = sim.num_nodes
    SIM_DATA['area_size'] = sim.area_size
    SIM_DATA['comm_range'] = sim.comm_range
    SIM_DATA['metrics'] = metrics

    print(f"[Dashboard] Ready! {sim.num_timesteps} timesteps pre-computed.")


def _compute_dashboard_metrics(sim, model):
    """Compute summary metrics for the dashboard."""
    b_delivered, b_total, b_breaks = 0, 0, 0
    m_delivered, m_total, m_breaks = 0, 0, 0
    b_lifetimes, m_lifetimes = [], []

    np.random.seed(42)
    for trial in range(50):
        if trial % 10 == 0:
            print(f"  Metrics trial {trial}/50...")
        t = np.random.randint(10, sim.num_timesteps // 2)
        graph = sim.get_graph_at(t)
        nodes = list(graph.nodes())
        if len(nodes) < 2:
            continue
        np.random.shuffle(nodes)
        src, dst = nodes[0], nodes[-1]
        if src == dst and len(nodes) > 1:
            dst = nodes[1]

        pos = sim.get_node_positions_at(t)
        vel = sim.velocities_per_step.get(t, {})

        bp = baseline_routing(graph, src, dst)
        if bp:
            b_total += 1
            delivered, _, broke, _ = simulate_packet_delivery(sim, bp, t)
            if delivered: b_delivered += 1
            if broke: b_breaks += 1
            b_lifetimes.append(compute_path_lifetime(sim, bp, t))

        mp = ml_routing(graph, src, dst, model, pos, vel,
                       sim.active_links_per_step, t)
        if mp:
            m_total += 1
            delivered, _, broke, _ = simulate_packet_delivery(sim, mp, t)
            if delivered: m_delivered += 1
            if broke: m_breaks += 1
            m_lifetimes.append(compute_path_lifetime(sim, mp, t))

    return {
        'baseline': {
            'pdr': round(b_delivered / max(b_total, 1), 4),
            'breaks': b_breaks,
            'avg_lifetime': round(np.mean(b_lifetimes) if b_lifetimes else 0, 2)
        },
        'ml': {
            'pdr': round(m_delivered / max(m_total, 1), 4),
            'breaks': m_breaks,
            'avg_lifetime': round(np.mean(m_lifetimes) if m_lifetimes else 0, 2)
        }
    }


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/state/<int:timestep>')
def get_state(timestep):
    timestep = max(0, min(timestep, SIM_DATA['total_timesteps'] - 1))
    data = SIM_DATA['timesteps'][timestep]
    return jsonify(data)


@app.route('/api/metrics')
def get_metrics():
    return jsonify(SIM_DATA['metrics'])


@app.route('/api/info')
def get_info():
    return jsonify({
        'total_timesteps': SIM_DATA['total_timesteps'],
        'num_nodes': SIM_DATA['num_nodes'],
        'area_size': SIM_DATA['area_size'],
        'comm_range': SIM_DATA['comm_range']
    })


if __name__ == '__main__':
    initialize()
    print("\n" + "=" * 50)
    print("  MANET Dashboard running at http://localhost:8050")
    print("=" * 50 + "\n")
    app.run(debug=False, port=8050)

