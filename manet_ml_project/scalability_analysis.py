"""
scalability_analysis.py - Parameter Sweep Scalability Analysis

Tests how the ML-based routing system performs as key MANET parameters change:
    - Node count (network density)
    - Speed range (mobility intensity)  
    - Communication range (connectivity)
    - Area size (spatial density)

Generates line plots comparing baseline vs ML routing across each parameter.
"""

import numpy as np
import pandas as pd
import os
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from simulation import MANETSimulation
from routing import baseline_routing, ml_routing
from evaluation import simulate_packet_delivery, compute_path_lifetime
from dataset_generator import generate_dataset
from model_training import train_model


def run_scalability_analysis(output_dir="results/scalability",
                              num_rounds=3, packets_per_round=15,
                              verbose=True):
    """
    Run parameter sweep scalability analysis.

    Args:
        output_dir: Directory to save results
        num_rounds: Rounds per configuration
        packets_per_round: Packets per round
        verbose: Print progress

    Returns:
        dict: All sweep results
    """
    if verbose:
        print("\n" + "=" * 60)
        print("  SCALABILITY ANALYSIS")
        print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)

    all_results = {}

    # Sweep configurations
    sweeps = [
        {
            'name': 'Node Count',
            'param': 'num_nodes',
            'values': [10, 20, 30, 50],
            'labels': ['10', '20', '30', '50'],
            'defaults': {'area_size': 500, 'comm_range': 100,
                         'speed_range': (1, 10), 'num_timesteps': 200}
        },
        {
            'name': 'Speed Range',
            'param': 'speed_range',
            'values': [(1, 5), (1, 10), (5, 15), (10, 20)],
            'labels': ['Slow\n(1-5)', 'Medium\n(1-10)', 'Fast\n(5-15)', 'V.Fast\n(10-20)'],
            'defaults': {'num_nodes': 30, 'area_size': 500,
                         'comm_range': 100, 'num_timesteps': 200}
        },
        {
            'name': 'Comm Range',
            'param': 'comm_range',
            'values': [50, 100, 150, 200],
            'labels': ['50m', '100m', '150m', '200m'],
            'defaults': {'num_nodes': 30, 'area_size': 500,
                         'speed_range': (1, 10), 'num_timesteps': 200}
        },
    ]

    for sweep in sweeps:
        if verbose:
            print(f"\n{'─' * 50}")
            print(f"  Sweep: {sweep['name']}")
            print(f"{'─' * 50}")

        sweep_results = _run_sweep(sweep, num_rounds, packets_per_round, verbose)
        all_results[sweep['name']] = sweep_results

        # Generate plot for this sweep
        _plot_sweep(sweep, sweep_results, output_dir, verbose)

    # Save all results to CSV
    _save_results(all_results, sweeps, output_dir)

    # Generate combined overview plot
    _plot_overview(all_results, sweeps, output_dir, verbose)

    if verbose:
        print(f"\n[Scalability] All results saved to: {output_dir}")

    return all_results


def _run_sweep(sweep, num_rounds, packets_per_round, verbose):
    """Run a single parameter sweep."""
    results = {
        'baseline_pdr': [], 'ml_pdr': [],
        'baseline_breaks': [], 'ml_breaks': [],
        'baseline_lifetime': [], 'ml_lifetime': []
    }

    for val_idx, val in enumerate(sweep['values']):
        if verbose:
            print(f"  Testing {sweep['param']}={val}...", end=" ")

        # Build simulation params
        sim_params = dict(sweep['defaults'])
        sim_params[sweep['param']] = val

        # For each config, we need to train a model on data from this config
        # Run one sim for training data
        train_sim = MANETSimulation(seed=42, **sim_params)
        train_sim.run(verbose=False)

        # Generate dataset and train model
        temp_dataset = f"/tmp/manet_scalability_dataset_{val_idx}.csv"
        temp_model = f"/tmp/manet_scalability_model_{val_idx}.joblib"
        generate_dataset(train_sim, K=5, output_path=temp_dataset, verbose=False)
        model, _, _ = train_model(dataset_path=temp_dataset,
                                   model_save_path=temp_model, verbose=False)

        # Evaluate across rounds
        round_b_pdr, round_m_pdr = [], []
        round_b_breaks, round_m_breaks = [], []
        round_b_life, round_m_life = [], []

        for r in range(num_rounds):
            sim = MANETSimulation(seed=200 + r, **sim_params)
            sim.run(verbose=False)

            b_del, b_tot, b_brk, b_lifetimes = 0, 0, 0, []
            m_del, m_tot, m_brk, m_lifetimes = 0, 0, 0, []

            for _ in range(packets_per_round):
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

                # Baseline
                bp = baseline_routing(graph, src, dst)
                if bp:
                    b_tot += 1
                    delivered, _, broke, _ = simulate_packet_delivery(sim, bp, t)
                    if delivered: b_del += 1
                    if broke: b_brk += 1
                    b_lifetimes.append(compute_path_lifetime(sim, bp, t))
                else:
                    b_tot += 1; b_brk += 1

                # ML
                mp = ml_routing(graph, src, dst, model, pos, vel,
                                sim.active_links_per_step, t)
                if mp:
                    m_tot += 1
                    delivered, _, broke, _ = simulate_packet_delivery(sim, mp, t)
                    if delivered: m_del += 1
                    if broke: m_brk += 1
                    m_lifetimes.append(compute_path_lifetime(sim, mp, t))
                else:
                    m_tot += 1; m_brk += 1

            round_b_pdr.append(b_del / max(b_tot, 1))
            round_m_pdr.append(m_del / max(m_tot, 1))
            round_b_breaks.append(b_brk)
            round_m_breaks.append(m_brk)
            round_b_life.append(np.mean(b_lifetimes) if b_lifetimes else 0)
            round_m_life.append(np.mean(m_lifetimes) if m_lifetimes else 0)

        results['baseline_pdr'].append(np.mean(round_b_pdr))
        results['ml_pdr'].append(np.mean(round_m_pdr))
        results['baseline_breaks'].append(np.mean(round_b_breaks))
        results['ml_breaks'].append(np.mean(round_m_breaks))
        results['baseline_lifetime'].append(np.mean(round_b_life))
        results['ml_lifetime'].append(np.mean(round_m_life))

        if verbose:
            print(f"B_PDR={results['baseline_pdr'][-1]:.3f}, "
                  f"ML_PDR={results['ml_pdr'][-1]:.3f}")

        # Cleanup temp files
        for f in [temp_dataset, temp_model]:
            if os.path.exists(f):
                os.remove(f)

    return results


def _plot_sweep(sweep, results, output_dir, verbose):
    """Generate line plots for a single sweep."""
    metrics = [
        ('PDR', 'baseline_pdr', 'ml_pdr', 'Packet Delivery Ratio', True),
        ('Route Breaks', 'baseline_breaks', 'ml_breaks', 'Count', False),
        ('Path Lifetime', 'baseline_lifetime', 'ml_lifetime', 'Timesteps', True),
    ]

    x = range(len(sweep['values']))
    colors = {'baseline': '#FF5722', 'ml': '#2196F3'}

    for metric_name, b_key, m_key, ylabel, higher_better in metrics:
        fig, ax = plt.subplots(figsize=(9, 6))

        ax.plot(x, results[b_key], 'o-', color=colors['baseline'],
                linewidth=2.5, markersize=9, label='Baseline', markeredgecolor='white')
        ax.plot(x, results[m_key], 's-', color=colors['ml'],
                linewidth=2.5, markersize=9, label='ML-Based', markeredgecolor='white')

        # Fill between to show improvement
        ax.fill_between(x, results[b_key], results[m_key],
                        alpha=0.1, color=colors['ml'])

        ax.set_xticks(x)
        ax.set_xticklabels(sweep['labels'], fontsize=11)
        ax.set_xlabel(sweep['name'], fontsize=12, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        ax.set_title(f'{metric_name} vs {sweep["name"]}',
                     fontsize=14, fontweight='bold', pad=15)
        ax.legend(fontsize=11, framealpha=0.9)
        ax.grid(alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)

        plt.tight_layout()
        fname = f'{sweep["param"]}_{b_key.replace("baseline_","")}.png'
        fig.savefig(os.path.join(output_dir, fname), dpi=150, bbox_inches='tight')
        plt.close(fig)

    if verbose:
        print(f"  Plots saved for {sweep['name']}")


def _plot_overview(all_results, sweeps, output_dir, verbose):
    """Generate overview grid of all sweeps."""
    fig, axes = plt.subplots(3, 3, figsize=(18, 14))
    colors = {'baseline': '#FF5722', 'ml': '#2196F3'}

    metric_configs = [
        ('PDR', 'baseline_pdr', 'ml_pdr'),
        ('Route Breaks', 'baseline_breaks', 'ml_breaks'),
        ('Path Lifetime', 'baseline_lifetime', 'ml_lifetime'),
    ]

    for col, sweep in enumerate(sweeps[:3]):
        x = range(len(sweep['values']))
        res = all_results[sweep['name']]

        for row, (mname, bk, mk) in enumerate(metric_configs):
            ax = axes[row][col]
            ax.plot(x, res[bk], 'o-', color=colors['baseline'],
                    linewidth=2, markersize=7, label='Baseline')
            ax.plot(x, res[mk], 's-', color=colors['ml'],
                    linewidth=2, markersize=7, label='ML-Based')
            ax.fill_between(x, res[bk], res[mk], alpha=0.1, color=colors['ml'])
            ax.set_xticks(x)
            ax.set_xticklabels(sweep['labels'], fontsize=9)
            if row == 0:
                ax.set_title(sweep['name'], fontsize=13, fontweight='bold')
            if col == 0:
                ax.set_ylabel(mname, fontsize=11, fontweight='bold')
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3, linestyle='--')
            ax.set_axisbelow(True)

    fig.suptitle('Scalability Analysis — Baseline vs ML-Based Routing',
                 fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'scalability_overview.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)
    if verbose:
        print(f"  Overview grid saved")


def _save_results(all_results, sweeps, output_dir):
    """Save all sweep results to CSV."""
    rows = []
    for sweep in sweeps:
        res = all_results[sweep['name']]
        for i, val in enumerate(sweep['values']):
            rows.append({
                'Sweep': sweep['name'],
                'Parameter': sweep['param'],
                'Value': str(val),
                'Baseline_PDR': res['baseline_pdr'][i],
                'ML_PDR': res['ml_pdr'][i],
                'Baseline_Breaks': res['baseline_breaks'][i],
                'ML_Breaks': res['ml_breaks'][i],
                'Baseline_Lifetime': res['baseline_lifetime'][i],
                'ML_Lifetime': res['ml_lifetime'][i],
            })
    pd.DataFrame(rows).to_csv(
        os.path.join(output_dir, 'scalability_results.csv'), index=False)


if __name__ == "__main__":
    run_scalability_analysis()
