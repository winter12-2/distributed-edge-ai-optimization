"""Figures for the per-dataset compression and communication results."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .figures import finish_figure


DATASET_STYLE = {
    "figure.dpi": 130,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
}



def plot_accuracy_vs_size(rows, output, *, show=False):
    central_rows = [r for r in rows if not r['Experiment'].startswith('Federated')]
    if not central_rows:
        return
    df_central = pd.DataFrame(central_rows)

    fig, ax = plt.subplots(figsize=(9, 5))

    colors = plt.cm.tab10.colors
    for i, (_, row) in enumerate(df_central.iterrows()):
        ax.scatter(row['Size (MB)'], row['Accuracy (%)'],
                   s=120, color=colors[i], zorder=3,
                   label=row['Experiment'])
        ax.annotate(row['Experiment'],
                    xy=(row['Size (MB)'], row['Accuracy (%)']),
                    xytext=(6, 4), textcoords='offset points', fontsize=7.5)

    ax.set_xlabel('Model file size (MB)')
    ax.set_ylabel('Test accuracy (%)')
    ax.set_title('Accuracy vs Model Size — centralised experiments')
    ax.legend(fontsize=7, loc='lower right')
    finish_figure(fig, output / 'analysis_accuracy_vs_size.png', dpi=150, tight=True, show=show)


def plot_federated_convergence(df_fed, baseline, output, *, baseline_label, show=False):
    if df_fed is not None:
        fig, ax = plt.subplots(figsize=(9, 5))

        ax.plot(df_fed['round'], df_fed['accuracy_f32'],
                marker='o', label='float32')
        ax.plot(df_fed['round'], df_fed['accuracy_i8'],
                marker='s', linestyle='--', label='int8')

        if 'accuracy_combined' in df_fed.columns:
            ax.plot(df_fed['round'], df_fed['accuracy_combined'],
                    marker='^', linestyle=':', label='combined (pruned+int8)')

        if baseline:
            ax.axhline(y=baseline['test_accuracy'], color='grey',
                       linestyle='-.', linewidth=1, label=baseline_label)

        ax.set_xlabel('Communication Round')
        ax.set_ylabel('Accuracy (%)')
        ax.set_title('Federated Learning — Accuracy Convergence')
        ax.legend()
        finish_figure(fig, output / 'analysis_federated_convergence.png', dpi=150, tight=True, show=show)


def plot_federated_frontier(df_fed, output, *, show=False):
    if df_fed is not None:
        fig, ax = plt.subplots(figsize=(9, 5))

        ax.plot(df_fed['cumulative_cost_f32'], df_fed['accuracy_f32'],
                marker='o', label='float32')
        ax.plot(df_fed['cumulative_cost_i8'],  df_fed['accuracy_i8'],
                marker='s', linestyle='--', label='int8')

        if 'cumulative_cost_combined' in df_fed.columns and 'accuracy_combined' in df_fed.columns:
            ax.plot(df_fed['cumulative_cost_combined'], df_fed['accuracy_combined'],
                    marker='^', linestyle=':', label='combined (pruned+int8)')

        ax.set_xlabel('Cumulative Communication Cost (MB)')
        ax.set_ylabel('Accuracy (%)')
        ax.set_title('Efficiency Frontier — Accuracy vs Bandwidth Used')
        ax.legend()
        finish_figure(fig, output / 'analysis_federated_efficiency_frontier.png', dpi=150, tight=True, show=show)


def plot_all_accuracy(df_all, baseline, output, *, show=False):
    if len(df_all) > 0:
        fig, ax = plt.subplots(figsize=(12, 5))

        labels  = df_all['Experiment'].tolist()
        accvals = df_all['Accuracy (%)'].tolist()
        x       = np.arange(len(labels))

        bars = ax.bar(x, accvals, color=plt.cm.tab20.colors[:len(labels)], width=0.6)

        if baseline:
            ax.axhline(y=baseline['test_accuracy'], color='red',
                       linestyle='--', linewidth=1.2, label='Centralised baseline')

        for bar, val in zip(bars, accvals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                    f'{val:.2f}%', ha='center', va='bottom', fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha='right', fontsize=8)
        ax.set_ylabel('Test accuracy (%)')
        ax.set_title('Final Test Accuracy — All Experiments')
        ax.set_ylim([min(accvals) - 2, max(accvals) + 1])
        ax.legend(fontsize=8)
        finish_figure(fig, output / 'analysis_all_accuracy.png', dpi=150, tight=True, show=show)


def plot_federated_cost(federated, baseline, output, *, show=False):
    if federated:
        fed_modes   = [m for m in ['float32', 'int8', 'combined'] if m in federated]
        total_costs = [federated[m]['total_cost_mb']   for m in fed_modes]
        final_accs  = [federated[m]['final_accuracy']  for m in fed_modes]

        x   = np.arange(len(fed_modes))
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))

        # Total cost
        axes[0].bar(x, total_costs, color=['#4C72B0', '#DD8452', '#55A868'], width=0.5)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(fed_modes)
        axes[0].set_ylabel('Total communication cost (MB)')
        axes[0].set_title('Federated: Total Bandwidth Used')
        for xi, v in zip(x, total_costs):
            axes[0].text(xi, v + 0.01, f'{v:.3f} MB', ha='center', fontsize=9)

        # Final accuracy
        axes[1].bar(x, final_accs, color=['#4C72B0', '#DD8452', '#55A868'], width=0.5)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(fed_modes)
        axes[1].set_ylabel('Final test accuracy (%)')
        axes[1].set_title('Federated: Final Accuracy')
        if baseline:
            axes[1].axhline(y=baseline['test_accuracy'], color='red',
                            linestyle='--', linewidth=1, label='Baseline')
            axes[1].legend(fontsize=8)
        for xi, v in zip(x, final_accs):
            axes[1].text(xi, v + 0.05, f'{v:.2f}%', ha='center', fontsize=9)

        finish_figure(fig, output / 'analysis_federated_cost_accuracy.png', dpi=150, tight=True, show=show)
