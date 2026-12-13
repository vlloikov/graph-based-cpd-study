"""Build the detection chart from the archived experiment summary."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).parent
rows = json.loads((root / 'detection_data.json').read_text())['results']
lookup = {(r['scenario'], r['method']): r['detection_pct'] for r in rows}
scenarios = ['rho_0.6', 'rho_0.9', 'mixture_pm0.95']
methods = ['mean', 'pearson', 'knn']
labels = ['Средние', 'Пирсон', 'Граф kNN']
colors = ['#9AA5B4', '#0010A0', '#008E9B']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'pdf.fonttype': 42})
fig, ax = plt.subplots(figsize=(10.5, 3.5))
x = np.arange(3)
width = .23
for i, (method, label, color) in enumerate(zip(methods, labels, colors)):
    values = [lookup[s, method] for s in scenarios]
    bars = ax.bar(x + (i-1)*width, values, width, color=color, label=label, zorder=3)
    ax.bar_label(bars, labels=[f'{v:.1f}'.replace('.', ',') for v in values], padding=3, fontsize=11, color='#182439')
ax.set_xticks(x, ['Умеренная связь (ρ = 0,6)', 'Сильная связь (ρ = 0,9)', 'Скрытая зависимость'])
ax.set_ylim(0, 115)
ax.set_yticks([0,25,50,75,100])
ax.grid(axis='y', color='#DFE5EB', linewidth=.7, zorder=0)
ax.tick_params(length=0, colors='#536175')
for spine in ax.spines.values(): spine.set_visible(False)
ax.legend(loc='upper center', bbox_to_anchor=(.5,1.13), ncol=3, frameon=False)
fig.subplots_adjust(left=.05,right=.99,top=.86,bottom=.15)
fig.savefig(root/'detection.pdf')
