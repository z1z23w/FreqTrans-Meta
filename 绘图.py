import numpy as np
import matplotlib.pyplot as plt

methods = [
    'CCA', 'FBCCA', 'TRCA', 'TDCA',
    'EEGNet', 'SSVEPformer', 'FreqTrans', 'FreqTrans-Meta'
]

beta_means = np.array([43.29, 55.52, 59.11, 64.30, 71.50, 81.10, 84.21, 85.04])
beta_stds  = np.array([27.89, 23.59, 23.61, 22.10, 18.50, 17.20, 16.46, 15.92])

bench_means = np.array([48.15, 61.20, 68.55, 72.10, 78.30, 82.50, 86.10, 87.51])
bench_stds  = np.array([25.30, 22.15, 21.40, 19.80, 16.20, 14.10, 13.20, 12.05])

x = np.arange(len(methods))
width = 0.38

fig, ax = plt.subplots(figsize=(8, 4.5))

ax.bar(x - width/2, beta_means, width, yerr=beta_stds, capsize=3, label='BETA')
ax.bar(x + width/2, bench_means, width, yerr=bench_stds, capsize=3, label='Benchmark')

ax.set_ylabel('Accuracy (%)')
ax.set_xticks(x)
ax.set_xticklabels(methods, rotation=30, ha='right')
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.4)

plt.tight_layout()
plt.savefig('FigX_BETA_Benchmark_comparison.png', dpi=300)
plt.show()
