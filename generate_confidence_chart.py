import matplotlib.pyplot as plt
import numpy as np

# Set font to match Scopus style
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']

# Data
scenarios = [
    'Format Baku\n(Baseline)', 
    'Anomali Spasi\n("24cbm")', 
    'Fragmentasi Token\n("08...")', 
    'Singkatan Ekstrem\n("WB")'
]
confidence_scores = [99.9, 89.0, 66.0, 64.7]

# Colors
colors = ['#1F4E79', '#D9534F', '#D9534F', '#D9534F'] # Navy blue for baseline, red for errors

fig, ax = plt.subplots(figsize=(10, 6))

# Create bars
bars = ax.bar(scenarios, confidence_scores, color=colors, width=0.5, edgecolor='black')

# Format axes
ax.set_ylim(0, 110)
ax.set_ylabel('Confidence Score (%)', fontweight='bold', fontsize=12)
ax.set_xlabel('Kondisi Input Teks (Error Analysis)', fontweight='bold', fontsize=12)
ax.set_title('Degradasi Confidence Score NER pada Teks Informal Ekstrem', fontweight='bold', fontsize=14, pad=20)

# Add grid lines
ax.yaxis.grid(True, linestyle='--', alpha=0.7, color='#CCCCCC')
ax.set_axisbelow(True)

# Format ticks
ax.tick_params(axis='both', which='major', labelsize=11)

# Add value labels on top of bars
for bar in bars:
    height = bar.get_height()
    ax.annotate(f'{height}%',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),  # 3 points vertical offset
                textcoords="offset points",
                ha='center', va='bottom', fontweight='bold', fontsize=11)

# Add border
for spine in ax.spines.values():
    spine.set_edgecolor('black')
    spine.set_linewidth(1.5)

plt.tight_layout()
plt.savefig('chart_confidence_drop.png', dpi=300, bbox_inches='tight')
plt.close()

print("Confidence drop chart generated.")
