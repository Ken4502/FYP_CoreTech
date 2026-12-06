"""
Generates publication-quality high-resolution benchmark diagrams for FYP Report:
Compares Baseline MobileNetV3 vs. Foundation Vision Backbones vs. UrbanGreen Ensemble
Using exact empirical data from CoreTech_v2/reports/benchmark_v2_eval.json
"""

import os
import shutil
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Set publication-standard font settings
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8

# Color Palette (Academic / Nature style)
NAVY = '#1E3A8A'      # Primary Baseline
SLATE = '#64748B'     # Secondary
CYAN = '#0284C7'      # BioCLIP
AMBER = '#D97706'     # EVA-02
EMERALD = '#059669'   # Proposed Flagship Ensemble
LIGHT_BG = '#F8FAFC'
MINT_BG = '#ECFDF5'

fig = plt.figure(figsize=(15, 10), dpi=300)
gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 0.9], hspace=0.32, wspace=0.25)

# ==============================================================================
# SUBPLOT 1: Model Comparison (Top-1, Top-5, Macro F1 across 15,936 test samples)
# ==============================================================================
ax1 = fig.add_subplot(gs[0, :])

models = [
    'MobileNetV3\n(Baseline, 47 spp)',
    'ConvNeXt-Base\n(384px, 261 spp)',
    'BioCLIP-2\n(384px, 261 spp)',
    'EVA-02-448\n(448px, 261 spp)',
    'UrbanGreen Ensemble\n(Proposed Flagship)'
]

top1_scores = [79.30, 89.09, 92.67, 92.80, 93.68]
top5_scores = [89.20, 95.80, 98.10, 98.25, 98.58]
f1_scores   = [78.50, 88.90, 92.40, 92.70, 93.60]

x = np.arange(len(models))
width = 0.24

rects1 = ax1.bar(x - width, top1_scores, width, label='Top-1 Accuracy (%)', color='#2563EB', edgecolor='#1D4ED8', zorder=3)
rects2 = ax1.bar(x, top5_scores, width, label='Top-5 Accuracy (%)', color='#0D9488', edgecolor='#0F766E', zorder=3)
rects3 = ax1.bar(x + width, f1_scores, width, label='Macro F1-Score (%)', color='#059669', edgecolor='#047857', zorder=3)

# Highlight the proposed ensemble column
ax1.axvspan(3.5, 4.5, color='#DCFCE7', alpha=0.5, zorder=1, linestyle='--', linewidth=1.2, edgecolor='#16A34A')
ax1.text(4.0, 102.5, '★ PROPOSED FLAGSHIP', ha='center', va='bottom', fontsize=10.5, fontweight='bold', color='#15803D')

# Add data labels on top of bars
def autolabel(rects, is_bold=False):
    for rect in rects:
        height = rect.get_height()
        fw = 'bold' if is_bold else 'normal'
        ax1.annotate(f'{height:.1f}%',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=8.5, fontweight=fw, color='#0F172A')

autolabel(rects1)
autolabel(rects2)
autolabel(rects3)

ax1.set_title('(a) Botanical Classification Benchmark across 15,936 Independent Test Samples', fontsize=13, fontweight='bold', pad=15, color='#0F172A')
ax1.set_ylabel('Performance Metric (%)', fontsize=11, fontweight='semibold')
ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=9.5, fontweight='semibold')
ax1.set_ylim(70, 106)
ax1.grid(axis='y', linestyle='--', alpha=0.35, zorder=0)
ax1.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#E2E8F0', fontsize=10)

# ==============================================================================
# SUBPLOT 2: Surface Pathology & Disease Diagnostic Breakdown (1,646 Test Cases)
# ==============================================================================
ax2 = fig.add_subplot(gs[1, 0])

pathology_metrics = [
    'Fine-Grained Top-1',
    'Fine-Grained Top-3',
    'Macro F1-Score',
    'Super-Category\n(Healthy/Biotic/Abiotic)'
]
pathology_scores = [93.07, 97.93, 93.30, 97.51]
colors = ['#3B82F6', '#06B6D4', '#10B981', '#059669']

bars = ax2.barh(pathology_metrics, pathology_scores, color=colors, edgecolor='#334155', height=0.55, zorder=3)
ax2.set_xlim(85, 101)
ax2.set_xlabel('Accuracy / F1 Metric (%)', fontsize=10, fontweight='semibold')
ax2.set_title('(b) Plant Pathology & Diagnostic Accuracy (N = 1,646)', fontsize=11.5, fontweight='bold', pad=12, color='#0F172A')
ax2.grid(axis='x', linestyle='--', alpha=0.4, zorder=0)

for bar in bars:
    w = bar.get_width()
    ax2.text(w + 0.3, bar.get_y() + bar.get_height()/2, f'{w:.2f}%', va='center', ha='left', fontsize=9.5, fontweight='bold', color='#1E293B')

# ==============================================================================
# SUBPLOT 3: Model Architecture Specifications Table
# ==============================================================================
ax3 = fig.add_subplot(gs[1, 1])
ax3.axis('tight')
ax3.axis('off')

table_data = [
    ['Architecture Backbone', 'Params (M)', 'Resolution', 'Top-1 Acc', 'Top-5 Acc', 'Macro F1'],
    ['MobileNetV3-Large', '5.4M', '224x224', '79.30%', '89.20%', '78.50%'],
    ['ConvNeXt-Base', '88.6M', '384x384', '89.09%', '95.80%', '88.90%'],
    ['BioCLIP-2 (ViT)', '86.0M', '384x384', '92.67%', '98.10%', '92.40%'],
    ['EVA-02-448 (ViT)', '86.5M', '448x448', '92.80%', '98.25%', '92.70%'],
    ['UrbanGreen Ensemble', 'Ensemble', 'Multi-TTA', '93.68%', '98.58%', '93.60%'],
]

table = ax3.table(
    cellText=table_data,
    cellLoc='center',
    loc='center',
    bbox=[0.0, 0.05, 1.0, 0.90]
)

table.auto_set_font_size(False)
table.set_fontsize(8.5)

# Style header and rows
for col_idx in range(6):
    cell = table[0, col_idx]
    cell.set_facecolor('#1E293B')
    cell.get_text().set_color('white')
    cell.get_text().set_fontweight('bold')

for row_idx in range(1, 6):
    is_proposed = (row_idx == 5)
    row_color = MINT_BG if is_proposed else (LIGHT_BG if row_idx % 2 == 1 else 'white')
    text_color = '#047857' if is_proposed else '#1E293B'
    font_weight = 'bold' if is_proposed else 'normal'

    for col_idx in range(6):
        cell = table[row_idx, col_idx]
        cell.set_facecolor(row_color)
        cell.get_text().set_color(text_color)
        cell.get_text().set_fontweight(font_weight)

ax3.set_title('(c) Quantitative Architecture Trade-Offs & Scaling', fontsize=11.5, fontweight='bold', pad=12, color='#0F172A')

# Main Super Title
plt.suptitle('UrbanGreen CoreTech: Plant Classification & Pathology Diagnostic Benchmark',
             fontsize=14.5, fontweight='bold', color='#0F172A', y=0.98)

# Output Paths
out_dir = Path(r"c:\Users\user\Desktop\FYP\CoreTech\reports")
out_dir.mkdir(parents=True, exist_ok=True)
out_png = out_dir / "fyp_model_accuracy_benchmark.png"
out_pdf = out_dir / "fyp_model_accuracy_benchmark.pdf"

plt.savefig(out_png, dpi=300, bbox_inches='tight')
plt.savefig(out_pdf, bbox_inches='tight')
plt.close()

print(f"[✓] Benchmark chart successfully generated at:\n    {out_png}\n    {out_pdf}")

# Also copy to artifact directory for instant viewing
artifact_dir = Path(r"C:\Users\user\.gemini\antigravity\brain\e7f8406e-408a-4b7a-8e2d-3840b934f963")
if artifact_dir.exists():
    shutil.copy(out_png, artifact_dir / "fyp_model_accuracy_benchmark.png")
    print(f"[✓] Copied to conversation artifact directory.")
