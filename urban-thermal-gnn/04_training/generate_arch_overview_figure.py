"""
generate_arch_overview_figure.py
===================================
Redraw of fig_arch_clean.png (referenced as fig:arch_pipeline in Thesis_GIA
Ch3 subsec:model_overview): a compact box-and-arrow summary of the model's
computational core -- input (object + air node features) -> RGCN+LSTM ->
output UTCI field, with the physics-informed loss constraint annotated.

House style: matches fig_overview_pistgnn_white.png -- white background,
white component boxes with black borders, black arrows, bold bilingual
labels; colour reserved for small stage-reference tags only.

Layout note: text inside the boxes was doubled in font size on user
request. A fixed-width horizontal 3-column layout has no room to grow
that much (LaTeX \\includegraphics width is capped at the page width), so
the diagram was redesigned as a vertical flow (inputs on top -> core ->
output at bottom, physics loss as a side constraint on core) to give each
box the full canvas width instead of splitting it three ways. Figure
height grows accordingly -- that's free real estate on the page, unlike
width.

Produces:
  figures/fig_arch_clean.png/pdf
"""
import sys
from pathlib import Path
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from thesis_diagram_style import apply_rcparams, zone, box, arrow, tag, ACCENTS

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

_SCRIPT_DIR = Path(__file__).resolve().parent
FIG_DIR = _SCRIPT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
apply_rcparams(9.6)

fig, ax = plt.subplots(figsize=(11, 7.6))
ax.set_xlim(0, 11)
ax.set_ylim(2.2, 10.6)
ax.axis("off")

# --- inputs (row 1, full canvas width split two ways) ---
box(ax, 0.3, 8.05, 5.0, 1.9, "物件節點\nObject Nodes\n$(N_{\\mathrm{obj}}, 7)$", 18.6)
box(ax, 5.7, 8.05, 5.0, 1.9, "空氣節點\nAir Nodes\n$(N_{\\mathrm{air}}, T{=}11, 9)$", 18.6)

# --- core (row 2, centred-left; physics box sits to its right) ---
box(ax, 2.0, 5.35, 4.6, 1.9, "RGCN 空間建模\n+\nLSTM 時序融合", 18.6)

# --- physics loss annotation (row 2, to the right of core, feeds left into it) ---
box(ax, 7.2, 5.35, 3.5, 1.9, "物理引導損失函數\n$\\mathcal{L}_{\\mathrm{rad}}, \\mathcal{L}_{\\mathrm{temp}}, \\mathcal{L}_{\\mathrm{wind}}$", 17.6)

arrow(ax, (2.8, 8.05), (3.5, 7.25))
arrow(ax, (8.2, 8.05), (5.9, 7.25))
arrow(ax, (7.2, 6.3), (6.6, 6.3))

# --- output (row 3, below core, fed straight down from it) ---
box(ax, 2.0, 2.55, 4.6, 1.9, "UTCI 熱壓力場\n$(N_{\\mathrm{air}}, T{=}11)$", 18.6)
arrow(ax, (4.3, 5.35), (4.3, 4.45))

tag(ax, 0.95, 9.65, "輸入", ACCENTS[2], fontsize=15)
tag(ax, 2.6, 6.95, "核心", ACCENTS[3], fontsize=15)
tag(ax, 7.5, 6.95, "物理約束", ACCENTS[0], fontsize=15)
tag(ax, 2.6, 4.15, "輸出", ACCENTS[1], fontsize=15)

ax.text(5.5, 10.2, "PI-ST-GNN 整合運算框架示意圖", ha="center", fontsize=17, fontweight="bold", color="#000000")

fig.tight_layout()

out_pdf = FIG_DIR / "fig_arch_clean.pdf"
out_png = FIG_DIR / "fig_arch_clean.png"
fig.savefig(out_pdf)
fig.savefig(out_png)
print(f"Saved: {out_pdf}\n       {out_png}")
