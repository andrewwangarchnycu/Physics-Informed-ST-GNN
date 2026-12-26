"""
generate_lit_utci_figure.py
================================
Original schematic diagram (not copied from any source paper) for
Thesis_GIA chapter 2, subsec:thermal_indices:
  the six-tier UTCI thermal-stress classification, annotated with the
  Taiwan-context empirical range this thesis repeatedly cites
  (>=38 degC common in summer noon; su2023outdoor canyon H/W findings)

Note: the panel that used to sit alongside this one (a hand-redrawn
approximation of the Fiala multi-node model feeding UTCI) has been
replaced in the thesis by the actual published reference figures the
author supplied (figures/fig_lit_utci_fiala_concept.png, converted from
"Concept of UTCI-Fiala model (Fiala et al. 2011).webp", and
figures/fig_lit_thermoreg_schematic.png, converted from "a, b Schematic
representation of human physiological and behavioural thermoregulation
(after Fiala et al. 2001; Havenith 2001).webp") -- see fig:lit_utci_factors
in chapters/2-relatedwork.tex. This script now only produces the
Taiwan-context classification panel, kept as its own original figure
(fig:lit_utci_taiwan).

House style: matches fig_overview_pistgnn_white.png -- panel keeps its
severity color scale (a legitimate ordinal classification convention, akin
to the reference style's own coloured relation tags) but muted and framed
to match.

Produces:
  figures/fig_lit_utci_taiwan_context.pdf
  figures/fig_lit_utci_taiwan_context.png
"""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from thesis_diagram_style import apply_rcparams

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

_SCRIPT_DIR = Path(__file__).resolve().parent
FIG_DIR = _SCRIPT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
apply_rcparams(9.5)

fig, ax = plt.subplots(figsize=(7.2, 6.6))

# ── UTCI six-tier thermal-stress classification with Taiwan context ──
ax.set_xlim(0, 10)
ax.set_ylim(-0.9, 9)
ax.set_xticks([]); ax.set_yticks([])
for spine in ax.spines.values():
    spine.set_visible(True); spine.set_linewidth(1.3); spine.set_color("black")
ax.set_title("UTCI 六等熱壓力分級與台灣夏季在地實測脈絡", fontsize=11, fontweight="bold")

# muted, monochrome-compatible severity ramp (still ordinal/informative,
# but desaturated relative to the earlier saturated red-orange-green-blue set)
tiers = [
    ("極端熱壓力", "> 46", "#5c1414"),
    ("很強熱壓力", "38 – 46", "#8a3a1f"),
    ("強烈熱壓力", "32 – 38", "#a86a35"),
    ("中度熱壓力", "26 – 32", "#b89a55"),
    ("無熱壓力（舒適）", "9 – 26", "#6f8a63"),
    ("輕度至中度冷壓力", "< 9", "#4a6a8a"),
]

def tierbox(x, y, w, h, text, color, fontsize=9.5):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.06",
                        linewidth=1.0, edgecolor="black", facecolor=color, alpha=0.88)
    ax.add_patch(b)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
             fontsize=fontsize, color="white", fontweight="bold", linespacing=1.3)

y0 = 8.1
bar_h = 1.15
for name, rng, color in tiers:
    tierbox(0.3, y0 - bar_h, 6.0, bar_h - 0.12, f"{name}\nUTCI {rng} °C", color)
    y0 -= bar_h

ax.annotate("台灣夏至正午街谷常態\nUTCI > 38 °C\n(Su, 2023)",
            xy=(6.5, 5.7), xytext=(6.5, 5.7), fontsize=9.2, color="black",
            fontweight="bold", ha="left", va="center")
brace = FancyArrowPatch((6.35, 6.9), (6.35, 4.5), arrowstyle="-", mutation_scale=1,
                         linewidth=1.6, color="black", connectionstyle="arc3,rad=0.15")
ax.add_patch(brace)

ax.text(3.3, -0.15,
        "高密度街廓因風速增強與遮蔭效果，\n"
        "正午熱舒適表現可能優於低密度\n"
        "開闊街廓（非單調之密度—熱舒適關係）",
        ha="center", fontsize=8.8, color="#222222", style="italic",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#ececec", edgecolor="black", linewidth=0.9))

fig.tight_layout()

out_pdf = FIG_DIR / "fig_lit_utci_taiwan_context.pdf"
out_png = FIG_DIR / "fig_lit_utci_taiwan_context.png"
fig.savefig(out_pdf)
fig.savefig(out_png)
print(f"Saved: {out_pdf}\n       {out_png}")
