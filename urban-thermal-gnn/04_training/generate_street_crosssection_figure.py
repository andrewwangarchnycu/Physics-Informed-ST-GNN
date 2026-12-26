"""
generate_street_crosssection_figure.py
================================
Street/urban cross-section schematic requested by the thesis committee for
Thesis_GIA chapter 3 (sec:framework / sec:graph_construction): a side-view
diagram showing solar angle, building shadow, tree shade, and pedestrian
UTCI thermal-stress geometry together with the fixed-height, evenly-spaced
air-node sampling actually used by the heterogeneous graph (single 1.5m
pedestrian-height plane, real-scene grid spacing of 4m -- see
build_sensor_grid() in 01_data_generation/scripts/12_build_honeybee_model_v5.py;
air nodes are NOT sampled at multiple vertical heights, corrected from an
earlier draft that mistakenly showed a multi-height column).

House style: matches fig_overview_pistgnn_white.png -- white background,
black-outlined geometry, bold black bilingual-adjacent labels, grayscale
throughout. Colour is kept only for the tree canopy and the sun/sunlight
rays (the two exceptions requested by the committee); every other element
(shadow, air nodes, pedestrian silhouettes, thermal-stress markers) is
grayscale, differentiated by shade/fill/marker style instead of hue.

Produces:
  figures/fig_street_crosssection.pdf
  figures/fig_street_crosssection.png
"""
import sys
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle, Wedge
from matplotlib.lines import Line2D
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

_SCRIPT_DIR = Path(__file__).resolve().parent
FIG_DIR = _SCRIPT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "Microsoft JhengHei", "font.size": 9.5,
    "axes.unicode_minus": False,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.facecolor": "white", "figure.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

TEXT_MAIN = "#000000"
C_BLDG   = "#5a5a5a"
C_TREE   = "#6f8a63"
C_SUN    = "#c9832f"
C_SHADOW = "#3a3a3a"
C_AIR    = "#707070"
C_HOT    = "#1a1a1a"
C_COOL   = "#bfbfbf"
C_GROUND = "#8a8a8a"
C_PED_HEAD = "#cfcfcf"
C_PED_BODY = "#4a4a4a"
C_TRUNK  = "#4a4a4a"

fig, ax = plt.subplots(figsize=(13, 7.5))
ax.set_xlim(-2, 32)
ax.set_ylim(-1.5, 16)
ax.set_xticks([]); ax.set_yticks([])
for spine in ax.spines.values():
    spine.set_visible(True); spine.set_linewidth(1.3); spine.set_color("black")

# ── ground ──
ax.add_patch(Rectangle((-2, -1.5), 34, 1.5, facecolor=C_GROUND, edgecolor="none", alpha=0.35))
ax.plot([-2, 32], [0, 0], color="#555555", linewidth=1.2)

# ── two buildings framing a street canyon ──
b1 = Rectangle((0, 0), 6, 14, facecolor=C_BLDG, edgecolor="black", linewidth=1.1)
b2 = Rectangle((24, 0), 6, 9, facecolor=C_BLDG, edgecolor="black", linewidth=1.1)
ax.add_patch(b1); ax.add_patch(b2)
ax.text(3, 14.5, "建築 A", ha="center", fontsize=9, fontweight="bold")
ax.text(27, 9.5, "建築 B", ha="center", fontsize=9, fontweight="bold")

# ── street tree with canopy ──
tree_x, tree_trunk_h, canopy_r = 14.0, 2.2, 2.3
ax.plot([tree_x, tree_x], [0, tree_trunk_h], color=C_TRUNK, linewidth=4, solid_capstyle="round")
canopy_cy = tree_trunk_h + canopy_r * 0.75
ax.add_patch(Circle((tree_x, canopy_cy), canopy_r, facecolor=C_TREE, edgecolor="#3f5c33", alpha=0.85, linewidth=1.0))
ax.text(tree_x, canopy_cy + canopy_r + 0.6, "喬木冠層\n（樹蔭）", ha="center", fontsize=8.5, color=TEXT_MAIN, fontweight="bold")

# ── sun and incoming solar rays at a low afternoon angle (sun sits at the
# upper-right, consistent with rays travelling down-left onto building A) ──
sun_x, sun_y = 29.5, 15.3
ax.add_patch(Circle((sun_x, sun_y), 0.55, facecolor=C_SUN, edgecolor="black", linewidth=1.0, zorder=6))
ax.text(sun_x, sun_y + 0.9, "太陽", ha="center", fontsize=8.5, color=TEXT_MAIN, fontweight="bold")

sun_angle_deg = 35  # elevation angle above horizon, illustrative
ray_dx, ray_dy = np.cos(np.radians(180 - sun_angle_deg)), -np.sin(np.radians(sun_angle_deg))
for start_x in [9, 15, 21, 29]:
    x0, y0 = start_x, 16.0
    length = 20
    x1, y1 = x0 + ray_dx * length, y0 + ray_dy * length
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10,
                                  linewidth=1.1, color=C_SUN, alpha=0.85, linestyle="--"))
ax.annotate("", xy=(6, 8), xytext=(6, 14),
            arrowprops=dict(arrowstyle="-", color="none"))
ax.text(6.6, 12.3, r"太陽仰角 $\theta_{sol}$", fontsize=8.5, color=TEXT_MAIN, fontweight="bold", rotation=-35)

# ── building A cast shadow on the ground (dark band to the right of A) ──
shadow_end = 6 + 14.0 / np.tan(np.radians(sun_angle_deg))
shadow_end = min(shadow_end, 24)
ax.add_patch(Rectangle((6, 0), shadow_end - 6, 0.35, facecolor=C_SHADOW, edgecolor="none", alpha=0.75, zorder=2))
ax.annotate("建築 A 陰影範圍", xy=(10.7, 0.35), xytext=(10.7, 2.9),
            ha="center", fontsize=8.3, color=TEXT_MAIN, fontweight="bold",
            arrowprops=dict(arrowstyle="-|>", color=C_SHADOW, lw=1.0))

# tree shade footprint on the ground
ax.add_patch(Rectangle((tree_x - canopy_r * 0.9, 0), canopy_r * 1.8, 0.35, facecolor=C_TREE, alpha=0.7, edgecolor="none", zorder=2))

# ── pedestrian silhouette at street level, with UTCI thermal-stress marker ──
ped_x = 19.0
ax.add_patch(Circle((ped_x, 1.55), 0.35, facecolor=C_PED_HEAD, edgecolor="black", linewidth=0.8, zorder=6))
ax.add_patch(Rectangle((ped_x - 0.28, 0.15), 0.56, 1.25, facecolor=C_PED_BODY, edgecolor="black", linewidth=0.8, zorder=6))
ax.text(ped_x, -0.9, "行人", ha="center", fontsize=8.5, color=TEXT_MAIN)
ax.annotate("高熱壓力\nUTCI > 38°C\n（曝曬於街谷中段）", xy=(ped_x, 2.0), xytext=(ped_x + 3.0, 4.5),
            fontsize=8.3, color=TEXT_MAIN, fontweight="bold", ha="left",
            arrowprops=dict(arrowstyle="-|>", color=C_HOT, lw=1.4))

ped2_x = 13.3
ax.add_patch(Circle((ped2_x, 1.55), 0.35, facecolor=C_PED_HEAD, edgecolor="black", linewidth=0.8, zorder=6))
ax.add_patch(Rectangle((ped2_x - 0.28, 0.15), 0.56, 1.25, facecolor=C_PED_BODY, edgecolor="black", linewidth=0.8, zorder=6))
ax.annotate("低熱壓力\nUTCI < 32°C\n（樹蔭遮蔽）", xy=(ped2_x, 2.0), xytext=(ped2_x - 4.6, 5.4),
            fontsize=8.3, color=TEXT_MAIN, fontweight="bold", ha="left",
            arrowprops=dict(arrowstyle="-|>", color="#7a7a7a", lw=1.2, linestyle="--"))

# ── air nodes: single fixed pedestrian-height plane, evenly spaced ──
air_h = 1.55  # matches pedestrian head height -- same fixed evaluation height
air_xs = np.arange(6.5, 24.0, 2.6)
ax.plot([air_xs[0], air_xs[-1]], [air_h, air_h], color=C_AIR, linewidth=1.0, linestyle=":", zorder=4, alpha=0.7)
for x in air_xs:
    ax.add_patch(Circle((x, air_h), 0.28, facecolor=C_AIR, edgecolor="black", linewidth=0.8, zorder=5))

# horizontal spacing annotation between the first two nodes
ax.annotate("", xy=(air_xs[0], air_h + 1.1), xytext=(air_xs[1], air_h + 1.1),
            arrowprops=dict(arrowstyle="<->", color=TEXT_MAIN, lw=1.0))
ax.text((air_xs[0] + air_xs[1]) / 2, air_h + 1.5, "空氣節點\n水平間距\n4公尺",
        ha="center", fontsize=8.3, color=TEXT_MAIN, fontweight="bold")

# vertical fixed-height annotation at the first node
ax.annotate("", xy=(air_xs[0] - 0.9, 0), xytext=(air_xs[0] - 0.9, air_h),
            arrowprops=dict(arrowstyle="<->", color=TEXT_MAIN, lw=1.0))
ax.text(air_xs[0] - 1.5, air_h / 2, "高1.5公尺", ha="center", fontsize=8.3, color=TEXT_MAIN,
        fontweight="bold", rotation=90)

# ── street canyon aspect ratio annotation H/W ──
ax.annotate("", xy=(0, -0.9), xytext=(24, -0.9),
            arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.1))
ax.text(12, -1.3, r"街谷寬度 $W$", ha="center", fontsize=8.5)
ax.annotate("", xy=(-0.9, 0), xytext=(-0.9, 14),
            arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.1))
ax.text(-1.5, 7, r"$H$", ha="center", fontsize=8.5, rotation=90)

legend_elems = [
    Line2D([0], [0], color=C_SUN, lw=1.6, linestyle="--", label="太陽短波輻射入射角"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor=C_SHADOW, alpha=0.75, markersize=11, label="建築陰影範圍"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor=C_TREE, markersize=11, label="喬木樹蔭範圍"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=C_AIR, markeredgecolor="black", markersize=9, label="空氣節點"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=C_HOT, markeredgecolor="black", markersize=9, label="高熱壓力行人位置"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=C_COOL, markeredgecolor="black", markersize=9, label="低熱壓力行人位置"),
]
ax.legend(handles=legend_elems, loc="lower center", bbox_to_anchor=(0.5, -0.16),
          ncol=3, fontsize=8.2, frameon=False)

fig.suptitle("都市街道剖面示意：太陽角度、建築陰影、喬木樹蔭與行人熱壓力之幾何關係", fontsize=12.5, fontweight="bold", y=1.02)
fig.tight_layout()

out_pdf = FIG_DIR / "fig_street_crosssection.pdf"
out_png = FIG_DIR / "fig_street_crosssection.png"
fig.savefig(out_pdf)
fig.savefig(out_png)
print(f"Saved: {out_pdf}\n       {out_png}")
