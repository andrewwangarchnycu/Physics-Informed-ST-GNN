"""
generate_nsga2_convergence_figure_en.py
=======================================
English version of generate_nsga2_convergence_figure.py, same REAL NSGA-II
run data (07_optimization/outputs/nsga2_real_run.json), all labels in
English. Panel (b) also draws the Pareto-front line (staircase connecting
the sorted non-dominated points) in addition to the scatter.

Produces:
  figures/fig_nsga2_convergence_en.pdf
  figures/fig_nsga2_convergence_en.png
"""
import sys, json
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

_SCRIPT_DIR = Path(__file__).resolve().parent
FIG_DIR = _SCRIPT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

RUN_JSON = _SCRIPT_DIR.parent / "07_optimization" / "outputs" / "nsga2_real_run.json"

mpl.rcParams.update({
    "font.family": "Arial", "font.size": 9.5,
    "axes.unicode_minus": False,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

with open(RUN_JSON, encoding="utf-8") as f:
    run = json.load(f)

hist = run["history"]
gens = [h["generation"] for h in hist]
best_utci = [h["best_utci"] for h in hist]
best_green = [h["best_green"] for h in hist]
n_feasible = [h["n_feasible"] for h in hist]
pareto_count = [h["pareto_count"] for h in hist]
pareto = run["final_pareto"]

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
axA, axB = axes

# --- Panel (a): convergence curves ---
c_utci, c_green = "#c9463d", "#3a8f5b"
l1, = axA.plot(gens, best_utci, color=c_utci, linewidth=1.8, marker="o", markersize=2.5,
               label="Best UTCI (°C, lower is better)")
axA.set_xlabel("Generation")
axA.set_ylabel("Population-best global-mean UTCI (°C)", color=c_utci)
axA.tick_params(axis="y", labelcolor=c_utci)
axA.set_title("(a) Convergence curve (real GNN fitness evaluation)")
axA.grid(alpha=0.25)

axA2 = axA.twinx()
l2, = axA2.plot(gens, best_green, color=c_green, linewidth=1.8, marker="s", markersize=2.5,
                label="Best green ratio")
axA2.set_ylabel("Population-best green ratio", color=c_green)
axA2.tick_params(axis="y", labelcolor=c_green)

axA.legend(handles=[l1, l2], loc="center right", fontsize=8, framealpha=0.9)

# --- Panel (b): final Pareto front scatter + front line ---
pts = sorted(zip(pareto, [p["mean_utci"] for p in pareto], [p["green_ratio"] for p in pareto]),
             key=lambda t: t[1])
pareto_sorted = [t[0] for t in pts]
utci_vals = [t[1] for t in pts]
green_vals = [t[2] for t in pts]
far_vals = [p["far"] for p in pareto_sorted]

# Staircase Pareto-front line: for lower UTCI (better) trace the
# non-decreasing-in-x, non-increasing-in-y envelope through the sorted points.
axB.step(utci_vals, green_vals, where="post", color="#555555", linewidth=1.2,
          linestyle="--", zorder=2, label="Pareto front")

sc = axB.scatter(utci_vals, green_vals, c=far_vals, cmap="viridis", s=55,
                  edgecolors="black", linewidths=0.5, zorder=3)
axB.set_xlabel("Mean UTCI (°C, lower is better)")
axB.set_ylabel("Green ratio (higher is better)")
axB.set_title(f"(b) Final-generation Pareto front (n={len(pareto)})")
axB.grid(alpha=0.25)
axB.legend(loc="best", fontsize=8, framealpha=0.9)
cb = fig.colorbar(sc, ax=axB, shrink=0.85)
cb.set_label("FAR (floor area ratio)", fontsize=8.5)

fig.suptitle("NSGA-II real convergence result (PIN-ST-GNN V2 checkpoint, pop=40, gen=50, seed=42)",
             fontsize=11.5, fontweight="bold", y=1.02)
fig.tight_layout()

out_pdf = FIG_DIR / "fig_nsga2_convergence_en.pdf"
out_png = FIG_DIR / "fig_nsga2_convergence_en.png"
fig.savefig(out_pdf)
fig.savefig(out_png)
print(f"Saved: {out_pdf}\n       {out_png}")
print(f"Final gen: best_utci={best_utci[-1]}, best_green={best_green[-1]}, "
      f"n_feasible={n_feasible[-1]}, pareto_count={pareto_count[-1]}")
print(f"Pareto FAR range: {min(far_vals):.3f}-{max(far_vals):.3f}, "
      f"UTCI range: {min(utci_vals):.2f}-{max(utci_vals):.2f}, "
      f"green range: {min(green_vals):.4f}-{max(green_vals):.4f}")
