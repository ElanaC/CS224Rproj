"""Generate poster graphs for CS224R final project."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── Graph 1: CLIP-only A / B / C v2 ─────────────────────────────────────────
conditions = ["A\n(vision-only BC)", "B\n(vision+lang BC)", "C v2\n(BC-reg SAC)"]
success    = [0.00, 0.00, 0.10]
alignment  = [0.46, 0.52, 0.64]
compliance = [None, 0.52, 0.64]

x = np.arange(3)
w = 0.22
bar_colors = ["#4878cf", "#f89641", "#6acc65"]

fig, ax = plt.subplots(figsize=(10, 5.5))

for i in range(3):
    ax.bar(x[i] - w, success[i], w, color=bar_colors[i], alpha=0.95,
           edgecolor="white", linewidth=0.8)
    ax.bar(x[i], alignment[i], w, color=bar_colors[i], alpha=0.70,
           hatch="///", edgecolor="white", linewidth=0.8)
    if compliance[i] is not None:
        ax.bar(x[i] + w, compliance[i], w, color=bar_colors[i], alpha=0.45,
               hatch="xxx", edgecolor="white", linewidth=0.8)

    ax.text(x[i] - w, success[i] + 0.015, f"{success[i]:.0%}",
            ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.text(x[i], alignment[i] + 0.015, f"{alignment[i]:.0%}",
            ha="center", va="bottom", fontsize=10, fontweight="bold")
    if compliance[i] is not None:
        ax.text(x[i] + w, compliance[i] + 0.015, f"{compliance[i]:.0%}",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    else:
        ax.text(x[i] + w, 0.02, "N/A",
                ha="center", va="bottom", fontsize=9, color="gray")

ax.set_xticks(x)
ax.set_xticklabels(conditions, fontsize=12)
ax.set_ylim(0, 0.82)
ax.set_ylabel("Rate", fontsize=12)
ax.set_title("CLIP-only: Conditions A / B / C v2  (50 episodes, random layout)",
             fontsize=13, pad=12)
ax.yaxis.grid(True, alpha=0.35, linestyle="--")
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

legend_handles = [
    mpatches.Patch(facecolor="gray", alpha=0.95, label="Task Success (lift)"),
    mpatches.Patch(facecolor="gray", alpha=0.70, hatch="///", label="Task Alignment (<12 cm)"),
    mpatches.Patch(facecolor="gray", alpha=0.45, hatch="xxx", label="Language Compliance (B/C only)"),
]
ax.legend(handles=legend_handles, fontsize=10, loc="upper left", framealpha=0.9)

fig.tight_layout()
fig.savefig("results/poster_clip_abc_final.png", dpi=180, bbox_inches="tight")
print("Saved results/poster_clip_abc_final.png")
plt.close(fig)


# ── Graph 2: Condition C v2 — CLIP-only vs Proprio ──────────────────────────
fig2, ax2 = plt.subplots(figsize=(8, 5.5))

variants = ["CLIP-only", "CLIP + Proprio"]
align_v  = [0.64, 0.30]
comp_v   = [0.64, 0.30]
succ_v   = [0.10, 0.12]
xv = np.arange(2)
wv = 0.22

metric_colors = ["#4393c3", "#9970ab", "#d6604d"]
labels_m = ["Task Alignment", "Language Compliance", "Task Success (lift)"]

for j, (vals, col, lbl) in enumerate(zip([align_v, comp_v, succ_v], metric_colors, labels_m)):
    ax2.bar(xv + (j - 1) * wv, vals, wv, color=col, alpha=0.88,
            label=lbl, edgecolor="white", linewidth=0.8)
    for i, v in enumerate(vals):
        ax2.text(xv[i] + (j - 1) * wv, v + 0.015, f"{v:.0%}",
                 ha="center", va="bottom", fontsize=11, fontweight="bold")

ax2.set_xticks(xv)
ax2.set_xticklabels(variants, fontsize=13)
ax2.set_ylim(0, 0.82)
ax2.set_ylabel("Rate", fontsize=12)
ax2.set_title("Condition C v2: CLIP-only vs CLIP + Proprioception  (50 episodes)",
              fontsize=13, pad=12)
ax2.yaxis.grid(True, alpha=0.35, linestyle="--")
ax2.set_axisbelow(True)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(fontsize=11, loc="upper right", framealpha=0.9)

fig2.tight_layout()
fig2.savefig("results/poster_proprio_comparison.png", dpi=180, bbox_inches="tight")
print("Saved results/poster_proprio_comparison.png")
plt.close(fig2)


# ── Graph 3: Summary table ───────────────────────────────────────────────────
fig3, ax3 = plt.subplots(figsize=(10, 3.4))
ax3.axis("off")

table_data = [
    ["A  —  Vision-only BC",      "CLIP",         "0%",  "46%", "—"],
    ["B  —  Vision+Language BC",  "CLIP",         "0%",  "52%", "52%"],
    ["C v2  —  BC-reg SAC",       "CLIP",         "10%", "64%", "64%"],
    ["A  —  Vision-only BC",      "CLIP + Proprio","0%", "56%", "—"],
    ["B  —  Vision+Language BC",  "CLIP + Proprio","0%", "64%", "64%"],
    ["C v2  —  BC-reg SAC",       "CLIP + Proprio","12%","30%", "30%"],
]
col_headers = ["Condition", "Obs. Mode", "Task Success", "Task Alignment", "Lang. Compliance"]

tbl = ax3.table(cellText=table_data, colLabels=col_headers,
                loc="center", cellLoc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(11)
tbl.scale(1, 2.0)

header_color = "#2c3e50"
best_rows = {2, 5}
for (r, c), cell in tbl.get_celld().items():
    cell.set_edgecolor("#cccccc")
    cell.set_linewidth(0.5)
    if r == 0:
        cell.set_facecolor(header_color)
        cell.set_text_props(color="white", fontweight="bold")
    elif (r - 1) in best_rows:
        cell.set_facecolor("#d5f5e3")
    elif r % 2 == 1:
        cell.set_facecolor("#f4f6f7")
    else:
        cell.set_facecolor("#ffffff")

tbl.auto_set_column_width(list(range(len(col_headers))))
fig3.tight_layout()
fig3.savefig("results/poster_summary_table.png", dpi=180, bbox_inches="tight")
print("Saved results/poster_summary_table.png")
plt.close(fig3)

print("All graphs done.")
