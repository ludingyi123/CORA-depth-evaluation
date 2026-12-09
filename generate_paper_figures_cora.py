"""Render submitted Figures 1, S1 and S2 from the supplementary CSVs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from analyze_cora import (
    ABLATIONS, FLAGS, MODELS as MODEL_IDS, eligible, load_data, medians, rate, stage_rates,
)

OUT = Path("outputs")
OUT.mkdir(parents=True, exist_ok=True)
_, runs, diagnostic, _ = load_data()

MODELS = ["Monodepth2", "MiDaS", "DAv2-S"]
MODEL_SHORT = ["MD2", "MiDaS", "DAv2-S"]
MODEL_COLORS = {
    "Monodepth2": "#4F7F9F",
    "MiDaS": "#7F9B83",
    "DAv2-S": "#B97A76",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "font.size": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
    }
)


def save_figure(fig, stem):
    export_kwargs = {"bbox_inches": "tight", "pad_inches": 0.03, "facecolor": "white"}
    fig.savefig(OUT / f"{stem}.svg", **export_kwargs)
    fig.savefig(OUT / f"{stem}.pdf", **export_kwargs)
    fig.savefig(OUT / f"{stem}.png", dpi=600, **export_kwargs)
    fig.savefig(
        OUT / f"{stem}.tiff",
        dpi=600,
        pil_kwargs={"compression": "tiff_lzw"},
        **export_kwargs,
    )


def style_spines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#374151")
    ax.spines["bottom"].set_color("#374151")
    ax.spines["left"].set_linewidth(0.7)
    ax.spines["bottom"].set_linewidth(0.7)
    ax.tick_params(axis="both", width=0.65, length=2.8, colors="#374151", labelsize=6.2)


# Figure 1 uses model-specific eligible frames and image-level resampling.
def bootstrap_interval(rows, flag):
    values = np.array([int(row[flag]) for row in rows])
    draws = np.random.default_rng(0).choice(values, size=(5000, len(values)))
    return np.percentile(draws.mean(axis=1) * 100, [2.5, 97.5]).round(2)


main_rows = [eligible(runs, model) for model in MODEL_IDS]
margin_asr, joint_asr = [np.array([rate(rows, f) for rows in main_rows]).round(2) for f in FLAGS]
margin_ci, joint_ci = [np.array([bootstrap_interval(rows, f) for rows in main_rows]) for f in FLAGS]
for model, margin, joint in zip(MODEL_IDS, margin_ci, joint_ci):
    print(f"{model} 95% CI (%): margin {margin}, joint {joint}")
gaps = margin_asr - joint_asr

y = np.arange(len(MODELS))[::-1]
offset = 0.11
fig, ax = plt.subplots(figsize=(3.55, 2.15))

for idx, y_pos in enumerate(y):
    if idx % 2 == 0:
        ax.axhspan(y_pos - 0.42, y_pos + 0.42, color="#F5F7F9", zorder=0)

for y_pos, j_val, m_val, gap in zip(y, joint_asr, margin_asr, gaps):
    ax.annotate(
        "",
        xy=(m_val, y_pos + offset),
        xytext=(j_val, y_pos - offset),
        arrowprops={
            "arrowstyle": "-|>",
            "color": "#C7CDD2",
            "linewidth": 0.75,
            "mutation_scale": 5.5,
            "shrinkA": 2.0,
            "shrinkB": 2.5,
        },
        zorder=1,
    )
    ax.text(
        (j_val + m_val) / 2,
        y_pos + 0.22,
        f"Δ {gap:.2f} pp",
        ha="center",
        va="center",
        fontsize=5.1,
        color="#6B7280",
        bbox={
            "boxstyle": "round,pad=0.14",
            "facecolor": "white",
            "edgecolor": "#D9DDE2",
            "linewidth": 0.45,
        },
        zorder=5,
    )

for i, (name, y_pos) in enumerate(zip(MODELS, y)):
    color = MODEL_COLORS[name]
    j_lo, j_hi = joint_ci[i]
    m_lo, m_hi = margin_ci[i]
    ax.errorbar(
        joint_asr[i],
        y_pos - offset,
        xerr=[[joint_asr[i] - j_lo], [j_hi - joint_asr[i]]],
        fmt="o",
        color=color,
        ecolor=color,
        elinewidth=0.55,
        capsize=1.8,
        capthick=0.55,
        markersize=4.5,
        markerfacecolor=color,
        markeredgecolor="white",
        markeredgewidth=0.5,
        zorder=3,
    )
    ax.errorbar(
        margin_asr[i],
        y_pos + offset,
        xerr=[[margin_asr[i] - m_lo], [m_hi - margin_asr[i]]],
        fmt="s",
        color=color,
        ecolor=color,
        elinewidth=0.55,
        capsize=1.8,
        capthick=0.55,
        markersize=4.0,
        markerfacecolor="white",
        markeredgecolor=color,
        markeredgewidth=0.75,
        zorder=4,
    )
    ax.annotate(
        f"{joint_asr[i]:.2f}",
        (joint_asr[i], y_pos - offset),
        xytext=(0, -7),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=5.3,
        color=color,
    )
    dx = -5 if margin_asr[i] > 99.5 else 0
    ha = "right" if margin_asr[i] > 99.5 else "center"
    ax.annotate(
        f"{margin_asr[i]:.2f}",
        (margin_asr[i], y_pos + offset),
        xytext=(dx, 5),
        textcoords="offset points",
        ha=ha,
        va="bottom",
        fontsize=5.3,
        color=color,
        fontweight="medium",
    )

ax.set_yticks(y, MODEL_SHORT)
ax.set_xlim(48, 102)
ax.set_xticks([50, 60, 70, 80, 90, 100])
ax.set_ylim(-0.55, 2.55)
ax.set_xlabel("Attack success rate (%)", labelpad=4, fontsize=7.2)
ax.set_facecolor("white")
ax.grid(axis="x", color="#D9DDE2", linewidth=0.4, alpha=0.52, linestyle=(0, (2.5, 2.5)))
ax.set_axisbelow(True)
ax.axvline(100, color="#BFC5CB", linewidth=0.65, linestyle=(0, (2, 2)), zorder=0)
style_spines(ax)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0, pad=5, labelsize=6.5)

legend_handles = [
    Line2D(
        [0],
        [0],
        marker="o",
        color="#6B7280",
        linestyle="none",
        markersize=4.2,
        markerfacecolor="#6B7280",
        markeredgecolor="white",
        label="J-ASR (95% CI)",
    ),
    Line2D(
        [0],
        [0],
        marker="s",
        color="#6B7280",
        linestyle="none",
        markersize=3.8,
        markerfacecolor="white",
        markeredgecolor="#6B7280",
        markeredgewidth=0.85,
        label="Margin-ASR (95% CI)",
    ),
]
legend = ax.legend(
    handles=legend_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    ncol=2,
    frameon=True,
    fancybox=True,
    facecolor="white",
    edgecolor="#C9C9C9",
    borderpad=0.35,
    columnspacing=1.1,
    prop={"family": "Arial", "size": 5.6},
)
legend.get_frame().set_linewidth(0.65)

fig.subplots_adjust(left=0.22, right=0.98, bottom=0.20, top=0.78)
save_figure(fig, "fig_a_margin_joint_asr")
plt.close(fig)


# Figure S1 displays the random, pair-only and full rows of Table 3.
methods = ["Random", "Pair-only", "CORA full"]
method_colors = {
    "Random": "#EEF4F7",
    "Pair-only": "#B9D2E4",
    "CORA full": "#5F86BE",
}
method_edges = {
    "Random": "#A7C8E5",
    "Pair-only": "#5F86BE",
    "CORA full": "#365F91",
}

# Margin-ASR / J-ASR per model x method
stages = [stage_rates(runs, model, diagnostic) for model in MODEL_IDS]
margin_rates, joint_rates = np.array(stages).transpose(1, 0, 2).round(2)

x = np.arange(len(MODELS))
width = 0.24
fig, ax = plt.subplots(figsize=(3.65, 2.35))

for j, method in enumerate(methods):
    positions = x + (j - 1) * width
    bars = ax.bar(
        positions,
        joint_rates[:, j],
        width,
        label=method,
        color=method_colors[method],
        edgecolor=method_edges[method],
        linewidth=0.85,
        zorder=3,
    )
    for bar, j_val, m_val in zip(bars, joint_rates[:, j], margin_rates[:, j]):
        if m_val > j_val + 0.5:
            ax.plot(
                [bar.get_x(), bar.get_x() + bar.get_width()],
                [m_val, m_val],
                color=method_edges[method],
                linewidth=0.9,
                linestyle=(0, (2.5, 1.5)),
                zorder=4,
            )
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            max(j_val, 2.5) + 0.8,
            f"{j_val:.1f}",
            ha="center",
            va="bottom",
            fontsize=5.2,
            color="#365F91" if method == "CORA full" else "#586574",
            fontweight="medium" if method == "CORA full" else "normal",
        )

ax.set_xticks(x, MODEL_SHORT)
for tick in ax.get_xticklabels():
    tick.set_fontweight("semibold")
ax.set_ylabel("J-ASR (%)", labelpad=4, fontsize=7.2, fontweight="medium")
ax.set_ylim(0, 118)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_facecolor("white")
ax.grid(axis="y", color="#D9DDE2", linewidth=0.45, alpha=0.58, linestyle=(0, (2.5, 2.5)))
ax.set_axisbelow(True)
ax.axhline(100, color="#AAB4BF", linewidth=0.6, linestyle=(0, (3, 2.5)), zorder=1)
style_spines(ax)

extra = Line2D(
    [0],
    [0],
    color="#586574",
    linestyle=(0, (2.5, 1.5)),
    linewidth=1.0,
    label="Margin-ASR (cap)",
)
handles, labels = ax.get_legend_handles_labels()
legend = ax.legend(
    handles + [extra],
    labels + ["Margin-ASR (cap)"],
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    ncol=2,
    frameon=True,
    fancybox=True,
    facecolor="white",
    edgecolor="#C9C9C9",
    borderpad=0.35,
    columnspacing=0.9,
    prop={"family": "Arial", "size": 5.4},
)
legend.get_frame().set_linewidth(0.65)

fig.subplots_adjust(left=0.17, right=0.985, bottom=0.18, top=0.76)
save_figure(fig, "fig_b_attack_stages")
plt.close(fig)


# Figure S2 follows the original plot's ratios of the four-decimal Table 4 medians.
variants = ["Full", "−Ref", "−Shape", "−BG"]
variant_keys = ["Full", "-Ref", "-Shape", "-BG"]

ablation = {}
for label, model in zip(MODELS, MODEL_IDS):
    ablation[label] = {}
    for key, variant in zip(variant_keys, ABLATIONS):
        values = medians(eligible(runs, model, variant, ids=diagnostic))
        ablation[label][key] = tuple(round(value, 4) for value in values)

metric_labels = ["RefErr", "SPE", "BD"]
fig, axes = plt.subplots(1, 3, figsize=(6.85, 2.35), sharey=False)
bar_w = 0.22
x_var = np.arange(len(variants))

for ax_idx, (ax, metric_idx, mlabel) in enumerate(zip(axes, range(3), metric_labels)):
    for m_i, model in enumerate(MODELS):
        full_val = ablation[model]["Full"][metric_idx]
        ratios = []
        for vk in variant_keys:
            val = ablation[model][vk][metric_idx]
            ratios.append(val / full_val if full_val > 0 else 1.0)
        pos = x_var + (m_i - 1) * bar_w
        ax.bar(
            pos,
            ratios,
            bar_w,
            label=model if ax_idx == 0 else None,
            color=MODEL_COLORS[model],
            edgecolor="white",
            linewidth=0.5,
            alpha=0.92,
            zorder=3,
        )
    ax.axhline(1.0, color="#9CA3AF", linewidth=0.75, linestyle=(0, (3, 2)), zorder=1)
    ax.set_xticks(x_var, variants, fontsize=6.0)
    ax.set_ylabel("Median ratio to Full" if ax_idx == 0 else "", labelpad=4, fontsize=7.0)
    ax.set_title(mlabel, fontsize=7.2, pad=6, fontweight="medium")
    ax.set_facecolor("white")
    ax.grid(axis="y", color="#D9DDE2", linewidth=0.4, alpha=0.55, linestyle=(0, (2.5, 2.5)))
    ax.set_axisbelow(True)
    style_spines(ax)
    ymax = ax.get_ylim()[1]
    ax.set_ylim(0, max(2.05, ymax * 1.08))

axes[0].legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.18),
    ncol=3,
    frameon=True,
    fancybox=True,
    facecolor="white",
    edgecolor="#C9C9C9",
    prop={"family": "Arial", "size": 5.6},
)

fig.suptitle(
    "Constraint ablations (100-image subset): delivered medians vs. Full",
    fontsize=7.5,
    y=1.08,
    fontweight="normal",
)
fig.subplots_adjust(left=0.08, right=0.99, bottom=0.22, top=0.82, wspace=0.32)
save_figure(fig, "fig_c_ablation_ratios")
plt.close(fig)

print(f"Saved figures to: {OUT}")
