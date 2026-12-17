"""The one chart. Reads results/*.json, so it always matches the raw numbers."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

from analyze import boot, load

INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
C = {"qwen4": "#257de0", "smol": "#f47230", "noise_order": "#8c8c8c"}
NAME = {"qwen4": "Qwen 4 35B", "smol": "SmolLM2 1.7B", "noise_order": "No language model (a random vector per word, plus word order)"}
TEST = [("deep", "Longer chains\n(the viral test)"), ("rule_swap", "Rules swapped\nin the prompt"), ("nonsense", "Made-up verbs\ndefined in the prompt")]
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial"], "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT})
arms, _ = load()

fig = plt.figure(figsize=(13, 8.2), dpi=200, facecolor="white")
fig.text(0.05, 0.945, "The 43K “reasoning organ” hits 100% on Qwen 4. It also hits 100% with no language model at all.", fontsize=17.5, weight="bold")
fig.text(0.05, 0.908, "Trained on rules that change every time, the same organ finally needs the LLM, and only the big one works.", fontsize=13.5, color=SOFT)


def bars(ax, core, title, sub):
    w, gap = 0.24, 0.03
    for g, (t, label) in enumerate(TEST):
        for k, h in enumerate(C):
            m, lo, hi = (100 * v for v in boot(arms[(h, core)][t]))
            x = g + (k - 1) * (w + gap)
            if m > 1:
                ax.add_patch(FancyBboxPatch((x - w / 2, 0), w, m, boxstyle="round,pad=0,rounding_size=0.03", mutation_aspect=45, fc=C[h], ec="none", zorder=2))
                ax.add_patch(Rectangle((x - w / 2, 0), w, min(m, 5), fc=C[h], ec="none", zorder=2))
            ax.plot([x, x], [lo, hi], color=INK, lw=1, alpha=0.55, zorder=4)
            ax.text(x, max(hi, m) + 2, f"{m:.0f}%", ha="center", va="bottom", fontsize=10.5, weight="bold" if h == "qwen4" else "normal", zorder=5)
    ax.axhline(50, color=SOFT, lw=1.3, ls=(0, (5, 3.5)), zorder=3)
    ax.text(0.5 if core == "donor" else 2.53, 50 if core != "donor" else 51.5, "coin flip", ha="left" if core != "donor" else "center",
            va="center" if core != "donor" else "bottom", fontsize=9.5, color=SOFT, zorder=5)
    ax.set(xlim=(-0.5, 2.5), ylim=(0, 112), xticks=range(3), yticks=[0, 25, 50, 75, 100])
    ax.set_xticklabels([l for _, l in TEST], fontsize=10.5, color=INK)
    ax.set_yticklabels(["0", "25", "50", "75", "100%"], fontsize=9.5)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(0, 1.10, title, transform=ax.transAxes, fontsize=13, weight="bold")
    ax.text(0, 1.045, sub, transform=ax.transAxes, fontsize=10.5, color=SOFT)


a = fig.add_axes([0.05, 0.435, 0.43, 0.345])
bars(a, "donor", "Original training", "Puzzles where “opposes” always flips")
b = fig.add_axes([0.54, 0.435, 0.43, 0.345])
bars(b, "donor_big", "New training, same organ", "Puzzles where the prompt decides what each verb means")
for i, h in enumerate(C):
    x = [0.05, 0.165, 0.295][i]
    fig.patches.append(Rectangle((x, 0.866), 0.0095, 0.0145, transform=fig.transFigure, fc=C[h], ec="none"))
    fig.text(x + 0.014, 0.8675, NAME[h], fontsize=11)

c = fig.add_axes([0.05, 0.095, 0.60, 0.2])
n = {"qwen4": 39, "smol": 23}
for h in ("qwen4", "smol"):
    p = {int(k): 100 * v for k, v in json.load(open(f"results/probe_{h}.json")).items()}
    xs = [100 * k / n[h] for k in sorted(p)]
    ys = [p[k] for k in sorted(p)]
    c.plot(xs, ys, color=C[h], lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
    j = max(range(len(ys)), key=lambda i: ys[i])
    c.plot(xs[j], ys[j], "o", ms=8, mfc=C[h], mec="white", mew=2, zorder=4)
    c.text(xs[j], ys[j] + 3.5, f"{ys[j]:.1f}%", ha="center", fontsize=10.5, weight="bold")
    c.text(101.5, ys[-1], NAME[h], va="center", fontsize=10.5)
c.axhline(58.3, color=SOFT, lw=1.3, ls=(0, (5, 3.5)), zorder=2)
c.text(101.5, 56.8, "always guessing “keep” 58%", va="center", fontsize=9.5, color=SOFT)
c.set(xlim=(0, 100), ylim=(50, 108), xticks=[0, 25, 50, 75, 100], yticks=[50, 75, 100])
c.set_xticklabels(["first layer", "25%", "halfway through the model", "75%", "last layer"], fontsize=9.5)
c.set_yticklabels(["50", "75", "100%"], fontsize=9.5)
c.grid(axis="y", color=GRID, lw=0.8)
c.tick_params(length=0)
for s in c.spines.values():
    s.set_visible(False)
c.text(0, 1.20, "Why: by mid-model, Qwen 4 has tied each verb to the meaning the prompt gave it. SmolLM2 never does.", transform=c.transAxes, fontsize=13, weight="bold")
c.text(0, 1.07, "How often a simple read-out of one line can tell whether its verb keeps or flips the sign, when that meaning changes in every prompt", transform=c.transAxes, fontsize=10.5, color=SOFT)
seeds = {len(arms[(h, k)]["deep"]) for h in C for k in ("donor", "donor_big")}
fig.text(0.05, 0.022, f"Bars: mean of {'–'.join(map(str, sorted({min(seeds), max(seeds)})))} training run(s), 198–300 puzzles per test; thin lines are 95% intervals. Qwen4-35B-A3B in 4-bit on a 24 GB Mac. "
         "Plain Python with no training: 100% on every test.", fontsize=9.2, color=SOFT)
fig.savefig("results/chart.png", facecolor="white")
print("saved")
