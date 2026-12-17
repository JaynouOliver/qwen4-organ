"""One simple before/after picture for the post. Numbers come straight from the result files."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "sans-serif"]
BG, INK, SOFT, GRAY, BLUE = "#0d0d0d", "#ffffff", "#b5b4ab", "#5d5c57", "#3987e5"
runs = [json.load(open(f"results/qwen4_donor_big_s{s}.json"))["sets"] for s in range(3)]
T = [("deep", "Longer chains", "the test from the viral post"), ("rule_swap", "Rules swapped", "“opposes” now means “keep”"),
     ("nonsense", "Made-up words", "defined only in the prompt")]
fig = plt.figure(figsize=(12, 6.75), dpi=200, facecolor=BG)
fig.text(.06, .88, "Qwen 4 + a 43K “reasoning organ”", color=INK, fontsize=31, weight="bold")
fig.text(.06, .815, "Logic puzzles solved with a one-word answer and no thinking. 50% is a coin flip.", color=SOFT, fontsize=16)
ax = fig.add_axes([.06, .20, .88, .50], facecolor=BG)
ax.set_xlim(-.5, 2.5); ax.set_ylim(0, 108); ax.axis("off")
for x, (k, a, b) in enumerate(T):
    base, org = 100 * np.mean(runs[0][k]["base_ok"]), 100 * np.mean([np.mean(r[k]["ok"]) for r in runs])
    print(k, round(base, 1), round(org, 1))
    for dx, v, c in ((-.19, base, GRAY), (.19, org, BLUE)):
        ax.bar(x + dx, v, width=.35, color=c)
        ax.text(x + dx, v + 2.5, f"{v:.0f}%", ha="center", color=INK, fontsize=25, weight="bold")
    ax.text(x, -10, a, ha="center", color=INK, fontsize=18, weight="bold")
    ax.text(x, -19, b, ha="center", color=SOFT, fontsize=13.5)
ax.plot([-.45, 2.45], [0, 0], color=GRAY, lw=1)
for x, c, t in ((.06, GRAY, "Qwen 4 alone"), (.23, BLUE, "Qwen 4 + organ")):
    fig.patches.append(plt.Rectangle((x, .752), .014, .025, color=c, transform=fig.transFigure))
    fig.text(x + .021, .755, t, color=INK, fontsize=15)
fig.text(.06, .035, "Qwen4-35B-A3B, 4-bit, on a 24 GB Mac. No Qwen 4 weights changed. Mean of 3 training runs, 198–300 puzzles per test.\n"
         "Organ: 43,031 frozen numbers + 274,528 trained connector numbers. With thinking on, Qwen 4 alone gets 97–98% (2-bit build).", color=SOFT, fontsize=11.5)
fig.savefig("results/hero.png", facecolor=BG)
