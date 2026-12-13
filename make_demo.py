"""Render the 1280x860 dark demo card from results_summary.json."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

with open("results_summary.json") as f:
    S = json.load(f)

BG = "#0d1117"
FG = "#c9d1d9"
DIM = "#8b949e"
COLORS = {"dqn": "#58a6ff", "no_target": "#f85149",
          "no_replay": "#d29922", "tabular": "#3fb950", "random": "#8b949e"}
SHORT = {"dqn": "DQN (replay + target net)", "no_target": "DQN - target network",
         "no_replay": "DQN - replay buffer", "tabular": "Tabular Q (432 states)",
         "random": "Random policy"}

arms = {a["key"]: a for a in S["arms"]}
plt.rcParams.update({"font.family": "DejaVu Sans Mono", "text.color": FG,
                     "axes.labelcolor": FG, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.edgecolor": "#30363d"})
fig = plt.figure(figsize=(12.8, 8.6), dpi=100, facecolor=BG)

fig.text(0.045, 0.945, "DAY 19  |  WHAT ACTUALLY MAKES A DQN WORK",
         fontsize=25, weight="bold", color="#ffffff")
fig.text(0.045, 0.895, "CartPole-v1  |  60,000 env steps  |  5 seeds  |  10 greedy eval episodes per point",
         fontsize=13, color=DIM)

# ---- left: learning curves -------------------------------------------------
ax = fig.add_axes([0.055, 0.36, 0.545, 0.475])
ax.set_facecolor("#11161d")
for key in ["tabular", "no_replay", "no_target", "dqn"]:
    a = arms[key]
    curves = [c for c in a["curves"] if c]
    if not curves:
        continue
    n = min(len(c) for c in curves)
    x = [curves[0][i]["env_steps"] for i in range(n)]
    y = np.array([[c[i]["eval_return"] for i in range(n)] for c in curves])
    m = y.mean(axis=0)
    ax.plot(x, m, color=COLORS[key], lw=2.4, label=SHORT[key])
    if key == "dqn":
        ax.fill_between(x, y.min(axis=0), y.max(axis=0), color=COLORS[key],
                        alpha=0.18, lw=0)
ax.axhline(arms["random"]["final_mean"], color=COLORS["random"], ls="--", lw=1.6,
           label=f"Random policy ({arms['random']['final_mean']:.1f})")
ax.axhline(475, color="#ffffff", ls=":", lw=1.2, alpha=0.55)
ax.text(59500, 483, "solved = 475", color="#ffffff", fontsize=10, alpha=0.8, ha="right")
ax.set_xlabel("environment steps", fontsize=12)
ax.set_ylabel("greedy eval return", fontsize=12)
ax.set_xlim(0, 60000)
ax.set_ylim(0, 560)
ax.grid(color="#21262d", lw=0.8)
ax.set_axisbelow(True)
ax.legend(loc="upper left", bbox_to_anchor=(0.055, 0.985), ncol=2, frameon=True,
          facecolor="#11161d", edgecolor="#30363d", framealpha=0.95,
          fontsize=10, handlelength=2.4, columnspacing=1.4, labelcolor=FG)

# ---- right: final return per arm -------------------------------------------
ax2 = fig.add_axes([0.685, 0.36, 0.275, 0.475])
ax2.set_facecolor("#11161d")
order = ["dqn", "tabular", "no_replay", "no_target", "random"]
labels = ["DQN", "Tabular Q", "DQN\nno replay", "DQN\nno target", "Random"]
means = [arms[k]["final_mean"] for k in order]
stds = [arms[k]["final_std"] for k in order]
ypos = np.arange(len(order))[::-1]
ax2.barh(ypos, means, xerr=stds, color=[COLORS[k] for k in order], height=0.6,
         error_kw=dict(ecolor="#e6edf3", lw=1.4, capsize=4))
for yy, m, sd, k in zip(ypos, means, stds, order):
    ax2.text(m + sd + 16, yy, f"{m:.1f}", va="center", fontsize=11.5, color="#ffffff")
ax2.axvline(475, color="#ffffff", ls=":", lw=1.2, alpha=0.55)
ax2.set_yticks(ypos)
ax2.set_yticklabels(labels, fontsize=10.5)
ax2.set_xlim(0, 560)
ax2.set_xlabel("final return (mean +- sd, 5 seeds)", fontsize=11)
ax2.grid(axis="x", color="#21262d", lw=0.8)
ax2.set_axisbelow(True)
ax2.tick_params(axis="x", labelsize=10)

# ---- bottom findings -------------------------------------------------------
fig.text(0.045, 0.205, "Target network removed  ->  9.3 +- 0.0  (all 5 seeds collapse, below random 21.1)",
         fontsize=13.5, color="#f85149", weight="bold")
fig.text(0.045, 0.148, "Replay buffer removed   ->  61.2 +- 75.4  (best it ever hit: 262.3)",
         fontsize=13.5, color="#d29922", weight="bold")
fig.text(0.045, 0.091, "Lookup table, same 60k steps -> 292.6 in 1.2 s vs 297.8 for the net in 39.0 s",
         fontsize=13.5, color="#3fb950", weight="bold")
fig.text(0.045, 0.028, "github.com/youssefdahroug/ai-rl-ablation   solved on 2 of 5 DQN seeds (39 s/run) and 1 of 5 lookup-table seeds (1.2 s/run)",
         fontsize=11.5, color=DIM)

fig.savefig("demo.png", facecolor=BG)
print("wrote demo.png")
