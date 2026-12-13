"""Aggregate per-run JSON files into results_summary.json and print a table."""
import glob
import json
import os

import numpy as np

ARMS = [
    ("dqn", "dqn60_s*.json", "DQN (replay + target net)"),
    ("no_target", "notarget60_s*.json", "DQN without target network"),
    ("no_replay", "noreplay60_s*.json", "DQN without replay buffer"),
    ("tabular", "tabular60_s*.json", "Tabular Q-learning (432 states)"),
    ("random", "random_s*.json", "Random policy"),
]

SOLVED = 475.0


def load(pattern):
    runs = []
    for f in sorted(glob.glob(os.path.join("results", pattern))):
        with open(f) as fh:
            runs.append(json.load(fh))
    return runs


summary = {"env_steps": 60000, "eval_episodes": 10, "solved_threshold": SOLVED, "arms": []}
for key, pattern, label in ARMS:
    runs = load(pattern)
    if not runs:
        continue
    finals = np.array([r["final_return"] for r in runs], dtype=float)
    best = np.array([max([c["eval_return"] for c in r["curve"]], default=r["final_return"])
                     for r in runs], dtype=float)
    ever = int((best >= SOLVED).sum())
    wall = np.array([r["wall_seconds"] for r in runs], dtype=float)
    summary["arms"].append({
        "key": key,
        "label": label,
        "seeds": len(runs),
        "final_mean": round(float(finals.mean()), 1),
        "final_std": round(float(finals.std(ddof=1)) if len(runs) > 1 else 0.0, 1),
        "final_values": [round(float(v), 1) for v in finals],
        "best_mean": round(float(best.mean()), 1),
        "seeds_ever_solved": ever,
        "final_solved": int((finals >= SOLVED).sum()),
        "wall_seconds_mean": round(float(wall.mean()), 1),
        "curves": [r["curve"] for r in runs],
    })

with open("results_summary.json", "w") as f:
    json.dump(summary, f, indent=1)

print(f"{'arm':34s} {'n':>2s} {'final mean+-sd':>16s} {'best mean':>10s} "
      f"{'final>=475':>10s} {'ever>=475':>9s} {'wall s':>7s}")
for a in summary["arms"]:
    print(f"{a['label']:34s} {a['seeds']:2d} {a['final_mean']:7.1f}+-{a['final_std']:<7.1f} "
          f"{a['best_mean']:10.1f} {a['final_solved']:>4d}/{a['seeds']:<5d} "
          f"{a['seeds_ever_solved']:>4d}/{a['seeds']:<4d} {a['wall_seconds_mean']:7.1f}")
    print(f"{'':34s} finals {a['final_values']}")
