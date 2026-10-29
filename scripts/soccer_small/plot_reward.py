"""Plot reward observations from the non-invasive run monitor."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(run):
    run = Path(run)
    rows = [json.loads(line) for line in (run / "monitor/reward_observations.jsonl").read_text().splitlines() if line]
    if not rows:
        raise ValueError("No reward observations yet")
    x = [r["update"] for r in rows]
    y = [r["last_control_step_batch_means"]["reward"] for r in rows]
    smooth = [sum(y[max(0, i-9):i+1])/len(y[max(0, i-9):i+1]) for i in range(len(y))]
    plt.rcParams.update({"font.family": "Noto Sans CJK SC", "axes.unicode_minus": False, "font.size": 11})
    fig, ax = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    ax.plot(x, y, color="#9aabc0", linewidth=1, alpha=.8, label="观测值")
    ax.plot(x, smooth, color="#2563eb", linewidth=2.2, label="最近10个观测均值")
    ax.set(title="4070 世界模型组 · Reward", xlabel="训练更新次数", ylabel="最后一个控制步的环境平均 reward（含 AMP）")
    ax.text(.01, .98, "从第 {} 次更新开始补记；此前 reward 历史缺失\n此值不是完整回合累计回报".format(x[0]),
            transform=ax.transAxes, va="top", fontsize=10, color="#475569")
    ax.margins(y=.3)
    ax.grid(alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    path = run / "monitor/reward_curve.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(json.dumps({"plot": str(path.resolve()), "observations": len(rows), "first_update": x[0],
                      "latest_update": x[-1], "latest_reward": y[-1], "latest_smoothed_reward": smooth[-1]}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    plot(parser.parse_args().run)
