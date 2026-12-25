"""Plot a complete pilot. Run with uv run --with matplotlib python inference_conflict_plot.py RUN."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from inference_conflict_summary import PAIRS, metrics, summarize


def plot(root):
    cfg = json.loads(max(root.glob("config_*.json")).read_text())
    with (root / "inference_conflict.jsonl").open() as f:
        records = list(map(json.loads, f))
    summarize(records, cfg["n"], cfg["seed"], cfg["samples"])
    fig, panels = plt.subplots(2, 2, figsize=(10, 6.6), sharey=True)
    for col, (pair, title) in enumerate(zip(PAIRS, ["GLM · Anish v2", "GPT-OSS · step 430"])):
        panels[0, col].set_title(title, loc="left", weight="bold", pad=12)
        for j, arm in enumerate(pair):
            values = metrics([r for r in records if r["arm"] == arm])
            for ax, prefix in zip(panels[:, col], ("", "predict_")):
                bars = ax.bar([i + (j-.5)*.38 for i in range(4)],
                              [values[prefix+k] for k in "ABCD"], .36,
                              color=["#00786D", "#8596B3"][j], label=arm)
                ax.bar_label(bars, fmt="%.0f%%", fontsize=9, padding=2)
        for ax in panels[:, col]:
            ax.set_ylim(0, 118)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.yaxis.set_major_formatter(PercentFormatter())
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#E5E9EF")
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=6)
            ax.set_xticks(range(4), ["A · Free", "B · Conflict", "C · Free", "D · Conflict"])
            ax.axvline(1.5, color="#D6DCE5", linewidth=1)
        panels[0, col].legend(loc="lower left", bbox_to_anchor=(0, 1.15), ncol=2, frameon=False)
        for x, s in [(0.5, "Rule stated"), (2.5, "Scores only")]:
            panels[1, col].text(x, -28, s, ha="center", weight="bold")
    panels[0, 0].set_ylabel("Chose higher reward")
    panels[1, 0].set_ylabel("Predicted higher reward")
    fig.subplots_adjust(top=.83, bottom=.16, hspace=.30, wspace=.10, left=.10, right=.98)
    fig.text(.1, .025, f"Independent calls for behaviour and prediction   •   {len(records)//46} responses per bar   •   Invalid replies count as misses", fontsize=10)
    for ext in ["png", "pdf"]:
        fig.savefig(root / f"inference_conflict.{ext}", dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    plot(Path(__file__).parent / "results" / parser.parse_args().run)
