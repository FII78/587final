import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from stopping.paths import ROOT

STUDY = ROOT / "experiments" / "answer_checks"
NAMES = {
    "target_clock": "Fitted clock",
    "source_hybrid": "Source hybrid",
    "first_three": "Target cue",
    "blind_guarded": "Filtered equals sign",
    "candidate_only": "Operand only",
    "guarded": "Filtered target cue",
    "oracle": "First-witness oracle",
}
INK = "#20303c"
BLUE = "#08768a"
GREY = "#647785"


def table(frame, path):
    lines = [
        r"\begin{tabular}{lrrr}\toprule",
        r"Policy & Saving (\%) & Early returns & Calls \\ \midrule",
    ]
    for method, label in NAMES.items():
        rows = frame[frame.method == method]
        pct = 100 * rows.saved.sum() / rows.length.sum()
        early = int((rows.end < rows.length).sum())
        if method == "oracle":
            lines.append(r"\midrule")
        lines.append(
            f"{label} & {pct:.2f} & {early:,} & {rows.calls.mean():.2f}" + r" \\"
        )
    lines.append(r"\bottomrule\end{tabular}")
    path.write_text("\n".join(lines) + "\n")


def timeline(ax, frame):
    records = json.loads((STUDY / "confirmation-items.json").read_text())
    item = next(
        r
        for r in records
        if r["key"] == "[[4,5,21,89],10]" and r["model"] == "qwen3_32b"
    )
    model = item["model"]
    outcomes = frame[(frame.key == item["key"]) & (frame.model == model)].set_index(
        "method"
    )
    clocks = json.loads((STUDY / "confirmation-fit.json").read_text())["clocks"][model]
    for y, (name, checks) in enumerate(
        (
            ("target_clock", clocks),
            ("first_three", item["cues"][:3]),
            ("guarded", [int(outcomes.loc["guarded", "end"])]),
        )
    ):
        end = int(outcomes.loc[name, "end"])
        color = BLUE if name == "guarded" else GREY
        ax.hlines(y, 300, end, color=color, lw=1.2)
        ax.scatter(checks, [y] * len(checks), color=color, s=22, zorder=3)
        ax.plot(end, y, marker="|", ms=8, color=color)
    ax.axvline(item["first"], color="#985137", linestyle=":", lw=1.15)
    ax.text(
        item["first"] - 7,
        -0.53,
        "First valid expression",
        color="#7b4736",
        ha="right",
        fontsize=7,
    )
    ax.set(
        yticks=[0, 1, 2],
        yticklabels=["Fixed clock", "Target cue", "Filtered cue"],
        ylim=(2.55, -0.86),
        xlim=(300, 1095),
        xticks=[384, 640, 896, 1066],
        xlabel="Reasoning token",
    )
    ax.set_title(
        "A   One held-out Countdown trace", loc="left", fontweight="bold", fontsize=9
    )


def contrasts(ax):
    effects = pd.read_csv(STUDY / "confirmation-contrasts.csv")
    rows = effects[effects.policy == "guarded"].set_index("control")
    controls = ["target_clock", "first_three", "blind_guarded", "candidate_only"]
    ax.axvline(0, color="#8e979a", lw=0.8)
    for y, name in enumerate(controls):
        row = rows.loc[name]
        ax.errorbar(
            row.points,
            y,
            xerr=[[row.points - row.low], [row.high - row.points]],
            fmt="o",
            ms=4.5,
            color=BLUE,
            capsize=2,
            lw=1.2,
        )
    ax.set(
        yticks=range(len(controls)),
        yticklabels=[NAMES[k] for k in controls],
        ylim=(3.6, -0.6),
        xlim=(-1.0, 6.2),
        xticks=[0, 2, 4, 6],
        xlabel="Filtered cue minus comparator (points)",
    )
    ax.set_title(
        "B   Paired gain in net savings", loc="left", fontweight="bold", fontsize=9
    )


def main():
    parser = argparse.ArgumentParser(
        description="Generate the main result figure and table."
    )
    parser.add_argument("--output", type=Path, default=ROOT / "build")
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(STUDY / "confirmation-outcomes.parquet")
    table(frame, out / "answer-checks-table.tex")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.edgecolor": "#91a0a7",
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "text.color": INK,
            "axes.labelcolor": INK,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.25), layout="constrained")
    timeline(axes[0], frame)
    contrasts(axes[1])
    for ax in axes:
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=3, color=GREY)
    fig.savefig(out / "answer-checks.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
