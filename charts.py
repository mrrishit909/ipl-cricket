"""Step 6: charts.   ./venv/bin/python charts.py -> charts/00_cover.png, 01_toss.png, 02_scoring.png, 03_par.png, 04_by_over.png, 05_gap.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
R = HERE / "results"
INK, DIM, GRID, BG, BLUE, ORANGE, GRAY, GREEN = "#f2f2f0", "#8a8a87", "#1d1d1d", "#0b0b0b", "#3987e5", "#d95926", "#9a9a96", "#3aa876"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
                     "axes.edgecolor": "#3a3a3a", "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "axes.titlesize": 13,
                     "axes.titlelocation": "left", "axes.titlepad": 12})
BUCKETS = ["up to 150", "151-170", "171-190", "191-210", "211+"]


def save(fig, name):
    fig.tight_layout(); fig.savefig(HERE / "charts" / name, dpi=150); plt.close(fig)


def avg_first(ax):
    s = pd.read_csv(R / "scoring.csv")
    ax.bar(s["year"], s["first_innings_avg"], color=[BLUE if y <= 2022 else ORANGE for y in s["year"]], width=0.7)
    for y in (2008, 2022, 2026):
        v = float(s.loc[s["year"] == y, "first_innings_avg"].iloc[0])
        ax.text(y, v + 2, f"{v:.0f}", ha="center", color=INK, fontsize=9)
    ax.axvline(2022.5, color=DIM, linestyle="--", linewidth=1); ax.text(2022.3, 205, "Impact Player rule", color=DIM, fontsize=9, ha="right")
    ax.set_ylim(120, 215); ax.set_xticks(range(2008, 2027, 2)); ax.set_ylabel("average first-innings total"); ax.grid(axis="x", visible=False)
    ax.set_title("Runs scored by the side batting first")


def par(ax):
    t = pd.read_csv(R / "bat_first_by_total.csv"); p = pd.read_csv(R / "par_score.csv").set_index("era")
    for era, color in [("2008-2022", BLUE), ("2023-2026", ORANGE)]:
        d = t[t["era"] == era].set_index("bucket").reindex(BUCKETS)
        ax.plot(range(5), d["bat_first_won_pct"], color=color, marker="o", linewidth=2.5, label=f"{era}: break-even total {p.loc[era, 'par_total']:.0f}")
    ax.axhline(50, color=DIM, linestyle="--", linewidth=1)
    ax.set_xticks(range(5)); ax.set_xticklabels(BUCKETS); ax.set_ylim(0, 100); ax.set_xlabel("first-innings total"); ax.set_ylabel("% won by the side batting first")
    ax.grid(axis="x", visible=False); ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper left")
    ax.set_title("What total is safe?")


def main():
    (HERE / "charts").mkdir(exist_ok=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 8), gridspec_kw={"width_ratios": [1.15, 1]})
    avg_first(a); par(b)
    for ax in (a, b):
        ax.title.set_fontsize(15)
    fig.suptitle("What wins an IPL match? 1,243 matches, ball by ball, 2008 to 2026", x=0.01, ha="left", fontsize=20, color=INK, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(HERE / "charts" / "00_cover.png", dpi=100); plt.close(fig)

    tt = pd.read_csv(R / "toss.csv"); tt = tt[tt["year"] != "all"].assign(year=lambda d: d["year"].astype(int)); fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(tt["year"], tt["toss_winner_won_pct"], color=BLUE, marker="o", linewidth=2, label="toss winner won")
    ax.plot(tt["year"], tt["chaser_won_pct"], color=ORANGE, marker="o", linewidth=2, label="side batting second won")
    ax.plot(tt["year"], tt["chose_field_pct"], color=GRAY, marker="o", linewidth=1.5, linestyle=(0, (3, 2)), label="toss winner chose to field")
    ax.axhline(50, color=DIM, linewidth=1); ax.set_ylim(25, 95); ax.set_xticks(range(2008, 2027, 2)); ax.set_ylabel("% of decided matches"); ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title("The toss is a coin flip; most captains now choose to chase")
    save(fig, "01_toss.png")

    s = pd.read_csv(R / "scoring.csv"); fig, ax = plt.subplots(figsize=(10, 3.8))
    for col, color, name in [("powerplay_rpo", ORANGE, "powerplay (overs 1-6)"), ("middle_rpo", BLUE, "middle (7-15)"), ("death_rpo", GREEN, "death (16-20)")]:
        ax.plot(s["year"], s[col], color=color, marker="o", linewidth=2, label=name)
    ax.axvline(2022.5, color=DIM, linestyle="--", linewidth=1); ax.text(2022.35, 6.6, "Impact Player rule", color=DIM, fontsize=9, ha="right")
    ax.set_xticks(range(2008, 2027, 2)); ax.set_ylim(6.5, 11.8); ax.set_ylabel("runs per over"); ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title("Since 2022 the extra runs came in the powerplay and middle overs, not the death")
    save(fig, "02_scoring.png")

    fig, ax = plt.subplots(figsize=(10, 3.8)); par(ax); save(fig, "03_par.png")

    o = pd.read_csv(R / "chase_by_over.csv"); fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(o["over"] + 1, o["accuracy_pct"], color=ORANGE, marker="o", linewidth=2.5)
    for v in (1, 10, 15, 20):
        r = o[o["over"] == v - 1].iloc[0]; ax.text(v, r["accuracy_pct"] + 2.2, f"{r['accuracy_pct']:.0f}%", ha="center", color=INK, fontsize=9)
    ax.axhline(50, color=DIM, linestyle="--", linewidth=1); ax.set_ylim(40, 100); ax.set_xticks(range(1, 21)); ax.set_xlabel("start of over (chasing innings)"); ax.set_ylabel("% of chases called right")
    ax.grid(axis="x", visible=False); ax.set_title("How early can a score-and-wickets model call the chase? (2023-2026 matches it never saw)")
    save(fig, "04_by_over.png")

    w = pd.read_csv(R / "walk_forward.csv"); fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.bar(w["year"], w["gap_points"], color=[BLUE if y <= 2022 else ORANGE for y in w["year"]], width=0.7)
    for y, g in zip(w["year"], w["gap_points"]):
        ax.text(y, g + (0.7 if g >= 0 else -1.9), "0" if abs(g) < 0.5 else f"{g:+.0f}", ha="center", color=INK, fontsize=9)
    ax.axhline(0, color=DIM, linewidth=1); ax.set_ylim(-7, 22); ax.set_xticks(range(2012, 2027)); ax.set_ylabel("chasers won more than predicted (points)"); ax.grid(axis="x", visible=False)
    ax.set_title("Trained on every earlier season, the model underrates chasers, most of all in 2026")
    save(fig, "05_gap.png")


if __name__ == "__main__":
    main()
