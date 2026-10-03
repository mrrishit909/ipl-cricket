"""Step 5: the project's check. Rebuild the tables from the raw Cricsheet files with plain Python (csv, math, numpy only: no pandas,
no scikit-learn, no statsmodels, nothing imported from analyze.py) and require every number to agree with results/.
The logistic models are refitted with a hand-written Newton-Raphson, and the snapshots of every chase are re-extracted ball by ball.

    ./venv/bin/python check.py
"""
import csv
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
RAW, R = HERE / "data" / "raw", HERE / "results"
NOT_A_WICKET = {"retired hurt", "retired not out"}
n_checked = 0


def close(label, got, want, tol):
    global n_checked
    n_checked += 1
    assert abs(float(got) - float(want)) <= tol, f"{label}: recount {got} != results {want}"


def table(name):
    return list(csv.DictReader(open(R / name)))


def irls(X, y):
    """Logistic regression by Newton-Raphson (maximum likelihood, no penalty)."""
    X1 = np.column_stack([np.ones(len(X)), X])
    b = np.zeros(X1.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-X1 @ b))
        w = p * (1 - p)
        step = np.linalg.solve(X1.T @ (X1 * w[:, None]), X1.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-9:
            break
    return b, np.linalg.inv(X1.T @ (X1 * w[:, None]))


def predict(b, X):
    return 1 / (1 + np.exp(-(np.column_stack([np.ones(len(X)), X]) @ b)))


def logloss(y, p):
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc(y, p):
    """Area under the ROC curve = chance that a random winner is scored above a random loser (ties count half), via ranks."""
    order = np.argsort(p, kind="stable")
    ranks = np.empty(len(p))
    ps = p[order]
    i = 0
    while i < len(p):
        j = i
        while j + 1 < len(p) and ps[j + 1] == ps[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1 = y.sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def binom_two_sided(k, n):
    pk = math.comb(n, k) / 2 ** n
    return sum(math.comb(n, i) / 2 ** n for i in range(n + 1) if math.comb(n, i) / 2 ** n <= pk * (1 + 1e-7))


def load_matches():
    m = {}
    for f in sorted(glob.glob(str(RAW / "*_info.csv"))):
        d = defaultdict(list)
        for r in csv.reader(open(f)):
            if r and r[0] == "info":
                d[r[1]].append(r[2:])
        one = lambda k: d[k][0][0] if d.get(k) else None
        tover = next((float(t[1]) for t in d.get("target_overs", []) if t[0] == "2"), None)
        m[one("match_id")] = {"year": int(one("date")[:4]), "toss_winner": one("toss_winner"), "winner": one("winner") or one("eliminator"),
                              "result": one("outcome") or "normal", "method": one("method") or "", "target_overs": tover,
                              "target": next((int(t[1]) for t in d.get("target_runs", []) if t[0] == "2"), None)}
    return m


def main():
    m = load_matches()
    inn = defaultdict(lambda: defaultdict(list))                       # match -> innings -> rows, in file (playing) order
    for r in csv.DictReader(open(RAW / "all_matches.csv")):
        if int(r["innings"]) <= 2:
            inn[r["match_id"]][int(r["innings"])].append(r)
    for mid, x in m.items():
        x["bat_first"] = inn[mid][1][0]["batting_team"]
        x["first_total"] = sum(int(r["runs_off_bat"]) + int(r["extras"]) for r in inn[mid][1])
        x["chaser_won"] = (x["winner"] != x["bat_first"]) if x["result"] == "normal" else None

    # --- counts and the toss
    close("matches", len(m), json.load(open(R / "pull.json"))["matches"], 0)
    played = [x for x in m.values() if x["result"] == "normal"]
    t = json.load(open(R / "toss_test.json"))
    k = sum(x["winner"] == x["toss_winner"] for x in played)
    c = sum(x["chaser_won"] for x in played)
    close("decided matches", len(played), t["decided_matches"], 0)
    close("toss winner won", k, t["toss_winner_won"], 0)
    close("chaser won", c, t["chaser_won"], 0)
    close("toss p", binom_two_sided(k, len(played)), t["toss_p_two_sided"], 1e-9)
    close("chase p", binom_two_sided(c, len(played)), t["chaser_p_two_sided"], 1e-9)
    for r in table("toss.csv"):
        if r["year"] == "all":
            continue
        xs = [x for x in played if x["year"] == int(r["year"])]
        close(f"{r['year']} decided", len(xs), r["matches"], 0)
        close(f"{r['year']} toss winner won", sum(x["winner"] == x["toss_winner"] for x in xs), r["toss_winner_won"], 0)
        close(f"{r['year']} chaser won", sum(x["chaser_won"] for x in xs), r["chaser_won"], 0)

    # --- scoring by season: full 20-over matches that were played
    full = {mid for mid, x in m.items() if x["method"] == "" and x["target_overs"] == 20 and x["result"] != "no result"}
    runs, balls, sixes, firsts, count = defaultdict(float), defaultdict(float), defaultdict(int), defaultdict(list), defaultdict(int)
    for mid in full:
        y = m[mid]["year"]
        count[y] += 1
        firsts[y].append(m[mid]["first_total"])
        for i in (1, 2):
            for r in inn[mid][i]:
                ph = "powerplay" if int(float(r["ball"])) < 6 else "middle" if int(float(r["ball"])) < 15 else "death"
                runs[y, ph] += int(r["runs_off_bat"]) + int(r["extras"])
                balls[y, ph] += (r["wides"] == "" and r["noballs"] == "")
                sixes[y] += int(r["runs_off_bat"]) == 6
    for r in table("scoring.csv"):
        y = int(r["year"])
        close(f"{y} matches", count[y], r["matches"], 0)
        close(f"{y} first-innings average", sum(firsts[y]) / len(firsts[y]), r["first_innings_avg"], 0.051)
        close(f"{y} sixes", sixes[y], r["sixes"], 0)
        close(f"{y} sixes per match", sixes[y] / count[y], r["sixes_per_match"], 0.051)
        for ph in ("powerplay", "middle", "death"):
            close(f"{y} {ph} rpo", 6 * runs[y, ph] / balls[y, ph], r[ph + "_rpo"], 0.0051)

    # --- batting first: win rate by total bucket, and the break-even total from a hand-fitted logistic curve
    edges = [(0, 150, "up to 150"), (150, 170, "151-170"), (170, 190, "171-190"), (190, 210, "191-210"), (210, 400, "211+")]
    era = lambda y: "2008-2022" if y <= 2022 else "2023-2026"
    pool = [x for x in played if x["method"] == "" and x["target_overs"] == 20]
    for r in table("bat_first_by_total.csv"):
        xs = [x for x in pool if era(x["year"]) == r["era"] and any(lo < x["first_total"] <= hi and nm == r["bucket"] for lo, hi, nm in edges)]
        close(f"{r['era']} {r['bucket']} matches", len(xs), r["matches"], 0)
        close(f"{r['era']} {r['bucket']} bat-first wins", sum(not x["chaser_won"] for x in xs), r["bat_first_won"], 0)
    for r in table("par_score.csv"):
        xs = [x for x in pool if era(x["year"]) == r["era"]]
        b, V = irls(np.array([[x["first_total"]] for x in xs], float), np.array([0.0 if x["chaser_won"] else 1.0 for x in xs]))
        par = -b[0] / b[1]
        var = (V[0, 0] + par ** 2 * V[1, 1] + 2 * par * V[0, 1]) / b[1] ** 2
        close(f"{r['era']} par", par, r["par_total"], 0.051)
        close(f"{r['era']} par interval", 1.96 * math.sqrt(var), r["ci_half_width"], 0.051)
        close(f"{r['era']} odds per 10 runs", math.exp(10 * b[1]), r["odds_x_per_10_runs"], 0.0051)

    # --- the chase: re-extract the state at the start of every over, then refit the models by Newton-Raphson
    snaps = []                                                         # year, match, features..., label
    for mid, x in m.items():
        if not (x["method"] == "" and x["target_overs"] == 20 and x["result"] == "normal"):
            continue
        run = legal = wk = 0
        seen = set()
        for r in inn[mid][2]:
            ok = r["wides"] == "" and r["noballs"] == ""
            if ok and legal % 6 == 0 and legal < 120 and legal not in seen and wk < 10:
                seen.add(legal)
                need, left, wih = x["target"] - run, 120 - legal, 10 - wk
                snaps.append((x["year"], mid, 6 * need / left, wih, left, 6 * need / left * wih, float(x["chaser_won"]), legal // 6))
            run += int(r["runs_off_bat"]) + int(r["extras"])
            legal += ok
            wk += bool(r["wicket_type"]) and r["wicket_type"] not in NOT_A_WICKET
    S = np.array([s[0:1] + s[2:] for s in snaps], float)               # year, rrr, wkts_in_hand, balls_left, rrr_x_wkts, won, over
    year, X, y, over = S[:, 0], S[:, 1:5], S[:, 5], S[:, 6]
    model = json.load(open(R / "chase_model.json"))
    tr, te = year <= 2022, year > 2022
    close("train snapshots", tr.sum(), model["train_snapshots"], 0)
    close("test snapshots", te.sum(), model["test_snapshots"], 0)
    bA, _ = irls(X[tr], y[tr])
    for name, got in zip(["intercept", "rrr", "wkts_in_hand", "balls_left", "rrr_x_wkts"], bA):
        close("model A " + name, got, model[name], 5e-3 * max(1, abs(got)))
    pA = predict(bA, X[te])
    close("model A test log loss", logloss(y[te], pA), model["test_log_loss"], 5e-4)
    close("model A test AUC", auc(y[te], pA), model["test_auc"], 5e-4)
    for r in table("chase_by_over.csv"):
        sel = over[te] == int(r["over"])
        close(f"over {r['over']} snapshots", sel.sum(), r["snapshots"], 0)
        close(f"over {r['over']} accuracy", 100 * np.mean((pA[sel] > 0.5) == (y[te][sel] == 1)), r["accuracy_pct"], 0.1)

    def model_row(row):
        trained_to = int(row["trained_on"][-4:])
        a, b2 = year <= trained_to, (year >= int(row["tested_on"][:4])) & (year <= int(row["tested_on"][-4:]))
        flag = (year > 2022).astype(float)[:, None]
        Xf = np.hstack([X, flag]) if row["model"].startswith("B") else X
        coef, _ = irls(Xf[a], y[a])
        p = predict(coef, Xf[b2])
        close(row["model"] + " " + row["tested_on"] + " log loss", logloss(y[b2], p), row["log_loss"], 1e-3)
        close(row["model"] + " " + row["tested_on"] + " AUC", auc(y[b2], p), row["auc"], 1e-3)
        close(row["model"] + " " + row["tested_on"] + " mean predicted", p.mean(), row["mean_predicted"], 1e-3)
        close(row["model"] + " " + row["tested_on"] + " actual", y[b2].mean(), row["actual_win_rate"], 1e-4)
    for row in table("chase_models.csv"):
        model_row(row)
    for row in table("walk_forward.csv"):                              # train on every earlier season, test on this one
        yr = int(row["year"])
        coef, _ = irls(X[year < yr], y[year < yr])
        p = predict(coef, X[year == yr])
        close(f"{yr} walk-forward predicted", p.mean(), row["mean_predicted"], 1e-3)
        close(f"{yr} walk-forward actual", y[year == yr].mean(), row["actual_win_rate"], 1e-4)
        close(f"{yr} walk-forward log loss", logloss(y[year == yr], p), row["log_loss"], 1e-3)
        close(f"{yr} walk-forward gap", 100 * (y[year == yr].mean() - p.mean()), row["gap_points"], 0.15)
    wf = table("walk_forward.csv")
    gaps = [float(r["gap_points"]) for r in wf]
    summ = json.load(open(R / "walk_forward_summary.json"))
    close("seasons under-predicting chasers", sum(g > 0 for g in gaps), summ["seasons_underpredicting_chasers"], 0)
    close("mean gap 2012-2022", np.mean([float(r["gap_points"]) for r in wf if int(r["year"]) <= 2022]), summ["mean_gap_2012_2022"], 1e-9)
    close("mean gap 2023-2026", np.mean([float(r["gap_points"]) for r in wf if int(r["year"]) >= 2023]), summ["mean_gap_2023_2026"], 1e-9)
    print(f"check.py: {n_checked} recomputed numbers agree with results/")


if __name__ == "__main__":
    main()
