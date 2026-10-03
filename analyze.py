"""Steps 2-4: match and ball tables, then toss, scoring, chasing and a win-probability model for the chase.

    ./venv/bin/python analyze.py
        -> results/matches.csv  toss.csv  toss_test.json  scoring.csv  par_score.csv  bat_first_by_total.csv
           chase_model.json  chase_models.csv  walk_forward.csv  walk_forward_summary.json  chase_by_over.csv  calibration.csv  chase_start.csv
"""
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import log_loss, roc_auc_score

HERE = Path(__file__).parent
RAW, R = HERE / "data" / "raw", HERE / "results"
NOT_A_WICKET = {"retired hurt", "retired not out"}          # the batter can come back
TRAIN_UNTIL = 2022                                           # 2023 is the first season with the Impact Player rule
FEATURES = ["rrr", "wkts_in_hand", "balls_left", "rrr_x_wkts"]
ERA_FEATURES = FEATURES + ["new_era"]


def match_table():
    """Step 2. One row per match from the *_info.csv files, plus innings totals from the ball-by-ball file."""
    rows = []
    for f in sorted(glob.glob(str(RAW / "*_info.csv"))):
        d = defaultdict(list)
        for r in csv.reader(open(f)):
            if r and r[0] == "info":
                d[r[1]].append(r[2:])
        one = lambda k: d[k][0][0] if d.get(k) else None
        teams = [t[0] for t in d["team"]]
        target = next((int(t[1]) for t in d.get("target_runs", []) if t[0] == "2"), None)
        tover = next((float(t[1]) for t in d.get("target_overs", []) if t[0] == "2"), None)      # "9.2" = 9 overs 2 balls
        outcome = one("outcome")
        rows.append({"match_id": int(one("match_id")), "date": one("date").replace("/", "-"), "venue": one("venue"), "city": one("city"),
                     "team1": teams[0], "team2": teams[1], "toss_winner": one("toss_winner"), "toss_decision": one("toss_decision"),
                     "winner": one("winner") or one("eliminator"), "result": outcome or "normal", "method": one("method") or "",
                     "target": target, "target_overs": tover})
    m = pd.DataFrame(rows)
    m["year"] = m["date"].str[:4].astype(int)
    b = pd.read_csv(RAW / "all_matches.csv", low_memory=False)
    b["total"] = b["runs_off_bat"] + b["extras"]
    b["seq"] = np.arange(len(b))                                     # the file is in playing order; keep that order explicitly
    inn = b[b["innings"] <= 2].groupby(["match_id", "innings"])["total"].sum().unstack()
    bat1 = b[b["innings"] == 1].groupby("match_id")["batting_team"].first()
    m = m.merge(inn.rename(columns={1: "first_total", 2: "second_total"}), on="match_id").merge(bat1.rename("bat_first"), on="match_id")
    m["chaser_won"] = np.where(m["result"] == "normal", (m["winner"] != m["bat_first"]).astype(float), np.nan)
    m["toss_winner_won"] = np.where(m["result"] == "normal", (m["winner"] == m["toss_winner"]).astype(float), np.nan)
    return m, b


def scoring(b, m):
    """Step 3. Runs per over by phase, and boundaries, season by season (both innings, regulation overs only)."""
    full = m[(m["method"] == "") & (m["target_overs"] == 20) & (m["result"] != "no result")]       # played to the full 20 overs
    b = b[b["innings"] <= 2].merge(full[["match_id", "year"]], on="match_id")
    b["legal"] = b["wides"].isna() & b["noballs"].isna()
    b["phase"] = pd.cut(b["ball"].astype(int), [-1, 5, 14, 19], labels=["powerplay", "middle", "death"])
    g = b.groupby(["year", "phase"], observed=True).agg(runs=("total", "sum"), balls=("legal", "sum")).reset_index()
    g["rpo"] = (6 * g["runs"] / g["balls"]).round(2)
    s = g.pivot(index="year", columns="phase", values="rpo").reset_index()
    s.columns = ["year", "powerplay_rpo", "middle_rpo", "death_rpo"]
    box = b.groupby("year").agg(sixes=("runs_off_bat", lambda x: (x == 6).sum()))
    mm = full.groupby("year").agg(matches=("match_id", "size"), first_innings_avg=("first_total", "mean")).round(1)
    out = mm.join(box).reset_index().merge(s, on="year")
    out["sixes_per_match"] = (out["sixes"] / out["matches"]).round(1)
    return out


def chase_snapshots(b, m):
    """Every over of a chase: the state at the start of each over of the second innings (full 20-over, no D/L, decided in regulation)."""
    ok = m[(m["method"] == "") & (m["target_overs"] == 20) & (m["result"] == "normal")][["match_id", "year", "target", "chaser_won"]]
    s = b[b["innings"] == 2].merge(ok, on="match_id").sort_values(["match_id", "seq"])
    s["legal"] = s["wides"].isna() & s["noballs"].isna()
    s["wkt"] = s["wicket_type"].notna() & ~s["wicket_type"].isin(NOT_A_WICKET)
    s["runs_before"] = s.groupby("match_id")["total"].cumsum() - s["total"]
    s["balls_before"] = s.groupby("match_id")["legal"].cumsum() - s["legal"].astype(int)
    s["wkts_before"] = s.groupby("match_id")["wkt"].cumsum() - s["wkt"].astype(int)
    snap = s[s["legal"] & (s["balls_before"] % 6 == 0)].drop_duplicates(["match_id", "balls_before"])     # first legal ball of each over
    snap = snap[snap["balls_before"] < 120].copy()
    snap["need"] = snap["target"] - snap["runs_before"]
    snap["balls_left"] = 120 - snap["balls_before"]
    snap["wkts_in_hand"] = 10 - snap["wkts_before"]
    snap["rrr"] = 6 * snap["need"] / snap["balls_left"]
    snap["rrr_x_wkts"] = snap["rrr"] * snap["wkts_in_hand"]
    snap["over"] = snap["balls_before"] // 6
    return snap[snap["wkts_in_hand"] > 0]


def design(d, cols):
    return sm.add_constant(d[cols].to_numpy(float), has_constant="add")


def fit(d, cols):
    """Logistic regression by Newton-Raphson (the exact maximum-likelihood fit; scikit-learn's L-BFGS stopped early on these unscaled columns)."""
    return sm.Logit(d["chaser_won"].to_numpy(float), design(d, cols)).fit(disp=0, method="newton", maxiter=200)


def proba(model, d, cols):
    return model.predict(design(d, cols))


def evaluate(name, clf, cols, trained, d, tested):
    p = proba(clf, d, cols)
    return {"model": name, "trained_on": trained, "tested_on": tested, "matches": int(d["match_id"].nunique()), "snapshots": len(d),
            "log_loss": round(float(log_loss(d["chaser_won"], p)), 4), "auc": round(float(roc_auc_score(d["chaser_won"], p)), 4),
            "mean_predicted": round(float(p.mean()), 4), "actual_win_rate": round(float(d["chaser_won"].mean()), 4)}


def par_score(f):
    """Total at which the side batting first is a coin flip: logistic fit of 'bat first won' on the first-innings total; delta-method 95% interval."""
    r = sm.Logit(1 - f["chaser_won"], sm.add_constant(f["first_total"].astype(float))).fit(disp=0)
    (b0, b1), V = r.params, r.cov_params().to_numpy()
    par = -b0 / b1
    var = (V[0, 0] + par ** 2 * V[1, 1] + 2 * par * V[0, 1]) / b1 ** 2
    return par, 1.96 * np.sqrt(var), np.exp(10 * b1)


def main():
    R.mkdir(exist_ok=True)
    m, b = match_table()
    m.to_csv(R / "matches.csv", index=False)

    played = m[m["result"] == "normal"]
    toss = played.groupby("year").agg(matches=("match_id", "size"), toss_winner_won=("toss_winner_won", "sum"),
                                      chose_field=("toss_decision", lambda x: (x == "field").sum()),
                                      chaser_won=("chaser_won", "sum")).reset_index()
    toss.loc[len(toss)] = ["all"] + [toss[c].sum() for c in toss.columns[1:]]
    toss["toss_winner_won_pct"] = (100 * toss["toss_winner_won"] / toss["matches"]).round(1)
    toss["chose_field_pct"] = (100 * toss["chose_field"] / toss["matches"]).round(1)
    toss["chaser_won_pct"] = (100 * toss["chaser_won"] / toss["matches"]).round(1)
    toss.to_csv(R / "toss.csv", index=False)
    n, k, c = len(played), int(played["toss_winner_won"].sum()), int(played["chaser_won"].sum())
    ci = lambda x: stats.binomtest(x, n).proportion_ci(0.95, method="wilson")
    json.dump({"decided_matches": n, "toss_winner_won": k, "toss_winner_pct": 100 * k / n, "toss_p_two_sided": stats.binomtest(k, n).pvalue,
               "toss_ci_low": 100 * ci(k).low, "toss_ci_high": 100 * ci(k).high, "chaser_won": c, "chaser_pct": 100 * c / n,
               "chaser_p_two_sided": stats.binomtest(c, n).pvalue, "chaser_ci_low": 100 * ci(c).low, "chaser_ci_high": 100 * ci(c).high},
              open(R / "toss_test.json", "w"), indent=2)
    scoring(b, m).to_csv(R / "scoring.csv", index=False)

    # Step 3b: what total is safe when batting first? win rate by first-innings total, and the break-even ("par") total, before and after the Impact Player rule
    f = played[(played["method"] == "") & (played["target_overs"] == 20)].copy()
    f["era"] = np.where(f["year"] <= TRAIN_UNTIL, "2008-2022", "2023-2026")
    f["bucket"] = pd.cut(f["first_total"], [0, 150, 170, 190, 210, 400], labels=["up to 150", "151-170", "171-190", "191-210", "211+"])
    t = f.groupby(["era", "bucket"], observed=True).agg(matches=("match_id", "size"), bat_first_won=("chaser_won", lambda x: (1 - x).sum())).reset_index()
    t["bat_first_won_pct"] = (100 * t["bat_first_won"] / t["matches"]).round(1)
    t.to_csv(R / "bat_first_by_total.csv", index=False)
    pr = []
    for era, g in f.groupby("era"):
        par, half, orr = par_score(g)
        pr.append({"era": era, "matches": len(g), "par_total": round(par, 1), "ci_half_width": round(half, 1), "odds_x_per_10_runs": round(orr, 2)})
    pd.DataFrame(pr).to_csv(R / "par_score.csv", index=False)

    # Step 4: win probability of the chasing team from runs needed, wickets and balls left, at the start of every over.
    # Model A: trained 2008-2022, tested on 2023-2026 (matches the model has never seen, from the new era).
    snap = chase_snapshots(b, m)
    snap["new_era"] = (snap["year"] > TRAIN_UNTIL).astype(int)
    tr, te = snap[snap["year"] <= TRAIN_UNTIL], snap[snap["year"] > TRAIN_UNTIL].copy()
    A = fit(tr, FEATURES)
    te["p"] = proba(A, te, FEATURES)
    rows = [evaluate("A: ball-state only", A, FEATURES, "2008-2022", te, "2023-2026")]
    json.dump({"train_matches": int(tr["match_id"].nunique()), "test_matches": int(te["match_id"].nunique()), "train_snapshots": len(tr), "test_snapshots": len(te),
               "intercept": float(A.params[0]), **{k: float(v) for k, v in zip(FEATURES, A.params[1:])},
               "test_log_loss": rows[0]["log_loss"], "test_auc": rows[0]["auc"],
               "base_rate_log_loss": float(log_loss(te["chaser_won"], np.full(len(te), tr["chaser_won"].mean()))),
               "train_chase_win_rate": float(tr["chaser_won"].mean())}, open(R / "chase_model.json", "w"), indent=2)
    # then the fix: train on 2008-2024, with and without a 'new era' flag, and test on 2025-2026 against model A
    tr2, te2 = snap[snap["year"] <= 2024], snap[snap["year"] >= 2025].copy()
    rows.append(evaluate("A: ball-state only", A, FEATURES, "2008-2022", te2, "2025-2026"))
    C = fit(tr2, FEATURES)
    rows.append(evaluate("C: retrained, no era flag", C, FEATURES, "2008-2024", te2, "2025-2026"))
    B = fit(tr2, ERA_FEATURES)
    rows.append(evaluate("B: retrained + era flag", B, ERA_FEATURES, "2008-2024", te2, "2025-2026"))
    pd.DataFrame(rows).to_csv(R / "chase_models.csv", index=False)

    wf = []                                                              # walk forward: for each season, train on every earlier season
    for y in range(2012, int(snap["year"].max()) + 1):
        d = snap[snap["year"] == y]
        wf.append({"year": y, **{k: v for k, v in evaluate("walk", fit(snap[snap["year"] < y], FEATURES), FEATURES, f"2008-{y - 1}", d, str(y)).items()
                                  if k in ("matches", "log_loss", "auc", "mean_predicted", "actual_win_rate")}})
    wf = pd.DataFrame(wf); wf["gap_points"] = (100 * (wf["actual_win_rate"] - wf["mean_predicted"])).round(1)
    wf.to_csv(R / "walk_forward.csv", index=False)
    json.dump({"seasons": len(wf), "seasons_underpredicting_chasers": int((wf["gap_points"] > 0).sum()),
               "mean_gap_2012_2022": float(wf[wf["year"] <= 2022]["gap_points"].mean()), "mean_gap_2023_2026": float(wf[wf["year"] >= 2023]["gap_points"].mean())},
              open(R / "walk_forward_summary.json", "w"), indent=2)

    by = te.groupby("over").apply(lambda x: pd.Series({"snapshots": len(x), "accuracy_pct": 100 * ((x["p"] > 0.5) == (x["chaser_won"] == 1)).mean(),
                                                       "log_loss": log_loss(x["chaser_won"], x["p"], labels=[0, 1])}), include_groups=False).round(3).reset_index()
    by.to_csv(R / "chase_by_over.csv", index=False)
    bins = np.linspace(0, 1, 11)
    cal = []
    for name, d, p in [("A on 2023-2026", te, te["p"]), ("B on 2025-2026", te2, proba(B, te2, ERA_FEATURES))]:
        g = d.assign(p=p, bin=pd.cut(p, bins, include_lowest=True)).groupby("bin", observed=True).agg(snapshots=("p", "size"), predicted=("p", "mean"), actual=("chaser_won", "mean")).round(3).reset_index()
        g.insert(0, "model", name)
        cal.append(g)
    cal = pd.concat(cal); cal["bin"] = cal["bin"].astype(str)
    cal.to_csv(R / "calibration.csv", index=False)
    # the same model on the first ball of the chase, by target: does a given target win more often after 2022?
    st = snap[snap["over"] == 0].copy()
    st["p_A"] = proba(A, st, FEATURES)
    st["target_bucket"] = pd.cut(st["target"], [0, 160, 180, 200, 220, 400], labels=["up to 160", "161-180", "181-200", "201-220", "221+"])
    st["era"] = np.where(st["year"] <= TRAIN_UNTIL, "2008-2022", "2023-2026")
    cs = st.groupby(["era", "target_bucket"], observed=True).agg(chases=("match_id", "size"), chaser_won_pct=("chaser_won", lambda x: 100 * x.mean()),
                                                                 model_A_pct=("p_A", lambda x: 100 * x.mean())).round(1).reset_index()
    cs.to_csv(R / "chase_start.csv", index=False)

    print(json.load(open(R / "toss_test.json"))); print(pd.DataFrame(pr).to_string(index=False)); print(pd.DataFrame(rows).to_string(index=False)); print(wf.to_string(index=False))
    print(scoring(b, m).to_string(index=False))

if __name__ == "__main__":
    main()
