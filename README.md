# What wins an IPL match?

Every Indian Premier League match from 2008 to 2026, ball by ball: 1,243 matches and 295,732 deliveries. Four questions:
- does winning the toss help, and what do captains choose;
- how much has scoring changed, and where in the innings;
- what first-innings total is safe, before and after the 2023 Impact Player rule;
- how early can a model that sees only the score, the wickets and the balls left call a chase, and how much does it drift?

Build log: https://mrrishit909.github.io/projects/ipl-cricket/

## Data

Cricsheet (cricsheet.org) ball-by-ball CSVs for every IPL match, pulled 2026-10-03. Cricsheet states that its data is under the
Open Data Commons Attribution License (ODC-By 1.0) on its Register page; the zip's own README does not repeat it, so check
cricsheet.org before reusing the raw files. The raw files (45 MB) are not committed: `download.py` fetches them, and `results/`
holds only match-level tables and aggregates, with no player names.

```
./venv/bin/pip install pandas numpy scipy statsmodels scikit-learn matplotlib certifi      # in a venv
./venv/bin/python download.py    # data/raw/*.csv
./venv/bin/python analyze.py     # results/*
./venv/bin/python check.py
./venv/bin/python charts.py
```

## Steps

1. **Download** the zip (one CSV per match plus an info file per match).
2. **Tables.** `results/matches.csv`: one row per match (toss, winner, innings totals, target, rain method). A super-over tie
   counts as won by the super-over winner; 16 ties and 9 no-results are left out of win-loss counts. The 23 rain-adjusted
   (Duckworth-Lewis) matches are left out of scoring and the model. Wickets exclude "retired hurt".
3. **Toss and chasing:** win rates by season, with exact binomial tests and Wilson intervals (`toss.csv`, `toss_test.json`).
4. **Scoring:** runs per over in the powerplay (overs 1-6), middle (7-15) and death (16-20), sixes per match, and the average
   first-innings total, by season, for full 20-over matches (`scoring.csv`).
5. **Break-even total:** win rate of the side batting first by first-innings total (`bat_first_by_total.csv`), and the total
   at which a logistic curve says 50-50, with a delta-method 95% interval (`par_score.csv`).
6. **Chase model:** at the start of every over of a chase, from runs needed, balls left, wickets in hand and runs-needed rate x
   wickets, the chance the chasing side wins. Model A is trained on 2008-2022 and tested on the 279 matches of 2023-2026. Then
   a walk-forward test (train on every earlier season, test on the next) and a retrained pair, with and without a "new era"
   flag, tested on 2025-2026.
7. **Check.** `check.py` rebuilds the tables from the raw files with plain Python, re-extracts every chase snapshot ball by
   ball, and refits every logistic model with a hand-written Newton-Raphson: 350 numbers agree with `results/`. It also caught
   that scikit-learn's L-BFGS stopped early on the unscaled columns, so the models are fitted by Newton-Raphson in statsmodels.
8. **Charts.**

## Results

- **The toss is a coin flip.** Toss winners won 628 of 1,218 decided matches (51.6%, 95% interval 48.8-54.4, p = 0.29).
  Chasing sides won 666 (54.7%, 51.9-57.5, p = 0.001). Captains choose to field in 66.5% of matches, 83% in 2025 and 2026.
- **Scoring jumped in 2023.** The average first-innings total was 171 in 2022, then 183, 190, 192 and 196 in 2026. Powerplay
  runs per over went from 7.8 to 10.1 and middle overs from 8.1 to 9.3, but death overs only from 10.5 to 10.8. Sixes per
  match: 14.4 in 2022, 19.5 in 2026.
- **A safe total moved up about 25 runs.** The first-innings total at which batting first is a coin flip was 170 (+/- 4) in
  2008-2022 and 195 (+/- 8) in 2023-2026. A total of 191-210 won 73.8% of the time before, 56.7% since; 211 or more, 93.9% then,
  75.3% now.
- **A model can call the chase.** Model A, which never saw 2023-2026, is right 65% of the time before the first ball (from the
  target alone), 79% after nine overs and 88% after fourteen; AUC 0.89, log loss 0.45 against 0.69 for guessing.
- **But it underrates chasers.** Trained on earlier seasons only, it predicted fewer chase wins than happened in 12 of 15
  seasons: by 3.2 points on average in 2012-2022 and 9.1 points in 2023-2026, and by 18.8 points in 2026. A target of 201-220
  won 19% of chases before 2023 and 40% since; Model A said 17%. Retraining with a new-era flag cut the 2025-2026 log loss from
  0.437 to 0.390 but still predicted 48% chase wins against the 56% that happened.

## Not done, and caveats

- The model sees only runs needed, wickets and balls left: no teams, players, venue, dew or pitch. It says who is ahead, not
  who is better.
- The Impact Player rule (a substitute allowed from 2023) is the obvious suspect for the jump in scoring, but this data cannot
  prove cause: squads, pitches and tactics changed too.
- 2023-2026 is 279 matches, so the second-era numbers have wide intervals. The 2026 season is complete in the data (74 matches).
- Snapshots from one match are correlated; that is why the model is judged on whole seasons it did not train on.
