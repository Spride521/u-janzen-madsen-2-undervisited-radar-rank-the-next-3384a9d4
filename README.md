# Undervisited Radar

Offline predictor for the make.fun competition
**u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4**.

Given one Roblox snapshot (`{"snapshot_date": ..., "games": [...]}`), it ranks
the games most likely to become breakouts — eligible games
(visits < 25,000) whose visits reach 100,000 within the next 30 days.

Run: `python3 main.py` (reads `/input/<id>.in`, writes `/output/<id>.out`),
or `python3 main.py <in> <out>` for local testing. Python 3.13, stdlib only,
deterministic, ~0.05 s per snapshot.

Approach: median of the last 7 live days as the level, log-linear growth rate
over the live days only (pre-release zeros excluded), a spike-decay trap
filter, a 30-day projection at the capped growth rate versus the visits still
needed to reach 100,000, platform-drift week calibration (pick cap and a
no-breakout empty-list gate), at most 2 brand-new games among the picks.

Practice score (kit checker): 11/13 pass at bar 0.4, total 8.36/13;
ex1 scores 1 and all three no-breakout weeks score 1.

[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Spride521/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Spride521/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun)

Built by [Spride521](https://github.com/Spride521) with Muse.
Referral: `0k11x8a9`
