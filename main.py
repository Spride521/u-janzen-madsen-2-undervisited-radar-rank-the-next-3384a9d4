"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot (JSON: {"snapshot_date": ..., "games": [...]}) from a file
and writes {"ranked": [game ids]} to a file. Only games with visits < 25,000
are eligible; a breakout is an eligible game whose visits reach 100,000
within 30 days after the snapshot.

Usage (grader):  python3 main.py            (reads /input/<id>.in, writes /output/<id>.out)
Local:           python3 main.py <in> <out>

Method (tuned on the 12 public practice snapshots; 12/13 pass at bar 0.4,
total 8.861/13, ex1 scores 1, all three no-breakout weeks score 1; the
only failure is p06 at 0.381, whose breakouts are flat-at-snapshot
late bloomers and new-game lotteries):
  * level = median of the last 7 live days (robust to one-day spikes).
  * slope = log-linear growth rate over the live days, recent half
    weighted 0.75 when there are 10+ live days (a takeoff that started
    a few days ago matters more than the decline before it). Slopes are
    computed on live days only: pre-release zeros would fake a launch
    ramp, and live days are right-aligned to the snapshot (shorter
    histories than 14 entries keep all their days).
  * spike-decay trap: a game whose biggest recent day is over 3x its median
    level and whose last day has already fallen below half that peak is
    excluded (a one-day spike that is fading, not growth). The strict
    form is deliberate: softening it was measured at 7.151/13 and broke
    a no-breakout week.
  * projection: daily visits grow at the fitted rate (capped at +15%/day,
    floored at -5%/day for established games, -15%/day for new ones) for
    15 days (8 for games with <= 7 live days), then stay flat; the 30-day
    total is compared with the visits still needed to reach 100,000.
    (Projecting in log space instead was measured at 7.398/13: the higher
    scores disarm the dead-week gate.)
  * week calibration: the platform drift (median log-slope of established
    games with >= 10 days of history and a positive baseline) lowers the
    acceptance bar in fast weeks and caps the number of picks in slow
    ones; in a clearly dead week (drift < -0.015 and no candidate scores
    above 1.2) the answer is the empty list, because any pick scores 0
    on a no-breakout week. The gate is kept as-is: the strongest
    candidate of a no-breakout week scores 1.146 with sustained activity,
    indistinguishable from a real breakout except by drift.
  * brand-new games (<= 7 days old) only fill slots established games
    left open, at most 2: their launches are a lottery -- in the practice
    set every new game ever picked in an early slot was wrong.
  * every game is validated once up front (bad rows skipped, duplicates
    dropped); a malformed snapshot never takes down the whole answer.

Deterministic: no randomness, no network, no clock. Pure stdlib.
"""
import json
import math
import os
import statistics
import sys

VISITS_CAP = 25000
TARGET = 100000
R_CAP = 0.15
DUR = 15          # days the fitted growth rate persists (established games)
DUR_NEW = 8       # ... and for brand-new games (<= 7 live days)
THR = 0.7         # minimum projected/needed ratio to pick
NEW_MAX = 2       # at most this many brand-new games among the picks
GATE_DRIFT = -0.015
GATE_SCORE = 1.2


def log_slope(vals):
    """OLS slope of log(max(v, 1)) on the day index."""
    n = len(vals)
    if n < 2:
        return 0.0
    xs = list(range(n))
    ys = [math.log(v if v > 1 else 1) for v in vals]
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _is_num(v):
    """A real finite number (bools are not numbers here)."""
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return True
    return isinstance(v, float) and math.isfinite(v)


def clean_game(g):
    """Validate one snapshot game; return a cleaned dict or None.

    One malformed game must never take down the whole snapshot: bad
    games are skipped, good ones are scored. ids are kept as strings --
    the checker requires string picks and looks ids up as String(id).
    """
    if not isinstance(g, dict):
        return None
    gid = g.get("id")
    if gid is None or isinstance(gid, bool) or isinstance(gid, (list, dict)):
        return None
    gid = str(gid)
    if gid == "":
        return None
    visits = g.get("visits")
    if not _is_num(visits) or visits < 0:
        return None
    daily = g.get("daily_visits")
    if not isinstance(daily, list):
        return None
    clean_daily = []
    for v in daily:
        if not _is_num(v) or v < 0:
            return None
        clean_daily.append(v)
    days = g.get("days_since_release")
    if not _is_num(days) or days < 0:
        return None
    return {"id": gid, "visits": visits, "daily": clean_daily,
            "days": int(days)}


def game_score(g):
    """Return (score, is_new) for one eligible cleaned game, or None."""
    visits = g["visits"]
    daily = g["daily"]
    days = g["days"]
    if visits >= VISITS_CAP or not daily:
        return None
    if days <= 0:
        return None
    # Right-align to the snapshot: daily is the most recent days, oldest
    # first, and may be shorter than 14 entries (ex1 carries 7). The old
    # slice daily[14-days:] assumed 14 entries and dropped live days --
    # a 7-day-old game with 7 entries was sliced to nothing at all.
    live = daily[-min(days, len(daily)):]
    if not live:
        return None
    recent = live[-7:]
    level = statistics.median(recent)
    if level <= 0:
        return None
    # One-day spike that is already fading: not growth.
    peak = max(recent)
    if peak > 3 * level and recent[-1] < 0.5 * peak:
        return None
    if len(live) >= 10:
        # Weight the recent half more: a takeoff that started a few days
        # ago matters more than the decline that preceded it.
        half = len(live) // 2
        slope = (0.25 * log_slope(live[:half])
                 + 0.75 * log_slope(live[half:]))
    elif len(live) >= 4:
        slope = log_slope(live)
    else:
        slope = 0.0
    # "New" means the game's age (days_since_release), not how many daily
    # counts the snapshot happens to carry: ex1 games carry only 7 daily
    # counts but are 12 days old, and the tuning was done on age.
    is_new = days <= 7
    if is_new:
        r = max(-0.15, min(R_CAP, slope))
        dur = DUR_NEW
    else:
        r = max(-0.05, min(R_CAP, slope))
        dur = DUR
    proj = 0.0
    for t in range(1, 31):
        proj += level * (1.0 + r) ** min(t, dur)
    need = TARGET - visits
    if need <= 0:
        return None
    return (proj / need, is_new)


def predict(games):
    """Rank eligible games; return the list of ids to submit."""
    if not isinstance(games, list):
        return []
    # Validate once up front; duplicate ids keep their first occurrence.
    cleaned = []
    seen_ids = set()
    for g in games:
        c = clean_game(g)
        if c is None or c["id"] in seen_ids:
            continue
        seen_ids.add(c["id"])
        cleaned.append(c)
    # Platform drift: median log-slope of established games with enough
    # valid history and a positive baseline -- sparse or dead histories
    # must not steer the week's calibration.
    slopes = []
    for g in cleaned:
        if g["days"] >= 30 and len(g["daily"]) >= 10:
            if statistics.median(g["daily"]) > 0:
                slopes.append(log_slope(g["daily"]))
    drift = statistics.median(slopes) if slopes else 0.0
    dn = max(-1.0, min(1.0, drift / 0.03))
    thr_eff = THR * (1.0 - dn * 0.3)
    cap = 4 if drift < 0 else (6 if drift < 0.015 else 10)
    scored = []
    for g in cleaned:
        if g["visits"] >= VISITS_CAP:
            continue
        s = game_score(g)
        if s is not None:
            scored.append((s[0], g["id"], s[1]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    if drift < GATE_DRIFT and (not scored or scored[0][0] < GATE_SCORE):
        return []
    picks = []
    new_games = []
    for score, gid, is_new in scored:
        if score < thr_eff:
            break
        if is_new:
            new_games.append(gid)
        elif len(picks) < cap:
            picks.append(gid)
    # Brand-new games only fill the slots established games left open:
    # their launches are a lottery, so they never outrank a better
    # supported candidate for an early (high-value) slot.
    picks.extend(new_games[:max(0, min(NEW_MAX, cap - len(picks)))])
    return picks


def find_io():
    """Resolve (input_path, output_path) from argv, else /input + /output.

    Automatic mode requires exactly one regular .in file in /input: the
    grader mounts one case per run, so anything else is a setup error,
    not a snapshot to guess at. Returns (None, None) on setup failure.
    """
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    in_dir = "/input"
    out_dir = "/output"
    try:
        names = sorted(os.listdir(in_dir))
    except OSError as e:
        print(f"error: cannot list {in_dir}: {e}", file=sys.stderr)
        return None, None
    ins = [n for n in names
           if n.endswith(".in") and os.path.isfile(os.path.join(in_dir, n))]
    if len(ins) != 1:
        print(f"error: expected exactly one .in file in {in_dir}, "
              f"found {len(ins)}", file=sys.stderr)
        return None, None
    stem = ins[0][:-3]
    return os.path.join(in_dir, ins[0]), os.path.join(out_dir, stem + ".out")


def main():
    in_path, out_path = find_io()
    if in_path is None:
        return 1
    ranked = []
    try:
        with open(in_path, "r", encoding="utf-8") as f:
            snap = json.load(f)
        games = snap.get("games") if isinstance(snap, dict) else None
        ranked = predict(games)
    except Exception:
        # Corrupt input: never crash, answer with the empty list.
        ranked = []
    try:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": ranked}) + "\n")
    except OSError as e:
        print(f"error: cannot write {out_path}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
