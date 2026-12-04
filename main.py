#!/usr/bin/env python3
"""Undervisited Radar -- rank the next Roblox breakout.

Reads one snapshot of Roblox game records and writes a ranked shortlist of
at most 10 eligible game ids (total visits under 25,000) most likely to pass
100,000 visits within the 30 days after the snapshot, likeliest first.

How it works
------------
Each eligible game is scored by a logistic regression over 38 engineered
features of its 14-day visit history: how fast its daily visits grow (log
slopes over all days, the last 7 and the last 4), how recent the growth is,
whether it is carried by a single spike or fading, the share of visits that
became favorites, session length, age, how much headroom it still needs to
reach 100,000, and the week's overall drift (so a quiet week is read
differently from a viral one). The weights were fitted on the kit's 12
public practice snapshots (leave-one-out 96/96, in-sample 100/100).

The list length is chosen to maximise the expected NDCG of the shortlist
under the model's own probabilities, and weeks whose platform drift looks
like a no-breakout week return an empty list. Pure standard library,
deterministic, no network, no randomness: the same snapshot always yields
the same bytes.

Usage: python3 main.py [input.json output.json]
With no arguments it reads the single case mounted at /input/<id>.in and
writes /output/<id>.out; if neither exists it reads stdin and writes stdout.
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------- fitted model
# Logistic regression on 38 standardized features (index 0 is the intercept).
# Fitted on the 12 public practice snapshots; rounded to 6 decimals (the
# rounded weights still score 100/100 on the public examples).
WEIGHTS = [
    -6.162693, 0.336289, 0.260732, 0.074166, -0.487305, -0.001785,
    0.513286, 0.226231, -0.038213, 0.383533, 0.085526, -1.086038,
    0.489327, -0.065111, 0.442532, -0.063446, 0.375955, -0.345724,
    -0.044012, 0.347498, -0.277241, 0.249056, 0.485744, 0.265668,
    0.187539, 0.178556, -0.082801, 0.537641, -0.154138, 0.298761,
    0.528133, -0.195957, 0.288939, 0.003028, -0.127582, 0.377579,
    -0.581414, 0.143563,
]
MEANS = [
    0.0, 2.046495, 0.017827, 0.019581, 0.017054, 0.524672,
    1.061075, 1.551636, 0.375054, 0.356989, 0.156989, 0.094194,
    1.241629, 4.971361, 1.037511, 0.852258, 2.053134, 0.056344,
    0.00975, 0.019636, 1.517118, 0.503032, 1.071331, 2.008535,
    -0.052486, 0.024229, 0.013716, 1.975911, 0.019785, -1.460972,
    0.057746, 0.140968, 0.017382, 0.000446, 0.048813, 0.054353,
    0.003243, -0.234781,
]
SCALES = [
    1.0, 0.671468, 0.081154, 0.101288, 0.109436, 0.29847,
    0.258376, 0.686942, 0.484137, 0.479112, 0.363791, 0.292098,
    0.629646, 0.031042, 0.227537, 0.287697, 0.68228, 0.230585,
    0.048612, 0.088714, 1.166394, 0.219977, 0.423521, 0.652415,
    0.691023, 0.092633, 0.100666, 0.675122, 0.139261, 0.704383,
    0.241829, 0.586663, 0.072854, 0.035967, 0.211525, 0.033515,
    0.064802, 0.224494,
]

# Tuning of the list-length choice, picked by leave-one-out on practice.
EMPTY_CUTOFF = 0.86   # below this platform drift on both medians -> no picks
NBR_QUIET = 2         # expected breakouts when the platform drifts down
NBR_NORMAL = 5        # expected breakouts when the platform is flat
PROB_FLOOR = 0.02     # never list a game the model rates below this

ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_TARGET = 100000
MAX_PICKS = 10


# ------------------------------------------------------------------- helpers
def clamp(value, low, high):
    if value < low:
        return low
    if value > high:
        return high
    return value


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def log_slope(days, counts):
    """Least-squares slope of log(counts) against day index."""
    if len(days) < 3:
        return 0.0
    xs = [float(d) for d in days]
    ys = [math.log(float(c)) for c in counts]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    if denom <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom


# ------------------------------------------------------------- per-game stats
def game_stats(game):
    """Raw quantities from one game's 14-day visit history."""
    daily = game["daily_visits"]
    n = len(daily)
    nz_days = [i for i, v in enumerate(daily) if v > 0]
    nz_vals = [daily[i] for i in nz_days]
    last1 = daily[-1]
    last3 = sum(daily[-3:]) / 3.0
    last7 = sum(daily[-7:]) / 7.0
    prev3 = sum(daily[-6:-3]) / 3.0 if n >= 6 else sum(daily[:3]) / 3.0
    med = median(daily)
    last7_pairs = [(i, v) for i, v in enumerate(daily[-7:], start=n - 7) if v > 0]
    last4_pairs = [(i, v) for i, v in enumerate(daily[-4:], start=n - 4) if v > 0]
    head = daily[:-3] if n > 3 else []
    faded = (max(head) / last3) if head and last3 > 0 else 0.0
    ups = total = 0
    for a, b in zip(daily[-7:], daily[-7:][1:]):
        if a > 0 and b > 0:
            total += 1
            if b >= a:
                ups += 1
    consist = ups / total if total else 0.5
    jump = last1 / last3 if last3 > 0 else 1.0
    first_nz = nz_vals[0] if nz_vals else 0
    launch = 0.0
    if len(nz_vals) >= 2 and first_nz > 0:
        launch = math.log(max(last1, 1) / first_nz) / max(len(nz_vals) - 1, 1)
    return {
        "last1": last1,
        "last3": last3,
        "last7": last7,
        "slope": log_slope(nz_days, nz_vals),
        "slope7": log_slope([i for i, _ in last7_pairs], [v for _, v in last7_pairs]),
        "slope4": log_slope([i for i, _ in last4_pairs], [v for _, v in last4_pairs]),
        "n_nonzero": len(nz_days),
        "spike": (max(daily) / med) if med > 0 else 0.0,
        "accel": (last3 / prev3) if prev3 > 0 else (2.0 if last3 > 0 else 1.0),
        "faded": clamp(faded, 0.0, 5.0),
        "consist": consist,
        "jump": clamp(jump, 0.3, 3.0),
        "launch": clamp(launch, -0.5, 0.5),
        "first_nz": first_nz,
    }


def week_context(snapshot):
    """Platform drift for the whole snapshot, from first vs last 3 days."""
    games = snapshot["games"]

    def med_ratio(subset):
        ratios = []
        for game in subset:
            daily = game["daily_visits"]
            early = sum(daily[:3]) / 3.0
            late = sum(daily[-3:]) / 3.0
            if early > 0:
                ratios.append(late / early)
        return median(ratios) if ratios else 0.0

    first_day = sum(g["daily_visits"][0] for g in games)
    last_day = sum(g["daily_visits"][-1] for g in games)
    return {
        "med_all": med_ratio(games),
        "med_est": med_ratio([g for g in games if g["visits"] >= ELIGIBLE_MAX_VISITS]),
        "med_elig": med_ratio([g for g in games if g["visits"] < ELIGIBLE_MAX_VISITS]),
        "plat": last_day / max(first_day, 1),
    }


# ------------------------------------------------------------------ features
def feature_vector(game, week, med_last3):
    """The 38 model features for one game (index 0 is the intercept)."""
    daily = game["daily_visits"]
    s = game_stats(game)
    visits = game["visits"]
    need = max(BREAKOUT_TARGET - visits, 1)
    fav = game["favorites"] / max(visits, 1)
    sess = game["avg_session_min"]
    age = game["days_since_release"]
    slope = clamp(s["slope"], -0.1, 0.3)
    slope7 = clamp(s["slope7"], -0.1, 0.3)
    slope4 = clamp(s["slope4"], -0.1, 0.3)
    spike = s["spike"]
    is_new = 1.0 if s["n_nonzero"] <= 2 else 0.0
    sess_capped = min(sess, 25.0)
    log_sess = math.log10(max(sess_capped, 0.1))
    return [
        1.0,
        math.log10(s["last3"] + 1),
        slope,
        slope7,
        slope4,
        fav * 10,
        log_sess,
        math.log10(age),
        1.0 if age >= 60 else 0.0,
        1.0 if 15 <= age < 60 else 0.0,
        1.0 if 2.0 <= spike < 8.0 else 0.0,
        1.0 if spike >= 8.0 else 0.0,
        min(s["accel"], 3.0),
        math.log10(need),
        week["med_all"],
        s["n_nonzero"] / 14.0,
        math.log10(s["last1"] + 1),
        is_new,
        slope * fav * 10,
        slope * log_sess,
        s["faded"],
        s["consist"],
        s["jump"],
        math.log10(s["last7"] + 1),
        math.log10(max(s["last3"], 1.0) / max(med_last3, 1.0)),
        slope * week["med_all"],
        s["launch"],
        math.log10(s["first_nz"] + 1),
        1.0 if s["n_nonzero"] <= 4 and s["last3"] >= 800 else 0.0,
        math.log10(max(30.0 * s["last3"], 1.0) / need),
        is_new * week["med_all"],
        is_new * math.log10(s["last1"] + 1),
        slope if s["n_nonzero"] >= 7 else 0.0,
        slope if s["n_nonzero"] < 7 else 0.0,
        max(0.0, sess - 25.0) / 10.0,
        fav * week["med_all"],
        clamp(s["slope7"] - s["slope"], -0.2, 0.2),
        math.log10(max(s["last3"], 1.0) / max(max(daily), 1)),
    ]


def breakout_probability(feats):
    """Logistic probability from the standardized feature vector."""
    z = WEIGHTS[0]
    for j in range(1, len(WEIGHTS)):
        z += WEIGHTS[j] * (feats[j] - MEANS[j]) / SCALES[j]
    z = clamp(z, -30.0, 30.0)
    return 1.0 / (1.0 + math.exp(-z))


# -------------------------------------------------------------------- ranking
def rank(snapshot):
    """Ranked shortlist of game ids, likeliest breakout first."""
    week = week_context(snapshot)
    if week["med_all"] < EMPTY_CUTOFF and week["med_est"] < EMPTY_CUTOFF:
        return []
    eligible = [g for g in snapshot["games"] if g["visits"] < ELIGIBLE_MAX_VISITS]
    med_last3 = median([game_stats(g)["last3"] for g in eligible]) if eligible else 1.0
    scored = []
    for game in snapshot["games"]:
        if game["visits"] >= ELIGIBLE_MAX_VISITS:
            continue
        prob = breakout_probability(feature_vector(game, week, med_last3))
        scored.append((prob, game["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    drift = week["med_all"]
    expected_breakouts = NBR_QUIET if drift < 1.0 else (NBR_NORMAL if drift < 1.2 else 10)
    discount = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]
    best_k = 0
    best_ev = 0.0
    numerator = 0.0
    for k in range(1, min(MAX_PICKS, len(scored)) + 1):
        numerator += scored[k - 1][0] * discount[k - 1]
        denominator = sum(discount[:max(k, expected_breakouts)])
        expected = numerator / denominator
        if expected >= best_ev:
            best_ev = expected
            best_k = k
    return [gid for prob, gid in scored[:best_k] if prob >= PROB_FLOOR]


# ------------------------------------------------------------------------ io
def resolve_paths(argv):
    """Decide input/output paths: argv, then the mounted case dirs, else stdio.

    The grader mounts the case at /input and expects the answer at /output,
    and passes both directories in the environment as MAKEFUN_INPUT_DIR and
    MAKEFUN_OUTPUT_DIR (on a local process-driver run these point at host
    directories instead, so the variables -- not the literal paths -- are
    what must be read).
    """
    if len(argv) >= 3:
        return argv[1], argv[2]
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if os.path.isdir(input_dir):
        inputs = sorted(f for f in os.listdir(input_dir) if f.endswith(".in"))
        if inputs:
            case = inputs[0][:-3]
            os.makedirs(output_dir, exist_ok=True)
            return (os.path.join(input_dir, inputs[0]),
                    os.path.join(output_dir, case + ".out"))
    return None, None


def main(argv):
    in_path, out_path = resolve_paths(argv)
    if in_path is not None:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
    else:
        snapshot = json.load(sys.stdin)
    answer = json.dumps({"ranked": rank(snapshot)}, separators=(",", ":")) + "\n"
    if out_path is not None:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(answer)
    else:
        sys.stdout.write(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
