#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON from /input/<id>.in and writes a ranked list of at
most 10 eligible game ids (visits < 25,000) to /output/<id>.out.

Method (fitted offline on the 12 public practice snapshots):
  * Week-type detection: the median per-game ratio of recent-3-day to
    first-3-day daily visits separates the four week kinds cleanly
    (no-breakout ~0.80, quiet ~0.93, normal ~1.05, viral ~1.39).
    A no-breakout week gets an empty list, which is the only way to
    score on it.
  * Each eligible game gets a breakout probability from a logistic
    regression on 37 engineered features: recent level and growth
    (log-linear slopes over all / last-7 / last-4 days, split for new
    vs established games), staying power (favorites share, session
    length capped at 25 min), launch shape (faded-spike ratio,
    one-day-spike flag, acceleration, consistency, last-day jump),
    age sweet spot, flat-projection coverage of the 100k target, and
    week-type interactions (new launches behave differently in viral
    weeks). Coefficients were fitted on the public practice data.
  * List length is chosen to maximise the expected NDCG score under
    the model's own probabilities, with the expected breakout count
    per week type (quiet 2, normal 5, viral 10) as the denominator
    baseline. Only picks with p >= 0.02 are listed.

Deterministic: no randomness, ties broken by game id. Pure stdlib.
"""

import json
import math
import os
import statistics
import sys

# Logistic-regression coefficients fitted on the 12 public practice
# snapshots (2325 eligible games, 68 breakouts). Feature order matches
# build_features() below; MU/SD standardise each feature (index 0 is
# the intercept, mu 0 / sd 1).
W = [-6.406280882524277, 0.3523519690039807, 0.2571639249692667,
     0.046746973055026175, -0.41879619099984816, -0.0018214857633919107,
     0.5559751966965977, 0.23120062975905492, -0.058369938078381575,
     0.4172699687863677, 0.06714870078704545, -1.1699660972554657,
     0.504013949197115, -0.07721176643293513, 0.4533890199102236,
     -0.10415570352499194, 0.3697798443822087, -0.3666967904296938,
     -0.07062608346741914, 0.3316263079759645, -0.28419309150143435,
     0.2724038441486739, 0.4442277360131726, 0.26998155458155054,
     0.17695164688547296, 0.11968091668750286, 0.10428887422796576,
     0.6048349887382011, -0.16610562578850685, 0.3138044645678125,
     0.5919862496512741, -0.2003677009388483, 0.3017717865052355,
     -0.031017559631160867, -0.12886483134146864, 0.3900756345387368,
     -0.6440348143358536, 0.13523260451626556]
MU = [0.0, 2.0464949409374382, 0.017827208654175832, 0.0195812887915086,
      0.019392547259006996, 0.5246721000601701, 1.0610745978946068,
      1.551636308641951, 0.3750537634408602, 0.35698924731182796,
      0.15698924731182795, 0.09419354838709677, 1.241629164846995,
      4.971361185263072, 1.0375114913339456, 0.8522580645161282,
      2.0531341411552986, 0.056344086021505375, 0.009750269704130069,
      0.01963581446892694, 1.5171177744107327, 0.5030322580645162,
      1.0713312957930596, 2.0085349815995452, -0.0524862311845874,
      0.024228640813107404, 0.013715507810116215, 1.97591121847682,
      0.01978494623655914, -1.4609722563767282, 0.05774639055925932,
      0.14096813583909362, 0.017381540683068762, 0.0004456679711070798,
      0.04881290322580646, 0.054353066534074554, 0.0032433894277189724,
      -0.23478105686415807]
SD = [1.0, 0.6714680958773309, 0.08115360232724318, 0.10128778805253437,
      0.11344235460240894, 0.298469749266367, 0.25837565325539064,
      0.6869423068513243, 0.48413679675243665, 0.4791115993331425,
      0.3637906314630684, 0.2920977983986584, 0.6296461994008375,
      0.031041957611389292, 0.2275370813837944, 0.2876971381497669,
      0.6822803567168756, 0.23058497347378823, 0.04861185239098587,
      0.088714457751708, 1.1663935308001965, 0.21997720129785936,
      0.4235210912967342, 0.6524145490814109, 0.6910226300899751,
      0.09263346826816438, 0.10066562634364971, 0.6751220586147718,
      0.13926055485662517, 0.7043830409578737, 0.24182884696270343,
      0.586662943153247, 0.07285437225935161, 0.0359672129212983,
      0.21152546160870733, 0.033515265396511666, 0.06480218165264534,
      0.22449420815076232]

EMPTY_MED = 0.87      # median-ratio below this (both all & established) = no-breakout week
P_FLOOR = 0.02        # never list a pick less likely than this
DISCOUNT = [1.0 / math.log2(i + 2) for i in range(10)]


def log_slope(days, min_pts=3):
    """Log-linear slope of daily visits over the given (index, value) pairs."""
    pts = [(i, math.log(v)) for i, v in days if v > 0]
    if len(pts) < min_pts:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den <= 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def game_features(g):
    """Per-game raw features from one snapshot record."""
    dv = g.get("daily_visits") or []
    n = len(dv)
    visits = g.get("visits", 0)
    nz = [(i, v) for i, v in enumerate(dv) if v > 0]
    last3 = sum(dv[-3:]) / 3.0 if n >= 3 else (sum(dv) / n if n else 0.0)
    prev3 = sum(dv[-6:-3]) / 3.0 if n >= 6 else (sum(dv[:3]) / 3.0 if n else 0.0)
    last1 = dv[-1] if dv else 0
    last7 = sum(dv[-7:]) / 7.0 if n >= 7 else (sum(dv) / n if n else 0.0)
    med = statistics.median(dv) if dv else 0
    slope = log_slope(list(enumerate(dv)))
    slope7 = log_slope(list(enumerate(dv[-7:], start=n - 7))) if n >= 7 else slope
    slope4 = log_slope(list(enumerate(dv[-4:], start=n - 4)), min_pts=2)
    # faded spike: biggest day before the last 3, relative to recent level
    head = dv[:-3] if n > 3 else []
    faded = (max(head) / last3) if head and last3 > 0 else 0.0
    # consistency: share of up-steps among nonzero consecutive pairs, last 7 days
    seg = dv[-7:]
    ups = tot = 0
    for a, b in zip(seg, seg[1:]):
        if a > 0 and b > 0:
            tot += 1
            if b >= a:
                ups += 1
    consist = ups / tot if tot else 0.5
    jump = last1 / last3 if last3 > 0 else 1.0
    first_nz = nz[0][1] if nz else 0
    launch = 0.0
    if len(nz) >= 2 and first_nz > 0:
        launch = math.log(max(last1, 1) / first_nz) / max(len(nz) - 1, 1)
    return {
        "last3": last3, "last1": last1, "last7": last7, "prev3": prev3,
        "slope": slope, "slope7": slope7, "slope4": slope4,
        "fav": g.get("favorites", 0) / visits if visits > 0 else 0.0,
        "sess": g.get("avg_session_min", 0) or 0,
        "age": g.get("days_since_release", 1) or 1,
        "visits": visits,
        "n_nonzero": len(nz),
        "spike": (max(dv) / med) if med > 0 else 0.0,
        "accel": (last3 / prev3) if prev3 > 0 else (2.0 if last3 > 0 else 1.0),
        "faded": min(faded, 5.0),
        "consist": consist,
        "jump": clamp(jump, 0.3, 3.0),
        "first_nz": first_nz,
        "launch": clamp(launch, -0.5, 0.5),
        "max_dv": max(dv) if dv else 0,
    }


def week_stats(games):
    """Median recent/first-3-day ratio, overall and for established games."""
    def med_ratio(gs):
        rs = []
        for g in gs:
            dv = g.get("daily_visits") or []
            if len(dv) < 3:
                continue
            a = sum(dv[:3]) / 3.0
            b = sum(dv[-3:]) / 3.0
            if a > 0:
                rs.append(b / a)
        return statistics.median(rs) if rs else 0.0
    return {
        "med_all": med_ratio(games),
        "med_est": med_ratio([g for g in games if g.get("visits", 0) >= 25000]),
    }


def build_features(f, ws, med_last3):
    slope = clamp(f["slope"], -0.1, 0.3)
    slope7 = clamp(f["slope7"], -0.1, 0.3)
    slope4 = clamp(f["slope4"], -0.1, 0.3)
    spike = f["spike"]
    sess_c = min(f["sess"], 25.0)
    need = max(100000 - f["visits"], 1)
    is_new = 1.0 if f["n_nonzero"] <= 2 else 0.0
    log_sess = math.log10(sess_c) if sess_c > 0 else 0.0
    return [
        1.0,
        math.log10(f["last3"] + 1),
        slope,
        slope7,
        slope4,
        f["fav"] * 10,
        log_sess,
        math.log10(f["age"]) if f["age"] > 0 else 0.0,
        1.0 if f["age"] >= 60 else 0.0,
        1.0 if 15 <= f["age"] < 60 else 0.0,
        1.0 if 2.0 <= spike < 8.0 else 0.0,
        1.0 if spike >= 8.0 else 0.0,
        min(f["accel"], 3.0),
        math.log10(need),
        ws["med_all"],
        f["n_nonzero"] / 14.0,
        math.log10(f["last1"] + 1),
        is_new,
        slope * f["fav"] * 10,
        slope * log_sess,
        f["faded"],
        f["consist"],
        f["jump"],
        math.log10(f["last7"] + 1),
        math.log10(f["last3"] / med_last3) if med_last3 > 0 and f["last3"] > 0 else -2.0,
        slope * ws["med_all"],
        f["launch"],
        math.log10(f["first_nz"] + 1),
        1.0 if f["n_nonzero"] <= 4 and f["last3"] >= 800 else 0.0,
        math.log10(30.0 * f["last3"] / need) if f["last3"] > 0 else -2.0,
        is_new * ws["med_all"],
        is_new * math.log10(f["last1"] + 1),
        slope if f["n_nonzero"] >= 7 else 0.0,
        slope if f["n_nonzero"] < 7 else 0.0,
        max(0.0, f["sess"] - 25.0) / 10.0,
        f["fav"] * ws["med_all"],
        clamp(f["slope7"] - f["slope"], -0.2, 0.2),
        math.log10(f["last3"] / f["max_dv"]) if f["max_dv"] > 0 and f["last3"] > 0 else 0.0,
    ]


def predict(feats):
    z = W[0]
    for j in range(1, len(W)):
        z += W[j] * (feats[j] - MU[j]) / SD[j]
    if z > 30:
        return 1.0
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snap):
    games = snap.get("games") or []
    ws = week_stats(games)
    # No-breakout week: only the empty list scores.
    if ws["med_all"] < EMPTY_MED and ws["med_est"] < EMPTY_MED:
        return []
    eligible = [g for g in games if g.get("visits", 0) < 25000]
    if not eligible:
        return []
    med_last3 = statistics.median([game_features(g)["last3"] for g in eligible])
    scored = []
    for g in eligible:
        f = game_features(g)
        p = predict(build_features(f, ws, med_last3))
        scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    # Expected breakout count by week type (practice means: quiet 2.3,
    # normal 5.3, viral 15 -> capped at 10 for the NDCG denominator).
    m = ws["med_all"]
    nbr = 2 if m < 1.0 else (5 if m < 1.2 else 10)
    # Choose the list length maximising expected NDCG under the model.
    best_k, best_ev, num = 0, 0.0, 0.0
    for k in range(1, min(10, len(scored)) + 1):
        num += scored[k - 1][0] * DISCOUNT[k - 1]
        den = sum(DISCOUNT[:max(k, nbr)])
        ev = num / den
        if ev >= best_ev:
            best_ev, best_k = ev, k
    return [gid for p, gid in scored[:best_k] if p >= P_FLOOR]


def main():
    in_dir = "/input"
    out_dir = "/output"
    if len(sys.argv) > 1:
        in_dir = sys.argv[1]
    if len(sys.argv) > 2:
        out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except FileNotFoundError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        ranked = rank_snapshot(snap)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
