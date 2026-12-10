"""Sticky strike proper, and a limit on how fast the delta may move.

Usage:  python -m sleeves.volcarry.sticky_study        (reads results/spy_vix_daily.csv)

remark_study.py left two questions open. The strike-vol arm reads the
strike's vol off a smile centred on TODAY's spot (sticky moneyness: the
smile moves with the index, and a strike that has gone out of the money is
read on the wing). The other rule a desk uses is sticky strike: the smile
is pinned in strike space where it was sold, the index moves across it, and
a strike keeps its vol while the at-the-money vol changes because the money
has moved to a different point of the same smile. The caveat under the
strike-vol arm said a sticky-strike arm "should sit between capped and
strike-vol". This runs it.

What "sticky strike" means here, exactly. The call was sold at the money,
so on the day it was sold its strike WAS the level. Pin the fitted SPY smile
(the shape from ssvi_study.py, as remark_study.py uses it) at the strike.
On a later day the index is at S and VIX is the at-the-money vol at S, which
on the pinned smile is the point k = log(S / K). The level of the pinned
smile is therefore the number L that puts the smile's reading at k equal
to VIX - `sticky_strike_level()` solves for it by fixed point - and the
strike's own vol is that level, because the strike sits at the pinned
smile's k = 0. In a sell-off S is under K, log(S / K) is on the put side,
the put side is ABOVE the level, so the strike's vol sits below VIX by the
height of the put wing at that moneyness. The strike-vol arm reads the call
wing of a smile centred at S at the mirror-image moneyness, and the call
wing is lower, so the two rules disagree by the skew's asymmetry, not by
the skew.

The second thing is a limit on the hedge itself rather than on the vol.
The capped arm kept the down-marks and lost the up-marks by refusing to let
the vol rise; the note said a cap on how far the DELTA may move in a day
would slow the hedges that were right as well as the ones that were wrong,
and left it there. `delta_hedge(max_delta_move=...)` is that cap, on the
re-marked arm, at 0.05, 0.10 and 0.20 shares per option per day. The first
hedge and the liquidation are never limited.

Predictions, written before the run:

  9.  The sticky-strike arm's March 2020 is between the sold-at arm's
      (-2.70) and the strike-vol arm's (-3.85), and nearer the sold-at end:
      on the way down the strike's vol sits further below VIX than the
      strike-vol arm's call-wing read does, because the put wing is the
      high side of an equity smile. Its std is between 0.640 and 0.666.
  10. Over all hedge days the strike's vol under sticky strike averages
      BELOW VIX - the opposite sign to the strike-vol arm's +3.0 points -
      because the index spends more of a month's hedge days under the
      strike than over it only in sell-offs, but when it is over it the call
      side near the money is the smile's dip and the level is barely above
      VIX, while when it is under it the put side climbs fast. Its mean is
      within 0.03 of sold-at and it correlates with re-marked above 0.97.
  11. The delta limit: at 0.05 a day the re-marked arm's March 2020 gets
      more than half of the way back to the sold-at arm's (the sell-off
      moved the delta by more than 0.05 on most of its days) and its std
      falls below the re-marked arm's. The cost is in the calm months: in
      the 214 months where VIX did not rise ten points the limited arm's
      mean is below the re-marked arm's, and in the 24 spike months it is
      above. The limit saves the spike months and costs the calm ones.
  12. The limit binds on 25-45% of hedge days at 0.05, 5-15% at 0.10 and
      under 3% at 0.20, and at 0.20 the arm is the re-marked arm within
      0.01 on both mean and std.

The second pass (`with_candidates=True`) builds the two arms the first pass
named as next steps, and the one that is both. `sticky-plain` is sticky
strike with the last `PLAIN_LAST_DAYS` hedge days re-marked plainly to VIX,
so nothing in it rests on the surface's extrapolated week. `sticky-capped`
is sticky strike never marked above the VIX the call was sold at, the cap
the capped arm of remark_study.py uses. `sticky-capped-plain` is both. The
capped arm itself is run again so the table can hold it. Which one ships is
decided by `select_shipped_arm()` on a rule written before the run: the
arms that use the extrapolated week (sticky-strike, sticky-capped) are not
eligible; of the rest the best Sharpe ships, and two Sharpes within 0.02
of each other go to the better worst month.

Predictions, written before the run (the quick check in the last section
said sticky-plain's std is 0.650 and sticky-capped's is 0.631 with a worst
month of -2.698 and a Sharpe of 2.20; those are taken as read, the rest is
new):

  13. sticky-plain keeps the sticky arm's March 2020 (-3.247) and October
      2008 (-0.926) to the third decimal, because the last week moves no
      delta in a crash, and its mean is within 0.003 of 0.407. Its
      correlation with re-marked rises above 0.96 from 0.954, because five
      of its twenty-one marks are now the re-marked arm's marks.
  14. sticky-capped's March 2020 is the sold-at arm's within 0.01 (the
      pinned level ran 33 to 50 against 33.4 sold at, so the cap binds on
      nearly every day) and its October 2008 is the sticky arm's within
      0.05 (the level sat at 37 against 39.8 sold at, so the cap does not
      bind on the way down). Its mean is below the sticky arm's by 0.004
      to 0.010, the up-marks it gives away, and its correlation with
      re-marked is under 0.954.
  15. sticky-capped-plain has a std between 0.640 and 0.650 and a Sharpe
      between the sold-at arm's 2.13 and the capped arm's 2.19: it gives
      up the extrapolated week, which was where the 0.631 came from, and
      the up-marks, which were worth a cent of mean.
  16. The cap on the sticky level binds on fewer days than the cap on the
      re-mark did (42%), between 25% and 38%, because the sticky level
      sits under VIX on average and under the sold-at vol on 3,011 of
      4,998 days already.
  17. 2022 is a grind, not a crash: VIX never closed above 37. In its
      spike months the eight arms sit within 0.5 of each other and no arm
      loses more than 1.5 in any of them.
  18. sticky-plain ships: its Sharpe is above sticky-capped-plain's by more
      than the 0.02 tie band, because the cap costs more mean than the
      plain week costs std.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from sleeves.volcarry.hedging import delta_hedge
from sleeves.volcarry.hedging_study import (DAILY_CACHE, HEDGE_DAYS, OPTION_SPREAD_VIX_ANCHOR,
                                            OPTION_SPREAD_VOL_PTS, RATE, T_YEARS,
                                            half_spread_vol_pts, load, months, summarize)
from sleeves.volcarry.remark_study import OUT as REMARK_OUT, SPY_SSVI, strike_vol
from sleeves.volcarry.ssvi import SSVIParams

OUT = "results/sticky_study.json"
LIMITS = (0.05, 0.10, 0.20)
ARMS = ("sold-at", "re-marked", "strike-vol", "sticky-strike") + tuple(f"limit-{c:.2f}" for c in LIMITS)
PLAIN_LAST_DAYS = 5          # the surface's shortest fitted expiry is eight days; the last week is extrapolated
CANDIDATES = ("capped", "sticky-plain", "sticky-capped", "sticky-capped-plain")
TABLE_ARMS = ("sold-at", "re-marked", "capped", "strike-vol", "sticky-strike") + CANDIDATES[1:]
ELIGIBLE = ("sold-at", "re-marked", "capped", "strike-vol", "sticky-plain", "sticky-capped-plain")
SPIKE_YEARS = (2008, 2020, 2022)
TAPE_END = "2026-11-15"


def sticky_strike_level(spot, strike, time_left, atm_vol, surface: SSVIParams = SPY_SSVI,
                        iterations: int = 12):
    """The level of a smile pinned at `strike` that reads `atm_vol` at `spot`.

    The pinned smile's at-the-money point is the strike. Today's index is at
    log-moneyness k = log(spot / strike) on it, and today's VIX is what the
    smile reads there. The smile's reading at k is strike_vol(spot=strike,
    strike=spot, ...) at a level L, so L is the fixed point of

        L  =  atm_vol - (strike_vol(strike, spot, t, L) - L)

    which converges in a handful of steps because the wing height moves
    slowly with the level. The strike's own vol is L. At spot == strike it
    is atm_vol exactly, whatever the surface. Floored at one vol point so
    the extrapolated last-week wing cannot drive it through zero. Arrays
    broadcast, so one call does a month of hedge days.
    """
    spot = np.asarray(spot, dtype=float)
    atm_vol = np.asarray(atm_vol, dtype=float)
    level = np.array(np.broadcast_to(atm_vol, np.broadcast(spot, atm_vol, time_left).shape), dtype=float)
    for _ in range(iterations):
        wing = strike_vol(strike, spot, time_left, level, surface) - level
        level = np.maximum(atm_vol - wing, 0.01)
    return level


def sticky_hedge_vols(pinned, vix, sold_vol: float, plain_last_days: int = 0,
                      cap=False, plain_where=None) -> np.ndarray:
    """The hedge vols of a shipped-candidate arm, built from the pinned level.

    `plain_last_days` > 0 replaces that many marks at the end of the month
    with the day's VIX, which is the re-marked arm's mark; the surface's
    last week is extrapolated below its data and this takes it out. `cap`
    marks nothing above `sold_vol`, the VIX the call was sold at, which is
    the capped arm's rule. With neither the pinned level comes back as it
    went in. Order matters only in that the cap is applied last, so a plain
    last-week mark is capped too.

    boundary_study.py adds two ways of saying the same two things.
    `plain_where` is a day-by-day mask of which marks go plain, for a
    boundary that is not a count of days from the end (the smile's fitted
    range is a range of total variance, and where that ends depends on the
    level). `cap` given as an array is a cap per day, which is how a cap
    that may rise is passed; True is still the one number.
    """
    vols = np.array(pinned, dtype=float)
    vix = np.asarray(vix, dtype=float)
    if plain_last_days:
        vols[-plain_last_days:] = vix[-plain_last_days:]
    if plain_where is not None:
        where = np.asarray(plain_where, dtype=bool)
        vols[where] = vix[where]
    if isinstance(cap, np.ndarray):
        vols = np.minimum(vols, cap)
    elif cap:
        vols = np.minimum(vols, sold_vol)
    return vols


def select_shipped_arm(stats: dict, eligible: tuple = ELIGIBLE, tie: float = 0.02) -> str:
    """The rule, written before the run: of the eligible arms the best
    Sharpe ships, and when the top two are within `tie` of each other the
    better worst month ships. Arms that read the extrapolated last week of
    the surface are not eligible, whatever their numbers say."""
    ranked = sorted(eligible, key=lambda a: stats[a]["sharpe"], reverse=True)
    first, second = ranked[0], ranked[1]
    if stats[first]["sharpe"] - stats[second]["sharpe"] < tie and stats[second]["worst"] > stats[first]["worst"]:
        return second
    return first


def trade_sticky_ways(window: pd.DataFrame, option_type: str = "call",
                      option_spread_vol_pts: float = OPTION_SPREAD_VOL_PTS,
                      option_spread_vix_anchor: float | None = OPTION_SPREAD_VIX_ANCHOR,
                      limits: tuple = LIMITS, with_candidates: bool = False,
                      plain_last_days: int = PLAIN_LAST_DAYS) -> dict:
    """One month: the sold-at, re-marked and strike-vol arms again (so the
    tape can be checked against remark_study.json), the sticky-strike arm,
    and the re-marked arm under each per-day delta limit. `with_candidates`
    adds the capped arm and the three sticky variants from `CANDIDATES`;
    off, the row is what the first pass saved."""
    path = window["spy"].to_numpy(dtype=float)
    vix = window["vix"].to_numpy(dtype=float) / 100.0
    sigma = float(vix[0])
    strike = path[0]
    charged = half_spread_vol_pts(float(window["vix"].iloc[0]), option_spread_vol_pts,
                                  option_spread_vix_anchor)
    sold_at = max(sigma - charged / 100.0, 1e-6)
    scale = 100.0 / path[0]
    n_steps = len(path) - 1

    def run(hedge_vols, **kw):
        return delta_hedge(path, strike, T_YEARS, RATE, sold_at, option_type=option_type,
                           sigma_hedge=hedge_vols, **kw)

    time_left = T_YEARS - np.arange(n_steps) * T_YEARS / n_steps
    sold = run(sigma)
    marked = run(vix[:n_steps])
    own = strike_vol(path[:n_steps], strike, time_left, vix[:n_steps])
    off_skew = run(own)
    pinned = sticky_strike_level(path[:n_steps], strike, time_left, vix[:n_steps])
    sticky = run(pinned)
    under = path[:n_steps] < strike
    row = {"date": window.index[0], "implied": sigma, "realized_vol": sold["realized_vol"],
           "vix_max": float(vix[:n_steps].max()),
           "sold-at": sold["pnl"] * scale, "re-marked": marked["pnl"] * scale,
           "strike-vol": off_skew["pnl"] * scale, "sticky-strike": sticky["pnl"] * scale,
           # where each rule put the strike relative to VIX, in vol points
           "sticky_mean_pts": float((pinned - vix[:n_steps]).mean() * 100.0),
           "sticky_min_pts": float((pinned - vix[:n_steps]).min() * 100.0),
           "sticky_max_pts": float((pinned - vix[:n_steps]).max() * 100.0),
           "strike_vol_mean_pts": float((own - vix[:n_steps]).mean() * 100.0),
           "days_under_strike": int(under.sum()),
           "sticky_pts_under": float((pinned - vix[:n_steps])[under].mean() * 100.0) if under.any() else np.nan,
           "sticky_pts_over": float((pinned - vix[:n_steps])[~under].mean() * 100.0) if (~under).any() else np.nan,
           "strike_vol_pts_under": float((own - vix[:n_steps])[under].mean() * 100.0) if under.any() else np.nan,
           # how big the re-marked arm's daily delta moves were, so the limit
           # can be read against what it is limiting
           "max_daily_delta_move": float(np.abs(np.diff(marked["deltas"])).max()),
           "shares_re_marked": marked["shares_traded"]}
    moves = np.abs(np.diff(marked["deltas"]))
    for c in limits:
        limited = run(vix[:n_steps], max_delta_move=c)
        row[f"limit-{c:.2f}"] = limited["pnl"] * scale
        row[f"days_bound_{c:.2f}"] = int((moves > c + 1e-12).sum())
        row[f"shares_limit_{c:.2f}"] = limited["shares_traded"]
    if with_candidates:
        row["capped"] = run(np.minimum(vix[:n_steps], sigma))["pnl"] * scale
        for arm, days, cap in (("sticky-plain", plain_last_days, False), ("sticky-capped", 0, True),
                               ("sticky-capped-plain", plain_last_days, True)):
            row[arm] = run(sticky_hedge_vols(pinned, vix[:n_steps], sigma, days, cap))["pnl"] * scale
        row["days_sticky_capped"] = int((pinned > sigma + 1e-12).sum())
        # what the extrapolated week was marking: the pinned level against
        # VIX over the days sticky-plain takes out, in vol points
        row["last_week_pts"] = float((pinned[-plain_last_days:] - vix[:n_steps][-plain_last_days:]).mean() * 100.0)
    return row


def agreement_with_remark_study(frame: pd.DataFrame, path: str = REMARK_OUT) -> dict:
    """The three repeated arms against what remark_study.py saved, so the
    two studies are shown to be on the same tape and the same arithmetic."""
    with open(path) as fh:
        saved = json.load(fh)
    out = {}
    for arm in ("sold-at", "re-marked", "strike-vol"):
        theirs = pd.Series(saved["monthly"][arm], index=saved["months"])
        mine = pd.Series(frame[arm].to_numpy(), index=[f"{d:%Y-%m}" for d in frame.index])
        both = pd.concat([mine.rename("new"), theirs.rename("old")], axis=1).dropna()
        out[arm] = {"months_compared": int(len(both)),
                    "max_abs_diff": float((both["new"] - both["old"]).abs().max())}
    return out


def verdicts(stats: dict, frame: pd.DataFrame) -> list[dict]:
    std = {a: stats[a]["std"] for a in ARMS}
    mean = {a: stats[a]["mean"] for a in ARMS}
    mar20 = frame.loc["2020-03"].iloc[0]
    spike = frame[(frame["vix_max"] - frame["implied"]) > 0.10]
    calm = frame[(frame["vix_max"] - frame["implied"]) <= 0.10]
    n_days = len(frame) * HEDGE_DAYS
    bound = {c: float(frame[f"days_bound_{c:.2f}"].sum() / n_days) for c in LIMITS}
    corr = float(frame["sticky-strike"].corr(frame["re-marked"]))
    gap = mar20["sold-at"] - mar20["re-marked"]
    recovered = (mar20["limit-0.05"] - mar20["re-marked"]) / gap if gap else np.nan
    return [
        {"claim": "sticky-strike's March 2020 is between sold-at and strike-vol, nearer sold-at; std between 0.640 and 0.666",
         "measured": f"2020-03 sold-at {mar20['sold-at']:+.3f}, sticky {mar20['sticky-strike']:+.3f}, strike-vol "
                     f"{mar20['strike-vol']:+.3f}; std sticky {std['sticky-strike']:.3f}",
         "held": bool(mar20["strike-vol"] < mar20["sticky-strike"] < mar20["sold-at"]
                      and abs(mar20["sticky-strike"] - mar20["sold-at"]) < abs(mar20["sticky-strike"] - mar20["strike-vol"])
                      and std["sold-at"] <= std["sticky-strike"] <= std["strike-vol"])},
        {"claim": "under sticky strike the strike's vol averages below VIX; mean within 0.03 of sold-at; correlation with re-marked above 0.97",
         "measured": f"mean offset {frame['sticky_mean_pts'].mean():+.2f} pts (strike-vol arm {frame['strike_vol_mean_pts'].mean():+.2f}); "
                     f"means sold-at {mean['sold-at']:+.3f}, sticky {mean['sticky-strike']:+.3f}; correlation {corr:.3f}",
         "held": bool(frame["sticky_mean_pts"].mean() < 0 and abs(mean["sticky-strike"] - mean["sold-at"]) < 0.03
                      and corr > 0.97)},
        {"claim": "a 0.05 limit gets more than half of March 2020 back, has a lower std than re-marked, loses in calm months and wins in spike months",
         "measured": f"2020-03 re-marked {mar20['re-marked']:+.3f}, limit-0.05 {mar20['limit-0.05']:+.3f} ({recovered:.0%} of the way to "
                     f"sold-at); std {std['limit-0.05']:.3f} vs {std['re-marked']:.3f}; calm months {calm['limit-0.05'].mean():+.3f} vs "
                     f"{calm['re-marked'].mean():+.3f}, spike months {spike['limit-0.05'].mean():+.3f} vs {spike['re-marked'].mean():+.3f}",
         "held": bool(recovered > 0.5 and std["limit-0.05"] < std["re-marked"]
                      and calm["limit-0.05"].mean() < calm["re-marked"].mean()
                      and spike["limit-0.05"].mean() > spike["re-marked"].mean())},
        {"claim": "the limit binds on 25-45% of days at 0.05, 5-15% at 0.10, under 3% at 0.20; limit-0.20 is re-marked within 0.01 on mean and std",
         "measured": ", ".join(f"{c:.2f}: {b:.1%}" for c, b in bound.items())
                     + f"; limit-0.20 mean {mean['limit-0.20']:+.3f} std {std['limit-0.20']:.3f} vs re-marked "
                       f"{mean['re-marked']:+.3f} / {std['re-marked']:.3f}",
         "held": bool(0.25 <= bound[0.05] <= 0.45 and 0.05 <= bound[0.10] <= 0.15 and bound[0.20] < 0.03
                      and abs(mean["limit-0.20"] - mean["re-marked"]) < 0.01
                      and abs(std["limit-0.20"] - std["re-marked"]) < 0.01)},
    ]


def spike_months_by_year(frame: pd.DataFrame, years: tuple = SPIKE_YEARS, arms: tuple = TABLE_ARMS) -> dict:
    """Each year's spike months (VIX rose more than ten points inside the
    trade) with every arm's P&L, so the arms can be read month by month
    where it mattered. A year with no spike month shows its worst re-marked
    month instead and says so."""
    out = {}
    spike = frame[(frame["vix_max"] - frame["implied"]) > 0.10]
    for y in years:
        rows = spike[spike.index.year == y]
        fallback = rows.empty
        if fallback:
            worst = frame[frame.index.year == y]["re-marked"].idxmin()
            rows = frame.loc[[worst]]
        out[str(y)] = {"spike_months": not fallback,
                       "months": {f"{d:%Y-%m}": {a: float(r[a]) for a in arms} | {"vix_max": float(r["vix_max"] * 100.0)}
                                  for d, r in rows.iterrows()}}
    return out


def candidate_verdicts(stats: dict, frame: pd.DataFrame, shipped: str) -> list[dict]:
    """Predictions 13 to 18, scored."""
    mar20 = frame.loc["2020-03"].iloc[0]
    oct08 = frame.loc["2008-10"].iloc[0]
    corr = {a: float(frame[a].corr(frame["re-marked"])) for a in TABLE_ARMS}
    n_days = len(frame) * HEDGE_DAYS
    capped_share = float(frame["days_sticky_capped"].sum() / n_days)
    spike = frame[(frame["vix_max"] - frame["implied"]) > 0.10]
    y22 = spike[spike.index.year == 2022]
    spread22 = float((y22[list(TABLE_ARMS)].max(axis=1) - y22[list(TABLE_ARMS)].min(axis=1)).max()) if len(y22) else np.nan
    worst22 = float(y22[list(TABLE_ARMS)].min().min()) if len(y22) else np.nan
    plain, capped, both = stats["sticky-plain"], stats["sticky-capped"], stats["sticky-capped-plain"]
    return [
        {"claim": "sticky-plain keeps March 2020 and October 2008 to the third decimal, mean within 0.003 of sticky, correlation with re-marked above 0.96",
         "measured": f"2020-03 {mar20['sticky-plain']:+.3f} vs {mar20['sticky-strike']:+.3f}; 2008-10 {oct08['sticky-plain']:+.3f} vs "
                     f"{oct08['sticky-strike']:+.3f}; mean {plain['mean']:+.3f} vs {stats['sticky-strike']['mean']:+.3f}; "
                     f"correlation {corr['sticky-plain']:.3f}",
         "held": bool(abs(mar20["sticky-plain"] - mar20["sticky-strike"]) < 5e-4
                      and abs(oct08["sticky-plain"] - oct08["sticky-strike"]) < 5e-4
                      and abs(plain["mean"] - stats["sticky-strike"]["mean"]) < 0.003 and corr["sticky-plain"] > 0.96)},
        {"claim": "sticky-capped's March 2020 is sold-at within 0.01, its October 2008 is sticky within 0.05, its mean is 0.004-0.010 under sticky, correlation with re-marked under 0.954",
         "measured": f"2020-03 {mar20['sticky-capped']:+.3f} vs sold-at {mar20['sold-at']:+.3f}; 2008-10 {oct08['sticky-capped']:+.3f} vs "
                     f"sticky {oct08['sticky-strike']:+.3f}; mean {capped['mean']:+.3f} vs {stats['sticky-strike']['mean']:+.3f}; "
                     f"correlation {corr['sticky-capped']:.3f}",
         "held": bool(abs(mar20["sticky-capped"] - mar20["sold-at"]) < 0.01
                      and abs(oct08["sticky-capped"] - oct08["sticky-strike"]) < 0.05
                      and 0.004 <= stats["sticky-strike"]["mean"] - capped["mean"] <= 0.010
                      and corr["sticky-capped"] < 0.954)},
        {"claim": "sticky-capped-plain's std is between 0.640 and 0.650 and its Sharpe between 2.13 and 2.19",
         "measured": f"std {both['std']:.3f}, Sharpe {both['sharpe']:.2f}",
         "held": bool(0.640 <= both["std"] <= 0.650 and 2.13 <= both["sharpe"] <= 2.19)},
        {"claim": "the cap on the sticky level binds on 25-38% of hedge days, under the re-mark cap's 42%",
         "measured": f"{capped_share:.1%}",
         "held": bool(0.25 <= capped_share <= 0.38)},
        {"claim": "in 2022's spike months the arms sit within 0.5 of each other and none loses more than 1.5",
         "measured": f"{len(y22)} spike months in 2022; widest spread across arms {spread22:.3f}; worst arm-month {worst22:+.3f}",
         "held": bool(len(y22) and spread22 <= 0.5 and worst22 >= -1.5)},
        {"claim": "sticky-plain ships, with a Sharpe more than 0.02 above sticky-capped-plain's",
         "measured": f"shipped {shipped}; Sharpe sticky-plain {plain['sharpe']:.3f}, sticky-capped-plain {both['sharpe']:.3f}",
         "held": bool(shipped == "sticky-plain" and plain["sharpe"] - both["sharpe"] > 0.02)},
    ]


def main() -> None:
    # the cached tape, which ends 2026-11-13 and holds the 238 months the
    # first pass saved; an end past the cache would download a longer tape
    # and the first pass's keys would no longer reproduce
    data = load(end=TAPE_END, cache=DAILY_CACHE)
    windows = months(data)
    frame = pd.DataFrame([trade_sticky_ways(w, with_candidates=True) for w in windows]).set_index("date")
    stats = {a: summarize(frame.rename(columns={a: "pnl"})) for a in ARMS + CANDIDATES}
    print(f"Short one at-the-money SPY call a month, hedged daily: sticky strike, and the re-marked "
          f"hedge under a per-day delta limit.\n{len(frame)} trades, {frame.index[0].date()} to "
          f"{frame.index[-1].date()}, per $100 of underlying.\n")
    print(f"{'':<24} " + " ".join(f"{a:>13}" for a in ARMS))
    for key, label, fmt in (("mean", "average P&L", "{:>13.3f}"), ("std", "std dev of P&L", "{:>13.3f}"),
                            ("sharpe", "annualized Sharpe", "{:>13.2f}"), ("win_rate", "months profitable", "{:>13.1%}"),
                            ("worst", "worst month", "{:>13.3f}"), ("best", "best month", "{:>13.3f}")):
        print(f"{label:<24} " + " ".join(fmt.format(stats[a][key]) for a in ARMS))
    for label in ("2020-03", "2008-10"):
        r = frame.loc[label].iloc[0]
        print(f"{label:<24} " + " ".join(f"{r[a]:>13.3f}" for a in ARMS))
    spike = frame[(frame["vix_max"] - frame["implied"]) > 0.10]
    calm = frame.drop(spike.index)
    print(f"{f'{len(spike)} spike months':<24} " + " ".join(f"{spike[a].mean():>13.3f}" for a in ARMS))
    print(f"{f'{len(calm)} calm months':<24} " + " ".join(f"{calm[a].mean():>13.3f}" for a in ARMS))
    print(f"{'  beat sold-at in spikes':<24} " + " ".join(f"{int((spike[a] > spike['sold-at']).sum()):>13d}" for a in ARMS))
    print(f"{'shares traded':<24} " + " ".join(f"{v:>13.2f}" for v in
          (np.nan, frame["shares_re_marked"].mean(), np.nan, np.nan,
           *[frame[f"shares_limit_{c:.2f}"].mean() for c in LIMITS])))

    under = frame["days_under_strike"].sum()
    print(f"\nSticky strike put the strike's vol {frame['sticky_mean_pts'].mean():+.2f} points from VIX on average "
          f"(strike-vol arm: {frame['strike_vol_mean_pts'].mean():+.2f}); on the {under} hedge days the index was "
          f"under the strike {np.nanmean(frame['sticky_pts_under']):+.2f} (strike-vol {np.nanmean(frame['strike_vol_pts_under']):+.2f}), "
          f"on the {len(frame) * HEDGE_DAYS - under} it was over {np.nanmean(frame['sticky_pts_over']):+.2f}")
    m = frame.loc["2020-03"].iloc[0]
    print(f"  March 2020: sticky mean {m['sticky_mean_pts']:+.2f}, range {m['sticky_min_pts']:+.2f} to {m['sticky_max_pts']:+.2f}; "
          f"the re-marked delta's biggest daily move was {m['max_daily_delta_move']:.3f}")
    n_days = len(frame) * HEDGE_DAYS
    for c in LIMITS:
        b = frame[f"days_bound_{c:.2f}"]
        print(f"Limit {c:.2f} bound on {b.sum() / n_days:.1%} of hedge days, in {int((b == 0).sum())} months never, "
              f"in March 2020 on {int(m[f'days_bound_{c:.2f}'])} of 20")
    print(f"Median month's biggest daily delta move (re-marked): {frame['max_daily_delta_move'].median():.3f}; "
          f"share of months where it exceeded 0.20: {(frame['max_daily_delta_move'] > 0.20).mean():.0%}")

    agree = agreement_with_remark_study(frame)
    print("\nTape check against remark_study.json: " + "; ".join(
        f"{a} {v['months_compared']} months, max abs diff {v['max_abs_diff']:.2e}" for a, v in agree.items()))

    scored = verdicts(stats, frame)
    print("\nPredictions, scored:")
    for v in scored:
        print(f"  [{'held' if v['held'] else 'FAILED'}] {v['claim']}\n         measured: {v['measured']}")

    # ---- second pass: the shipped candidates ----
    shipped = select_shipped_arm(stats)
    by_year = spike_months_by_year(frame)
    corr = {a: float(frame[a].corr(frame["re-marked"])) for a in TABLE_ARMS}
    print(f"\nThe shipped candidates: sticky strike with the last {PLAIN_LAST_DAYS} days re-marked plainly, "
          f"capped at the sold-at VIX, and both.\n")
    print(f"{'':<24} " + " ".join(f"{a:>13}" for a in TABLE_ARMS))
    for key, label, fmt in (("win_rate", "months profitable", "{:>13.1%}"), ("mean", "average P&L", "{:>13.3f}"),
                            ("std", "std dev of P&L", "{:>13.3f}"), ("sharpe", "annualized Sharpe", "{:>13.2f}"),
                            ("worst", "worst month", "{:>13.3f}")):
        print(f"{label:<24} " + " ".join(fmt.format(stats[a][key]) for a in TABLE_ARMS))
    print(f"{'corr. with re-marked':<24} " + " ".join(f"{corr[a]:>13.3f}" for a in TABLE_ARMS))
    for y, block in by_year.items():
        tag = "" if block["spike_months"] else " (no spike month; worst re-marked)"
        for label, r in block["months"].items():
            print(f"{label + ' VIX ' + format(r['vix_max'], '.0f') + tag:<24} " + " ".join(f"{r[a]:>13.3f}" for a in TABLE_ARMS))
    print(f"\nCap on the sticky level bound on {frame['days_sticky_capped'].sum() / n_days:.1%} of hedge days; "
          f"the extrapolated week marked the strike {frame['last_week_pts'].mean():+.2f} points from VIX on average "
          f"({frame['last_week_pts'].median():+.2f} median)")
    print(f"Ships: {shipped} (rule: best Sharpe of {', '.join(ELIGIBLE)}; two within 0.02 go to the better worst month)")
    scored2 = candidate_verdicts(stats, frame, shipped)
    print("\nPredictions, scored:")
    for v in scored2:
        print(f"  [{'held' if v['held'] else 'FAILED'}] {v['claim']}\n         measured: {v['measured']}")

    first_pass = {"n": int(len(frame)), "from": str(frame.index[0].date()), "to": str(frame.index[-1].date()),
                   "limits": list(LIMITS),
                   "arms": {a: {k: float(v) for k, v in stats[a].items()} for a in ARMS},
                   "march_2020": {a: float(m[a]) for a in ARMS},
                   "october_2008": {a: float(frame.loc["2008-10"].iloc[0][a]) for a in ARMS},
                   "spike_months": {"n": int(len(spike)), "mean": {a: float(spike[a].mean()) for a in ARMS},
                                    "beat_sold_at": {a: int((spike[a] > spike["sold-at"]).sum()) for a in ARMS}},
                   "calm_months": {"n": int(len(calm)), "mean": {a: float(calm[a].mean()) for a in ARMS}},
                   "sticky_pts": {"mean": float(frame["sticky_mean_pts"].mean()),
                                  "under_strike": float(np.nanmean(frame["sticky_pts_under"])),
                                  "over_strike": float(np.nanmean(frame["sticky_pts_over"])),
                                  "strike_vol_mean": float(frame["strike_vol_mean_pts"].mean()),
                                  "strike_vol_under_strike": float(np.nanmean(frame["strike_vol_pts_under"])),
                                  "days_under_strike": int(under),
                                  "march_2020": {"mean": float(m["sticky_mean_pts"]), "min": float(m["sticky_min_pts"]),
                                                 "max": float(m["sticky_max_pts"])}},
                   "limit_binds": {f"{c:.2f}": {"share_of_days": float(frame[f"days_bound_{c:.2f}"].sum() / n_days),
                                                "months_never": int((frame[f"days_bound_{c:.2f}"] == 0).sum()),
                                                "march_2020_days": int(m[f"days_bound_{c:.2f}"]),
                                                "shares_traded": float(frame[f"shares_limit_{c:.2f}"].mean())}
                                   for c in LIMITS},
                   "shares_traded_re_marked": float(frame["shares_re_marked"].mean()),
                   "max_daily_delta_move_median": float(frame["max_daily_delta_move"].median()),
                   "correlation_sticky_re_marked": float(frame["sticky-strike"].corr(frame["re-marked"])),
                   "correlation_sticky_strike_vol": float(frame["sticky-strike"].corr(frame["strike-vol"])),
                   "tape_agreement": agree, "verdicts": scored,
                   "monthly": {a: [round(float(x), 5) for x in frame[a]] for a in ARMS},
                   "months": [f"{d:%Y-%m}" for d in frame.index]}
    # The first pass's keys were saved from the tape downloaded on 18 Nov.
    # Yahoo re-adjusts SPY's history by a few 1e-5 between downloads, and
    # the cached tape is not that download, so a re-run keeps the saved
    # first-pass keys as they are and reports how far this tape is from
    # them, the way the first pass did against remark_study.json. Delete the
    # file to write the first pass afresh.
    tape_vs_saved = {}
    if os.path.exists(OUT):
        with open(OUT) as fh:
            saved = json.load(fh)
        if saved.get("months") == first_pass["months"]:
            tape_vs_saved = {a: float(np.abs(np.asarray(first_pass["monthly"][a]) - np.asarray(saved["monthly"][a])).max())
                             for a in ARMS}
            first_pass = {k: saved.get(k, v) for k, v in first_pass.items()}
            print("First-pass keys kept from the saved file; this tape against them: "
                  + "; ".join(f"{a} {d:.2e}" for a, d in tape_vs_saved.items()))
    with open(OUT, "w") as fh:
        json.dump({**first_pass,
                   # the second pass
                   "candidates": {"plain_last_days": PLAIN_LAST_DAYS, "tape_end": TAPE_END,
                                  "tape_vs_first_pass": tape_vs_saved,
                                  "arms": {a: {k: float(v) for k, v in stats[a].items()} for a in CANDIDATES},
                                  "correlation_with_re_marked": corr,
                                  "spike_months_by_year": by_year,
                                  "cap_share_of_days": float(frame["days_sticky_capped"].sum() / n_days),
                                  "last_week_pts": {"mean": float(frame["last_week_pts"].mean()),
                                                    "median": float(frame["last_week_pts"].median())},
                                  "eligible": list(ELIGIBLE), "shipped": shipped,
                                  "verdicts": scored2,
                                  "monthly": {a: [round(float(x), 5) for x in frame[a]] for a in CANDIDATES}}},
                  fh, indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
