"""Put the plain boundary where the data ends, let the cap rise, and bootstrap the gap.

Usage:  python -m sleeves.volcarry.boundary_study     (reads results/spy_vix_daily.csv)

The last pass of sticky_study.py shipped sticky strike with the last five
hedge days re-marked plainly to VIX and the level capped at the vol the
call was sold at: std 0.635, worst month -2.698, Sharpe 2.20 against the
sold-at arm's 2.13. Its closing paragraph named three things it had not
done. The plain week was five hedge days, not "the days past the surface's
shortest fitted expiry (eight)", so it said the sixth and seventh days
still read the extrapolation. The cap was the day-one VIX, so a call sold
at 12 in a month that runs to 20 never marks above 12 whatever the smile
says. And the rule that shipped it was a Sharpe on 238 months, where the
gap between 2.17 and 2.20 is inside the sampling error of either, with no
number on how far inside.

The first thing is a question of units before it is a question of P&L.
The "eight days" is the first row of ssvi_study.py's table, T * 365 for the
2026-10-07 slice, so it is eight CALENDAR days: T = 8/365 = 0.0219 years.
The hedge's clock is 21 trading days over T = 21/252, so a hedge day with
six days left is at 6/252 = 0.0238 years, inside the fitted range, and one
with five left is at 0.0198, outside it. A boundary at the shortest fitted
expiry, in the surface's own units, is the five-day rule already.
`extrapolated_in_time()` is that boundary. The eight-HEDGE-day boundary
the last section had in mind (11.6 calendar days) is run too, as the
literal reading.

But the shape the surface was fitted with is not a function of T at all.
SSVI's smile in log-moneyness depends on one number, theta, the
at-the-money total variance, and the power law phi(theta) was fitted over
theta from 0.00021 (10.2% at eight days) to 0.064. That is the axis the
notes meant by "the power law extrapolated below the data", and on that
axis where the data ends depends on the level: at a level of 10% it is 5.3
trading days from expiry, at 20% 1.3 days, and past 23% it is beyond
expiry. `extrapolated_in_variance()` is that boundary, and under it a
crash month reads the smile to the last day. The arms that use it are
`theta-plain` (no cap) and `theta-capped`.

The second thing is `rising_cap()`: the cap on the level is the highest
VIX seen so far in the trade rather than the first day's, so it can only
rise. Both plain boundaries and both caps go through the same
`sticky_hedge_vols()` as before, which now takes a mask and a per-day cap.

The third is a paired moving-block bootstrap of the monthly P&Ls, every
arm resampled on the same months, 2,000 draws of three-month blocks (the
allocator's `paired_sharpe_bootstrap()` scheme and seed), so every Sharpe
in the table has a band and every gap between two arms has one. The
shipping rule is `select_shipped_arm_banded()`: the arms that read the
smile below the fitted range of theta on any hedge day are not eligible,
of the rest the best Sharpe ships, and when the 90% band on the gap to the
runner-up contains zero the better worst month ships instead. The 0.02 tie
band of the last rule is replaced by the measured one.

Predictions, written before the run:

  19. The time boundary at 8/365 years is the five-day rule on the 21-step
      clock, so the shipped arm reproduces to the fifth decimal under it,
      and the last section's "sixth and seventh days still read the
      extrapolation" was a trading-day count applied to a calendar-day
      number. The eight-hedge-day arm with the cap has a std between the
      shipped arm's 0.635 and the capped arm's 0.644, since its eight
      plain-and-capped marks are the capped arm's marks, and its worst
      month is -2.698 within 0.01.
  20. The variance boundary takes out under 10% of hedge days over the tape
      (the five-day rule takes 23.8%), fewer than five days in all of the
      24 spike months together, and the five-day arm reads the smile below
      the fitted theta on under ten of 4,998 days, every one with VIX
      under 10, so under the rule written in variance it is not eligible
      and the eight-day arm is.
  21. theta-capped is sticky-capped in every spike month within 0.01 and in
      March 2020 to the third decimal (-2.698), with std 0.631 to 0.633;
      theta-plain is sticky-strike the same way (worst -3.247 within 0.01,
      std 0.631 to 0.635, Sharpe 2.21 to 2.24).
  22. The rising cap binds on under 10% of hedge days against the fixed
      cap's 35%, because the pinned level sits under VIX on exactly the
      days VIX makes a new high (the index is under the strike, on the put
      side). Its March 2020 and September 2008 are sticky-plain's within
      0.01, its std is between 0.645 and 0.650, and it does not ship.
  23. The 90% band on the shipped arm's own Sharpe is at least 0.6 wide, so
      the old 0.02 tie band was under a twentieth of it. The bands on the
      gaps to sticky-plain (0.03) and to sold-at (0.07) both contain zero;
      the shipped arm is ahead of sticky-plain in 60 to 80% of draws and of
      sold-at in 70 to 90%.
  24. theta-plain has the best Sharpe of the eligible arms, its gap to
      theta-capped is inside the band, and theta-capped ships on the worst
      month, at the shipped arm's numbers to the second decimal (mean
      0.40, std 0.63, Sharpe 2.20, worst -2.70).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from sleeves.volcarry.hedging import delta_hedge
from sleeves.volcarry.hedging_study import (DAILY_CACHE, HEDGE_DAYS, OPTION_SPREAD_VIX_ANCHOR,
                                            OPTION_SPREAD_VOL_PTS, RATE, T_YEARS,
                                            half_spread_vol_pts, load, months, summarize)
from sleeves.volcarry.remark_study import strike_vol
from sleeves.volcarry.sticky_study import (OUT as STICKY_OUT, PLAIN_LAST_DAYS, TAPE_END,
                                           sticky_hedge_vols, sticky_strike_level)

OUT = "results/boundary_study.json"
# The first row of ssvi_study.py's table: the 2026-10-07 slice, T * 365 = 8,
# at-the-money 10.2%, theta 0.00021. The surface's shape is fitted on theta
# alone, so the second number is where its data ends and the first is only
# where it ends at that chain's level.
SURFACE_SHORTEST_T = 8 / 365
SURFACE_SHORTEST_THETA = 0.00021
EIGHT_HEDGE_DAYS = 8
ARMS = ("sold-at", "capped", "sticky-plain", "sticky-capped", "shipped", "eight-capped",
        "theta-plain", "theta-capped", "rising-cap")
# what each arm is called in sticky_study.json, for the tape check
SAVED_AS = {"sold-at": "sold-at", "capped": "capped", "sticky-plain": "sticky-plain",
            "sticky-capped": "sticky-capped", "shipped": "sticky-capped-plain"}
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_BLOCK = 3
BOOTSTRAP_SEED = 0
BAND = 0.90
SPIKE_MONTHS = ("2008-09", "2008-10", "2008-11", "2020-02", "2020-03", "2020-06", "2020-10",
                "2022-01", "2022-02", "2022-04")


def extrapolated_in_time(time_left, shortest_t: float = SURFACE_SHORTEST_T) -> np.ndarray:
    """Which hedge days are nearer expiry than the surface's shortest fitted
    slice, in the surface's units (years). On the 21-step clock this is the
    last five days: 6/252 is over 8/365 and 5/252 is under it."""
    return np.asarray(time_left, dtype=float) < shortest_t


def extrapolated_in_variance(level, time_left, theta_min: float = SURFACE_SHORTEST_THETA) -> np.ndarray:
    """Which hedge days read the smile at a total variance under the
    smallest the shape was fitted on. The smile is read at theta = level^2 *
    time_left, so where the data ends moves with the level: a 10% level is
    out of range with 5.3 trading days left, a 20% level with 1.3, and past
    23% the range reaches expiry."""
    level = np.asarray(level, dtype=float)
    return level ** 2 * np.asarray(time_left, dtype=float) < theta_min


def rising_cap(vix, sold_vol: float) -> np.ndarray:
    """A cap that may only rise: the highest VIX seen so far in the trade,
    never under the vol the call was sold at. On a day VIX makes a new
    high the cap is VIX itself."""
    return np.maximum(np.maximum.accumulate(np.asarray(vix, dtype=float)), sold_vol)


def trade_boundary_ways(window: pd.DataFrame, option_type: str = "call",
                        option_spread_vol_pts: float = OPTION_SPREAD_VOL_PTS,
                        option_spread_vix_anchor: float | None = OPTION_SPREAD_VIX_ANCHOR,
                        plain_last_days: int = PLAIN_LAST_DAYS, eight: int = EIGHT_HEDGE_DAYS,
                        shortest_t: float = SURFACE_SHORTEST_T,
                        theta_min: float = SURFACE_SHORTEST_THETA) -> dict:
    """One month under the nine arms. The first five are sticky_study.py's
    arithmetic again so the file can be checked against its JSON; the rest
    are the two boundaries and the rising cap. Every arm sells the same
    call at the same price and differs only in the vol in its delta."""
    path = window["spy"].to_numpy(dtype=float)
    vix = window["vix"].to_numpy(dtype=float) / 100.0
    sigma = float(vix[0])
    strike = path[0]
    charged = half_spread_vol_pts(float(window["vix"].iloc[0]), option_spread_vol_pts,
                                  option_spread_vix_anchor)
    sold_at = max(sigma - charged / 100.0, 1e-6)
    scale = 100.0 / path[0]
    n_steps = len(path) - 1
    v = vix[:n_steps]
    time_left = T_YEARS - np.arange(n_steps) * T_YEARS / n_steps
    pinned = sticky_strike_level(path[:n_steps], strike, time_left, v)
    in_time = extrapolated_in_time(time_left, shortest_t)
    in_var = extrapolated_in_variance(pinned, time_left, theta_min)
    cap_up = rising_cap(v, sigma)

    def run(hedge_vols):
        return delta_hedge(path, strike, T_YEARS, RATE, sold_at, option_type=option_type,
                           sigma_hedge=hedge_vols)["pnl"] * scale

    vols = {"sold-at": sigma, "capped": np.minimum(v, sigma),
            "sticky-plain": sticky_hedge_vols(pinned, v, sigma, plain_last_days),
            "sticky-capped": sticky_hedge_vols(pinned, v, sigma, cap=True),
            "shipped": sticky_hedge_vols(pinned, v, sigma, plain_last_days, cap=True),
            "eight-capped": sticky_hedge_vols(pinned, v, sigma, eight, cap=True),
            "theta-plain": sticky_hedge_vols(pinned, v, sigma, plain_where=in_var),
            "theta-capped": sticky_hedge_vols(pinned, v, sigma, plain_where=in_var, cap=True),
            "rising-cap": sticky_hedge_vols(pinned, v, sigma, plain_last_days, cap=cap_up)}
    row = {"date": window.index[0], "implied": sigma, "vix_max": float(v.max()),
           **{arm: run(h) for arm, h in vols.items()},
           # the time boundary against the day count, so the identity is measured and not assumed
           "time_boundary_days": int(in_time.sum()),
           "time_boundary_is_last_days": bool(np.array_equal(in_time, np.arange(n_steps) >= n_steps - plain_last_days)),
           # how many reads each boundary leaves below the fitted theta
           "theta_days_out": int(in_var.sum()),
           "five_day_reads_below": int((in_var & ~(np.arange(n_steps) >= n_steps - plain_last_days)).sum()),
           "eight_day_reads_below": int((in_var & ~(np.arange(n_steps) >= n_steps - eight)).sum()),
           # the smallest count of last days that would have read nothing below this month
           "clean_boundary_days": int(n_steps - np.flatnonzero(in_var).min()) if in_var.any() else 0,
           # what the five-day arm's reads below the data looked like: the level
           # the smile was read at and the VIX that day, in vol points
           "below_level_max": float(pinned[in_var & ~(np.arange(n_steps) >= n_steps - plain_last_days)].max() * 100.0)
           if (in_var & ~(np.arange(n_steps) >= n_steps - plain_last_days)).any() else np.nan,
           "below_vix_max": float(v[in_var & ~(np.arange(n_steps) >= n_steps - plain_last_days)].max() * 100.0)
           if (in_var & ~(np.arange(n_steps) >= n_steps - plain_last_days)).any() else np.nan,
           # where each cap bound: the level over the cap on a day the smile was read
           "fixed_cap_binds": int((pinned > sigma + 1e-12).sum()),
           "rising_cap_binds": int((pinned > cap_up + 1e-12).sum())}
    return row


def block_bootstrap_sharpes(frame: pd.DataFrame, arms: tuple = ARMS, draws: int = BOOTSTRAP_DRAWS,
                            block: int = BOOTSTRAP_BLOCK, seed: int = BOOTSTRAP_SEED) -> pd.DataFrame:
    """Every arm's annualized Sharpe on the same resampled months, one row
    per draw. The months come in moving blocks so a crash and the month
    after it travel together, and the same index goes to every arm, so a
    draw that flatters one arm flatters the rest and the difference of two
    columns is the paired gap. Same scheme and seed as the allocator's
    paired_sharpe_bootstrap(), which is why a pair of columns here agrees
    with it to the last digit."""
    x = frame[list(arms)].to_numpy(dtype=float)
    n = len(x)
    rng = np.random.default_rng(seed)
    starts_max = max(n - block + 1, 1)
    k = int(np.ceil(n / block))
    out = np.empty((draws, len(arms)))
    for d in range(draws):
        idx = (rng.integers(0, starts_max, k)[:, None] + np.arange(block)).ravel()[:n]
        sample = x[idx]
        sd = sample.std(axis=0, ddof=1)
        out[d] = np.where(sd > 0, sample.mean(axis=0) / np.where(sd > 0, sd, 1.0) * np.sqrt(12), 0.0)
    return pd.DataFrame(out, columns=list(arms))


def band(values, level: float = BAND) -> tuple[float, float]:
    """The central `level` interval of a bootstrap column."""
    tail = (1.0 - level) / 2.0
    return float(np.quantile(values, tail)), float(np.quantile(values, 1.0 - tail))


def gap_band(draws: pd.DataFrame, a: str, b: str, level: float = BAND) -> dict:
    """The paired gap Sharpe(a) - Sharpe(b): its band, whether zero is in
    it, and the share of draws with a ahead."""
    gaps = draws[a] - draws[b]
    low, high = band(gaps, level)
    return {"low": low, "high": high, "zero_inside": bool(low <= 0.0 <= high),
            "share_a_ahead": float((gaps > 0).mean())}


def select_shipped_arm_banded(stats: dict, draws: pd.DataFrame, eligible: tuple, level: float = BAND) -> dict:
    """The rule, written before the run. Of the eligible arms the best
    Sharpe ships; when the band on the paired gap to the runner-up holds
    zero the gap is not a finding, and the better worst month ships
    instead. The band replaces the last rule's 0.02, which was a number
    with nothing behind it."""
    ranked = sorted(eligible, key=lambda a: stats[a]["sharpe"], reverse=True)
    first, second = ranked[0], ranked[1]
    gap = gap_band(draws, first, second, level)
    shipped = first
    if gap["zero_inside"] and stats[second]["worst"] > stats[first]["worst"]:
        shipped = second
    return {"shipped": shipped, "best_sharpe": first, "runner_up": second, "gap": gap,
            "decided_by": "worst month" if shipped == second else "Sharpe"}


def agreement_with_sticky_study(frame: pd.DataFrame, path: str = STICKY_OUT) -> dict:
    """The five repeated arms against what sticky_study.py saved, to five
    decimals, which is how that file rounds its months."""
    with open(path) as fh:
        saved = json.load(fh)
    months_saved = saved["months"]
    out = {}
    for arm, name in SAVED_AS.items():
        theirs = saved["monthly"].get(name) or saved["candidates"]["monthly"][name]
        theirs = pd.Series(theirs, index=months_saved)
        mine = pd.Series(np.round(frame[arm].to_numpy(), 5), index=[f"{d:%Y-%m}" for d in frame.index])
        both = pd.concat([mine.rename("new"), theirs.rename("old")], axis=1).dropna()
        out[arm] = {"months_compared": int(len(both)),
                    "max_abs_diff": float((both["new"] - both["old"]).abs().max())}
    return out


def verdicts(stats: dict, frame: pd.DataFrame, draws: pd.DataFrame, pick: dict, n_days: int) -> list[dict]:
    """Predictions 19 to 24, scored."""
    mar20 = frame.loc["2020-03"].iloc[0]
    sep08 = frame.loc["2008-09"].iloc[0]
    spike = frame[(frame["vix_max"] - frame["implied"]) > 0.10]
    spike_gap = (spike["theta-capped"] - spike["sticky-capped"]).abs().max()
    theta_share = frame["theta_days_out"].sum() / n_days
    five_below = int(frame["five_day_reads_below"].sum())
    five_below_vix = float(frame["below_vix_max"].max()) if five_below else np.nan
    own = band(draws["shipped"])
    to_plain = gap_band(draws, "shipped", "sticky-plain")
    to_sold = gap_band(draws, "shipped", "sold-at")
    s = stats
    return [
        {"claim": "the time boundary is the five-day rule, the shipped arm reproduces; eight-capped's std is between 0.635 and 0.644 with the worst month -2.698 within 0.01",
         "measured": f"time boundary is the last {int(frame['time_boundary_days'].iloc[0])} days in {int(frame['time_boundary_is_last_days'].sum())} of {len(frame)} months; "
                     f"eight-capped std {s['eight-capped']['std']:.3f}, worst {s['eight-capped']['worst']:+.3f}",
         "held": bool(frame["time_boundary_is_last_days"].all()
                      and s["shipped"]["std"] <= s["eight-capped"]["std"] <= s["capped"]["std"]
                      and abs(s["eight-capped"]["worst"] + 2.698) < 0.01)},
        {"claim": "the variance boundary takes out under 10% of hedge days, under five in the spike months; the five-day arm reads below theta on under ten days, all with VIX under 10; the eight-day arm on none",
         "measured": f"theta boundary {theta_share:.1%} of hedge days, {int(spike['theta_days_out'].sum())} in the {len(spike)} spike months; "
                     f"five-day arm reads below on {five_below} days (highest VIX among them {five_below_vix:.1f}), eight-day on {int(frame['eight_day_reads_below'].sum())}",
         "held": bool(theta_share < 0.10 and spike["theta_days_out"].sum() < 5 and five_below < 10
                      and (not five_below or five_below_vix < 10.0) and frame["eight_day_reads_below"].sum() == 0)},
        {"claim": "theta-capped is sticky-capped in every spike month within 0.01, March 2020 to the third decimal, std 0.631-0.633; theta-plain is sticky-strike's worst within 0.01, std 0.631-0.635, Sharpe 2.21-2.24",
         "measured": f"largest spike-month gap {spike_gap:.3f}; 2020-03 theta-capped {mar20['theta-capped']:+.3f}; std {s['theta-capped']['std']:.3f}; "
                     f"theta-plain worst {s['theta-plain']['worst']:+.3f}, std {s['theta-plain']['std']:.3f}, Sharpe {s['theta-plain']['sharpe']:.2f}",
         "held": bool(spike_gap < 0.01 and abs(mar20["theta-capped"] + 2.698) < 5e-4 and 0.631 <= s["theta-capped"]["std"] <= 0.633
                      and abs(s["theta-plain"]["worst"] + 3.247) < 0.01 and 0.631 <= s["theta-plain"]["std"] <= 0.635
                      and 2.21 <= s["theta-plain"]["sharpe"] <= 2.24)},
        {"claim": "the rising cap binds on under 10% of hedge days; its March 2020 and September 2008 are sticky-plain's within 0.01; std 0.645-0.650; it does not ship",
         "measured": f"binds on {frame['rising_cap_binds'].sum() / n_days:.1%} (fixed cap {frame['fixed_cap_binds'].sum() / n_days:.1%}); "
                     f"2020-03 {mar20['rising-cap']:+.3f} vs {mar20['sticky-plain']:+.3f}, 2008-09 {sep08['rising-cap']:+.3f} vs {sep08['sticky-plain']:+.3f}; "
                     f"std {s['rising-cap']['std']:.3f}; shipped {pick['shipped']}",
         "held": bool(frame["rising_cap_binds"].sum() / n_days < 0.10
                      and abs(mar20["rising-cap"] - mar20["sticky-plain"]) < 0.01
                      and abs(sep08["rising-cap"] - sep08["sticky-plain"]) < 0.01
                      and 0.645 <= s["rising-cap"]["std"] <= 0.650 and pick["shipped"] != "rising-cap")},
        {"claim": "the shipped arm's own 90% band is at least 0.6 wide; the gaps to sticky-plain and sold-at both hold zero; ahead of sticky-plain in 60-80% of draws and of sold-at in 70-90%",
         "measured": f"shipped Sharpe band {own[0]:.2f} to {own[1]:.2f}; gap to sticky-plain {to_plain['low']:+.3f} to {to_plain['high']:+.3f} "
                     f"(ahead in {to_plain['share_a_ahead']:.0%}), to sold-at {to_sold['low']:+.3f} to {to_sold['high']:+.3f} (ahead in {to_sold['share_a_ahead']:.0%})",
         "held": bool(own[1] - own[0] >= 0.6 and to_plain["zero_inside"] and to_sold["zero_inside"]
                      and 0.60 <= to_plain["share_a_ahead"] <= 0.80 and 0.70 <= to_sold["share_a_ahead"] <= 0.90)},
        {"claim": "theta-plain has the best eligible Sharpe, its gap to theta-capped holds zero, and theta-capped ships on the worst month at the shipped arm's numbers to the second decimal",
         "measured": f"best Sharpe {pick['best_sharpe']}, runner-up {pick['runner_up']}, gap band {pick['gap']['low']:+.3f} to {pick['gap']['high']:+.3f}, "
                     f"ships {pick['shipped']} by {pick['decided_by']}; theta-capped mean {s['theta-capped']['mean']:.3f} std {s['theta-capped']['std']:.3f} "
                     f"Sharpe {s['theta-capped']['sharpe']:.2f} worst {s['theta-capped']['worst']:+.3f}",
         "held": bool(pick["best_sharpe"] == "theta-plain" and pick["runner_up"] == "theta-capped" and pick["gap"]["zero_inside"]
                      and pick["shipped"] == "theta-capped"
                      and all(abs(round(s["theta-capped"][k], 2) - round(s["shipped"][k], 2)) < 1e-9 for k in ("mean", "std", "sharpe", "worst")))},
    ]


def main() -> None:
    data = load(end=TAPE_END, cache=DAILY_CACHE)
    frame = pd.DataFrame([trade_boundary_ways(w) for w in months(data)]).set_index("date")
    stats = {a: summarize(frame.rename(columns={a: "pnl"})) for a in ARMS}
    n_days = len(frame) * HEDGE_DAYS
    draws = block_bootstrap_sharpes(frame)
    bands = {a: band(draws[a]) for a in ARMS}
    gaps = {a: gap_band(draws, "shipped", a) for a in ARMS if a != "shipped"}
    # eligibility is measured: an arm that read the smile under the fitted
    # theta on any day of the tape is out, whatever its numbers
    reads_below = {"sold-at": 0, "capped": 0, "sticky-plain": int(frame["five_day_reads_below"].sum()),
                   "sticky-capped": int(frame["theta_days_out"].sum()), "shipped": int(frame["five_day_reads_below"].sum()),
                   "eight-capped": int(frame["eight_day_reads_below"].sum()), "theta-plain": 0, "theta-capped": 0,
                   "rising-cap": int(frame["five_day_reads_below"].sum())}
    eligible = tuple(a for a in ARMS if reads_below[a] == 0)
    pick = select_shipped_arm_banded(stats, draws, eligible)
    agree = agreement_with_sticky_study(frame)
    spike = frame[(frame["vix_max"] - frame["implied"]) > 0.10]
    calm = frame.drop(spike.index)

    print(f"Short one at-the-money SPY call a month, hedged daily under sticky strike: the plain boundary "
          f"in time and in variance, a cap that may rise, and a band on every gap.\n{len(frame)} trades, "
          f"{frame.index[0].date()} to {frame.index[-1].date()}, per $100 of underlying.\n")
    print(f"{'':<24} " + " ".join(f"{a:>13}" for a in ARMS))
    for key, label, fmt in (("win_rate", "months profitable", "{:>13.1%}"), ("mean", "average P&L", "{:>13.3f}"),
                            ("std", "std dev of P&L", "{:>13.3f}"), ("sharpe", "annualized Sharpe", "{:>13.2f}"),
                            ("worst", "worst month", "{:>13.3f}")):
        print(f"{label:<24} " + " ".join(fmt.format(stats[a][key]) for a in ARMS))
    print(f"{'  Sharpe 90% band, low':<24} " + " ".join(f"{bands[a][0]:>13.2f}" for a in ARMS))
    print(f"{'  Sharpe 90% band, high':<24} " + " ".join(f"{bands[a][1]:>13.2f}" for a in ARMS))
    print(f"{'reads below fitted theta':<24} " + " ".join(f"{reads_below[a]:>13d}" for a in ARMS))
    for label in SPIKE_MONTHS:
        r = frame.loc[label].iloc[0]
        print(f"{label + ' VIX ' + format(r['vix_max'] * 100, '.0f'):<24} " + " ".join(f"{r[a]:>13.3f}" for a in ARMS))
    print(f"{f'{len(spike)} spike months':<24} " + " ".join(f"{spike[a].mean():>13.3f}" for a in ARMS))
    print(f"{'  ... beat sold-at':<24} " + " ".join(f"{int((spike[a] > spike['sold-at']).sum()):>13d}" for a in ARMS))
    print(f"{f'{len(calm)} calm months':<24} " + " ".join(f"{calm[a].mean():>13.3f}" for a in ARMS))

    print(f"\nThe time boundary at {SURFACE_SHORTEST_T * 365:.0f}/365 years is the last "
          f"{int(frame['time_boundary_days'].iloc[0])} hedge days in {int(frame['time_boundary_is_last_days'].sum())} of "
          f"{len(frame)} months (6/252 = {6 / 252:.4f}, 8/365 = {SURFACE_SHORTEST_T:.4f}, 5/252 = {5 / 252:.4f}).")
    print(f"The variance boundary at theta {SURFACE_SHORTEST_THETA} takes out {frame['theta_days_out'].sum() / n_days:.1%} of hedge "
          f"days ({frame['theta_days_out'].mean():.2f} a month; {int((frame['theta_days_out'] == 0).sum())} months none, "
          f"most {int(frame['theta_days_out'].max())}), {int(spike['theta_days_out'].sum())} across the {len(spike)} spike months.")
    below = frame[frame["five_day_reads_below"] > 0]
    print(f"The five-day arm reads the smile below the fitted theta on {int(frame['five_day_reads_below'].sum())} days in "
          f"{len(below)} months" + (f" ({', '.join(f'{d:%Y-%m}' for d in below.index)}; the level there up to "
          f"{below['below_level_max'].max():.1f} with VIX up to {below['below_vix_max'].max():.1f})" if len(below) else "")
          + f"; the eight-day arm on {int(frame['eight_day_reads_below'].sum())}. A count of last days reads nothing below "
          f"from {int(frame['clean_boundary_days'].max())} up.")
    print(f"The fixed cap bound on {frame['fixed_cap_binds'].sum() / n_days:.1%} of hedge days, the rising cap on "
          f"{frame['rising_cap_binds'].sum() / n_days:.1%} (in {int((frame['rising_cap_binds'] == 0).sum())} months never).")
    print("\nPaired gaps, shipped minus each arm, 90% bands:")
    for a, g in gaps.items():
        print(f"  {a:<14} {stats['shipped']['sharpe'] - stats[a]['sharpe']:+.3f}  [{g['low']:+.3f}, {g['high']:+.3f}]  "
              f"ahead in {g['share_a_ahead']:.0%}" + ("" if g["zero_inside"] else "  (zero outside)"))
    print(f"\nEligible: {', '.join(eligible)}. Best Sharpe {pick['best_sharpe']}, runner-up {pick['runner_up']}, gap band "
          f"[{pick['gap']['low']:+.3f}, {pick['gap']['high']:+.3f}]; ships {pick['shipped']} by {pick['decided_by']}.")
    print("Tape check against sticky_study.json: " + "; ".join(
        f"{a} {v['months_compared']} months, max abs diff {v['max_abs_diff']:.1e}" for a, v in agree.items()))

    scored = verdicts(stats, frame, draws, pick, n_days)
    print("\nPredictions, scored:")
    for v in scored:
        print(f"  [{'held' if v['held'] else 'FAILED'}] {v['claim']}\n         measured: {v['measured']}")

    with open(OUT, "w") as fh:
        json.dump({"n": int(len(frame)), "from": str(frame.index[0].date()), "to": str(frame.index[-1].date()),
                   "tape_end": TAPE_END, "surface_shortest_t": SURFACE_SHORTEST_T,
                   "surface_shortest_theta": SURFACE_SHORTEST_THETA, "eight_hedge_days": EIGHT_HEDGE_DAYS,
                   "arms": {a: {k: float(v) for k, v in stats[a].items()} for a in ARMS},
                   "sharpe_band": {a: {"low": b[0], "high": b[1]} for a, b in bands.items()},
                   "gap_to_shipped": gaps,
                   "bootstrap": {"draws": BOOTSTRAP_DRAWS, "block": BOOTSTRAP_BLOCK, "seed": BOOTSTRAP_SEED, "level": BAND},
                   "time_boundary": {"days": int(frame["time_boundary_days"].iloc[0]),
                                     "is_last_days_every_month": bool(frame["time_boundary_is_last_days"].all())},
                   "variance_boundary": {"share_of_days": float(frame["theta_days_out"].sum() / n_days),
                                         "days_a_month": float(frame["theta_days_out"].mean()),
                                         "months_none": int((frame["theta_days_out"] == 0).sum()),
                                         "most_in_a_month": int(frame["theta_days_out"].max()),
                                         "spike_month_days": int(spike["theta_days_out"].sum())},
                   "reads_below_theta": reads_below,
                   "reads_below_months": {f"{d:%Y-%m}": {"days": int(r["five_day_reads_below"]), "level_max": float(r["below_level_max"]),
                                                          "vix_max": float(r["below_vix_max"])} for d, r in below.iterrows()},
                   "smallest_clean_boundary_days": int(frame["clean_boundary_days"].max()),
                   "gap_to_shipped_95": {a: gap_band(draws, "shipped", a, 0.95) for a in ARMS if a != "shipped"},
                   "cap_binds": {"fixed": float(frame["fixed_cap_binds"].sum() / n_days),
                                 "rising": float(frame["rising_cap_binds"].sum() / n_days),
                                 "rising_months_never": int((frame["rising_cap_binds"] == 0).sum())},
                   "spike_months": {"n": int(len(spike)), "mean": {a: float(spike[a].mean()) for a in ARMS},
                                    "beat_sold_at": {a: int((spike[a] > spike["sold-at"]).sum()) for a in ARMS},
                                    "months": {f"{d:%Y-%m}": {a: float(r[a]) for a in ARMS} | {"vix_max": float(r["vix_max"] * 100.0)}
                                               for d, r in spike.iterrows()}},
                   "calm_months": {"n": int(len(calm)), "mean": {a: float(calm[a].mean()) for a in ARMS}},
                   "eligible": list(eligible), "selection": pick,
                   "tape_agreement": agree, "verdicts": scored,
                   "monthly": {a: [round(float(x), 5) for x in frame[a]] for a in ARMS},
                   "months": [f"{d:%Y-%m}" for d in frame.index]},
                  fh, indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
