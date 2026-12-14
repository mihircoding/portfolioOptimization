"""Charge a vol spread on every re-mark of the hedge vol, and re-run the band at longer blocks.

Usage:  python -m sleeves.volcarry.spread_cost_study    (reads results/spy_vix_daily.csv)

boundary_study.py closed on two things it had not run. No arm in the sleeve
has paid anything for re-marking its hedge vol: the sale pays a half-spread
of 0.10 vol points once (proportional to VIX, OPTION_SPREAD_VIX_ANCHOR), the
shares pay nothing, and the sticky arms take their delta from a vol that
changes every day without the change costing a cent. And the band on the
gap to the sold-at arm, the first number in this sleeve that says the sticky
arms beat the hedge a textbook would run, was built on three-month blocks
and should be re-run at six and twelve before it is quoted.

The cost. On every hedge day where the vol in the delta differs from the
day before's, the arm is charged a half-spread in vol points, the sale's
own convention (`half_spread_vol_pts()`: the spread at that day's VIX,
scaled by VIX over the anchor, so a re-mark at VIX 80 costs 4.6 times one at
17.5), converted to money through the option's vega at that day's spot,
time left and hedge vol. It is a penalty and not a trade: a desk that
re-marks its delta has not crossed a market, but it has taken its hedge
from a quote it did not trade, and this is the price of asking that the
quote be a traded one. The sold-at arm never re-marks and never pays it,
so the table is the spread at which each sticky arm's edge over the
textbook hedge is gone. The charge is linear in the spread, so each
arm-month has one number, `unit_cost`, the charge at one vol point, and
the P&L at any spread is the zero-cost P&L less the spread times it.
`SPREADS` is the grid; the breakeven against the sold-at arm is solved
exactly, on the mean (closed form) and on the Sharpe (a root).

The arms are the five that matter to the question: sold-at, capped (the
re-mark the plain days are), sticky-plain, the five-day arm boundary_study
calls `shipped` (the name is kept so the file checks against that JSON),
and eight-capped, the arm the last section shipped over it. At a spread
of zero every column is boundary_study.json's to the fifth decimal.

The blocks. `block_bootstrap_sharpes()` again, 2,000 draws, seed 0, the
same months to every arm, at blocks of 3, 6 and 12 months, on the gap of
the shipped arm to sold-at and to sticky-plain, and on the gap of
eight-capped to sold-at, at every spread on the grid.

Predictions, written before the run:

  25. The sold-at arm re-marks on no day. sticky-plain re-marks on every
      hedge day after the first, 20 of 20 in every month. The cap takes
      re-marks out, because on two consecutive days it binds the vol is the
      sold-at vol both days: the shipped arm and eight-capped re-mark on
      60 to 75% of hedge days, the capped arm on 55 to 70%.
  26. The charge at one vol point of half-spread is between 0.7 and 1.2 per
      month for sticky-plain on average (vega of an at-the-money call per
      $100 is 0.4 sqrt(tau), about 0.08 a point averaged over a month,
      times 20 re-marks, times VIX over the anchor), and between 0.5 and
      0.9 for the shipped arm. At 0.25 vol points the shipped arm's mean is
      under 0.25 and at 0.50 it is under zero.
  27. The whole edge over the sold-at hedge is a hundredth of a vol point.
      The spread at which the shipped arm's mean falls to the sold-at arm's
      is under 0.02 vol points, the Sharpe breakeven under 0.03, and
      eight-capped's two breakevens are within 0.01 of the shipped arm's.
      The sale's own 0.10 half-spread, charged on every re-mark, puts every
      sticky arm under the sold-at arm by more than 0.10 of Sharpe.
  28. The worst month does not move with the spread the way the mean does:
      in March 2020 the shipped arm re-marks on fewer than five of 20 days
      (the cap held the level at the sold-at vol), so at 1.0 vol point its
      March 2020 is worse by under 0.5 and is still its worst month, while
      sticky-plain re-marks on all 20 at VIX 40 to 80 and its March 2020
      is worse by more than 1.5.
  29. The band on the gap to sold-at widens with the block, because the
      months the two arms differ in are the late-crash months and those
      come in runs: at twelve-month blocks zero is inside the 90% band and
      the shipped arm is ahead in 85 to 95% of draws, against 97% at three.
      The gap to sticky-plain stays a coin at every block, ahead in 55 to
      70% of draws.
  30. At 0.05 vol points of re-mark spread the sold-at arm has the best
      Sharpe of the five and the band on the shipped arm's gap to it holds
      zero; at 0.25 the band is entirely below zero, with the sold-at arm
      ahead in over 95% of draws, at every block.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from sleeves.volcarry.black_scholes import vega
from sleeves.volcarry.boundary_study import (BAND, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, EIGHT_HEDGE_DAYS,
                                             OUT as BOUNDARY_OUT, SPIKE_MONTHS, band, block_bootstrap_sharpes,
                                             gap_band)
from sleeves.volcarry.hedging import delta_hedge
from sleeves.volcarry.hedging_study import (DAILY_CACHE, HEDGE_DAYS, OPTION_SPREAD_VIX_ANCHOR,
                                            OPTION_SPREAD_VOL_PTS, RATE, T_YEARS,
                                            half_spread_vol_pts, load, months, summarize)
from sleeves.volcarry.sticky_study import (PLAIN_LAST_DAYS, TAPE_END, sticky_hedge_vols,
                                           sticky_strike_level)

OUT = "results/spread_cost_study.json"
ARMS = ("sold-at", "capped", "sticky-plain", "shipped", "eight-capped")
# half-spread per re-mark, in vol points at the anchor; 0.10 is what the sale pays once
SPREADS = (0.0, 0.02, 0.05, 0.10, 0.25, 0.50, 1.00)
BLOCKS = (3, 6, 12)
GAPS = (("shipped", "sold-at"), ("shipped", "sticky-plain"), ("eight-capped", "sold-at"))
# a vol that moved by less than this is the same mark; the pinned level
# changes by far more than it on every day the index moves
REMARK_TOL = 1e-9


def remark_days(hedge_vols, tol: float = REMARK_TOL) -> np.ndarray:
    """Which hedge days re-mark: the vol in the delta differs from the day
    before's. The first day never does; every arm hedges it at the vol the
    call was sold at."""
    vols = np.asarray(hedge_vols, dtype=float)
    out = np.zeros(len(vols), dtype=bool)
    out[1:] = np.abs(np.diff(vols)) > tol
    return out


def remark_charge_pts(vix_pts, spread_vol_pts: float, vix_anchor: float | None) -> np.ndarray:
    """The half-spread to charge on each day, in vol points: the sale's
    `half_spread_vol_pts()` day by day, so a re-mark at VIX 80 costs what a
    sale at VIX 80 would."""
    vix_pts = np.asarray(vix_pts, dtype=float)
    if vix_anchor is None:
        return np.full(vix_pts.shape, float(spread_vol_pts))
    return spread_vol_pts * vix_pts / vix_anchor


def remark_cost(path, strike: float, time_left, hedge_vols, vix_pts, spread_vol_pts: float = 1.0,
                vix_anchor: float | None = OPTION_SPREAD_VIX_ANCHOR, rate: float = RATE,
                tol: float = REMARK_TOL) -> tuple[float, int]:
    """The cost of a month's re-marks per option, and how many there were.
    Each re-mark day pays the day's half-spread times the option's vega
    there, at that day's spot, time left and hedge vol. Linear in the
    spread: at 1.0 it is the unit cost, and any other spread is a multiple."""
    path = np.asarray(path, dtype=float)
    n_steps = len(hedge_vols)
    which = remark_days(hedge_vols, tol)
    if not which.any():
        return 0.0, 0
    v = vega(path[:n_steps][which], strike, np.asarray(time_left)[which], rate, np.asarray(hedge_vols)[which])
    charge = remark_charge_pts(np.asarray(vix_pts)[which], spread_vol_pts, vix_anchor)
    return float(np.sum(v * charge)), int(which.sum())


def trade_with_remark_cost(window: pd.DataFrame, option_type: str = "call",
                           option_spread_vol_pts: float = OPTION_SPREAD_VOL_PTS,
                           option_spread_vix_anchor: float | None = OPTION_SPREAD_VIX_ANCHOR,
                           plain_last_days: int = PLAIN_LAST_DAYS, eight: int = EIGHT_HEDGE_DAYS,
                           remark_vix_anchor: float | None = OPTION_SPREAD_VIX_ANCHOR) -> dict:
    """One month under the five arms: boundary_study.py's arithmetic for
    the P&L at no re-mark cost, and for each arm the number of days it
    re-marked and the unit cost of those re-marks (the charge at one vol
    point of half-spread, per $100 of underlying). The P&L at a spread s is
    the zero-cost P&L less s times the unit cost."""
    path = window["spy"].to_numpy(dtype=float)
    vix_pts = window["vix"].to_numpy(dtype=float)
    vix = vix_pts / 100.0
    sigma = float(vix[0])
    strike = path[0]
    charged = half_spread_vol_pts(float(vix_pts[0]), option_spread_vol_pts, option_spread_vix_anchor)
    sold_at = max(sigma - charged / 100.0, 1e-6)
    scale = 100.0 / path[0]
    n_steps = len(path) - 1
    v = vix[:n_steps]
    time_left = T_YEARS - np.arange(n_steps) * T_YEARS / n_steps
    pinned = sticky_strike_level(path[:n_steps], strike, time_left, v)
    vols = {"sold-at": np.full(n_steps, sigma), "capped": np.minimum(v, sigma),
            "sticky-plain": sticky_hedge_vols(pinned, v, sigma, plain_last_days),
            "shipped": sticky_hedge_vols(pinned, v, sigma, plain_last_days, cap=True),
            "eight-capped": sticky_hedge_vols(pinned, v, sigma, eight, cap=True)}
    row = {"date": window.index[0], "implied": sigma, "vix_max": float(v.max())}
    for arm, h in vols.items():
        # the scalar keeps the sold-at arm byte-for-byte the old path
        hedge = sigma if arm == "sold-at" else h
        row[arm] = delta_hedge(path, strike, T_YEARS, RATE, sold_at, option_type=option_type,
                               sigma_hedge=hedge)["pnl"] * scale
        cost, n = remark_cost(path, strike, time_left, h, vix_pts[:n_steps], 1.0, remark_vix_anchor)
        row[f"{arm}_unit_cost"] = cost * scale
        row[f"{arm}_remarks"] = n
    return row


def pnl_at_spread(frame: pd.DataFrame, spread_vol_pts: float, arms: tuple = ARMS) -> pd.DataFrame:
    """Every arm's monthly P&L with the re-mark half-spread charged."""
    return pd.DataFrame({a: frame[a] - spread_vol_pts * frame[f"{a}_unit_cost"] for a in arms}, index=frame.index)


def sharpe(pnl) -> float:
    pnl = np.asarray(pnl, dtype=float)
    return float(pnl.mean() / pnl.std(ddof=1) * np.sqrt(12))


def breakeven_spreads(frame: pd.DataFrame, arm: str, against: str = "sold-at") -> dict:
    """The half-spread at which `arm` falls to `against` on the mean (closed
    form: the gap in mean over the gap in unit cost) and on the Sharpe (a
    root of the difference, which is monotone in the spread because the
    charge only ever lowers the arm's months). NaN when the arm is behind
    already or never falls behind by 10 vol points."""
    from scipy.optimize import brentq
    cost_gap = float((frame[f"{arm}_unit_cost"] - frame[f"{against}_unit_cost"]).mean())
    mean_gap = float((frame[arm] - frame[against]).mean())
    on_mean = mean_gap / cost_gap if cost_gap > 0 else np.nan

    def gap(s):
        at = pnl_at_spread(frame, s, (arm, against))
        return sharpe(at[arm]) - sharpe(at[against])

    on_sharpe = brentq(gap, 0.0, 10.0) if gap(0.0) > 0 > gap(10.0) else np.nan
    return {"on_mean": float(on_mean), "on_sharpe": float(on_sharpe), "mean_gap": mean_gap, "unit_cost_gap": cost_gap}


def agreement_with_boundary_study(frame: pd.DataFrame, path: str = BOUNDARY_OUT) -> dict:
    """The five arms at no re-mark cost against what boundary_study.py
    saved, to five decimals, which is how that file rounds its months."""
    with open(path) as fh:
        saved = json.load(fh)
    out = {}
    for arm in ARMS:
        theirs = pd.Series(saved["monthly"][arm], index=saved["months"])
        mine = pd.Series(np.round(frame[arm].to_numpy(), 5), index=[f"{d:%Y-%m}" for d in frame.index])
        both = pd.concat([mine.rename("new"), theirs.rename("old")], axis=1).dropna()
        out[arm] = {"months_compared": int(len(both)), "max_abs_diff": float((both["new"] - both["old"]).abs().max())}
    return out


def verdicts(stats: dict, frame: pd.DataFrame, shares: dict, breakeven: dict, gaps: dict, n_days: int) -> list[dict]:
    """Predictions 25 to 30, scored. `stats[s][arm]` is the summary at
    spread s, `shares[arm]` the share of hedge days re-marked, `gaps[s][b]`
    the gap bands at spread s and block b."""
    mar20 = frame.loc["2020-03"].iloc[0]
    at = {s: pnl_at_spread(frame, s) for s in (0.0, 1.0)}
    mar_move = {a: float(at[1.0].loc["2020-03", a].iloc[0] - at[0.0].loc["2020-03", a].iloc[0]) for a in ARMS}
    unit = {a: float(frame[f"{a}_unit_cost"].mean()) for a in ARMS}
    be = breakeven
    worst_at_1 = {a: str(at[1.0][a].idxmin().strftime("%Y-%m")) for a in ARMS}
    sold_best_05 = max(ARMS, key=lambda a: stats[0.05][a]["sharpe"]) == "sold-at"
    g05 = gaps[0.05][3][("shipped", "sold-at")]
    g25 = {b: gaps[0.25][b][("shipped", "sold-at")] for b in BLOCKS}
    g12 = gaps[0.0][12][("shipped", "sold-at")]
    plain = {b: gaps[0.0][b][("shipped", "sticky-plain")]["share_a_ahead"] for b in BLOCKS}
    return [
        {"claim": "sold-at never re-marks; sticky-plain re-marks on 20 of 20 every month; shipped and eight-capped on 60-75% of days, capped on 55-70%",
         "measured": "; ".join(f"{a} {shares[a]:.1%}" for a in ARMS)
                     + f"; sticky-plain months at 20 of 20: {int((frame['sticky-plain_remarks'] == HEDGE_DAYS - 1).sum())} of {len(frame)}",
         "held": bool(shares["sold-at"] == 0.0 and (frame["sticky-plain_remarks"] == HEDGE_DAYS - 1).all()
                      and 0.60 <= shares["shipped"] <= 0.75 and 0.60 <= shares["eight-capped"] <= 0.75
                      and 0.55 <= shares["capped"] <= 0.70)},
        {"claim": "unit cost 0.7-1.2 a month for sticky-plain and 0.5-0.9 for shipped; shipped mean under 0.25 at 0.25 vol points and under zero at 0.50",
         "measured": f"unit cost sticky-plain {unit['sticky-plain']:.3f}, shipped {unit['shipped']:.3f}; shipped mean at 0.25 "
                     f"{stats[0.25]['shipped']['mean']:+.3f}, at 0.50 {stats[0.50]['shipped']['mean']:+.3f}",
         "held": bool(0.7 <= unit["sticky-plain"] <= 1.2 and 0.5 <= unit["shipped"] <= 0.9
                      and stats[0.25]["shipped"]["mean"] < 0.25 and stats[0.50]["shipped"]["mean"] < 0.0)},
        {"claim": "shipped's breakeven to sold-at is under 0.02 on the mean and under 0.03 on the Sharpe; eight-capped's within 0.01 of them; at 0.10 every sticky arm is over 0.10 of Sharpe under sold-at",
         "measured": f"shipped breakeven mean {be['shipped']['on_mean']:.4f}, Sharpe {be['shipped']['on_sharpe']:.4f}; eight-capped "
                     f"{be['eight-capped']['on_mean']:.4f} / {be['eight-capped']['on_sharpe']:.4f}; Sharpe gaps at 0.10: "
                     + ", ".join(f"{a} {stats[0.10][a]['sharpe'] - stats[0.10]['sold-at']['sharpe']:+.3f}" for a in ARMS if a != "sold-at"),
         "held": bool(be["shipped"]["on_mean"] < 0.02 and be["shipped"]["on_sharpe"] < 0.03
                      and abs(be["eight-capped"]["on_mean"] - be["shipped"]["on_mean"]) < 0.01
                      and abs(be["eight-capped"]["on_sharpe"] - be["shipped"]["on_sharpe"]) < 0.01
                      and all(stats[0.10]["sold-at"]["sharpe"] - stats[0.10][a]["sharpe"] > 0.10
                              for a in ("sticky-plain", "shipped", "eight-capped")))},
        {"claim": "in March 2020 shipped re-marks on under 5 of 20 days, moves by under 0.5 at 1.0 vol point and stays its worst month; sticky-plain re-marks on all 20 and moves by more than 1.5",
         "measured": f"2020-03 re-marks shipped {int(mar20['shipped_remarks'])}, sticky-plain {int(mar20['sticky-plain_remarks'])}; "
                     f"move at 1.0: shipped {mar_move['shipped']:+.3f} (worst month then {worst_at_1['shipped']}), sticky-plain {mar_move['sticky-plain']:+.3f}",
         "held": bool(mar20["shipped_remarks"] < 5 and abs(mar_move["shipped"]) < 0.5 and worst_at_1["shipped"] == "2020-03"
                      and mar20["sticky-plain_remarks"] == HEDGE_DAYS - 1 and mar_move["sticky-plain"] < -1.5)},
        {"claim": "at twelve-month blocks zero is inside the band on the gap to sold-at and shipped is ahead in 85-95% of draws; the gap to sticky-plain is ahead in 55-70% at every block",
         "measured": f"gap to sold-at at block 12: {g12['low']:+.3f} to {g12['high']:+.3f}, ahead in {g12['share_a_ahead']:.1%}; "
                     f"gap to sticky-plain ahead in " + ", ".join(f"{plain[b]:.0%} at {b}" for b in BLOCKS),
         "held": bool(g12["zero_inside"] and 0.85 <= g12["share_a_ahead"] <= 0.95
                      and all(0.55 <= plain[b] <= 0.70 for b in BLOCKS))},
        {"claim": "at 0.05 sold-at has the best Sharpe and the band on shipped's gap to it holds zero; at 0.25 the band is below zero at every block with sold-at ahead in over 95%",
         "measured": f"best Sharpe at 0.05: {max(ARMS, key=lambda a: stats[0.05][a]['sharpe'])}; gap at 0.05 {g05['low']:+.3f} to {g05['high']:+.3f}; "
                     f"at 0.25: " + ", ".join(f"block {b} {g['low']:+.3f} to {g['high']:+.3f} (shipped ahead {g['share_a_ahead']:.1%})" for b, g in g25.items()),
         "held": bool(sold_best_05 and g05["zero_inside"]
                      and all(g["high"] < 0.0 and g["share_a_ahead"] < 0.05 for g in g25.values()))},
    ]


def main() -> None:
    data = load(end=TAPE_END, cache=DAILY_CACHE)
    frame = pd.DataFrame([trade_with_remark_cost(w) for w in months(data)]).set_index("date")
    n_days = len(frame) * HEDGE_DAYS
    shares = {a: float(frame[f"{a}_remarks"].sum() / n_days) for a in ARMS}
    at = {s: pnl_at_spread(frame, s) for s in SPREADS}
    stats = {s: {a: summarize(at[s].rename(columns={a: "pnl"})) for a in ARMS} for s in SPREADS}
    draws = {s: {b: block_bootstrap_sharpes(at[s], ARMS, BOOTSTRAP_DRAWS, b, BOOTSTRAP_SEED) for b in BLOCKS} for s in SPREADS}
    gaps = {s: {b: {pair: gap_band(draws[s][b], *pair) for pair in GAPS} for b in BLOCKS} for s in SPREADS}
    bands = {s: {b: {a: dict(zip(("low", "high"), band(draws[s][b][a]))) for a in ARMS} for b in BLOCKS} for s in SPREADS}
    # the last section had zero on the edge of the 95% band at block 3 (-0.0004)
    gaps95 = {b: gap_band(draws[0.0][b], "shipped", "sold-at", 0.95) for b in BLOCKS}
    breakeven = {a: breakeven_spreads(frame, a) for a in ARMS if a != "sold-at"}
    agree = agreement_with_boundary_study(frame)
    spike = frame[(frame["vix_max"] - frame["implied"]) > 0.10]

    print(f"Short one at-the-money SPY call a month, hedged daily: a half-spread in vol points charged on every "
          f"re-mark of the hedge vol, through vega at that day's mark.\n{len(frame)} trades, {frame.index[0].date()} "
          f"to {frame.index[-1].date()}, per $100 of underlying. Spread scaled by VIX / {OPTION_SPREAD_VIX_ANCHOR}, "
          f"the sale's convention.\n")
    print(f"{'':<26} " + " ".join(f"{a:>13}" for a in ARMS))
    print(f"{'re-marks, share of days':<26} " + " ".join(f"{shares[a]:>13.1%}" for a in ARMS))
    print(f"{'re-marks a month':<26} " + " ".join(f"{frame[f'{a}_remarks'].mean():>13.1f}" for a in ARMS))
    print(f"{'unit cost (1 vol pt), mean':<26} " + " ".join(f"{frame[f'{a}_unit_cost'].mean():>13.3f}" for a in ARMS))
    print(f"{'unit cost, 2020-03':<26} " + " ".join(f"{frame.loc['2020-03'].iloc[0][f'{a}_unit_cost']:>13.3f}" for a in ARMS))
    print(f"{'re-marks, 2020-03':<26} " + " ".join(f"{int(frame.loc['2020-03'].iloc[0][f'{a}_remarks']):>13d}" for a in ARMS))
    for s in SPREADS:
        print(f"\nhalf-spread {s:.2f} vol points per re-mark")
        for key, label, fmt in (("mean", "  average P&L", "{:>13.3f}"), ("std", "  std dev of P&L", "{:>13.3f}"),
                                ("sharpe", "  annualized Sharpe", "{:>13.2f}"), ("worst", "  worst month", "{:>13.3f}"),
                                ("win_rate", "  months profitable", "{:>13.1%}")):
            print(f"{label:<26} " + " ".join(fmt.format(stats[s][a][key]) for a in ARMS))
        print(f"{'  2020-03':<26} " + " ".join(f"{at[s].loc['2020-03', a].iloc[0]:>13.3f}" for a in ARMS))
        g = gaps[s][3]
        print(f"  gap to sold-at, block 3: shipped {stats[s]['shipped']['sharpe'] - stats[s]['sold-at']['sharpe']:+.3f} "
              f"[{g[('shipped', 'sold-at')]['low']:+.3f}, {g[('shipped', 'sold-at')]['high']:+.3f}] ahead in "
              f"{g[('shipped', 'sold-at')]['share_a_ahead']:.0%}; eight-capped "
              f"{stats[s]['eight-capped']['sharpe'] - stats[s]['sold-at']['sharpe']:+.3f} "
              f"[{g[('eight-capped', 'sold-at')]['low']:+.3f}, {g[('eight-capped', 'sold-at')]['high']:+.3f}] ahead in "
              f"{g[('eight-capped', 'sold-at')]['share_a_ahead']:.0%}")
    print("\nBreakeven half-spread against sold-at (vol points):")
    for a, b in breakeven.items():
        print(f"  {a:<14} on the mean {b['on_mean']:.4f}   on the Sharpe {b['on_sharpe']:.4f}   "
              f"(mean gap {b['mean_gap']:+.4f}, unit cost gap {b['unit_cost_gap']:.3f})")
    print("\nPaired gaps at no re-mark cost, by block (2,000 draws, seed 0):")
    for pair in GAPS:
        print(f"  {pair[0]} minus {pair[1]}: observed {stats[0.0][pair[0]]['sharpe'] - stats[0.0][pair[1]]['sharpe']:+.3f}")
        for b in BLOCKS:
            g = gaps[0.0][b][pair]
            print(f"    block {b:>2}  [{g['low']:+.3f}, {g['high']:+.3f}]  width {g['high'] - g['low']:.3f}  "
                  f"ahead in {g['share_a_ahead']:.1%}" + ("" if g["zero_inside"] else "  (zero outside)"))
    print("  shipped minus sold-at at 95%: " + ", ".join(
        f"block {b} [{g['low']:+.4f}, {g['high']:+.4f}]" for b, g in gaps95.items()))
    print("Shipped arm's own Sharpe band by block: " + ", ".join(
        f"{b}: {bands[0.0][b]['shipped']['low']:.2f} to {bands[0.0][b]['shipped']['high']:.2f}" for b in BLOCKS))
    print("Tape check against boundary_study.json: " + "; ".join(
        f"{a} {v['months_compared']} months, max abs diff {v['max_abs_diff']:.1e}" for a, v in agree.items()))

    scored = verdicts(stats, frame, shares, breakeven, gaps, n_days)
    print("\nPredictions, scored:")
    for v in scored:
        print(f"  [{'held' if v['held'] else 'FAILED'}] {v['claim']}\n         measured: {v['measured']}")

    key = lambda s: f"{s:.2f}"  # noqa: E731
    with open(OUT, "w") as fh:
        json.dump({"n": int(len(frame)), "from": str(frame.index[0].date()), "to": str(frame.index[-1].date()),
                   "tape_end": TAPE_END, "spreads": list(SPREADS), "blocks": list(BLOCKS),
                   "remark_vix_anchor": OPTION_SPREAD_VIX_ANCHOR, "remark_tol": REMARK_TOL,
                   "remarks": {a: {"share_of_days": shares[a], "a_month": float(frame[f"{a}_remarks"].mean()),
                                   "months_all_twenty": int((frame[f"{a}_remarks"] == HEDGE_DAYS - 1).sum()),
                                   "months_none": int((frame[f"{a}_remarks"] == 0).sum()),
                                   "march_2020": int(frame.loc["2020-03"].iloc[0][f"{a}_remarks"])} for a in ARMS},
                   "unit_cost": {a: {"mean": float(frame[f"{a}_unit_cost"].mean()),
                                     "median": float(frame[f"{a}_unit_cost"].median()),
                                     "max": float(frame[f"{a}_unit_cost"].max()),
                                     "march_2020": float(frame.loc["2020-03"].iloc[0][f"{a}_unit_cost"]),
                                     "spike_months": float(spike[f"{a}_unit_cost"].mean())} for a in ARMS},
                   "arms": {key(s): {a: {k: float(v) for k, v in stats[s][a].items()} for a in ARMS} for s in SPREADS},
                   "march_2020": {key(s): {a: float(at[s].loc["2020-03", a].iloc[0]) for a in ARMS} for s in SPREADS},
                   "spike_months": {key(s): {"n": int(len(spike)), "mean": {a: float(at[s].loc[spike.index, a].mean()) for a in ARMS},
                                             "beat_sold_at": {a: int((at[s].loc[spike.index, a] > at[s].loc[spike.index, "sold-at"]).sum()) for a in ARMS},
                                             "months": {f"{d:%Y-%m}": {a: float(at[s].loc[d, a]) for a in ARMS} for d in spike.index
                                                        if f"{d:%Y-%m}" in SPIKE_MONTHS}}
                                    for s in SPREADS},
                   "sharpe_band": {key(s): {str(b): bands[s][b] for b in BLOCKS} for s in SPREADS},
                   "gaps": {key(s): {str(b): {f"{p[0]} minus {p[1]}": gaps[s][b][p] for p in GAPS} for b in BLOCKS} for s in SPREADS},
                   "gap_to_sold_at_95": {str(b): g for b, g in gaps95.items()},
                   "breakeven": breakeven,
                   "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "level": BAND},
                   "tape_agreement": agree, "verdicts": scored,
                   "monthly_unit_cost": {a: [round(float(x), 5) for x in frame[f"{a}_unit_cost"]] for a in ARMS},
                   "monthly_remarks": {a: [int(x) for x in frame[f"{a}_remarks"]] for a in ARMS},
                   "monthly": {a: [round(float(x), 5) for x in frame[a]] for a in ARMS},
                   "months": [f"{d:%Y-%m}" for d in frame.index]},
                  fh, indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
