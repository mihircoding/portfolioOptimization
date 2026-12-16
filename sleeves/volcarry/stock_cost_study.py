"""Charge the stock a re-mark trades, run the held arm on the plain vols, and put the band at a block of two.

Usage:  python -m sleeves.volcarry.stock_cost_study    (reads results/spy_vix_daily.csv)

Two sections have charged the sticky arms a vol-point spread for
re-marking their hedge vol, a penalty with the sale's scale and no market
behind it, and both closed on the cost that is real and has been "next"
since the first of them: the stock a desk trades on the new delta. The
re-mark moves the delta by what implied_delta_moves() measures, the desk
trades that many shares at that day's spot, and the shares pay the 1 and
5 bps the first study charged every share of the ordinary hedge. No
sticky arm has paid it; the sold-at arm has, since hedging_study.py.

The stock cost. delta_hedge() charges cost_bps on every share it trades,
the first hedge and the liquidation included, and with the rate at zero
the P&L is exactly linear in it: each arm-month is the zero-cost P&L less
the bps times the dollar turnover per $100 of underlying
(`stock_unit_cost()`), so the arms at 1 and 5 bps and the breakeven in
bps (`breakeven_bps()`) come from one number a month, the way the
vol-point charge did. The part of that turnover the re-mark is
responsible for is the implied delta move times spot
(`remark_stock_unit_cost()`), which is what the brief of the last two
sections called the real cost of a re-mark, and it sits in one table
with the vol-point charge at the breakevens those sections found, so the
two can be read in each other's units: how many bps on the stock a
hundredth of a vol point on the mark is worth.

The held arm on the plain vols. The last section's held_hedge_vols() was
run on the shipped arm, whose cap holds the mark in every spike month,
so the arm had little to refuse where it mattered. Run on sticky-plain,
where nothing holds the mark but the threshold, and on the capped arm,
at the same grid, with the shipped-arm run repeated so the three sit in
one table and the shipped one checks against the saved file.

The block of two. block_bootstrap_sharpes() at 2 beside the 1, 3, 6 and
12, same draws and seed; the band at 1, 3, 6 and 12 is the last
section's to the digit. With a lag-one autocorrelation rho the variance
of a mean drawn in blocks of L is the plain one times 1 + 2 rho (L-1)/L,
which says where the block-2 band should fall.

Predictions, written before the run:

  37. The stock a re-mark trades costs nothing beside the vol-point
      charge. The shares traded on the shipped arm's implied delta moves
      cost under 0.002 a month at 1 bp and under 0.01 at 5 bps, against
      the 0.009 a month the vol-point breakeven of 0.011 charges; a
      hundredth of a vol point on the mark is worth between 5 and 20 bps
      on the stock; and sticky-plain's re-mark stock cost is between 2
      and 4 times the shipped arm's.
  38. The sticky arms trade more stock than the sold-at hedge, and the
      extra is the re-mark. The sold-at arm's turnover costs 0.020 to
      0.026 a month per bp (the first study's 0.405 to 0.382 at 1 bp);
      the shipped arm's is above it and within 10% of it; and the
      shipped arm's extra turnover over sold-at is between half and one
      and a half times its re-mark stock cost, because a down-mark
      steepens the delta in the direction the spot move already took it.
  39. The edge survives the stock cost it did not survive the vol
      charge. The shipped arm's breakeven to sold-at on the full stock
      cost is between 5 and 30 bps on the mean; at 1 bp the Sharpe gap
      to sold-at is within 0.01 of the no-cost +0.067 and the block-3
      band on it excludes zero; at 5 bps the shipped arm is still ahead
      by over 0.03; and the five arms rank on the Sharpe as they do at
      no cost (eight-capped, shipped, capped, sticky-plain, sold-at) at
      1 and at 5 bps.
  40. The stock cost is a tax on the worst months, not the best. A
      hedge's turnover is gamma times the move, and gamma falls as the
      vol rises, so the shipped arm's unit stock cost correlates with the
      VIX the call was sold at by under 0.5 (the vol charge's 0.75) and
      with the month's own P&L negatively; the 24 spike months pay
      between 1 and 2 times the other months per bp; the shipped arm's
      March 2020 at 5 bps is worse than -2.698 by between 0.05 and 0.25;
      and its std at 5 bps is not under 0.635 - the vol charge's std
      fell because it landed on the carry, and this one lands on the
      moves.
  41. A held arm on the plain vols has nothing holding its mark but the
      threshold. Held sticky-plain at 0.01 re-marks on 4 to 8 days a
      month, more than held shipped's 3.2 at every threshold on the
      grid; it is the plain arm on the summary, Sharpe within 0.03 of
      2.17 and std within 0.01 of 0.650; and its March 2020 is under
      -3.0, because without the cap the up-marks in a crash move the
      delta and are taken.
  42. The held plain arm pays for a third of the plain arm's marks and
      survives three times its spread. Held sticky-plain at 0.01 has a
      unit vol cost under 0.45 (sticky-plain's is 1.312) and a breakeven
      to sold-at on the mean over 0.03 (sticky-plain's is 0.009); held
      capped at 0.01 re-marks on under 3 days a month and is within 0.03
      of Sharpe of the capped arm's 2.19.
  43. The block-2 band sits between the plain and the block-3 one, where
      the formula puts it. On shipped minus sold-at (rho = -0.16) the
      band at block 2 is between 0.135 and 0.147 wide (0.152 plain,
      0.132 at three) with the shipped arm ahead in 95.5 to 97.5% of
      draws; on shipped minus sticky-plain (rho = +0.07) it is between
      0.325 and 0.340 wide (0.322 plain, 0.341 at three).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from sleeves.volcarry.boundary_study import (BAND, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, EIGHT_HEDGE_DAYS,
                                             band, block_bootstrap_sharpes, gap_band)
from sleeves.volcarry.hedging import delta_hedge
from sleeves.volcarry.hedging_study import (DAILY_CACHE, HEDGE_DAYS, OPTION_SPREAD_VIX_ANCHOR,
                                            OPTION_SPREAD_VOL_PTS, RATE, T_YEARS,
                                            half_spread_vol_pts, load, months, summarize)
from sleeves.volcarry.remark_threshold_study import (HELD_THRESHOLDS, OUT as THRESHOLD_OUT, charge_on,
                                                     held_hedge_vols, implied_delta_moves)
from sleeves.volcarry.spread_cost_study import (ARMS, GAPS, breakeven_spreads, pnl_at_spread, remark_days,
                                                sharpe)
from sleeves.volcarry.sticky_study import PLAIN_LAST_DAYS, TAPE_END, sticky_hedge_vols, sticky_strike_level

OUT = "results/stock_cost_study.json"
# proportional cost on every share the hedge trades; 1 and 5 are the first study's
BPS = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
HELD_BASES = ("shipped", "sticky-plain", "capped")
BLOCKS = (1, 2, 3, 6, 12)
# other seeds, to size how much a band's width is the draw and not the tape
OTHER_SEEDS = tuple(range(1, 9))
# the vol-point charges the stock cost is put beside: the shipped arm's breakevens of the last two sections and the sale's own
VOL_PTS_BESIDE = (0.01, 0.011, 0.072, 0.10)


def stock_unit_cost(path, strike: float, sold_at: float, hedge_vols, option_type: str = "call",
                    rate: float = RATE) -> dict:
    """What a month's hedge trades, per option, at one basis point: the
    `costs` delta_hedge() reports with cost_bps=1, which is the dollar
    turnover over ten thousand, the first hedge and the liquidation
    included. With the rate at zero the P&L at b bps is the zero-cost P&L
    less b times this, exactly; `linearity` is how far from exactly."""
    at_zero = delta_hedge(path, strike, T_YEARS, rate, sold_at, option_type=option_type, sigma_hedge=hedge_vols)
    at_one = delta_hedge(path, strike, T_YEARS, rate, sold_at, option_type=option_type, sigma_hedge=hedge_vols,
                         cost_bps=1.0)
    return {"pnl": at_zero["pnl"], "unit": at_one["costs"], "shares": at_one["shares_traded"],
            "linearity": abs(at_one["pnl"] - (at_zero["pnl"] - at_one["costs"]))}


def remark_stock_unit_cost(path, strike: float, time_left, hedge_vols, rate: float = RATE,
                           option_type: str = "call") -> float:
    """The stock the re-marks alone trade, per option at one basis point:
    on every re-mark day the delta move the new mark implies at that
    day's spot and time left, times the spot, over ten thousand. The
    ordinary hedge trades the spot move at the old mark on top of it."""
    path = np.asarray(path, dtype=float)
    moves = implied_delta_moves(path, strike, time_left, hedge_vols, rate, option_type)
    return float(np.sum(moves * path[:len(moves)]) / 10_000.0)


def trade_with_stock_cost(window: pd.DataFrame, option_type: str = "call",
                          option_spread_vol_pts: float = OPTION_SPREAD_VOL_PTS,
                          option_spread_vix_anchor: float | None = OPTION_SPREAD_VIX_ANCHOR,
                          plain_last_days: int = PLAIN_LAST_DAYS, eight: int = EIGHT_HEDGE_DAYS,
                          remark_vix_anchor: float | None = OPTION_SPREAD_VIX_ANCHOR,
                          held_bases: tuple = HELD_BASES, held_thresholds: tuple = HELD_THRESHOLDS) -> dict:
    """One month: the five arms' P&L at no cost (the last two sections'
    arithmetic, so the same numbers), each arm's stock turnover per bp,
    the stock its re-marks trade per bp, its vol-point unit cost and
    re-mark count at a threshold of zero, and the held arm on each base
    at every threshold with the same four numbers."""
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
    row = {"date": window.index[0], "implied": sigma, "vix_max": float(v.max()),
           "realized_over_implied": float(np.sqrt(np.mean(np.diff(np.log(path)) ** 2) * 252.0) / sigma)}
    linearity = 0.0
    for arm, h in vols.items():
        # the scalar keeps the sold-at arm byte-for-byte the old path
        hedge = sigma if arm == "sold-at" else h
        st = stock_unit_cost(path, strike, sold_at, hedge, option_type)
        row[arm] = st["pnl"] * scale
        row[f"{arm}_stock_unit"] = st["unit"] * scale
        row[f"{arm}_shares"] = st["shares"]
        linearity = max(linearity, st["linearity"] * scale)
        row[f"{arm}_remark_stock_unit"] = remark_stock_unit_cost(path, strike, time_left, h, RATE, option_type) * scale
        cost, n = charge_on(remark_days(h), path, strike, time_left, h, vix_pts[:n_steps], 1.0, remark_vix_anchor)
        row[f"{arm}_unit_cost"] = cost * scale
        row[f"{arm}_remarks"] = n
        moves = implied_delta_moves(path, strike, time_left, h, RATE, option_type)
        row[f"{arm}_moves"] = moves[remark_days(h)].tolist()
    row["stock_linearity"] = linearity
    for base in held_bases:
        for th in held_thresholds:
            h = held_hedge_vols(path, strike, time_left, vols[base], th, RATE, option_type)
            st = stock_unit_cost(path, strike, sold_at, h, option_type)
            key = f"held_{base}@{th:g}"
            row[key] = st["pnl"] * scale
            row[f"{key}_stock_unit"] = st["unit"] * scale
            cost, n = charge_on(remark_days(h), path, strike, time_left, h, vix_pts[:n_steps], 1.0, remark_vix_anchor)
            row[f"{key}_unit_cost"] = cost * scale
            row[f"{key}_remarks"] = n
    return row


def stock_frame(frame: pd.DataFrame, arms: tuple = ARMS) -> pd.DataFrame:
    """The columns spread_cost_study's pnl_at_spread() reads, with the
    stock turnover per bp in the unit-cost slot, so pnl_at_spread(frame,
    b) is every arm at b basis points."""
    out = pd.DataFrame(index=frame.index)
    for a in arms:
        out[a] = frame[a]
        out[f"{a}_unit_cost"] = frame[f"{a}_stock_unit"]
    return out


def breakeven_bps(frame: pd.DataFrame, arm: str, against: str = "sold-at", most: float = 200.0, step: float = 1.0) -> dict:
    """The basis points on every share at which `arm` falls to `against`
    on the mean (closed form) and on the Sharpe (a root in the first
    one-bp interval where the gap changes sign; the Sharpe gap is not
    monotone in the bps the way the vol-charge gap was in the spread,
    because past the point both arms lose money the arm that trades more
    stock has the larger std too). NaN on the mean when the arm trades no
    more stock than the other, so no cost can close the gap, and on the
    Sharpe when the arm is behind already or still ahead at `most`."""
    cost_gap = float((frame[f"{arm}_unit_cost"] - frame[f"{against}_unit_cost"]).mean())
    mean_gap = float((frame[arm] - frame[against]).mean())
    on_mean = mean_gap / cost_gap if cost_gap > 0 else np.nan

    def gap(b):
        at = pnl_at_spread(frame, b, (arm, against))
        return sharpe(at[arm]) - sharpe(at[against])

    on_sharpe = np.nan
    if gap(0.0) > 0:
        grid = np.arange(0.0, most + step, step)
        signs = np.array([gap(b) for b in grid])
        crossed = np.flatnonzero(signs[1:] < 0)
        if crossed.size:
            lo = grid[crossed[0]]
            on_sharpe = brentq(gap, lo, lo + step)
    return {"on_mean": float(on_mean), "on_sharpe": float(on_sharpe), "mean_gap": mean_gap, "unit_cost_gap": cost_gap}


def block_width_from_lag_one(plain_width: float, rho: float, block: int) -> float:
    """Where a lag-one autocorrelation of rho puts the width of a block-L
    band relative to the plain one: the variance of a block mean is the
    plain variance times 1 + 2 rho (L - 1) / L, and the width goes as its
    root."""
    return float(plain_width * np.sqrt(max(1.0 + 2.0 * rho * (block - 1) / block, 0.0)))


def agreement_with_threshold_study(frame: pd.DataFrame, gaps: dict, path: str = THRESHOLD_OUT) -> dict:
    """The five arms' months, their zero-threshold unit costs and re-mark
    counts, the held shipped arm's months at every threshold, and the
    bands at blocks 1, 3, 6 and 12 against what remark_threshold_study.py
    saved."""
    with open(path) as fh:
        saved = json.load(fh)
    out = {}
    for a in ARMS:
        out[a] = {"max_abs_diff_pnl": float(np.abs(np.round(frame[a].to_numpy(), 5) - np.asarray(saved["monthly"][a])).max()),
                  "max_abs_diff_unit_cost": float(np.abs(np.round(frame[f"{a}_unit_cost"].to_numpy(), 5)
                                                         - np.asarray(saved["monthly_unit_cost"]["0"][a])).max()),
                  "remarks_equal": bool(np.array_equal(frame[f"{a}_remarks"].to_numpy(), saved["monthly_remarks"]["0"][a]))}
    out["held_shipped"] = {f"{th:g}": float(np.abs(np.round(frame[f"held_shipped@{th:g}"].to_numpy(), 5)
                                                   - np.asarray(saved["monthly_held"][f"{th:g}"])).max())
                           for th in HELD_THRESHOLDS}
    out["gaps"] = {str(b): max(abs(gaps[b][p]["low"] - saved["gaps"][str(b)][f"{p[0]} minus {p[1]}"]["low"])
                               for p in GAPS) for b in BLOCKS if str(b) in saved["gaps"]}
    out["months_compared"] = int(saved["n"])
    return out


def verdicts(m: dict) -> list[dict]:
    """Predictions 37 to 43, scored from one dict of measured numbers; the
    keys are documented by what main() builds and the test builds by hand."""
    rk = m["ranking"]
    no_cost = ("eight-capped", "shipped", "capped", "sticky-plain", "sold-at")
    return [
        {"claim": "shipped's re-mark stock cost under 0.002 a month at 1 bp and under 0.01 at 5; a hundredth of a vol point is 5-20 bps on the stock; sticky-plain's re-mark stock cost 2-4 times shipped's",
         "measured": f"shipped re-mark stock {m['remark_stock']['shipped']:.5f} a month per bp (at 5: {5 * m['remark_stock']['shipped']:.4f}); "
                     f"a hundredth of a vol point is {m['bps_per_hundredth']:.1f} bps; sticky-plain/shipped {m['remark_stock']['sticky-plain'] / m['remark_stock']['shipped']:.2f}",
         "held": bool(m["remark_stock"]["shipped"] < 0.002 and 5 * m["remark_stock"]["shipped"] < 0.01
                      and 5.0 <= m["bps_per_hundredth"] <= 20.0
                      and 2.0 <= m["remark_stock"]["sticky-plain"] / m["remark_stock"]["shipped"] <= 4.0)},
        {"claim": "sold-at's turnover 0.020-0.026 a month per bp; shipped's above it and within 10%; shipped's extra turnover over sold-at between 0.5 and 1.5 times its re-mark stock cost",
         "measured": f"sold-at {m['stock_unit']['sold-at']:.4f}, shipped {m['stock_unit']['shipped']:.4f} "
                     f"({m['stock_unit']['shipped'] / m['stock_unit']['sold-at'] - 1:+.1%}); extra over re-mark stock "
                     f"{(m['stock_unit']['shipped'] - m['stock_unit']['sold-at']) / m['remark_stock']['shipped']:.2f}",
         "held": bool(0.020 <= m["stock_unit"]["sold-at"] <= 0.026
                      and m["stock_unit"]["sold-at"] < m["stock_unit"]["shipped"] <= 1.1 * m["stock_unit"]["sold-at"]
                      and 0.5 <= (m["stock_unit"]["shipped"] - m["stock_unit"]["sold-at"]) / m["remark_stock"]["shipped"] <= 1.5)},
        {"claim": "shipped's breakeven to sold-at on the mean 5-30 bps; at 1 bp the Sharpe gap within 0.01 of +0.067 and the block-3 band excludes zero; at 5 bps ahead by over 0.03; the no-cost ranking at 1 and 5",
         "measured": f"breakeven {m['be_bps']['on_mean']:.1f} bps on the mean, {m['be_bps']['on_sharpe']:.1f} on the Sharpe; gap at 1 bp "
                     f"{m['gap_at'][1.0]:+.4f} [{m['band_at'][1.0]['low']:+.3f}, {m['band_at'][1.0]['high']:+.3f}], at 5 {m['gap_at'][5.0]:+.4f}; "
                     f"ranking at 1: {', '.join(rk[1.0])}; at 5: {', '.join(rk[5.0])}",
         "held": bool(5.0 <= m["be_bps"]["on_mean"] <= 30.0 and abs(m["gap_at"][1.0] - 0.067) < 0.01
                      and not m["band_at"][1.0]["zero_inside"] and m["gap_at"][5.0] > 0.03
                      and tuple(rk[1.0]) == no_cost and tuple(rk[5.0]) == no_cost)},
        {"claim": "shipped's stock unit cost correlates under 0.5 with the sold VIX and negatively with its own P&L; spike months pay 1-2 times the rest; March 2020 at 5 bps worse by 0.05-0.25; std at 5 bps not under 0.635",
         "measured": f"corr with sold VIX {m['corr_vix']:+.3f}, with P&L {m['corr_pnl']:+.3f}; spike/rest {m['spike_ratio']:.2f}; "
                     f"March 2020 at 5 bps {m['march_at_5']:.4f} (no cost {m['march_at_0']:.4f}); std at 5 bps {m['std_at_5']:.4f}",
         "held": bool(m["corr_vix"] < 0.5 and m["corr_pnl"] < 0 and 1.0 <= m["spike_ratio"] <= 2.0
                      and 0.05 <= m["march_at_0"] - m["march_at_5"] <= 0.25 and m["std_at_5"] >= 0.635)},
        {"claim": "held sticky-plain at 0.01 re-marks on 4-8 days a month and more than held shipped at every threshold; Sharpe within 0.03 of 2.17, std within 0.01 of 0.650; March 2020 under -3.0",
         "measured": f"re-marks {m['held']['sticky-plain'][0.01]['remarks']:.2f} a month (held shipped {m['held']['shipped'][0.01]['remarks']:.2f}); "
                     f"Sharpe {m['held']['sticky-plain'][0.01]['sharpe']:.3f}, std {m['held']['sticky-plain'][0.01]['std']:.4f}, "
                     f"March 2020 {m['held']['sticky-plain'][0.01]['march_2020']:.3f}",
         "held": bool(4.0 <= m["held"]["sticky-plain"][0.01]["remarks"] <= 8.0
                      and all(m["held"]["sticky-plain"][th]["remarks"] > m["held"]["shipped"][th]["remarks"] for th in HELD_THRESHOLDS)
                      and abs(m["held"]["sticky-plain"][0.01]["sharpe"] - 2.17) < 0.03
                      and abs(m["held"]["sticky-plain"][0.01]["std"] - 0.650) < 0.01
                      and m["held"]["sticky-plain"][0.01]["march_2020"] < -3.0)},
        {"claim": "held sticky-plain at 0.01: unit vol cost under 0.45 and breakeven to sold-at on the mean over 0.03; held capped at 0.01 under 3 re-marks a month and within 0.03 of Sharpe of capped's 2.19",
         "measured": f"held sticky-plain unit cost {m['held']['sticky-plain'][0.01]['unit_cost']:.3f}, breakeven {m['held']['sticky-plain'][0.01]['be_mean']:.4f}; "
                     f"held capped re-marks {m['held']['capped'][0.01]['remarks']:.2f}, Sharpe {m['held']['capped'][0.01]['sharpe']:.3f} (capped {m['capped_sharpe']:.3f})",
         "held": bool(m["held"]["sticky-plain"][0.01]["unit_cost"] < 0.45 and m["held"]["sticky-plain"][0.01]["be_mean"] > 0.03
                      and m["held"]["capped"][0.01]["remarks"] < 3.0
                      and abs(m["held"]["capped"][0.01]["sharpe"] - m["capped_sharpe"]) < 0.03)},
        {"claim": "block-2 band on shipped minus sold-at 0.135-0.147 wide, ahead in 95.5-97.5%; on shipped minus sticky-plain 0.325-0.340 wide",
         "measured": f"shipped minus sold-at at block 2: width {m['width2']['shipped minus sold-at']:.4f}, ahead {m['ahead2']:.1%}; "
                     f"shipped minus sticky-plain width {m['width2']['shipped minus sticky-plain']:.4f}",
         "held": bool(0.135 <= m["width2"]["shipped minus sold-at"] <= 0.147 and 0.955 <= m["ahead2"] <= 0.975
                      and 0.325 <= m["width2"]["shipped minus sticky-plain"] <= 0.340)},
    ]


def main() -> None:
    data = load(end=TAPE_END, cache=DAILY_CACHE)
    frame = pd.DataFrame([trade_with_stock_cost(w) for w in months(data)]).set_index("date")
    n = len(frame)
    spike = frame[(frame["vix_max"] - frame["implied"]) > 0.10]
    rest = frame[(frame["vix_max"] - frame["implied"]) <= 0.10]
    sold_vix = frame["implied"] * 100.0

    # the stock cost: every arm at every bps, from one number a month
    sf = stock_frame(frame)
    stats_bps = {b: {a: summarize(pnl_at_spread(sf, b).rename(columns={a: "pnl"})) for a in ARMS} for b in BPS}
    stock_unit = {a: float(frame[f"{a}_stock_unit"].mean()) for a in ARMS}
    remark_stock = {a: float(frame[f"{a}_remark_stock_unit"].mean()) for a in ARMS}
    vol_unit = {a: float(frame[f"{a}_unit_cost"].mean()) for a in ARMS}
    be_bps = {a: breakeven_bps(sf, a) for a in ARMS if a != "sold-at"}
    # the re-mark alone: the sticky arm charged only the stock its re-marks trade, sold-at charged nothing
    be_remark_only = {}
    for a in ARMS:
        if a == "sold-at":
            continue
        rf = pd.DataFrame({"sold-at": frame["sold-at"], "sold-at_unit_cost": 0.0, a: frame[a],
                           f"{a}_unit_cost": frame[f"{a}_remark_stock_unit"]}, index=frame.index)
        be_remark_only[a] = breakeven_bps(rf, a)
    # the bps at which each arm's own mean is zero: the sleeve's breakeven, which the hedge's sits beside
    mean_zero_bps = {a: float(stats_bps[0.0][a]["mean"] / stock_unit[a]) for a in ARMS}
    ranking = {b: [a for a in sorted(ARMS, key=lambda a: stats_bps[b][a]["sharpe"], reverse=True)] for b in BPS}
    gap_at = {b: float(stats_bps[b]["shipped"]["sharpe"] - stats_bps[b]["sold-at"]["sharpe"]) for b in BPS}
    draws_bps = {b: block_bootstrap_sharpes(pnl_at_spread(sf, b), ARMS, BOOTSTRAP_DRAWS, 3, BOOTSTRAP_SEED) for b in BPS}
    band_at = {b: {f"{p[0]} minus {p[1]}": gap_band(draws_bps[b], *p) for p in GAPS} for b in BPS}
    # the two costs in each other's units
    bps_per_hundredth = {a: 0.01 * vol_unit[a] / remark_stock[a] for a in ARMS if a != "sold-at"}
    beside = {f"{v:g}": {a: {"vol_charge": v * vol_unit[a], "as_bps_on_remark_stock": v * vol_unit[a] / remark_stock[a],
                             "as_bps_on_extra_turnover": (v * vol_unit[a] / (stock_unit[a] - stock_unit["sold-at"])
                                                          if stock_unit[a] > stock_unit["sold-at"] else float("nan"))}
                         for a in ARMS if a != "sold-at"} for v in VOL_PTS_BESIDE}
    # where the stock cost lands
    corr_vix = float(np.corrcoef(frame["shipped_stock_unit"], sold_vix)[0, 1])
    corr_pnl = float(np.corrcoef(frame["shipped_stock_unit"], frame["shipped"])[0, 1])
    corr_vol_charge_pnl = float(np.corrcoef(frame["shipped_unit_cost"], frame["shipped"])[0, 1])
    corr_vol_charge_vix = float(np.corrcoef(frame["shipped_unit_cost"], sold_vix)[0, 1])
    corr_realized = float(np.corrcoef(frame["shipped_stock_unit"], frame["realized_over_implied"])[0, 1])
    spike_ratio = float(spike["shipped_stock_unit"].mean() / rest["shipped_stock_unit"].mean())
    march = {b: float(pnl_at_spread(sf, b).loc["2020-03", "shipped"].iloc[0]) for b in BPS}
    top_stock = frame["shipped_stock_unit"].sort_values(ascending=False).head(5)
    landing = {"corr_stock_unit_sold_vix": corr_vix, "corr_stock_unit_pnl": corr_pnl,
               "corr_stock_unit_realized_over_implied": corr_realized,
               "corr_vol_charge_pnl": corr_vol_charge_pnl, "corr_vol_charge_sold_vix": corr_vol_charge_vix,
               "spike_over_rest": spike_ratio, "spike_mean": float(spike["shipped_stock_unit"].mean()),
               "rest_mean": float(rest["shipped_stock_unit"].mean()),
               "march_2020_at_bps": {f"{b:g}": march[b] for b in BPS},
               "march_2020_stock_unit": float(frame.loc["2020-03", "shipped_stock_unit"].iloc[0]),
               "march_2020_shares": float(frame.loc["2020-03", "shipped_shares"].iloc[0]),
               "top_months": {f"{d:%Y-%m}": float(x) for d, x in top_stock.items()},
               "shares_a_month": {a: float(frame[f"{a}_shares"].mean()) for a in ARMS},
               "stock_unit_median": {a: float(frame[f"{a}_stock_unit"].median()) for a in ARMS},
               "stock_unit_spike": {a: float(spike[f"{a}_stock_unit"].mean()) for a in ARMS},
               "linearity_max": float(frame["stock_linearity"].max())}
    move_stats = {a: {"n": int(sum(len(x) for x in frame[f"{a}_moves"])),
                      "median": float(np.median(np.concatenate([np.asarray(x) for x in frame[f"{a}_moves"]]))),
                      "mean": float(np.mean(np.concatenate([np.asarray(x) for x in frame[f"{a}_moves"]])))}
                  for a in ARMS if a != "sold-at"}

    # the held arm on three bases
    held = {}
    for base in HELD_BASES:
        held[base] = {}
        for th in HELD_THRESHOLDS:
            key = f"held_{base}@{th:g}"
            st = summarize(frame[[key]].rename(columns={key: "pnl"}))
            st = {k: float(v) for k, v in st.items()}
            st["remarks"] = float(frame[f"{key}_remarks"].mean())
            st["unit_cost"] = float(frame[f"{key}_unit_cost"].mean())
            st["stock_unit"] = float(frame[f"{key}_stock_unit"].mean())
            st["march_2020"] = float(frame.loc["2020-03", key].iloc[0])
            st["months_differ"] = int((np.abs(frame[key] - frame[base]) > 1e-9).sum())
            st["max_abs_diff"] = float((frame[key] - frame[base]).abs().max())
            st["gap_to_base"] = float(st["sharpe"] - sharpe(frame[base]))
            st["gap_to_sold_at"] = float(st["sharpe"] - sharpe(frame["sold-at"]))
            hf = pd.DataFrame({"sold-at": frame["sold-at"], "sold-at_unit_cost": 0.0, "held": frame[key],
                               "held_unit_cost": frame[f"{key}_unit_cost"]}, index=frame.index)
            be = breakeven_spreads(hf, "held")
            st["be_mean"], st["be_sharpe"] = be["on_mean"], be["on_sharpe"]
            at10 = pnl_at_spread(hf, 0.10, ("held", "sold-at"))
            st["gap_to_sold_at_at_0.10"] = float(sharpe(at10["held"]) - sharpe(at10["sold-at"]))
            st["spike_mean"] = float(spike[key].mean())
            st["march_remarks"] = int(frame.loc["2020-03", f"{key}_remarks"].iloc[0])
            held[base][th] = st
    base_stats = {a: {k: float(v) for k, v in summarize(frame[[a]].rename(columns={a: "pnl"})).items()} for a in ARMS}
    for a in ARMS:
        base_stats[a]["march_2020"] = float(frame.loc["2020-03", a].iloc[0])
        base_stats[a]["remarks"] = float(frame[f"{a}_remarks"].mean())
        base_stats[a]["spike_mean"] = float(spike[a].mean())
    # the held plain arm against the plain arm, paired
    held_draws = block_bootstrap_sharpes(pd.DataFrame({"held": frame["held_sticky-plain@0.01"], "base": frame["sticky-plain"],
                                                       "sold-at": frame["sold-at"], "shipped": frame["shipped"]}, index=frame.index),
                                         ("held", "base", "sold-at", "shipped"), BOOTSTRAP_DRAWS, 3, BOOTSTRAP_SEED)
    held_bands = {"held sticky-plain@0.01 minus sticky-plain": gap_band(held_draws, "held", "base"),
                  "held sticky-plain@0.01 minus sold-at": gap_band(held_draws, "held", "sold-at"),
                  "held sticky-plain@0.01 minus shipped": gap_band(held_draws, "held", "shipped")}

    # the block of two
    at0 = sf[list(ARMS)]
    draws = {b: block_bootstrap_sharpes(at0, ARMS, BOOTSTRAP_DRAWS, b, BOOTSTRAP_SEED) for b in BLOCKS}
    gaps = {b: {p: gap_band(draws[b], *p) for p in GAPS} for b in BLOCKS}
    gaps95 = {b: gap_band(draws[b], "shipped", "sold-at", 0.95) for b in BLOCKS}
    widths = {b: {f"{p[0]} minus {p[1]}": float(gaps[b][p]["high"] - gaps[b][p]["low"]) for p in GAPS} for b in BLOCKS}
    autocorr = {f"{p[0]} minus {p[1]}": float((at0[p[0]] - at0[p[1]]).autocorr(1)) for p in GAPS}
    formula = {b: {k: block_width_from_lag_one(widths[1][k], autocorr[k], b) for k in widths[1]} for b in BLOCKS}
    bands = {b: {a: dict(zip(("low", "high"), band(draws[b][a]))) for a in ARMS} for b in BLOCKS}
    # the same band on other seeds: how much of a difference of 0.003 in width is the draw
    seed_widths = {b: [float((lambda g: g["high"] - g["low"])(gap_band(block_bootstrap_sharpes(at0, ARMS, BOOTSTRAP_DRAWS, b, sd), "shipped", "sold-at")))
                       for sd in OTHER_SEEDS] for b in (2, 3)}
    seed_spread = {str(b): {"widths": seed_widths[b], "std": float(np.std(seed_widths[b])),
                            "range": float(max(seed_widths[b]) - min(seed_widths[b]))} for b in seed_widths}
    agree = agreement_with_threshold_study(frame, gaps)

    measured = {"remark_stock": remark_stock, "stock_unit": stock_unit, "bps_per_hundredth": bps_per_hundredth["shipped"],
                "be_bps": be_bps["shipped"], "gap_at": gap_at, "band_at": {b: band_at[b]["shipped minus sold-at"] for b in BPS},
                "ranking": ranking, "corr_vix": corr_vix, "corr_pnl": corr_pnl, "spike_ratio": spike_ratio,
                "march_at_0": march[0.0], "march_at_5": march[5.0], "std_at_5": stats_bps[5.0]["shipped"]["std"],
                "held": held, "capped_sharpe": base_stats["capped"]["sharpe"],
                "width2": widths[2], "ahead2": gaps[2][("shipped", "sold-at")]["share_a_ahead"]}
    scored = verdicts(measured)

    print(f"Short one at-the-money SPY call a month, hedged daily: the stock a re-mark trades, charged in basis points.\n"
          f"{n} trades, {frame.index[0].date()} to {frame.index[-1].date()}, per $100 of underlying.\n")
    print(f"{'':<28} " + " ".join(f"{a:>13}" for a in ARMS))
    print(f"{'stock turnover a month, per bp':<28} " + " ".join(f"{stock_unit[a]:>13.4f}" for a in ARMS))
    print(f"{'  median':<28} " + " ".join(f"{landing['stock_unit_median'][a]:>13.4f}" for a in ARMS))
    print(f"{'  24 spike months':<28} " + " ".join(f"{landing['stock_unit_spike'][a]:>13.4f}" for a in ARMS))
    print(f"{'  shares traded a month':<28} " + " ".join(f"{landing['shares_a_month'][a]:>13.3f}" for a in ARMS))
    print(f"{'re-mark stock, per bp':<28} " + " ".join(f"{remark_stock[a]:>13.5f}" for a in ARMS))
    print(f"{'extra turnover over sold-at':<28} " + " ".join(f"{stock_unit[a] - stock_unit['sold-at']:>13.5f}" for a in ARMS))
    print(f"{'vol unit cost, per vol point':<28} " + " ".join(f"{vol_unit[a]:>13.4f}" for a in ARMS))
    print(f"{'re-marks a month':<28} " + " ".join(f"{base_stats[a]['remarks']:>13.2f}" for a in ARMS))
    print(f"{'median implied move':<28} " + " ".join(f"{move_stats[a]['median']:>13.4f}" if a in move_stats else f"{'-':>13}" for a in ARMS))
    for label, k in (("Sharpe", "sharpe"), ("mean", "mean"), ("std", "std"), ("worst month", "worst")):
        print(f"{label} at bps")
        for b in BPS:
            print(f"  {b:<26g} " + " ".join(f"{stats_bps[b][a][k]:>13.4f}" for a in ARMS))
    print(f"{'breakeven to sold-at, bps':<28} " + " ".join(f"{be_bps[a]['on_mean']:>6.1f} {be_bps[a]['on_sharpe']:>6.1f}" if a in be_bps else f"{'-':>13}" for a in ARMS))
    print(f"{'  on the re-mark stock alone':<28} " + " ".join(f"{be_remark_only[a]['on_mean']:>6.1f} {be_remark_only[a]['on_sharpe']:>6.1f}" if a in be_remark_only else f"{'-':>13}" for a in ARMS))
    print(f"{'bps per hundredth of a vol pt':<28} " + " ".join(f"{bps_per_hundredth[a]:>13.1f}" if a in bps_per_hundredth else f"{'-':>13}" for a in ARMS))
    print(f"{'own mean zero at bps':<28} " + " ".join(f"{mean_zero_bps[a]:>13.1f}" for a in ARMS))
    print(f"\nthe vol-point charge on the shipped arm, in bps on the stock its re-marks trade / on its extra turnover over sold-at:")
    for v in VOL_PTS_BESIDE:
        bb = beside[f"{v:g}"]["shipped"]
        print(f"  {v:g} vol points = {bb['vol_charge']:.4f} a month = {bb['as_bps_on_remark_stock']:.1f} bps / {bb['as_bps_on_extra_turnover']:.1f} bps")
    print(f"\nshipped minus sold-at, block 3, by bps: " + "; ".join(
        f"{b:g} {gap_at[b]:+.3f} [{band_at[b]['shipped minus sold-at']['low']:+.3f}, {band_at[b]['shipped minus sold-at']['high']:+.3f}] "
        f"{band_at[b]['shipped minus sold-at']['share_a_ahead']:.0%}" for b in BPS))
    print(f"ranking at 1 bp: {', '.join(ranking[1.0])}; at 5: {', '.join(ranking[5.0])}; at 20: {', '.join(ranking[20.0])}")
    print(f"where it lands: corr of shipped's stock unit with sold VIX {corr_vix:+.3f} (vol charge {corr_vol_charge_vix:+.3f}), "
          f"with its P&L {corr_pnl:+.3f} (vol charge {corr_vol_charge_pnl:+.3f}), with realized/implied {corr_realized:+.3f}; "
          f"spike/rest {spike_ratio:.2f}; March 2020 at 5 bps {march[5.0]:.4f} vs {march[0.0]:.4f} "
          f"({landing['march_2020_shares']:.2f} shares); top months " + ", ".join(f"{k} {v:.4f}" for k, v in landing["top_months"].items()))
    print(f"linearity of the P&L in the bps: {landing['linearity_max']:.1e}")

    print(f"\nThe held arm on three bases (threshold in shares per option):")
    print(f"{'':<24} {'re-marks':>8} {'vol unit':>9} {'stock':>8} {'mean':>7} {'std':>7} {'Sharpe':>7} {'worst':>7} {'2020-03':>8} {'differ':>6} {'be mean':>8} {'at 0.10':>8}")
    for base in HELD_BASES:
        bs = base_stats[base]
        print(f"{base:<24} {bs['remarks']:>8.2f} {vol_unit[base]:>9.3f} {stock_unit[base]:>8.4f} {bs['mean']:>7.3f} {bs['std']:>7.4f} "
              f"{bs['sharpe']:>7.3f} {bs['worst']:>7.3f} {bs['march_2020']:>8.3f}")
        for th in HELD_THRESHOLDS:
            s = held[base][th]
            print(f"  held@{th:<17g} {s['remarks']:>8.2f} {s['unit_cost']:>9.3f} {s['stock_unit']:>8.4f} {s['mean']:>7.3f} {s['std']:>7.4f} "
                  f"{s['sharpe']:>7.3f} {s['worst']:>7.3f} {s['march_2020']:>8.3f} {s['months_differ']:>6d} {s['be_mean']:>8.4f} {s['gap_to_sold_at_at_0.10']:>+8.3f}")
    print("  " + "; ".join(f"{k} [{v['low']:+.3f}, {v['high']:+.3f}] {v['share_a_ahead']:.0%}" for k, v in held_bands.items()))

    print(f"\nPaired gaps at no cost, by block:")
    for p in GAPS:
        k = f"{p[0]} minus {p[1]}"
        print(f"  {k}: " + "; ".join(f"block {b} [{gaps[b][p]['low']:+.3f}, {gaps[b][p]['high']:+.3f}] {gaps[b][p]['share_a_ahead']:.1%} "
                                     f"w {widths[b][k]:.3f} (formula {formula[b][k]:.3f})" for b in BLOCKS))
    print(f"  shipped minus sold-at at 95%: " + "; ".join(f"block {b} [{gaps95[b]['low']:+.4f}, {gaps95[b]['high']:+.4f}]" for b in BLOCKS))
    print("  width of shipped minus sold-at on other seeds: " + "; ".join(
        f"block {b} std {v['std']:.4f}, range {v['range']:.4f}" for b, v in seed_spread.items()))
    print("Tape check against remark_threshold_study.json: " + "; ".join(
        f"{a} pnl {v['max_abs_diff_pnl']:.1e}, unit cost {v['max_abs_diff_unit_cost']:.1e}, re-marks {'equal' if v['remarks_equal'] else 'DIFFER'}"
        for a, v in agree.items() if a in ARMS) + "; held shipped " + ", ".join(f"{k} {v:.1e}" for k, v in agree["held_shipped"].items())
          + "; bands " + ", ".join(f"{k} {v:.1e}" for k, v in agree["gaps"].items()))

    print("\nPredictions, scored:")
    for v in scored:
        print(f"  [{'held' if v['held'] else 'FAILED'}] {v['claim']}\n         measured: {v['measured']}")

    key = lambda x: f"{x:g}"  # noqa: E731
    with open(OUT, "w") as fh:
        json.dump({"n": n, "from": str(frame.index[0].date()), "to": str(frame.index[-1].date()), "tape_end": TAPE_END,
                   "bps": list(BPS), "held_bases": list(HELD_BASES), "held_thresholds": list(HELD_THRESHOLDS),
                   "blocks": list(BLOCKS), "vol_pts_beside": list(VOL_PTS_BESIDE),
                   "stock_unit": stock_unit, "remark_stock_unit": remark_stock, "vol_unit_cost": vol_unit,
                   "moves": move_stats,
                   "arms_at_bps": {key(b): {a: {k: float(v) for k, v in stats_bps[b][a].items()} for a in ARMS} for b in BPS},
                   "ranking_at_bps": {key(b): ranking[b] for b in BPS},
                   "breakeven_bps": be_bps, "breakeven_bps_remark_only": be_remark_only, "mean_zero_bps": mean_zero_bps,
                   "bps_per_hundredth_vol_pt": bps_per_hundredth, "beside": beside,
                   "gap_to_sold_at_at_bps": {key(b): gap_at[b] for b in BPS},
                   "bands_at_bps_block_3": {key(b): band_at[b] for b in BPS},
                   "landing": landing,
                   "base": base_stats,
                   "held": {base: {key(th): held[base][th] for th in HELD_THRESHOLDS} for base in HELD_BASES},
                   "held_bands_block_3": held_bands,
                   "gaps": {str(b): {f"{p[0]} minus {p[1]}": gaps[b][p] for p in GAPS} for b in BLOCKS},
                   "gap_to_sold_at_95": {str(b): gaps95[b] for b in BLOCKS},
                   "gap_widths": {str(b): widths[b] for b in BLOCKS}, "gap_widths_formula": {str(b): formula[b] for b in BLOCKS},
                   "gap_autocorr_lag_1": autocorr, "gap_width_other_seeds": seed_spread, "other_seeds": list(OTHER_SEEDS),
                   "sharpe_band": {str(b): bands[b] for b in BLOCKS},
                   "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "level": BAND},
                   "tape_agreement": agree, "verdicts": scored,
                   "monthly": {a: [round(float(x), 5) for x in frame[a]] for a in ARMS},
                   "monthly_stock_unit": {a: [round(float(x), 6) for x in frame[f"{a}_stock_unit"]] for a in ARMS},
                   "monthly_remark_stock_unit": {a: [round(float(x), 7) for x in frame[f"{a}_remark_stock_unit"]] for a in ARMS},
                   "monthly_held": {base: {key(th): [round(float(x), 5) for x in frame[f"held_{base}@{th:g}"]] for th in HELD_THRESHOLDS}
                                    for base in HELD_BASES},
                   "monthly_held_remarks": {base: {key(th): [int(x) for x in frame[f"held_{base}@{th:g}_remarks"]] for th in HELD_THRESHOLDS}
                                            for base in HELD_BASES},
                   "months": [f"{d:%Y-%m}" for d in frame.index]},
                  fh, indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
