"""Charge the stock at a cost that scales with VIX, split the re-mark's ticket from the re-hedge's, run the held plain arm between 0.02 and 0.05, and draw the block bands on a second seed.

Usage:  python -m sleeves.volcarry.vix_cost_study    (reads results/spy_vix_daily.csv)

The last section charged the stock a hedge trades at a flat basis-point
rate on every share and found the cost lands on the months that stay at
the strike, 0.79 of the rest in the spike months and 1.7 shares in March
2020 against 2.4, because a crash takes the call away from the strike
and the hedge stops trading. SPY's own spread is not flat through March
2020 any more than the option's, and the sale's spread has scaled with
VIX since the first study. This section charges the stock the same way:
k times VIX over 20 basis points on each day's shares, at the k the
flat study charged. The tape's mean VIX is 19.7, so k = 1 is one basis
point on an average day, three on an average day of March 2020.

The VIX-scaled cost. With the rate at zero delta_hedge()'s cash is a
plain sum, so a day-varying bps is the dollar turnover by day
(`turnover_by_day()`, which rebuilds delta_hedge()'s own cost at one bp
from its deltas to the last digit) dotted with the day's bps
(`vix_bps()`); each arm-month is again one number, the turnover-weighted
VIX over 20 per bp (`vix_unit`), and the arms at every k and the
breakeven in k come from it through the last section's breakeven_bps().
The flat unit is rebuilt beside it and checked against the saved file,
so the two costs sit in one table at k = 1, 2 and 5.

One ticket or two. The last section's exchange rate between the vol
charge and the stock cost was ten bps per hundredth of a vol point on
the stock the re-marks trade and seventeen on the extra turnover an arm
actually pays, because the re-mark's trade and the spot move's fall on
the same day and partly cancel. Which rate a desk is charged depends on
whether its re-mark and its re-hedge are one ticket or two.
`ticket_turnover_by_day()` splits each day's trade into the spot move's
part at yesterday's mark and the re-mark's part at today's spot, and
charges them netted (one ticket, the last section's number) and
separately (two tickets, the sum of the two absolute values).

The held plain arm between 0.02 and 0.05. The last section's held arm on
the sticky-plain vols kept three of March 2020's twenty re-marks at a
threshold of 0.02 and none at 0.05, and was at -3.194 at the one and the
sold-at arm's -2.697 at the other. `held_hedge_vols()` runs at 0.025,
0.03, 0.035, 0.04 and 0.045 between them, with 0.02 and 0.05 repeated
as the check.

The second seed. Every band since the boundary section is on seed 0 and
2,000 draws, and the last section read differences of 0.003 in width
between blocks, the size eight other seeds moved a width. Seed 1 runs
at blocks 1, 2, 3, 6 and 12 beside seed 0's, with the band, the share
ahead and the width on every gap, and seeds 1 to 8 give a width at
every block; seed 0's bands and seeds 1 to 8 at blocks 2 and 3 on the
first gap are the saved file's to the digit.

Predictions, written before the run:

  44. The VIX scale is the flat scale on average. The shipped arm's unit
      at k = 1 is within 10% of its flat 0.0239, between 0.0215 and
      0.0263; its breakeven to sold-at in k is between 15 and 21 (flat
      18.1); and its own mean is zero at a k between 15 and 19 (flat
      16.9), so the hedge's breakeven still sits past the sleeve's.
  45. On the VIX scale the cost moves to the loud months. The shipped
      arm's unit at k = 1 correlates with the sold VIX by over +0.5
      (flat +0.04, the vol charge +0.75) and with its own P&L negatively
      (flat +0.18); the 24 spike months pay between 1.2 and 2.0 times
      the rest per k (flat 0.79); March 2020 pays between 2.5 and 3.5
      times its flat 0.0161 at k = 1, so at k = 5 it is worse than
      -2.698 by 0.15 to 0.30 (flat 0.081); and the std at k = 5 is over
      the flat 0.631, at or above the no-cost 0.635.
  46. The hedge choice does not move with the scale. At k = 1 the
      shipped arm's Sharpe gap to sold-at is within 0.01 of the flat
      +0.063 and the block-3 band on it clears zero at k = 1 and k = 2
      as it did flat; at k = 5 the band holds zero with the shipped arm
      ahead in 88 to 95% of draws; and the ranking at k = 1 is the
      no-cost one (eight-capped, shipped, capped, sticky-plain, sold-at).
  47. Two tickets put the exchange rate back to ten. The shipped arm on
      two tickets trades more stock than on one by between 0.3 and 0.6
      of what its re-marks trade (0.00083), so its extra over sold-at on
      two tickets is within 15% of the re-mark stock itself; its
      breakeven to sold-at on two tickets is between 9 and 13 bps,
      under the sleeve's own 16.9, so on two tickets the stock cost can
      pick between hedges; and the two-ticket exchange rate is 9 to 12
      bps per hundredth of a vol point (one ticket 18.3).
  48. March 2020's last re-marks go between 0.03 and 0.04, and the way
      there is not monotone. The held plain arm's March 2020 re-marks
      reach zero at a threshold between 0.03 and 0.04, where its March
      is the sold-at arm's -2.697; at least one threshold on the fine
      grid between 0.02 and that one is worse than 0.02's -3.194,
      because a held mark is a stale one; the Sharpe at every threshold
      on the grid is within 0.03 of the plain arm's 2.166; and the
      re-marks a month fall monotonically from 2.64 to 0.61.
  49. A second seed is the first to within what a seed moves it. On seed
      1 the band on shipped minus sold-at is between 0.145 and 0.158
      wide at block 1 and within 0.006 of seed 0's at every block;
      blocks 2 and 3 are within 0.006 of each other; the narrowing from
      block 1 to 2 is over 0.010 on both seeds; the share ahead at block
      3 is between 96.5 and 98.5%; and the eight-capped minus sold-at
      widths fall monotonically with the block on seed 1 as on seed 0.
  50. The finding that the band clears zero is the block's and not the
      seed's. On all nine seeds the 90% band on shipped minus sold-at
      excludes zero at every block of 2 or more, and at block 1 it
      includes zero on at least one seed (seed 0's low is +0.001).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from sleeves.volcarry.black_scholes import delta
from sleeves.volcarry.boundary_study import (BAND, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, EIGHT_HEDGE_DAYS,
                                             band, block_bootstrap_sharpes, gap_band)
from sleeves.volcarry.hedging import delta_hedge
from sleeves.volcarry.hedging_study import (DAILY_CACHE, OPTION_SPREAD_VIX_ANCHOR, OPTION_SPREAD_VOL_PTS, RATE,
                                            T_YEARS, half_spread_vol_pts, load, months, summarize)
from sleeves.volcarry.remark_threshold_study import charge_on, held_hedge_vols, implied_delta_moves
from sleeves.volcarry.spread_cost_study import ARMS, GAPS, pnl_at_spread, remark_days, sharpe
from sleeves.volcarry.sticky_study import PLAIN_LAST_DAYS, TAPE_END, sticky_hedge_vols, sticky_strike_level
from sleeves.volcarry.stock_cost_study import BLOCKS, OTHER_SEEDS, OUT as STOCK_OUT, breakeven_bps, stock_unit_cost

OUT = "results/vix_cost_study.json"
# the stock's bps on a day is k times VIX over this; the tape's mean VIX is 19.7, so k = 1 is a flat bp on average
VIX_COST_ANCHOR = 20.0
K_BPS = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0)
# the flat rows the VIX-scaled ones are read against
FLAT_BESIDE = (1.0, 2.0, 5.0)
HELD_BASE = "sticky-plain"
FINE_THRESHOLDS = (0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05)
# the last section's thresholds on the fine grid, which its saved months check
REPEATED_THRESHOLDS = (0.02, 0.05)
SECOND_SEED = 1
SEEDS = (BOOTSTRAP_SEED,) + OTHER_SEEDS
COSTS = ("flat", "vix", "two", "two_vix")


def vix_bps(vix_pts, anchor: float = VIX_COST_ANCHOR) -> np.ndarray:
    """The basis points on each day's shares at k = 1: VIX over the anchor,
    the sale's own rule for its spread applied to the stock."""
    return np.asarray(vix_pts, dtype=float) / anchor


def turnover_by_day(path, deltas) -> np.ndarray:
    """The dollars of stock the hedge trades on each day, the first hedge
    on day 0 and the liquidation at the last price on the last entry, from
    the deltas delta_hedge() reports. Its sum over ten thousand is the
    cost delta_hedge() charges at one basis point."""
    path = np.asarray(path, dtype=float)
    d = np.asarray(deltas, dtype=float)
    trades = np.abs(np.r_[d[0], np.diff(d)])
    return np.r_[trades * path[:len(d)], abs(d[-1]) * path[len(d)]]


def ticket_turnover_by_day(path, strike: float, time_left, hedge_vols, rate: float = RATE,
                           option_type: str = "call") -> dict:
    """Each day's trade split in two: the spot move's part, the delta at
    today's spot under yesterday's mark less yesterday's hedge, and the
    re-mark's part, the delta under today's mark less the delta under
    yesterday's at today's spot. The two sum to the hedge's trade, so
    `netted` is turnover_by_day() and one ticket, and `split` is the two
    absolute values added, two tickets. The first hedge is all spot and
    the liquidation is on both."""
    path = np.asarray(path, dtype=float)
    vols = np.broadcast_to(np.asarray(hedge_vols, dtype=float), (len(path) - 1,))
    tl = np.maximum(np.asarray(time_left, dtype=float), 1e-12)
    n = len(vols)
    today = np.asarray(delta(option_type, path[:n], strike, tl, rate, vols), dtype=float)
    at_old_mark = np.r_[today[0], np.asarray(delta(option_type, path[1:n], strike, tl[1:], rate, vols[:-1]), dtype=float)]
    spot = at_old_mark - np.r_[0.0, today[:-1]]
    remark = today - at_old_mark
    liquidation = abs(today[-1]) * path[n]
    return {"spot": np.r_[np.abs(spot) * path[:n], liquidation],
            "remark": np.r_[np.abs(remark) * path[:n], 0.0],
            "netted": np.r_[np.abs(spot + remark) * path[:n], liquidation],
            "split": np.r_[(np.abs(spot) + np.abs(remark)) * path[:n], liquidation]}


def unit_costs(path, strike: float, sold_at: float, hedge_vols, vix_pts, time_left, option_type: str = "call",
               rate: float = RATE, anchor: float = VIX_COST_ANCHOR) -> dict:
    """One arm-month: the zero-cost P&L, the flat unit (the last section's
    stock_unit_cost(), delta_hedge()'s own cost at one bp), the VIX-scaled
    unit at k = 1 on one ticket, and both on two tickets, all per option.
    `netting` is how far the split's netted turnover is from
    delta_hedge()'s, and `remark` is the stock the re-marks alone trade."""
    st = stock_unit_cost(path, strike, sold_at, hedge_vols, option_type)
    at_one = delta_hedge(path, strike, T_YEARS, rate, sold_at, option_type=option_type, sigma_hedge=hedge_vols, cost_bps=1.0)
    by_day = turnover_by_day(path, at_one["deltas"])
    tickets = ticket_turnover_by_day(path, strike, time_left, hedge_vols, rate, option_type)
    bps = vix_bps(vix_pts, anchor)
    return {"pnl": st["pnl"], "shares": st["shares"], "linearity": st["linearity"],
            "flat": st["unit"], "flat_rebuilt": float(by_day.sum() / 10_000.0),
            "vix": float(by_day @ bps / 10_000.0),
            "two": float(tickets["split"].sum() / 10_000.0), "two_vix": float(tickets["split"] @ bps / 10_000.0),
            "spot": float(tickets["spot"].sum() / 10_000.0), "remark": float(tickets["remark"].sum() / 10_000.0),
            "netting": float(np.abs(tickets["netted"] - by_day).max())}


def trade_with_vix_cost(window: pd.DataFrame, option_type: str = "call",
                        option_spread_vol_pts: float = OPTION_SPREAD_VOL_PTS,
                        option_spread_vix_anchor: float | None = OPTION_SPREAD_VIX_ANCHOR,
                        plain_last_days: int = PLAIN_LAST_DAYS, eight: int = EIGHT_HEDGE_DAYS,
                        remark_vix_anchor: float | None = OPTION_SPREAD_VIX_ANCHOR,
                        held_base: str = HELD_BASE, fine_thresholds: tuple = FINE_THRESHOLDS,
                        anchor: float = VIX_COST_ANCHOR) -> dict:
    """One month: the five arms' P&L at no cost (the last three sections'
    arithmetic), each arm's four unit costs, its re-mark stock, re-mark
    count and vol unit cost, and the held plain arm at every fine
    threshold with the same."""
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
    row = {"date": window.index[0], "implied": sigma, "vix_max": float(v.max()), "vix_mean": float(vix_pts.mean()),
           "realized_over_implied": float(np.sqrt(np.mean(np.diff(np.log(path)) ** 2) * 252.0) / sigma)}
    linearity = netting = rebuilt = 0.0
    for arm, h in vols.items():
        # the scalar keeps the sold-at arm byte-for-byte the old path
        hedge = sigma if arm == "sold-at" else h
        u = unit_costs(path, strike, sold_at, hedge, vix_pts, time_left, option_type, RATE, anchor)
        row[arm] = u["pnl"] * scale
        for c in COSTS:
            row[f"{arm}_{c}_unit"] = u[c] * scale
        row[f"{arm}_spot_unit"] = u["spot"] * scale
        row[f"{arm}_remark_stock_unit"] = u["remark"] * scale
        row[f"{arm}_shares"] = u["shares"]
        linearity = max(linearity, u["linearity"] * scale)
        netting = max(netting, u["netting"] * scale)
        rebuilt = max(rebuilt, abs(u["flat_rebuilt"] - u["flat"]) * scale)
        cost, n = charge_on(remark_days(h), path, strike, time_left, h, vix_pts[:n_steps], 1.0, remark_vix_anchor)
        row[f"{arm}_unit_cost"] = cost * scale
        row[f"{arm}_remarks"] = n
    row["stock_linearity"] = linearity
    row["netting_max"] = netting
    row["rebuilt_max"] = rebuilt
    moves = implied_delta_moves(path, strike, time_left, vols[held_base], RATE, option_type)
    row[f"{held_base}_moves"] = moves[remark_days(vols[held_base])].tolist()
    for th in fine_thresholds:
        h = held_hedge_vols(path, strike, time_left, vols[held_base], th, RATE, option_type)
        u = unit_costs(path, strike, sold_at, h, vix_pts, time_left, option_type, RATE, anchor)
        key = f"held@{th:g}"
        row[key] = u["pnl"] * scale
        row[f"{key}_flat_unit"] = u["flat"] * scale
        row[f"{key}_vix_unit"] = u["vix"] * scale
        cost, n = charge_on(remark_days(h), path, strike, time_left, h, vix_pts[:n_steps], 1.0, remark_vix_anchor)
        row[f"{key}_unit_cost"] = cost * scale
        row[f"{key}_remarks"] = n
    return row


def cost_frame(frame: pd.DataFrame, cost: str, arms: tuple = ARMS) -> pd.DataFrame:
    """The columns pnl_at_spread() and breakeven_bps() read, with the
    chosen unit in the unit-cost slot, so pnl_at_spread(frame, k) is every
    arm at k on that cost."""
    out = pd.DataFrame(index=frame.index)
    for a in arms:
        out[a] = frame[a]
        out[f"{a}_unit_cost"] = frame[f"{a}_{cost}_unit"]
    return out


def first_threshold_without(remarks_by_threshold: dict) -> float:
    """The smallest threshold on the grid at which a month has no re-mark,
    NaN if every threshold keeps one."""
    for th in sorted(remarks_by_threshold):
        if remarks_by_threshold[th] == 0:
            return float(th)
    return float("nan")


def agreement_with_stock_cost_study(frame: pd.DataFrame, seed0: dict, seed_widths: dict, path: str = STOCK_OUT) -> dict:
    """The five arms' months, flat units and re-mark stock, the held plain
    arm at 0.02 and 0.05, seed 0's bands at every block, and seeds 1 to 8
    at blocks 2 and 3, against what stock_cost_study.py saved."""
    with open(path) as fh:
        saved = json.load(fh)
    out = {}
    for a in ARMS:
        out[a] = {"max_abs_diff_pnl": float(np.abs(np.round(frame[a].to_numpy(), 5) - np.asarray(saved["monthly"][a])).max()),
                  "max_abs_diff_flat_unit": float(np.abs(np.round(frame[f"{a}_flat_unit"].to_numpy(), 6)
                                                         - np.asarray(saved["monthly_stock_unit"][a])).max()),
                  "max_abs_diff_remark_stock": float(np.abs(np.round(frame[f"{a}_remark_stock_unit"].to_numpy(), 7)
                                                            - np.asarray(saved["monthly_remark_stock_unit"][a])).max())}
    out["held"] = {f"{th:g}": {"max_abs_diff_pnl": float(np.abs(np.round(frame[f"held@{th:g}"].to_numpy(), 5)
                                                                - np.asarray(saved["monthly_held"][HELD_BASE][f"{th:g}"])).max()),
                               "remarks_equal": bool(np.array_equal(frame[f"held@{th:g}_remarks"].to_numpy(),
                                                                    saved["monthly_held_remarks"][HELD_BASE][f"{th:g}"]))}
                   for th in REPEATED_THRESHOLDS}
    out["gaps_seed_0"] = {str(b): max(abs(seed0[b][p]["low"] - saved["gaps"][str(b)][f"{p[0]} minus {p[1]}"]["low"])
                                      for p in GAPS) for b in BLOCKS}
    out["widths_other_seeds"] = {str(b): float(np.abs(np.asarray([seed_widths[sd][b]["shipped minus sold-at"] for sd in OTHER_SEEDS])
                                                      - np.asarray(saved["gap_width_other_seeds"][str(b)]["widths"])).max())
                                 for b in (2, 3)}
    out["pinned"] = {"stock_unit_shipped": {"mine": float(frame["shipped_flat_unit"].mean()), "saved": saved["stock_unit"]["shipped"]},
                     "breakeven_bps_shipped_on_mean": {"mine": breakeven_bps(cost_frame(frame, "flat"), "shipped")["on_mean"],
                                                       "saved": saved["breakeven_bps"]["shipped"]["on_mean"]},
                     "march_2020_shares": {"mine": float(frame.loc["2020-03", "shipped_shares"].iloc[0]),
                                           "saved": saved["landing"]["march_2020_shares"]},
                     "shares_a_month": {"mine": float(frame["shipped_shares"].mean()), "saved": saved["landing"]["shares_a_month"]["shipped"]},
                     "block_2_width": {"mine": float(seed0[2][("shipped", "sold-at")]["high"] - seed0[2][("shipped", "sold-at")]["low"]),
                                       "saved": saved["gap_widths"]["2"]["shipped minus sold-at"]}}
    out["months_compared"] = int(saved["n"])
    return out


def verdicts(m: dict) -> list[dict]:
    """Predictions 44 to 50, scored from one dict of measured numbers; the
    keys are documented by what main() builds and the test builds by hand."""
    no_cost = ("eight-capped", "shipped", "capped", "sticky-plain", "sold-at")
    fine = m["held_fine"]
    ths = sorted(fine)
    first_none = m["march_first_none"]
    before = [th for th in ths if 0.02 < th < first_none] if np.isfinite(first_none) else []
    march_worse = any(fine[th]["march_2020"] < fine[0.02]["march_2020"] for th in before)
    remarks = [fine[th]["remarks"] for th in ths]
    w1 = m["widths_seed"]
    s0, s1 = w1[BOOTSTRAP_SEED], w1[SECOND_SEED]
    k = "shipped minus sold-at"
    e = "eight-capped minus sold-at"
    return [
        {"claim": "shipped's VIX unit at k=1 within 10% of the flat 0.0239; breakeven to sold-at in k 15-21; own mean zero at k 15-19",
         "measured": f"VIX unit {m['vix_unit']['shipped']:.4f} ({m['vix_unit']['shipped'] / m['flat_unit']['shipped'] - 1:+.1%} on flat); "
                     f"breakeven {m['be_vix']['on_mean']:.1f} on the mean, {m['be_vix']['on_sharpe']:.1f} on the Sharpe; own mean zero at {m['mean_zero_k']['shipped']:.1f}",
         "held": bool(abs(m["vix_unit"]["shipped"] / m["flat_unit"]["shipped"] - 1) <= 0.10
                      and 15.0 <= m["be_vix"]["on_mean"] <= 21.0 and 15.0 <= m["mean_zero_k"]["shipped"] <= 19.0)},
        {"claim": "VIX unit correlates over +0.5 with the sold VIX and negatively with P&L; spike/rest 1.2-2.0; March 2020 at k=1 2.5-3.5 times flat; at k=5 worse by 0.15-0.30; std at k=5 at or above 0.635",
         "measured": f"corr with sold VIX {m['corr_vix']:+.3f}, with P&L {m['corr_pnl']:+.3f}; spike/rest {m['spike_ratio']:.2f}; "
                     f"March 2020 unit {m['march_vix_unit']:.4f} ({m['march_vix_unit'] / m['march_flat_unit']:.2f} times flat); "
                     f"at k=5 {m['march_at_5']:.4f} (no cost {m['march_at_0']:.4f}, worse by {m['march_at_0'] - m['march_at_5']:.3f}); std at k=5 {m['std_at_5']:.4f}",
         "held": bool(m["corr_vix"] > 0.5 and m["corr_pnl"] < 0 and 1.2 <= m["spike_ratio"] <= 2.0
                      and 2.5 <= m["march_vix_unit"] / m["march_flat_unit"] <= 3.5
                      and 0.15 <= m["march_at_0"] - m["march_at_5"] <= 0.30 and m["std_at_5"] >= 0.635)},
        {"claim": "at k=1 the Sharpe gap within 0.01 of +0.063 and the band clears zero at k=1 and 2; at k=5 it holds zero with shipped ahead in 88-95%; no-cost ranking at k=1",
         "measured": f"gap at 1 {m['gap_at'][1.0]:+.4f} [{m['band_at'][1.0]['low']:+.3f}, {m['band_at'][1.0]['high']:+.3f}], at 2 "
                     f"[{m['band_at'][2.0]['low']:+.3f}, {m['band_at'][2.0]['high']:+.3f}], at 5 {m['gap_at'][5.0]:+.4f} "
                     f"[{m['band_at'][5.0]['low']:+.3f}, {m['band_at'][5.0]['high']:+.3f}] ahead {m['band_at'][5.0]['share_a_ahead']:.1%}; "
                     f"ranking at 1: {', '.join(m['ranking'][1.0])}",
         "held": bool(abs(m["gap_at"][1.0] - 0.063) < 0.01 and not m["band_at"][1.0]["zero_inside"] and not m["band_at"][2.0]["zero_inside"]
                      and m["band_at"][5.0]["zero_inside"] and 0.88 <= m["band_at"][5.0]["share_a_ahead"] <= 0.95
                      and tuple(m["ranking"][1.0]) == no_cost)},
        {"claim": "shipped's two-ticket turnover over one-ticket is 0.3-0.6 of its re-mark stock; two-ticket extra over sold-at within 15% of the re-mark stock; two-ticket breakeven 9-13 bps; two-ticket rate 9-12 bps per hundredth",
         "measured": f"two minus one {m['two_minus_one']:.5f} ({m['two_minus_one'] / m['remark_stock']:.2f} of re-mark stock {m['remark_stock']:.5f}); "
                     f"two-ticket extra over sold-at {m['two_extra']:.5f} ({m['two_extra'] / m['remark_stock']:.2f} of it); "
                     f"breakeven {m['be_two']['on_mean']:.1f} / {m['be_two']['on_sharpe']:.1f} bps; {m['bps_per_hundredth_two']:.1f} bps per hundredth",
         "held": bool(0.3 <= m["two_minus_one"] / m["remark_stock"] <= 0.6 and abs(m["two_extra"] / m["remark_stock"] - 1) <= 0.15
                      and 9.0 <= m["be_two"]["on_mean"] <= 13.0 and 9.0 <= m["bps_per_hundredth_two"] <= 12.0)},
        {"claim": "March 2020's re-marks reach zero at a threshold in (0.03, 0.04] where March is -2.697; a threshold between is worse than 0.02's; every Sharpe within 0.03 of 2.166; re-marks fall monotonically",
         "measured": f"first threshold with none {first_none:g} (March there {fine[first_none]['march_2020'] if np.isfinite(first_none) else float('nan'):.3f}); "
                     f"March by threshold " + ", ".join(f"{th:g} {fine[th]['march_2020']:.3f} ({fine[th]['march_remarks']})" for th in ths)
                     + f"; Sharpe span {min(fine[th]['sharpe'] for th in ths):.3f}-{max(fine[th]['sharpe'] for th in ths):.3f}",
         "held": bool(np.isfinite(first_none) and 0.03 < first_none <= 0.04 and abs(fine[first_none]["march_2020"] - m["sold_at_march"]) < 1e-6
                      and march_worse and all(abs(fine[th]["sharpe"] - m["plain_sharpe"]) < 0.03 for th in ths)
                      and all(x > y for x, y in zip(remarks, remarks[1:])))},
        {"claim": "seed 1's shipped minus sold-at band 0.145-0.158 wide at block 1 and within 0.006 of seed 0's at every block; blocks 2 and 3 within 0.006; narrowing 1 to 2 over 0.010 on both; ahead at block 3 96.5-98.5%; eight-capped widths monotone on seed 1",
         "measured": f"seed 1 widths " + ", ".join(f"{b} {s1[b][k]:.4f}" for b in BLOCKS) + f" (seed 0 " + ", ".join(f"{s0[b][k]:.4f}" for b in BLOCKS)
                     + f"); ahead at 3 {m['ahead_seed1_block3']:.1%}; eight-capped on seed 1 " + ", ".join(f"{s1[b][e]:.4f}" for b in BLOCKS),
         "held": bool(0.145 <= s1[1][k] <= 0.158 and all(abs(s1[b][k] - s0[b][k]) <= 0.006 for b in BLOCKS)
                      and abs(s1[2][k] - s1[3][k]) <= 0.006 and s1[1][k] - s1[2][k] > 0.010 and s0[1][k] - s0[2][k] > 0.010
                      and 0.965 <= m["ahead_seed1_block3"] <= 0.985
                      and all(s1[a][e] > s1[b][e] for a, b in zip(BLOCKS, BLOCKS[1:])))},
        {"claim": "on all nine seeds the 90% band on shipped minus sold-at excludes zero at every block of 2 or more, and at block 1 includes it on at least one seed",
         "measured": f"seeds with zero inside by block: " + ", ".join(f"{b} {m['zero_inside_count'][b]}" for b in BLOCKS) + " of 9",
         "held": bool(all(m["zero_inside_count"][b] == 0 for b in BLOCKS if b >= 2) and m["zero_inside_count"][1] >= 1)},
    ]


def main() -> None:
    data = load(end=TAPE_END, cache=DAILY_CACHE)
    frame = pd.DataFrame([trade_with_vix_cost(w) for w in months(data)]).set_index("date")
    n = len(frame)
    spike = frame[(frame["vix_max"] - frame["implied"]) > 0.10]
    rest = frame[(frame["vix_max"] - frame["implied"]) <= 0.10]
    sold_vix = frame["implied"] * 100.0
    cf = {c: cost_frame(frame, c) for c in COSTS}

    # the arms at every k on every cost
    units = {c: {a: float(frame[f"{a}_{c}_unit"].mean()) for a in ARMS} for c in COSTS}
    remark_stock = {a: float(frame[f"{a}_remark_stock_unit"].mean()) for a in ARMS}
    spot_unit = {a: float(frame[f"{a}_spot_unit"].mean()) for a in ARMS}
    vol_unit = {a: float(frame[f"{a}_unit_cost"].mean()) for a in ARMS}
    stats = {c: {k: {a: {kk: float(vv) for kk, vv in summarize(pnl_at_spread(cf[c], k).rename(columns={a: "pnl"})).items()} for a in ARMS}
                 for k in K_BPS} for c in COSTS}
    be = {c: {a: breakeven_bps(cf[c], a) for a in ARMS if a != "sold-at"} for c in COSTS}
    mean_zero = {c: {a: float(stats[c][0.0][a]["mean"] / units[c][a]) for a in ARMS} for c in COSTS}
    ranking = {c: {k: [a for a in sorted(ARMS, key=lambda a: stats[c][k][a]["sharpe"], reverse=True)] for k in K_BPS} for c in COSTS}
    gap_at = {c: {k: float(stats[c][k]["shipped"]["sharpe"] - stats[c][k]["sold-at"]["sharpe"]) for k in K_BPS} for c in COSTS}
    band_at = {c: {k: {f"{p[0]} minus {p[1]}": gap_band(block_bootstrap_sharpes(pnl_at_spread(cf[c], k), ARMS, BOOTSTRAP_DRAWS, 3, BOOTSTRAP_SEED), *p)
                       for p in GAPS} for k in K_BPS} for c in ("flat", "vix", "two")}
    # the two costs in each other's units, on each ticketing
    extra = {c: {a: units[c][a] - units[c]["sold-at"] for a in ARMS} for c in COSTS}
    bps_per_hundredth = {c: {a: (0.01 * vol_unit[a] / extra[c][a] if extra[c][a] > 0 else float("nan")) for a in ARMS if a != "sold-at"}
                         for c in ("flat", "two")}
    bps_per_hundredth["remark_stock"] = {a: 0.01 * vol_unit[a] / remark_stock[a] for a in ARMS if a != "sold-at"}
    two_minus_one = {a: units["two"][a] - units["flat"][a] for a in ARMS}
    # the turnover-weighted VIX each arm pays at, over the anchor
    weighted_vix = {a: units["vix"][a] / units["flat"][a] * VIX_COST_ANCHOR for a in ARMS}

    # where the VIX-scaled cost lands, on the shipped arm, beside the flat one
    def landing_of(col: str) -> dict:
        return {"corr_sold_vix": float(np.corrcoef(frame[col], sold_vix)[0, 1]),
                "corr_pnl": float(np.corrcoef(frame[col], frame["shipped"])[0, 1]),
                "corr_realized_over_implied": float(np.corrcoef(frame[col], frame["realized_over_implied"])[0, 1]),
                "spike_mean": float(spike[col].mean()), "rest_mean": float(rest[col].mean()),
                "spike_over_rest": float(spike[col].mean() / rest[col].mean()),
                "march_2020": float(frame.loc["2020-03", col].iloc[0]),
                "median": float(frame[col].median()),
                "top_months": {f"{d:%Y-%m}": float(x) for d, x in frame[col].sort_values(ascending=False).head(5).items()}}
    landing = {c: landing_of(f"shipped_{c}_unit") for c in ("flat", "vix", "two", "two_vix")}
    landing["vol_charge"] = landing_of("shipped_unit_cost")
    march = {c: {k: float(pnl_at_spread(cf[c], k).loc["2020-03", "shipped"].iloc[0]) for k in K_BPS} for c in COSTS}
    march_vix_mean = float(frame.loc["2020-03", "vix_mean"].iloc[0])
    march_shares = float(frame.loc["2020-03", "shipped_shares"].iloc[0])
    # the spike months' share of the total cost on each scale
    spike_share = {c: float(spike[f"shipped_{c}_unit"].sum() / frame[f"shipped_{c}_unit"].sum()) for c in COSTS}
    # flat and VIX at the same k, month by month: how much of the cost moved
    moved = {f"{k:g}": float((k * (frame["shipped_vix_unit"] - frame["shipped_flat_unit"])).abs().sum() / 2.0 / (k * frame["shipped_flat_unit"].sum()))
             for k in FLAT_BESIDE}

    # the held plain arm on the fine grid
    plain_sharpe = sharpe(frame[HELD_BASE])
    held = {}
    for th in FINE_THRESHOLDS:
        key = f"held@{th:g}"
        st = {k: float(v) for k, v in summarize(frame[[key]].rename(columns={key: "pnl"})).items()}
        st["remarks"] = float(frame[f"{key}_remarks"].mean())
        st["unit_cost"] = float(frame[f"{key}_unit_cost"].mean())
        st["flat_unit"] = float(frame[f"{key}_flat_unit"].mean())
        st["vix_unit"] = float(frame[f"{key}_vix_unit"].mean())
        st["march_2020"] = float(frame.loc["2020-03", key].iloc[0])
        st["march_remarks"] = int(frame.loc["2020-03", f"{key}_remarks"].iloc[0])
        st["months_differ_from_base"] = int((np.abs(frame[key] - frame[HELD_BASE]) > 1e-9).sum())
        st["months_differ_from_sold_at"] = int((np.abs(frame[key] - frame["sold-at"]) > 1e-9).sum())
        st["gap_to_base"] = float(st["sharpe"] - plain_sharpe)
        st["gap_to_sold_at"] = float(st["sharpe"] - sharpe(frame["sold-at"]))
        hf = pd.DataFrame({"sold-at": frame["sold-at"], "sold-at_unit_cost": 0.0, "held": frame[key],
                           "held_unit_cost": frame[f"{key}_unit_cost"]}, index=frame.index)
        cost_gap = float(hf["held_unit_cost"].mean())
        st["be_mean"] = float((hf["held"] - hf["sold-at"]).mean() / cost_gap) if cost_gap > 0 else float("nan")
        st["spike_mean"] = float(spike[key].mean())
        st["worst_month"] = f"{frame[key].idxmin():%Y-%m}"
        held[th] = st
    march_remarks = {th: held[th]["march_remarks"] for th in FINE_THRESHOLDS}
    march_first_none = first_threshold_without(march_remarks)
    march_moves = sorted(frame.loc["2020-03", f"{HELD_BASE}_moves"].iloc[0], reverse=True)
    # the month the held arm is worst in, by threshold, and whether it is March
    held_worst = {f"{th:g}": held[th]["worst_month"] for th in FINE_THRESHOLDS}

    # the bands on a second seed, and the widths on nine
    at0 = cf["flat"][list(ARMS)]
    draws = {sd: {b: block_bootstrap_sharpes(at0, ARMS, BOOTSTRAP_DRAWS, b, sd) for b in BLOCKS} for sd in (BOOTSTRAP_SEED, SECOND_SEED)}
    gaps = {sd: {b: {p: gap_band(draws[sd][b], *p) for p in GAPS} for b in BLOCKS} for sd in draws}
    gaps95 = {sd: {b: gap_band(draws[sd][b], "shipped", "sold-at", 0.95) for b in BLOCKS} for sd in draws}
    bands = {sd: {b: {a: dict(zip(("low", "high"), band(draws[sd][b][a]))) for a in ARMS} for b in BLOCKS} for sd in draws}
    seed_gaps = {}
    for sd in SEEDS:
        seed_gaps[sd] = {}
        for b in BLOCKS:
            d = draws[sd][b] if sd in draws else block_bootstrap_sharpes(at0, ARMS, BOOTSTRAP_DRAWS, b, sd)
            seed_gaps[sd][b] = {f"{p[0]} minus {p[1]}": gap_band(d, *p) for p in GAPS}
    widths_seed = {sd: {b: {k: float(g["high"] - g["low"]) for k, g in seed_gaps[sd][b].items()} for b in BLOCKS} for sd in SEEDS}
    zero_inside_count = {b: int(sum(seed_gaps[sd][b]["shipped minus sold-at"]["zero_inside"] for sd in SEEDS)) for b in BLOCKS}
    across = {b: {k: {"mean": float(np.mean([widths_seed[sd][b][k] for sd in SEEDS])),
                      "std": float(np.std([widths_seed[sd][b][k] for sd in SEEDS])),
                      "low_mean": float(np.mean([seed_gaps[sd][b][k]["low"] for sd in SEEDS])),
                      "low_std": float(np.std([seed_gaps[sd][b][k]["low"] for sd in SEEDS])),
                      "ahead_mean": float(np.mean([seed_gaps[sd][b][k]["share_a_ahead"] for sd in SEEDS]))}
                  for k in widths_seed[BOOTSTRAP_SEED][b]} for b in BLOCKS}
    agree = agreement_with_stock_cost_study(frame, gaps[BOOTSTRAP_SEED], widths_seed)

    measured = {"vix_unit": units["vix"], "flat_unit": units["flat"], "be_vix": be["vix"]["shipped"], "mean_zero_k": mean_zero["vix"],
                "corr_vix": landing["vix"]["corr_sold_vix"], "corr_pnl": landing["vix"]["corr_pnl"],
                "spike_ratio": landing["vix"]["spike_over_rest"], "march_vix_unit": landing["vix"]["march_2020"],
                "march_flat_unit": landing["flat"]["march_2020"], "march_at_0": march["vix"][0.0], "march_at_5": march["vix"][5.0],
                "std_at_5": stats["vix"][5.0]["shipped"]["std"],
                "gap_at": gap_at["vix"], "band_at": {k: band_at["vix"][k]["shipped minus sold-at"] for k in K_BPS}, "ranking": ranking["vix"],
                "two_minus_one": two_minus_one["shipped"], "remark_stock": remark_stock["shipped"], "two_extra": extra["two"]["shipped"],
                "be_two": be["two"]["shipped"], "bps_per_hundredth_two": bps_per_hundredth["two"]["shipped"],
                "held_fine": held, "march_first_none": march_first_none, "sold_at_march": float(frame.loc["2020-03", "sold-at"].iloc[0]),
                "plain_sharpe": plain_sharpe,
                "widths_seed": widths_seed, "ahead_seed1_block3": gaps[SECOND_SEED][3][("shipped", "sold-at")]["share_a_ahead"],
                "zero_inside_count": zero_inside_count}
    scored = verdicts(measured)

    print(f"Short one at-the-money SPY call a month, hedged daily: the stock cost at k x VIX/{VIX_COST_ANCHOR:g} bps, one ticket and two.\n"
          f"{n} trades, {frame.index[0].date()} to {frame.index[-1].date()}, per $100 of underlying.\n")
    print(f"{'':<34} " + " ".join(f"{a:>13}" for a in ARMS))
    print(f"{'flat unit, a month per bp':<34} " + " ".join(f"{units['flat'][a]:>13.4f}" for a in ARMS))
    print(f"{'VIX unit, a month per k':<34} " + " ".join(f"{units['vix'][a]:>13.4f}" for a in ARMS))
    print(f"{'  turnover-weighted VIX':<34} " + " ".join(f"{weighted_vix[a]:>13.2f}" for a in ARMS))
    print(f"{'two-ticket unit, per bp':<34} " + " ".join(f"{units['two'][a]:>13.4f}" for a in ARMS))
    print(f"{'  spot part':<34} " + " ".join(f"{spot_unit[a]:>13.4f}" for a in ARMS))
    print(f"{'  re-mark part':<34} " + " ".join(f"{remark_stock[a]:>13.5f}" for a in ARMS))
    print(f"{'  two minus one':<34} " + " ".join(f"{two_minus_one[a]:>13.5f}" for a in ARMS))
    print(f"{'extra over sold-at, one ticket':<34} " + " ".join(f"{extra['flat'][a]:>13.5f}" for a in ARMS))
    print(f"{'extra over sold-at, two tickets':<34} " + " ".join(f"{extra['two'][a]:>13.5f}" for a in ARMS))
    print(f"{'extra over sold-at, VIX scale':<34} " + " ".join(f"{extra['vix'][a]:>13.5f}" for a in ARMS))
    print(f"{'two-ticket VIX unit, per k':<34} " + " ".join(f"{units['two_vix'][a]:>13.4f}" for a in ARMS))
    for label, kk in (("Sharpe", "sharpe"), ("mean", "mean"), ("std", "std"), ("worst month", "worst")):
        print(f"{label}, flat bps / VIX k")
        for k in K_BPS:
            print(f"  flat {k:<28g} " + " ".join(f"{stats['flat'][k][a][kk]:>13.4f}" for a in ARMS))
            if k > 0:
                print(f"  VIX  {k:<28g} " + " ".join(f"{stats['vix'][k][a][kk]:>13.4f}" for a in ARMS))
    for c in COSTS:
        print(f"{'breakeven to sold-at, ' + c + ', mean / Sharpe':<34} "
              + " ".join(f"{be[c][a]['on_mean']:>6.1f} {be[c][a]['on_sharpe']:>6.1f}" if a in be[c] else f"{'-':>13}" for a in ARMS))
        print(f"{'  own mean zero at':<34} " + " ".join(f"{mean_zero[c][a]:>13.1f}" for a in ARMS))
    print(f"bps per hundredth of a vol point, one ticket / two / on the re-mark stock: "
          + "; ".join(f"{a} {bps_per_hundredth['flat'][a]:.1f} / {bps_per_hundredth['two'][a]:.1f} / {bps_per_hundredth['remark_stock'][a]:.1f}"
                      for a in ARMS if a != "sold-at"))
    for c in ("flat", "vix", "two"):
        print(f"shipped minus sold-at, block 3, {c}: " + "; ".join(
            f"{k:g} {gap_at[c][k]:+.3f} [{band_at[c][k]['shipped minus sold-at']['low']:+.3f}, {band_at[c][k]['shipped minus sold-at']['high']:+.3f}] "
            f"{band_at[c][k]['shipped minus sold-at']['share_a_ahead']:.0%}" for k in K_BPS))
        print(f"  ranking at 1: {', '.join(ranking[c][1.0])}; at 5: {', '.join(ranking[c][5.0])}; at 20: {', '.join(ranking[c][20.0])}")
    print(f"\nwhere the shipped arm's cost lands, flat / VIX / two tickets / the vol charge:")
    for kk in ("corr_sold_vix", "corr_pnl", "corr_realized_over_implied", "spike_mean", "rest_mean", "spike_over_rest", "march_2020", "median"):
        print(f"  {kk:<28} " + " ".join(f"{landing[c][kk]:>+10.4f}" for c in ("flat", "vix", "two", "vol_charge")))
    print(f"  top months, VIX: " + ", ".join(f"{k} {v:.4f}" for k, v in landing["vix"]["top_months"].items())
          + f"; flat: " + ", ".join(f"{k} {v:.4f}" for k, v in landing["flat"]["top_months"].items()))
    print(f"  spike months' share of the shipped arm's total cost: " + ", ".join(f"{c} {spike_share[c]:.1%}" for c in COSTS)
          + f"; share of the flat cost the VIX scale moves between months: " + ", ".join(f"k={k} {v:.1%}" for k, v in moved.items()))
    print(f"  March 2020: VIX averaged {march_vix_mean:.1f}, {march_shares:.2f} shares; shipped at k = " + ", ".join(
        f"{k:g} flat {march['flat'][k]:.3f} / VIX {march['vix'][k]:.3f}" for k in K_BPS))
    print(f"  linearity {float(frame['stock_linearity'].max()):.1e}; turnover rebuilt to {float(frame['rebuilt_max'].max()):.1e}; "
          f"split netted to {float(frame['netting_max'].max()):.1e}")

    print(f"\nThe held plain arm between 0.02 and 0.05 (threshold in shares per option); 0.02 and 0.05 are the last section's:")
    print(f"{'':<14} {'re-marks':>8} {'vol unit':>9} {'flat':>8} {'VIX':>8} {'mean':>7} {'std':>7} {'Sharpe':>7} {'worst':>7} {'2020-03':>8} {'Mar n':>5} {'differ':>6} {'be mean':>8} {'worst in':>8}")
    print(f"{HELD_BASE:<14} {float(frame[f'{HELD_BASE}_remarks'].mean()):>8.2f} {vol_unit[HELD_BASE]:>9.3f} {units['flat'][HELD_BASE]:>8.4f} "
          f"{units['vix'][HELD_BASE]:>8.4f} {stats['flat'][0.0][HELD_BASE]['mean']:>7.3f} {stats['flat'][0.0][HELD_BASE]['std']:>7.4f} "
          f"{plain_sharpe:>7.3f} {stats['flat'][0.0][HELD_BASE]['worst']:>7.3f} {float(frame.loc['2020-03', HELD_BASE].iloc[0]):>8.3f} {len(march_moves):>5d}")
    for th in FINE_THRESHOLDS:
        s = held[th]
        print(f"  held@{th:<7g} {s['remarks']:>8.2f} {s['unit_cost']:>9.3f} {s['flat_unit']:>8.4f} {s['vix_unit']:>8.4f} {s['mean']:>7.3f} {s['std']:>7.4f} "
              f"{s['sharpe']:>7.3f} {s['worst']:>7.3f} {s['march_2020']:>8.3f} {s['march_remarks']:>5d} {s['months_differ_from_base']:>6d} {s['be_mean']:>8.4f} {s['worst_month']:>8}")
    print(f"  March 2020's re-marks reach zero at {march_first_none:g}; the plain arm's March moves, largest first: "
          + ", ".join(f"{x:.4f}" for x in march_moves[:8]) + (" ..." if len(march_moves) > 8 else ""))

    print(f"\nPaired gaps at no cost, seed 0 / seed 1, by block:")
    for p in GAPS:
        k = f"{p[0]} minus {p[1]}"
        for sd in (BOOTSTRAP_SEED, SECOND_SEED):
            print(f"  {k}, seed {sd}: " + "; ".join(f"{b} [{gaps[sd][b][p]['low']:+.3f}, {gaps[sd][b][p]['high']:+.3f}] "
                                                     f"{gaps[sd][b][p]['share_a_ahead']:.1%} w {widths_seed[sd][b][k]:.4f}" for b in BLOCKS))
        print(f"    width over nine seeds, mean / std: " + "; ".join(f"{b} {across[b][k]['mean']:.4f} / {across[b][k]['std']:.4f}" for b in BLOCKS))
    print(f"  shipped minus sold-at at 95%, seed 1: " + "; ".join(f"{b} [{gaps95[SECOND_SEED][b]['low']:+.4f}, {gaps95[SECOND_SEED][b]['high']:+.4f}]" for b in BLOCKS))
    print(f"  low of the 90% band on shipped minus sold-at over nine seeds, mean / std: "
          + "; ".join(f"{b} {across[b]['shipped minus sold-at']['low_mean']:+.4f} / {across[b]['shipped minus sold-at']['low_std']:.4f}" for b in BLOCKS))
    print(f"  seeds of nine with zero inside, shipped minus sold-at: " + ", ".join(f"block {b} {zero_inside_count[b]}" for b in BLOCKS))
    print("Tape check against stock_cost_study.json: " + "; ".join(
        f"{a} pnl {v['max_abs_diff_pnl']:.1e}, flat unit {v['max_abs_diff_flat_unit']:.1e}, re-mark stock {v['max_abs_diff_remark_stock']:.1e}"
        for a, v in agree.items() if a in ARMS) + "; held " + ", ".join(
        f"{k} pnl {v['max_abs_diff_pnl']:.1e} re-marks {'equal' if v['remarks_equal'] else 'DIFFER'}" for k, v in agree["held"].items())
          + "; seed-0 bands " + ", ".join(f"{k} {v:.1e}" for k, v in agree["gaps_seed_0"].items())
          + "; other seeds' widths " + ", ".join(f"{k} {v:.1e}" for k, v in agree["widths_other_seeds"].items()))
    print("  pinned: " + "; ".join(f"{k} {v['mine']:.6g} (saved {v['saved']:.6g})" for k, v in agree["pinned"].items()))

    print("\nPredictions, scored:")
    for v in scored:
        print(f"  [{'held' if v['held'] else 'FAILED'}] {v['claim']}\n         measured: {v['measured']}")

    key = lambda x: f"{x:g}"  # noqa: E731
    with open(OUT, "w") as fh:
        json.dump({"n": n, "from": str(frame.index[0].date()), "to": str(frame.index[-1].date()), "tape_end": TAPE_END,
                   "vix_cost_anchor": VIX_COST_ANCHOR, "k_bps": list(K_BPS), "costs": list(COSTS),
                   "held_base": HELD_BASE, "fine_thresholds": list(FINE_THRESHOLDS), "blocks": list(BLOCKS),
                   "seeds": list(SEEDS), "second_seed": SECOND_SEED,
                   "units": units, "remark_stock_unit": remark_stock, "spot_unit": spot_unit, "vol_unit_cost": vol_unit,
                   "two_minus_one": two_minus_one, "extra_over_sold_at": extra, "turnover_weighted_vix": weighted_vix,
                   "arms_at_k": {c: {key(k): stats[c][k] for k in K_BPS} for c in COSTS},
                   "ranking_at_k": {c: {key(k): ranking[c][k] for k in K_BPS} for c in COSTS},
                   "breakeven_bps": be, "mean_zero_bps": mean_zero, "bps_per_hundredth_vol_pt": bps_per_hundredth,
                   "gap_to_sold_at_at_k": {c: {key(k): gap_at[c][k] for k in K_BPS} for c in COSTS},
                   "bands_at_k_block_3": {c: {key(k): band_at[c][k] for k in K_BPS} for c in band_at},
                   "landing": landing, "march_2020_at_k": {c: {key(k): march[c][k] for k in K_BPS} for c in COSTS},
                   "march_2020_vix_mean": march_vix_mean, "march_2020_shares": march_shares,
                   "spike_share_of_cost": spike_share, "share_of_flat_cost_moved": moved,
                   "checks": {"linearity_max": float(frame["stock_linearity"].max()), "rebuilt_max": float(frame["rebuilt_max"].max()),
                              "netting_max": float(frame["netting_max"].max())},
                   "plain": {"sharpe": plain_sharpe, "remarks": float(frame[f"{HELD_BASE}_remarks"].mean()),
                             "march_2020": float(frame.loc["2020-03", HELD_BASE].iloc[0]), "march_moves": march_moves},
                   "held": {key(th): held[th] for th in FINE_THRESHOLDS}, "held_worst_month": held_worst,
                   "march_2020_remarks_by_threshold": {key(th): march_remarks[th] for th in FINE_THRESHOLDS},
                   "march_2020_first_threshold_without": march_first_none,
                   "gaps": {str(sd): {str(b): {f"{p[0]} minus {p[1]}": gaps[sd][b][p] for p in GAPS} for b in BLOCKS} for sd in gaps},
                   "gap_to_sold_at_95": {str(sd): {str(b): gaps95[sd][b] for b in BLOCKS} for sd in gaps95},
                   "sharpe_band": {str(sd): {str(b): bands[sd][b] for b in BLOCKS} for sd in bands},
                   "gap_widths_by_seed": {str(sd): {str(b): widths_seed[sd][b] for b in BLOCKS} for sd in SEEDS},
                   "gaps_by_seed": {str(sd): {str(b): seed_gaps[sd][b] for b in BLOCKS} for sd in SEEDS},
                   "across_seeds": {str(b): across[b] for b in BLOCKS},
                   "zero_inside_count": {str(b): zero_inside_count[b] for b in BLOCKS},
                   "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "level": BAND},
                   "tape_agreement": agree, "verdicts": scored,
                   "monthly": {a: [round(float(x), 5) for x in frame[a]] for a in ARMS},
                   "monthly_units": {c: {a: [round(float(x), 6) for x in frame[f"{a}_{c}_unit"]] for a in ARMS} for c in COSTS},
                   "monthly_held": {key(th): [round(float(x), 5) for x in frame[f"held@{th:g}"]] for th in FINE_THRESHOLDS},
                   "monthly_held_remarks": {key(th): [int(x) for x in frame[f"held@{th:g}_remarks"]] for th in FINE_THRESHOLDS},
                   "monthly_vix_mean": [round(float(x), 3) for x in frame["vix_mean"]],
                   "months": [f"{d:%Y-%m}" for d in frame.index]},
                  fh, indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
