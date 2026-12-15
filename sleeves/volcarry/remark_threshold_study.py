"""Charge a re-mark only when the delta it implies moves the hedge, put the sale's spread on the same scale, and run the plain bootstrap.

Usage:  python -m sleeves.volcarry.remark_threshold_study    (reads results/spy_vix_daily.csv)

spread_cost_study.py charged a half-spread on every day the vol in the
delta differed from the day before's, and found the sticky arms' whole
edge over the sold-at hedge gone at a hundredth of a vol point. It closed
on three things. A mark that changes nothing should cost nothing: the
charge should fall on a re-mark only when the delta it implies moves the
hedge by more than a threshold. The sale pays its own half-spread, 0.10
vol points once, and nothing in that section put the sale and the
re-marks on one scale, so the spread the sale survives and the spread
the re-marks survive have never sat in one table. And the band on the
gap to sold-at was built on blocks of 3, 6 and 12 months and the section
said a plain one-month bootstrap would give the same band, which it had
not run.

The threshold. On a hedge day where the vol changed, the delta the new
mark implies is delta(S_t, h_t) and the delta the old mark would have
given at the same spot and time left is delta(S_t, h_{t-1}); the
difference is what the re-mark did to the hedge, in shares per option
(`implied_delta_moves()`). The charge is the last section's, vega times
the day's half-spread on the sale's scale, but it falls only on the days
where that move is over the threshold (`remark_days_over()`); the grid
is 0 (the last section's rule), 0.001, 0.0025, 0.005, 0.01, 0.02 and
0.05 shares per option. At zero every number is spread_cost_study.json's.
The P&L does not change with the threshold, because the arm still takes
the mark; what changes is what it is charged for. A second arm takes the
threshold as a rule and not a charge: `held_hedge_vols()` keeps the last
mark it paid for until the delta a new mark implies is over the threshold
away from the held mark's, and re-marks then. Run on the shipped arm's
vols at every threshold over zero, it is the arm a desk would run if it
only re-marked when the re-mark mattered, and it pays for the re-marks
it makes.

The sale's spread. Every arm sells the same call at the same price, and
the hedge vol is passed to `delta_hedge()` on its own, so the sale's
half-spread moves every arm's month by the same dollars, the premium at
the wider spread less the premium at 0.10 (`premium_at_spread()`), and
no gap between two arms can move with it. What can is whether the sleeve
pays at all: `sale_breakeven()` solves for the sale half-spread at which
the sold-at arm's mean is zero and its Sharpe is one, so the spread the
sale survives sits beside the spread the re-marks survive. The one-scale
table charges the sale and the re-marks the same s on the last section's
grid.

The plain bootstrap is `block_bootstrap_sharpes()` at a block of one,
2,000 draws, seed 0, beside the 3, 6 and 12 of the last section.

Predictions, written before the run:

  31. The charge and the move are on different days. The delta a re-mark
      implies is small at the money, where vega is largest, and large
      away from it, where vega is small: the median implied move of a
      shipped-arm re-mark is under 0.01 shares per option, the
      correlation across re-mark days between the move and the charge is
      under 0.2, and a threshold of 0.01 takes out more than half the
      shipped arm's re-marks and more than half its unit cost; 0.02
      takes out more than 80% of the cost.
  32. The breakevens move with the threshold. At 0.01 the shipped arm's
      breakeven to sold-at on the mean is between 0.03 and 0.10 vol
      points (from 0.011), and at 0.05 it is over 0.25; at the sale's own
      0.10 the shipped arm is ahead of sold-at on the Sharpe at 0.02 and
      above and behind it at 0.005 and below.
  33. Where the surviving charge lands. At 0.01 the share of the shipped
      arm's unit cost paid in the 24 spike months rises from under 10%
      to over 25%, because the moves that clear the threshold are the
      ones away from the money, which is where a crash puts the strike;
      the shipped arm's March 2020 unit cost at 0.01 is its zero-
      threshold 0.431 to the third decimal, since its five re-marks there
      were two at the money early and three on a call 25% out.
  34. The held arm costs nothing to hold. The shipped arm held at 0.01
      re-marks on under half the shipped arm's days, has a std within
      0.01 of 0.635 and a Sharpe within 0.03 of 2.20, and its March 2020
      is -2.698 to the second decimal, because the cap holds the level
      there whatever the threshold; held at 0.05 it re-marks under three
      days a month and its Sharpe is between sold-at's 2.13 and the
      shipped arm's 2.20.
  35. The sale survives a spread two hundred times the re-marks do. The
      sold-at arm's mean falls to zero at a sale half-spread between 2.5
      and 4 vol points and its Sharpe to one between 1.5 and 2.5, the
      P&L is linear in the sale spread to within 1% at 1.0 (the premium's
      vega), the ratio of the sale breakeven on the mean to the shipped
      arm's re-mark breakeven is over 200, and on one scale every gap
      between arms is the last section's to the fourth decimal at every
      spread.
  36. The plain bootstrap is the block one. At a block of one month the
      band on shipped minus sold-at at no cost is within 0.01 of the
      block-3 band at each end, the shipped arm is ahead in 96 to 98% of
      draws, zero is within 0.002 of the edge of the 95% band, and the
      gap to sticky-plain is ahead in 60 to 66%.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from sleeves.volcarry.black_scholes import delta, price, vega
from sleeves.volcarry.boundary_study import (BAND, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, EIGHT_HEDGE_DAYS, SPIKE_MONTHS,
                                             band, block_bootstrap_sharpes, gap_band)
from sleeves.volcarry.hedging import delta_hedge
from sleeves.volcarry.hedging_study import (DAILY_CACHE, HEDGE_DAYS, OPTION_SPREAD_VIX_ANCHOR,
                                            OPTION_SPREAD_VOL_PTS, RATE, T_YEARS,
                                            half_spread_vol_pts, load, months, summarize)
from sleeves.volcarry.spread_cost_study import (ARMS, GAPS, REMARK_TOL, SPREADS, OUT as SPREAD_COST_OUT,
                                                breakeven_spreads, pnl_at_spread, remark_charge_pts,
                                                remark_days, sharpe)
from sleeves.volcarry.sticky_study import PLAIN_LAST_DAYS, TAPE_END, sticky_hedge_vols, sticky_strike_level

OUT = "results/remark_threshold_study.json"
# the least a re-mark must move the delta, in shares per option, to be charged; 0 is the last section's rule
THRESHOLDS = (0.0, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.05)
HELD_THRESHOLDS = THRESHOLDS[1:]
HELD_ARM = "shipped"
# the sale's half-spread in vol points at the anchor; 0.10 is what it has always paid
SALE_SPREADS = (0.0, 0.10, 0.25, 0.50, 1.00, 2.00, 4.00)
BLOCKS = (1, 3, 6, 12)


def implied_delta_moves(path, strike: float, time_left, hedge_vols, rate: float = RATE,
                        option_type: str = "call") -> np.ndarray:
    """What each re-mark did to the hedge: the delta at today's spot and
    time left under today's mark, less the delta under yesterday's mark,
    in shares per option. The first day has no yesterday and is zero; so
    is any day the mark did not change."""
    path = np.asarray(path, dtype=float)
    vols = np.asarray(hedge_vols, dtype=float)
    tl = np.asarray(time_left, dtype=float)
    n = len(vols)
    out = np.zeros(n)
    changed = remark_days(vols)
    for t in np.flatnonzero(changed):
        new = delta(option_type, path[t], strike, max(tl[t], 1e-12), rate, vols[t])
        old = delta(option_type, path[t], strike, max(tl[t], 1e-12), rate, vols[t - 1])
        out[t] = abs(float(new) - float(old))
    return out


def remark_days_over(hedge_vols, moves, threshold: float) -> np.ndarray:
    """The re-mark days whose implied delta move is over the threshold. At a
    threshold of zero it is remark_days(): every day the vol changed, the
    last section's rule, whether or not the change reached the delta."""
    changed = remark_days(hedge_vols)
    if threshold <= 0.0:
        return changed
    return changed & (np.asarray(moves, dtype=float) > threshold)


def charge_on(which, path, strike: float, time_left, hedge_vols, vix_pts, spread_vol_pts: float = 1.0,
              vix_anchor: float | None = OPTION_SPREAD_VIX_ANCHOR, rate: float = RATE) -> tuple[float, int]:
    """The last section's charge, on the days in `which`: vega at that
    day's spot, time left and mark, times the day's half-spread."""
    which = np.asarray(which, dtype=bool)
    if not which.any():
        return 0.0, 0
    path = np.asarray(path, dtype=float)
    n = len(hedge_vols)
    v = vega(path[:n][which], strike, np.asarray(time_left)[which], rate, np.asarray(hedge_vols)[which])
    return float(np.sum(v * remark_charge_pts(np.asarray(vix_pts)[which], spread_vol_pts, vix_anchor))), int(which.sum())


def held_hedge_vols(path, strike: float, time_left, hedge_vols, threshold: float, rate: float = RATE,
                    option_type: str = "call") -> np.ndarray:
    """The arm that only re-marks when it matters: it keeps the mark it
    last paid for until the delta today's mark implies is more than the
    threshold away from the delta the held mark implies, at today's spot
    and time left, and takes today's mark then. Every vol it hedges at
    is one the underlying arm hedged at on that day or an earlier one."""
    path = np.asarray(path, dtype=float)
    vols = np.asarray(hedge_vols, dtype=float)
    tl = np.asarray(time_left, dtype=float)
    out = np.empty_like(vols)
    held = vols[0]
    out[0] = held
    for t in range(1, len(vols)):
        if abs(vols[t] - held) > REMARK_TOL:
            t_left = max(tl[t], 1e-12)
            move = abs(float(delta(option_type, path[t], strike, t_left, rate, vols[t]))
                       - float(delta(option_type, path[t], strike, t_left, rate, held)))
            if move > threshold:
                held = vols[t]
        out[t] = held
    return out


def premium_at_spread(window: pd.DataFrame, sale_spread_vol_pts: float, option_type: str = "call",
                      vix_anchor: float | None = OPTION_SPREAD_VIX_ANCHOR) -> float:
    """What the call sells for, per $100 of underlying, at a sale half-
    spread of `sale_spread_vol_pts` on the sale's scale."""
    path = window["spy"].to_numpy(dtype=float)
    vix0 = float(window["vix"].iloc[0])
    charged = half_spread_vol_pts(vix0, sale_spread_vol_pts, vix_anchor)
    sold_at = max(vix0 / 100.0 - charged / 100.0, 1e-6)
    return float(price(option_type, path[0], path[0], T_YEARS, RATE, sold_at)) * 100.0 / path[0]


def trade_with_thresholds(window: pd.DataFrame, option_type: str = "call", thresholds: tuple = THRESHOLDS,
                          held_thresholds: tuple = HELD_THRESHOLDS, sale_spreads: tuple = SALE_SPREADS,
                          option_spread_vol_pts: float = OPTION_SPREAD_VOL_PTS,
                          option_spread_vix_anchor: float | None = OPTION_SPREAD_VIX_ANCHOR,
                          plain_last_days: int = PLAIN_LAST_DAYS, eight: int = EIGHT_HEDGE_DAYS,
                          remark_vix_anchor: float | None = OPTION_SPREAD_VIX_ANCHOR) -> dict:
    """One month: the five arms' P&L at no re-mark cost (spread_cost_study's
    arithmetic, so the same numbers), each arm's unit cost and re-mark
    count at every threshold, the shipped arm's implied delta moves, the
    held arm's P&L, unit cost and count at every held threshold, and the
    premium at every sale spread."""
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
    moves = {}
    for arm, h in vols.items():
        hedge = sigma if arm == "sold-at" else h
        row[arm] = delta_hedge(path, strike, T_YEARS, RATE, sold_at, option_type=option_type,
                               sigma_hedge=hedge)["pnl"] * scale
        moves[arm] = implied_delta_moves(path, strike, time_left, h, RATE, option_type)
        for th in thresholds:
            which = remark_days_over(h, moves[arm], th)
            cost, n = charge_on(which, path, strike, time_left, h, vix_pts[:n_steps], 1.0, remark_vix_anchor)
            row[f"{arm}_unit_cost@{th:g}"] = cost * scale
            row[f"{arm}_remarks@{th:g}"] = n
    changed = remark_days(vols[HELD_ARM])
    row["moves"] = moves[HELD_ARM][changed].tolist()
    if changed.any():
        v_at = vega(path[:n_steps][changed], strike, time_left[changed], RATE, vols[HELD_ARM][changed])
        row["charges"] = (v_at * remark_charge_pts(vix_pts[:n_steps][changed], 1.0, remark_vix_anchor) * scale).tolist()
        row["move_days"] = np.flatnonzero(changed).tolist()
        row["move_moneyness"] = np.log(path[:n_steps][changed] / strike).tolist()
        row["move_vol_change"] = (100.0 * np.diff(vols[HELD_ARM])[np.flatnonzero(changed) - 1]).tolist()
    else:
        row["charges"], row["move_days"], row["move_moneyness"], row["move_vol_change"] = [], [], [], []
    for th in held_thresholds:
        h = held_hedge_vols(path, strike, time_left, vols[HELD_ARM], th, RATE, option_type)
        row[f"held@{th:g}"] = delta_hedge(path, strike, T_YEARS, RATE, sold_at, option_type=option_type,
                                          sigma_hedge=h)["pnl"] * scale
        cost, n = charge_on(remark_days(h), path, strike, time_left, h, vix_pts[:n_steps], 1.0, remark_vix_anchor)
        row[f"held_unit_cost@{th:g}"] = cost * scale
        row[f"held_remarks@{th:g}"] = n
    for s in sale_spreads:
        row[f"premium@{s:g}"] = premium_at_spread(window, s, option_type, option_spread_vix_anchor)
    row["premium"] = premium_at_spread(window, option_spread_vol_pts, option_type, option_spread_vix_anchor)
    # black_scholes.vega is per vol point already; the VIX ratio is the sale's scale
    row["sale_vega"] = float(vega(path[0], strike, T_YEARS, RATE, sold_at)) * scale * float(vix_pts[0]) / (
        option_spread_vix_anchor if option_spread_vix_anchor else float(vix_pts[0]))
    return row


def frame_at_threshold(frame: pd.DataFrame, threshold: float, arms: tuple = ARMS) -> pd.DataFrame:
    """The columns spread_cost_study's breakeven_spreads() and
    pnl_at_spread() read, at one threshold: `arm` and `arm_unit_cost`."""
    out = pd.DataFrame(index=frame.index)
    for a in arms:
        out[a] = frame[a]
        out[f"{a}_unit_cost"] = frame[f"{a}_unit_cost@{threshold:g}"]
        out[f"{a}_remarks"] = frame[f"{a}_remarks@{threshold:g}"]
    return out


def pnl_at_sale_spread(frame: pd.DataFrame, sale_spread_vol_pts: float, arms: tuple = ARMS,
                       base_spread: float = OPTION_SPREAD_VOL_PTS) -> pd.DataFrame:
    """Every arm's month with the call sold at a wider half-spread: the same
    dollars off every arm, the premium there less the premium at the
    spread the tape was run at. Exact, not a vega approximation."""
    shift = frame[f"premium@{sale_spread_vol_pts:g}"] - frame[f"premium@{base_spread:g}"]
    return pd.DataFrame({a: frame[a] + shift for a in arms}, index=frame.index)


def sale_pnl_exact(frame: pd.DataFrame, s: float, arm: str = "sold-at", base_spread: float = OPTION_SPREAD_VOL_PTS) -> pd.Series:
    """One arm's months at an arbitrary sale spread, re-priced month by
    month; what sale_breakeven() roots on."""
    out = []
    for d, row in frame.iterrows():
        vix0 = row["implied"] * 100.0
        charged_s = half_spread_vol_pts(vix0, s, OPTION_SPREAD_VIX_ANCHOR)
        charged_b = half_spread_vol_pts(vix0, base_spread, OPTION_SPREAD_VIX_ANCHOR)
        p_s = price("call", 100.0, 100.0, T_YEARS, RATE, max(row["implied"] - charged_s / 100.0, 1e-6))
        p_b = price("call", 100.0, 100.0, T_YEARS, RATE, max(row["implied"] - charged_b / 100.0, 1e-6))
        out.append(row[arm] + p_s - p_b)
    return pd.Series(out, index=frame.index)


def sale_breakeven(frame: pd.DataFrame, arm: str = "sold-at", sharpe_floor: float = 1.0) -> dict:
    """The sale half-spread, in vol points at the anchor, at which the arm's
    mean is zero and at which its Sharpe falls to `sharpe_floor`."""
    on_mean = brentq(lambda s: float(sale_pnl_exact(frame, s, arm).mean()), 0.0, 20.0)
    on_sharpe = brentq(lambda s: sharpe(sale_pnl_exact(frame, s, arm)) - sharpe_floor, 0.0, 20.0)
    return {"on_mean": float(on_mean), f"on_sharpe_{sharpe_floor:g}": float(on_sharpe)}


def agreement_with_spread_cost_study(frame: pd.DataFrame, path: str = SPREAD_COST_OUT) -> dict:
    """The five arms' months and their zero-threshold unit costs against
    what spread_cost_study.py saved, to five decimals."""
    with open(path) as fh:
        saved = json.load(fh)
    out = {}
    for a in ARMS:
        months_ = saved["months"]
        mine_pnl = np.round(frame[a].to_numpy(), 5)
        mine_cost = np.round(frame[f"{a}_unit_cost@0"].to_numpy(), 5)
        out[a] = {"months_compared": int(len(months_)),
                  "max_abs_diff_pnl": float(np.abs(mine_pnl - np.asarray(saved["monthly"][a])).max()),
                  "max_abs_diff_unit_cost": float(np.abs(mine_cost - np.asarray(saved["monthly_unit_cost"][a])).max()),
                  "remarks_equal": bool(np.array_equal(frame[f"{a}_remarks@0"].to_numpy(), saved["monthly_remarks"][a]))}
    return out


def verdicts(frame: pd.DataFrame, by_th: dict, breakeven: dict, held_stats: dict, sale: dict, linearity: float,
             one_scale_gap_diff: float, gaps: dict, move_stats: dict, spike_share: dict) -> list[dict]:
    """Predictions 31 to 36, scored. `by_th[th][arm]` has 'unit_cost',
    'remarks', 'march_unit_cost'; `breakeven[th][arm]` is breakeven_spreads()
    at that threshold; `held_stats[th]` is summarize() of the held arm plus
    'remarks' and 'march_2020'; `sale` is sale_breakeven(); `gaps[b][pair]`
    is the gap band at no cost and block b; `move_stats` has the median
    move and the move-charge correlation; `spike_share[th]` the share of
    the shipped arm's unit cost paid in the spike months."""
    sh = HELD_ARM
    u0 = by_th[0.0][sh]["unit_cost"]
    n0 = by_th[0.0][sh]["remarks"]
    cut_cost = {th: 1.0 - by_th[th][sh]["unit_cost"] / u0 for th in THRESHOLDS}
    cut_n = {th: 1.0 - by_th[th][sh]["remarks"] / n0 for th in THRESHOLDS}
    be = {th: breakeven[th][sh]["on_mean"] for th in THRESHOLDS}
    at10 = {th: pnl_at_spread(frame_at_threshold(frame, th), 0.10, (sh, "sold-at")) for th in THRESHOLDS}
    ahead10 = {th: sharpe(at10[th][sh]) - sharpe(at10[th]["sold-at"]) for th in THRESHOLDS}
    base = summarize(frame[[sh]].rename(columns={sh: "pnl"}))
    sold = summarize(frame[["sold-at"]].rename(columns={"sold-at": "pnl"}))
    h01, h05 = held_stats[0.01], held_stats[0.05]
    g1 = gaps[1][("shipped", "sold-at")]
    g3 = gaps[3][("shipped", "sold-at")]
    g1_95 = gaps["95"]
    p1 = gaps[1][("shipped", "sticky-plain")]["share_a_ahead"]
    return [
        {"claim": "median implied move of a shipped re-mark under 0.01; move-charge correlation under 0.2; 0.01 takes out over half the re-marks and over half the unit cost, 0.02 over 80% of the cost",
         "measured": f"median move {move_stats['median']:.4f}, correlation {move_stats['corr']:+.3f}; at 0.01 re-marks cut {cut_n[0.01]:.1%}, "
                     f"cost cut {cut_cost[0.01]:.1%}; at 0.02 cost cut {cut_cost[0.02]:.1%}",
         "held": bool(move_stats["median"] < 0.01 and move_stats["corr"] < 0.2 and cut_n[0.01] > 0.5
                      and cut_cost[0.01] > 0.5 and cut_cost[0.02] > 0.8)},
        {"claim": "shipped's breakeven to sold-at on the mean is 0.03-0.10 at a threshold of 0.01 and over 0.25 at 0.05; at the sale's 0.10 shipped is ahead on the Sharpe at 0.02 and above and behind at 0.005 and below",
         "measured": "breakeven on the mean " + ", ".join(f"{be[th]:.4f} at {th:g}" for th in THRESHOLDS)
                     + "; Sharpe gap at 0.10: " + ", ".join(f"{ahead10[th]:+.3f} at {th:g}" for th in THRESHOLDS),
         "held": bool(0.03 <= be[0.01] <= 0.10 and be[0.05] > 0.25
                      and all(ahead10[th] > 0 for th in (0.02, 0.05)) and all(ahead10[th] < 0 for th in (0.0, 0.001, 0.0025, 0.005)))},
        {"claim": "the spike months' share of shipped's unit cost rises from under 10% to over 25% at 0.01; shipped's March 2020 unit cost at 0.01 is 0.431 to the third decimal",
         "measured": f"spike share {spike_share[0.0]:.1%} at 0, {spike_share[0.01]:.1%} at 0.01; March 2020 unit cost at 0.01 "
                     f"{by_th[0.01][sh]['march_unit_cost']:.3f} (at 0: {by_th[0.0][sh]['march_unit_cost']:.3f})",
         "held": bool(spike_share[0.0] < 0.10 and spike_share[0.01] > 0.25
                      and abs(by_th[0.01][sh]["march_unit_cost"] - 0.431) < 0.0005)},
        {"claim": "held at 0.01: under half shipped's re-marks, std within 0.01 of 0.635, Sharpe within 0.03 of 2.20, March 2020 -2.70 to the second decimal; held at 0.05: under 3 re-marks a month, Sharpe between sold-at's and shipped's",
         "measured": f"held@0.01 re-marks {h01['remarks']:.2f} a month vs shipped {n0 / len(frame):.2f}, std {h01['std']:.4f}, Sharpe {h01['sharpe']:.3f}, "
                     f"March 2020 {h01['march_2020']:.4f}; held@0.05 re-marks {h05['remarks']:.2f} a month, Sharpe {h05['sharpe']:.3f} "
                     f"(sold-at {sold['sharpe']:.3f}, shipped {base['sharpe']:.3f})",
         "held": bool(h01["remarks"] < 0.5 * n0 / len(frame) and abs(h01["std"] - 0.635) < 0.01 and abs(h01["sharpe"] - 2.20) < 0.03
                      and abs(h01["march_2020"] - (-2.70)) < 0.005 and h05["remarks"] < 3.0
                      and sold["sharpe"] < h05["sharpe"] < base["sharpe"])},
        {"claim": "sold-at's mean is zero at a sale half-spread of 2.5-4 vol points and its Sharpe is one at 1.5-2.5; P&L linear in the sale spread to 1% at 1.0; sale breakeven over 200 times shipped's re-mark breakeven; one-scale gaps the last section's to the fourth decimal",
         "measured": f"sale breakeven on the mean {sale['on_mean']:.3f}, Sharpe one at {sale['on_sharpe_1']:.3f}; linearity error {linearity:.2%}; "
                     f"ratio {sale['on_mean'] / be[0.0]:.0f}; largest one-scale gap difference {one_scale_gap_diff:.2e}",
         "held": bool(2.5 <= sale["on_mean"] <= 4.0 and 1.5 <= sale["on_sharpe_1"] <= 2.5 and linearity < 0.01
                      and sale["on_mean"] / be[0.0] > 200 and one_scale_gap_diff < 5e-5)},
        {"claim": "block 1 band on shipped minus sold-at within 0.01 of block 3 at each end, ahead in 96-98%, zero within 0.002 of the 95% band's edge; gap to sticky-plain ahead in 60-66%",
         "measured": f"block 1 [{g1['low']:+.4f}, {g1['high']:+.4f}] ahead {g1['share_a_ahead']:.1%} vs block 3 [{g3['low']:+.4f}, {g3['high']:+.4f}]; "
                     f"95% band low {g1_95['low']:+.4f}; gap to sticky-plain ahead {p1:.1%}",
         "held": bool(abs(g1["low"] - g3["low"]) < 0.01 and abs(g1["high"] - g3["high"]) < 0.01
                      and 0.96 <= g1["share_a_ahead"] <= 0.98 and abs(g1_95["low"]) < 0.002 and 0.60 <= p1 <= 0.66)},
    ]


def main() -> None:
    data = load(end=TAPE_END, cache=DAILY_CACHE)
    frame = pd.DataFrame([trade_with_thresholds(w) for w in months(data)]).set_index("date")
    n_days = len(frame) * HEDGE_DAYS
    spike = frame[(frame["vix_max"] - frame["implied"]) > 0.10]
    agree = agreement_with_spread_cost_study(frame)

    by_th = {th: {a: {"unit_cost": float(frame[f"{a}_unit_cost@{th:g}"].mean()),
                      "remarks": int(frame[f"{a}_remarks@{th:g}"].sum()),
                      "share_of_days": float(frame[f"{a}_remarks@{th:g}"].sum() / n_days),
                      "march_unit_cost": float(frame.loc["2020-03"].iloc[0][f"{a}_unit_cost@{th:g}"]),
                      "march_remarks": int(frame.loc["2020-03"].iloc[0][f"{a}_remarks@{th:g}"]),
                      "spike_unit_cost": float(spike[f"{a}_unit_cost@{th:g}"].mean())} for a in ARMS}
             for th in THRESHOLDS}
    frames = {th: frame_at_threshold(frame, th) for th in THRESHOLDS}
    breakeven = {th: {a: breakeven_spreads(frames[th], a) for a in ARMS if a != "sold-at"} for th in THRESHOLDS}
    stats_th = {th: {s: {a: summarize(pnl_at_spread(frames[th], s).rename(columns={a: "pnl"})) for a in ARMS}
                     for s in SPREADS} for th in THRESHOLDS}
    spike_share = {th: float(spike[f"{HELD_ARM}_unit_cost@{th:g}"].sum() / frame[f"{HELD_ARM}_unit_cost@{th:g}"].sum())
                   for th in THRESHOLDS}

    moves = np.concatenate([np.asarray(m, dtype=float) for m in frame["moves"]])
    charges = np.concatenate([np.asarray(c, dtype=float) for c in frame["charges"]])
    days = np.concatenate([np.asarray(d, dtype=int) for d in frame["move_days"]])
    money = np.concatenate([np.asarray(m, dtype=float) for m in frame["move_moneyness"]])
    dvol = np.concatenate([np.asarray(m, dtype=float) for m in frame["move_vol_change"]])
    move_stats = {"n": int(len(moves)), "median": float(np.median(moves)), "mean": float(moves.mean()),
                  "p90": float(np.quantile(moves, 0.9)), "max": float(moves.max()),
                  "corr": float(np.corrcoef(moves, charges)[0, 1]),
                  "share_over": {f"{th:g}": float((moves > th).mean()) for th in HELD_THRESHOLDS},
                  "cost_share_over": {f"{th:g}": float(charges[moves > th].sum() / charges.sum()) for th in HELD_THRESHOLDS},
                  "mean_day_all": float(days.mean()),
                  "mean_day_over": {f"{th:g}": float(days[moves > th].mean()) if (moves > th).any() else float("nan") for th in HELD_THRESHOLDS},
                  "median_charge": float(np.median(charges)),
                  "median_abs_moneyness_all": float(np.median(np.abs(money))),
                  "median_abs_moneyness_over": {f"{th:g}": float(np.median(np.abs(money[moves > th]))) if (moves > th).any() else float("nan") for th in HELD_THRESHOLDS},
                  "median_abs_vol_change_all": float(np.median(np.abs(dvol))),
                  "median_abs_vol_change_over": {f"{th:g}": float(np.median(np.abs(dvol[moves > th]))) if (moves > th).any() else float("nan") for th in HELD_THRESHOLDS},
                  "corr_move_abs_vol_change": float(np.corrcoef(moves, np.abs(dvol))[0, 1]),
                  "corr_move_abs_moneyness": float(np.corrcoef(moves, np.abs(money))[0, 1]),
                  "median_charge_over": {f"{th:g}": float(np.median(charges[moves > th])) if (moves > th).any() else float("nan") for th in HELD_THRESHOLDS}}

    held_stats = {}
    for th in HELD_THRESHOLDS:
        col = f"held@{th:g}"
        st = summarize(frame[[col]].rename(columns={col: "pnl"}))
        st["remarks"] = float(frame[f"held_remarks@{th:g}"].mean())
        st["unit_cost"] = float(frame[f"held_unit_cost@{th:g}"].mean())
        st["march_2020"] = float(frame.loc["2020-03"].iloc[0][col])
        st["months_differ"] = int((np.abs(frame[col] - frame[HELD_ARM]) > 1e-9).sum())
        st["max_abs_diff"] = float((frame[col] - frame[HELD_ARM]).abs().max())
        st["gap_to_sold_at"] = float(st["sharpe"] - sharpe(frame["sold-at"]))
        st["gap_to_shipped"] = float(st["sharpe"] - sharpe(frame[HELD_ARM]))
        held_frame = pd.DataFrame({"sold-at": frame["sold-at"], "sold-at_unit_cost": 0.0,
                                   "held": frame[col], "held_unit_cost": frame[f"held_unit_cost@{th:g}"]}, index=frame.index)
        st["breakeven"] = breakeven_spreads(held_frame, "held")
        at10 = pnl_at_spread(held_frame, 0.10, ("held", "sold-at"))
        st["sharpe_at_0.10"] = sharpe(at10["held"])
        st["gap_to_sold_at_at_0.10"] = float(sharpe(at10["held"]) - sharpe(at10["sold-at"]))
        held_stats[th] = st

    sale = sale_breakeven(frame)
    sale_stats = {s: {a: summarize(pnl_at_sale_spread(frame, s).rename(columns={a: "pnl"})) for a in ARMS} for s in SALE_SPREADS}
    # the vega approximation to the sale's charge against the exact re-pricing, at 1.0 vol point
    exact_shift = (frame["premium@1"] - frame["premium@0.1"]).mean()
    linear_shift = -(1.0 - OPTION_SPREAD_VOL_PTS) * frame["sale_vega"].mean()
    linearity = float(abs(exact_shift - linear_shift) / abs(exact_shift))
    # one scale: the sale and the re-marks both charged s, and the gaps between arms against the last section's
    one_scale = {}
    one_scale_gap_diff = 0.0
    for s in SPREADS:
        if s in SALE_SPREADS:
            at = pnl_at_sale_spread(frame, s)
        else:
            shift = sale_pnl_exact(frame, s) - frame["sold-at"]
            at = pd.DataFrame({a: frame[a] + shift for a in ARMS}, index=frame.index)
        both = pd.DataFrame({a: at[a] - s * frame[f"{a}_unit_cost@0"] for a in ARMS}, index=frame.index)
        one_scale[s] = {a: summarize(both.rename(columns={a: "pnl"})) for a in ARMS}
        old = stats_th[0.0][s]
        for a in ARMS:
            if a != "sold-at":
                new_gap = one_scale[s][a]["mean"] - one_scale[s]["sold-at"]["mean"]
                old_gap = old[a]["mean"] - old["sold-at"]["mean"]
                one_scale_gap_diff = max(one_scale_gap_diff, abs(new_gap - old_gap))

    at0 = frames[0.0][list(ARMS)]
    draws = {b: block_bootstrap_sharpes(at0, ARMS, BOOTSTRAP_DRAWS, b, BOOTSTRAP_SEED) for b in BLOCKS}
    gaps = {b: {pair: gap_band(draws[b], *pair) for pair in GAPS} for b in BLOCKS}
    gaps["95"] = gap_band(draws[1], "shipped", "sold-at", 0.95)
    bands = {b: {a: dict(zip(("low", "high"), band(draws[b][a]))) for a in ARMS} for b in BLOCKS}
    # why a block of one is not a block of three: the gap series' own memory
    autocorr = {f"{p[0]} minus {p[1]}": {f"lag_{k}": float((at0[p[0]] - at0[p[1]]).autocorr(k)) for k in (1, 2, 3)} for p in GAPS}
    widths = {str(b): {f"{p[0]} minus {p[1]}": float(gaps[b][p]["high"] - gaps[b][p]["low"]) for p in GAPS} for b in BLOCKS}
    draws_th = {th: block_bootstrap_sharpes(pnl_at_spread(frames[th], 0.10), ARMS, BOOTSTRAP_DRAWS, 3, BOOTSTRAP_SEED) for th in THRESHOLDS}
    gaps_th = {th: gap_band(draws_th[th], "shipped", "sold-at") for th in THRESHOLDS}

    print(f"Short one at-the-money SPY call a month, hedged daily: the re-mark charge only where the delta it implies "
          f"moves by more than a threshold.\n{len(frame)} trades, {frame.index[0].date()} to {frame.index[-1].date()}, "
          f"per $100 of underlying.\n")
    print(f"Implied delta moves of the shipped arm's {move_stats['n']} re-marks: median {move_stats['median']:.4f}, "
          f"mean {move_stats['mean']:.4f}, p90 {move_stats['p90']:.4f}, max {move_stats['max']:.4f}; "
          f"correlation with the charge {move_stats['corr']:+.3f}")
    print("  share of re-marks over the threshold: " + ", ".join(f"{k} {v:.1%}" for k, v in move_stats["share_over"].items()))
    print("  share of the charge over it:          " + ", ".join(f"{k} {v:.1%}" for k, v in move_stats["cost_share_over"].items()))
    print(f"\n{'threshold':<12} " + " ".join(f"{a:>13}" for a in ARMS))
    for th in THRESHOLDS:
        print(f"{th:<12g} " + " ".join(f"{by_th[th][a]['unit_cost']:>8.3f} ({by_th[th][a]['remarks'] / len(frame):>3.1f})" for a in ARMS))
    print(f"{'  unit cost (re-marks a month)':<12}")
    print(f"\n{'breakeven to sold-at, mean / Sharpe':<36} " + " ".join(f"{a:>15}" for a in ARMS if a != "sold-at"))
    for th in THRESHOLDS:
        print(f"{th:<36g} " + " ".join(f"{breakeven[th][a]['on_mean']:>7.4f} {breakeven[th][a]['on_sharpe']:>7.4f}" for a in ARMS if a != "sold-at"))
    print(f"\nshipped minus sold-at at the sale's 0.10 (block 3 band): " + "; ".join(
        f"{th:g} {stats_th[th][0.10]['shipped']['sharpe'] - stats_th[th][0.10]['sold-at']['sharpe']:+.3f} "
        f"[{gaps_th[th]['low']:+.3f}, {gaps_th[th]['high']:+.3f}] {gaps_th[th]['share_a_ahead']:.0%}" for th in THRESHOLDS))
    print(f"spike months' share of shipped's unit cost: " + ", ".join(f"{th:g} {spike_share[th]:.1%}" for th in THRESHOLDS))
    print(f"shipped March 2020 unit cost / re-marks: " + ", ".join(
        f"{th:g} {by_th[th]['shipped']['march_unit_cost']:.3f}/{by_th[th]['shipped']['march_remarks']}" for th in THRESHOLDS))

    print(f"\nThe shipped arm held until the re-mark matters (threshold, shares per option):")
    print(f"{'':<14} {'re-marks':>9} {'unit cost':>10} {'mean':>8} {'std':>8} {'Sharpe':>8} {'worst':>8} {'2020-03':>8} {'differs':>8} {'be mean':>8} {'at 0.10':>8}")
    for th in HELD_THRESHOLDS:
        s = held_stats[th]
        print(f"{th:<14g} {s['remarks']:>9.2f} {s['unit_cost']:>10.3f} {s['mean']:>8.3f} {s['std']:>8.4f} {s['sharpe']:>8.3f} "
              f"{s['worst']:>8.3f} {s['march_2020']:>8.4f} {s['months_differ']:>8d} {s['breakeven']['on_mean']:>8.4f} {s['gap_to_sold_at_at_0.10']:>+8.3f}")
    print(f"  (shipped: {by_th[0.0]['shipped']['remarks'] / len(frame):.2f} re-marks, std {frame['shipped'].std(ddof=1):.4f}, "
          f"Sharpe {sharpe(frame['shipped']):.3f}; sold-at Sharpe {sharpe(frame['sold-at']):.3f})")

    print(f"\nThe sale's own half-spread, vol points at the anchor (the tape was run at {OPTION_SPREAD_VOL_PTS}):")
    print(f"{'':<8} " + " ".join(f"{a:>13}" for a in ARMS))
    for s in SALE_SPREADS:
        print(f"{s:<8g} " + " ".join(f"{sale_stats[s][a]['mean']:>6.3f} {sale_stats[s][a]['sharpe']:>6.2f}" for a in ARMS))
    print(f"  sold-at's mean is zero at {sale['on_mean']:.3f}, its Sharpe one at {sale['on_sharpe_1']:.3f}; the premium is "
          f"{frame['premium'].mean():.3f} a month and the sale's vega-times-scale {frame['sale_vega'].mean():.4f} a vol point; "
          f"linear to {linearity:.2%} at 1.0")
    print(f"  ratio of the sale's breakeven to shipped's re-mark breakeven: {sale['on_mean'] / breakeven[0.0]['shipped']['on_mean']:.0f}")
    print(f"  on one scale the gaps between arms differ from the last section's by at most {one_scale_gap_diff:.1e}")
    print(f"\nPaired gaps at no cost, by block (block 1 is the plain bootstrap):")
    for pair in GAPS:
        print(f"  {pair[0]} minus {pair[1]}: " + "; ".join(
            f"block {b} [{gaps[b][pair]['low']:+.3f}, {gaps[b][pair]['high']:+.3f}] {gaps[b][pair]['share_a_ahead']:.1%}" for b in BLOCKS))
    print(f"  shipped minus sold-at at 95%, block 1: [{gaps['95']['low']:+.4f}, {gaps['95']['high']:+.4f}]")
    print("  widths: " + "; ".join(f"{k} " + ", ".join(f"{b} {w:.3f}" for b, w in widths[str(b)].items()) for b in BLOCKS for k in [str(b)]))
    print("  gap autocorrelation: " + "; ".join(f"{k} " + ", ".join(f"{kk} {vv:+.3f}" for kk, vv in v.items()) for k, v in autocorr.items()))
    print("Tape check against spread_cost_study.json: " + "; ".join(
        f"{a} pnl {v['max_abs_diff_pnl']:.1e}, unit cost {v['max_abs_diff_unit_cost']:.1e}, re-marks {'equal' if v['remarks_equal'] else 'DIFFER'}"
        for a, v in agree.items()))

    scored = verdicts(frame, by_th, breakeven, held_stats, sale, linearity, one_scale_gap_diff, gaps, move_stats, spike_share)
    print("\nPredictions, scored:")
    for v in scored:
        print(f"  [{'held' if v['held'] else 'FAILED'}] {v['claim']}\n         measured: {v['measured']}")

    key = lambda x: f"{x:g}"  # noqa: E731
    with open(OUT, "w") as fh:
        json.dump({"n": int(len(frame)), "from": str(frame.index[0].date()), "to": str(frame.index[-1].date()),
                   "tape_end": TAPE_END, "thresholds": list(THRESHOLDS), "held_thresholds": list(HELD_THRESHOLDS),
                   "held_arm": HELD_ARM, "sale_spreads": list(SALE_SPREADS), "spreads": list(SPREADS), "blocks": list(BLOCKS),
                   "moves": move_stats,
                   "by_threshold": {key(th): by_th[th] for th in THRESHOLDS},
                   "breakeven": {key(th): breakeven[th] for th in THRESHOLDS},
                   "arms_at_spread": {key(th): {f"{s:.2f}": {a: {k: float(v) for k, v in stats_th[th][s][a].items()} for a in ARMS}
                                               for s in SPREADS} for th in THRESHOLDS},
                   "gap_at_0.10_block_3": {key(th): gaps_th[th] for th in THRESHOLDS},
                   "spike_share": {key(th): spike_share[th] for th in THRESHOLDS},
                   "held": {key(th): {k: (v if not isinstance(v, dict) else v) for k, v in held_stats[th].items()} for th in HELD_THRESHOLDS},
                   "sale": {"breakeven": sale, "premium_mean": float(frame["premium"].mean()),
                            "vega_per_vol_point": float(frame["sale_vega"].mean()), "linearity_error_at_1": linearity,
                            "ratio_to_shipped_remark_breakeven": float(sale["on_mean"] / breakeven[0.0]["shipped"]["on_mean"]),
                            "arms": {key(s): {a: {k: float(v) for k, v in sale_stats[s][a].items()} for a in ARMS} for s in SALE_SPREADS},
                            "one_scale": {f"{s:.2f}": {a: {k: float(v) for k, v in one_scale[s][a].items()} for a in ARMS} for s in SPREADS},
                            "one_scale_max_gap_diff": one_scale_gap_diff},
                   "gaps": {str(b): {f"{p[0]} minus {p[1]}": gaps[b][p] for p in GAPS} for b in BLOCKS},
                   "gap_to_sold_at_95_block_1": gaps["95"], "gap_widths": widths, "gap_autocorr": autocorr,
                   "sharpe_band": {str(b): bands[b] for b in BLOCKS},
                   "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "level": BAND},
                   "tape_agreement": agree, "verdicts": scored,
                   "monthly": {a: [round(float(x), 5) for x in frame[a]] for a in ARMS},
                   "monthly_held": {key(th): [round(float(x), 5) for x in frame[f"held@{th:g}"]] for th in HELD_THRESHOLDS},
                   "monthly_unit_cost": {key(th): {a: [round(float(x), 5) for x in frame[f"{a}_unit_cost@{th:g}"]] for a in ARMS}
                                         for th in THRESHOLDS},
                   "monthly_remarks": {key(th): {a: [int(x) for x in frame[f"{a}_remarks@{th:g}"]] for a in ARMS} for th in THRESHOLDS},
                   "months": [f"{d:%Y-%m}" for d in frame.index]},
                  fh, indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
