"""A re-mark charged only when it moves the hedge, the sale's spread on the
same scale, and the plain bootstrap.

Own file for the same reason test_spread_cost_study.py is: test_sanity.py
is at the edge of its time budget. The one that runs the whole tape (eight
seconds) is at the end.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

from sleeves.volcarry import black_scholes as bs
from sleeves.volcarry.hedging_study import OPTION_SPREAD_VIX_ANCHOR, T_YEARS, half_spread_vol_pts
from sleeves.volcarry.remark_threshold_study import (ARMS, BLOCKS, HELD_ARM, HELD_THRESHOLDS, OUT, SALE_SPREADS,
                                                     THRESHOLDS, charge_on, frame_at_threshold, held_hedge_vols,
                                                     implied_delta_moves, pnl_at_sale_spread, premium_at_spread,
                                                     remark_days_over, sale_breakeven, sale_pnl_exact,
                                                     trade_with_thresholds, verdicts)
from sleeves.volcarry.spread_cost_study import (OUT as SPREAD_COST_OUT, remark_cost, remark_days,
                                                trade_with_remark_cost)


def test_the_results_file_exists_and_has_the_keys():
    assert os.path.exists(OUT)
    with open(OUT) as fh:
        saved = json.load(fh)
    for key in ("thresholds", "held_thresholds", "sale_spreads", "blocks", "moves", "by_threshold", "breakeven",
                "arms_at_spread", "gap_at_0.10_block_3", "spike_share", "held", "sale", "gaps",
                "gap_to_sold_at_95_block_1", "gap_widths", "gap_autocorr", "sharpe_band", "tape_agreement",
                "verdicts", "monthly", "monthly_held", "monthly_unit_cost", "monthly_remarks", "months"):
        assert key in saved, key
    assert saved["thresholds"] == list(THRESHOLDS) and saved["blocks"] == list(BLOCKS)
    assert set(saved["by_threshold"]["0"]) == set(ARMS) and set(saved["gaps"]) == {str(b) for b in BLOCKS}
    assert len(saved["verdicts"]) == 6 and all("held" in v and "measured" in v for v in saved["verdicts"])
    assert len(saved["monthly"]["shipped"]) == saved["n"] == len(saved["months"])
    # the sold-at arm never re-marks at any threshold, and a higher threshold never charges more
    for th in THRESHOLDS:
        assert saved["by_threshold"][f"{th:g}"]["sold-at"]["unit_cost"] == 0.0
    for a in ARMS:
        costs = [saved["by_threshold"][f"{th:g}"][a]["unit_cost"] for th in THRESHOLDS]
        assert all(x >= y for x, y in zip(costs, costs[1:])), a
    # the sale's spread is the same dollars off every arm, so no gap can move with it
    assert saved["sale"]["one_scale_max_gap_diff"] < 1e-9
    # every arm's zero-threshold column is spread_cost_study's
    assert all(v["max_abs_diff_pnl"] == 0.0 and v["max_abs_diff_unit_cost"] == 0.0 and v["remarks_equal"]
               for v in saved["tape_agreement"].values())


def _case(hold: bool):
    """A hand-built input to verdicts() on which every prediction holds, or
    (hold=False) every one fails."""
    idx = pd.to_datetime(["2020-02-03", "2020-03-02", "2020-04-01"])
    frame = pd.DataFrame(index=idx)
    for a in ARMS:
        frame[a] = [0.4, -2.7, 0.5]
        for th in THRESHOLDS:
            frame[f"{a}_unit_cost@{th:g}"] = 0.0
            frame[f"{a}_remarks@{th:g}"] = 0
    n = len(frame)
    by_th, breakeven, spike_share = {}, {}, {}
    for th in THRESHOLDS:
        cut = {0.0: 0.0, 0.001: 0.3, 0.0025: 0.5, 0.005: 0.6, 0.01: 0.85 if hold else 0.3, 0.02: 0.95 if hold else 0.5, 0.05: 0.99}[th]
        by_th[th] = {a: {"unit_cost": 0.0 if a == "sold-at" else 0.8 * (1 - cut), "remarks": 0 if a == "sold-at" else int(round(39 * (1 - cut))),
                         "march_unit_cost": 0.431 if (th == 0.0 or hold) else 0.0} for a in ARMS}
        be = {0.0: 0.011, 0.001: 0.016, 0.0025: 0.023, 0.005: 0.036, 0.01: 0.07 if hold else 0.02, 0.02: 0.2, 0.05: 2.0 if hold else 0.2}[th]
        breakeven[th] = {a: {"on_mean": be, "on_sharpe": be * 1.5} for a in ARMS if a != "sold-at"}
        spike_share[th] = 0.08 if (th == 0.0 or not hold) else 0.3
    for a in ARMS:
        if a == "sold-at":
            continue
        for th in THRESHOLDS:
            u = by_th[th][a]["unit_cost"]
            frame[f"{a}_unit_cost@{th:g}"] = [u, u, u] if hold or th > 0.005 else [10.0, 10.0, 10.0]
            frame[f"{a}_remarks@{th:g}"] = by_th[th][a]["remarks"] // n
    # a profitable tape, so sold-at's Sharpe sits under the held arm's 2.17 and shipped's over it; and at the
    # sale's 0.10 the shipped arm must be behind sold-at at 0.005 and below and ahead at 0.02 and above
    for a in ARMS:
        frame[a] = [0.4, -0.2, 0.5]
    frame[HELD_ARM] = [0.5, -0.1, 0.6]
    for th in THRESHOLDS:
        gap = {0.0: 3.0, 0.001: 2.5, 0.0025: 2.0, 0.005: 1.5, 0.01: 0.5, 0.02: 0.2 if hold else 2.0, 0.05: 0.1}[th]
        frame[f"{HELD_ARM}_unit_cost@{th:g}"] = [gap, gap, gap]
    held_stats = {th: {"remarks": 3.0 if th == 0.01 else 0.4, "std": 0.635 if hold else 0.7, "sharpe": 2.20 if hold else 2.5,
                       "march_2020": -2.698 if hold else -3.0} for th in HELD_THRESHOLDS}
    held_stats[0.05]["sharpe"] = 2.17 if hold else 9.0
    sale = {"on_mean": 3.1 if hold else 5.0, "on_sharpe_1": 1.7 if hold else 3.0}
    linearity = 0.001 if hold else 0.05
    one_scale = 1e-10 if hold else 1e-3

    def g(low, high, share):
        return {"low": low, "high": high, "zero_inside": low <= 0 <= high, "share_a_ahead": share}

    gaps = {b: {("shipped", "sold-at"): g(0.008, 0.140, 0.975), ("shipped", "sticky-plain"): g(-0.16, 0.18, 0.63),
                ("eight-capped", "sold-at"): g(0.03, 0.15, 0.99)} for b in BLOCKS}
    gaps[1] = {("shipped", "sold-at"): g(0.005, 0.145, 0.97) if hold else g(-0.02, 0.17, 0.93),
               ("shipped", "sticky-plain"): g(-0.15, 0.18, 0.63 if hold else 0.70),
               ("eight-capped", "sold-at"): g(0.03, 0.15, 0.99)}
    gaps["95"] = g(-0.001 if hold else -0.02, 0.16, 0.97)
    move_stats = {"median": 0.003 if hold else 0.02, "corr": -0.16 if hold else 0.5}
    return frame, by_th, breakeven, held_stats, sale, linearity, one_scale, gaps, move_stats, spike_share


def test_the_verdicts_score_a_hand_built_case_both_ways():
    held = verdicts(*_case(True))
    assert len(held) == 6 and all(v["held"] for v in held), [v["measured"] for v in held if not v["held"]]
    failed = verdicts(*_case(False))
    assert not any(v["held"] for v in failed), [v["claim"] for v in failed if v["held"]]
    assert all(isinstance(v["held"], bool) and v["claim"] and v["measured"] for v in held + failed)


def test_the_implied_move_is_the_delta_under_todays_mark_less_the_delta_under_yesterdays():
    S, K, r = 100.0, 100.0, 0.0
    path = np.array([100.0, 102.0, 97.0, 97.0, 103.0])
    time_left = T_YEARS - np.arange(4) * T_YEARS / 4
    vols = np.array([0.20, 0.20, 0.30, 0.30])
    moves = implied_delta_moves(path, K, time_left, vols, r)
    # the first day and the days the mark did not change are zero
    assert moves[0] == 0.0 and moves[1] == 0.0 and moves[3] == 0.0
    expected = abs(bs.delta("call", 97.0, K, time_left[2], r, 0.30) - bs.delta("call", 97.0, K, time_left[2], r, 0.20))
    assert moves[2] == pytest.approx(expected)
    assert expected > 0
    # a re-mark on a call far out of the money moves nothing, whatever the vol did
    far = implied_delta_moves(np.full(4, 60.0), K, time_left, vols, r)
    assert far[2] < 1e-6
    # the same vol change at the money moves the delta less than away from it
    near = implied_delta_moves(np.full(4, 100.0), K, time_left, vols, r)[2]
    away = implied_delta_moves(np.full(4, 96.0), K, time_left, vols, r)[2]
    assert near < away


def test_a_threshold_of_zero_is_the_last_sections_rule_and_a_higher_one_charges_a_subset():
    S, K, r = 100.0, 100.0, 0.0
    rng = np.random.default_rng(3)
    path = 100.0 * np.exp(np.cumsum(np.r_[0.0, rng.normal(0, 0.015, 20)]))
    time_left = T_YEARS - np.arange(20) * T_YEARS / 20
    vols = np.clip(0.2 + np.cumsum(np.r_[0.0, rng.normal(0, 0.01, 19)]), 0.05, 0.8)
    vols[7] = vols[6]
    moves = implied_delta_moves(path, K, time_left, vols, r)
    assert np.array_equal(remark_days_over(vols, moves, 0.0), remark_days(vols))
    assert not remark_days_over(vols, moves, 0.0)[7]
    last = remark_days_over(vols, moves, 0.0)
    for th in (0.001, 0.005, 0.02, 1.0):
        this = remark_days_over(vols, moves, th)
        assert not (this & ~last).any(), th
        last = this
    assert not remark_days_over(vols, moves, 1.0).any()
    # the charge on the zero-threshold days is remark_cost() to the cent, and on a subset it is smaller
    vix = np.full(20, 20.0)
    full, n_full = charge_on(remark_days_over(vols, moves, 0.0), path, K, time_left, vols, vix, 1.0, None, r)
    theirs = remark_cost(path, K, time_left, vols, vix, 1.0, None, r)
    assert (full, n_full) == pytest.approx(theirs)
    some, n_some = charge_on(remark_days_over(vols, moves, 0.005), path, K, time_left, vols, vix, 1.0, None, r)
    assert n_some < n_full and 0.0 <= some < full
    assert charge_on(np.zeros(20, dtype=bool), path, K, time_left, vols, vix) == (0.0, 0)


def test_the_held_arm_keeps_the_mark_it_paid_for_until_the_move_is_over_the_threshold():
    K, r = 100.0, 0.0
    path = np.array([100.0, 99.0, 98.0, 96.0, 95.0, 94.0])
    time_left = T_YEARS - np.arange(5) * T_YEARS / 5
    vols = np.array([0.20, 0.21, 0.22, 0.30, 0.31])
    # a threshold nothing clears: the first mark is held all month
    assert np.array_equal(held_hedge_vols(path, K, time_left, vols, 1.0, r), np.full(5, 0.20))
    # a threshold everything clears: the arm's own vols
    assert np.array_equal(held_hedge_vols(path, K, time_left, vols, 0.0, r), vols)
    # the move is measured from the mark actually held, not from yesterday's
    from_held = [abs(bs.delta("call", path[t], K, time_left[t], r, vols[t]) - bs.delta("call", path[t], K, time_left[t], r, 0.20))
                 for t in (1, 2, 3)]
    th = max(from_held[:2]) * 1.01
    assert from_held[2] > th
    held = held_hedge_vols(path, K, time_left, vols, th, r)
    # the small marks on days 1 and 2 are refused, the jump to 0.30 on day 3 is taken
    assert held[0] == held[1] == held[2] == 0.20 and held[3] == 0.30
    # every vol it hedges at is one the underlying arm took on that day or before
    for t in range(5):
        assert held[t] in vols[:t + 1]
    # a held mark can be re-marked later even by a move that from yesterday's mark would be too small:
    # three refused half-steps add up to one step from the mark actually held
    steps = np.array([0.20, 0.205, 0.21, 0.215, 0.22])
    flat = np.full(5, 96.0)
    one = implied_delta_moves(flat, K, time_left, steps, r)[1]
    held2 = held_hedge_vols(flat, K, time_left, steps, one * 2.5, r)
    assert held2[1] == 0.20 and held2[2] == 0.20 and held2[3] == 0.215


def test_the_sales_spread_is_the_same_dollars_off_every_arm_and_the_premium_is_what_the_call_sells_for():
    rng = np.random.default_rng(11)
    idx = pd.bdate_range("2020-02-03", periods=22)
    spy = pd.Series(300.0 * np.exp(np.cumsum(np.r_[0.0, rng.normal(0, 0.02, 21)])), index=idx)
    vix = pd.Series(np.clip(20.0 + np.cumsum(np.r_[0.0, rng.normal(0, 2.0, 21)]), 10.0, 60.0), index=idx)
    window = pd.DataFrame({"spy": spy, "vix": vix})
    row = trade_with_thresholds(window)
    theirs = trade_with_remark_cost(window)
    for a in ARMS:
        assert row[a] == theirs[a], a
        assert row[f"{a}_unit_cost@0"] == theirs[f"{a}_unit_cost"] and row[f"{a}_remarks@0"] == theirs[f"{a}_remarks"]
    # the premium at the tape's own 0.10 is the call's price at the sold-at vol, per $100
    vix0 = float(vix.iloc[0])
    sold_at = vix0 / 100.0 - half_spread_vol_pts(vix0, 0.10, OPTION_SPREAD_VIX_ANCHOR) / 100.0
    assert row["premium"] == pytest.approx(bs.price("call", spy.iloc[0], spy.iloc[0], T_YEARS, 0.0, sold_at) * 100 / spy.iloc[0])
    assert row["premium@0"] > row["premium@0.1"] > row["premium@1"] > row["premium@4"]
    # a wider sale spread shifts every arm by the premium difference, exactly, so the gaps do not move
    frame = pd.DataFrame([row]).set_index("date")
    at = pnl_at_sale_spread(frame, 1.0)
    shift = row["premium@1"] - row["premium@0.1"]
    for a in ARMS:
        assert at[a].iloc[0] == pytest.approx(row[a] + shift)
    assert at["shipped"].iloc[0] - at["sold-at"].iloc[0] == pytest.approx(row["shipped"] - row["sold-at"])
    # the exact re-pricing agrees with the saved premiums on the grid, and the zero point is the tape itself
    exact = sale_pnl_exact(frame, 1.0)
    assert exact.iloc[0] == pytest.approx(at["sold-at"].iloc[0], abs=1e-9)
    assert sale_pnl_exact(frame, 0.10).iloc[0] == pytest.approx(row["sold-at"], abs=1e-12)
    assert premium_at_spread(window, 0.10) == pytest.approx(row["premium"])
    # the held arm at a threshold nothing clears is the sold-at hedge vol all month: its P&L is the capped arm's
    # only when the cap never binds, so just check it is a number and its re-marks are none
    assert row["held_remarks@0.05"] <= row["shipped_remarks@0"] and np.isfinite(row["held@0.05"])
    # the frame_at_threshold columns are what spread_cost_study's helpers read
    at_th = frame_at_threshold(frame, 0.01)
    assert set(at_th.columns) >= {f"{a}_unit_cost" for a in ARMS} | set(ARMS)
    assert at_th["shipped_unit_cost"].iloc[0] == row["shipped_unit_cost@0.01"]


def test_the_sale_breakeven_is_where_the_mean_is_zero_and_the_sharpe_is_one():
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2010-01-01", periods=60, freq="MS")
    frame = pd.DataFrame({"implied": rng.uniform(0.12, 0.35, 60), "sold-at": rng.normal(0.4, 0.5, 60)}, index=idx)
    be = sale_breakeven(frame)
    assert sale_pnl_exact(frame, be["on_mean"]).mean() == pytest.approx(0.0, abs=1e-9)
    at = sale_pnl_exact(frame, be["on_sharpe_1"])
    assert at.mean() / at.std(ddof=1) * np.sqrt(12) == pytest.approx(1.0, abs=1e-9)
    assert 0.0 < be["on_sharpe_1"] < be["on_mean"]


def test_the_default_run_reproduces_the_shipped_arm_and_the_last_sections_unit_costs_to_the_fifth_decimal():
    from sleeves.volcarry.hedging_study import DAILY_CACHE, load, months
    from sleeves.volcarry.sticky_study import TAPE_END
    if not os.path.exists(DAILY_CACHE):
        pytest.skip("no cached tape")
    with open(SPREAD_COST_OUT) as fh:
        last = json.load(fh)
    with open(OUT) as fh:
        saved = json.load(fh)
    frame = pd.DataFrame([trade_with_thresholds(w) for w in months(load(end=TAPE_END, cache=DAILY_CACHE))]).set_index("date")
    assert len(frame) == last["n"] == saved["n"]
    assert frame["shipped"].std(ddof=1) == pytest.approx(0.63477, abs=5e-6)
    assert frame.loc["2020-03", "shipped"].iloc[0] == pytest.approx(-2.69806, abs=5e-6)
    for a in ARMS:
        assert np.abs(np.round(frame[a].to_numpy(), 5) - np.asarray(last["monthly"][a])).max() == 0.0, a
        assert np.abs(np.round(frame[f"{a}_unit_cost@0"].to_numpy(), 5) - np.asarray(last["monthly_unit_cost"][a])).max() == 0.0, a
        assert np.array_equal(frame[f"{a}_remarks@0"].to_numpy(), last["monthly_remarks"][a]), a
    # the saved file's zero-threshold breakeven and block-3 gap are the last section's to the digit
    assert saved["breakeven"]["0"]["shipped"]["on_mean"] == pytest.approx(last["breakeven"]["shipped"]["on_mean"], abs=1e-12)
    assert saved["gaps"]["3"]["shipped minus sold-at"]["low"] == pytest.approx(last["gaps"]["0.00"]["3"]["shipped minus sold-at"]["low"], abs=1e-12)
    # and March 2020's five re-marks all moved the delta by under 0.0025: the whole 0.431 was for marks that did nothing
    march = frame.loc["2020-03"].iloc[0]
    assert march["shipped_remarks@0"] == 5 and march["shipped_remarks@0.0025"] == 0
    assert march["shipped_unit_cost@0"] == pytest.approx(saved["by_threshold"]["0"]["shipped"]["march_unit_cost"], abs=1e-9)
