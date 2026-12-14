"""A vol spread on every re-mark, and the band at longer blocks.

The boundary tests at the end of test_sanity.py already take that file to
the edge of its time budget, so this section's tests sit here; the one
that runs the whole tape (two seconds) is at the end.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

from sleeves.volcarry import black_scholes as bs
from sleeves.volcarry.hedging_study import half_spread_vol_pts
from sleeves.volcarry.spread_cost_study import (ARMS, BLOCKS, OUT, SPREADS, breakeven_spreads, pnl_at_spread,
                                                remark_charge_pts, remark_cost, remark_days, sharpe,
                                                trade_with_remark_cost, verdicts)

BOUNDARY_OUT = "results/boundary_study.json"


def test_the_results_file_exists_and_has_the_keys():
    assert os.path.exists(OUT)
    with open(OUT) as fh:
        saved = json.load(fh)
    for key in ("spreads", "blocks", "remarks", "unit_cost", "arms", "march_2020", "sharpe_band", "gaps",
                "gap_to_sold_at_95", "breakeven", "tape_agreement", "verdicts", "monthly", "monthly_unit_cost",
                "monthly_remarks", "months"):
        assert key in saved, key
    assert saved["spreads"] == list(SPREADS) and saved["blocks"] == list(BLOCKS)
    assert set(saved["arms"]["0.00"]) == set(ARMS) and set(saved["gaps"]["0.00"]) == {str(b) for b in BLOCKS}
    assert len(saved["verdicts"]) == 6 and all("held" in v and "measured" in v for v in saved["verdicts"])
    assert len(saved["monthly"]["shipped"]) == saved["n"] == len(saved["months"])
    # the sold-at arm never re-marks, so it is the same at every spread
    assert all(saved["arms"][s]["sold-at"] == saved["arms"]["0.00"]["sold-at"] for s in saved["arms"])
    assert saved["remarks"]["sold-at"]["share_of_days"] == 0.0


def _case(hold: bool):
    """A hand-built input to verdicts() on which every prediction holds, or
    (hold=False) every one fails."""
    idx = pd.to_datetime(["2020-02-03", "2020-03-02", "2020-04-01"])
    frame = pd.DataFrame(index=idx)
    for a in ARMS:
        frame[a] = [0.4, -2.7, 0.5]
        frame[f"{a}_remarks"] = 20 if a == "sticky-plain" else (0 if a == "sold-at" else [13, 4, 13])
        frame[f"{a}_unit_cost"] = 0.0 if a == "sold-at" else [0.7, 0.4, 0.7]
    frame["sticky-plain_unit_cost"] = [0.8, 1.6, 0.8]
    if not hold:
        frame["shipped_remarks"] = [13, 5, 13]
        frame["sticky-plain_unit_cost"] = [1.5, 1.6, 1.5]
    shares = {"sold-at": 0.0, "capped": 0.6, "sticky-plain": 0.95, "shipped": 0.65 if hold else 0.5, "eight-capped": 0.62}
    sold = {"sharpe": 2.13, "mean": 0.39}
    arm = {0.05: {"sharpe": 2.00 if hold else 2.30, "mean": 0.36}, 0.10: {"sharpe": 1.80, "mean": 0.32},
           0.25: {"sharpe": 1.2, "mean": 0.20}, 0.50: {"sharpe": 0.0, "mean": -0.01}}
    stats = {s: {a: (sold if a == "sold-at" else arm[s]) for a in ARMS} for s in arm}
    breakeven = {a: {"on_mean": 0.011 if hold else 0.03, "on_sharpe": 0.018} for a in ("shipped", "eight-capped")}

    def g(low, high, share):
        return {"low": low, "high": high, "zero_inside": low <= 0 <= high, "share_a_ahead": share}

    gaps = {}
    for s in (0.0, 0.05, 0.25):
        gaps[s] = {}
        for b in BLOCKS:
            if s == 0.0:
                to_sold = g(-0.01, 0.14, 0.90) if (b == 12 and hold) else g(0.01, 0.14, 0.97)
                to_plain = g(-0.16, 0.18, 0.63)
            elif s == 0.05:
                to_sold, to_plain = g(-0.10, 0.02, 0.30), g(0.0, 0.3, 0.96)
            else:
                to_sold, to_plain = g(-1.17, -0.84, 0.0), g(0.5, 1.5, 1.0)
            gaps[s][b] = {("shipped", "sold-at"): to_sold, ("shipped", "sticky-plain"): to_plain,
                          ("eight-capped", "sold-at"): to_sold}
    return stats, frame, shares, breakeven, gaps


def test_the_verdicts_score_a_hand_built_case_both_ways():
    held = verdicts(*_case(True), n_days=63)
    assert len(held) == 6 and all(v["held"] for v in held), [v["measured"] for v in held if not v["held"]]
    failed = verdicts(*_case(False), n_days=63)
    assert not any(v["held"] for v in failed), [v["claim"] for v in failed if v["held"]]
    assert all(isinstance(v["held"], bool) and v["claim"] and v["measured"] for v in held + failed)


def test_a_re_mark_is_a_day_the_vol_differs_from_the_day_before_and_the_first_day_never_is():
    assert not remark_days(np.full(21, 0.2)).any()
    alternating = np.where(np.arange(21) % 2, 0.2, 0.3)
    out = remark_days(alternating)
    assert not out[0] and out[1:].all()
    # a move under the tolerance is the same mark, one over it is not
    vols = np.full(5, 0.2)
    vols[2] += 1e-12
    assert not remark_days(vols).any()
    vols[3] += 1e-6
    assert np.array_equal(remark_days(vols), [False, False, False, True, True])
    # the plain week on a capped arm: five days of VIX over the cap are one mark
    assert remark_days(np.r_[np.full(16, 0.2), np.full(5, 0.2)]).sum() == 0


def test_the_charge_is_the_sales_half_spread_day_by_day():
    vix = np.array([10.0, 17.5, 35.0, 80.0])
    out = remark_charge_pts(vix, 0.25, 17.5)
    assert np.allclose(out, [half_spread_vol_pts(v, 0.25, 17.5) for v in vix])
    assert out[1] == pytest.approx(0.25) and out[3] == pytest.approx(0.25 * 80 / 17.5)
    assert np.array_equal(remark_charge_pts(vix, 0.25, None), np.full(4, 0.25))


def test_one_re_mark_at_the_money_costs_its_vega_times_the_spread_and_a_far_out_one_costs_nothing():
    S, K, T, r = 100.0, 100.0, 10 / 252, 0.0
    path = np.full(4, S)
    time_left = T - np.arange(3) * T / 3
    vix = np.full(3, 20.0)
    vols = np.array([0.20, 0.20, 0.25])
    cost, n = remark_cost(path, K, time_left, vols, vix, 1.0, None, r)
    assert n == 1
    assert cost == pytest.approx(bs.vega(S, K, time_left[2], r, 0.25))
    # linear in the spread, and the anchor scales it by VIX over 17.5
    assert remark_cost(path, K, time_left, vols, vix, 0.5, None, r)[0] == pytest.approx(cost / 2)
    assert remark_cost(path, K, time_left, vols, vix, 1.0, 17.5, r)[0] == pytest.approx(cost * 20 / 17.5)
    # no re-mark, no cost; a re-mark on a call 40% out of the money is nil
    assert remark_cost(path, K, time_left, np.full(3, 0.2), vix, 1.0, None, r) == (0.0, 0)
    far = remark_cost(np.full(4, 60.0), K, time_left, vols, vix, 1.0, None, r)
    assert far[1] == 1 and far[0] < 1e-9


def test_the_zero_cost_arms_are_boundary_studys_and_the_pnl_at_a_spread_is_linear_in_it():
    from sleeves.volcarry.boundary_study import trade_boundary_ways
    rng = np.random.default_rng(11)
    idx = pd.bdate_range("2020-02-03", periods=22)
    spy = pd.Series(300.0 * np.exp(np.cumsum(np.r_[0.0, rng.normal(0, 0.02, 21)])), index=idx)
    vix = pd.Series(np.clip(20.0 + np.cumsum(np.r_[0.0, rng.normal(0, 2.0, 21)]), 10.0, 60.0), index=idx)
    window = pd.DataFrame({"spy": spy, "vix": vix})
    theirs = trade_boundary_ways(window)
    mine = trade_with_remark_cost(window)
    for a in ARMS:
        assert mine[a] == theirs[a], a
    assert mine["sold-at_remarks"] == 0 and mine["sold-at_unit_cost"] == 0.0
    # the pinned level moves on every day the index does, so the plain arm
    # re-marks on every day but the ones in its plain week where the clipped
    # VIX closed where it closed the day before
    assert mine["sticky-plain_remarks"] == 20 - int((np.diff(vix.to_numpy()[15:20]) == 0).sum())
    assert mine["sticky-plain_unit_cost"] > 0
    # the cap takes re-marks out and never adds one
    assert mine["shipped_remarks"] <= mine["sticky-plain_remarks"]
    frame = pd.DataFrame([mine]).set_index("date")
    at = pnl_at_spread(frame, 0.5)
    for a in ARMS:
        assert at[a].iloc[0] == pytest.approx(mine[a] - 0.5 * mine[f"{a}_unit_cost"])
    assert np.array_equal(pnl_at_spread(frame, 0.0)[list(ARMS)].to_numpy(), frame[list(ARMS)].to_numpy())
    # a flat tape: nothing moves, no arm re-marks, no arm pays
    flat = trade_with_remark_cost(pd.DataFrame({"spy": np.full(22, 300.0), "vix": np.full(22, 20.0)}, index=idx))
    assert all(flat[f"{a}_remarks"] == 0 and flat[f"{a}_unit_cost"] == 0.0 for a in ARMS)


def test_the_breakeven_on_the_mean_is_the_mean_gap_over_the_unit_cost_gap_and_the_sharpe_one_is_a_root():
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2010-01-01", periods=60, freq="MS")
    base = rng.normal(0.4, 0.6, 60)
    frame = pd.DataFrame({"sold-at": base, "sold-at_unit_cost": 0.0,
                          "arm": base + 0.03, "arm_unit_cost": rng.uniform(0.5, 1.5, 60)}, index=idx)
    be = breakeven_spreads(frame, "arm")
    assert be["on_mean"] == pytest.approx(0.03 / frame["arm_unit_cost"].mean())
    at = pnl_at_spread(frame, be["on_sharpe"], ("arm", "sold-at"))
    assert sharpe(at["arm"]) == pytest.approx(sharpe(at["sold-at"]), abs=1e-9)
    assert 0.0 < be["on_sharpe"]
    # an arm already behind has no breakeven
    frame["arm"] = base - 0.03
    behind = breakeven_spreads(frame, "arm")
    assert np.isnan(behind["on_sharpe"]) and behind["on_mean"] < 0


def test_the_default_run_reproduces_the_boundary_studys_shipped_arm_to_the_fifth_decimal():
    from sleeves.volcarry.hedging_study import DAILY_CACHE, load, months
    from sleeves.volcarry.sticky_study import TAPE_END
    if not os.path.exists(DAILY_CACHE):
        pytest.skip("no cached tape")
    with open(BOUNDARY_OUT) as fh:
        boundary = json.load(fh)
    with open(OUT) as fh:
        saved = json.load(fh)
    frame = pd.DataFrame([trade_with_remark_cost(w) for w in months(load(end=TAPE_END, cache=DAILY_CACHE))]).set_index("date")
    assert len(frame) == boundary["n"]
    assert frame["shipped"].std(ddof=1) == pytest.approx(boundary["arms"]["shipped"]["std"], abs=5e-6)
    assert frame["shipped"].std(ddof=1) == pytest.approx(0.63477, abs=5e-6)
    assert frame.loc["2020-03", "shipped"].iloc[0] == pytest.approx(-2.69806, abs=5e-6)
    mine = np.round(frame["shipped"].to_numpy(), 5)
    assert np.abs(mine - np.asarray(boundary["monthly"]["shipped"])).max() == 0.0
    # and the saved file's zero-spread column, bands and gap are that study's to the digit
    for k in ("mean", "std", "sharpe", "worst"):
        assert saved["arms"]["0.00"]["shipped"][k] == pytest.approx(boundary["arms"]["shipped"][k], abs=1e-12)
    gap = saved["gaps"]["0.00"]["3"]["shipped minus sold-at"]
    assert gap["low"] == pytest.approx(boundary["gap_to_shipped"]["sold-at"]["low"], abs=1e-12)
    assert gap["share_a_ahead"] == boundary["gap_to_shipped"]["sold-at"]["share_a_ahead"]
