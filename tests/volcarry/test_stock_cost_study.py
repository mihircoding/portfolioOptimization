"""The stock a re-mark trades, charged in basis points; the held arm on the
plain vols; the band at a block of two.

Own file for the same reason the last two are. The one that runs the
whole tape (twenty seconds) is at the end.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

from sleeves.volcarry import black_scholes as bs
from sleeves.volcarry.hedging import delta_hedge
from sleeves.volcarry.hedging_study import T_YEARS
from sleeves.volcarry.remark_threshold_study import (HELD_THRESHOLDS, OUT as THRESHOLD_OUT, implied_delta_moves,
                                                     trade_with_thresholds)
from sleeves.volcarry.spread_cost_study import ARMS, GAPS, pnl_at_spread, remark_days
from sleeves.volcarry.stock_cost_study import (BLOCKS, BPS, HELD_BASES, OUT, block_width_from_lag_one, breakeven_bps,
                                               remark_stock_unit_cost, stock_frame, stock_unit_cost,
                                               trade_with_stock_cost, verdicts)


def test_the_results_file_exists_and_has_the_keys():
    assert os.path.exists(OUT)
    with open(OUT) as fh:
        saved = json.load(fh)
    for key in ("bps", "held_bases", "held_thresholds", "blocks", "stock_unit", "remark_stock_unit", "vol_unit_cost",
                "arms_at_bps", "ranking_at_bps", "breakeven_bps", "breakeven_bps_remark_only", "mean_zero_bps",
                "bps_per_hundredth_vol_pt", "beside", "bands_at_bps_block_3", "landing", "base", "held",
                "held_bands_block_3", "gaps", "gap_to_sold_at_95", "gap_widths", "gap_widths_formula",
                "gap_autocorr_lag_1", "gap_width_other_seeds", "sharpe_band", "tape_agreement", "verdicts", "monthly", "monthly_stock_unit",
                "monthly_remark_stock_unit", "monthly_held", "monthly_held_remarks", "months"):
        assert key in saved, key
    assert saved["bps"] == list(BPS) and saved["blocks"] == list(BLOCKS) and saved["held_bases"] == list(HELD_BASES)
    assert set(saved["held"]) == set(HELD_BASES) and set(saved["gaps"]) == {str(b) for b in BLOCKS}
    assert len(saved["verdicts"]) == 7 and all("held" in v and "measured" in v for v in saved["verdicts"])
    assert len(saved["monthly"]["shipped"]) == saved["n"] == len(saved["months"])
    # the sold-at arm re-marks nothing, so its re-marks trade no stock; every other arm's do
    assert saved["remark_stock_unit"]["sold-at"] == 0.0
    assert all(saved["remark_stock_unit"][a] > 0 for a in ARMS if a != "sold-at")
    # a higher bps never helps any arm, and the P&L is linear in it to the last digit
    for a in ARMS:
        means = [saved["arms_at_bps"][f"{b:g}"][a]["mean"] for b in BPS]
        assert all(x > y for x, y in zip(means, means[1:])), a
        assert saved["arms_at_bps"]["5"][a]["mean"] == pytest.approx(saved["arms_at_bps"]["0"][a]["mean"] - 5 * saved["stock_unit"][a], abs=1e-9)
    assert saved["landing"]["linearity_max"] < 1e-9
    # every arm's zero-cost column, the held shipped arm and the bands at 1, 3, 6 and 12 are the last section's
    agree = saved["tape_agreement"]
    assert all(agree[a]["max_abs_diff_pnl"] == 0.0 and agree[a]["max_abs_diff_unit_cost"] == 0.0 and agree[a]["remarks_equal"] for a in ARMS)
    assert all(v == 0.0 for v in agree["held_shipped"].values()) and all(v == 0.0 for v in agree["gaps"].values())
    assert set(agree["gaps"]) == {"1", "3", "6", "12"}


def _measured(hold: bool) -> dict:
    """A hand-built input to verdicts() on which every prediction holds, or
    (hold=False) every one fails."""
    no_cost = ["eight-capped", "shipped", "capped", "sticky-plain", "sold-at"]
    held = {}
    for base in HELD_BASES:
        held[base] = {}
        for th in HELD_THRESHOLDS:
            held[base][th] = {"remarks": {"shipped": 3.0, "sticky-plain": 5.0, "capped": 2.5}[base],
                              "sharpe": {"shipped": 2.20, "sticky-plain": 2.17, "capped": 2.19}[base],
                              "std": {"shipped": 0.634, "sticky-plain": 0.650, "capped": 0.644}[base],
                              "march_2020": -3.2 if base == "sticky-plain" else -2.70,
                              "unit_cost": 0.3, "be_mean": 0.04}
    if not hold:
        held["sticky-plain"][0.01]["remarks"] = 2.0
        held["sticky-plain"][0.01]["march_2020"] = -2.7
        held["sticky-plain"][0.01]["unit_cost"] = 0.9
        held["capped"][0.01]["remarks"] = 6.0
    return {"remark_stock": {"sold-at": 0.0, "capped": 0.0006, "sticky-plain": 0.0025 if hold else 0.0012,
                             "shipped": 0.0008 if hold else 0.003, "eight-capped": 0.0007},
            "stock_unit": {"sold-at": 0.0234 if hold else 0.030, "capped": 0.0239, "sticky-plain": 0.0237,
                           "shipped": 0.0239, "eight-capped": 0.0239},
            "bps_per_hundredth": 10.0 if hold else 30.0,
            "be_bps": {"on_mean": 18.0 if hold else 2.0, "on_sharpe": 18.0},
            "gap_at": {b: (0.065 if hold else 0.03) - 0.004 * b for b in BPS},
            "band_at": {b: {"low": 0.005 if hold else -0.01, "high": 0.13, "zero_inside": not hold, "share_a_ahead": 0.97} for b in BPS},
            "ranking": {b: list(no_cost) if hold else list(reversed(no_cost)) for b in BPS},
            "corr_vix": 0.04 if hold else 0.7, "corr_pnl": -0.1 if hold else 0.2, "spike_ratio": 1.3 if hold else 0.8,
            "march_at_0": -2.698, "march_at_5": -2.78 if hold else -2.70, "std_at_5": 0.636 if hold else 0.63,
            "held": held, "capped_sharpe": 2.19,
            "width2": {"shipped minus sold-at": 0.140 if hold else 0.120, "shipped minus sticky-plain": 0.333 if hold else 0.35,
                       "eight-capped minus sold-at": 0.125},
            "ahead2": 0.965 if hold else 0.90}


def test_the_verdicts_score_a_hand_built_case_both_ways():
    held = verdicts(_measured(True))
    assert len(held) == 7 and all(v["held"] for v in held), [v["measured"] for v in held if not v["held"]]
    failed = verdicts(_measured(False))
    assert not any(v["held"] for v in failed), [v["claim"] for v in failed if v["held"]]
    assert all(isinstance(v["held"], bool) and v["claim"] and v["measured"] for v in held + failed)


def _month(seed: int = 7, n: int = 21):
    rng = np.random.default_rng(seed)
    path = 100.0 * np.exp(np.cumsum(np.r_[0.0, rng.normal(0, 0.012, n)]))
    time_left = T_YEARS - np.arange(n) * T_YEARS / n
    vols = np.clip(0.2 + np.cumsum(np.r_[0.0, rng.normal(0, 0.01, n - 1)]), 0.05, 0.8)
    return path, time_left, vols


def test_the_stock_unit_cost_is_the_turnover_at_one_bp_and_the_pnl_is_linear_in_the_bps():
    path, time_left, vols = _month()
    K = 100.0
    st = stock_unit_cost(path, K, 0.2, vols)
    # the unit is delta_hedge's own cost at one bp, and it is the dollar turnover over ten thousand
    at_one = delta_hedge(path, K, T_YEARS, 0.0, 0.2, sigma_hedge=vols, cost_bps=1.0)
    assert st["unit"] == at_one["costs"] and st["shares"] == at_one["shares_traded"]
    d = at_one["deltas"]
    trades = np.r_[d[0], np.diff(d)]
    turnover = float(np.sum(np.abs(trades) * path[:-1]) + abs(d[-1]) * path[-1])
    assert st["unit"] == pytest.approx(turnover / 10_000.0, rel=1e-12)
    # the zero-cost P&L is the plain hedge's, and at b bps it is that less b times the unit, exactly (the rate is zero)
    assert st["pnl"] == delta_hedge(path, K, T_YEARS, 0.0, 0.2, sigma_hedge=vols)["pnl"]
    for b in (0.5, 5.0, 20.0):
        at_b = delta_hedge(path, K, T_YEARS, 0.0, 0.2, sigma_hedge=vols, cost_bps=b)["pnl"]
        assert at_b == pytest.approx(st["pnl"] - b * st["unit"], abs=1e-10), b
    assert st["linearity"] < 1e-10
    # a hedge that never trades after the first day pays only the first hedge and the liquidation
    flat = np.full(22, 100.0)
    still = stock_unit_cost(flat, K, 0.2, 0.2)
    d0 = bs.delta("call", 100.0, K, T_YEARS, 0.0, 0.2)
    assert still["unit"] == pytest.approx(2 * d0 * 100.0 / 10_000.0, rel=1e-9)
    assert still["shares"] == pytest.approx(2 * d0)


def test_the_remark_stock_is_the_implied_move_times_spot_and_bounds_the_extra_turnover():
    path, time_left, vols = _month(seed=3)
    K = 100.0
    moves = implied_delta_moves(path, K, time_left, vols, 0.0)
    expected = float(np.sum(moves * path[:-1]) / 10_000.0)
    assert remark_stock_unit_cost(path, K, time_left, vols, 0.0) == pytest.approx(expected, rel=1e-12)
    assert expected > 0
    # a hedge vol that never changes re-marks nothing and its re-marks trade nothing
    assert remark_stock_unit_cost(path, K, time_left, np.full(21, 0.2), 0.0) == 0.0
    assert not remark_days(np.full(21, 0.2)).any()
    # the re-mark's trade and the spot move's trade add on the same day, so the extra turnover an arm pays over
    # the never-re-marked hedge is at most what its re-marks trade on their own (the triangle inequality), and can
    # be less, because a re-mark can cancel part of the spot move's trade
    fixed = stock_unit_cost(path, K, 0.2, np.full(21, vols[0]))
    marked = stock_unit_cost(path, K, 0.2, vols)
    assert marked["unit"] - fixed["unit"] <= expected + 1e-12
    # a single re-mark on an otherwise fixed vol, on a flat path, pays exactly the move times the spot
    one = np.full(21, 0.2)
    one[10:] = 0.3
    flat = np.full(22, 100.0)
    d_hi = bs.delta("call", 100.0, K, time_left[10], 0.0, 0.3)
    d_lo = bs.delta("call", 100.0, K, time_left[10], 0.0, 0.2)
    assert remark_stock_unit_cost(flat, K, time_left, one, 0.0) == pytest.approx(abs(d_hi - d_lo) * 100.0 / 10_000.0, rel=1e-9)


def test_the_breakeven_in_bps_is_where_the_arm_falls_to_sold_at_and_the_scan_finds_a_non_monotone_crossing():
    rng = np.random.default_rng(11)
    idx = pd.bdate_range("2010-01-01", periods=120, freq="MS")
    sold = rng.normal(0.4, 0.6, 120)
    frame = pd.DataFrame({"sold-at": sold, "sold-at_unit_cost": np.full(120, 0.023),
                          "arm": sold + rng.normal(0.01, 0.05, 120), "arm_unit_cost": np.full(120, 0.023) + rng.uniform(0.0, 0.001, 120)},
                         index=idx)
    s = lambda x: x.mean() / x.std(ddof=1) * np.sqrt(12)  # noqa: E731
    be = breakeven_bps(frame, "arm")
    at = pnl_at_spread(frame, be["on_mean"], ("arm", "sold-at"))
    assert at["arm"].mean() == pytest.approx(at["sold-at"].mean(), abs=1e-9)
    assert be["mean_gap"] == pytest.approx(float((frame["arm"] - frame["sold-at"]).mean()))
    if np.isfinite(be["on_sharpe"]):
        at_s = pnl_at_spread(frame, be["on_sharpe"], ("arm", "sold-at"))
        assert s(at_s["arm"]) == pytest.approx(s(at_s["sold-at"]), abs=1e-9)
    # an arm that trades no more stock than sold-at has no breakeven on the mean: no cost closes its gap
    same = frame.copy()
    same["arm_unit_cost"] = same["sold-at_unit_cost"]
    assert np.isnan(breakeven_bps(same, "arm")["on_mean"])
    # an arm already behind has none on the Sharpe either
    behind = frame.copy()
    behind["arm"] = behind["sold-at"] - 0.05
    assert np.isnan(breakeven_bps(behind, "arm")["on_sharpe"])
    # a crossing the old bracket would have missed: ahead at zero, behind at 10, ahead again at 200
    cross = pd.DataFrame({"sold-at": sold, "sold-at_unit_cost": np.full(120, 0.023),
                          "arm": sold + 0.02, "arm_unit_cost": np.full(120, 0.023) + 0.01 * (sold > 0)}, index=idx)
    g = lambda b: (lambda a: s(a["arm"]) - s(a["sold-at"]))(pnl_at_spread(cross, b, ("arm", "sold-at")))  # noqa: E731
    if g(0.0) > 0 > g(10.0) and g(200.0) > 0:
        bc = breakeven_bps(cross, "arm")
        assert 0.0 < bc["on_sharpe"] < 10.0
        assert g(bc["on_sharpe"]) == pytest.approx(0.0, abs=1e-9)


def test_the_block_width_formula_is_the_plain_width_at_a_block_of_one_and_moves_with_the_sign_of_rho():
    assert block_width_from_lag_one(0.15, -0.16, 1) == 0.15
    assert block_width_from_lag_one(0.15, 0.3, 1) == 0.15
    # negative rho narrows with the block, positive widens, and the limit is sqrt(1 + 2 rho)
    narrow = [block_width_from_lag_one(0.15, -0.16, b) for b in (1, 2, 3, 6, 12)]
    assert all(x > y for x, y in zip(narrow, narrow[1:]))
    wide = [block_width_from_lag_one(0.32, 0.07, b) for b in (1, 2, 3, 6, 12)]
    assert all(x < y for x, y in zip(wide, wide[1:]))
    assert block_width_from_lag_one(0.15, -0.16, 10_000) == pytest.approx(0.15 * np.sqrt(1 - 0.32), rel=1e-4)
    # at a block of two exactly half the lag-one covariance is kept
    assert block_width_from_lag_one(1.0, -0.2, 2) == pytest.approx(np.sqrt(0.8))
    assert block_width_from_lag_one(1.0, -0.6, 2) == pytest.approx(np.sqrt(0.4))
    # and the root is floored at zero rather than going complex
    assert block_width_from_lag_one(1.0, -0.6, 10_000) == 0.0


def test_one_month_is_the_last_sections_month_with_the_stock_added_and_the_held_arms_pay_less_than_their_bases():
    rng = np.random.default_rng(11)
    idx = pd.bdate_range("2020-02-03", periods=22)
    spy = pd.Series(300.0 * np.exp(np.cumsum(np.r_[0.0, rng.normal(0, 0.02, 21)])), index=idx)
    vix = pd.Series(np.clip(20.0 + np.cumsum(np.r_[0.0, rng.normal(0, 2.0, 21)]), 10.0, 60.0), index=idx)
    window = pd.DataFrame({"spy": spy, "vix": vix})
    row = trade_with_stock_cost(window)
    theirs = trade_with_thresholds(window)
    for a in ARMS:
        assert row[a] == theirs[a], a
        assert row[f"{a}_unit_cost"] == theirs[f"{a}_unit_cost@0"] and row[f"{a}_remarks"] == theirs[f"{a}_remarks@0"]
        assert row[f"{a}_stock_unit"] > 0 and np.isfinite(row[f"{a}_remark_stock_unit"])
    for th in HELD_THRESHOLDS:
        assert row[f"held_shipped@{th:g}"] == theirs[f"held@{th:g}"], th
        assert row[f"held_shipped@{th:g}_remarks"] == theirs[f"held_remarks@{th:g}"]
    assert row["sold-at_remark_stock_unit"] == 0.0 and row["sold-at_remarks"] == 0
    assert row["stock_linearity"] < 1e-9
    # the held arm never re-marks more than its base and never pays more for its re-marks, and the count falls with the threshold
    for base in HELD_BASES:
        counts = [row[f"held_{base}@{th:g}_remarks"] for th in HELD_THRESHOLDS]
        assert counts[0] <= row[f"{base}_remarks"] and all(x >= y for x, y in zip(counts, counts[1:])), base
        assert row[f"held_{base}@0.05_unit_cost"] <= row[f"{base}_unit_cost"]
    # stock_frame puts the turnover where pnl_at_spread looks, so b bps is the zero-cost month less b times it
    frame = pd.DataFrame([row]).set_index("date")
    at5 = pnl_at_spread(stock_frame(frame), 5.0)
    for a in ARMS:
        assert at5[a].iloc[0] == pytest.approx(row[a] - 5.0 * row[f"{a}_stock_unit"])


def test_the_default_run_reproduces_the_last_section_to_the_digit_and_the_stock_cost_is_the_first_studys():
    from sleeves.volcarry.hedging_study import DAILY_CACHE, load, months
    from sleeves.volcarry.sticky_study import TAPE_END
    if not os.path.exists(DAILY_CACHE):
        pytest.skip("no cached tape")
    with open(THRESHOLD_OUT) as fh:
        last = json.load(fh)
    with open(OUT) as fh:
        saved = json.load(fh)
    frame = pd.DataFrame([trade_with_stock_cost(w) for w in months(load(end=TAPE_END, cache=DAILY_CACHE))]).set_index("date")
    assert len(frame) == last["n"] == saved["n"]
    # the pinned numbers: the shipped arm's std and March 2020, and the held shipped arm at 0.01 against it
    assert frame["shipped"].std(ddof=1) == pytest.approx(0.63477, abs=5e-6)
    assert frame.loc["2020-03", "shipped"].iloc[0] == pytest.approx(-2.69806, abs=5e-6)
    held = frame["held_shipped@0.01"]
    assert held.mean() / held.std(ddof=1) * np.sqrt(12) == pytest.approx(2.205, abs=5e-4)
    assert frame["shipped"].mean() / frame["shipped"].std(ddof=1) * np.sqrt(12) == pytest.approx(2.201, abs=5e-4)
    for a in ARMS:
        assert np.abs(np.round(frame[a].to_numpy(), 5) - np.asarray(last["monthly"][a])).max() == 0.0, a
        assert np.abs(np.round(frame[f"{a}_unit_cost"].to_numpy(), 5) - np.asarray(last["monthly_unit_cost"]["0"][a])).max() == 0.0, a
        assert np.array_equal(frame[f"{a}_remarks"].to_numpy(), last["monthly_remarks"]["0"][a]), a
    for th in HELD_THRESHOLDS:
        assert np.abs(np.round(frame[f"held_shipped@{th:g}"].to_numpy(), 5) - np.asarray(last["monthly_held"][f"{th:g}"])).max() == 0.0, th
    # the saved bands at 1, 3, 6 and 12 are the last section's to the digit, and the block of two sits with them
    for b in ("1", "3", "6", "12"):
        for p in GAPS:
            k = f"{p[0]} minus {p[1]}"
            assert saved["gaps"][b][k]["low"] == pytest.approx(last["gaps"][b][k]["low"], abs=1e-12), (b, k)
            assert saved["gaps"][b][k]["share_a_ahead"] == last["gaps"][b][k]["share_a_ahead"], (b, k)
    assert "2" in saved["gaps"] and saved["gap_widths"]["2"]["shipped minus sold-at"] < saved["gap_widths"]["1"]["shipped minus sold-at"]
    # and the block-2 width is within what a seed moves it of the block-3 width
    other = saved["gap_width_other_seeds"]["2"]
    assert len(other["widths"]) == 8 and other["std"] == pytest.approx(float(np.std(other["widths"])))
    assert abs(saved["gap_widths"]["2"]["shipped minus sold-at"] - saved["gap_widths"]["3"]["shipped minus sold-at"]) < other["range"]
    # the sold-at hedge's stock cost is the first study's: a bp takes about 0.023 off the month
    assert frame["sold-at_stock_unit"].mean() == pytest.approx(saved["stock_unit"]["sold-at"], abs=1e-9)
    assert 0.020 < saved["stock_unit"]["sold-at"] < 0.026
