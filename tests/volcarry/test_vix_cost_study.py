"""The stock cost scaled with VIX; the re-mark's ticket split from the
re-hedge's; the held plain arm between 0.02 and 0.05; the bands on a
second seed.

Own file for the same reason the last three are. The one that runs the
whole tape (fifteen seconds) is at the end.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

from sleeves.volcarry import black_scholes as bs
from sleeves.volcarry.boundary_study import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, block_bootstrap_sharpes, gap_band
from sleeves.volcarry.hedging import delta_hedge
from sleeves.volcarry.hedging_study import T_YEARS
from sleeves.volcarry.remark_threshold_study import HELD_THRESHOLDS
from sleeves.volcarry.spread_cost_study import ARMS, GAPS, pnl_at_spread
from sleeves.volcarry.stock_cost_study import (BLOCKS, OTHER_SEEDS, OUT as STOCK_OUT, breakeven_bps, remark_stock_unit_cost,
                                               stock_unit_cost, trade_with_stock_cost)
from sleeves.volcarry.vix_cost_study import (COSTS, FINE_THRESHOLDS, HELD_BASE, K_BPS, OUT, REPEATED_THRESHOLDS, SECOND_SEED,
                                             SEEDS, VIX_COST_ANCHOR, cost_frame, first_threshold_without,
                                             ticket_turnover_by_day, trade_with_vix_cost, turnover_by_day, unit_costs,
                                             verdicts, vix_bps)


def test_the_results_file_exists_and_has_the_keys():
    assert os.path.exists(OUT)
    with open(OUT) as fh:
        saved = json.load(fh)
    for key in ("vix_cost_anchor", "k_bps", "costs", "fine_thresholds", "blocks", "seeds", "units", "remark_stock_unit",
                "spot_unit", "vol_unit_cost", "two_minus_one", "extra_over_sold_at", "turnover_weighted_vix", "arms_at_k",
                "ranking_at_k", "breakeven_bps", "mean_zero_bps", "bps_per_hundredth_vol_pt", "gap_to_sold_at_at_k",
                "bands_at_k_block_3", "landing", "march_2020_at_k", "spike_share_of_cost", "checks", "plain", "held",
                "march_2020_remarks_by_threshold", "march_2020_first_threshold_without", "gaps", "gap_to_sold_at_95",
                "sharpe_band", "gap_widths_by_seed", "gaps_by_seed", "across_seeds", "zero_inside_count", "tape_agreement",
                "verdicts", "monthly", "monthly_units", "monthly_held", "monthly_held_remarks", "monthly_vix_mean", "months"):
        assert key in saved, key
    assert saved["vix_cost_anchor"] == VIX_COST_ANCHOR and saved["k_bps"] == list(K_BPS) and saved["costs"] == list(COSTS)
    assert saved["fine_thresholds"] == list(FINE_THRESHOLDS) and saved["blocks"] == list(BLOCKS) and saved["seeds"] == list(SEEDS)
    assert set(saved["gaps"]) == {str(BOOTSTRAP_SEED), str(SECOND_SEED)} and set(saved["gaps_by_seed"]) == {str(s) for s in SEEDS}
    assert len(saved["verdicts"]) == 7 and all("held" in v and "measured" in v for v in saved["verdicts"])
    assert len(saved["monthly"]["shipped"]) == saved["n"] == len(saved["months"]) == len(saved["monthly_vix_mean"])
    # two tickets never trade less than one, and the sold-at arm, which re-marks nothing, trades the same on both
    for a in ARMS:
        assert saved["units"]["two"][a] >= saved["units"]["flat"][a] - 1e-12, a
        assert saved["units"]["two_vix"][a] >= saved["units"]["vix"][a] - 1e-12, a
    assert saved["units"]["two"]["sold-at"] == pytest.approx(saved["units"]["flat"]["sold-at"], abs=1e-12)
    assert saved["remark_stock_unit"]["sold-at"] == 0.0 and saved["two_minus_one"]["sold-at"] == pytest.approx(0.0, abs=1e-12)
    # on every cost a higher k never helps, and the P&L at k is the zero-cost P&L less k times the unit
    for c in COSTS:
        for a in ARMS:
            means = [saved["arms_at_k"][c][f"{k:g}"][a]["mean"] for k in K_BPS]
            assert all(x > y for x, y in zip(means, means[1:])), (c, a)
            assert saved["arms_at_k"][c]["5"][a]["mean"] == pytest.approx(saved["arms_at_k"][c]["0"][a]["mean"] - 5 * saved["units"][c][a], abs=1e-9)
    assert saved["checks"]["linearity_max"] < 1e-9 and saved["checks"]["rebuilt_max"] < 1e-12 and saved["checks"]["netting_max"] < 1e-9
    # every pre-existing number is the last section's to the digit
    agree = saved["tape_agreement"]
    assert all(agree[a]["max_abs_diff_pnl"] == 0.0 and agree[a]["max_abs_diff_flat_unit"] == 0.0
               and agree[a]["max_abs_diff_remark_stock"] == 0.0 for a in ARMS)
    assert all(v["max_abs_diff_pnl"] == 0.0 and v["remarks_equal"] for v in agree["held"].values())
    assert set(agree["held"]) == {f"{th:g}" for th in REPEATED_THRESHOLDS}
    assert all(v == 0.0 for v in agree["gaps_seed_0"].values()) and set(agree["gaps_seed_0"]) == {str(b) for b in BLOCKS}
    assert all(v == 0.0 for v in agree["widths_other_seeds"].values())
    for k, v in agree["pinned"].items():
        assert v["mine"] == pytest.approx(v["saved"], abs=1e-12), k
    # the seed count with zero inside is a count over the nine seeds
    assert all(0 <= saved["zero_inside_count"][str(b)] <= len(SEEDS) for b in BLOCKS)


def test_the_pinned_numbers_are_the_last_sections_to_the_digit():
    with open(OUT) as fh:
        saved = json.load(fh)
    with open(STOCK_OUT) as fh:
        last = json.load(fh)
    pinned = saved["tape_agreement"]["pinned"]
    assert pinned["stock_unit_shipped"]["mine"] == last["stock_unit"]["shipped"] == pytest.approx(0.023910, abs=5e-7)
    assert pinned["breakeven_bps_shipped_on_mean"]["mine"] == last["breakeven_bps"]["shipped"]["on_mean"] == pytest.approx(18.147, abs=5e-4)
    assert pinned["march_2020_shares"]["mine"] == last["landing"]["march_2020_shares"] == pytest.approx(1.7000, abs=5e-5)
    assert pinned["shares_a_month"]["mine"] == last["landing"]["shares_a_month"]["shipped"] == pytest.approx(2.3675, abs=5e-5)
    assert pinned["block_2_width"]["mine"] == last["gap_widths"]["2"]["shipped minus sold-at"] == pytest.approx(0.1348, abs=5e-5)
    # seed 0's bands at every block, and seeds 1 to 8 at blocks 2 and 3, are the saved file's
    for b in BLOCKS:
        for p in GAPS:
            k = f"{p[0]} minus {p[1]}"
            assert saved["gaps"]["0"][str(b)][k] == last["gaps"][str(b)][k], (b, k)
    for b in ("2", "3"):
        mine = [saved["gap_widths_by_seed"][str(sd)][b]["shipped minus sold-at"] for sd in OTHER_SEEDS]
        assert mine == pytest.approx(last["gap_width_other_seeds"][b]["widths"], abs=1e-12)
    # the flat rows are the last section's arms at the same bps
    for k in ("1", "2", "5"):
        for a in ARMS:
            assert saved["arms_at_k"]["flat"][k][a]["sharpe"] == pytest.approx(last["arms_at_bps"][k][a]["sharpe"], abs=1e-12)
    assert saved["held"]["0.02"]["sharpe"] == pytest.approx(last["held"][HELD_BASE]["0.02"]["sharpe"], abs=1e-12)
    assert saved["held"]["0.05"]["march_2020"] == pytest.approx(last["held"][HELD_BASE]["0.05"]["march_2020"], abs=1e-12)


def _measured(hold: bool) -> dict:
    """A hand-built input to verdicts() on which every prediction holds, or
    (hold=False) every one fails."""
    no_cost = ["eight-capped", "shipped", "capped", "sticky-plain", "sold-at"]
    fine = {}
    for i, th in enumerate(FINE_THRESHOLDS):
        fine[th] = {"remarks": 2.6 - 0.3 * i if hold else 2.6, "sharpe": 2.16 if hold else 2.05, "march_2020": -3.2, "march_remarks": 3}
    if hold:
        fine[0.025]["march_2020"] = -3.3
        for th in (0.03, 0.035):
            fine[th]["march_2020"] = -3.3
        for th in (0.04, 0.045, 0.05):
            fine[th]["march_2020"] = -2.697
            fine[th]["march_remarks"] = 0
    widths = {}
    for sd in (BOOTSTRAP_SEED, SECOND_SEED):
        widths[sd] = {b: {"shipped minus sold-at": {1: 0.152, 2: 0.135, 3: 0.132, 6: 0.134, 12: 0.129}[b] + (0.001 if sd else 0.0),
                          "eight-capped minus sold-at": {1: 0.132, 2: 0.125, 3: 0.120, 6: 0.113, 12: 0.097}[b],
                          "shipped minus sticky-plain": 0.34} for b in BLOCKS}
    if not hold:
        widths[SECOND_SEED][1]["shipped minus sold-at"] = 0.170
        widths[SECOND_SEED][12]["eight-capped minus sold-at"] = 0.130
    return {"vix_unit": {"shipped": 0.0232 if hold else 0.030, "sold-at": 0.0227}, "flat_unit": {"shipped": 0.0239, "sold-at": 0.0234},
            "be_vix": {"on_mean": 18.5 if hold else 30.0, "on_sharpe": 18.0}, "mean_zero_k": {"shipped": 17.3 if hold else 25.0},
            "corr_vix": 0.8 if hold else 0.1, "corr_pnl": -0.1 if hold else 0.2, "spike_ratio": 1.5 if hold else 0.8,
            "march_vix_unit": 0.048 if hold else 0.0161, "march_flat_unit": 0.0161,
            "march_at_0": -2.698, "march_at_5": -2.90 if hold else -2.71, "std_at_5": 0.636 if hold else 0.62,
            "gap_at": {k: (0.065 if hold else 0.03) - 0.004 * k for k in K_BPS},
            "band_at": {k: {"low": (0.005 if k < 5 else -0.01) if hold else -0.01, "high": 0.13,
                            "zero_inside": (k >= 5) if hold else True, "share_a_ahead": 0.92 if hold else 0.80} for k in K_BPS},
            "ranking": {k: list(no_cost) if hold else list(reversed(no_cost)) for k in K_BPS},
            "two_minus_one": 0.00035 if hold else 0.0001, "remark_stock": 0.00083, "two_extra": 0.00084 if hold else 0.0005,
            "be_two": {"on_mean": 10.7 if hold else 18.0, "on_sharpe": 11.6}, "bps_per_hundredth_two": 9.8 if hold else 17.0,
            "held_fine": fine, "march_first_none": 0.04 if hold else 0.05, "sold_at_march": -2.697, "plain_sharpe": 2.166,
            "widths_seed": widths, "ahead_seed1_block3": 0.975 if hold else 0.99,
            "zero_inside_count": {b: ((1 if b == 1 else 0) if hold else 0) for b in BLOCKS}}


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
    vix_pts = np.clip(100.0 * vols[0] + np.cumsum(np.r_[0.0, rng.normal(0, 1.5, n)]), 9.0, 90.0)
    return path, time_left, vols, vix_pts


def _hedge_with_daily_bps(path, K, sigma_implied, hedge_vols, bps_by_day):
    """delta_hedge()'s loop with the bps allowed to differ by day, the rate
    at zero: the reference a dot product has to match."""
    path = np.asarray(path, dtype=float)
    n = len(path) - 1
    vols = np.broadcast_to(np.asarray(hedge_vols, dtype=float), (n,))
    dt = T_YEARS / n
    cash = bs.price("call", path[0], K, T_YEARS, 0.0, sigma_implied)
    shares = 0.0
    costs = 0.0
    for t in range(n):
        d = bs.delta("call", path[t], K, max(T_YEARS - t * dt, 1e-12), 0.0, vols[t])
        trade = d - shares
        cost = abs(trade) * path[t] * bps_by_day[t] / 10_000
        cash -= trade * path[t] + cost
        costs += cost
        shares = d
    cost = abs(shares) * path[-1] * bps_by_day[n] / 10_000
    costs += cost
    cash += shares * path[-1] - cost
    return float(cash - max(path[-1] - K, 0.0)), float(costs)


def test_the_turnover_by_day_rebuilds_the_hedges_cost_and_a_day_varying_bps_is_the_dot_product():
    path, time_left, vols, vix_pts = _month()
    K = 100.0
    at_one = delta_hedge(path, K, T_YEARS, 0.0, 0.2, sigma_hedge=vols, cost_bps=1.0)
    by_day = turnover_by_day(path, at_one["deltas"])
    assert len(by_day) == len(path) and (by_day >= 0).all()
    assert by_day.sum() / 10_000.0 == pytest.approx(at_one["costs"], rel=1e-12)
    # the first entry is the first hedge and the last the liquidation
    d0 = bs.delta("call", path[0], K, T_YEARS, 0.0, vols[0])
    assert by_day[0] == pytest.approx(d0 * path[0]) and by_day[-1] == pytest.approx(abs(at_one["deltas"][-1]) * path[-1])
    # a flat bps is delta_hedge's own cost, and a VIX-scaled one is the reference loop's, both to the last digit
    for b in (0.5, 5.0):
        assert by_day.sum() * b / 10_000.0 == pytest.approx(delta_hedge(path, K, T_YEARS, 0.0, 0.2, sigma_hedge=vols, cost_bps=b)["costs"], rel=1e-12)
    bps = 5.0 * vix_bps(vix_pts)
    pnl_ref, cost_ref = _hedge_with_daily_bps(path, K, 0.2, vols, bps)
    assert by_day @ bps / 10_000.0 == pytest.approx(cost_ref, rel=1e-12)
    zero = delta_hedge(path, K, T_YEARS, 0.0, 0.2, sigma_hedge=vols)["pnl"]
    assert zero - by_day @ bps / 10_000.0 == pytest.approx(pnl_ref, abs=1e-10)
    # VIX at the anchor on every day is one flat bp
    assert (vix_bps(np.full(len(path), VIX_COST_ANCHOR)) == 1.0).all()
    assert vix_bps(np.array([40.0, 10.0]), 20.0) == pytest.approx([2.0, 0.5])


def test_the_split_ticket_nets_to_the_hedges_trade_and_its_remark_part_is_the_implied_move():
    path, time_left, vols, _ = _month(seed=3)
    K = 100.0
    t = ticket_turnover_by_day(path, K, time_left, vols, 0.0)
    deltas = delta_hedge(path, K, T_YEARS, 0.0, 0.2, sigma_hedge=vols)["deltas"]
    assert np.abs(t["netted"] - turnover_by_day(path, deltas)).max() < 1e-9
    # two tickets never trade less than one, and the two parts sum to the split
    assert (t["split"] >= t["netted"] - 1e-12).all()
    assert np.abs(t["split"] - (t["spot"] + t["remark"])).max() < 1e-12
    # the re-mark part is the implied delta move times the spot: the last section's re-mark stock
    assert t["remark"].sum() / 10_000.0 == pytest.approx(remark_stock_unit_cost(path, K, time_left, vols, 0.0), rel=1e-9)
    assert t["remark"][0] == 0.0 and t["remark"][-1] == 0.0
    # a vol that never changes has no re-mark part, and its split is its netted
    one = ticket_turnover_by_day(path, K, time_left, np.full(21, 0.2), 0.0)
    assert (one["remark"] == 0.0).all() and np.abs(one["split"] - one["netted"]).max() < 1e-12
    # on a flat path a single re-mark pays exactly the move times the spot on its day, and nets against nothing but theta
    flat = np.full(22, 100.0)
    step = np.full(21, 0.2)
    step[10:] = 0.3
    s = ticket_turnover_by_day(flat, K, time_left, step, 0.0)
    d_hi = bs.delta("call", 100.0, K, time_left[10], 0.0, 0.3)
    d_lo = bs.delta("call", 100.0, K, time_left[10], 0.0, 0.2)
    assert s["remark"][10] == pytest.approx(abs(d_hi - d_lo) * 100.0, rel=1e-9)
    assert s["remark"].sum() == pytest.approx(s["remark"][10])


def test_the_unit_costs_are_the_last_sections_unit_at_a_flat_vix_and_scale_with_it():
    path, time_left, vols, vix_pts = _month(seed=5)
    K = 100.0
    u = unit_costs(path, K, 0.2, vols, vix_pts, time_left)
    st = stock_unit_cost(path, K, 0.2, vols)
    assert u["flat"] == st["unit"] and u["pnl"] == st["pnl"] and u["shares"] == st["shares"]
    assert u["flat_rebuilt"] == pytest.approx(u["flat"], rel=1e-12) and u["netting"] < 1e-9
    assert u["two"] >= u["flat"] and u["two_vix"] >= u["vix"]
    assert u["spot"] + u["remark"] == pytest.approx(u["two"], rel=1e-12)
    # VIX at the anchor every day is the flat unit; at twice the anchor it is twice
    at_anchor = unit_costs(path, K, 0.2, vols, np.full(22, VIX_COST_ANCHOR), time_left)
    assert at_anchor["vix"] == pytest.approx(u["flat"], rel=1e-12) and at_anchor["two_vix"] == pytest.approx(u["two"], rel=1e-12)
    twice = unit_costs(path, K, 0.2, vols, np.full(22, 2 * VIX_COST_ANCHOR), time_left)
    assert twice["vix"] == pytest.approx(2 * u["flat"], rel=1e-12)
    # the VIX unit is between the flat unit at the lowest and the highest VIX of the month
    assert u["flat"] * vix_pts.min() / VIX_COST_ANCHOR <= u["vix"] <= u["flat"] * vix_pts.max() / VIX_COST_ANCHOR


def test_one_month_is_the_last_sections_month_with_the_vix_and_ticket_units_added():
    rng = np.random.default_rng(11)
    idx = pd.bdate_range("2020-02-03", periods=22)
    spy = pd.Series(300.0 * np.exp(np.cumsum(np.r_[0.0, rng.normal(0, 0.02, 21)])), index=idx)
    vix = pd.Series(np.clip(20.0 + np.cumsum(np.r_[0.0, rng.normal(0, 2.0, 21)]), 10.0, 60.0), index=idx)
    window = pd.DataFrame({"spy": spy, "vix": vix})
    row = trade_with_vix_cost(window)
    theirs = trade_with_stock_cost(window)
    for a in ARMS:
        assert row[a] == theirs[a], a
        assert row[f"{a}_flat_unit"] == theirs[f"{a}_stock_unit"] and row[f"{a}_shares"] == theirs[f"{a}_shares"]
        assert row[f"{a}_remark_stock_unit"] == pytest.approx(theirs[f"{a}_remark_stock_unit"], rel=1e-9)
        assert row[f"{a}_unit_cost"] == theirs[f"{a}_unit_cost"] and row[f"{a}_remarks"] == theirs[f"{a}_remarks"]
        assert row[f"{a}_two_unit"] >= row[f"{a}_flat_unit"] - 1e-12 and row[f"{a}_vix_unit"] > 0
    for th in REPEATED_THRESHOLDS:
        assert row[f"held@{th:g}"] == theirs[f"held_{HELD_BASE}@{th:g}"], th
        assert row[f"held@{th:g}_remarks"] == theirs[f"held_{HELD_BASE}@{th:g}_remarks"]
    assert set(REPEATED_THRESHOLDS) <= set(HELD_THRESHOLDS)
    assert row["sold-at_two_unit"] == pytest.approx(row["sold-at_flat_unit"], abs=1e-12)
    assert row["stock_linearity"] < 1e-9 and row["rebuilt_max"] < 1e-12 and row["netting_max"] < 1e-9
    assert row["vix_mean"] == pytest.approx(vix.mean())
    # the held arm's re-marks fall with the threshold on the fine grid
    counts = [row[f"held@{th:g}_remarks"] for th in FINE_THRESHOLDS]
    assert counts[0] <= row[f"{HELD_BASE}_remarks"] and all(x >= y for x, y in zip(counts, counts[1:]))
    # cost_frame puts each unit where pnl_at_spread looks
    frame = pd.DataFrame([row]).set_index("date")
    for c in COSTS:
        at5 = pnl_at_spread(cost_frame(frame, c), 5.0)
        for a in ARMS:
            assert at5[a].iloc[0] == pytest.approx(row[a] - 5.0 * row[f"{a}_{c}_unit"])
    # the first threshold with no re-mark, and NaN when every one keeps one
    assert first_threshold_without({0.02: 3, 0.03: 1, 0.04: 0, 0.05: 0}) == 0.04
    assert np.isnan(first_threshold_without({0.02: 3, 0.05: 1}))


def test_the_default_run_reproduces_the_last_section_to_the_digit_and_the_vix_scale_is_the_flat_one_on_average():
    from sleeves.volcarry.hedging_study import DAILY_CACHE, load, months
    from sleeves.volcarry.sticky_study import TAPE_END
    if not os.path.exists(DAILY_CACHE):
        pytest.skip("no cached tape")
    with open(STOCK_OUT) as fh:
        last = json.load(fh)
    with open(OUT) as fh:
        saved = json.load(fh)
    frame = pd.DataFrame([trade_with_vix_cost(w) for w in months(load(end=TAPE_END, cache=DAILY_CACHE))]).set_index("date")
    assert len(frame) == last["n"] == saved["n"]
    # the pinned numbers: the shipped arm's std and March 2020, its turnover per bp, breakeven, shares, and the block-2 width
    assert frame["shipped"].std(ddof=1) == pytest.approx(0.63477, abs=5e-6)
    assert frame.loc["2020-03", "shipped"].iloc[0] == pytest.approx(-2.69806, abs=5e-6)
    assert frame["shipped_flat_unit"].mean() == pytest.approx(last["stock_unit"]["shipped"], abs=1e-12)
    assert breakeven_bps(cost_frame(frame, "flat"), "shipped")["on_mean"] == pytest.approx(last["breakeven_bps"]["shipped"]["on_mean"], abs=1e-9)
    assert frame.loc["2020-03", "shipped_shares"].iloc[0] == pytest.approx(last["landing"]["march_2020_shares"], abs=1e-12)
    assert frame["shipped_shares"].mean() == pytest.approx(last["landing"]["shares_a_month"]["shipped"], abs=1e-12)
    draws = block_bootstrap_sharpes(frame[list(ARMS)], ARMS, BOOTSTRAP_DRAWS, 2, BOOTSTRAP_SEED)
    g = gap_band(draws, "shipped", "sold-at")
    assert g["high"] - g["low"] == pytest.approx(last["gap_widths"]["2"]["shipped minus sold-at"], abs=1e-12)
    # every month of every arm, its flat unit and re-mark stock, and the held plain arm at 0.02 and 0.05
    for a in ARMS:
        assert np.abs(np.round(frame[a].to_numpy(), 5) - np.asarray(last["monthly"][a])).max() == 0.0, a
        assert np.abs(np.round(frame[f"{a}_flat_unit"].to_numpy(), 6) - np.asarray(last["monthly_stock_unit"][a])).max() == 0.0, a
        assert np.abs(np.round(frame[f"{a}_vix_unit"].to_numpy(), 6) - np.asarray(saved["monthly_units"]["vix"][a])).max() == 0.0, a
    for th in REPEATED_THRESHOLDS:
        assert np.abs(np.round(frame[f"held@{th:g}"].to_numpy(), 5) - np.asarray(last["monthly_held"][HELD_BASE][f"{th:g}"])).max() == 0.0, th
    for th in FINE_THRESHOLDS:
        assert np.array_equal(frame[f"held@{th:g}_remarks"].to_numpy(), saved["monthly_held_remarks"][f"{th:g}"]), th
    # the VIX scale is the flat scale on average: the turnover-weighted VIX is within a point of the tape's mean 19.7
    weighted = frame["shipped_vix_unit"].mean() / frame["shipped_flat_unit"].mean() * VIX_COST_ANCHOR
    assert weighted == pytest.approx(saved["turnover_weighted_vix"]["shipped"], abs=1e-9)
    assert abs(weighted - 19.7) < 1.0
    # and March 2020 pays more per k than per flat bp, because its VIX averaged over fifty
    assert frame.loc["2020-03", "shipped_vix_unit"].iloc[0] > 2.0 * frame.loc["2020-03", "shipped_flat_unit"].iloc[0]
    assert frame.loc["2020-03", "vix_mean"].iloc[0] > 50.0
