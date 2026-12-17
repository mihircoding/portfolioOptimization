"""Checks on timing_signal_study.py, which trades the reversal portfolio
on the share of the scan's spreads that are wide the day before.

What is checked is the machinery the section rests on: that the signals
are the share of pairs beyond a threshold, the mean |z| and the share of
pairs on, read over the pairs with a z-score; that the standardised value
and the trailing rank are read on a window ending on the day itself and
see nothing after it; that each sizing rule is the position it says; that
what a position trades is the portfolio's own rebalancing plus the whole
notional at every change, and the arm's numbers add up; that the
day-level sort and the IC read a planted relation; that the rank
stability reads a planted persistence and the block bootstrap brackets a
planted Sharpe; that the verdicts score a hand-built case both ways; and
that the loading-by-|z| tables and the scan ledger's numbers are the
entry-hedge section's saved ones to the digit.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sleeves.statarb import timing_signal_study as ts
from sleeves.statarb.scan import sharpe

RESULTS = Path(__file__).resolve().parents[2] / "sleeves" / "statarb" / "results"


def test_the_signals_are_read_over_the_pairs_with_a_zscore():
    z = np.array([[np.nan, np.nan, np.nan, np.nan],
                  [2.6, -0.4, np.nan, 1.0],
                  [-3.1, 2.4, 0.5, -2.6],
                  [0.1, 0.2, 0.3, 0.4]])
    share = ts.wide_share(z, 2.5)
    assert np.isnan(share[0]) and share[1:].tolist() == pytest.approx([1 / 3, 2 / 4, 0.0])
    assert ts.wide_share(z, 2.0)[2] == pytest.approx(3 / 4)
    mean = ts.mean_abs_z(z)
    assert np.isnan(mean[0]) and mean[1] == pytest.approx(4.0 / 3) and mean[3] == pytest.approx(0.25)
    lagged = np.array([[0, 0, 0, 0], [1, 0, -1, 0], [1, 1, 1, 1]])
    assert ts.share_on(lagged).tolist() == pytest.approx([0.0, 0.5, 1.0])


def test_the_standardised_value_and_the_rank_end_on_the_day_and_see_nothing_after_it():
    rng = np.random.default_rng(1)
    s = rng.normal(0, 1, 400)
    u = ts.standardise(s, window=100)
    rank = ts.rolling_rank(s, window=100)
    assert np.isnan(u[:99]).all() and np.isnan(rank[:99]).all()
    w = s[150:250]                                                   # the window ending on day 249
    assert u[249] == pytest.approx((s[249] - w.mean()) / w.std(ddof=1))
    assert rank[249] == pytest.approx((w <= s[249]).mean())
    assert rank[99:].min() >= 0.01 and rank[99:].max() <= 1.0        # the day itself is in its own window
    # nothing after the day moves it
    s2 = s.copy()
    s2[250:] += 10.0
    assert ts.standardise(s2, window=100)[249] == pytest.approx(u[249])
    assert ts.rolling_rank(s2, window=100)[249] == pytest.approx(rank[249])
    # a nan in the window leaves no rank
    s3 = s.copy()
    s3[200] = np.nan
    assert np.isnan(ts.rolling_rank(s3, window=100)[249]) and not np.isnan(ts.rolling_rank(s3, window=100)[300])


def test_each_rule_is_the_position_it_says():
    rng = np.random.default_rng(2)
    s = rng.normal(0, 1, 600)
    u = np.nan_to_num(ts.standardise(s, 250), nan=0.0)
    rank = np.nan_to_num(ts.rolling_rank(s, 250), nan=0.0)
    assert (ts.positions(s, "always", 250) == 1.0).all()
    assert (ts.positions(s, "sign", 250) == np.sign(u)).all()
    lin = ts.positions(s, "linear", 250, clip=1.5)
    assert (np.abs(lin) <= 1.5).all() and lin[300] == pytest.approx(np.clip(u[300], -1.5, 1.5))
    gate = ts.positions(s, "tercile", 250)
    assert set(np.unique(gate)) <= {0.0, 1.0} and (gate == (rank >= 2 / 3)).all()
    assert gate[249:].mean() == pytest.approx(1 / 3, abs=0.03)       # a third of the days, by construction
    rk = ts.positions(s, "rank", 250)
    assert (rk[249:] == 2 * rank[249:] - 1).all() and (rk[:249] == 0).all() and (np.abs(rk) <= 1).all()
    assert (ts.positions(s, "sign", 250)[:249] == 0).all()           # nothing before the window is full
    with pytest.raises(ValueError):
        ts.positions(s, "no such rule", 250)


def test_a_position_trades_the_portfolios_rebalancing_and_its_whole_notional_at_a_change():
    w = np.array([[0.5, -0.5, 0.0], [0.5, 0.0, -0.5], [0.5, 0.0, -0.5], [0.0, 0.5, -0.5]])
    own = np.abs(np.diff(w, axis=0, prepend=np.zeros((1, 3)))).sum(axis=1)    # the portfolio's own turnover
    assert ts.position_turnover(np.ones(4), w).tolist() == pytest.approx(own.tolist())
    p = np.array([1.0, 1.0, -1.0, 0.0])
    turn = ts.position_turnover(p, w)
    assert turn[2] == pytest.approx(2.0 * np.abs(w[2]).sum())                 # a flip trades the notional twice
    assert turn[3] == pytest.approx(np.abs(w[2]).sum())                       # going flat trades it once
    assert turn[1] == pytest.approx(own[1])
    idx = pd.bdate_range("2022-01-03", periods=4)
    f = np.array([0.01, -0.02, 0.01, 0.03])
    a = ts.arm_stats(p, f, turn, idx, cost_bps=5.0)
    assert a["gross_sum"] == pytest.approx(0.01 - 0.02 - 0.01)
    assert a["net_sum"] == pytest.approx(a["gross_sum"] - turn.sum() * 5e-4)
    assert a["hit_rate"] == pytest.approx(1 / 3) and a["share_days_on"] == pytest.approx(0.75)
    assert a["share_days_short"] == pytest.approx(0.25) and a["position_changes"] == 2
    assert a["breakeven_bps"] == pytest.approx(a["gross_sum"] / turn.sum() * 1e4)
    assert a["by_year"]["2022"]["gross_sum"] == pytest.approx(a["gross_sum"]) and a["by_year"]["2022"]["days"] == 4
    assert a["best_day"] == "2022-01-03" and a["worst_day"] == "2022-01-04"


def test_the_day_level_sort_and_the_ic_read_a_planted_relation():
    rng = np.random.default_rng(3)
    t = 1500
    s = rng.normal(0, 1, t)
    u = np.nan_to_num(ts.standardise(s, 250), nan=0.0)
    f = 0.002 * u + rng.normal(0, 0.005, t)                            # the factor pays with the signal
    live = np.arange(t) >= 250
    out = ts.factor_by_signal(s, f, live, window=250)
    for key in ("trailing_rank", "ex_post_level"):
        top, bottom = out[key]["top"], out[key]["bottom"]
        assert top["mean_bps"] > out[key]["middle"]["mean_bps"] > bottom["mean_bps"]
        assert top["days"] + out[key]["middle"]["days"] + bottom["days"] == live.sum()
        assert out[key]["top_minus_bottom_bps"] == pytest.approx(top["mean_bps"] - bottom["mean_bps"])
    assert out["ic"] == pytest.approx(np.corrcoef(u[live], f[live])[0, 1]) and out["ic"] > 0.3
    assert out["ic_t"] > 10 and out["ic_spearman"] > 0.3 and out["days"] == live.sum()
    # a signal that carries nothing reads nothing
    flat = ts.factor_by_signal(s, rng.normal(0, 0.005, t), live, window=250)
    assert abs(flat["ic"]) < 0.1 and abs(flat["trailing_rank"]["top_minus_bottom_bps"]) < 10


def test_rank_stability_reads_a_planted_persistence_and_the_bootstrap_brackets_a_planted_sharpe():
    rng = np.random.default_rng(4)
    t, n = 944, 400
    f = rng.normal(0, 0.016, t)
    on = rng.random((t, n)) < 0.5
    cond = np.full((t, n), 0.15)
    drift = np.where(np.arange(n) < 40, 6e-4, 0.0)                     # forty pairs with a residual that persists
    g = (0.15 * f[:, None] + drift + rng.normal(0, 3e-3, (t, n))) * on
    out = ts.rank_stability(g, f, cond, on)
    assert out["days_first_half"] == 472 and out["days_second_half"] == 472 and out["pairs"] == n
    assert out["residual"]["spearman_halves"] > 0.2 and out["gross"]["spearman_halves"] > 0.2
    assert out["residual"]["first_top_decile_in_second"] > out["residual"]["mean_second"] + 0.5
    assert out["residual"]["share_of_first_top_decile_in_second_top_decile"] > 0.5
    noise = ts.rank_stability((0.15 * f[:, None] + rng.normal(0, 3e-3, (t, n))) * on, f, cond, on)
    assert abs(noise["residual"]["spearman_halves"]) < 0.12
    assert abs(noise["residual"]["first_top_decile_in_second"] - noise["residual"]["mean_second"]) < 0.3
    x = rng.normal(1e-3, 0.01, 944)
    band = ts.block_bootstrap_sharpe(x, block=21, n_boot=300, seed=0)
    assert band["p05"] < sharpe(pd.Series(x)) < band["p95"] and 0.0 <= band["share_below_zero"] <= 1.0


def _hand_built(alw_gross: float = 0.40, gate_gross: float = 0.60, gate_turn: float = 0.20, gate_net: float = 0.30,
                sign_gross: float = 0.45, lin_best: str = "2025-04-09", spread: float = 0.05, res_rho: float = 0.02,
                best_year_2025: bool = True) -> tuple[dict, dict]:
    def arm(gross, net, turn, kurt, best, years, changes=100, short=0.0, be=8.0):
        return {"gross_sharpe": gross, "sharpe": net, "mean_bps": 4.0, "daily_vol": 0.016, "turnover_per_day": turn,
                "breakeven_bps": be, "share_days_on": 1.0, "position_changes": changes, "hit_rate": 0.52,
                "share_days_short": short, "excess_kurtosis": kurt, "best_day": best, "worst_day": "2025-04-03",
                "by_year": {str(y): {"gross_sum": g, "gross_sharpe": s, "sharpe": s - 0.3}
                            for y, g, s in years}}
    years = [(2022, 0.05, 0.5), (2023, 0.04, 0.4), (2024, -0.01, -0.1), (2025, 0.1, 1.0 if best_year_2025 else 0.3)]
    sig = {"mean": 0.05, "p05": 0.01, "p95": 0.12, "max": 0.3, "day_of_max": "2024-11-07", "autocorr_1": 0.95,
           "autocorr_21": 0.5, "sign_flip_share": 0.05, "u_on_days": {"2025-04-09": 2.3}}
    sort = lambda gap, ic: {"trailing_rank": {"top": {"mean_bps": 10.0}, "bottom": {"mean_bps": 10.0 - gap},
                                              "top_minus_bottom_bps": gap},
                            "ex_post_level": {"top_minus_bottom_bps": gap}, "ic": ic, "ic_t": 2.0, "ic_spearman": ic}
    main = {"signal": sig, "sort": sort(8.0, 0.05),
            "arms": {"always": arm(alw_gross, 0.10, 0.50, 6.9, "2025-04-09", years),
                     "sign": arm(sign_gross, 0.05, 1.0, 6.8, "2025-04-09", years, short=0.5),
                     "linear": arm(0.50, 0.10, 1.0, 20.0, lin_best, years),
                     "tercile": arm(gate_gross, gate_net, gate_turn, 30.0, "2025-04-09", years),
                     "rank": arm(0.50, 0.10, 0.6, 20.0, "2025-04-09", years)}}
    other = lambda g: {"signal": sig, "sort": sort(6.0, 0.04), "arms": {**main["arms"], "tercile": arm(g, 0.3, 0.2, 30.0, "2025-04-09", years)}}
    signals = {"2.5": main, "2": other(gate_gross + spread), "3": other(gate_gross - spread),
               "mean_abs_z": other(gate_gross + spread), "share_on": other(gate_gross)}
    stability = {"residual": {"spearman_halves": res_rho, "first_top_decile_in_second": 0.10, "mean_second": 0.07,
                              "first_top_decile_mean_first": 1.3, "first_bottom_decile_in_second": 0.05,
                              "share_of_first_top_decile_in_second_top_decile": 0.1},
                 "gross": {"spearman_halves": 0.03}}
    return signals, stability


def test_verdicts_score_a_hand_built_case_both_ways():
    held = ts.verdicts(*_hand_built())
    assert len(held) == 9 and all(v["held"] for v in held)
    failed = ts.verdicts(*_hand_built(alw_gross=0.04, gate_turn=0.46, sign_gross=1.40, lin_best="2024-11-11",
                                      spread=0.20, res_rho=0.3, best_year_2025=False))
    assert [v["held"] for v in failed] == [False, True, True, False, False, False, False, False, False]
    assert "gross +0.040" in failed[0]["measured"] and "turnover 0.460" in failed[3]["measured"]
    assert "best day 2024-11-11" in failed[5]["measured"] and "spread 0.400" in failed[6]["measured"]
    assert "residual +0.300" in failed[8]["measured"]


def test_the_results_json_has_the_keys_and_the_loading_tables_are_the_saved_ones_to_the_digit():
    with open(RESULTS / "timing_signal_study.json") as fh:
        out = json.load(fh)
    with open(RESULTS / "entry_hedge_study.json") as fh:
        saved = json.load(fh)
    assert set(out) >= {"settings", "reproduced", "loading_by_z", "signals", "rank_stability", "verdicts", "robustness"}
    s = out["settings"]
    assert s["signals"] == list(ts.SIGNALS) and s["rules"] == list(ts.RULES) and s["main"] == "2.5"
    assert s["first_day"] == "2022-03-28" and s["days"] == 944 and s["pairs_with_z_per_day"] == [4950, 4950]
    assert len(out["verdicts"]) == 9 and all({"claim", "measured", "held"} <= set(v) for v in out["verdicts"])
    # the reproduction, pinned
    for kind, old in (("random", saved["hedge"]["random"]["loading_by_z"]), ("cross", saved["hedge"]["cross"]["loading_by_z"]),
                      ("scan", saved["scan_ledger"]["loading_by_z"])):
        for b in old:
            for k in old[b]:
                assert out["loading_by_z"][kind][b][k] == pytest.approx(old[b][k], abs=1e-12)
    assert out["loading_by_z"]["random"]["0.5-1.5"]["beta"] == pytest.approx(0.1624139062142752, abs=1e-12)
    assert out["loading_by_z"]["random"]["1.5-2.5"]["beta"] == pytest.approx(0.17049781195149297, abs=1e-12)
    assert out["loading_by_z"]["random"]["2.5+"]["beta"] == pytest.approx(0.1613423067597615, abs=1e-12)
    assert out["loading_by_z"]["random"]["2.5+"]["mean_factor"] == pytest.approx(0.0011899810700087344, abs=1e-12)
    assert out["loading_by_z"]["random"]["0.5-1.5"]["mean_factor"] == pytest.approx(-0.000290800189477085, abs=1e-12)
    r = out["reproduced"]
    assert r["matches_saved"] is True and r["max_abs_gap"] < 1e-12 and r["cells"] == 36
    for k in ("mean_gross_sharpe", "mean_residual_sharpe", "spearman_gross_residual"):
        assert r[f"scan_{k}"] == pytest.approx(saved["scan_ledger"][k], abs=1e-12)
    assert r["scan_spearman_gross_residual"] == pytest.approx(0.9775250403494092, abs=1e-12)
    # the arms: the always-long arm is the factor whatever the signal, and every arm has its years
    always = out["signals"]["2.5"]["arms"]["always"]
    for name in ts.SIGNALS:
        assert out["signals"][name]["arms"]["always"]["gross_sharpe"] == pytest.approx(always["gross_sharpe"], abs=1e-12)
        for rule in ts.RULES:
            a = out["signals"][name]["arms"][rule]
            assert set(a["by_year"]) == {"2022", "2023", "2024", "2025"} and sum(v["days"] for v in a["by_year"].values()) == 944
            assert a["net_sum"] == pytest.approx(a["gross_sum"] - a["cost_total"], abs=1e-12)
    assert always["turnover_per_day"] == pytest.approx(0.498, abs=0.002) and always["share_days_on"] == 1.0
    assert out["signals"]["2.5"]["arms"]["tercile"]["share_days_on"] == pytest.approx(1 / 3, abs=0.01)
    # the same-day z, which no position can hold, reads the other way from the lagged one
    lags = out["robustness"]["lags"]
    assert lags["0"]["ic"] < 0 < lags["1"]["ic"] and lags["1"]["gross_sharpe"] == pytest.approx(
        out["signals"]["2.5"]["arms"]["sign"]["gross_sharpe"], abs=1e-12)
    st = out["rank_stability"]
    assert st["pairs"] == 4950 and st["days_first_half"] + st["days_second_half"] == 944
    assert abs(st["residual"]["spearman_halves"]) < 0.1 and abs(st["gross"]["spearman_halves"]) < 0.1
