"""Checks on reversal_hedge_study.py, which hedges every pair against the
cross-section's 60-day reversal portfolio and sweeps the cap on pairs per
sector from 2 to 9.

What is checked is the machinery the section rests on: that the portfolio
written as name weights rebuilds factor_study's reversal_factor exactly,
that a beta on a known loading recovers it and sees nothing from the day it
hedges, that fifty residuals average to the book less the mean beta times
the factor (the identity the netted arm rests on), that the hedge's tickets
are the portfolio's own turnover times the beta, that the nested cap draw
holds its cap and nests, that the verdicts score a hand-built case both
ways, and that the raw arm reproduces the book-hedge section's saved number
to the digit.
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sleeves.statarb import disjoint_study as ds
from sleeves.statarb import reversal_hedge_study as rh
from sleeves.statarb.factor_study import reversal_factor

RESULTS = Path(__file__).resolve().parents[2] / "sleeves" / "statarb" / "results"


def _frame(seed: int = 0, days: int = 200, names: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=days)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (days, names)), axis=0))
    return pd.DataFrame(px, index=idx, columns=[f"n{i}" for i in range(names)])


def test_the_weights_rebuild_the_reversal_factor():
    trading = _frame()
    w = rh.reversal_weights(trading, lookback=20, decile=3)
    rebuilt = (w * trading.pct_change().fillna(0.0)).sum(axis=1)
    factor = reversal_factor(trading, lookback=20, decile=3)
    on = ~factor.isna()
    assert on.sum() > 100
    assert rebuilt[on].to_numpy() == pytest.approx(factor[on].to_numpy(), abs=1e-12)
    assert w.abs().sum(axis=1)[on].to_numpy() == pytest.approx(2.0)          # gross notional 2
    assert w.sum(axis=1)[on].to_numpy() == pytest.approx(0.0, abs=1e-12)     # dollar neutral


def test_a_beta_on_a_known_loading_recovers_it_and_sees_nothing_from_its_own_day():
    rng = np.random.default_rng(1)
    t, n = 600, 6
    factor = rng.normal(0, 1e-2, t)
    loadings = np.array([0.0, 0.1, 0.2, 0.3, -0.1, 0.05])
    gross = loadings * factor[:, None] + rng.normal(0, 1e-4, (t, n))
    betas = rh.factor_betas(gross, factor, window=250, refit_every=21)
    assert np.isnan(betas[:250]).all() and not np.isnan(betas[250:]).any()
    assert betas[400] == pytest.approx(loadings, abs=0.02)
    # scramble the factor from day 300 on; the betas up to day 300 do not move
    scrambled = factor.copy()
    scrambled[300:] = rng.normal(0, 1e-2, t - 300)
    again = rh.factor_betas(gross, scrambled, window=250, refit_every=1)
    assert np.allclose(rh.factor_betas(gross, factor, window=250, refit_every=1)[:301], again[:301], equal_nan=True)
    assert not np.allclose(betas[320:], again[320:], equal_nan=True)


def test_fifty_residuals_average_to_the_book_less_the_mean_beta_times_the_factor():
    rng = np.random.default_rng(2)
    t, n = 300, 50
    gross = rng.normal(0, 1e-3, (t, n))
    factor = rng.normal(0, 1e-2, t)
    betas = rng.normal(0.08, 0.1, (t, n))
    hedged = (gross - betas * factor[:, None]).mean(axis=1)
    assert hedged == pytest.approx(gross.mean(axis=1) - betas.mean(axis=1) * factor, abs=1e-15)


def test_the_hedge_pays_the_portfolio_s_own_turnover_times_the_beta():
    t, n, names = 6, 3, 10
    weights = np.zeros((t, names))
    weights[:, 0], weights[:, 1] = 0.5, -0.5                         # long name 0, short name 1
    weights[3:, 0], weights[3:, 2] = 0.0, 0.5                        # day 3: the long leg rolls to name 2
    betas = np.full((t, n), 0.1)
    betas[0] = np.nan                                                # no hedge on day 0
    turnover = rh.factor_turnover(betas, weights)
    assert turnover[0] == pytest.approx(0.0)
    assert turnover[1] == pytest.approx(0.1 * 1.0)                   # the hedge goes on: notional 0.1 x 2 legs x 0.5
    assert turnover[2] == pytest.approx(0.0)
    assert turnover[3] == pytest.approx(0.1 * 1.0)                   # one name out at 0.5, one in at 0.5
    assert turnover[4:].sum() == pytest.approx(0.0)
    # equal betas: netting fifty positions into one changes nothing
    netted = rh.netted_turnover(np.where(np.isnan(betas[:, 0]), np.nan, 0.1), weights)
    assert netted == pytest.approx(turnover[:, 0])
    # mixed signs: the netted hedge trades less than the sum of the parts
    mixed = betas.copy()
    mixed[1:, 1] = -0.1
    beta_bar = np.where(np.isnan(mixed[:, 0]), np.nan, np.nan_to_num(mixed).mean(axis=1))
    assert rh.netted_turnover(beta_bar, weights).sum() < rh.factor_turnover(mixed, weights).mean(axis=1).sum()


def test_the_nested_cap_draw_holds_its_cap_and_nests():
    names = [f"n{i}" for i in range(30)]
    sector = {n: ("Big" if i < 20 else "Small" if i < 27 else "Tiny") for i, n in enumerate(names)}
    pairs_all = [frozenset(p) for p in combinations(names, 2)]
    index = {pair: k for k, pair in enumerate(pairs_all)}
    perms = rh.sector_permutations(np.random.default_rng(1), names, sector)
    previous = set()
    for cap, want in ((2, 2 + 2 + 1), (4, 4 + 3 + 1), (9, 9 + 3 + 1)):
        rows, used = rh.draw_same_nested(perms, index, cap)
        pairs = [tuple(pairs_all[r]) for r in rows]
        assert len(pairs) == want
        assert all(sector[a] == sector[b] for a, b in pairs)
        assert len(used) == len(set(used)) == 2 * want
        assert previous <= set(rows.tolist())
        previous = set(rows.tolist())


def _hand_built(gap_cap2: float = -0.05, hedged_corr: float = 0.02) -> tuple[dict, dict]:
    def dist(v):
        return {"mean": v, "std": 0.0, "p05": v, "p50": v, "p95": v}
    raw = {"corr_with_reversal_decile": dist(0.75), "daily_vol": dist(0.00175), "gross_sharpe": dist(0.17),
           "sharpe": dist(0.01), "best_day": {"most_common": "2025-04-09", "share": 0.86},
           "worst_day": {"most_common": "2025-04-03", "share": 0.68}}
    hed = {"corr_with_reversal_decile": dist(hedged_corr), "daily_vol": dist(0.00117), "gross_sharpe": dist(0.21),
           "sharpe": dist(-0.35), "best_day": {"most_common": "2022-11-10", "share": 0.24},
           "worst_day": {"most_common": "2025-04-03", "share": 0.22},
           "best_day_top3": {"2022-11-10": 0.24}, "worst_day_top3": {"2025-04-03": 0.22}}
    meta = {"mean_beta": dist(0.08), "ex_post_beta": dist(0.08), "beta_dispersion": dist(0.10),
            "share_beta_negative": dist(0.16), "hedge_cost_total": dist(0.022), "netted_cost_total": dist(0.019),
            "own_cost_total": dist(0.0165)}
    hedge = {"random": {"raw": raw, "hedged": hed, "hedge": meta}}
    sweep = {}
    for c in range(2, 10):
        gap = gap_cap2 if c == 2 else -0.05 - 0.012 * c
        sweep[str(c)] = {"gap": dist(gap), "share_same_lower": 0.6,
                         "cross_names_gross_sharpe": dist(0.01 * c), "cross_subset_gross_sharpe": dist(0.10)}
    return hedge, sweep


def test_verdicts_score_a_hand_built_case_both_ways():
    held = rh.verdicts(*_hand_built())
    assert len(held) == 7 and all(v["held"] for v in held)
    failed = rh.verdicts(*_hand_built(gap_cap2=+0.08, hedged_corr=0.45))
    assert [v["held"] for v in failed] == [True, False, True, True, True, False, True]
    assert "+0.450" in failed[1]["measured"] and "2: +0.080" in failed[5]["measured"]


def test_the_results_json_has_the_keys_and_the_raw_arm_is_the_saved_one_to_the_digit():
    with open(RESULTS / "reversal_hedge_study.json") as fh:
        out = json.load(fh)
    with open(RESULTS / "book_hedge_study.json") as fh:
        saved = json.load(fh)
    assert set(out) >= {"settings", "reproduced", "hedge", "book_hedge_saved", "cap_sweep", "sectors", "verdicts"}
    assert out["settings"]["draws"] == 200 and out["settings"]["hedge_window"] == 250
    assert len(out["verdicts"]) == 7 and all({"claim", "measured", "held"} <= set(v) for v in out["verdicts"])
    for kind in ("random", "cross"):
        assert set(out["hedge"][kind]) == {"raw", "hedged", "netted", "hedge"}
        # the identity: the netted arm has the same gross P&L as the per-pair hedge
        assert out["hedge"][kind]["netted"]["gross_sharpe"]["mean"] == out["hedge"][kind]["hedged"]["gross_sharpe"]["mean"]
        # same days, same draws: the raw arm is the book-hedge section's raw arm
        for col in ("gross_sharpe", "sharpe", "daily_vol", "corr_with_reversal_decile"):
            assert out["hedge"][kind]["raw"][col]["mean"] == pytest.approx(
                saved["hedge"][kind]["raw"][col]["mean"], abs=1e-12)
    assert out["reproduced"]["matches_saved"] is True
    assert out["reproduced"]["raw_random_gross_sharpe"] == pytest.approx(0.16972563856852282, abs=1e-12)
    assert set(out["cap_sweep"]) == {str(c) for c in range(2, 10)}
    assert out["cap_sweep"]["4"]["pairs"]["mean"] == 31 and out["cap_sweep"]["9"]["pairs"]["mean"] == 47
    assert {r["sector"] for r in out["sectors"]} >= {"Financials", "Energy", "Real Estate"}
