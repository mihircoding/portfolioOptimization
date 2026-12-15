"""Checks on position_hedge_study.py, which turns the reversal hedge on only
while the pair holds a position and scales it by the factor's trailing vol.

What is checked is the machinery the section rests on: that a beta fit on
the on-days recovers a loading the unconditional fit dilutes by the share
of days on (the identity the section is built around), that the
conditional fit sees nothing from the day it hedges and refuses a window
with too few on-days, that a gated hedge's tickets are the portfolio's
rebalancing while on plus the whole position at every entry and exit, that
the vol scale is read the day before and is 1 where the window is not
full, that the verdicts score a hand-built case both ways, and that the
raw and always-on arms reproduce the reversal-hedge section's saved
numbers to the digit.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sleeves.statarb import position_hedge_study as ph
from sleeves.statarb import reversal_hedge_study as rh

RESULTS = Path(__file__).resolve().parents[2] / "sleeves" / "statarb" / "results"


def _loaded(seed: int = 0, t: int = 700, n: int = 6, share_on: float = 0.5):
    """A factor, pairs on a known loading only on the days they are on, and
    zero P&L on the days they are flat, which is what a pair's P&L is."""
    rng = np.random.default_rng(seed)
    factor = rng.normal(0, 1e-2, t)
    loadings = np.array([0.0, 0.1, 0.2, 0.3, -0.1, 0.05])
    on = rng.random((t, n)) < share_on
    gross = (loadings * factor[:, None] + rng.normal(0, 1e-4, (t, n))) * on
    return factor, loadings, on, gross


def test_the_conditional_beta_recovers_the_loading_the_unconditional_fit_dilutes():
    factor, loadings, on, gross = _loaded()
    cond, share = ph.conditional_betas(gross, factor, on, window=250, refit_every=21)
    uncond = rh.factor_betas(gross, factor, window=250, refit_every=21)
    assert np.isnan(cond[:250]).all() and not np.isnan(cond[250:]).any()
    assert np.isnan(uncond[:250]).all()                       # same first day
    assert cond[400] == pytest.approx(loadings, abs=0.02)
    assert uncond[400] == pytest.approx(loadings * share[400], abs=0.02)
    assert share[400] == pytest.approx(0.5, abs=0.1)
    # the identity, as the study sums it: regression beta = share on x conditional beta
    live = ~np.isnan(cond[:, 0])
    ratio = uncond[live].sum() / (share[live] * cond[live]).sum()
    assert ratio == pytest.approx(1.0, abs=0.1)


def test_the_conditional_fit_sees_nothing_from_its_own_day_and_refuses_a_thin_window():
    factor, _, on, gross = _loaded(seed=3)
    cond, _ = ph.conditional_betas(gross, factor, on, window=250, refit_every=1)
    scrambled = factor.copy()
    scrambled[300:] = np.random.default_rng(9).normal(0, 1e-2, len(factor) - 300)
    again, _ = ph.conditional_betas(gross, scrambled, on, window=250, refit_every=1)
    assert np.allclose(cond[:301], again[:301], equal_nan=True)
    assert not np.allclose(cond[320:], again[320:], equal_nan=True)
    # a pair that is almost never on gets no beta rather than a wild one
    rare = on.copy()
    rare[:, 1] = False
    rare[::50, 1] = True                                       # 5 on-days in any 250
    thin, share = ph.conditional_betas(gross * rare, factor, rare, window=250, refit_every=1)
    assert (thin[250:, 1] == 0).all() and share[250:, 1].max() < 0.03
    assert (thin[250:, 2] != 0).all()


def test_the_gated_hedge_pays_the_rebalancing_while_on_and_the_position_at_every_entry_and_exit():
    t, n, names = 7, 2, 10
    weights = np.zeros((t, names))
    weights[:, 0], weights[:, 1] = 0.5, -0.5                   # a portfolio that never rebalances...
    weights[4:, 0], weights[4:, 2] = 0.0, 0.5                  # ...except on day 4, when a leg rolls
    betas = np.full((t, n), 0.2)
    betas[0] = np.nan
    on = np.zeros((t, n), dtype=bool)
    on[1:3, 0] = True                                          # pair 0 in on days 1-2, out on 3
    on[1:, 1] = True                                           # pair 1 in throughout
    turnover = ph.gated_turnover(betas, on, weights)
    assert turnover[0] == pytest.approx([0.0, 0.0])
    assert turnover[1] == pytest.approx([0.2, 0.2])            # both go on: 0.2 x gross notional 1
    assert turnover[2] == pytest.approx([0.0, 0.0])
    assert turnover[3] == pytest.approx([0.2, 0.0])            # pair 0 exits; pair 1 sits
    assert turnover[4] == pytest.approx([0.0, 0.2])            # only the pair that is on pays the roll
    assert turnover[5:].sum() == pytest.approx(0.0)
    # a pair that is always on pays what the ungated hedge pays
    always = rh.factor_turnover(betas, weights)
    assert turnover[:, 1] == pytest.approx(always[:, 1])
    # and the gate never pays more than the ungated hedge plus its entries and exits
    assert turnover[:, 0].sum() <= always[:, 0].sum() + 2 * 0.2 + 1e-12


def test_the_vol_scale_is_read_the_day_before_and_is_one_until_the_window_fills():
    rng = np.random.default_rng(4)
    factor = rng.normal(0, 1e-2, 400)
    factor[300:] *= 3.0                                        # the factor gets loud on day 300
    scale = ph.vol_scale(factor, short=21, long=250)
    assert (scale[:250] == 1.0).all()                         # 250 days fill at index 249, read a day later
    assert scale[250] != 1.0
    assert scale[300] < 1.5                                    # the loud day itself is not in its own scale
    assert scale[322] > 1.8                                    # three weeks later it is
    s = pd.Series(factor)
    want = (s.rolling(21).std(ddof=1) / s.rolling(250).std(ddof=1)).shift(1).iloc[330]
    assert scale[330] == pytest.approx(want)


def _hand_built(gated_corr: float = 0.45, scaled_loud_corr: float = 0.05, scaled_loud_share: float = 0.10) -> dict:
    def dist(v):
        return {"mean": v, "std": 0.0, "p05": v, "p50": v, "p95": v}

    def arm(gross, net, vol, corr, loud_corr, loud_share, tickets, best):
        return {"gross_sharpe": dist(gross), "sharpe": dist(net), "daily_vol": dist(vol),
                "corr_with_reversal_decile": dist(corr), "corr_loud": dist(loud_corr),
                "var_share_loud": dist(loud_share), "hedge_cost_total": dist(tickets),
                "best_day_top3": best}
    h = {"raw": arm(0.17, 0.01, 0.00175, 0.75, 0.90, 0.35, 0.0, {"2025-04-09": 0.86}),
         "always": arm(0.21, -0.35, 0.00117, 0.02, 0.22, 0.15, 0.0223, {"2022-11-10": 0.24}),
         "gated": arm(0.20, -0.20, 0.00130, gated_corr, 0.75, 0.21, 0.0130, {"2025-04-09": 0.40}),
         "gated_cond": arm(0.21, -0.40, 0.00113, 0.05, 0.20, 0.13, 0.0240, {"2025-09-10": 0.30}),
         "scaled": arm(0.19, -0.45, 0.00120, -0.05, scaled_loud_corr, scaled_loud_share, 0.0250,
                       {"2022-11-10": 0.20}),
         "hedge": {"identity_ratio": dist(1.05), "mean_cond_beta": dist(0.16), "mean_beta": dist(0.08),
                   "mean_share_on": dist(0.48), "share_pairs_on_mean": dist(0.47),
                   "share_pairs_on_std": dist(0.09), "own_cost_total": dist(0.0165),
                   "entries_per_pair": dist(16.0), "scale_min": dist(0.4), "scale_max": dist(2.3)}}
    return {"random": h}


def test_verdicts_score_a_hand_built_case_both_ways():
    held = ph.verdicts(_hand_built())
    assert len(held) == 7 and all(v["held"] for v in held)
    failed = ph.verdicts(_hand_built(gated_corr=0.10, scaled_loud_corr=-0.18, scaled_loud_share=0.19))
    assert [v["held"] for v in failed] == [True, False, True, True, True, False, True]
    assert "gated +0.100" in failed[1]["measured"] and "-0.180" in failed[5]["measured"]


def test_the_results_json_has_the_keys_and_the_raw_and_always_on_arms_are_the_saved_ones_to_the_digit():
    with open(RESULTS / "position_hedge_study.json") as fh:
        out = json.load(fh)
    with open(RESULTS / "reversal_hedge_study.json") as fh:
        saved = json.load(fh)
    assert set(out) >= {"settings", "reproduced", "hedge", "verdicts"}
    assert out["settings"]["draws"] == 200 and out["settings"]["hedge_window"] == 250
    assert out["settings"]["arms"] == list(ph.ARMS)
    assert len(out["verdicts"]) == 7 and all({"claim", "measured", "held"} <= set(v) for v in out["verdicts"])
    for kind in ("random", "cross"):
        assert set(out["hedge"][kind]) == set(ph.ARMS) | {"hedge"}
        s = saved["hedge"][kind]
        for col in ("gross_sharpe", "sharpe", "daily_vol", "corr_with_reversal_decile"):
            assert out["hedge"][kind]["raw"][col]["mean"] == pytest.approx(s["raw"][col]["mean"], abs=1e-12)
            assert out["hedge"][kind]["always"][col]["mean"] == pytest.approx(s["hedged"][col]["mean"], abs=1e-12)
        assert out["hedge"][kind]["always"]["hedge_cost_total"]["mean"] == pytest.approx(
            s["hedge"]["hedge_cost_total"]["mean"], abs=1e-12)
    assert out["reproduced"]["matches_saved"] is True
    assert out["reproduced"]["raw_random_gross_sharpe"] == pytest.approx(0.16972563856852282, abs=1e-12)
    meta = out["hedge"]["random"]["hedge"]
    assert 0.3 < meta["mean_share_on"]["mean"] < 0.7
    assert meta["mean_cond_beta"]["mean"] > meta["mean_beta"]["mean"]
