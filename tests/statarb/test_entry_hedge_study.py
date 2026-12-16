"""Checks on entry_hedge_study.py, which writes the on-day ledger pair by
pair, sizes the reversal hedge on the pair's own z-score and reads the vol
scale on 5 and 10 days.

What is checked is the machinery the section rests on: that the vectorised
z-score panel is scan.rolling_zscore column by column, that the entry shape
is |z| on the day the position was taken carried through it and the
tracked shape is |z| the day before on every day the pair is on, that a
beta fit on a shaped regressor recovers a loading that scales with the
shape and is conditional_betas when the shape is 1, that the ledger adds up
to the book and splits a known loading from a known residual, that the
pooled loading by |z| bin reads a loading planted by bin, that the verdicts
score a hand-built case both ways, and that the raw, always-on,
gated-conditional and 21-day-scaled arms reproduce the position-hedge
section's saved numbers to the digit.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sleeves.statarb import entry_hedge_study as eh
from sleeves.statarb import position_hedge_study as ph
from sleeves.statarb.scan import generate_positions, rolling_zscore

RESULTS = Path(__file__).resolve().parents[2] / "sleeves" / "statarb" / "results"


def _prices(seed: int = 0, t: int = 300, names: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-04", periods=t)
    px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (t, names)), axis=0)),
                      index=idx, columns=[f"N{i}" for i in range(names)])
    scan = pd.DataFrame({"a": ["N0", "N2", "N4"], "b": ["N1", "N3", "N5"], "beta": [1.0, 0.8, 1.2]})
    return scan, px


def test_the_zscore_panel_is_the_scans_rolling_zscore_column_by_column():
    scan, px = _prices()
    z = eh.zscore_panel(scan, px, window=60)
    assert z.shape == (len(px), len(scan)) and z.iloc[:59].isna().all().all()
    for i, row in enumerate(scan.itertuples()):
        want = rolling_zscore(px[row.a] - row.beta * px[row.b], 60)
        assert np.allclose(z[i].to_numpy(), want.to_numpy(), equal_nan=True)
        # and the positions the scan trades come from it
        pos = generate_positions(z[i])
        assert (pos == generate_positions(want)).all()


def test_the_entry_shape_is_the_entry_z_carried_and_the_tracked_shape_is_yesterdays_z():
    z = np.array([np.nan, 0.3, 2.4, 2.8, 1.9, 0.4, 0.2, -2.6, -1.0, -0.3, 0.1])
    pos = generate_positions(pd.Series(z))                     # in at 2.4 (day 2), out at 0.4 (day 5); in at -2.6, out at -0.3
    lagged = pos.shift(1).fillna(0).astype(int).to_numpy()[:, None]
    z_lagged = pd.Series(z).shift(1).to_numpy()[:, None]
    entry = eh.entry_shape(lagged, z_lagged, entry=2.0)[:, 0]
    tracked = eh.tracked_shape(lagged, z_lagged, entry=2.0)[:, 0]
    assert lagged[:, 0].tolist() == [0, 0, 0, -1, -1, -1, 0, 0, 1, 1, 0]
    assert entry.tolist() == pytest.approx([0, 0, 0, 1.2, 1.2, 1.2, 0, 0, 1.3, 1.3, 0])
    assert tracked.tolist() == pytest.approx([0, 0, 0, 1.2, 1.4, 0.95, 0, 0, 1.3, 0.5, 0])
    # the shape on day t uses z[t-1], never z[t]
    assert tracked[3] == abs(z[2]) / 2.0 and tracked[4] == abs(z[3]) / 2.0


def _shaped(seed: int = 0, t: int = 700, n: int = 5, share_on: float = 0.5):
    """Pairs whose on-day loading on the factor is a known beta times a
    known shape, so the fit on the shaped regressor should give the beta."""
    rng = np.random.default_rng(seed)
    factor = rng.normal(0, 1e-2, t)
    betas = np.array([0.0, 0.1, 0.2, 0.3, -0.1])
    on = rng.random((t, n)) < share_on
    shape = np.where(on, rng.uniform(0.5, 2.0, (t, n)), 0.0)
    gross = (betas * shape * factor[:, None] + rng.normal(0, 1e-4, (t, n))) * on
    return factor, betas, on, shape, gross


def test_a_beta_fit_on_the_shaped_regressor_recovers_the_loading_and_is_the_conditional_fit_at_shape_one():
    factor, betas, on, shape, gross = _shaped()
    fit = eh.shaped_betas(gross, shape * factor[:, None], on, window=250, refit_every=21)
    assert np.isnan(fit[:250]).all() and not np.isnan(fit[250:]).any()
    assert fit[400] == pytest.approx(betas, abs=0.02)
    # a fit on the unshaped factor sees the beta times the mean shape, not the beta
    flat = eh.shaped_betas(gross, np.broadcast_to(factor[:, None], gross.shape), on, window=250, refit_every=21)
    assert flat[400, 3] > betas[3] * 1.1
    cond, _ = ph.conditional_betas(gross, factor, on, window=250, refit_every=21)
    assert np.allclose(flat, cond, equal_nan=True)
    # `first` moves the first fit and nothing else about it
    later = eh.shaped_betas(gross, shape * factor[:, None], on, window=250, refit_every=1, first=300)
    assert np.isnan(later[:300]).all() and later[300] == pytest.approx(
        eh.shaped_betas(gross, shape * factor[:, None], on, window=250, refit_every=1)[300])


def test_the_ledger_adds_up_to_the_book_and_splits_a_planted_loading_from_a_planted_residual():
    rng = np.random.default_rng(5)
    t, n = 944, 50
    factor = rng.normal(0, 1.6e-2, t)
    on = rng.random((t, n)) < 0.5
    betas = np.full((t, n), 0.15)
    drift = np.zeros(n)
    drift[:5] = 4e-4                                           # five pairs carry a real residual
    gross = (0.15 * factor[:, None] + drift + rng.normal(0, 2e-3, (t, n))) * on
    led = eh.ledger(gross, factor, betas, on)
    assert led["gross_sum"] == pytest.approx(gross.mean(axis=1).sum())
    assert led["explained_sum"] + led["residual_sum"] == pytest.approx(led["gross_sum"])
    assert led["explained_sum"] == pytest.approx((0.15 * factor[:, None] * on).mean(axis=1).sum())
    # the five pairs with the drift are the ones above two standard errors, residual and gross alike
    sr = eh.column_sharpes(gross - 0.15 * factor[:, None] * on)
    assert set(np.flatnonzero(sr > eh.TWO_SE)) >= set(range(5))
    assert led["share_residual_above_2se"] >= 5 / n and led["share_residual_above_2se"] <= 8 / n
    assert led["share_residual_below_2se"] <= 2 / n
    assert led["top5_share_residual"] > 0.5                     # and they hold most of the positive residual
    assert led["pairs_for_half_positive_residual"] <= 5
    assert 0.0 < led["spearman_gross_residual"] <= 1.0
    # column_sharpes is scan.sharpe down the columns, 0 where there is no variance
    from sleeves.statarb.scan import sharpe
    assert eh.column_sharpes(gross)[7] == pytest.approx(sharpe(pd.Series(gross[:, 7])))
    assert eh.column_sharpes(np.zeros((10, 2)))[1] == 0.0


def test_the_pooled_loading_by_z_bin_reads_a_loading_planted_by_bin():
    rng = np.random.default_rng(8)
    t, n = 2000, 20
    factor = rng.normal(0, 1e-2, t)
    zabs = rng.uniform(0.5, 3.5, (t, n))
    on = rng.random((t, n)) < 0.6
    loading = np.where(zabs > 2.5, 0.3, np.where(zabs > 1.5, 0.2, 0.1))
    gross = (loading * factor[:, None] + rng.normal(0, 1e-4, (t, n))) * on
    bins = eh.loading_by_z(gross, factor, zabs, on)
    assert list(bins) == ["0.5-1.5", "1.5-2.5", "2.5+"]
    assert bins["0.5-1.5"]["beta"] == pytest.approx(0.1, abs=0.01)
    assert bins["1.5-2.5"]["beta"] == pytest.approx(0.2, abs=0.01)
    assert bins["2.5+"]["beta"] == pytest.approx(0.3, abs=0.01)
    assert sum(v["share_of_on_days"] for v in bins.values()) == pytest.approx(1.0)
    assert bins["2.5+"]["mean_gross"] == pytest.approx(0.3 * bins["2.5+"]["mean_factor"], abs=2e-5)
    assert eh.top_share(np.array([5.0, 3.0, -2.0, 1.0, 1.0]), top=2) == pytest.approx(0.8)
    assert eh.pairs_for_half(np.array([5.0, 3.0, -2.0, 1.0, 1.0])) == 1


def _hand_built(z_ratio: float = 1.6, entry_corr: float = 0.05, tracked_tickets: float = 0.030,
                worst_5: float = 0.80, s5_gross: float = -0.05) -> tuple[dict, dict, dict]:
    def dist(v):
        return {"mean": v, "std": 0.0, "p05": v, "p50": v, "p95": v}

    def arm(gross, corr, loud_share, tickets, kurt, worst):
        return {"gross_sharpe": dist(gross), "corr_with_reversal_decile": dist(corr), "var_share_loud": dist(loud_share),
                "hedge_cost_total": dist(tickets), "excess_kurtosis": dist(kurt), "worst_day_top3": worst}
    h = {"gated_cond": arm(0.10, 0.07, 0.13, 0.0252, 1.7, {"2025-04-03": 0.25}),
         "entry_z": arm(0.08, entry_corr, 0.13, 0.0255, 1.8, {"2025-04-03": 0.25}),
         "tracked_z": arm(0.05, 0.10, 0.12, tracked_tickets, 2.0, {"2025-04-03": 0.25}),
         "scaled_5": arm(s5_gross, -0.10, 0.30, 0.030, 20.0, {"2025-04-09": worst_5}),
         "scaled_10": arm(-0.02, -0.08, 0.22, 0.026, 6.0, {"2025-04-09": 0.75}),
         "scaled_21": arm(0.005, -0.08, 0.20, 0.0238, 3.8, {"2025-04-09": 0.66}),
         "ledger": {"explained_share": dist(0.63), "gross_sum": dist(0.0173), "explained_sum": dist(0.0112),
                    "mean_residual_sharpe": dist(0.02), "mean_gross_sharpe": dist(0.05),
                    "share_residual_above_2se": dist(0.04), "share_residual_below_2se": dist(0.03),
                    "top5_share_gross": dist(0.45), "top5_share_residual": dist(0.42),
                    "pairs_for_half_positive_gross": dist(7.0), "spearman_gross_residual": dist(0.9)},
         "hedge": {"entry_z_loading_mean": dist(0.15), "mean_cond_beta": dist(0.148), "entry_z_shape_mean": dist(1.2),
                   "entry_z_mean": dist(2.4)},
         "loading_by_z": {"0.5-1.5": {"beta": 0.10, "share_of_on_days": 0.44}, "1.5-2.5": {"beta": 0.14, "share_of_on_days": 0.46},
                          "2.5+": {"beta": 0.10 * z_ratio, "share_of_on_days": 0.10}}}
    full = {"share_residual_above_2se": 0.03, "share_gross_above_2se": 0.03, "mean_residual_sharpe": 0.01,
            "top_decile_raw_mean_gross_sharpe": 0.9, "top_decile_raw_mean_residual_sharpe": 0.4}
    scales = {"5": {"on_days": {"2025-04-09": 2.7}}, "10": {"on_days": {"2025-04-09": 1.9}},
              "21": {"on_days": {"2025-04-09": 1.77}}}
    return {"random": h}, full, scales


def test_verdicts_score_a_hand_built_case_both_ways():
    held = eh.verdicts(*_hand_built())
    assert len(held) == 7 and all(v["held"] for v in held)
    failed = eh.verdicts(*_hand_built(z_ratio=1.05, entry_corr=0.12, tracked_tickets=0.026, worst_5=0.60, s5_gross=0.5))
    assert [v["held"] for v in failed] == [True, True, True, False, False, False, False]
    assert "ratio 1.05" in failed[3]["measured"] and "corr +0.120" in failed[4]["measured"]
    assert "60% / 75% / 66%" in failed[6]["measured"]


def test_the_results_json_has_the_keys_and_the_old_arms_are_the_saved_ones_to_the_digit():
    with open(RESULTS / "entry_hedge_study.json") as fh:
        out = json.load(fh)
    with open(RESULTS / "position_hedge_study.json") as fh:
        saved = json.load(fh)
    assert set(out) >= {"settings", "reproduced", "hedge", "scan_ledger", "scales", "verdicts"}
    assert out["settings"]["draws"] == 200 and out["settings"]["scale_windows"] == [5, 10, 21]
    assert out["settings"]["arms"] == list(eh.ARMS)
    assert len(out["verdicts"]) == 7 and all({"claim", "measured", "held"} <= set(v) for v in out["verdicts"])
    for kind in ("random", "cross"):
        assert set(out["hedge"][kind]) == set(eh.ARMS) | {"hedge", "ledger", "loading_by_z"}
        s = out["hedge"][kind]
        for new, old in (("raw", "raw"), ("always", "always"), ("gated_cond", "gated_cond"), ("scaled_21", "scaled")):
            for col in ("gross_sharpe", "sharpe", "daily_vol", "corr_with_reversal_decile", "hedge_cost_total",
                        "corr_loud", "var_share_loud"):
                assert s[new][col]["mean"] == pytest.approx(saved["hedge"][kind][old][col]["mean"], abs=1e-12)
    assert out["reproduced"]["matches_saved"] is True
    assert out["reproduced"]["raw_random_gross_sharpe"] == pytest.approx(0.16972563856852282, abs=1e-12)
    assert out["reproduced"]["always_random_gross_sharpe"] == pytest.approx(0.20633292007734297, abs=1e-12)
    assert out["reproduced"]["always_random_sharpe"] == pytest.approx(-0.351967722937801, abs=1e-12)
    led = out["hedge"]["random"]["ledger"]
    assert led["explained_sum"]["mean"] + led["residual_sum"]["mean"] == pytest.approx(led["gross_sum"]["mean"], abs=1e-12)
    assert out["scan_ledger"]["pairs"] == 4950 and len(out["scan_ledger"]["top_residual"]) == 10
    assert out["scan_ledger"]["bottom_decile_raw_mean_gross_sharpe"] < 0 < out["scan_ledger"]["top_decile_raw_mean_gross_sharpe"]
    assert "gross_sharpe_ex_days" in out["hedge"]["random"]["scaled_5"]
    assert out["scales"]["5"]["on_days"]["2025-04-09"] > out["scales"]["21"]["on_days"]["2025-04-09"]
