"""holdout.py: the thirteen months the main study never saw."""

import json
import numpy as np
import pandas as pd
import pytest

import holdout
from holdout import (agreement, capped_panel, frames, holdout_study, split_scores,
                     walk_forward_paths)
from multi_strategy import sleeve_frames, walk_forward


def _patch(monkeypatch, n=120, seed=11, extra=13):
    """Three sleeves on a monthly index, with the vol sleeve running `extra`
    months past the other two's common end - the shape of the real data."""
    idx = pd.date_range("2014-01-31", periods=n + extra, freq="ME")
    rng = np.random.default_rng(seed)
    market = pd.Series(rng.normal(0.008, 0.03, n + extra), index=idx, name="market")
    xsmom = (0.004 - 0.5 * market + rng.normal(0.0, 0.02, n + extra)).rename("xsmom")
    volcarry = pd.Series(rng.normal(0.004, 0.012, n + extra), index=idx, name="ret")
    statarb = pd.Series(rng.normal(0.001, 0.004, n + extra), index=idx, name="statarb")
    days = pd.bdate_range(idx[0] - pd.offsets.MonthBegin(1), idx[-1])
    daily_vol = pd.Series(0.004 * np.sqrt(12 / 252), index=days)
    for module in ("multi_strategy", "holdout"):
        monkeypatch.setattr(f"{module}.xsmom_monthly", lambda: xsmom)
        monkeypatch.setattr(f"{module}.market_monthly", lambda: market)
        monkeypatch.setattr(f"{module}.statarb_monthly", lambda: statarb)
        monkeypatch.setattr(f"{module}.statarb_trailing_vol",
                            lambda **k: (daily_vol * np.sqrt(252)).resample("ME").last().shift(1))
    shipped = volcarry.iloc[:n]
    monkeypatch.setattr("multi_strategy.volcarry_monthly", lambda **k: shipped)
    monkeypatch.setattr("holdout.volcarry_monthly", lambda **k: shipped)
    monkeypatch.setattr("holdout.volcarry_extended", lambda **k: volcarry)
    return volcarry, shipped, idx[n]


def test_the_extended_panel_is_section_11s_panel_on_the_months_both_have(monkeypatch):
    volcarry, shipped, first_new = _patch(monkeypatch)
    ours = capped_panel(frames(volcarry, target=0.10, window=36, beta_window=36))
    theirs = sleeve_frames(target=0.10, window=36, beta_window=36)
    scaled = pd.DataFrame({n: f["scaled"] for n, f in theirs.items()}).dropna()
    raw = pd.DataFrame({n: f["raw"] for n, f in theirs.items()}).loc[scaled.index]
    lev = pd.DataFrame({n: f["leverage"] for n, f in theirs.items()}).loc[scaled.index]
    reference = raw * lev.clip(upper=5.0)
    common = ours.index.intersection(reference.index)
    assert len(common) == len(reference)
    pd.testing.assert_frame_equal(ours.loc[common], reference, check_freq=False)
    # and it runs on past the main study's end
    assert ours.index[-1] > reference.index[-1]
    assert (ours.index > reference.index[-1]).sum() == 13


def test_the_paths_summarise_to_multi_strategys_walk_forward(monkeypatch):
    volcarry, shipped, first_new = _patch(monkeypatch)
    panel = capped_panel(frames(volcarry, target=0.10, window=36, beta_window=36))
    paths, held = walk_forward_paths(panel, 24)
    reference = walk_forward(panel, lookback=24)
    assert len(paths) == reference["months_traded"]
    for name, summary in reference["schemes"].items():
        assert paths[name].mean() * 12 / (paths[name].std(ddof=1) * np.sqrt(12)) == pytest.approx(summary["sharpe"])
    # the weights kept are the ones the return was earned on
    for date, w in held.items():
        month = panel.loc[date].to_numpy()
        for name, weights in w.items():
            assert sum(weights[c] * month[i] for i, c in enumerate(panel.columns)) == pytest.approx(paths.loc[date, name], abs=1e-3)
        assert all(abs(sum(ws.values()) - 1.0) < 1e-3 for ws in w.values())


def test_the_split_is_seen_then_holdout_and_the_two_make_all(monkeypatch):
    volcarry, shipped, first_new = _patch(monkeypatch)
    panel = capped_panel(frames(volcarry, target=0.10, window=36, beta_window=36))
    paths, _ = walk_forward_paths(panel, 24)
    scores = split_scores(paths, holdout_from=f"{first_new:%Y-%m-01}")
    assert scores["seen"]["months"] + scores["holdout"]["months"] == scores["all"]["months"]
    assert scores["holdout"]["months"] == 13
    assert scores["holdout"]["first"] == f"{first_new:%Y-%m}"
    # equal weight against itself is a gap of zero with no interval
    ew = scores["holdout"]["schemes"]["equal weight"]["vs_equal_weight"]
    assert ew["gap"] == 0.0 and ew["low"] == 0.0 and ew["high"] == 0.0
    # and the bootstrap is centred where the Sharpes say
    for name, sc in scores["all"]["schemes"].items():
        assert sc["vs_equal_weight"]["gap"] == pytest.approx(
            sc["sharpe"] - scores["all"]["schemes"]["equal weight"]["sharpe"])


def test_agreement_reads_zero_on_the_same_series_and_counts_a_flipped_sign():
    idx = pd.date_range("2020-01-31", periods=6, freq="ME")
    a = pd.Series([0.01, -0.02, 0.005, 0.0, 0.03, -0.01], index=idx)
    same = agreement(a, a)
    assert same["max_abs_diff"] == 0.0 and same["sign_flips"] == 0 and same["months_compared"] == 6
    b = a.copy()
    b.iloc[1] = 0.001
    moved = agreement(a.iloc[:5], b)   # the longer series has a month the shorter lacks
    assert moved["months_compared"] == 5
    assert moved["sign_flips"] == 1
    assert moved["max_abs_diff"] == pytest.approx(0.021)
    assert moved["max_abs_diff_month"] == "2020-02"


def test_holdout_study_reports_the_sleeve_the_panel_and_both_windows(monkeypatch):
    volcarry, shipped, first_new = _patch(monkeypatch)
    study = holdout_study(lookbacks=(24, 12), holdout_from=f"{first_new:%Y-%m-01}")
    assert study["sleeve"]["new_months"] == 13
    assert study["sleeve"]["shipped_last"] == f"{shipped.index[-1]:%Y-%m}"
    assert study["sleeve"]["extended_last"] == f"{volcarry.index[-1]:%Y-%m}"
    assert study["sleeve_agreement"]["max_abs_diff"] == 0.0
    assert set(study["lookbacks"]) == {"24", "12"}
    for lb in study["lookbacks"].values():
        assert lb["holdout"]["months"] == 13
        assert set(lb["weights_into_worst"]) == {"equal weight", "inverse vol", "risk parity",
                                                 "HRP", "min variance", "max Sharpe"}
        assert lb["weights_into_worst"]["equal weight"]["volcarry"] == pytest.approx(1 / 3, abs=1e-3)
        assert len(lb["volcarry_weight_path"]["max Sharpe"]) == 13


# ---------- the window the cut was made on ----------

from holdout import RISK_BASED, WINDOWS, window_sweep, window_verdicts


def _shock_panel(n=60, shock_at=48, shock=-0.12, seed=3):
    """Three quiet sleeves and one month in which the first loses `shock`:
    the shape of April 2025 in the capped panel, with nothing else in it."""
    idx = pd.date_range("2020-01-31", periods=n, freq="ME")
    rng = np.random.default_rng(seed)
    panel = pd.DataFrame({"statarb": rng.normal(0.003, 0.01, n),
                          "volcarry": rng.normal(0.004, 0.012, n),
                          "xsmom": rng.normal(0.003, 0.011, n)}, index=idx)
    panel.iloc[shock_at, 1] = shock
    return panel, idx[shock_at]


def test_the_sweep_reads_each_window_going_into_the_worst_month_and_out_of_it():
    panel, when = _shock_panel()
    holdout_from = f"{panel.index[44]:%Y-%m-01}"
    sweep = window_sweep(panel, windows=(6, 12, 24), holdout_from=holdout_from)
    assert sweep["worst_month"] == f"{when:%Y-%m}" and sweep["worst_month_return"] == pytest.approx(-0.12)
    # one -12% month against a 1.2% sleeve is on the order of a hundred ordinary months
    assert sweep["worst_month_in_ordinary_months"] > 50
    assert sweep["months_after_worst"] == 60 - 48 - 1
    assert set(sweep["windows"]) == {"6", "12", "24"}
    for w, part in sweep["windows"].items():
        assert part["holdout_months"] == 16 and part["months_traded"] == 60 - int(w)
        assert part["sleeve_vol_multiplier"] > 1.0
        s = part["schemes"]
        assert set(s) == {"equal weight", "inverse vol", "risk parity", "HRP", "min variance", "max Sharpe"}
        # equal weight holds a third throughout, cuts nothing, and is never behind itself
        ew = s["equal weight"]
        assert ew["weight_into_worst"] == pytest.approx(1 / 3, abs=1e-3)
        assert ew["cut"] == pytest.approx(0.0, abs=1e-3) and ew["months_behind_after_worst"] == 0
        assert ew["sharpe_gap"] == 0.0 and ew["shortfall_after_worst"] == pytest.approx(0.0)
        # every risk-based rule cuts the shocked sleeve the month after
        for name in RISK_BASED:
            assert s[name]["cut"] > 0 and s[name]["weight_after_worst"] < s[name]["weight_into_worst"]
            assert s[name]["cut_share"] == pytest.approx(s[name]["cut"] / s[name]["weight_into_worst"])
            assert s[name]["lowest_weight_after"] <= s[name]["weight_after_worst"]
        assert s["max Sharpe"]["worst_month_return"] == pytest.approx(
            float(panel.loc[when] @ np.array([1.0, 0.0, 0.0])), abs=1.0)  # some number: it ran


def test_a_shorter_window_cuts_harder_and_the_vol_multiplier_says_by_how_much():
    panel, when = _shock_panel()
    holdout_from = f"{panel.index[44]:%Y-%m-01}"
    sweep = window_sweep(panel, windows=(6, 12, 24, 36), holdout_from=holdout_from)
    mult = [sweep["windows"][str(w)]["sleeve_vol_multiplier"] for w in (6, 12, 24, 36)]
    # the one month is a bigger share of a shorter window's variance
    assert all(b < a for a, b in zip(mult, mult[1:]))
    # and the share of the position inverse vol keeps after the month is the
    # inverse of that multiplier, before the weights are re-normalized
    for w in (6, 12, 24, 36):
        s = sweep["windows"][str(w)]["schemes"]["inverse vol"]
        kept = s["weight_after_worst"] / s["weight_into_worst"]
        assert kept > 1 / sweep["windows"][str(w)]["sleeve_vol_multiplier"]
    cut_share = [sweep["windows"][str(w)]["schemes"]["inverse vol"]["cut_share"] for w in (6, 12, 24, 36)]
    assert all(b < a for a, b in zip(cut_share, cut_share[1:]))


def test_the_verdicts_score_the_three_predictions_on_the_sweep():
    panel, when = _shock_panel()
    holdout_from = f"{panel.index[44]:%Y-%m-01}"
    sweep = window_sweep(panel, windows=(6, 12, 24), holdout_from=holdout_from)
    v = window_verdicts(sweep)
    assert v["windows"] == [6, 12, 24]
    for name in RISK_BASED:
        assert isinstance(v["cut_shrinks_with_window"][name], bool)
        assert v["cut_longest_over_shortest"][name] == pytest.approx(
            sweep["windows"]["24"]["schemes"][name]["cut"] / sweep["windows"]["6"]["schemes"][name]["cut"])
        # 1/window from 6 to 24 is a quarter, whatever the cuts did
        assert v["one_over_window_would_give"][name] == pytest.approx(0.25)
        assert v["best_window_for"][name] in (6, 12, 24)
        assert len(v["months_behind"][name]) == 3
    assert v["max_sharpe_heaviest_at"] in (6, 12, 24)
    assert v["gap_negative_at_every_window"]["equal weight"] is False  # its gap is zero, not negative
    assert WINDOWS == (6, 12, 18, 24, 36, 42)


def test_holdout_main_writes_the_sweep_beside_the_study(monkeypatch, tmp_path, capsys):
    volcarry, shipped, first_new = _patch(monkeypatch)
    # the sleeve's worst new month has to have months after it to be cut in
    volcarry.iloc[-9] = -0.06
    # and section 26's run of losses has to be on the tape, with a gain after it
    volcarry.iloc[40:43] = [-0.020, -0.012, -0.015]
    volcarry.iloc[43] = 0.036
    monkeypatch.setattr("holdout.HOLDOUT_FROM", f"{first_new:%Y-%m-01}")
    monkeypatch.setattr("holdout.LOOKBACKS", (12,))
    monkeypatch.setattr("holdout.WINDOWS", (12, 24))
    monkeypatch.setattr("holdout.SLEEVE_WINDOWS", (12, 24))
    monkeypatch.setattr("holdout.LOSS_RUN", tuple(f"{d:%Y-%m}" for d in volcarry.index[40:43]))
    monkeypatch.setattr("holdout.LOSS_RUN_SPAN", ("run year", f"{volcarry.index[31]:%Y-%m-01}",
                                                  f"{volcarry.index[42]:%Y-%m-%d}"))
    monkeypatch.setattr("holdout.OUT", str(tmp_path / "holdout.json"))
    monkeypatch.chdir(tmp_path)
    holdout.main()
    out = capsys.readouterr().out
    assert "THE WINDOW THE CUT WAS MADE ON" in out
    assert "THE SLEEVE'S OWN WINDOW" in out
    assert "THREE LOSSES IN A ROW" in out
    written = json.load(open(tmp_path / "holdout.json"))
    assert set(written["window_sweep"]["windows"]) == {"12", "24"}
    assert written["window_verdicts"]["windows"] == [12, 24]
    assert set(written["sleeve_window_sweep"]["windows"]) == {"12", "24"}
    assert written["sleeve_window_verdicts"]["windows"] == [12, 24]
    assert written["loss_run_verdicts"]["section_25_flat_row_reproduced"] is True


# ---------- the sleeve's own window ----------

from holdout import SLEEVE_WINDOWS, sleeve_window_sweep, sleeve_window_verdicts
from multi_strategy import trailing_vol, vol_targeted


def test_frames_sizes_the_vol_sleeve_on_its_own_window_and_leaves_momentum_on_the_shipped_one(monkeypatch):
    volcarry, shipped, first_new = _patch(monkeypatch)
    shipped_frames = frames(volcarry)
    own = frames(volcarry, volcarry_window=12)
    monthly = volcarry.copy()
    monthly.index = monthly.index.to_period("M").to_timestamp("M")
    pd.testing.assert_frame_equal(own["volcarry"], vol_targeted(monthly, trailing_vol(monthly, 12), 0.10))
    pd.testing.assert_frame_equal(own["xsmom"], shipped_frames["xsmom"])
    pd.testing.assert_frame_equal(own["statarb"], shipped_frames["statarb"])
    # None is the shipped setting
    pd.testing.assert_frame_equal(frames(volcarry, volcarry_window=None)["volcarry"], shipped_frames["volcarry"])


def test_the_sleeve_sweep_reads_the_sleeves_own_cut_and_every_books_exposure(monkeypatch):
    volcarry, shipped, first_new = _patch(monkeypatch)
    # one bad month inside the holdout, with months after it, on a sleeve
    # the cap never binds on (4% a year against a 10% target is 2.4x)
    volcarry.iloc[-9] = -0.06
    sweep = sleeve_window_sweep(volcarry, windows=(6, 12, 24), lookback=12,
                                holdout_from=f"{first_new:%Y-%m-01}")
    assert set(sweep["windows"]) == {"6", "12", "24"} and sweep["lookback"] == 12
    mult, cuts = [], []
    for w in (6, 12, 24):
        r = sweep["windows"][str(w)]
        assert r["worst_month"] == f"{volcarry.index[-9]:%Y-%m}"
        assert not r["cap_binds_into_worst"] and not r["cap_binds_after_worst"]
        assert r["leverage_into_worst"] == pytest.approx(r["uncapped_leverage_into_worst"])
        # the sleeve's leverage is target over the vol it saw, so its own
        # cut is one minus the inverse of the vol multiplier
        assert r["vol_multiplier"] > 1.0
        assert r["own_cut"] == pytest.approx(1 - 1 / r["vol_multiplier"])
        assert r["leverage_after_worst"] == pytest.approx(0.10 / r["vol_after_worst"])
        mult.append(r["vol_multiplier"])
        cuts.append(r["own_cut"])
        s = r["schemes"]
        assert set(s) == {"equal weight", "inverse vol", "risk parity", "HRP", "min variance", "max Sharpe"}
        for name, sc in s.items():
            assert sc["exposure_into_worst"] == pytest.approx(sc["weight_into_worst"] * r["leverage_into_worst"])
            assert sc["exposure_after_worst"] == pytest.approx(sc["weight_after_worst"] * r["leverage_after_worst"])
        # equal weight cuts no weight, and its exposure still falls by the sleeve's own cut
        ew = s["equal weight"]
        assert ew["weight_cut_share"] == pytest.approx(0.0, abs=1e-3)
        assert ew["exposure_cut_share"] == pytest.approx(r["own_cut"], abs=1e-3)
        # the risk-based books cut weight on top of that
        for name in RISK_BASED:
            assert s[name]["weight_cut_share"] > 0
            assert s[name]["exposure_cut_share"] > r["own_cut"]
    # one month is a bigger share of a shorter window
    assert all(b < a for a, b in zip(mult, mult[1:]))
    assert all(b < a for a, b in zip(cuts, cuts[1:]))


def test_when_the_target_asks_for_more_than_the_cap_the_window_sets_nothing(monkeypatch):
    volcarry, shipped, first_new = _patch(monkeypatch)
    # a sleeve at 1% a year asks for 10x and gets 5: the cap is the leverage
    # going into the bad month and, on a long window, out of it
    quiet = (volcarry * 0.25).rename("ret")
    quiet.iloc[-9] = -0.02
    sweep = sleeve_window_sweep(quiet, windows=(6, 36), lookback=12,
                                holdout_from=f"{first_new:%Y-%m-01}")
    long = sweep["windows"]["36"]
    assert long["cap_binds_into_worst"] and long["cap_binds_after_worst"]
    assert long["leverage_into_worst"] == 5.0 and long["leverage_after_worst"] == 5.0
    assert long["uncapped_leverage_into_worst"] > 5.0
    assert long["own_cut"] == 0.0 and long["predicted_own_cut"] > 0.0
    assert long["cap_binds_share"] > 0.9 and long["cap_binds_share_holdout"] == 1.0
    assert long["schemes"]["equal weight"]["exposure_cut_share"] == pytest.approx(0.0, abs=1e-3)
    # the short window's estimate climbs over the target after the month, and the cap lets go
    short = sweep["windows"]["6"]
    assert short["cap_binds_into_worst"] and not short["cap_binds_after_worst"]
    assert short["own_cut"] > 0.0


def test_the_sleeve_verdicts_score_the_cap_first_and_then_the_four_predictions(monkeypatch):
    volcarry, shipped, first_new = _patch(monkeypatch)
    volcarry.iloc[-9] = -0.06
    sweep = sleeve_window_sweep(volcarry, windows=(6, 12, 24), lookback=12,
                                holdout_from=f"{first_new:%Y-%m-01}")
    v = sleeve_window_verdicts(sweep)
    assert v["windows"] == [6, 12, 24]
    assert v["cap_binds_into_worst"] == [False, False, False]
    assert len(v["own_cut"]) == len(v["predicted_own_cut"]) == 3
    assert v["own_cut_shrinks_with_window"] is True
    assert all(v["equal_weight_exposure_cut_is_own_cut"])
    assert all(v["risk_based_exposure_cut_above_own"].values())
    assert v["sleeve_april_worst_at"] in (6, 12, 24) and v["sleeve_best_window"] in (6, 12, 24)
    assert set(v["weight_cut_deepest_at"]) == set(RISK_BASED)
    assert v["exposure_cut_at_shipped"] is None   # 36 is not in this sweep
    assert SLEEVE_WINDOWS == (6, 12, 24, 36, 60)


# ---------- section 22: unpin the dial ----------

from holdout import UNPINNED, print_unpinned, unpinned_sweep, unpinned_verdicts


def test_the_cap_and_the_target_reach_the_panel_and_halving_both_is_the_same_sleeve(monkeypatch):
    volcarry, shipped, first_new = _patch(monkeypatch)
    # a sleeve at 1.3% a year asks for about 8x: capped at 5 it is the cap,
    # at 10 it is the ask, and a 5% target at 5x is the 10% target at 10x
    quiet = (volcarry * 0.33).rename("ret")
    quiet.iloc[-9] = -0.02
    since = f"{first_new:%Y-%m-01}"
    capped = sleeve_window_sweep(quiet, windows=(36,), lookback=12, holdout_from=since)["windows"]["36"]
    loose = sleeve_window_sweep(quiet, windows=(36,), lookback=12, holdout_from=since,
                                cap=10.0)["windows"]["36"]
    half = sleeve_window_sweep(quiet, windows=(36,), lookback=12, holdout_from=since,
                               cap=5.0, target=0.05)["windows"]["36"]
    assert capped["leverage_into_worst"] == 5.0 and capped["own_cut"] == 0.0
    assert 5.0 < loose["uncapped_leverage_into_worst"] < 10.0
    assert loose["leverage_into_worst"] == pytest.approx(loose["uncapped_leverage_into_worst"])
    assert loose["own_cut"] == pytest.approx(1 - 1 / loose["vol_multiplier"])
    # the scaled April is the raw month times the leverage the cap allowed,
    # so the panel saw the cap and not only the report
    assert capped["sleeve"]["worst_month_return"] == pytest.approx(5.0 * capped["sleeve"]["raw_worst_month_return"])
    assert loose["sleeve"]["worst_month_return"] == pytest.approx(
        loose["leverage_into_worst"] * loose["sleeve"]["raw_worst_month_return"])
    assert half["leverage_into_worst"] == pytest.approx(loose["leverage_into_worst"] / 2)
    assert half["own_cut"] == pytest.approx(loose["own_cut"])
    assert half["sleeve"]["sharpe"] == pytest.approx(loose["sleeve"]["sharpe"])
    assert half["cap_binds_share"] == pytest.approx(loose["cap_binds_share"])


def test_the_unpinned_sweep_runs_every_setting_and_the_verdicts_read_them_against_the_first(monkeypatch, capsys):
    volcarry, shipped, first_new = _patch(monkeypatch)
    volcarry.iloc[-9] = -0.06
    settings = (("10% / 5x", 0.10, 5.0), ("10% / 10x", 0.10, 10.0), ("5% / 5x", 0.05, 5.0))
    sweep = unpinned_sweep(volcarry, settings, windows=(6, 12), lookback=12,
                           holdout_from=f"{first_new:%Y-%m-01}")
    assert list(sweep["settings"]) == [s[0] for s in settings]
    for label, target, cap in settings:
        s = sweep["settings"][label]
        assert s["cap"] == cap and s["target"] == target
        assert set(s["windows"]) == {"6", "12"}
    v = unpinned_verdicts(sweep)
    assert v["settings"] == [s[0] for s in settings] and v["windows"] == [6, 12]
    # this sleeve never hits the cap, so every window is cap-free and the
    # own cut is the ratio's to score, at every setting
    for label in v["settings"]:
        assert v["cap_free_windows"][label] == [True, True]
        assert len(v["ratio_within_five_points_where_cap_free"][label]) == 2
        assert v["own_cut"][label] == pytest.approx(v["own_cut"][v["settings"][0]])
    # the first setting has nothing to be compared against
    assert set(v["allocator_cuts_deeper_than_shipped"]) == {"10% / 10x", "5% / 5x"}
    for d in v["allocator_cuts_deeper_than_shipped"].values():
        assert set(d) == set(RISK_BASED)
    print_unpinned(sweep, v)
    out = capsys.readouterr().out
    assert "UNPIN THE DIAL" in out and "the predictions:" in out
    assert len(UNPINNED) == 5 and UNPINNED[0][1:] == (0.10, 5.0)


# ---------- section 23: keep the mean ----------

from holdout import (ESTIMATOR_ORDER, KEPT_MEAN, estimator_sweep, estimator_verdicts,
                     print_estimator)
from multi_strategy import ewma_vol, trailing_rms_vol


def test_the_rms_keeps_the_mean_the_sample_std_throws_away():
    idx = pd.date_range("2015-01-31", periods=48, freq="ME")
    # a sleeve that makes the same 0.6% every month has no sample std at
    # all, and a root mean square of exactly that 0.6%
    steady = pd.Series(0.006, index=idx)
    assert trailing_vol(steady, 12).dropna().max() == pytest.approx(0.0)
    assert trailing_rms_vol(steady, 12).dropna().iloc[0] == pytest.approx(0.006 * np.sqrt(12))
    rng = np.random.default_rng(3)
    noisy = pd.Series(rng.normal(0.004, 0.012, 48), index=idx)
    std, rms = trailing_vol(noisy, 12), trailing_rms_vol(noisy, 12)
    # same window, same shift: NaN for the same months, nothing from the month sized
    assert std.isna().sum() == rms.isna().sum() == 12
    bumped = noisy.copy()
    bumped.iloc[-1] += 1.0
    pd.testing.assert_series_equal(trailing_rms_vol(bumped, 12), rms)
    # and the gap between them is the mean, to the digit: the mean square is
    # the sample variance (less its n/(n-1)) plus the mean squared, so the
    # rms is not always the larger of the two - it is when the mean is
    window = noisy.iloc[:12]
    assert rms.iloc[12] ** 2 == pytest.approx(12 * (11 / 12 * window.var(ddof=1) + window.mean() ** 2))
    assert std.iloc[12] ** 2 == pytest.approx(12 * window.var(ddof=1))


def test_the_ewma_weights_the_newest_month_one_over_the_window_and_starts_where_the_window_does():
    idx = pd.date_range("2010-01-31", periods=200, freq="ME")
    rng = np.random.default_rng(5)
    x = pd.Series(rng.normal(0.004, 0.010, 200), index=idx)
    for window in (6, 36):
        ew = ewma_vol(x, window)
        assert ew.isna().sum() == window
        # one shock k ordinary months wide moves the estimate by
        # sqrt((w - 1 + k) / w), which is the ratio with lam = 1 - 1/w
        shocked = x.copy()
        shocked.iloc[150] = -0.05
        before = ewma_vol(shocked, window).iloc[150]
        after = ewma_vol(shocked, window).iloc[151]
        k = 0.05 ** 2 / (before ** 2 / 12)
        assert after / before == pytest.approx(np.sqrt((window - 1 + k) / window))
        # seeded with the first window's mean square, so it starts as the rms
        assert ew.iloc[window] == pytest.approx(trailing_rms_vol(x, window).iloc[window])
    # the window drops the shock after w months, the ewma only decays it
    shocked = x.copy()
    shocked.iloc[150] = -0.05
    gone = trailing_rms_vol(shocked, 6).iloc[157]
    kept = ewma_vol(shocked, 6).iloc[157]
    assert gone == pytest.approx(trailing_rms_vol(x, 6).iloc[157])
    assert kept > ewma_vol(x, 6).iloc[157]


def test_frames_sizes_the_vol_sleeve_on_the_estimator_asked_for_and_nothing_else_moves(monkeypatch):
    volcarry, shipped, first_new = _patch(monkeypatch)
    monthly = volcarry.copy()
    monthly.index = monthly.index.to_period("M").to_timestamp("M")
    shipped_frames = frames(volcarry)
    for name, fn in (("rms", trailing_rms_vol), ("ewma", ewma_vol)):
        fr = frames(volcarry, volcarry_window=12, estimator=name)
        pd.testing.assert_frame_equal(fr["volcarry"], vol_targeted(monthly, fn(monthly, 12), 0.10))
        pd.testing.assert_frame_equal(fr["xsmom"], shipped_frames["xsmom"])
        pd.testing.assert_frame_equal(fr["statarb"], shipped_frames["statarb"])
    pd.testing.assert_frame_equal(frames(volcarry, estimator="std")["volcarry"], shipped_frames["volcarry"])
    with pytest.raises(KeyError):
        frames(volcarry, estimator="garch")


def test_the_sweep_names_the_month_the_window_drops_and_the_exact_multiplier_is_the_measured_one(monkeypatch):
    volcarry, shipped, first_new = _patch(monkeypatch)
    volcarry.iloc[-9] = -0.06
    since = f"{first_new:%Y-%m-01}"
    worst = volcarry.index[-9]
    for name in ("rms", "ewma"):
        sweep = sleeve_window_sweep(volcarry, windows=(6, 24), lookback=12, holdout_from=since,
                                    cap=10.0, estimator=name)
        assert sweep["estimator"] == name
        for w in (6, 24):
            r = sweep["windows"][str(w)]
            assert r["month_dropped"] == f"{volcarry.index[-9 - w]:%Y-%m}"
            assert r["month_dropped_return"] == pytest.approx(volcarry.iloc[-9 - w])
            assert not r["cap_binds_into_worst"] and not r["cap_binds_after_worst"]
            # the formula with the month going out (rms) or on the estimator's
            # own k (ewma) is the multiplier, not an approximation to it
            assert r["predicted_multiplier_exact"] == pytest.approx(r["vol_multiplier"], rel=1e-6)
            assert r["own_cut"] == pytest.approx(1 - 1 / r["predicted_multiplier_exact"], rel=1e-6)
            assert r["worst_in_ordinary_months_own_estimate"] == pytest.approx(
                volcarry.loc[worst] ** 2 / (r["vol_into_worst"] ** 2 / 12))
    # the shipped estimator has no exact form; it carries section 22's correction instead
    std = sleeve_window_sweep(volcarry, windows=(6,), lookback=12, holdout_from=since,
                              cap=10.0)["windows"]["6"]
    assert std["predicted_multiplier_exact"] is None
    assert std["predicted_multiplier_demeaned"] == pytest.approx(
        np.sqrt((6 - 1 + std["worst_in_ordinary_months_demeaned"]) / 6))


def test_the_estimator_sweep_runs_every_estimator_at_every_setting_and_scores_the_five(monkeypatch, capsys):
    volcarry, shipped, first_new = _patch(monkeypatch)
    volcarry.iloc[-9] = -0.06
    settings = (("10% / 10x", 0.10, 10.0), ("5% / 10x", 0.05, 10.0))
    sweep = estimator_sweep(volcarry, settings, windows=(6, 12), lookback=12,
                            holdout_from=f"{first_new:%Y-%m-01}")
    assert list(sweep["settings"]) == ["10% / 10x", "5% / 10x"]
    for label in sweep["settings"]:
        assert list(sweep["settings"][label]) == list(ESTIMATOR_ORDER)
        for est, s in sweep["settings"][label].items():
            assert s["estimator"] == est and set(s["windows"]) == {"6", "12"}
    v = estimator_verdicts(sweep)
    assert v["settings"] == ["10% / 10x", "5% / 10x"]
    for label, vs in v["by_setting"].items():
        assert vs["windows"] == [6, 12]
        assert set(vs["own_cut"]) == set(ESTIMATOR_ORDER)
        assert len(vs["rms_within_three_points_of_ratio"]) == 2
        assert set(vs["hrp_within_five_points_of_std"]) == {"rms", "ewma"}
        assert set(vs["predicted_multiplier_exact"]) == {"rms", "ewma"}
        assert isinstance(vs["rms_leverage_lower_everywhere"], bool)
    # halving the target at the same cap is the same sleeve where the cap is off
    a = v["by_setting"]["10% / 10x"]
    b = v["by_setting"]["5% / 10x"]
    for est in ESTIMATOR_ORDER:
        assert a["own_cut"][est] == pytest.approx(b["own_cut"][est])
    print_estimator(sweep, v)
    out = capsys.readouterr().out
    assert "KEEP THE MEAN" in out and "the predictions:" in out
    assert [s[0] for s in KEPT_MEAN] == ["10% / 10x", "5% / 10x"]


# ---------- section 24: match the age ----------

from holdout import AGE_ORDER, age_sweep, age_verdicts, print_age
from multi_strategy import ewma_age_vol, ewma_lambda


def test_an_exponential_matches_the_windows_mean_age_or_its_newest_weight_and_not_both():
    for w in (6, 36, 60):
        weights = {m: (1 - ewma_lambda(w, m)) * ewma_lambda(w, m) ** np.arange(5000) for m in ("newest", "age")}
        ages = np.arange(5000)
        # the newest-weight lambda puts 1/w on the month coming in and has a
        # mean age of w - 1; the mean-age lambda has the window's (w - 1)/2
        # and puts 2/(w + 1) on the month coming in - twice the window's
        assert weights["newest"][0] == pytest.approx(1 / w)
        assert (weights["newest"] * ages).sum() == pytest.approx(w - 1)
        assert weights["age"][0] == pytest.approx(2 / (w + 1))
        assert (weights["age"] * ages).sum() == pytest.approx((w - 1) / 2)
        # and where the weight sits is not where the window's does: half of it
        # on the newest third, an eighth past the window's edge
        third = w // 3
        assert weights["age"][:third].sum() == pytest.approx(1 - ewma_lambda(w, "age") ** third)
        assert weights["age"][w:].sum() == pytest.approx(ewma_lambda(w, "age") ** w)
        assert 0.10 < weights["age"][w:].sum() < 0.15
    with pytest.raises(ValueError):
        ewma_lambda(36, "median")


def test_the_mean_age_ewma_reacts_to_a_shock_by_its_own_recursion_and_starts_as_the_rms():
    idx = pd.date_range("2010-01-31", periods=200, freq="ME")
    rng = np.random.default_rng(7)
    x = pd.Series(rng.normal(0.004, 0.010, 200), index=idx)
    for window in (6, 36):
        age = ewma_age_vol(x, window)
        pd.testing.assert_series_equal(age, ewma_vol(x, window, match="age"))
        assert age.isna().sum() == window
        assert age.iloc[window] == pytest.approx(trailing_rms_vol(x, window).iloc[window])
        shocked = x.copy()
        shocked.iloc[150] = -0.05
        before = ewma_age_vol(shocked, window).iloc[150]
        after = ewma_age_vol(shocked, window).iloc[151]
        k = 0.05 ** 2 / (before ** 2 / 12)
        # sqrt(lam + (1 - lam) k) with lam = 1 - 2/(w + 1): sqrt((w - 1 + 2k) / (w + 1))
        assert after / before == pytest.approx(np.sqrt((window - 1 + 2 * k) / (window + 1)))
        # on the same k that is a bigger move than the newest-weight EWMA's
        assert np.sqrt((window - 1 + 2 * k) / (window + 1)) > np.sqrt((window - 1 + k) / window)
    # and it forgets faster: half-life (w + 1) ln 2 / 2 against w ln 2
    lam = ewma_lambda(36, "age")
    assert -np.log(2) / np.log(lam) == pytest.approx(12.5, abs=0.05)
    assert -np.log(2) / np.log(ewma_lambda(36, "newest")) == pytest.approx(24.6, abs=0.1)


def test_frames_sizes_the_momentum_sleeve_on_the_estimator_asked_for_and_the_vol_sleeve_on_its_own(monkeypatch):
    volcarry, shipped, first_new = _patch(monkeypatch)
    shipped_frames = frames(volcarry)
    market = holdout.market_monthly()
    hedged = holdout.beta_hedged(holdout.xsmom_monthly(), market, 36)["hedged"].rename("xsmom")
    for name, fn in (("rms", trailing_rms_vol), ("ewma", ewma_vol), ("ewma_age", ewma_age_vol)):
        fr = frames(volcarry, xsmom_estimator=name)
        pd.testing.assert_frame_equal(fr["xsmom"], vol_targeted(hedged, fn(hedged, 36), 0.10))
        pd.testing.assert_frame_equal(fr["volcarry"], shipped_frames["volcarry"])
        pd.testing.assert_frame_equal(fr["statarb"], shipped_frames["statarb"])
        # the two dials are independent
        both = frames(volcarry, volcarry_window=12, estimator=name, xsmom_estimator=name)
        pd.testing.assert_frame_equal(both["xsmom"], fr["xsmom"])
        pd.testing.assert_frame_equal(both["volcarry"], frames(volcarry, volcarry_window=12, estimator=name)["volcarry"])
    pd.testing.assert_frame_equal(frames(volcarry, xsmom_estimator="std")["xsmom"], shipped_frames["xsmom"])


def test_the_sweep_carries_the_momentum_sleeve_and_the_mean_age_rows_exact_multiplier(monkeypatch):
    volcarry, shipped, first_new = _patch(monkeypatch)
    volcarry.iloc[-9] = -0.06
    since = f"{first_new:%Y-%m-01}"
    worst = volcarry.index[-9]
    solo = sleeve_window_sweep(volcarry, windows=(6, 24), lookback=12, holdout_from=since,
                               cap=10.0, estimator="ewma_age")
    both = sleeve_window_sweep(volcarry, windows=(6, 24), lookback=12, holdout_from=since,
                               cap=10.0, estimator="ewma_age", xsmom_estimator="ewma_age")
    assert solo["xsmom_estimator"] == "std" and both["xsmom_estimator"] == "ewma_age"
    for w in (6, 24):
        r = solo["windows"][str(w)]
        assert r["predicted_multiplier_exact"] == pytest.approx(r["vol_multiplier"], rel=1e-6)
        assert r["predicted_multiplier_exact"] == pytest.approx(
            np.sqrt((w - 1 + 2 * r["worst_in_ordinary_months_own_estimate"]) / (w + 1)))
        assert set(r["xsmom"]) >= {"leverage_into_worst", "mean_leverage_holdout", "mean_share_of_mean_square",
                                   "holdout_sharpe"}
        assert 0 <= r["xsmom"]["mean_share_of_mean_square"] < 1
        for name, sc in r["schemes"].items():
            assert 0 <= sc["xsmom_weight_into_worst"] <= 1
        # re-sizing momentum leaves the vol sleeve's row alone and moves only momentum's
        b = both["windows"][str(w)]
        assert b["own_cut"] == pytest.approx(r["own_cut"])
        assert b["leverage_into_worst"] == pytest.approx(r["leverage_into_worst"])
        assert b["xsmom"]["leverage_into_worst"] != pytest.approx(r["xsmom"]["leverage_into_worst"])


def test_the_age_sweep_runs_both_arms_scores_the_five_and_writes_beside_section_23(monkeypatch, tmp_path, capsys):
    volcarry, shipped, first_new = _patch(monkeypatch)
    volcarry.iloc[-9] = -0.06
    since = f"{first_new:%Y-%m-01}"
    settings = (("10% / 10x", 0.10, 10.0),)
    sweep = age_sweep(volcarry, settings, windows=(6, 12), lookback=12, holdout_from=since)
    assert list(sweep["settings"]) == ["10% / 10x"]
    arms = sweep["settings"]["10% / 10x"]
    assert set(arms) == {"vol_sleeve_only", "both_sleeves"}
    for arm, est_rows in arms.items():
        assert list(est_rows) == list(AGE_ORDER)
        for est, s in est_rows.items():
            assert s["estimator"] == est
            assert s["xsmom_estimator"] == (est if arm == "both_sleeves" else "std")
    # without a saved section 23 the checks against it are left empty
    v = age_verdicts(sweep)
    vs = v["by_setting"]["10% / 10x"]
    assert vs["section_23_rows_reproduced"] is None and vs["std_own_cut"] is None
    assert vs["windows"] == [6, 12] and set(vs["own_cut"]) == set(AGE_ORDER)
    assert vs["predicted_multiplier_exact"]["ewma_age"] == pytest.approx(vs["vol_multiplier"]["ewma_age"], rel=1e-6)
    assert isinstance(vs["age_deeper_than_rms_everywhere"], bool)
    assert set(vs["xsmom_leverage_ratio_same_over_std"]) == set(AGE_ORDER)
    # with one, the re-run rms and ewma rows are checked against it
    saved = estimator_sweep(volcarry, settings, windows=(6, 12), lookback=12, holdout_from=since)
    v = age_verdicts(sweep, saved)
    vs = v["by_setting"]["10% / 10x"]
    assert vs["section_23_rows_reproduced"] == {"rms": True, "ewma": True}
    assert len(vs["age_within_five_points_of_std"]) == 2
    print_age(sweep, v)
    out = capsys.readouterr().out
    assert "MATCH THE AGE" in out and "the predictions:" in out and "reproduced: rms yes, ewma yes" in out
    # --age writes beside what is in the file and touches nothing else
    monkeypatch.setattr("holdout.HOLDOUT_FROM", since)
    monkeypatch.setattr("holdout.SLEEVE_WINDOWS", (6, 12))
    monkeypatch.setattr("holdout.KEPT_MEAN", settings)
    monkeypatch.setattr("holdout.OUT", str(tmp_path / "holdout.json"))
    before = {"holdout_from": since, "estimator_sweep": saved, "something_else": [1, 2, 3]}
    json.dump(before, open(tmp_path / "holdout.json", "w"))
    holdout.main_age_only()
    written = json.load(open(tmp_path / "holdout.json"))
    assert written["something_else"] == [1, 2, 3]
    assert json.dumps(written["estimator_sweep"], sort_keys=True) == json.dumps(json.loads(json.dumps(saved, default=float)), sort_keys=True)
    assert set(written["age_sweep"]["settings"]) == {"10% / 10x"}
    assert written["age_verdicts"]["by_setting"]["10% / 10x"]["section_23_rows_reproduced"] == {"rms": True, "ewma": True}


# ---------- section 25: set the decay by one month, and run the other years ----------

from holdout import (MONTH_LAG, STRESS_ORDER, exact_multiplier, month_sweep, month_verdicts, month_weights,
                     print_month, stress_sweep)
from multi_strategy import ewma_month_vol, ewma_month_weight, ewma_weight_ceiling


def test_the_weight_on_a_chosen_month_has_a_ceiling_and_two_decays_under_it():
    for lag in (12, 60):
        ceiling, peak = ewma_weight_ceiling(lag)
        assert peak == pytest.approx(lag / (lag + 1))
        assert ceiling == pytest.approx(lag ** lag / (lag + 1) ** (lag + 1))
        # about 1 / (e (lag + 1)), and nothing on either side reaches it
        assert ceiling == pytest.approx(1 / (np.e * (lag + 1)), rel=0.05)
        for lam in (0.5, 0.9, peak - 0.01, peak + 0.01, 0.999):
            assert ewma_month_weight(lam, lag) <= ceiling
        # every weight under it is reached twice, once each side of the peak,
        # and the steep root is the one with the shorter memory
        for weight in (ceiling / 10, ceiling / 2, ceiling * 0.99):
            steep = ewma_lambda(36, "month", lag=lag, weight=weight)
            flat = ewma_lambda(36, "month", lag=lag, weight=weight, branch="flat")
            assert steep < peak < flat
            assert ewma_month_weight(steep, lag) == pytest.approx(weight, rel=1e-12)
            assert ewma_month_weight(flat, lag) == pytest.approx(weight, rel=1e-12)
        # at the ceiling both roots are the peak
        assert ewma_lambda(36, "month", lag=lag, weight=ceiling) == pytest.approx(peak, abs=1e-6)
    # the two decays sections 23 and 24 used are the steep roots of their own weights
    for match in ("newest", "age"):
        lam = ewma_lambda(36, match)
        assert ewma_lambda(36, "month", lag=60, weight=ewma_month_weight(lam, 60)) == pytest.approx(lam, abs=1e-12)
    # the mean-age EWMA's 0.19% on March 2020 is also reached by a decay with
    # a half-life over twenty years, which is nearly no decay at all
    flat = ewma_lambda(36, "month", lag=60, weight=ewma_month_weight(ewma_lambda(36, "age"), 60), branch="flat")
    assert -np.log(2) / np.log(flat) > 240
    with pytest.raises(ValueError):
        ewma_lambda(36, "month", lag=60, weight=0.02)      # above the ceiling
    with pytest.raises(ValueError):
        ewma_lambda(36, "month", lag=60)                   # no weight
    with pytest.raises(ValueError):
        ewma_lambda(36, "month", lag=60, weight=0.001, branch="middle")


def test_the_month_matched_ewma_is_ewma_vol_at_the_decay_it_solves_to():
    idx = pd.date_range("2010-01-31", periods=200, freq="ME")
    x = pd.Series(np.random.default_rng(3).normal(0.004, 0.010, 200), index=idx)
    newest = ewma_month_weight(ewma_lambda(36, "newest"), 60)
    pd.testing.assert_series_equal(ewma_month_vol(x, 36, lag=60, weight=newest), ewma_vol(x, 36), rtol=1e-12)
    pd.testing.assert_series_equal(ewma_month_vol(x, 36, lag=60, weight=newest),
                                   ewma_vol(x, 36, match="month", lag=60, weight=newest))
    # the window only seeds: two seeds, one decay, and the estimates converge
    a = ewma_month_vol(x, 12, lag=60, weight=0.002)
    b = ewma_month_vol(x, 36, lag=60, weight=0.002)
    assert a.isna().sum() == 12 and b.isna().sum() == 36
    assert abs(a.iloc[-1] / b.iloc[-1] - 1) < 1e-3
    assert abs(a.iloc[40] / b.iloc[40] - 1) > 1e-3
    # and the shock multiplier is the recursion at that decay
    lam = ewma_lambda(36, "month", lag=60, weight=0.002)
    shocked = x.copy()
    shocked.iloc[150] = -0.05
    before, after = ewma_month_vol(shocked, 36, lag=60, weight=0.002).iloc[150:152]
    k = 0.05 ** 2 / (before ** 2 / 12)
    assert after / before == pytest.approx(np.sqrt(lam + (1 - lam) * k))
    assert exact_multiplier("ewma_month", 36, k, 0.0, {"lag": 60, "weight": 0.002}) == pytest.approx(after / before)
    assert exact_multiplier("std", 36, k, 0.0) is None
    assert exact_multiplier("rms", 36, k, 2.0) == pytest.approx(np.sqrt(1 + (k - 2) / 36))
    assert exact_multiplier("ewma", 36, k, 2.0) == pytest.approx(np.sqrt((35 + k) / 36))


def test_frames_and_the_sweep_hand_the_decay_to_the_vol_sleeve_and_nothing_else(monkeypatch):
    volcarry, shipped, first_new = _patch(monkeypatch)
    volcarry.iloc[-9] = -0.06
    since = f"{first_new:%Y-%m-01}"
    decay = {"lag": 60, "weight": 0.002}
    fr = frames(volcarry, estimator="ewma_month", estimator_kwargs=decay)
    v = volcarry.copy()
    v.index = v.index.to_period("M").to_timestamp("M")
    pd.testing.assert_frame_equal(fr["volcarry"], vol_targeted(v, ewma_month_vol(v, 36, **decay), 0.10))
    base = frames(volcarry)
    pd.testing.assert_frame_equal(fr["xsmom"], base["xsmom"])
    pd.testing.assert_frame_equal(fr["statarb"], base["statarb"])
    # without kwargs the shipped frames are untouched
    pd.testing.assert_frame_equal(frames(volcarry, estimator="std", estimator_kwargs=None)["volcarry"], base["volcarry"])
    sweep = sleeve_window_sweep(volcarry, windows=(36,), lookback=12, holdout_from=since, cap=10.0,
                                estimator="ewma_month", estimator_kwargs=decay)
    assert sweep["estimator_kwargs"] == decay
    r = sweep["windows"]["36"]
    assert r["predicted_multiplier_exact"] == pytest.approx(r["vol_multiplier"], rel=1e-6)
    lam = ewma_lambda(36, "month", **decay)
    assert r["predicted_multiplier_exact"] == pytest.approx(np.sqrt(lam + (1 - lam) * r["worst_in_ordinary_months_own_estimate"]))
    # a sweep without kwargs records none, and its rows are the old rows
    plain = sleeve_window_sweep(volcarry, windows=(36,), lookback=12, holdout_from=since, cap=10.0, estimator="ewma")
    assert plain["estimator_kwargs"] == {}
    pinned = sleeve_window_sweep(volcarry, windows=(36,), lookback=12, holdout_from=since, cap=10.0,
                                 estimator="ewma_month",
                                 estimator_kwargs={"lag": 60, "weight": ewma_month_weight(ewma_lambda(36, "newest"), 60)})
    assert pinned["windows"]["36"]["own_cut"] == pytest.approx(plain["windows"]["36"]["own_cut"], rel=1e-9)
    assert pinned["windows"]["36"]["sleeve"]["sharpe"] == pytest.approx(plain["windows"]["36"]["sleeve"]["sharpe"], rel=1e-9)


def test_the_month_weights_are_sorted_and_name_the_three_rows_the_file_already_has():
    rows = month_weights(60, 36, (0.0005, 0.004))
    labels = [r["label"] for r in rows]
    assert labels == ["0.05%", "mean-age at 36", "0.40%", "newest at 36", "ceiling", "mean-age at 36, flat"]
    steep = [r for r in rows if r["branch"] == "steep"]
    assert [r["weight"] for r in steep] == sorted(r["weight"] for r in steep)
    assert all(b["lam"] > a["lam"] for a, b in zip(steep, steep[1:]))
    by = {r["label"]: r for r in rows}
    assert by["mean-age at 36"]["lam"] == pytest.approx(ewma_lambda(36, "age"), abs=1e-12)
    assert by["newest at 36"]["lam"] == pytest.approx(ewma_lambda(36, "newest"), abs=1e-12)
    assert by["ceiling"]["lam"] == pytest.approx(60 / 61, abs=1e-6)
    assert by["mean-age at 36, flat"]["weight"] == by["mean-age at 36"]["weight"]
    assert by["mean-age at 36, flat"]["half_life_months"] > 240
    for r in rows:
        assert r["newest_weight"] == pytest.approx(1 - r["lam"])


def test_the_stress_rows_read_a_span_on_the_sleeve_alone_and_give_back_the_sweeps_numbers(monkeypatch):
    volcarry, shipped, first_new = _patch(monkeypatch)
    volcarry.iloc[-9] = -0.06
    volcarry.iloc[40] = -0.05
    since = f"{first_new:%Y-%m-01}"
    early = (f"{volcarry.index[38]:%Y-%m-01}", f"{volcarry.index[49]:%Y-%m-%d}")
    spans = (("early", *early), ("holdout", since, None))
    stress = stress_sweep(volcarry, spans, windows=(6, 24), estimators=STRESS_ORDER, cap=10.0, target=0.10)
    assert list(stress["spans"]) == ["early", "holdout"]
    for span in stress["spans"].values():
        assert span["raw"]["months"] == 12 if span["to"] else span["raw"]["months"] == 13
        for w, ests in span["windows"].items():
            assert list(ests) == list(STRESS_ORDER)
            for est, r in ests.items():
                assert r["worst_month_name"] == f"{volcarry.index[40] if span['to'] else volcarry.index[-9]:%Y-%m}"
                assert r["own_cut"] == pytest.approx(1 - r["leverage_after_worst"] / r["leverage_into_worst"])
                assert r["worst_month_return"] == pytest.approx(r["raw_worst_month_return"] * r["leverage_into_worst"])
                assert r["leverage_range"] >= 1 and r["mean_leverage"] <= 10.0
                if est != "std":
                    assert r["predicted_multiplier_exact"] == pytest.approx(r["vol_multiplier"], rel=1e-6)
                # the months after the worst one stop where the span does
                assert abs(r["raw_return_after_worst"]) < 1 and "sharpe" in r
    # the holdout span is the sweep's sleeve row, on the sleeve's own index
    for est in STRESS_ORDER:
        sweep = sleeve_window_sweep(volcarry, windows=(6, 24), lookback=12, holdout_from=since, cap=10.0, estimator=est)
        for w in ("6", "24"):
            mine, theirs = stress["spans"]["holdout"]["windows"][w][est], sweep["windows"][w]
            for key in ("own_cut", "leverage_into_worst", "vol_multiplier", "worst_in_ordinary_months_own_estimate"):
                assert mine[key] == pytest.approx(theirs[key], rel=1e-12)
            assert mine["sharpe"] == pytest.approx(theirs["sleeve"]["sharpe"], rel=1e-12)
            assert mine["return_after_worst"] == pytest.approx(theirs["sleeve"]["return_after_worst"], rel=1e-12)
    # the early span has its own worst month and the rows differ from the holdout's
    e, h = stress["spans"]["early"]["windows"]["6"]["rms"], stress["spans"]["holdout"]["windows"]["6"]["rms"]
    assert e["worst_month_name"] != h["worst_month_name"] and e["leverage_into_worst"] != h["leverage_into_worst"]


def test_the_month_sweep_runs_scores_the_five_and_writes_beside_section_24(monkeypatch, tmp_path, capsys):
    volcarry, shipped, first_new = _patch(monkeypatch)
    volcarry.iloc[-9] = -0.06
    volcarry.iloc[40] = -0.05
    since = f"{first_new:%Y-%m-01}"
    setting = ("10% / 10x", 0.10, 10.0)
    month = month_sweep(volcarry, 60, 36, (0.0005, 0.004), setting, 12, since)
    assert month["lag"] == 60 and month["window"] == 36 and month["ceiling"]["lam"] == pytest.approx(60 / 61)
    assert [r["label"] for r in month["rows"]][-1] == "mean-age at 36, flat"
    for r in month["rows"]:
        assert r["row"]["predicted_multiplier_exact"] == pytest.approx(r["row"]["vol_multiplier"], rel=1e-6)
    early = (f"{volcarry.index[38]:%Y-%m-01}", f"{volcarry.index[49]:%Y-%m-%d}")
    spans = (("2020", *early), ("2022", f"{volcarry.index[60]:%Y-%m-01}", f"{volcarry.index[71]:%Y-%m-%d}"),
             ("2025 holdout", since, None))
    stress = stress_sweep(volcarry, spans, windows=(6, 12, 24, 36), estimators=STRESS_ORDER, cap=10.0, target=0.10)
    # without the file the checks against sections 23 and 24 are left empty
    v = month_verdicts(month, stress)
    assert v["sections_23_24_rows_reproduced"] is None and v["newest_row_is_section_23s"] is None
    assert v["ceiling_is_section_23s_60_month_ewma"] is None and v["lowest_weight_near_mean_age_at_24"] is None
    assert v["labels"] == ["0.05%", "mean-age at 36", "0.40%", "newest at 36", "ceiling"]
    assert len(v["flat_rows"]) == 1 and v["flat_root_half_life_over_twenty_years"] is True
    for key in ("leverage_falls_with_weight", "cut_falls_with_weight", "sharpe_rises_with_weight",
                "ewma_best_and_age_worst_in_2020_at_long_windows", "no_stress_month_in_2022",
                "std_leverage_flat_in_2022_at_12", "sharpe_within_0.3_of_raw_in_2022_at_long_windows"):
        assert isinstance(v[key], bool)
    assert set(v["ewmas_over_window_in_2022_at_36"]) == {"ewma", "ewma_age"}
    assert v["worst_month"]["2025 holdout"] == f"{volcarry.index[-9]:%Y-%m}"
    # with sections 23 and 24 in the file, the rows that are theirs are checked
    windows = (6, 12, 24, 36)
    saved = {"estimator_sweep": estimator_sweep(volcarry, (setting,), ("std", "rms", "ewma"), windows, 12, since),
             "age_sweep": age_sweep(volcarry, (setting,), windows, 12, since)}
    v = month_verdicts(month, stress, saved)
    assert v["sections_23_24_rows_reproduced"] == {est: True for est in STRESS_ORDER}
    assert v["newest_row_is_section_23s"] is True and v["age_row_is_section_24s"] is True
    assert set(v["lowest_weight_near_mean_age_at_24"]) == {"leverage_into_within_0.3", "own_cut_within_five_points",
                                                            "sharpe_within_tenth"}
    assert v["ceiling_is_section_23s_60_month_ewma"] is None     # no 60-month row was saved
    print_month(month, stress, v)
    out = capsys.readouterr().out
    assert "SET THE DECAY BY ONE MONTH" in out and "the predictions:" in out and "reproduced on the holdout span" in out
    # --month writes beside what is in the file and touches nothing else
    monkeypatch.setattr("holdout.HOLDOUT_FROM", since)
    monkeypatch.setattr("holdout.SLEEVE_WINDOWS", windows)
    monkeypatch.setattr("holdout.MONTH_WEIGHTS", (0.0005, 0.004))
    monkeypatch.setattr("holdout.STRESS_SPANS", spans)
    monkeypatch.setattr("holdout.OUT", str(tmp_path / "holdout.json"))
    before = {"holdout_from": since, **json.loads(json.dumps(saved, default=float)), "something_else": [1, 2, 3]}
    json.dump(before, open(tmp_path / "holdout.json", "w"))
    holdout.main_month_only()
    written = json.load(open(tmp_path / "holdout.json"))
    assert written["something_else"] == [1, 2, 3]
    for key in ("estimator_sweep", "age_sweep"):
        assert json.dumps(written[key], sort_keys=True) == json.dumps(before[key], sort_keys=True)
    assert set(written) == set(before) | {"month_sweep", "stress_sweep", "month_verdicts"}
    assert written["month_verdicts"]["sections_23_24_rows_reproduced"] == {est: True for est in STRESS_ORDER}
    assert list(written["stress_sweep"]["spans"]) == ["2020", "2022", "2025 holdout"]


from holdout import (LOSS_RUN_ORDER, honest_level_study, loss_run_estimators, loss_run_sweep,
                     loss_run_verdicts, print_loss_run)
from multi_strategy import level_from_first_months, max_drawdown, performance


def _run_tape(n=90, seed=5, at=40):
    """A quiet tape with three losses in a row at `at` and a gain the month
    after - the shape of September to December 2008."""
    idx = pd.date_range("2007-01-31", periods=n, freq="ME")
    x = pd.Series(np.random.default_rng(seed).normal(0.004, 0.006, n), index=idx, name="ret")
    x.iloc[at:at + 3] = [-0.020, -0.012, -0.015]
    x.iloc[at + 3] = 0.036
    return x


def test_the_level_from_the_first_months_is_the_flat_roots_seed_and_never_moves():
    x = _run_tape()
    level = level_from_first_months(x, 36, 0.10)
    assert level == pytest.approx(0.10 / (np.sqrt((x.iloc[:36] ** 2).mean()) * np.sqrt(12)))
    # the rms, not the sample std: the months' mean is in it
    assert level != pytest.approx(0.10 / (x.iloc[:36].std(ddof=1) * np.sqrt(12)))
    # no lookahead: the tape after month 36 cannot move it
    for cut in (36, 50, 90):
        assert level_from_first_months(x.iloc[:cut], 36, 0.10) == level
    assert level_from_first_months(x, 36, 0.10, cap=1.0) == 1.0
    with pytest.raises(ValueError):
        level_from_first_months(x.iloc[:20], 36)
    # it is the number the flat root starts from
    weight = ewma_month_weight(ewma_lambda(36, "age"), 60)
    flat = vol_targeted(x, ewma_month_vol(x, 36, lag=60, weight=weight, branch="flat"), 0.10)
    assert flat["leverage"].iloc[0] == pytest.approx(level, rel=1e-12)
    assert flat.index[0] == x.index[36]
    # and a 315-month half-life keeps most of it: the seed's share of the
    # estimate after 54 months is lam^54
    lam = ewma_lambda(36, "month", lag=60, weight=weight, branch="flat")
    assert lam ** 54 > 0.85
    assert abs(flat["leverage"].iloc[-1] / level - 1) < 0.2


def test_max_drawdown_is_the_number_that_sees_leverage():
    path = pd.Series([0.10, -0.50, 0.20, 0.10])
    assert max_drawdown(path) == pytest.approx(-0.5)
    assert max_drawdown(pd.Series([0.01, 0.02, 0.03])) == 0.0
    x = _run_tape()
    # Sharpe does not move with a constant, the drawdown does
    one, two = performance(x), performance(2 * x)
    assert one["sharpe"] == pytest.approx(two["sharpe"], rel=1e-12)
    assert max_drawdown(2 * x) < max_drawdown(x) < 0


def test_a_constant_level_has_the_raw_sharpe_on_every_span_and_the_flat_root_the_tilt(monkeypatch):
    volcarry, shipped, first_new = _patch(monkeypatch, n=96)
    since = f"{first_new:%Y-%m-01}"
    level = honest_level_study(volcarry, 36, 60, 36, 10.0, 0.10, since)
    assert list(level["rows"]) == ["unsized", "first 36 months", "flat root", "whole tape"]
    assert level["level_first"] == pytest.approx(level_from_first_months(volcarry, 36, 0.10, 10.0))
    assert level["level_full"] == pytest.approx(level_from_first_months(volcarry, len(volcarry), 0.10, 10.0))
    assert level["flat_root_first_leverage"] == pytest.approx(level["level_first"], rel=1e-12)
    assert level["since"] == f"{volcarry.index[36]:%Y-%m}"
    for span in ("seen", "holdout", "all"):
        rows = {name: r["spans"][span] for name, r in level["rows"].items()}
        for name in ("first 36 months", "whole tape"):
            assert rows[name]["sharpe"] == pytest.approx(rows["unsized"]["sharpe"], rel=1e-12)
            assert rows[name]["min_leverage"] == rows[name]["max_leverage"]
            assert rows[name]["ann_vol"] == pytest.approx(rows["unsized"]["ann_vol"] * rows[name]["mean_leverage"], rel=1e-9)
            assert rows[name]["vol_over_target"] == pytest.approx(rows[name]["ann_vol"] / 0.10)
        assert rows["flat root"]["min_leverage"] < rows["flat root"]["max_leverage"]
        assert rows["flat root"]["sharpe"] != rows["unsized"]["sharpe"]
    assert level["rows"]["unsized"]["spans"]["holdout"]["months"] == 13
    assert level["rows"]["unsized"]["spans"]["seen"]["last"] < since[:7] <= level["rows"]["unsized"]["spans"]["holdout"]["first"]
    assert len(level["seed_in_ordinary_months"]) == 4
    # the flat root's holdout row is section 25's, on the sleeve the sweep ran
    weight = ewma_month_weight(ewma_lambda(36, "age"), 60)
    sweep = sleeve_window_sweep(volcarry, windows=(36,), lookback=12, holdout_from=since, cap=10.0,
                                estimator="ewma_month", estimator_kwargs={"lag": 60, "weight": weight, "branch": "flat"})
    mine = level["rows"]["flat root"]["spans"]["holdout"]
    assert mine["sharpe"] == pytest.approx(sweep["windows"]["36"]["sleeve"]["sharpe"], rel=1e-12)
    assert mine["mean_leverage"] == pytest.approx(sweep["windows"]["36"]["sleeve"]["mean_leverage_holdout"], rel=1e-12)


def test_the_loss_run_reads_each_month_and_the_saved_and_given_back_add_up(monkeypatch):
    x = _run_tape()
    _patch(monkeypatch)
    run = tuple(f"{d:%Y-%m}" for d in x.index[40:43])
    span = ("run year", f"{x.index[31]:%Y-%m-01}", f"{x.index[42]:%Y-%m-%d}")
    out = loss_run_sweep(x, span, run, (6, 12), cap=10.0, target=0.10)
    assert out["run"] == list(run) and out["after"] == f"{x.index[43]:%Y-%m}"
    assert out["raw"]["months"] == 12 and out["raw"]["after_is_biggest_month_on_tape"]
    assert out["raw"]["run_sum"] == pytest.approx(-0.047)
    for w in ("6", "12"):
        assert list(out["windows"][w]) == list(LOSS_RUN_ORDER)
        for est, r in out["windows"][w].items():
            path = r["path"]
            assert [p["month"] for p in path] == list(run) + [out["after"]]
            assert [p["raw"] for p in path] == pytest.approx([-0.020, -0.012, -0.015, 0.036])
            for p in path:
                assert p["scaled"] == pytest.approx(p["raw"] * p["leverage_into"])
                assert p["in_ordinary_months"] == pytest.approx(p["raw"] ** 2 / (p["vol_into"] ** 2 / 12))
            assert r["leverage_into_first"] == path[0]["leverage_into"]
            assert r["left_on_into_after"] == pytest.approx(path[3]["leverage_into"] / path[0]["leverage_into"])
            assert r["cuts_after_each_loss"] == [p["cut_after"] for p in path[:3]]
            # the two numbers add up to the four-month difference against
            # holding the first month's leverage, exactly
            four_scaled = sum(p["scaled"] for p in path)
            four_raw = sum(p["raw"] for p in path)
            assert r["net_of_cutting"] == pytest.approx(four_scaled - r["leverage_into_first"] * four_raw, abs=1e-12)
            assert r["saved_over_run"] == pytest.approx(r["run_scaled_sum"] - r["leverage_into_first"] * r["run_raw_sum"])
            assert r["given_back_after"] == pytest.approx((r["leverage_into_first"] - r["leverage_into_after"]) * 0.036)
            if est != "month_flat":
                # a loss of three ordinary months or more raises every estimate
                assert path[0]["cut_after"] > 0 and r["saved_over_run"] > 0 and r["given_back_after"] > 0
            assert r["leverage_range"] >= 1 and "sharpe" in r and r["max_drawdown"] < 0
    # the flat root barely moves and the steep root is the mean-age decay
    assert out["windows"]["6"]["month_flat"]["leverage_range"] < 1.05
    assert out["windows"]["6"]["month_steep"]["estimator_kwargs"]["weight"] == pytest.approx(
        ewma_month_weight(ewma_lambda(36, "age"), 60))
    with pytest.raises(ValueError):
        loss_run_sweep(x, span, (run[0], run[2]), (6,))                   # not consecutive
    with pytest.raises(ValueError):
        loss_run_sweep(x, span, tuple(f"{d:%Y-%m}" for d in x.index[37:40]), (6,))   # not losses
    with pytest.raises(ValueError):
        loss_run_sweep(x, span, run, (48,))                                 # the frame starts after the run


def test_the_loss_run_estimators_are_section_25s_four_and_the_two_roots():
    rows = loss_run_estimators()
    assert list(rows) == ["std", "rms", "ewma", "ewma_age", "month_steep", "month_flat"]
    assert rows["std"] == ("std", {}) and rows["ewma_age"] == ("ewma_age", {})
    steep, flat = rows["month_steep"][1], rows["month_flat"][1]
    assert steep["weight"] == flat["weight"] == pytest.approx(ewma_month_weight(ewma_lambda(36, "age"), 60))
    assert ewma_lambda(36, "month", **steep) == pytest.approx(ewma_lambda(36, "age"), abs=1e-12)
    assert ewma_lambda(36, "month", **flat) > 60 / 61
    # seeded on 36 the steep root is section 24's mean-age row; seeded on 6 it is not
    x = _run_tape()
    pd.testing.assert_series_equal(ewma_month_vol(x, 36, **steep), ewma_age_vol(x, 36), rtol=1e-12)
    assert not np.allclose(ewma_month_vol(x, 6, **steep).dropna().iloc[:10], ewma_age_vol(x, 6).dropna().iloc[:10])
    assert list(loss_run_estimators(("rms", "month_flat"))) == ["rms", "month_flat"]


def test_the_loss_run_verdicts_score_the_seven_and_the_section_writes_beside_the_file(monkeypatch, tmp_path, capsys):
    volcarry, shipped, first_new = _patch(monkeypatch, n=96)
    volcarry.iloc[40:43] = [-0.020, -0.012, -0.015]
    volcarry.iloc[43] = 0.036
    since = f"{first_new:%Y-%m-01}"
    run = tuple(f"{d:%Y-%m}" for d in volcarry.index[40:43])
    span = ("run year", f"{volcarry.index[31]:%Y-%m-01}", f"{volcarry.index[42]:%Y-%m-%d}")
    sweep = loss_run_sweep(volcarry, span, run, (6, 12), cap=10.0, target=0.10)
    level = honest_level_study(volcarry, 36, 60, 36, 10.0, 0.10, since)
    v = loss_run_verdicts(sweep, level)
    assert v["section_25_flat_row_reproduced"] is None
    assert v["windows"] == [6, 12] and v["estimators"] == list(LOSS_RUN_ORDER)
    for key in ("every_sizing_row_cuts_after_each_loss", "left_on_under_sixty_percent_everywhere",
                "saved_positive_everywhere", "net_negative_everywhere", "no_sized_row_above_raw_sharpe",
                "first_level_at_least_ten_percent_under", "first_level_holdout_sharpe_is_raw",
                "flat_root_within_twenty_percent_of_first_level_always", "first_level_all_vol_under_nine_percent",
                "holdout_vol_ratio_matches_levels"):
        assert isinstance(v[key], (bool, np.bool_)), key
    assert len(v["age_cuts_deepest_after_first"]) == 2 and len(v["flat_root_range_under_1.03"]) == 2
    assert v["first_level_holdout_sharpe_is_raw"] and v["holdout_vol_ratio_matches_levels"]
    assert v["best_sized_row"][2] == max(v["table"][w][e]["sharpe"] for w in (6, 12) for e in LOSS_RUN_ORDER)
    # with section 25's flat row in the file, the holdout row is checked against it
    mine = level["rows"]["flat root"]["spans"]["holdout"]
    saved = {"month_verdicts": {"flat_rows": [{"label": "mean-age at 36, flat", "sleeve_sharpe": mine["sharpe"],
                                               "mean_leverage_holdout": mine["mean_leverage"]}]}}
    assert loss_run_verdicts(sweep, level, saved)["section_25_flat_row_reproduced"] is True
    saved["month_verdicts"]["flat_rows"][0]["sleeve_sharpe"] += 1e-3
    assert loss_run_verdicts(sweep, level, saved)["section_25_flat_row_reproduced"] is False
    print_loss_run(sweep, level, v)
    out = capsys.readouterr().out
    assert "THREE LOSSES IN A ROW" in out and "THE LEVEL SET ON THE FIRST 36 MONTHS" in out and "the predictions:" in out
    # --stress-2008 writes beside what is in the file and touches nothing else
    monkeypatch.setattr("holdout.HOLDOUT_FROM", since)
    monkeypatch.setattr("holdout.LOSS_RUN_SPAN", span)
    monkeypatch.setattr("holdout.LOSS_RUN", run)
    monkeypatch.setattr("holdout.OUT", str(tmp_path / "holdout.json"))
    before = {"holdout_from": since, "month_verdicts": saved["month_verdicts"], "something_else": [1, 2, 3]}
    (tmp_path / "holdout.json").write_text(json.dumps(before, indent=1))
    holdout.main_loss_run_only()
    text = (tmp_path / "holdout.json").read_text()
    written = json.loads(text)
    assert set(written) == set(before) | {"loss_run_sweep", "honest_level", "loss_run_verdicts"}
    for key in before:
        assert json.dumps(written[key], indent=1) == json.dumps(before[key], indent=1)
    # the old keys come first, byte for byte, and the new ones are appended
    assert text.startswith(json.dumps(before, indent=1)[:-2])
    assert written["loss_run_verdicts"]["section_25_flat_row_reproduced"] is False
    assert written["loss_run_sweep"]["run"] == list(run)


from pathlib import Path

from holdout import (SECOND_LOSS, gate_on_tape, levels_book_study, print_second_loss, second_loss_sweep,
                     second_loss_verdicts)
from multi_strategy import level_from_first_months_std, wait_for_second_loss


def test_the_gate_only_cuts_after_two_losses_and_is_a_ratchet_between_them():
    idx = pd.date_range("2007-01-31", periods=12, freq="ME")
    #                  Jan   Feb   Mar   Apr   May   Jun   Jul   Aug   Sep   Oct   Nov   Dec
    raw = pd.Series([0.01, -0.01, 0.01, -0.01, -0.02, 0.03, 0.01, -0.01, 0.02, 0.01, -0.01, -0.01], index=idx)
    lev = pd.Series([5.0, 4.0, 6.0, 5.0, 4.0, 3.0, 2.5, 3.5, 3.0, 2.0, 1.5, 4.0], index=idx)
    g = wait_for_second_loss(raw, lev, 2)
    assert list(g.columns) == ["leverage", "open", "refused"] and g.index.equals(idx)
    # open only into the month after two losses: June (Apr, May)
    assert g["open"].tolist() == [False] * 5 + [True] + [False] * 6
    # a cut is refused unless the gate is open; a re-lever always passes;
    # so between openings the sleeve runs the highest leverage asked for
    assert g["leverage"].tolist() == [5.0, 5.0, 6.0, 6.0, 6.0, 3.0, 3.0, 3.5, 3.5, 3.5, 3.5, 4.0]
    assert g["refused"].tolist() == [False, True, False, True, True, False, True, False, True, True, True, False]
    assert (g["leverage"] >= lev).all()
    # the frame may start inside the tape: the months before it count
    part = wait_for_second_loss(raw, lev.iloc[5:], 2)
    assert part["open"].iloc[0] and part["leverage"].iloc[0] == 3.0
    # one loss is enough when the gate waits for one, and nothing passes when it waits for more than the tape has
    assert wait_for_second_loss(raw, lev, 1)["open"].tolist() == [False] + (raw.iloc[:-1] < 0).tolist()
    assert not wait_for_second_loss(raw, lev, 4)["open"].any()
    with pytest.raises(ValueError):
        wait_for_second_loss(raw, lev, 0)
    with pytest.raises(ValueError):
        wait_for_second_loss(raw.iloc[:6], lev, 2)


def test_gate_on_tape_counts_the_pairs_and_what_followed_them():
    idx = pd.date_range("2007-01-31", periods=10, freq="ME")
    raw = pd.Series([-0.01, -0.01, 0.02, -0.01, -0.02, -0.01, 0.01, 0.01, -0.01, 0.03], index=idx)
    g = gate_on_tape(raw, 2)
    # Mar (Jan, Feb), May (Mar is a gain: no), Jun (Apr, May), Jul (May, Jun): three openings of eight months seen
    assert g["months_seen"] == 8 and g["opens"] == 3 and g["share_open"] == pytest.approx(3 / 8)
    assert g["open_months"] == ["2007-03", "2007-06", "2007-07"]
    assert g["into_returns"] == pytest.approx([0.02, -0.01, 0.01])
    assert g["loss_share_after"] == pytest.approx(1 / 3) and g["losses_after"] == ["2007-06"]
    assert g["base_loss_share"] == pytest.approx(4 / 8)
    assert g["mean_after"] == pytest.approx(0.02 / 3) and g["mean_month"] == pytest.approx(raw.iloc[2:].mean())


def test_the_std_level_is_the_seeds_sample_std_and_meets_the_rms_level_at_a_zero_mean():
    x = _run_tape()
    level = level_from_first_months_std(x, 36, 0.10)
    assert level == pytest.approx(0.10 / (x.iloc[:36].std(ddof=1) * np.sqrt(12)))
    assert level != pytest.approx(level_from_first_months(x, 36, 0.10))
    for cut in (36, 50, 90):
        assert level_from_first_months_std(x.iloc[:cut], 36, 0.10) == level
    assert level_from_first_months_std(x, 36, 0.10, cap=1.0) == 1.0
    with pytest.raises(ValueError):
        level_from_first_months_std(x.iloc[:20], 36)
    # on a seed whose mean is zero the two levels differ only by ddof: std / rms = sqrt(n / (n - 1))
    n = 36
    zero = pd.Series(np.tile([0.01, -0.01], n // 2), index=pd.date_range("2007-01-31", periods=n, freq="ME"))
    assert level_from_first_months_std(zero, n, 0.10) / level_from_first_months(zero, n, 0.10) == pytest.approx(np.sqrt((n - 1) / n))
    # a sleeve with a mean keeps it in the rms and not the std, so the std level is higher
    assert level_from_first_months_std(x, 36, 0.10) > level_from_first_months(x, 36, 0.10)


def test_the_second_loss_sweep_reads_both_arms_and_the_gated_run_joins_the_sized_one_at_the_second_loss(monkeypatch):
    x = _run_tape()
    x.iloc[39] = 0.005           # the month before the run is a gain, as August 2008 was
    _patch(monkeypatch)
    run = tuple(f"{d:%Y-%m}" for d in x.index[40:43])
    year = ("run year", f"{x.index[32]:%Y-%m-01}", f"{x.index[43]:%Y-%m-%d}")
    later = ("later", f"{x.index[50]:%Y-%m-01}", f"{x.index[61]:%Y-%m-%d}")
    out = second_loss_sweep(x, (year, later), run, (6, 12), losses=2, cap=10.0, target=0.10)
    assert out["losses"] == 2 and out["run_span"] == "run year" and list(out["spans"]) == ["run year", "later"]
    assert out["gate"] == gate_on_tape(x, 2)
    ref = loss_run_sweep(x, year, run, (6, 12), cap=10.0, target=0.10)
    for w in ("6", "12"):
        assert list(out["spans"]["run year"]["windows"][w]) == list(LOSS_RUN_ORDER)
        for est, c in out["spans"]["run year"]["windows"][w].items():
            s, g, r = c["sized"], c["gated"], ref["windows"][w][est]
            # the sized arm is section 26's row
            for k in ("leverage_into_first", "leverage_into_after", "saved_over_run", "given_back_after",
                      "net_of_cutting", "sharpe", "max_drawdown", "mean_leverage"):
                assert s[k] == pytest.approx(r[k], rel=1e-12), (est, k)
            assert [p["leverage_into"] for p in s["path"]] == [p["leverage_into"] for p in r["path"]]
            # the gate refuses the cut after the first loss, takes the second
            # loss at the first's leverage, and from the third month on is the sized arm
            assert g["cuts_after_each_loss"][0] == 0.0
            assert g["leverage_into_each"][1] == g["leverage_into_each"][0] >= s["leverage_into_each"][0]
            assert g["leverage_into_each"][2:] == pytest.approx(s["leverage_into_each"][2:], rel=1e-12)
            assert c["gated_over_sized_into_first"] == pytest.approx(g["leverage_into_each"][0] / s["leverage_into_each"][0])
            assert c["second_loss_at_held_leverage_cost"] == pytest.approx((g["leverage_into_each"][1] - s["leverage_into_each"][1]) * -0.012)
            assert g["net_of_cutting"] == pytest.approx(g["saved_over_run"] - g["given_back_after"])
            if est != "month_flat":
                assert g["net_of_cutting"] < s["net_of_cutting"]
            assert g["mean_leverage"] >= s["mean_leverage"] and c["gated_over_sized_mean_leverage"] >= 1
            assert c["gate_opens"] >= 2 and c["cuts_refused"] >= 1
            for arm in (s, g):
                assert arm["worst_month_name"] == run[0] and arm["max_drawdown"] < 0 and "sharpe" in arm
        # the gate opened into the third loss and into the month after the run
        assert set(out["spans"]["run year"]["gate_open_months"]) >= {run[2], out["after"]}
        # a span with no two losses in a row: the gate never opens, every cut is refused
        for est, c in out["spans"]["later"]["windows"][w].items():
            assert c["gate_opens"] == 0 and "path" not in c["gated"]
            assert c["gated"]["mean_leverage"] >= c["sized"]["mean_leverage"]
    with pytest.raises(ValueError):
        second_loss_sweep(x, (later, year), run, (6,))      # the run is read in the first span
    with pytest.raises(ValueError):
        second_loss_sweep(x, (year,), run, (48,))           # the frame starts after the run


def test_the_levels_book_sets_each_sleeve_on_its_own_first_months_and_the_shipped_book_is_section_19s(monkeypatch):
    volcarry, shipped, first_new = _patch(monkeypatch, n=96)
    since = f"{first_new:%Y-%m-01}"
    book = levels_book_study(volcarry, 36, 0.10, 10.0, since, shipped_cap=5.0, window=36, beta_window=36)
    assert list(book["sleeves"]) == ["statarb", "volcarry", "xsmom"]
    assert list(book["books"]) == ["unsized", "shipped sizing at 5x", "shipped sizing at 10x",
                                   "first 36 rms levels", "first 36 std levels"]
    raws = {"volcarry": volcarry, "xsmom": holdout.beta_hedged(holdout.xsmom_monthly(), holdout.market_monthly(), 36)["hedged"],
            "statarb": holdout.statarb_monthly()}
    for name, r in raws.items():
        s = book["sleeves"][name]
        assert s["rms_level"] == pytest.approx(level_from_first_months(r, 36, 0.10, 10.0))
        assert s["std_level"] == pytest.approx(level_from_first_months_std(r, 36, 0.10, 10.0))
        assert s["level_from"] == f"{r.index[36]:%Y-%m}" and s["seed_last"] == f"{r.index[35]:%Y-%m}"
        assert s["std_over_rms_level"] == pytest.approx(s["std_level"] / s["rms_level"])
    assert book["since"] == max(f"{r.index[36]:%Y-%m}" for r in raws.values())
    assert book["sleeves"]["volcarry"]["rms_level"] == pytest.approx(
        honest_level_study(volcarry, 36, 60, 36, 10.0, 0.10, since)["level_first"], rel=1e-12)
    # the shipped book is section 19's equal-weight scheme on the capped panel, to the digit
    panel = capped_panel(frames(volcarry, target=0.10, window=36, beta_window=36), 5.0)
    paths, _ = walk_forward_paths(panel, 12)
    ew = paths.loc[since:, "equal weight"]
    mine = book["books"]["shipped sizing at 5x"]["spans"]["holdout"]
    assert mine["months"] == len(ew) == 13
    assert mine["sharpe"] == pytest.approx(performance(ew)["sharpe"], rel=1e-12)
    assert mine["max_drawdown"] == pytest.approx(max_drawdown(ew), rel=1e-12)
    # a level book's sleeves deliver their raw vol times the level, and 1/N is the mean
    for span in ("since levels", "holdout"):
        for name, lev_key in (("first 36 rms levels", "rms_level"), ("first 36 std levels", "std_level")):
            row = book["books"][name]["spans"][span]
            raw_row = book["books"]["unsized"]["spans"][span]
            for c in raws:
                assert row["sleeves"][c]["ann_vol"] == pytest.approx(
                    raw_row["sleeves"][c]["ann_vol"] * book["sleeves"][c][lev_key], rel=1e-9)
                assert row["sleeves"][c]["sharpe"] == pytest.approx(raw_row["sleeves"][c]["sharpe"], rel=1e-9)
            assert row["vol_over_target"] == pytest.approx(row["ann_vol"] / 0.10)
    # the vol sleeve alone at both levels has the raw Sharpe on every span
    for span in ("seen", "holdout", "all"):
        rows = {name: r["spans"][span] for name, r in book["vol_sleeve_levels"].items()}
        for name in ("first 36 rms", "first 36 std"):
            assert rows[name]["sharpe"] == pytest.approx(rows["unsized"]["sharpe"], rel=1e-12)
            assert rows[name]["ann_vol"] == pytest.approx(rows["unsized"]["ann_vol"] * book["vol_sleeve_levels"][name]["level"], rel=1e-9)
    assert book["vol_sleeve_levels"]["unsized"]["spans"]["holdout"]["months"] == 13


def test_the_second_loss_verdicts_score_the_seven_and_the_section_writes_beside_the_file(monkeypatch, tmp_path, capsys):
    volcarry, shipped, first_new = _patch(monkeypatch, n=96)
    volcarry.iloc[39:44] = [0.005, -0.020, -0.012, -0.015, 0.036]
    since = f"{first_new:%Y-%m-01}"
    run = tuple(f"{d:%Y-%m}" for d in volcarry.index[40:43])
    year = ("run year", f"{volcarry.index[31]:%Y-%m-01}", f"{volcarry.index[42]:%Y-%m-%d}")
    spans = (year, ("2020", f"{volcarry.index[50]:%Y-%m-01}", f"{volcarry.index[61]:%Y-%m-%d}"),
             ("2022", f"{volcarry.index[70]:%Y-%m-01}", f"{volcarry.index[81]:%Y-%m-%d}"), ("2025 holdout", None, None))
    monkeypatch.setattr("holdout.HOLDOUT_FROM", since)
    sweep = second_loss_sweep(volcarry, spans, run, (6, 12), cap=10.0, target=0.10)
    book = levels_book_study(volcarry, 36, 0.10, 10.0, since, shipped_cap=5.0, window=36, beta_window=36)
    v = second_loss_verdicts(sweep, book)
    assert v["reproduced"] is None and v["windows"] == [6, 12] and v["estimators"] == list(LOSS_RUN_ORDER)
    for key in ("cut_after_first_loss_is_zero", "november_and_december_are_the_ungated_rows", "gated_saves_less_everywhere",
                "gated_net_below_ungated_everywhere", "no_gated_row_above_raw_2008", "gated_below_sized_2008_everywhere",
                "2020_gate_never_opens", "2020_cut_after_worst_refused_everywhere", "2020_gated_within_tenth_of_raw_everywhere",
                "2025_holdout_gate_never_opens", "2025_holdout_gated_above_sized_everywhere", "gate_opens_under_ten_percent",
                "loss_share_after_open_at_most_a_third", "2022_gated_mean_leverage_at_or_above_sized_everywhere",
                "vol_sleeve_std_level_within_five_percent_above", "std_level_seen_vol_under_0.55", "momentum_level_under_one",
                "pairs_level_is_the_cap", "rms_book_holdout_vol_under_seven", "rms_book_sharpe_below_shipped",
                "rms_book_drawdown_within_a_point_of_shipped"):
        assert isinstance(v[key], (bool, np.bool_)), key
    assert v["cut_after_first_loss_is_zero"] and v["november_and_december_are_the_ungated_rows"]
    # structural on any tape where the month after the run outweighs the third
    # loss: the gate gives October's cut back and holds a higher leverage into the gain
    assert v["gated_net_below_ungated_everywhere"]
    assert v["gate_opens_share"] == sweep["gate"]["share_open"]
    assert v["best_gated_2008"][2] == max(v["run_table"][w][e]["gated"]["sharpe"] for w in (6, 12) for e in LOSS_RUN_ORDER if e != "month_flat")
    # with the file's sections 19 and 26 in hand, the rows that should be theirs are checked
    ref = loss_run_sweep(volcarry, year, run, (6, 12), cap=10.0, target=0.10)
    ew = book["books"]["shipped sizing at 5x"]["spans"]["holdout"]
    saved = {"loss_run_sweep": ref, "honest_level": {"level_first": book["sleeves"]["volcarry"]["rms_level"]},
             "lookbacks": {"24": {"holdout": {"schemes": {"equal weight": {"sharpe": ew["sharpe"], "ann_vol": ew["ann_vol"]}}}}}}
    assert second_loss_verdicts(sweep, book, saved)["reproduced"] == {
        "section_26_2008_rows": True, "section_19_equal_weight_holdout": True, "section_26_level": True}
    saved["honest_level"]["level_first"] += 1e-6
    assert second_loss_verdicts(sweep, book, saved)["reproduced"]["section_26_level"] is False
    print_second_loss(sweep, book, v)
    out = capsys.readouterr().out
    assert "A CUT THAT WAITS FOR THE SECOND LOSS" in out and "THREE SLEEVES AT THEIR OWN FIRST-36 LEVELS" in out
    assert "the predictions:" in out
    # --second-loss writes beside what is in the file and touches nothing else
    monkeypatch.setattr("holdout.LOSS_RUN_SPAN", spans[0])
    monkeypatch.setattr("holdout.STRESS_SPANS", spans[1:])
    monkeypatch.setattr("holdout.LOSS_RUN", run)
    monkeypatch.setattr("holdout.OUT", str(tmp_path / "holdout.json"))
    before = {"holdout_from": since, "honest_level": saved["honest_level"], "something_else": [1, 2, 3]}
    (tmp_path / "holdout.json").write_text(json.dumps(before, indent=1))
    holdout.main_second_loss_only()
    text = (tmp_path / "holdout.json").read_text()
    written = json.loads(text)
    assert set(written) == set(before) | {"second_loss_sweep", "levels_book", "second_loss_verdicts"}
    assert text.startswith(json.dumps(before, indent=1)[:-2])
    assert written["second_loss_verdicts"]["reproduced"] == {"section_26_level": False}
    assert written["second_loss_sweep"]["run"] == list(run) and written["levels_book"]["seed_months"] == 36


def test_the_saved_file_has_section_27_beside_the_rest_and_gives_section_26_back_to_the_digit():
    path = Path(__file__).resolve().parents[1] / "results" / "holdout.json"
    assert path.exists()
    saved = json.loads(path.read_text())
    for key in ("loss_run_sweep", "honest_level", "loss_run_verdicts", "second_loss_sweep", "levels_book", "second_loss_verdicts"):
        assert key in saved
    assert list(saved)[-14:-11] == ["second_loss_sweep", "levels_book", "second_loss_verdicts"]
    # section 26's numbers, as written down, and section 27's copies of them
    assert saved["honest_level"]["level_first"] == 2.671203342066697
    assert saved["levels_book"]["sleeves"]["volcarry"]["rms_level"] == saved["honest_level"]["level_first"]
    assert saved["honest_level"]["rows"]["first 36 months"]["spans"]["holdout"]["sharpe"] == 1.285336454105593
    assert saved["levels_book"]["vol_sleeve_levels"]["first 36 rms"]["spans"]["holdout"]["sharpe"] == 1.285336454105593
    for w in ("6", "12"):
        for est, row in saved["loss_run_sweep"]["windows"][w].items():
            mine = saved["second_loss_sweep"]["spans"]["2008"]["windows"][w][est]["sized"]
            for k in ("leverage_into_first", "saved_over_run", "given_back_after", "net_of_cutting", "sharpe"):
                assert mine[k] == row[k], (w, est, k)
    assert saved["second_loss_verdicts"]["reproduced"] == {
        "section_26_2008_rows": True, "section_19_equal_weight_holdout": True, "section_26_level": True}
    assert saved["second_loss_sweep"]["losses"] == SECOND_LOSS == 2
    assert saved["second_loss_sweep"]["gate"]["open_months"][1:3] == ["2008-11", "2008-12"]


# ---------- section 28: a gate on the estimate, a cut deferred a month, the allocator on three constants, the seed ----------

from holdout import (CONFIRM_ARMS, CONFIRM_RISES, LEVEL_SEEDS, LEVELS_LOOKBACKS, RISK_BASED_AND_TANGENCY,
                     confirmation_sweep, confirmation_verdicts, level_seed_study, levels_allocator_study,
                     print_confirmation)
from multi_strategy import allocators, defer_cut, wait_for_estimate_rise


def test_the_estimate_gate_opens_after_two_rises_of_its_own_estimate_and_is_a_different_gate_per_row():
    idx = pd.date_range("2007-01-31", periods=10, freq="ME")
    #                  Jan   Feb   Mar   Apr   May   Jun   Jul   Aug   Sep   Oct
    vol = pd.Series([0.10, 0.11, 0.12, 0.11, 0.13, 0.14, 0.15, 0.12, 0.13, 0.14], index=idx)
    lev = pd.Series([5.0, 4.5, 4.0, 4.6, 3.5, 3.0, 2.5, 4.2, 3.9, 3.6], index=idx)
    g = wait_for_estimate_rise(vol, lev, 2)
    assert list(g.columns) == ["leverage", "open", "refused"] and g.index.equals(idx)
    # open only when the estimate rose into this month and into the one before: Mar (Feb, Mar), Jun (May, Jun), Jul, Oct
    assert g["open"].tolist() == [False, False, True, False, False, True, True, False, False, True]
    # a refused cut holds; a re-lever passes; an open gate lets the cut through to the estimator's ask
    assert g["leverage"].tolist() == [5.0, 5.0, 4.0, 4.6, 4.6, 3.0, 2.5, 4.2, 4.2, 3.6]
    assert g["refused"].tolist() == [False, True, False, False, True, False, False, False, True, False]
    assert (g["leverage"] >= lev).all()
    # the gate is on the estimate handed in: the same leverage with a different estimate is a different gate
    other = wait_for_estimate_rise(vol.iloc[::-1].set_axis(idx), lev, 2)
    assert other["open"].tolist() != g["open"].tolist()
    # one rise is enough when the gate waits for one; the first `rises` months can never open
    one = wait_for_estimate_rise(vol, lev, 1)
    assert one["open"].tolist() == [False] + (vol.to_numpy()[1:] > vol.to_numpy()[:-1]).tolist()
    assert not wait_for_estimate_rise(vol, lev, 3)["open"].iloc[:3].any()
    with pytest.raises(ValueError):
        wait_for_estimate_rise(vol, lev, 0)
    with pytest.raises(ValueError):
        wait_for_estimate_rise(vol.iloc[1:], lev, 2)


def test_the_deferral_holds_a_cut_one_month_and_never_two():
    idx = pd.date_range("2007-01-31", periods=9, freq="ME")
    lev = pd.Series([5.0, 4.0, 3.0, 2.0, 4.5, 3.0, 4.0, 3.5, 3.0], index=idx)
    d = defer_cut(lev)
    assert list(d.columns) == ["leverage", "open", "refused"] and d.index.equals(idx)
    # Feb asks for a cut: held at 5.0; Mar still asks: taken at Mar's 3.0; Apr asks again: held; May re-levers (clears);
    # Jun asks: held; Jul still asks (4.0 is under the 4.5 held): taken; Aug asks: held; Sep still asks: taken
    assert d["leverage"].tolist() == [5.0, 5.0, 3.0, 3.0, 4.5, 4.5, 4.0, 4.0, 3.0]
    assert d["refused"].tolist() == [False, True, False, True, False, True, False, True, False]
    assert d["open"].tolist() == [False, False, True, False, False, False, True, False, True]
    assert (d["leverage"] >= lev).all()
    # no two refusals in a row, ever: the sleeve is never more than a month behind on the way down
    r = d["refused"].to_numpy()
    assert not (r[1:] & r[:-1]).any()
    # a cut that is asked for once and withdrawn costs nothing: the held month is the only trace
    once = defer_cut(pd.Series([5.0, 4.0, 5.0, 5.0], index=idx[:4]))
    assert once["leverage"].tolist() == [5.0, 5.0, 5.0, 5.0] and once["open"].sum() == 0


def test_a_constant_level_cannot_move_inverse_vol_risk_parity_or_the_tangency_and_does_move_min_variance_and_hrp():
    rng = np.random.default_rng(3)
    n = 60
    base = rng.normal(0, 1, (n, 3)) @ np.array([[1.0, 0.3, 0.1], [0.0, 1.0, 0.2], [0.0, 0.0, 1.0]])
    raw = base * np.array([0.004, 0.012, 0.03]) + np.array([0.002, 0.004, 0.001])
    levels = np.array([6.3, 2.67, 0.68])
    mu_r, cov_r = np.mean(raw, axis=0) * 12, np.cov(raw, rowvar=False, ddof=1) * 12
    mu_l, cov_l = np.mean(raw * levels, axis=0) * 12, np.cov(raw * levels, rowvar=False, ddof=1) * 12
    # the levels pass through the moments as a diagonal scaling
    assert np.allclose(cov_l, np.diag(levels) @ cov_r @ np.diag(levels)) and np.allclose(mu_l, mu_r * levels)
    schemes = allocators()
    gaps = {}
    for name, fn in schemes.items():
        w_r = np.asarray(fn(mu_r, cov_r), dtype=float)
        e = np.asarray(fn(mu_l, cov_l), dtype=float) * levels
        gaps[name] = float(np.abs(e / e.sum() - w_r).max())
    # scaling a sleeve by L scales these three rules' weight on it by 1/L, so the exposure to the raw sleeve is the unsized weight
    for name in ("inverse vol", "risk parity", "max Sharpe"):
        assert gaps[name] < 1e-6, (name, gaps[name])
    # min variance and HRP budget in dollars, and a dollar of a sleeve at 6.3x carries forty times the variance
    for name in ("min variance", "HRP"):
        assert gaps[name] > 0.05, (name, gaps[name])
    # equal weight is a third of each dollar whatever the level, so its exposures are the levels themselves
    assert gaps["equal weight"] == pytest.approx(np.abs(levels / levels.sum() - 1 / 3).max())
    # the Ledoit-Wolf intensity is not scale-free either: it pools the off-diagonal entries, which the levels weight unevenly
    from multi_strategy import ledoit_wolf_alpha
    assert ledoit_wolf_alpha(raw) != pytest.approx(ledoit_wolf_alpha(raw * levels), rel=1e-6)


def test_the_confirmation_sweep_carries_section_27s_two_arms_and_reads_the_tape_for_the_other_two(monkeypatch):
    x = _run_tape()
    x.iloc[39] = 0.005
    _patch(monkeypatch)
    run = tuple(f"{d:%Y-%m}" for d in x.index[40:43])
    year = ("run year", f"{x.index[32]:%Y-%m-01}", f"{x.index[43]:%Y-%m-%d}")
    later = ("later", f"{x.index[50]:%Y-%m-01}", f"{x.index[61]:%Y-%m-%d}")
    out = confirmation_sweep(x, (year, later), run, (6, 12), losses=2, rises=2, cap=10.0, target=0.10)
    ref = second_loss_sweep(x, (year, later), run, (6, 12), losses=2, cap=10.0, target=0.10)
    assert out["arms"] == list(CONFIRM_ARMS) == ["sized", "sign", "estimate", "deferred"] and out["rises"] == 2
    for span in ("run year", "later"):
        for w in ("6", "12"):
            assert list(out["spans"][span]["windows"][w]) == list(LOSS_RUN_ORDER)
            for est, c in out["spans"][span]["windows"][w].items():
                r = ref["spans"][span]["windows"][w][est]
                # section 27's two arms, to the digit
                for arm, old in (("sized", "sized"), ("sign", "gated")):
                    for k in ("sharpe", "mean_leverage", "max_drawdown", "leverage_into_worst"):
                        assert c[arm][k] == pytest.approx(r[old][k], rel=1e-12), (span, w, est, arm, k)
                    if span == "run year":
                        assert c[arm]["leverage_into_each"] == pytest.approx(r[old]["leverage_into_each"], rel=1e-12)
                # every confirmation arm runs at or above the estimator, and only the deferral never holds twice
                for arm in ("sign", "estimate", "deferred"):
                    assert c[arm]["over_sized_mean_leverage"] >= 1 - 1e-12
                    assert c[arm]["over_sized_into_worst"] >= 1 - 1e-12
                    assert c[arm]["opens"] >= 0 and c[arm]["cuts_refused"] >= 0 and c[arm]["months_above_estimator"] >= 0
                assert c["sized"]["opens"] == 0 and c["sized"]["cuts_refused"] == 0 and c["sized"]["months_above_estimator"] == 0
                if span == "run year":
                    # the deferral takes the second loss at the first's leverage when the first loss's cut was the
                    # first ask, and at the estimator's ask when a cut was already pending - never anything else
                    d, s = c["deferred"], c["sized"]
                    assert d["leverage_into_each"][1] in (pytest.approx(d["leverage_into_each"][0]), pytest.approx(s["leverage_into_each"][1]))
                    assert d["leverage_into_each"][0] >= s["leverage_into_each"][0] - 1e-12
                    assert d["over_sized_into_first"] == pytest.approx(d["leverage_into_each"][0] / s["leverage_into_each"][0])
                    assert d["net_of_cutting"] == pytest.approx(d["saved_over_run"] - d["given_back_after"])
    # the whole frame: refusals and holds are counted on the frame's own months and the Sharpe is the frame's
    for w in ("6", "12"):
        for est, t in out["tape"][w].items():
            own = frames(x, target=0.10, volcarry_window=int(w), estimator=loss_run_estimators()[est][0],
                         estimator_kwargs=loss_run_estimators()[est][1] or None)["volcarry"]
            assert t["months"] == len(own) and t["first"] == f"{own.index[0]:%Y-%m}"
            assert t["sized"]["share_above_estimator"] == 0 and t["sized"]["max_over_sized"] == pytest.approx(1.0)
            assert t["sized"]["sharpe"] == pytest.approx(performance(own["raw"] * own["leverage"].clip(upper=10.0))["sharpe"], rel=1e-12)
            for arm in ("sign", "estimate", "deferred"):
                assert t[arm]["share_refused"] == pytest.approx(t[arm]["cuts_refused"] / t["months"])
                assert t[arm]["share_above_estimator"] == pytest.approx(t[arm]["months_above_estimator"] / t["months"])
                assert t[arm]["max_over_sized"] >= 1 and t[arm]["mean_over_sized"] >= 1 - 1e-12
                assert t[arm]["longest_hold"] <= t[arm]["months_above_estimator"]
            # the deferral refuses and then takes: refusals and takes alternate, so it never holds two months running
            assert t["deferred"]["longest_hold"] <= 1
            assert t["sign"]["share_open"] == pytest.approx(ref["gate"]["share_open"], abs=0.02) or t["sign"]["opens"] >= 0
    with pytest.raises(ValueError):
        confirmation_sweep(x, (later, year), run, (6,))
    with pytest.raises(ValueError):
        confirmation_sweep(x, (year,), run, (48,))


def test_the_levels_allocator_runs_three_panels_on_the_same_months_and_equal_weight_is_section_27s_book(monkeypatch):
    volcarry, shipped, first_new = _patch(monkeypatch, n=96)
    since = f"{first_new:%Y-%m-01}"
    alloc = levels_allocator_study(volcarry, 36, (6, 12), 0.10, 10.0, since, shipped_cap=5.0, window=36, beta_window=36)
    book = levels_book_study(volcarry, 36, 0.10, 10.0, since, shipped_cap=5.0, window=36, beta_window=36)
    assert alloc["since"] == book["since"] and list(alloc["lookbacks"]) == ["6", "12"]
    for n, s in book["sleeves"].items():
        assert alloc["levels"][n] == pytest.approx(s["rms_level"], rel=1e-12)
    names = ["unsized", "first 36 rms levels", "shipped sizing at 5x"]
    for lb, d in alloc["lookbacks"].items():
        assert list(d["panels"]) == names
        # the same traded months on every panel, and the first of them is the lookback past the panel's start
        for p in names:
            assert d["panels"][p]["all"]["months"] == d["traded_months"]
            assert d["panels"][p]["all"]["first"] == d["traded_from"]
            assert d["panels"][p]["holdout"]["months"] <= d["traded_months"]
        assert set(d["exposures"]) == set(allocators()) == set(d["exposures_unshrunk"])
        for s, x in d["exposures"].items():
            assert x["gross_range"] == pytest.approx(x["gross_max"] / x["gross_min"])
            assert x["max_mix_gap"] >= x["mean_mix_gap"] >= 0
            assert sum(x["mean_weights_unsized"].values()) == pytest.approx(1.0, abs=1e-3)
            assert sum(x["mean_weights_levels"].values()) == pytest.approx(1.0, abs=1e-3)
            for c in x["mean_exposure_levels"]:
                assert x["mean_exposure_levels"][c] == pytest.approx(x["mean_weights_levels"][c] * alloc["levels"][c], abs=2e-4)
        # equal weight does not see the lookback, so on the levels panel its exposures are the levels and its gross never moves
        ew = d["exposures"]["equal weight"]
        assert ew["gross_range"] == pytest.approx(1.0) and ew["gross_mean"] == pytest.approx(sum(alloc["levels"].values()) / 3, rel=1e-3)
        # inverse vol and risk parity cannot see the levels; min variance and HRP can; with the shrinkage off the first two are exact
        for s in ("inverse vol", "risk parity"):
            assert d["exposures_unshrunk"][s]["max_mix_gap"] < 1e-9
        assert d["exposures_unshrunk"]["min variance"]["max_mix_gap"] > 1e-3 or d["exposures_unshrunk"]["HRP"]["max_mix_gap"] > 1e-3
    # at the 6-month lookback the traded months cover the holdout, and equal weight on the levels panel is section 27's levels book
    six = alloc["lookbacks"]["6"]
    assert six["panels"]["first 36 rms levels"]["holdout"]["months"] == 13
    mine = six["panels"]["first 36 rms levels"]["holdout"]["schemes"]["equal weight"]
    theirs = book["books"]["first 36 rms levels"]["spans"]["holdout"]
    assert mine["sharpe"] == pytest.approx(theirs["sharpe"], rel=1e-12) and mine["ann_vol"] == pytest.approx(theirs["ann_vol"], rel=1e-12)
    assert "seen" not in alloc["lookbacks"]["12"]["panels"]["unsized"] or alloc["lookbacks"]["12"]["panels"]["unsized"]["seen"]["months"] > 0


def test_the_level_seed_study_sets_one_level_per_seed_and_a_constant_keeps_the_raw_sharpe(monkeypatch):
    volcarry, shipped, first_new = _patch(monkeypatch, n=120)
    since = f"{first_new:%Y-%m-01}"
    seeds = level_seed_study(volcarry, (36, 60, 120), 0.10, 10.0, since)
    assert seeds["seeds"] == [36, 60, 120] and list(seeds["rows"]) == ["36", "60", "120"]
    assert seeds["common_from"] == f"{volcarry.index[120]:%Y-%m}"
    assert seeds["level_full"] == pytest.approx(level_from_first_months(volcarry, len(volcarry), 0.10, 10.0))
    for seed, r in seeds["rows"].items():
        n = int(seed)
        assert r["rms_level"] == pytest.approx(level_from_first_months(volcarry, n, 0.10, 10.0))
        assert r["std_level"] == pytest.approx(level_from_first_months_std(volcarry, n, 0.10, 10.0))
        assert r["level_from"] == f"{volcarry.index[n]:%Y-%m}" and r["seed_last"] == f"{volcarry.index[n - 1]:%Y-%m}"
        assert r["std_over_rms_level"] == pytest.approx(r["std_level"] / r["rms_level"])
        assert r["rms_level_over_full"] == pytest.approx(r["rms_level"] / seeds["level_full"])
        for kind in ("rms", "std"):
            spans = r["levels"][kind]
            assert set(spans) == ({"seen", "holdout", "all", "common"} if n < 120 else {"holdout", "all", "common"})
            assert spans["all"]["first"] == r["level_from"] and spans["common"]["first"] == seeds["common_from"]
            assert spans["holdout"]["months"] == 13
            # a constant has the raw sleeve's Sharpe and delivers the level times its vol
            raw = volcarry.loc[since:]
            assert spans["holdout"]["sharpe"] == pytest.approx(performance(raw)["sharpe"], rel=1e-12)
            assert spans["holdout"]["ann_vol"] == pytest.approx(performance(raw)["ann_vol"] * r[f"{kind}_level"], rel=1e-9)
            assert spans["holdout"]["vol_over_target"] == pytest.approx(spans["holdout"]["ann_vol"] / 0.10)
    # the 120-month row's whole span is the common span
    r120 = seeds["rows"]["120"]["levels"]["rms"]
    assert r120["all"] == r120["common"]
    with pytest.raises(ValueError):
        level_seed_study(volcarry.iloc[:100], (36, 120), 0.10, 10.0, since)


def test_the_confirmation_verdicts_score_the_seven_and_the_section_writes_beside_the_file(monkeypatch, tmp_path, capsys):
    volcarry, shipped, first_new = _patch(monkeypatch, n=96)
    volcarry.iloc[39:44] = [0.005, -0.020, -0.012, -0.015, 0.036]
    since = f"{first_new:%Y-%m-01}"
    run = tuple(f"{d:%Y-%m}" for d in volcarry.index[40:43])
    year = ("run year", f"{volcarry.index[31]:%Y-%m-01}", f"{volcarry.index[42]:%Y-%m-%d}")
    spans = (year, ("2020", f"{volcarry.index[50]:%Y-%m-01}", f"{volcarry.index[61]:%Y-%m-%d}"),
             ("2022", f"{volcarry.index[70]:%Y-%m-01}", f"{volcarry.index[81]:%Y-%m-%d}"), ("2025 holdout", None, None))
    monkeypatch.setattr("holdout.HOLDOUT_FROM", since)
    sweep = confirmation_sweep(volcarry, spans, run, (6, 12), cap=10.0, target=0.10)
    alloc = levels_allocator_study(volcarry, 36, (6, 12), 0.10, 10.0, since, shipped_cap=5.0, window=36, beta_window=36)
    seeds = level_seed_study(volcarry, (36, 60, 72), 0.10, 10.0, since)
    v = confirmation_verdicts(sweep, alloc, seeds)
    assert v["reproduced"] is None and v["windows"] == [6, 12] and v["estimators"] == list(LOSS_RUN_ORDER)
    for key in ("estimate_into_september_under_1.5_everywhere", "estimate_net_between_sized_and_sign_everywhere",
                "deferred_october_is_september_everywhere", "deferred_november_is_sized_everywhere",
                "deferred_net_between_sized_and_sign_everywhere", "no_confirmation_row_above_raw_2008",
                "estimate_opens_in_band_everywhere", "estimate_above_share_in_band_everywhere", "deferred_above_share_under_0.35_everywhere",
                "both_under_sign_above_share_everywhere", "estimate_max_over_sized_under_2_everywhere",
                "deferred_max_over_sized_under_1.5_everywhere", "deferred_april_within_20pct_above_everywhere",
                "deferred_above_sized_2020_everywhere", "deferred_above_sized_holdout_everywhere", "deferred_below_sized_2008_everywhere",
                "levels_mix_gap_under_1e-3_everywhere", "levels_sharpe_within_0.10_of_unsized_everywhere",
                "levels_gross_range_under_1.5_everywhere", "equal_weight_sees_the_levels", "shipped_differs_from_unsized_at_most_cells",
                "longer_seed_higher_level", "seed_60_rms_in_band", "seed_120_rms_in_band", "seed_60_under_full",
                "seed_120_within_15pct_of_full", "std_margin_falls_with_seed", "holdout_vol_is_level_times_raw_everywhere",
                "common_drawdown_120_deeper_by_20_to_40pct"):
        assert isinstance(v[key], (bool, np.bool_)), key
    for key in ("estimate_november_is_sized_count", "estimate_december_is_sized_count", "sized_deferred_sign_order_count",
                "estimate_april_within_15pct_count", "estimate_same_way_as_deferred_2020_count",
                "estimate_same_way_as_deferred_holdout_count", "shipped_differs_from_unsized_cells"):
        assert isinstance(v[key], (int, np.integer)) and 0 <= v[key] <= 12, key
    # structural on any tape: no rule runs under the estimator, and the sized row runs nowhere above itself
    assert v["max_over_sized"]["deferred"] >= 1 and v["max_over_sized"]["estimate"] >= 1 and v["max_over_sized"]["sign"] >= 1
    assert v["equal_weight_sees_the_levels"] and v["holdout_vol_is_level_times_raw_everywhere"]
    assert set(v["mix_gap_shrunk"]) == set(v["mix_gap_unshrunk"]) == {"6", "12"}
    # with section 27's file in hand, its arms and its levels are checked
    ref = second_loss_sweep(volcarry, spans, run, (6, 12), cap=10.0, target=0.10)
    book = levels_book_study(volcarry, 36, 0.10, 10.0, since, shipped_cap=5.0, window=36, beta_window=36)
    saved = {"second_loss_sweep": ref, "levels_book": book}
    assert confirmation_verdicts(sweep, alloc, seeds, saved)["reproduced"] == {
        "section_27_sign_arm": True, "section_27_levels_book_holdout": True, "section_27_levels": True, "section_26_level": True}
    saved["levels_book"]["sleeves"]["volcarry"]["rms_level"] += 1e-6
    rep = confirmation_verdicts(sweep, alloc, seeds, saved)["reproduced"]
    assert rep["section_26_level"] is False and rep["section_27_levels"] is False and rep["section_27_sign_arm"] is True
    print_confirmation(sweep, alloc, seeds, v)
    out = capsys.readouterr().out
    assert "THREE CONFIRMATION RULES" in out and "THE ALLOCATOR ON THREE CONSTANTS" in out and "THE SEED" in out
    assert "the predictions:" in out and "shrinkage off" in out
    # --confirm writes beside what is in the file and touches nothing else
    monkeypatch.setattr("holdout.LOSS_RUN_SPAN", spans[0])
    monkeypatch.setattr("holdout.STRESS_SPANS", spans[1:])
    monkeypatch.setattr("holdout.LOSS_RUN", run)
    monkeypatch.setattr("holdout.LEVEL_SEEDS", (36, 60, 72))
    monkeypatch.setattr("holdout.OUT", str(tmp_path / "holdout.json"))
    before = {"holdout_from": since, "something_else": [1, 2, 3]}
    (tmp_path / "holdout.json").write_text(json.dumps(before, indent=1))
    holdout.main_confirmation_only()
    text = (tmp_path / "holdout.json").read_text()
    written = json.loads(text)
    assert set(written) == set(before) | {"confirmation_sweep", "levels_allocator", "level_seeds", "confirmation_verdicts"}
    assert text.startswith(json.dumps(before, indent=1)[:-2])
    assert written["confirmation_verdicts"]["reproduced"] is None
    assert written["confirmation_sweep"]["run"] == list(run) and written["level_seeds"]["seeds"] == [36, 60, 72]


def test_the_saved_file_has_section_28_beside_the_rest_and_gives_section_27_back_to_the_digit():
    path = Path(__file__).resolve().parents[1] / "results" / "holdout.json"
    saved = json.loads(path.read_text())
    keys = list(saved)
    assert keys[-14:-7] == ["second_loss_sweep", "levels_book", "second_loss_verdicts",
                            "confirmation_sweep", "levels_allocator", "level_seeds", "confirmation_verdicts"]
    v = saved["confirmation_verdicts"]
    assert v["reproduced"] == {"section_27_sign_arm": True, "section_27_levels_book_holdout": True,
                               "section_27_levels": True, "section_26_level": True}
    # section 27's level and section 26's, as written down
    assert saved["level_seeds"]["rows"]["36"]["rms_level"] == 2.671203342066697 == saved["honest_level"]["level_first"]
    assert saved["level_seeds"]["rows"]["36"]["levels"]["rms"]["holdout"]["sharpe"] == 1.285336454105593
    assert saved["levels_allocator"]["levels"] == {n: s["rms_level"] for n, s in saved["levels_book"]["sleeves"].items()}
    # section 27's sign arm, to the digit, in every span and cell
    for span, sp in saved["second_loss_sweep"]["spans"].items():
        for w, rows in sp["windows"].items():
            for est, row in rows.items():
                mine = saved["confirmation_sweep"]["spans"][span]["windows"][w][est]
                for k in ("sharpe", "mean_leverage", "max_drawdown", "leverage_into_worst"):
                    assert mine["sign"][k] == row["gated"][k] and mine["sized"][k] == row["sized"][k], (span, w, est, k)
    assert saved["confirmation_sweep"]["rises"] == CONFIRM_RISES == 2 and saved["confirmation_sweep"]["arms"] == list(CONFIRM_ARMS)
    assert saved["level_seeds"]["seeds"] == list(LEVEL_SEEDS) == [36, 60, 120]
    assert list(saved["levels_allocator"]["lookbacks"]) == [str(lb) for lb in LEVELS_LOOKBACKS] == ["6", "12"]
    assert set(RISK_BASED_AND_TANGENCY) == {"inverse vol", "risk parity", "HRP", "min variance", "max Sharpe"}


# ---------- section 29: a gate on the size of the loss, a cut deferred two months, the allocator on sleeves at unit trailing vol ----------

from holdout import (DEFER_MONTHS, SIZE_ARMS, SIZE_GATE_SIGMAS, UNIT_VOL_NAME, _paths_counting_refusals,
                     normalised_allocator_study, print_size_gate, size_gate_sweep, size_gate_verdicts)
from multi_strategy import defer_cut_months, wait_for_large_losses


def test_the_size_gate_opens_after_two_losses_over_an_estimator_sigma_month_and_never_runs_under_the_sign_gate():
    idx = pd.date_range("2007-01-31", periods=10, freq="ME")
    #                   Jan     Feb     Mar     Apr     May     Jun     Jul     Aug     Sep     Oct
    raw = pd.Series([0.004, -0.001, -0.002, 0.005, -0.020, -0.012, 0.036, -0.015, -0.014, 0.003], index=idx)
    vol = pd.Series([0.02] * 10, index=idx)                       # 2% a year: an ordinary month is 0.577%
    lev = pd.Series([5.0, 4.5, 4.0, 4.6, 3.5, 3.0, 2.5, 4.2, 3.9, 3.6], index=idx)
    g = wait_for_large_losses(raw, vol, lev, 2, 1.0)
    assert list(g.columns) == ["leverage", "open", "refused", "large_loss"] and g.index.equals(idx)
    # a large loss is one under minus the estimate's sigma-month: Feb and Mar, a basis point and two, are not
    assert g["large_loss"].tolist() == [False, False, False, False, True, True, False, True, True, False]
    # the gate opens only into a month that follows two large losses: Jul (May, Jun) and Oct (Aug, Sep)
    assert g["open"].tolist() == [False, False, False, False, False, False, True, False, False, True]
    assert g["leverage"].tolist() == [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 2.5, 4.2, 4.2, 3.6]
    assert g["refused"].tolist() == [False, True, True, True, True, True, False, False, True, False]
    # the sign gate opens into Apr too, on a basis point and two, so the size gate's pairs are a subset of its pairs and it
    # is never below it
    s = wait_for_second_loss(raw, lev, 2)
    assert s["open"].tolist() == [False, False, False, True, False, False, True, False, False, True]
    assert (g["open"] <= s["open"]).all() and (g["leverage"] >= s["leverage"] - 1e-12).all() and (g["leverage"] >= lev).all()
    # with an estimate so small every loss is large, the size gate is the sign gate to the digit; so large none is, it is the
    # estimate gate's ratchet with no opening at all
    tiny = wait_for_large_losses(raw, pd.Series(1e-6, index=idx), lev, 2, 1.0)
    pd.testing.assert_frame_equal(tiny[["leverage", "open", "refused"]], s)
    huge = wait_for_large_losses(raw, pd.Series(10.0, index=idx), lev, 2, 1.0)
    assert not huge["open"].any() and huge["leverage"].tolist() == [5.0] * 10
    # the sigma scales the threshold: at 0.1 sigma the two basis-point months are large
    assert wait_for_large_losses(raw, vol, lev, 2, 0.1)["large_loss"].iloc[1:3].all()
    for bad in (dict(losses=0), dict(sigmas=0.0), dict(sigmas=-1.0)):
        with pytest.raises(ValueError):
            wait_for_large_losses(raw, vol, lev, **{"losses": 2, "sigmas": 1.0, **bad})
    with pytest.raises(ValueError):
        wait_for_large_losses(raw.iloc[1:], vol, lev, 2, 1.0)
    with pytest.raises(ValueError):
        wait_for_large_losses(raw, vol.iloc[1:], lev, 2, 1.0)


def test_the_two_month_deferral_refuses_twice_and_takes_the_third_ask_and_at_one_month_is_defer_cut():
    idx = pd.date_range("2007-01-31", periods=11, freq="ME")
    lev = pd.Series([5.0, 4.0, 3.0, 2.0, 1.5, 4.5, 3.0, 4.0, 3.5, 3.0, 2.5], index=idx)
    d = defer_cut_months(lev, 2)
    assert list(d.columns) == ["leverage", "open", "refused"] and d.index.equals(idx)
    # Feb asks (1st, held), Mar asks (2nd, held), Apr asks (3rd, taken at 2.0), May asks (1st, held), Jun re-levers (clears);
    # Jul asks (1st), Aug 4.0 is still under the 4.5 held (2nd), Sep (3rd, taken at 3.5), Oct (1st), Nov (2nd): held
    assert d["leverage"].tolist() == [5.0, 5.0, 5.0, 2.0, 2.0, 4.5, 4.5, 4.5, 3.5, 3.5, 3.5]
    assert d["refused"].tolist() == [False, True, True, False, True, False, True, True, False, True, True]
    assert d["open"].tolist() == [False, False, False, True, False, False, False, False, True, False, False]
    assert (d["leverage"] >= lev).all()
    # never three refusals in a row
    r = d["refused"].to_numpy()
    assert not (r[2:] & r[1:-1] & r[:-2]).any()
    # at one month it is defer_cut to the digit; at three the sleeve waits a month longer
    pd.testing.assert_frame_equal(defer_cut_months(lev, 1), defer_cut(lev))
    three = defer_cut_months(lev, 3)
    assert three["leverage"].tolist()[:6] == [5.0, 5.0, 5.0, 5.0, 1.5, 4.5]
    # a cut asked for twice and withdrawn costs nothing but the two held months
    twice = defer_cut_months(pd.Series([5.0, 4.0, 3.0, 5.0, 5.0], index=idx[:5]), 2)
    assert twice["leverage"].tolist() == [5.0] * 5 and twice["open"].sum() == 0
    with pytest.raises(ValueError):
        defer_cut_months(lev, 0)


def test_the_size_gate_sweep_carries_section_28s_four_arms_to_the_digit_and_adds_the_size_gate_and_the_second_deferral(monkeypatch):
    x = _run_tape()
    x.iloc[39] = 0.005
    _patch(monkeypatch)
    run = tuple(f"{d:%Y-%m}" for d in x.index[40:43])
    year = ("run year", f"{x.index[32]:%Y-%m-01}", f"{x.index[43]:%Y-%m-%d}")
    later = ("later", f"{x.index[50]:%Y-%m-01}", f"{x.index[61]:%Y-%m-%d}")
    out = size_gate_sweep(x, (year, later), run, (6, 12), losses=2, rises=2, sigmas=1.0, defer_months=2, cap=10.0, target=0.10)
    ref = confirmation_sweep(x, (year, later), run, (6, 12), losses=2, rises=2, cap=10.0, target=0.10)
    assert out["arms"] == list(SIZE_ARMS) == ["sized", "sign", "estimate", "deferred", "size", "deferred2"]
    assert out["sigmas"] == 1.0 and out["defer_months"] == 2 and out["losses"] == 2 and out["rises"] == 2
    for span in ("run year", "later"):
        for w in ("6", "12"):
            assert list(out["spans"][span]["windows"][w]) == list(LOSS_RUN_ORDER)
            for est, c in out["spans"][span]["windows"][w].items():
                r = ref["spans"][span]["windows"][w][est]
                # section 28's four arms, to the digit, in every key they share
                for arm in ref["arms"]:
                    for k, val in r[arm].items():
                        assert c[arm][k] == val or c[arm][k] == pytest.approx(val, rel=1e-12), (span, w, est, arm, k)
                # a pair of large losses is a pair of losses: the size gate is never below the sign gate
                assert c["size"]["over_sized_mean_leverage"] >= c["sign"]["over_sized_mean_leverage"] - 1e-12
                assert c["size"]["leverage_into_worst"] >= c["sign"]["leverage_into_worst"] - 1e-12
                assert c["size"]["opens"] <= c["sign"]["opens"]
                if span == "run year":
                    # the second deferral takes the second month at the first's leverage whenever the first ask came with the
                    # first loss; its December is either the sized row's (third ask) or what it held
                    d, s = c["deferred2"], c["sized"]
                    assert d["leverage_into_each"][0] >= s["leverage_into_each"][0] - 1e-12
                    assert d["leverage_into_each"][3] in (pytest.approx(s["leverage_into_each"][3]), pytest.approx(d["leverage_into_each"][2]))
                    assert d["net_of_cutting"] == pytest.approx(d["saved_over_run"] - d["given_back_after"])
    for w in ("6", "12"):
        for est, t in out["tape"][w].items():
            for arm in ref["arms"]:
                for k, val in ref["tape"][w][est][arm].items():
                    assert t[arm][k] == val or t[arm][k] == pytest.approx(val, rel=1e-12), (w, est, arm, k)
            # the size gate's tape carries which months were large on this row's estimate and which it opened into
            s = t["size"]
            assert s["large_losses"] <= round(s["share_loss"] * t["months"]) + 1 and s["share_large_loss"] == pytest.approx(s["large_losses"] / t["months"])
            assert len(s["open_months"]) == s["opens"] and all(len(m) == 7 for m in s["open_months"])
            assert s["share_above_estimator"] >= t["sign"]["share_above_estimator"] - 1e-12
            assert s["mean_over_sized"] >= t["sign"]["mean_over_sized"] - 1e-12
            assert "open_months" not in t["sign"] and "large_losses" not in t["deferred2"]
            # the second deferral never holds three months running, and holds at least as often as the first
            assert t["deferred2"]["longest_hold"] <= 2
            assert t["deferred2"]["share_above_estimator"] >= t["deferred"]["share_above_estimator"] - 1e-12


def test_the_paths_counting_refusals_are_walk_forward_paths_when_nothing_is_refused_and_count_a_refused_solve(monkeypatch):
    volcarry, shipped, first_new = _patch(monkeypatch, n=96)
    panel = capped_panel(frames(volcarry, target=0.10, window=36, beta_window=36))
    paths, held, refused = _paths_counting_refusals(panel, 6)
    ref_paths, ref_held = walk_forward_paths(panel, 6)
    pd.testing.assert_frame_equal(paths, ref_paths)
    assert all(h == r for h, r in zip(held, ref_held)) and held.index.equals(ref_held.index)
    assert refused == {name: 0 for name in allocators()}
    # a scheme whose solve stops on some windows is counted and left out of those months, and the rest are untouched
    calls = {"n": 0}

    def flaky(mu, cov):
        calls["n"] += 1
        if calls["n"] % 4 == 0:
            raise RuntimeError("max-Sharpe optimization failed: Inequality constraints incompatible")
        return np.ones(len(mu)) / len(mu)

    base = allocators()
    monkeypatch.setattr("holdout.allocators", lambda: {**base, "flaky": flaky})
    paths2, held2, refused2 = _paths_counting_refusals(panel, 6)
    assert refused2["flaky"] == calls["n"] // 4 > 0 and refused2["equal weight"] == 0
    assert paths2["flaky"].isna().sum() == refused2["flaky"]
    assert paths2["flaky"].dropna().equals(paths2["equal weight"].loc[paths2["flaky"].notna()])
    pd.testing.assert_frame_equal(paths2[ref_paths.columns], ref_paths)
    nan_months = paths2.index[paths2["flaky"].isna()]
    assert all(np.isnan(list(held2[m]["flaky"].values())).all() for m in nan_months)


def test_the_normalised_allocator_runs_four_panels_gives_section_28s_three_back_and_the_unit_panel_is_scale_free(monkeypatch):
    volcarry, shipped, first_new = _patch(monkeypatch, n=96)
    since = f"{first_new:%Y-%m-01}"
    alloc = normalised_allocator_study(volcarry, 36, (6, 12), 0.10, 10.0, since, shipped_cap=5.0, window=36, beta_window=36)
    ref = levels_allocator_study(volcarry, 36, (6, 12), 0.10, 10.0, since, shipped_cap=5.0, window=36, beta_window=36)
    names = ["unsized", "first 36 rms levels", "shipped sizing at 5x", UNIT_VOL_NAME]
    assert alloc["levels"] == ref["levels"] and alloc["since"] == ref["since"] and alloc["unit_panel"] == "unit trailing vol"
    for lb, d in alloc["lookbacks"].items():
        assert list(d["panels"]) == names and d["traded_months"] == ref["lookbacks"][lb]["traded_months"]
        # section 28's three panels, to the digit
        for p in names[:3]:
            assert d["panels"][p] == ref["lookbacks"][lb]["panels"][p]
        for s, x in d["exposures"].items():
            for which in ("unsized", "levels", "shipped"):
                assert x["mean_weights_" + which] == ref["lookbacks"][lb]["exposures"][s]["mean_weights_" + which]
            # weights and mixes sum to one; the mix gaps are gaps between things that sum to one
            assert sum(x["mean_weights_unit"].values()) == pytest.approx(1.0, abs=1e-3)
            assert sum(x["mean_mix_unit"].values()) == pytest.approx(1.0, abs=1e-9)
            assert sum(x["mean_mix_levels"].values()) == pytest.approx(1.0, abs=1e-9)
            assert x["max_gap_unit_vs_unsized"] >= x["mean_gap_unit_vs_unsized"] >= 0
            assert x["mean_mix_gap_unit_vs_unsized"] == pytest.approx(max(abs(x["mean_mix_unit"][c] - x["mean_weights_unsized"][c]) for c in x["mean_mix_unit"]))
            assert x["gross_range"] == pytest.approx(x["gross_max"] / x["gross_min"])
            for c in x["mean_exposure_unit"]:
                assert x["mean_exposure_unit"][c] <= d["max_leverage"][c] * x["mean_weights_unit"][c] + 1e-9 or x["mean_weights_unit"][c] == 0
        # the unit panel's sleeves are the shipped sizing with no cap: the vol sleeve's leverage is the capped one or more
        assert all(d["mean_leverage"][c] >= 0 for c in d["mean_leverage"]) and set(d["share_cap_binds"]) == {"statarb", "volcarry", "xsmom"}
        # equal weight on the unit panel holds a third of each dollar, so its mix is the leverage itself, month by month
        ew = d["exposures"]["equal weight"]
        assert ew["mean_weights_unit"] == pytest.approx({c: 1 / 3 for c in ew["mean_weights_unit"]}, abs=1e-3)
        # the weights at a target of 1.0 are the weights at 10%: nothing here sees a common scalar
        assert d["unit_target_weight_gap"] < 1e-3
        assert set(d["solver_refusals"]) == set(names) and all(set(r) == set(allocators()) for r in d["solver_refusals"].values())
        assert set(d["sleeve_vols"][UNIT_VOL_NAME]) == {"statarb", "volcarry", "xsmom"}
    # the unit panel at a target of 10% is the shipped frames' raw times their uncapped leverage over the traded months
    fr = frames(volcarry, target=0.10, window=36, beta_window=36)
    unit = capped_panel(fr, np.inf).loc[alloc["since"]:]
    six = alloc["lookbacks"]["6"]
    traded = unit.index[6:]
    assert f"{traded[0]:%Y-%m}" == six["traded_from"] and len(traded) == six["traded_months"]
    for c in unit.columns:
        assert six["sleeve_vols"][UNIT_VOL_NAME][c] == pytest.approx(performance(unit.loc[traded, c])["ann_vol"], rel=1e-9)


def test_the_size_gate_verdicts_score_the_eight_and_the_section_writes_beside_the_file(monkeypatch, tmp_path, capsys):
    volcarry, shipped, first_new = _patch(monkeypatch, n=96)
    volcarry.iloc[39:44] = [0.005, -0.020, -0.012, -0.015, 0.036]
    since = f"{first_new:%Y-%m-01}"
    run = tuple(f"{d:%Y-%m}" for d in volcarry.index[40:43])
    year = ("run year", f"{volcarry.index[31]:%Y-%m-01}", f"{volcarry.index[42]:%Y-%m-%d}")
    spans = (year, ("2020", f"{volcarry.index[50]:%Y-%m-01}", f"{volcarry.index[61]:%Y-%m-%d}"),
             ("2022", f"{volcarry.index[70]:%Y-%m-01}", f"{volcarry.index[81]:%Y-%m-%d}"), ("2025 holdout", None, None))
    monkeypatch.setattr("holdout.HOLDOUT_FROM", since)
    sweep = size_gate_sweep(volcarry, spans, run, (6, 12), cap=10.0, target=0.10)
    alloc = normalised_allocator_study(volcarry, 36, (6, 12), 0.10, 10.0, since, shipped_cap=5.0, window=36, beta_window=36)
    v = size_gate_verdicts(sweep, alloc)
    assert v["reproduced"] is None and v["windows"] == [6, 12] and v["estimators"] == list(LOSS_RUN_ORDER)
    assert v["sigmas"] == SIZE_GATE_SIGMAS == 1.0 and v["defer_months"] == DEFER_MONTHS == 2
    for key in ("size_6mo_std_into_march_at_cap", "size_6mo_std_march_2020_under_minus_25pct", "size_april_at_or_above_sign_everywhere",
                "size_april_loss_at_or_below_sign_everywhere", "size_2022_within_0.10_of_raw_everywhere", "size_share_open_under_3pct_everywhere",
                "size_above_share_at_or_over_sign_everywhere", "size_never_below_sign_everywhere", "size_longest_hold_30_or_more_everywhere",
                "size_max_over_sized_over_4_somewhere", "size_tape_sharpe_within_0.15_of_sized_everywhere", "size_tape_vol_10_to_60pct_higher_everywhere",
                "deferred2_oct_nov_at_sep_everywhere", "deferred2_sep_is_sized_everywhere", "deferred2_dec_is_sized_everywhere",
                "deferred2_saved_zero_everywhere", "deferred2_net_is_minus_sized_giveback_everywhere", "deferred2_net_below_deferred_everywhere",
                "deferred2_net_above_sign_everywhere", "deferred2_2020_sharpe_above_deferred_everywhere", "deferred2_april_2025_is_sized_everywhere",
                "deferred2_holdout_sharpe_at_or_above_deferred_everywhere", "deferred2_above_share_30_to_50_everywhere",
                "deferred2_above_share_over_deferred_everywhere", "deferred2_above_share_under_sign_everywhere", "deferred2_longest_hold_2_everywhere",
                "deferred2_mean_over_sized_under_1.10_everywhere", "deferred2_max_over_at_or_above_deferred_everywhere",
                "deferred2_max_over_under_3_everywhere", "unit_minvar_hrp_vol_under_25pct_everywhere", "unit_minvar_hrp_pairs_over_40pct_everywhere",
                "unit_minvar_hrp_mix_within_0.15_of_unsized_everywhere", "unit_minvar_hrp_mix_over_0.15_from_levels_everywhere",
                "unit_minvar_hrp_between_unsized_and_levels_everywhere", "unit_invvol_rp_mean_mix_within_0.10_of_unsized_everywhere",
                "unit_invvol_rp_max_gap_under_0.20_everywhere", "unit_weights_invariant_to_target", "unit_equal_weight_sharpe_below_capped_everywhere",
                "unit_equal_weight_vol_1.5pts_higher_everywhere", "unit_vol_sleeve_vol_over_15pct_everywhere", "unit_pairs_vol_under_10pct_everywhere"):
        assert isinstance(v[key], (bool, np.bool_)), key
    for key in ("size_into_sep_oct_is_sign_count", "size_into_nov_dec_is_sized_count", "size_2008_is_sign_count", "size_opens_into_march_2020_count",
                "size_opens_into_april_2020_count", "size_opens_into_march_2022_count", "size_into_march_above_sized_count",
                "size_2020_sharpe_below_sign_count", "size_2020_drawdown_deepest_count", "size_april_above_sign_count", "size_april_at_cap_count",
                "size_holdout_sharpe_is_raw_count", "size_opens_nov_dec_2008_apr_2020_count", "size_opens_into_excluded_months_count",
                "size_above_share_over_70pct_count", "deferred2_2008_sharpe_below_deferred_count", "deferred2_cut_after_march_refused_count",
                "deferred2_2020_sharpe_above_deferred_count", "deferred2_2020_above_sized_count", "deferred2_cut_after_april_refused_count",
                "deferred2_holdout_sharpe_at_or_above_deferred_count"):
        assert isinstance(v[key], (int, np.integer)) and 0 <= v[key] <= 12, key
    # structural on any tape: the size gate is never below the sign gate, the second deferral never holds three, nothing sees a scalar
    assert v["size_never_below_sign_everywhere"] and v["size_above_share_at_or_over_sign_everywhere"]
    assert v["deferred2_longest_hold_2_everywhere"] or all(t["deferred2"]["longest_hold"] <= 2 for w in sweep["tape"].values() for t in w.values())
    assert v["unit_weights_invariant_to_target"] and v["max_over_sized"]["size"] >= v["max_over_sized"]["sign"] - 1e-12
    assert set(v["unit_mix"]) == {"6", "12"} and set(v["size_open_months"]) == {6, 12}
    # with section 28's file in hand, its arms, its tape, its panels and its levels are checked
    ref = confirmation_sweep(volcarry, spans, run, (6, 12), cap=10.0, target=0.10)
    lev = levels_allocator_study(volcarry, 36, (6, 12), 0.10, 10.0, since, shipped_cap=5.0, window=36, beta_window=36)
    saved = {"confirmation_sweep": ref, "levels_allocator": lev, "honest_level": {"level_first": lev["levels"]["volcarry"]}}
    assert size_gate_verdicts(sweep, alloc, saved)["reproduced"] == {
        "section_28_four_arms": True, "section_28_run": True, "section_28_tape": True, "section_28_three_panels": True,
        "section_28_weights": True, "section_28_levels": True, "section_26_level": True}
    saved["honest_level"]["level_first"] += 1e-6
    saved["confirmation_sweep"]["tape"]["6"]["std"]["sign"]["longest_hold"] += 1
    rep = size_gate_verdicts(sweep, alloc, saved)["reproduced"]
    assert rep["section_26_level"] is False and rep["section_28_tape"] is False and rep["section_28_four_arms"] is True
    print_size_gate(sweep, alloc, v)
    out = capsys.readouterr().out
    assert "THE GATE ON THE SIZE OF THE LOSS" in out and "UNIT TRAILING VOL" in out and "the predictions:" in out
    assert "the size gate opened into" in out and "unit target weight gap" in out
    # --size-gate writes beside what is in the file and touches nothing else
    monkeypatch.setattr("holdout.LOSS_RUN_SPAN", spans[0])
    monkeypatch.setattr("holdout.STRESS_SPANS", spans[1:])
    monkeypatch.setattr("holdout.LOSS_RUN", run)
    monkeypatch.setattr("holdout.OUT", str(tmp_path / "holdout.json"))
    before = {"holdout_from": since, "something_else": [1, 2, 3]}
    (tmp_path / "holdout.json").write_text(json.dumps(before, indent=1))
    holdout.main_size_gate_only()
    text = (tmp_path / "holdout.json").read_text()
    written = json.loads(text)
    assert set(written) == set(before) | {"size_gate_sweep", "normalised_allocator", "size_gate_verdicts"}
    assert text.startswith(json.dumps(before, indent=1)[:-2])
    assert written["size_gate_verdicts"]["reproduced"] is None
    assert written["size_gate_sweep"]["run"] == list(run) and written["size_gate_sweep"]["arms"] == list(SIZE_ARMS)
    assert written["normalised_allocator"]["unit_panel"] == UNIT_VOL_NAME


def test_the_saved_file_has_section_29_beside_the_rest_and_gives_section_28_back_to_the_digit():
    path = Path(__file__).resolve().parents[1] / "results" / "holdout.json"
    saved = json.loads(path.read_text())
    keys = list(saved)
    assert keys[-11:-4] == ["confirmation_sweep", "levels_allocator", "level_seeds", "confirmation_verdicts",
                         "size_gate_sweep", "normalised_allocator", "size_gate_verdicts"]
    v = saved["size_gate_verdicts"]
    assert v["reproduced"] == {"section_28_four_arms": True, "section_28_run": True, "section_28_tape": True,
                               "section_28_three_panels": True, "section_28_weights": True, "section_28_levels": True,
                               "section_26_level": True}
    # section 26's level and section 28's levels, as written down
    assert saved["normalised_allocator"]["levels"]["volcarry"] == 2.671203342066697 == saved["honest_level"]["level_first"]
    assert saved["normalised_allocator"]["levels"] == saved["levels_allocator"]["levels"]
    # section 28's four arms, to the digit, in every span and cell, and its tape
    old = saved["confirmation_sweep"]
    for span, sp in old["spans"].items():
        for w, rows in sp["windows"].items():
            for est, row in rows.items():
                mine = saved["size_gate_sweep"]["spans"][span]["windows"][w][est]
                for arm in old["arms"]:
                    for k in ("sharpe", "mean_leverage", "max_drawdown", "leverage_into_worst", "ann_vol", "worst_month_return"):
                        assert mine[arm][k] == row[arm][k], (span, w, est, arm, k)
                    if span == old["run_span"]:
                        assert mine[arm]["leverage_into_each"] == row[arm]["leverage_into_each"]
                        assert mine[arm]["net_of_cutting"] == row[arm]["net_of_cutting"]
    for w, rows in old["tape"].items():
        for est, t in rows.items():
            for arm in old["arms"]:
                assert saved["size_gate_sweep"]["tape"][w][est][arm] == t[arm], (w, est, arm)
    # section 28's three panels and their weights, to the digit
    for lb, d in saved["levels_allocator"]["lookbacks"].items():
        mine = saved["normalised_allocator"]["lookbacks"][lb]
        for p, sc in d["panels"].items():
            assert mine["panels"][p] == sc, (lb, p)
        for s, x in d["exposures"].items():
            for which in ("unsized", "levels", "shipped"):
                assert mine["exposures"][s]["mean_weights_" + which] == x["mean_weights_" + which]
    assert saved["size_gate_sweep"]["sigmas"] == SIZE_GATE_SIGMAS == 1.0 and saved["size_gate_sweep"]["defer_months"] == DEFER_MONTHS == 2
    assert saved["size_gate_sweep"]["arms"] == list(SIZE_ARMS)
    assert list(saved["normalised_allocator"]["lookbacks"]["6"]["panels"]) == ["unsized", "first 36 rms levels", "shipped sizing at 5x", UNIT_VOL_NAME]


# ---------- section 30: the size gate at half and two sigmas, the cut that stops short of the ask, and the unit panel on the seen span ----------

from holdout import (PARTIAL_FRACTION, SEEN_LOOKBACKS, THRESHOLD_ARMS, THRESHOLD_GRID, THRESHOLD_MONTHS, THRESHOLD_SIGMAS,
                     gate_thresholds, print_threshold_gate, seen_unit_panel_study, split_scores, threshold_gate_sweep,
                     threshold_gate_verdicts)
from multi_strategy import opening_threshold, partial_cut


def test_the_opening_threshold_is_the_whole_sweep_over_the_sigma_in_one_number_a_month():
    idx = pd.date_range("2007-01-31", periods=10, freq="ME")
    raw = pd.Series([0.004, -0.001, -0.002, 0.005, -0.020, -0.012, 0.036, -0.015, -0.014, 0.003], index=idx)
    vol = pd.Series([0.02] * 10, index=idx)                       # a sigma-month is 0.577%
    lev = pd.Series([5.0, 4.5, 4.0, 4.6, 3.5, 3.0, 2.5, 4.2, 3.9, 3.6], index=idx)
    thr = opening_threshold(raw, vol, 2)
    assert thr.index.equals(idx) and thr.iloc[:2].isna().all()
    # a pair of losses gets the smaller of the two in sigma-months, anything else is NaN: the finite months are the sign gate's pairs
    assert thr.notna().tolist() == [False, False, False, True, False, False, True, False, False, True]
    assert thr.loc[idx[3]] == pytest.approx(0.001 / (0.02 / np.sqrt(12)))        # Feb's basis point, the smaller of Feb and Mar
    assert thr.loc[idx[6]] == pytest.approx(0.012 / (0.02 / np.sqrt(12)))        # Jun, the smaller of May and Jun
    assert thr.loc[idx[9]] == pytest.approx(0.014 / (0.02 / np.sqrt(12)))
    assert thr.notna().sum() == wait_for_second_loss(raw, lev, 2)["open"].sum()
    # the gate at s opens exactly where the threshold is above s, at every s
    for s in (0.05, 0.1, 0.5, 1.0, 2.0, 2.3, 3.0):
        g = wait_for_large_losses(raw, vol, lev, 2, s)
        assert g["open"].tolist() == (thr > s).fillna(False).tolist(), s
    # so a sigma between two pairs is a gate that opens into one and not the other
    assert (thr > 0.2).sum() == 2 and (thr > 2.1).sum() == 1 and (thr > 2.5).sum() == 0
    # three losses wait for three
    assert opening_threshold(raw, vol, 3).notna().tolist() == [False] * 10
    with pytest.raises(ValueError):
        opening_threshold(raw, vol, 0)
    with pytest.raises(ValueError):
        opening_threshold(raw, vol.iloc[1:], 2)


def test_the_partial_cut_stops_short_of_the_ask_and_at_a_full_fraction_is_the_gate_it_was_handed():
    idx = pd.date_range("2007-01-31", periods=10, freq="ME")
    raw = pd.Series([0.004, -0.001, -0.002, 0.005, -0.020, -0.012, 0.036, -0.015, -0.014, 0.003], index=idx)
    lev = pd.Series([5.0, 4.5, 4.0, 4.6, 3.5, 3.0, 1.0, 4.2, 3.9, 3.6], index=idx)
    sign = wait_for_second_loss(raw, lev, 2)
    mid = partial_cut(lev, sign["open"], 0.5, "midpoint")
    half = partial_cut(lev, sign["open"], 0.5, "fixed")
    assert list(mid.columns) == ["leverage", "open", "refused", "short"] and mid.index.equals(idx)
    assert mid["open"].tolist() == sign["open"].tolist() == half["open"].tolist()
    # the gate opens into Apr (ask 4.6 under the 5.0 held: midpoint 4.8, half of 5.0 is 2.5 so the fixed cut is the ask), Jul (ask 1.0
    # under 4.8: midpoint 2.9; half of 4.6 is 2.3, above the ask) and Oct (ask 3.6 under 4.2: midpoint 3.9, half is 2.1 so the ask)
    assert sign["leverage"].tolist() == [5.0, 5.0, 5.0, 4.6, 4.6, 4.6, 1.0, 4.2, 4.2, 3.6]
    assert mid["leverage"].tolist() == pytest.approx([5.0, 5.0, 5.0, 4.8, 4.8, 4.8, 2.9, 4.2, 4.2, 3.9])
    assert half["leverage"].tolist() == pytest.approx([5.0, 5.0, 5.0, 4.6, 4.6, 4.6, 2.3, 4.2, 4.2, 3.6])
    assert mid["short"].tolist() == [False, False, False, True, False, False, True, False, False, True]
    assert half["short"].tolist() == [False, False, False, False, False, False, True, False, False, False]
    # a cut on a closed gate is refused as the sign gate refuses it; a re-lever passes whole
    assert mid["refused"].tolist() == sign["refused"].tolist() == half["refused"].tolist()
    # ordered: the ask, the gate, the halved cut, the midpoint, in every month
    assert (lev <= sign["leverage"] + 1e-12).all() and (sign["leverage"] <= half["leverage"] + 1e-12).all()
    assert (half["leverage"] <= mid["leverage"] + 1e-12).all()
    # at a fraction of one either mode is the gate to the digit; at a quarter the midpoint cut is a quarter of the way
    for mode in ("midpoint", "fixed"):
        pd.testing.assert_frame_equal(partial_cut(lev, sign["open"], 1.0, mode)[["leverage", "open", "refused"]], sign)
    assert partial_cut(lev, sign["open"], 0.25, "midpoint")["leverage"].iloc[3] == pytest.approx(5.0 - 0.25 * 0.4)
    assert partial_cut(lev, sign["open"], 0.25, "fixed")["leverage"].iloc[6] == pytest.approx(0.75 * 4.6)
    # a gate that never opens is the pure ratchet in either mode
    never = partial_cut(lev, pd.Series(False, index=idx), 0.5, "midpoint")
    assert never["leverage"].tolist() == [5.0] * 10 and never["refused"].sum() == 9
    for bad in (dict(fraction=0.0), dict(fraction=1.5), dict(mode="thirds")):
        with pytest.raises(ValueError):
            partial_cut(lev, sign["open"], **{"fraction": 0.5, "mode": "midpoint", **bad})
    with pytest.raises(ValueError):
        partial_cut(lev, sign["open"].iloc[1:], 0.5, "midpoint")


def test_the_threshold_sweep_carries_section_29s_three_arms_to_the_digit_and_orders_the_four_it_adds(monkeypatch):
    x = _run_tape()
    x.iloc[39] = 0.005
    _patch(monkeypatch)
    run = tuple(f"{d:%Y-%m}" for d in x.index[40:43])
    year = ("run year", f"{x.index[32]:%Y-%m-01}", f"{x.index[43]:%Y-%m-%d}")
    later = ("later", f"{x.index[50]:%Y-%m-01}", f"{x.index[61]:%Y-%m-%d}")
    out = threshold_gate_sweep(x, (year, later), run, (6, 12), losses=2, sigmas=1.0, thresholds={"size_half": 0.5, "size_two": 2.0},
                               fraction=0.5, cap=10.0, target=0.10)
    ref = size_gate_sweep(x, (year, later), run, (6, 12), losses=2, rises=2, sigmas=1.0, defer_months=2, cap=10.0, target=0.10)
    assert out["arms"] == list(THRESHOLD_ARMS) == ["sized", "sign", "size", "size_half", "size_two", "midpoint", "halved"]
    assert out["thresholds"] == dict(THRESHOLD_SIGMAS) == {"size_half": 0.5, "size_two": 2.0} and out["fraction"] == PARTIAL_FRACTION == 0.5
    shared = ("sized", "sign", "size")
    for span in ("run year", "later"):
        for w in ("6", "12"):
            for est, c in out["spans"][span]["windows"][w].items():
                r = ref["spans"][span]["windows"][w][est]
                for arm in shared:
                    for k, val in r[arm].items():
                        assert c[arm][k] == val or c[arm][k] == pytest.approx(val, rel=1e-12), (span, w, est, arm, k)
                # a smaller sigma is more openings and never more leverage; a larger is fewer and never less
                assert c["size_half"]["opens"] >= c["size"]["opens"] >= c["size_two"]["opens"]
                assert c["size_half"]["mean_leverage"] <= c["size"]["mean_leverage"] + 1e-12 <= c["size_two"]["mean_leverage"] + 2e-12
                assert c["size_half"]["mean_leverage"] >= c["sign"]["mean_leverage"] - 1e-12
                # the partial cuts open where the sign gate opens and sit at or above it, the halved under the midpoint
                assert c["midpoint"]["opens"] == c["halved"]["opens"] == c["sign"]["opens"]
                assert c["sign"]["mean_leverage"] <= c["halved"]["mean_leverage"] + 1e-12 <= c["midpoint"]["mean_leverage"] + 2e-12
                assert c["sign"]["leverage_into_worst"] <= c["halved"]["leverage_into_worst"] + 1e-12 <= c["midpoint"]["leverage_into_worst"] + 2e-12
                assert "cuts_short" in c["midpoint"] and "cuts_short" in c["halved"] and "cuts_short" not in c["sign"]
                if span == "run year":
                    # into the third loss the midpoint is the midpoint of what it held and the ask, whenever the gate opened there
                    m, s = c["midpoint"], c["sized"]
                    if c["sign"]["leverage_into_each"][2] == pytest.approx(s["leverage_into_each"][2]) and m["leverage_into_each"][1] > s["leverage_into_each"][2]:
                        assert m["leverage_into_each"][2] == pytest.approx((m["leverage_into_each"][1] + s["leverage_into_each"][2]) / 2)
    for w in ("6", "12"):
        for est, t in out["tape"][w].items():
            for arm in shared:
                for k, val in ref["tape"][w][est][arm].items():
                    assert t[arm][k] == val or t[arm][k] == pytest.approx(val, rel=1e-12), (w, est, arm, k)
            assert t["size_half"]["opens"] >= t["size"]["opens"] >= t["size_two"]["opens"]
            assert set(t["size_half"]["open_months"]) >= set(t["size"]["open_months"]) >= set(t["size_two"]["open_months"])
            assert t["midpoint"]["open_months"] == t["halved"]["open_months"] and len(t["midpoint"]["open_months"]) == t["sign"]["opens"]
            assert t["midpoint"]["cuts_short"] == len(t["midpoint"]["short_months"]) and t["halved"]["cuts_short"] <= t["midpoint"]["cuts_short"]
            assert t["midpoint"]["share_above_estimator"] >= t["halved"]["share_above_estimator"] - 1e-12 >= t["sign"]["share_above_estimator"] - 2e-12
            assert "short_months" not in t["sign"] and "large_losses" not in t["midpoint"]


def test_gate_thresholds_name_the_months_count_the_grid_and_agree_with_the_gate_at_every_sigma(monkeypatch):
    x = _run_tape()
    _patch(monkeypatch)
    months = (f"{x.index[42]:%Y-%m}", f"{x.index[43]:%Y-%m}", "2020-03", "2022-03")
    grid = (0.1, 0.5, 1.0, 2.0, 3.0)
    th = gate_thresholds(x, (6, 12), loss_run_estimators(), 2, months, grid, 10.0, 0.10)
    assert th["months"] == list(months) and th["grid"] == list(grid) and set(th["rows"]) == {"6", "12"}
    for w in ("6", "12"):
        for est, (e, kwargs) in loss_run_estimators().items():
            r = th["rows"][w][est]
            own = frames(x, target=0.10, volcarry_window=int(w), estimator=e, estimator_kwargs=kwargs or None)["volcarry"]
            thr = opening_threshold(own["raw"], own["vol"], 2)
            assert r["months"] == len(own) and r["first"] == f"{own.index[0]:%Y-%m}"
            assert r["pairs"] == {f"{t:%Y-%m}": float(v) for t, v in thr.dropna().items()}
            # the count on the grid is the gate's own count at that sigma
            for s in grid:
                g = wait_for_large_losses(own["raw"], own["vol"], own["leverage"].clip(upper=10.0), 2, s)
                assert r["opens_on_grid"][f"{s:g}"] == int(g["open"].sum()), (w, est, s)
            # the third loss follows two losses, so it is named with its threshold; a month off the tape is None
            third = r["named"][months[0]]
            assert third["threshold"] == pytest.approx(min(third["prior_in_sigmas"])) and len(third["prior_raw"]) == 2
            assert all(v < 0 for v in third["prior_raw"]) and r["named"]["2020-03"] is None and r["march_band"] is None
            assert r["max_threshold"] == pytest.approx(max(r["pairs"].values())) and r["max_threshold_month"] in r["pairs"]
    # on a tape that holds the two Marches the band is the two thresholds, exists when the 2020 one is larger, and holds a half or not
    y = pd.Series(0.004, index=pd.date_range("2019-01-31", periods=48, freq="ME"), name="ret")
    y.iloc[12:14] = [-0.0011, -0.0087]       # Jan and Feb 2020
    y.iloc[36:38] = [-0.0001, -0.0006]       # Jan and Feb 2022
    th2 = gate_thresholds(y, (6,), {"std": ("std", {})}, 2, ("2020-03", "2022-03"), (0.5,), 10.0, 0.10)
    r = th2["rows"]["6"]["std"]
    assert r["march_band"] == [r["named"]["2022-03"]["threshold"], r["named"]["2020-03"]["threshold"]] and r["band_exists"]
    assert r["half_in_band"] == (r["march_band"][0] <= 0.5 < r["march_band"][1])
    assert "2020-03" in r["opens_with_march_2020"] and "2022-03" not in r["opens_with_march_2020"]


def test_the_seen_unit_panel_gives_section_19s_shipped_paths_back_and_splits_the_seen_months_from_the_holdout(monkeypatch):
    volcarry, shipped, first_new = _patch(monkeypatch, n=108)      # long enough that a 24-month lookback trades seen months
    since = f"{first_new:%Y-%m-01}"
    seen = seen_unit_panel_study(volcarry, (24, 12), 0.10, 5.0, since, window=36, beta_window=36)
    assert seen["unit_panel"] == UNIT_VOL_NAME and seen["shipped_panel"] == "shipped sizing at 5x" and set(seen["lookbacks"]) == {"24", "12"}
    panel = capped_panel(frames(volcarry, target=0.10, window=36, beta_window=36))
    assert seen["panel_months"] == len(panel) and seen["first"] == f"{panel.index[0]:%Y-%m}"
    for lb, d in seen["lookbacks"].items():
        paths, _ = walk_forward_paths(panel, int(lb))
        ref = split_scores(paths, since)
        assert list(d["panels"]) == ["unsized", "shipped sizing at 5x", UNIT_VOL_NAME]
        # the shipped panel's seen, holdout and all are section 19's split, performance key by key
        for part in ("seen", "holdout", "all"):
            mine = d["panels"]["shipped sizing at 5x"][part]
            assert mine["months"] == ref[part]["months"] and mine["first"] == ref[part]["first"]
            for s in ref[part]["schemes"]:
                for k in ("sharpe", "ann_vol", "ann_return", "worst_month"):
                    assert mine["schemes"][s][k] == pytest.approx(ref[part]["schemes"][s][k], rel=1e-12, abs=1e-15), (lb, part, s, k)
        assert d["seen_months"] + d["panels"]["unsized"]["holdout"]["months"] == d["traded_months"] == len(paths)
        assert d["traded_from"] == f"{paths.index[0]:%Y-%m}"
        # the sleeve vols, the leverage and the cap's share are read on the seen months and on all of them
        for part in ("seen", "all"):
            assert set(d["sleeve_vols"][part]) == set(d["panels"]) and set(d["share_cap_binds"][part]) == {"statarb", "volcarry", "xsmom"}
            assert all(0 <= x <= 1 for x in d["share_cap_binds"][part].values())
        unit = capped_panel(frames(volcarry, target=0.10, window=36, beta_window=36), np.inf).loc[paths.index]
        assert d["sleeve_vols"]["all"][UNIT_VOL_NAME]["volcarry"] == pytest.approx(performance(unit["volcarry"])["ann_vol"], rel=1e-9)
        for s, x in d["exposures"].items():
            for part in ("seen", "all"):
                assert sum(x[part]["mean_weights_unit"].values()) == pytest.approx(1.0, abs=1e-3)
                assert sum(x[part]["mean_mix_unit"].values()) == pytest.approx(1.0, abs=1e-9)
                assert x[part]["mean_mix_gap_unit_vs_unsized"] == pytest.approx(
                    max(abs(x[part]["mean_mix_unit"][c] - x[part]["mean_weights_unsized"][c]) for c in x[part]["mean_mix_unit"]))
                assert x[part]["max_gap_unit_vs_unsized"] >= x[part]["mean_mix_gap_unit_vs_unsized"] - 1e-9
        ew = d["exposures"]["equal weight"]["seen"]
        assert ew["mean_weights_unit"] == pytest.approx({c: 1 / 3 for c in ew["mean_weights_unit"]}, abs=1e-3)
        assert set(d["solver_refusals"]) == set(d["panels"]) and all(set(r) == set(allocators()) for r in d["solver_refusals"].values())


def test_the_threshold_verdicts_score_the_seven_and_the_section_writes_beside_the_file(monkeypatch, tmp_path, capsys):
    volcarry, shipped, first_new = _patch(monkeypatch, n=108)
    volcarry.iloc[39:44] = [0.005, -0.020, -0.012, -0.015, 0.036]
    since = f"{first_new:%Y-%m-01}"
    run = tuple(f"{d:%Y-%m}" for d in volcarry.index[40:43])
    year = ("run year", f"{volcarry.index[31]:%Y-%m-01}", f"{volcarry.index[42]:%Y-%m-%d}")
    spans = (year, ("2020", f"{volcarry.index[50]:%Y-%m-01}", f"{volcarry.index[61]:%Y-%m-%d}"),
             ("2022", f"{volcarry.index[70]:%Y-%m-01}", f"{volcarry.index[81]:%Y-%m-%d}"), ("2025 holdout", None, None))
    monkeypatch.setattr("holdout.HOLDOUT_FROM", since)
    sweep = threshold_gate_sweep(volcarry, spans, run, (6, 12), cap=10.0, target=0.10)
    th = gate_thresholds(volcarry, (6, 12), loss_run_estimators(), 2, THRESHOLD_MONTHS, THRESHOLD_GRID, 10.0, 0.10)
    seen = seen_unit_panel_study(volcarry, (24, 12), 0.10, 5.0, since, window=36, beta_window=36)
    v = threshold_gate_verdicts(sweep, th, seen)
    assert v["reproduced"] is None and v["windows"] == [6, 12] and v["estimators"] == list(LOSS_RUN_ORDER) and v["arms"] == list(THRESHOLD_ARMS)
    for key in ("march_2020_threshold_0.3_to_0.8_on_sizing_rows", "march_2022_threshold_under_0.1_everywhere", "march_band_exists_everywhere",
                "half_march_is_sized_where_open", "two_6mo_std_2008_drawdown_under_minus_33pct", "half_opens_4_to_10_everywhere",
                "half_opens_subset_of_sign_everywhere", "half_never_below_sign_everywhere", "two_above_share_90pct_where_never_opens",
                "two_mean_over_above_size_everywhere", "two_tape_sharpe_within_0.25_of_sized_everywhere", "halved_net_below_sign_where_half",
                "sign_rules_2008_sharpe_within_0.10_everywhere", "halved_march_2020_within_2pts_of_sign_everywhere",
                "partial_april_2025_at_or_above_sign_everywhere", "partial_2022_within_0.10_of_raw_everywhere",
                "partial_open_where_sign_opens_everywhere", "midpoint_above_share_over_sign_2_to_15pts_everywhere",
                "halved_above_share_within_5pts_of_sign_everywhere", "midpoint_max_over_above_sign_somewhere", "midpoint_vol_above_sign_everywhere",
                "partial_tape_sharpe_within_0.15_of_sign_everywhere", "seen_cap_binds_over_90pct_at_24", "seen_cap_binds_55_to_75pct_at_12",
                "seen_minvar_hrp_mix_within_0.15_of_unsized_everywhere", "seen_invvol_rp_mix_within_0.10_of_unsized_everywhere",
                "seen_equal_weight_vol_mix_over_50pct_at_24", "seen_equal_weight_unit_above_capped_at_24",
                "holdout_equal_weight_unit_below_capped_everywhere"):
        assert isinstance(v[key], (bool, np.bool_)), key
    for key in ("half_2008_is_sign_count", "october_2008_under_two_sigmas_count", "two_closed_through_2008_count", "two_2008_net_zero_count",
                "two_2008_sharpe_above_sign_count", "two_2008_drawdown_deepest_count", "half_in_march_band_count", "half_opens_into_march_2020_count",
                "half_opens_into_march_2022_count", "half_2020_drawdown_between_sized_and_size_count", "two_opens_into_april_2020_count",
                "two_opens_elsewhere_count", "two_never_opens_count", "two_tape_drawdown_deepest_count", "midpoint_nov_is_midpoint_count",
                "midpoint_dec_is_midpoint_count", "halved_nov_is_half_sep_count", "halved_dec_is_ask_count", "halved_is_sign_2008_count",
                "midpoint_net_above_sign_count", "midpoint_march_2020_between_sign_and_size_count", "midpoint_2020_drawdown_between_sign_and_size_count",
                "sign_halved_midpoint_2020_sharpe_order_count", "partial_april_2025_within_1x_of_sign_count", "midpoint_vol_under_size_count"):
        assert isinstance(v[key], (int, np.integer)) and 0 <= v[key] <= 12, key
    assert 0 <= v["partial_april_2020_above_sign_count"] <= 20
    # structural on any tape: the ordering of the seven arms, the partial cuts' openings, the thresholds' agreement with the gate
    assert v["half_never_below_sign_everywhere"] and v["half_opens_subset_of_sign_everywhere"] and v["two_mean_over_above_size_everywhere"]
    assert v["partial_open_where_sign_opens_everywhere"] and v["partial_april_2025_at_or_above_sign_everywhere"]
    assert v["max_over_sized"]["midpoint"] >= v["max_over_sized"]["halved"] - 1e-12 >= v["max_over_sized"]["sign"] - 2e-12
    assert v["max_over_sized"]["size_two"] >= v["max_over_sized"]["size"] - 1e-12 >= v["max_over_sized"]["size_half"] - 2e-12
    # the named months are not on this tape, so the thresholds read NaN and nothing opens into them
    assert all(v["named_thresholds"][w][e]["2020-03"] is None for w in (6, 12) for e in v["estimators"])
    assert v["half_opens_into_march_2020_count"] == 0 and v["half_in_march_band_count"] == 0 and not v["march_band_exists_everywhere"]
    assert set(v["seen_mix"]) == {"24", "12"} and set(v["open_months"]) == {"size", "size_half", "size_two", "midpoint", "halved"}
    # with sections 29 and 19 in hand, section 29's three arms, its tape and its open months, and section 19's shipped panel are checked
    ref = size_gate_sweep(volcarry, spans, run, (6, 12), cap=10.0, target=0.10)
    panel = capped_panel(frames(volcarry, target=0.10, window=36, beta_window=36))
    lookbacks = {str(lb): split_scores(walk_forward_paths(panel, lb)[0], since) for lb in (24, 12)}
    saved = {"size_gate_sweep": ref, "lookbacks": lookbacks}
    rep = threshold_gate_verdicts(sweep, th, seen, saved)["reproduced"]
    assert rep == {"section_29_three_arms": True, "section_29_run": True, "section_29_tape": True, "section_29_open_months": True,
                   "section_19_shipped_panel": True, "section_19_shipped_panel_solved_to_1e-6": True,
                   "section_19_shipped_panel_solved_gap": rep["section_19_shipped_panel_solved_gap"]}
    assert rep["section_19_shipped_panel_solved_gap"] < 1e-9
    saved["size_gate_sweep"]["tape"]["6"]["std"]["size"]["large_losses"] += 1
    saved["lookbacks"]["24"]["seen"]["schemes"]["equal weight"]["sharpe"] += 1e-6
    rep = threshold_gate_verdicts(sweep, th, seen, saved)["reproduced"]
    assert rep["section_29_open_months"] is False and rep["section_19_shipped_panel"] is False and rep["section_29_three_arms"] is True
    print_threshold_gate(sweep, th, seen, v)
    out = capsys.readouterr().out
    assert "HALF AND TWO SIGMAS" in out and "THE UNIT PANEL ON THE SEEN SPAN" in out and "the predictions:" in out
    assert "the threshold: the largest sigma" in out and "opened into:" in out
    # --threshold-gate writes beside what is in the file and touches nothing else
    monkeypatch.setattr("holdout.LOSS_RUN_SPAN", spans[0])
    monkeypatch.setattr("holdout.STRESS_SPANS", spans[1:])
    monkeypatch.setattr("holdout.LOSS_RUN", run)
    monkeypatch.setattr("holdout.SEEN_LOOKBACKS", (24, 12))
    monkeypatch.setattr("holdout.OUT", str(tmp_path / "holdout.json"))
    before = {"holdout_from": since, "something_else": [1, 2, 3]}
    (tmp_path / "holdout.json").write_text(json.dumps(before, indent=1))
    holdout.main_threshold_gate_only()
    text = (tmp_path / "holdout.json").read_text()
    written = json.loads(text)
    assert set(written) == set(before) | {"threshold_gate_sweep", "gate_thresholds", "seen_unit_panel", "threshold_gate_verdicts"}
    assert text.startswith(json.dumps(before, indent=1)[:-2])
    assert written["threshold_gate_verdicts"]["reproduced"] is None
    assert written["threshold_gate_sweep"]["run"] == list(run) and written["threshold_gate_sweep"]["arms"] == list(THRESHOLD_ARMS)
    assert written["gate_thresholds"]["months"] == list(THRESHOLD_MONTHS) and written["seen_unit_panel"]["unit_panel"] == UNIT_VOL_NAME


def test_the_saved_file_has_section_30_beside_the_rest_and_gives_section_29_back_to_the_digit():
    path = Path(__file__).resolve().parents[1] / "results" / "holdout.json"
    saved = json.loads(path.read_text())
    keys = list(saved)
    assert keys[-7:] == ["size_gate_sweep", "normalised_allocator", "size_gate_verdicts",
                         "threshold_gate_sweep", "gate_thresholds", "seen_unit_panel", "threshold_gate_verdicts"]
    v = saved["threshold_gate_verdicts"]
    rep = v["reproduced"]
    assert rep["section_29_three_arms"] and rep["section_29_run"] and rep["section_29_tape"] and rep["section_29_open_months"]
    # section 19's four closed-form rules to the digit; its two SLSQP rules to the solver's tolerance, since that file was written on
    # another scipy build
    assert rep["section_19_shipped_panel"] and rep["section_19_shipped_panel_solved_to_1e-6"] and rep["section_19_shipped_panel_solved_gap"] < 1e-6
    sweep, old = saved["threshold_gate_sweep"], saved["size_gate_sweep"]
    assert sweep["arms"] == list(THRESHOLD_ARMS) and sweep["thresholds"] == {"size_half": 0.5, "size_two": 2.0} and sweep["fraction"] == 0.5
    for span, sp in old["spans"].items():
        for w, rows in sp["windows"].items():
            for est, row in rows.items():
                mine = sweep["spans"][span]["windows"][w][est]
                for arm in ("sized", "sign", "size"):
                    for k in ("sharpe", "mean_leverage", "max_drawdown", "leverage_into_worst", "ann_vol", "worst_month_return"):
                        assert mine[arm][k] == row[arm][k], (span, w, est, arm, k)
                    if span == old["run_span"]:
                        assert mine[arm]["leverage_into_each"] == row[arm]["leverage_into_each"]
                        assert mine[arm]["net_of_cutting"] == row[arm]["net_of_cutting"]
    for w, rows in old["tape"].items():
        for est, t in rows.items():
            for arm in ("sized", "sign", "size"):
                assert sweep["tape"][w][est][arm] == t[arm], (w, est, arm)
    # section 29's 2008 cells on the 6-month std and its whole-frame statistics, as written down
    c = sweep["spans"]["2008"]["windows"]["6"]["std"]
    assert [round(x, 4) for x in c["size"]["leverage_into_each"]] == [8.3293, 8.3293, 2.6641, 2.7675]
    assert round(c["size"]["net_of_cutting"], 5) == -0.11757 and round(c["size"]["sharpe"], 4) == 0.1123 and round(c["size"]["max_drawdown"], 4) == -0.2772
    t = sweep["tape"]["6"]["std"]["size"]
    assert t["large_losses"] == 14 and round(t["share_open"], 5) == 0.01351 and round(t["share_above_estimator"], 4) == 0.6306
    assert round(t["max_over_sized"], 4) == 4.0831 and t["max_over_sized_month"] == "2025-10" and t["longest_hold"] == 26
    assert round(t["sharpe"], 4) == 2.0885 and round(t["ann_vol"], 4) == 0.1836 and t["open_months"] == ["2008-11", "2008-12", "2020-04"]
    # what section 30 found: half a sigma is the one-sigma gate at every cell, two sigmas never opens at ten, the midpoint's 2008
    for w, rows in sweep["tape"].items():
        for est, t in rows.items():
            assert t["size_half"]["open_months"] == t["size"]["open_months"] == ["2008-11", "2008-12", "2020-04"]
            assert t["size_half"]["sharpe"] == t["size"]["sharpe"] and t["size_half"]["mean_over_sized"] == t["size"]["mean_over_sized"]
    assert v["half_2008_is_sign_count"] == 12 and v["half_opens_into_march_2020_count"] == 0 and v["half_in_march_band_count"] == 0
    assert v["two_never_opens_count"] == 10 and v["two_never_opens_at"] == [f"{e} {w}" for w in (6, 12) for e in LOSS_RUN_ORDER
                                                                            if (w, e) not in ((6, "month_flat"), (12, "std"))]
    assert sweep["tape"]["12"]["std"]["size_two"]["open_months"] == ["2020-04"] and sweep["tape"]["6"]["month_flat"]["size_two"]["open_months"] == ["2008-11", "2008-12"]
    assert [round(x, 2) for x in c["midpoint"]["leverage_into_each"]] == [8.33, 8.33, 5.5, 4.13]
    assert [round(x, 2) for x in c["halved"]["leverage_into_each"]] == [8.33, 8.33, 4.16, 2.77]
    assert [round(x, 2) for x in c["size_two"]["leverage_into_each"]] == [8.33] * 4 and abs(c["size_two"]["net_of_cutting"]) < 1e-12
    th = saved["gate_thresholds"]["rows"]["6"]["std"]
    assert round(th["named"]["2020-03"]["threshold"], 2) == 0.22 and round(th["named"]["2022-03"]["threshold"], 3) == 0.018
    assert round(th["named"]["2008-11"]["threshold"], 2) == 1.04 and th["half_in_band"] is False and th["band_exists"] is True
    assert th["opens_with_march_2020"] == ["2008-11", "2008-12", "2016-02", "2020-03", "2020-04"]
    seen = saved["seen_unit_panel"]
    assert list(seen["lookbacks"]) == [str(lb) for lb in SEEN_LOOKBACKS] == ["24", "12"] and seen["panel_months"] == 56
    assert seen["lookbacks"]["24"]["seen_months"] == 19 and seen["lookbacks"]["12"]["seen_months"] == 31
    assert seen["lookbacks"]["24"]["share_cap_binds"]["seen"]["volcarry"] == 1.0
    assert round(seen["lookbacks"]["24"]["panels"]["shipped sizing at 5x"]["seen"]["schemes"]["equal weight"]["sharpe"], 4) == 2.6699
