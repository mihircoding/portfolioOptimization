"""Thirteen months nothing in multi_strategy.py has seen.

Usage:  python holdout.py              (everything, sections 19-26)
        python holdout.py --estimator  (section 23 only, written beside the rest)
        python holdout.py --age        (section 24 only, written beside the rest)
        python holdout.py --month      (section 25 only, written beside the rest)
        python holdout.py --stress-2008  (section 26 only, written beside the rest)
Verify with:  pytest tests/test_holdout.py

Every section of multi_strategy.py ends in November 2024, because that is
where the volatility sleeve's cached P&L ends: the December 2024 option
needed 21 trading days the download did not have. The other two sleeves run
through December 2025. So the allocator has been judged on 47 months while 13
more sat in two of the three files, and section 18 closed on the observation
that more months are the only thing that would let a test tell signals apart.

This file is deliberately NOT a section of multi_strategy.py. The main study
reads its vol sleeve from a cache that stops in 2024 and this file does not
touch that cache, so nothing in the main study can have seen 2025 - the
months here are a holdout in the only sense that matters, which is that the
code that chose the methods never had them. The sleeve is re-run here with
the same trade, the same spread, the same anchor, on a download that goes a
month past the end of 2025, and the three-sleeve walk-forward of sections 11
to 18 (vol-targeted, capped at 5x, 24- and 12-month windows) is run on the
extended panel. Every number is then split: the months the main study saw,
the thirteen it did not, and the two together.

Written before it ran:

1. Thirteen months will not tell any allocator from 1/N. The bootstrap's
   90% interval on every Sharpe gap will straddle zero, on 13 months as it
   did on 19 to 31.
2. The full-sample ranking will not change: 1/N stays ahead of the window's
   max-Sharpe book at both lookbacks, because the new months are a fifth of
   the sample and the gap was half a point.
3. 2025 holds the first stress month for the vol sleeve since March 2020 -
   April, when the VIX printed above 50 - and the optimizer, overweight the
   vol sleeve after a calm 2024, takes it worse than 1/N does. That is the
   2022 shape from section 18, and if it repeats it is the one thing here a
   third sample would have shown that two did not.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from multi_strategy import (BETA_WINDOW_MONTHS, LEVERAGE_CAP, LOOKBACK_MONTHS, MONTHS_PER_YEAR,
                            VOL_TARGET, VOL_WINDOW_MONTHS, allocators, beta_hedged,
                            estimate, market_monthly, paired_sharpe_bootstrap,
                            ewma_age_vol, ewma_lambda, ewma_month_vol, ewma_month_weight,
                            ewma_vol, ewma_weight_ceiling, level_from_first_months, max_drawdown,
                            performance, statarb_monthly, statarb_trailing_vol, trailing_rms_vol,
                            trailing_vol, vol_targeted, volcarry_monthly, xsmom_monthly)

START = "2007-01-01"
HOLDOUT_END = "2026-01-31"        # one month past 2025 so December's option has its 21 days
HOLDOUT_FROM = "2024-12-01"       # the first month the main study never saw
CACHE = "results/volcarry_monthly_holdout.csv"
OUT = "results/holdout.json"
LOOKBACKS = (LOOKBACK_MONTHS, 12)


# ---------- the vol sleeve, re-run past where the main study stops ----------

def volcarry_extended(cache: str = CACHE, start: str = START, end: str = HOLDOUT_END) -> pd.Series:
    """The sleeve's monthly return, same trade, same costs, longer tape.

    Cached under its own name so that the main study's cache is never
    rewritten by this file: that file ending in 2024 is what makes the
    months here a holdout.
    """
    from sleeves.volcarry.hedging_study import (OPTION_SPREAD_VIX_ANCHOR,
                                                OPTION_SPREAD_VOL_PTS, TICKER,
                                                months, trade)
    import yfinance as yf

    if os.path.exists(cache):
        return pd.read_csv(cache, index_col=0, parse_dates=True)["ret"]
    data = yf.download([TICKER, "^VIX"], start=start, end=end, progress=False,
                       auto_adjust=True)["Close"].dropna()
    data = data.rename(columns={TICKER: "spy", "^VIX": "vix"})
    rows = [trade(window, option_spread_vol_pts=OPTION_SPREAD_VOL_PTS,
                  option_spread_vix_anchor=OPTION_SPREAD_VIX_ANCHOR)
            for window in months(data)]
    frame = pd.DataFrame(rows).set_index("date")
    series = (frame["pnl"] / 100.0).rename("ret")
    series.index = series.index.to_period("M").to_timestamp("M")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    series.to_frame().to_csv(cache)
    return series


def agreement(extended: pd.Series, shipped: pd.Series) -> dict:
    """Does the longer download reproduce the months the main study used?

    Yahoo re-adjusts the whole history after each dividend, so the two will
    not match to the digit; the question is whether any month changes by
    enough to matter, and whether any changes sign.
    """
    both = pd.concat([extended.rename("new"), shipped.rename("old")], axis=1).dropna()
    diff = (both["new"] - both["old"]).abs()
    return {"months_compared": int(len(both)),
            "max_abs_diff": float(diff.max()),
            "max_abs_diff_month": f"{diff.idxmax():%Y-%m}",
            "mean_abs_diff": float(diff.mean()),
            "sign_flips": int((np.sign(both["new"]) != np.sign(both["old"])).sum()),
            "correlation": float(both["new"].corr(both["old"]))}


# ---------- the panel of sections 11-18, on the longer tape ----------

# how the vol sleeve measures its own vol: the sample std that shipped,
# the root mean square that keeps the mean, and the EWMA that keeps it
# and forgets gradually
ESTIMATORS = {"std": trailing_vol, "rms": trailing_rms_vol, "ewma": ewma_vol,
              "ewma_age": ewma_age_vol, "ewma_month": ewma_month_vol}


def frames(volcarry: pd.Series, target: float = VOL_TARGET, window: int = VOL_WINDOW_MONTHS,
           beta_window: int = BETA_WINDOW_MONTHS, volcarry_window: int | None = None,
           estimator: str = "std", xsmom_estimator: str = "std",
           estimator_kwargs: dict | None = None) -> dict:
    """multi_strategy.sleeve_frames with the vol sleeve handed in, so the
    only thing different from section 11 is how long that sleeve runs.

    `volcarry_window` sizes the vol sleeve on its own window and leaves the
    momentum sleeve on `window`; None is the shipped setting, both on 36.
    `estimator` is how the vol sleeve measures that window - see ESTIMATORS;
    `xsmom_estimator` is the momentum sleeve's, on the sample std unless
    section 24 asks otherwise. `estimator_kwargs` go to the vol sleeve's
    estimator - the lag and weight of section 25's month-matched EWMA.
    """
    market = market_monthly()
    xsmom = beta_hedged(xsmom_monthly(), market, beta_window)["hedged"].rename("xsmom")
    statarb = statarb_monthly()
    statarb.index = statarb.index.to_period("M").to_timestamp("M")
    volcarry = volcarry.copy()
    volcarry.index = volcarry.index.to_period("M").to_timestamp("M")
    return {"statarb": vol_targeted(statarb, statarb_trailing_vol(), target),
            "volcarry": vol_targeted(volcarry, ESTIMATORS[estimator](volcarry, volcarry_window or window,
                                                                     **(estimator_kwargs or {})), target),
            "xsmom": vol_targeted(xsmom, ESTIMATORS[xsmom_estimator](xsmom, window), target)}


def capped_panel(frames: dict, cap: float = LEVERAGE_CAP) -> pd.DataFrame:
    """The capped panel of section 11: raw returns times leverage clipped at `cap`."""
    scaled = pd.DataFrame({n: f["scaled"] for n, f in frames.items()}).dropna()
    raw = pd.DataFrame({n: f["raw"] for n, f in frames.items()}).loc[scaled.index]
    leverage = pd.DataFrame({n: f["leverage"] for n, f in frames.items()}).loc[scaled.index]
    return raw * leverage.clip(upper=cap)


def walk_forward_paths(panel: pd.DataFrame, lookback: int) -> tuple:
    """multi_strategy.walk_forward, keeping the monthly path of every scheme
    and the weights it held, instead of only its summary, so the months can
    be split afterwards and a month's weights looked up."""
    schemes = allocators()
    rows, held, dates = [], [], []
    for i in range(lookback, len(panel)):
        mu, cov = estimate(panel.iloc[i - lookback:i])
        nxt = panel.iloc[i].to_numpy(dtype=float)
        weights = {name: np.asarray(fn(mu, cov), dtype=float) for name, fn in schemes.items()}
        rows.append({name: float(w @ nxt) for name, w in weights.items()})
        held.append({name: dict(zip(panel.columns, w.round(4))) for name, w in weights.items()})
        dates.append(panel.index[i])
    return pd.DataFrame(rows, index=dates), pd.Series(held, index=dates)


def split_scores(paths: pd.DataFrame, holdout_from: str = HOLDOUT_FROM) -> dict:
    """Every scheme against equal weight on three samples: seen, unseen, both."""
    samples = {"seen": paths.loc[:pd.Timestamp(holdout_from) - pd.Timedelta(days=1)],
               "holdout": paths.loc[holdout_from:],
               "all": paths}
    out = {}
    for label, part in samples.items():
        ew = part["equal weight"].to_numpy()
        out[label] = {"months": int(len(part)),
                      "first": f"{part.index[0]:%Y-%m}", "last": f"{part.index[-1]:%Y-%m}",
                      "schemes": {name: {**performance(part[name]),
                                         "vs_equal_weight": paired_sharpe_bootstrap(part[name].to_numpy(), ew)}
                                  for name in part.columns}}
    return out


def holdout_study(lookbacks=LOOKBACKS, holdout_from: str = HOLDOUT_FROM) -> dict:
    extended = volcarry_extended()
    shipped = volcarry_monthly()
    shipped.index = shipped.index.to_period("M").to_timestamp("M")
    panel = capped_panel(frames(extended))
    new_months = extended.loc[holdout_from:]
    seen_sleeve = extended.loc[:pd.Timestamp(holdout_from) - pd.Timedelta(days=1)]
    worst = new_months.idxmin()
    study = {
        "holdout_from": holdout_from,
        "sleeve_agreement": agreement(extended, shipped),
        "sleeve": {
            "shipped_last": f"{shipped.index[-1]:%Y-%m}",
            "extended_last": f"{extended.index[-1]:%Y-%m}",
            "new_months": int(len(new_months)),
            "holdout": performance(new_months),
            "seen": performance(seen_sleeve),
            "worst_new_month": f"{worst:%Y-%m}",
            "worst_new_month_return": float(new_months.min()),
            "months_worse_in_history": int((seen_sleeve < new_months.min()).sum()),
            "path": [[f"{d:%Y-%m}", float(v)] for d, v in new_months.items()],
        },
        "panel": {"first": f"{panel.index[0]:%Y-%m}", "last": f"{panel.index[-1]:%Y-%m}",
                  "months": int(len(panel)),
                  "holdout_sleeves": {c: performance(panel.loc[holdout_from:, c]) for c in panel.columns}},
        "lookbacks": {},
    }
    for lookback in lookbacks:
        paths, held = walk_forward_paths(panel, lookback)
        worst_row = paths.loc[holdout_from:].idxmin()
        study["lookbacks"][str(lookback)] = {
            **split_scores(paths, holdout_from),
            "worst_holdout_month": {name: f"{d:%Y-%m}" for name, d in worst_row.items()},
            "holdout_path": {name: [[f"{d:%Y-%m}", float(v)] for d, v in paths.loc[holdout_from:, name].items()]
                             for name in paths.columns},
            # what each book held going into the sleeve's worst new month, and
            # the month after it - the de-risking the risk-based rules do
            "weights_into_worst": held.loc[worst],
            "weights_after_worst": held.loc[worst:].iloc[1] if len(held.loc[worst:]) > 1 else None,
            "volcarry_weight_path": {name: [[f"{d:%Y-%m}", w[name]["volcarry"]]
                                            for d, w in held.loc[holdout_from:].items()]
                                     for name in paths.columns},
        }
    return study


# ---------- the window the cut was made on ----------

# The panel is 56 months, so 42 is the longest window that still leaves the
# 13 holdout months traded; the main study's 24 and 12 sit in the middle.
WINDOWS = (6, 12, 18, 24, 36, 42)
RISK_BASED = ("inverse vol", "risk parity", "HRP", "min variance")


def window_sweep(panel: pd.DataFrame, windows=WINDOWS, holdout_from: str = HOLDOUT_FROM,
                 sleeve: str = "volcarry") -> dict:
    """Section 19's cut-after-the-loss, as a function of the window it was
    estimated on.

    The four risk-based rules took the vol sleeve from 37% of the book to
    25% after April 2025 and lagged 1/N in every one of the eight up months
    that followed. That cut is one month entering a variance estimate, so
    its size is a window-length question: April is one month in six or one
    in forty-two. Here the walk-forward is re-run at every window from 6 to
    42 months, and for each scheme the holdout is read three ways - what it
    held going into the sleeve's worst month, how much it cut the month
    after, and how many of the months after that it finished behind equal
    weight.

    Written before it ran:

    1. The cut shrinks with the window, roughly as one over it, for all four
       risk-based rules: at 6 months April is a sixth of the variance and
       the weight should roughly halve; at 42 it is a forty-second and the
       weight after should be within a few points of the weight before.
    2. The holdout Sharpe gap to 1/N shrinks toward zero as the window
       lengthens, and stays negative at every window. Any window that
       includes April cuts something and 1/N cuts nothing, and the sleeve
       then won eight in a row, so no window holds on well enough to catch
       up - the gap closes, it does not cross.
    3. Max Sharpe's weight going into April is the one number here with no
       clean prediction, because it comes off the mean, not the variance:
       the 12-month window was 90% in the sleeve and the 24-month 75%, and
       the 6-month window - Oct 2024 to Mar 2025, the sleeve's best run -
       should be the heaviest of all. Its April loss goes with that weight.
    """
    worst = panel.loc[holdout_from:, sleeve].idxmin()
    after = panel.loc[holdout_from:].index[panel.loc[holdout_from:].index > worst]
    prior = panel.loc[:worst, sleeve].iloc[:-1]
    out = {"holdout_from": holdout_from, "sleeve": sleeve, "worst_month": f"{worst:%Y-%m}",
           "worst_month_return": float(panel.loc[worst, sleeve]),
           # the month's square against the mean square of every month before
           # it: how many ordinary months of variance the one month is worth,
           # which is what decides how much of it a window can dilute
           "worst_month_in_ordinary_months": float(panel.loc[worst, sleeve] ** 2 / (prior ** 2).mean()),
           "months_after_worst": int(len(after)),
           "sleeve_after_worst": {"up_months": int((panel.loc[after, sleeve] > 0).sum()),
                                  "return": float((1 + panel.loc[after, sleeve]).prod() - 1)},
           "windows": {}}
    for window in windows:
        paths, held = walk_forward_paths(panel, window)
        # the sleeve's vol estimate the month after against the month before,
        # on this window: the whole of the risk-based cut is in this ratio
        with_it = panel.loc[:worst, sleeve].iloc[-window:].std(ddof=1)
        without = prior.iloc[-window:].std(ddof=1)
        part = paths.loc[holdout_from:]
        ew = part["equal weight"]
        schemes = {}
        for name in part.columns:
            w_into = held.loc[worst][name][sleeve]
            w_after = held.loc[after[0]][name][sleeve] if len(after) else None
            tail = held.loc[after]
            behind = part.loc[after, name] < ew.loc[after]
            schemes[name] = {
                **performance(part[name]),
                "vs_equal_weight": paired_sharpe_bootstrap(part[name].to_numpy(), ew.to_numpy()),
                "sharpe_gap": float(performance(part[name])["sharpe"] - performance(ew)["sharpe"]),
                "worst_month_return": float(part.loc[worst, name]),
                "weight_into_worst": float(w_into),
                "weight_after_worst": None if w_after is None else float(w_after),
                "cut": None if w_after is None else float(w_into - w_after),
                "cut_share": None if w_after is None or w_into == 0 else float((w_into - w_after) / w_into),
                "lowest_weight_after": float(min(h[name][sleeve] for h in tail)) if len(tail) else None,
                "weight_at_end": float(held.iloc[-1][name][sleeve]),
                "months_behind_after_worst": int(behind.sum()),
                "return_after_worst": float((1 + part.loc[after, name]).prod() - 1),
                "shortfall_after_worst": float(((1 + part.loc[after, name]).prod()
                                                - (1 + ew.loc[after]).prod())),
            }
        out["windows"][str(window)] = {"months_traded": int(len(paths)),
                                       "first_traded": f"{paths.index[0]:%Y-%m}",
                                       "holdout_months": int(len(part)),
                                       "sleeve_vol_multiplier": float(with_it / without),
                                       "schemes": schemes}
    return out


def window_verdicts(sweep: dict, risk_based=RISK_BASED) -> dict:
    """The three predictions, scored on the sweep."""
    windows = sorted(int(w) for w in sweep["windows"])
    by = {int(w): v["schemes"] for w, v in sweep["windows"].items()}
    # a worst month that is the last month has no month after, and no cut
    cuts = {name: [np.nan if by[w][name]["cut"] is None else by[w][name]["cut"] for w in windows]
            for name in risk_based}
    gaps = {name: [by[w][name]["sharpe_gap"] for w in windows] for name in by[windows[0]]}
    # one over the window, scaled to the shortest window's cut, is the shape
    # prediction 1 names; the ratio of the longest cut to it says how close
    scale = {name: [c[0] * windows[0] / w for w in windows] for name, c in cuts.items()}
    return {
        "windows": windows,
        "cut_shrinks_with_window": {name: all(b < a for a, b in zip(c, c[1:])) for name, c in cuts.items()},
        "cut_longest_over_shortest": {name: c[-1] / c[0] if c[0] else None for name, c in cuts.items()},
        "one_over_window_would_give": {name: s[-1] / cuts[name][0] if cuts[name][0] else None
                                       for name, s in scale.items()},
        "gap_closes_with_window": {name: g[-1] > g[0] for name, g in gaps.items()},
        "gap_negative_at_every_window": {name: all(x < 0 for x in g) for name, g in gaps.items()},
        "best_window_for": {name: windows[int(np.argmax(g))] for name, g in gaps.items()},
        "max_sharpe_heaviest_at": windows[int(np.argmax([by[w]["max Sharpe"]["weight_into_worst"]
                                                          for w in windows]))],
        "months_behind": {name: [by[w][name]["months_behind_after_worst"] for w in windows]
                          for name in by[windows[0]]},
    }


def print_window_sweep(sweep: dict, verdicts: dict) -> None:
    windows = verdicts["windows"]
    by = {int(w): v for w, v in sweep["windows"].items()}
    n_after = sweep["months_after_worst"]
    print(f"\nTHE WINDOW THE CUT WAS MADE ON   worst holdout month for the {sweep['sleeve']} sleeve "
          f"{sweep['worst_month']} at {sweep['worst_month_return']:+.1%}, worth "
          f"{sweep['worst_month_in_ordinary_months']:.0f} ordinary months of variance; "
          f"the {n_after} months after it: "
          f"{sweep['sleeve_after_worst']['up_months']} up, {sweep['sleeve_after_worst']['return']:+.1%}")
    print("\n   the sleeve's vol estimate the month after, over the month before: " + ", ".join(
        f"{w}mo x{by[w]['sleeve_vol_multiplier']:.2f}" for w in windows))
    names = list(by[windows[0]]["schemes"])
    print(f"\n   weight on the sleeve going into {sweep['worst_month']} -> the month after (cut in points):")
    print(f"\n{'window':>7} " + " ".join(f"{n[:12]:>22}" for n in names))
    for w in windows:
        print(f"{w:>5}mo " + " ".join(
            f"{by[w]['schemes'][n]['weight_into_worst']:>6.0%} -> {by[w]['schemes'][n]['weight_after_worst']:>4.0%} "
            f"({by[w]['schemes'][n]['cut'] * 100:>+4.0f})" for n in names))
    print(f"\n   {sweep['worst_month']} return, then months behind equal weight of the {n_after} after it, "
          "and the holdout Sharpe gap to equal weight [bootstrap 90%]:")
    print(f"\n{'window':>7} " + " ".join(f"{n[:12]:>28}" for n in names))
    for w in windows:
        cells = []
        for n in names:
            s = by[w]["schemes"][n]
            b = s["vs_equal_weight"]
            cells.append(f"{s['worst_month_return']:>+6.1%} {s['months_behind_after_worst']:>2}/{n_after} "
                         f"{s['sharpe_gap']:>+5.2f} [{b['low']:>+5.2f},{b['high']:>+5.2f}]")
        print(f"{w:>5}mo " + " ".join(f"{c:>28}" for c in cells))
    print("\n   the predictions:")
    for name in RISK_BASED:
        print(f"   {name:>13}: cut shrinks with the window {str(verdicts['cut_shrinks_with_window'][name]):<5} "
              f"(42mo cut is {verdicts['cut_longest_over_shortest'][name]:.2f} of 6mo's; 1/window says "
              f"{verdicts['one_over_window_would_give'][name]:.2f}); gap closes {str(verdicts['gap_closes_with_window'][name]):<5} "
              f"and stays negative {str(verdicts['gap_negative_at_every_window'][name]):<5} best window {verdicts['best_window_for'][name]}mo")
    print(f"   {'max Sharpe':>13}: heaviest in the sleeve going in at {verdicts['max_sharpe_heaviest_at']}mo; "
          f"best window {verdicts['best_window_for']['max Sharpe']}mo; gap closes "
          f"{verdicts['gap_closes_with_window']['max Sharpe']}, negative throughout "
          f"{verdicts['gap_negative_at_every_window']['max Sharpe']}")


# ---------- the sleeve's own window ----------

# Before the allocator sees the vol sleeve, the sleeve sizes itself: section
# 12 scales every month by target / trailing vol, on a 36-month window,
# capped at 5x. So April 2025 enters two variance estimates, not one, and
# section 20 only swept the allocator's. The sleeve has history from 2007,
# so 60 months is available before the panel starts in 2021; 6 is the
# shortest section 20 ran.
SLEEVE_WINDOWS = (6, 12, 24, 36, 60)


def exact_multiplier(estimator: str, window: int, k_own: float, k_out: float,
                     estimator_kwargs: dict | None = None) -> float | None:
    """What each kept-mean estimator's own arithmetic says its estimate
    does after a month worth `k_own` ordinary months of it.

    The rms window takes the month in and drops the one `window` back:
    sqrt(1 + (k_own - k_out) / w). An EWMA drops nothing and its
    multiplier is its recursion, sqrt(lam + (1 - lam) k_own): with the
    newest month at 1/w that is sqrt((w - 1 + k) / w), with the mean age
    matched sqrt((w - 1 + 2k) / (w + 1)), and with lam set by the weight
    on a chosen month whatever that lam is. The sample std has no exact
    form, because its mean moves too.
    """
    if estimator == "std":
        return None
    if estimator == "rms":
        return float(np.sqrt(1 + (k_own - k_out) / window))
    match = {"ewma": "newest", "ewma_age": "age", "ewma_month": "month"}[estimator]
    lam = ewma_lambda(window, match, **(estimator_kwargs or {}))
    return float(np.sqrt(lam + (1 - lam) * k_own))


def sleeve_window_sweep(volcarry: pd.Series, windows=SLEEVE_WINDOWS,
                        lookback: int = LOOKBACK_MONTHS, holdout_from: str = HOLDOUT_FROM,
                        sleeve: str = "volcarry", cap: float = LEVERAGE_CAP,
                        target: float = VOL_TARGET, estimator: str = "std",
                        xsmom_estimator: str = "std", estimator_kwargs: dict | None = None) -> dict:
    """Section 20's question asked of the other dial: the window the vol
    sleeve sizes itself on, with the allocator's held at `lookback`.

    The sleeve's leverage in month t is target over the trailing vol at
    t-1, so the month after April the sleeve cuts itself by one minus the
    inverse of the vol multiplier section 20 measured - before any
    allocator moves a weight. The book's exposure to the raw strategy is
    the allocator's weight times the sleeve's leverage, and that product
    is what this sweep reads, going into April and the month after, for
    every scheme and every sleeve window.

    Written before it ran:

    1. The sleeve's own cut is set by the same ratio as section 20's: with
       April worth k ordinary months of variance, the vol estimate goes
       x sqrt((w - 1 + k) / w) and the leverage the inverse of that, so
       the sleeve cuts itself by about 56% at 6 months, 43% at 12, 30% at
       24, 23% at 36 and 16% at 60 - and nothing the allocator does can
       put that back.
    2. Equal weight is not immune. Sections 19 and 20 said 1/N "cuts
       nothing"; it cuts no WEIGHT, and the sleeve under it cut itself by
       a quarter at the shipped window. Every book's exposure to the raw
       strategy fell after April by at least the sleeve's own cut, and the
       risk-based books' fell by that compounded with theirs - roughly
       half at 36/24, the shipped pair.
    3. The window sets what the sleeve took into April: a short window is
       the calm of late 2024 and levers up into it, a long one still
       remembers 2022 and does not. So the sleeve's April loss on the
       scaled series is largest at 6 months and smallest at 60, and its
       own holdout Sharpe rises with the window - the long window took
       less into April and gave less back after it.
    4. The allocator's cut, as a share of its weight, is deepest at the
       shortest sleeve window, because the April the allocator's 24-month
       variance sees is the scaled one, and the scaled April is largest
       where the leverage into it was.

    `cap` and `target` are the book's, applied to every sleeve: section 22
    moves them to see what the window does when the cap is not standing
    on it. `estimator` is the vol sleeve's own, section 23's dial;
    `xsmom_estimator` is the momentum sleeve's, section 24's;
    `estimator_kwargs` set section 25's month-matched EWMA, whose decay
    does not depend on `window` at all.
    """
    out = {"holdout_from": holdout_from, "sleeve": sleeve, "lookback": lookback,
           "cap": cap, "target": target, "estimator": estimator,
           "xsmom_estimator": xsmom_estimator, "estimator_kwargs": dict(estimator_kwargs or {}),
           "windows": {}}
    for window in windows:
        fr = frames(volcarry, target=target, volcarry_window=window, estimator=estimator,
                    xsmom_estimator=xsmom_estimator, estimator_kwargs=estimator_kwargs)
        panel = capped_panel(fr, cap)
        own = fr[sleeve].loc[panel.index]
        leverage = own["leverage"].clip(upper=cap)
        raw = own["raw"]
        worst = raw.loc[holdout_from:].idxmin()
        hold = panel.loc[holdout_from:].index
        after = hold[hold > worst]
        prior = raw.loc[:worst].iloc[:-1]
        # the raw sleeve's worst holdout month against an ordinary one, on
        # the months the sleeve itself has - the k in prediction 1
        k = float(raw.loc[worst] ** 2 / (prior.iloc[-window:] ** 2).mean())
        # the same month against the sample variance, which is what the
        # shipped estimator measures it against - section 22's correction
        k_demeaned = float((raw.loc[worst] - prior.iloc[-window:].mean()) ** 2
                           / prior.iloc[-window:].var(ddof=1))
        # the ratio counts the month that comes in and not the one that goes
        # out: a window is a queue, and the month it drops when April enters
        # is the month `window` months before - for a whole number of years,
        # an earlier April. The exact rms multiplier is 1 + (k - k_out) / w;
        # the EWMA drops nothing and weights April against its own estimate
        # (on the sleeve's whole history, which reaches past the panel's
        # start: k above is on the panel's months, as sections 21 and 22 read it)
        history = fr[sleeve]["raw"].loc[:worst].iloc[:-1]
        out_month = history.iloc[-window]
        var_in = own.loc[worst, "vol"] ** 2 / MONTHS_PER_YEAR
        k_own = float(raw.loc[worst] ** 2 / var_in)
        k_out = float(out_month ** 2 / var_in)
        # an EWMA's multiplier is its own recursion: sqrt(lam + (1 - lam) k)
        # on its own k - see exact_multiplier
        exact = exact_multiplier(estimator, window, k_own, k_out, estimator_kwargs)
        paths, held = walk_forward_paths(panel, lookback)
        part = paths.loc[holdout_from:]
        ew = part["equal weight"]
        lev_into = float(leverage.loc[worst])
        lev_after = float(leverage.loc[after[0]]) if len(after) else None
        scaled = panel[sleeve]
        # the momentum sleeve, so section 24 can see what sizing it on the
        # same estimator did to it (nothing, if its mean is nothing)
        xs = fr["xsmom"].loc[panel.index]
        xs_lev = xs["leverage"].clip(upper=cap)
        row = {"worst_month": f"{worst:%Y-%m}", "months_traded": int(len(paths)),
               "xsmom": {"leverage_into_worst": float(xs_lev.loc[worst]),
                         "mean_leverage_holdout": float(xs_lev.loc[holdout_from:].mean()),
                         "mean_leverage": float(xs_lev.mean()),
                         "mean_share_of_mean_square": float(
                             xs["raw"].mean() ** 2 / (xs["raw"] ** 2).mean()),
                         **{f"holdout_{k}": v for k, v in performance(panel.loc[holdout_from:, "xsmom"]).items()}},
               "worst_in_ordinary_months": k,
               "worst_in_ordinary_months_demeaned": k_demeaned,
               "worst_in_ordinary_months_own_estimate": k_own,
               "month_dropped": f"{history.index[-window]:%Y-%m}",
               "month_dropped_return": float(out_month),
               "month_dropped_in_ordinary_months": k_out,
               "predicted_multiplier_demeaned": float(np.sqrt((window - 1 + k_demeaned) / window)),
               "predicted_multiplier_exact": exact,
               "vol_multiplier": float(own.loc[after[0], "vol"] / own.loc[worst, "vol"]) if len(after) else None,
               "predicted_multiplier": float(np.sqrt((window - 1 + k) / window)),
               "leverage_into_worst": lev_into, "leverage_after_worst": lev_after,
               "uncapped_leverage_into_worst": float(own.loc[worst, "leverage"]),
               "uncapped_leverage_after_worst": float(own.loc[after[0], "leverage"]) if len(after) else None,
               "vol_into_worst": float(own.loc[worst, "vol"]),
               "vol_after_worst": float(own.loc[after[0], "vol"]) if len(after) else None,
               "cap_binds_into_worst": bool(own.loc[worst, "leverage"] > cap),
               "cap_binds_after_worst": bool(own.loc[after[0], "leverage"] > cap) if len(after) else None,
               # how much of the time the target asks for more than the cap
               # allows: the share of months the "vol targeting" is the cap
               "cap_binds_share": float((own["leverage"] > cap).mean()),
               "cap_binds_share_holdout": float((own.loc[holdout_from:, "leverage"] > cap).mean()),
               "own_cut": None if lev_after is None else float(1 - lev_after / lev_into),
               "predicted_own_cut": float(1 - 1 / np.sqrt((window - 1 + k) / window)),
               "predicted_own_cut_demeaned": float(1 - 1 / np.sqrt((window - 1 + k_demeaned) / window)),
               # the scaled month against the scaled series' mean square on the
               # allocator's own window: what the allocator's variance sees
               "scaled_worst_in_ordinary_months": float(
                   scaled.loc[worst] ** 2 / (scaled.loc[:worst].iloc[:-1].iloc[-lookback:] ** 2).mean()),
               "sleeve": {**performance(scaled.loc[holdout_from:]),
                          "worst_month_return": float(scaled.loc[worst]),
                          "raw_worst_month_return": float(raw.loc[worst]),
                          "return_after_worst": float((1 + scaled.loc[after]).prod() - 1),
                          "raw_return_after_worst": float((1 + raw.loc[after]).prod() - 1),
                          "mean_leverage_holdout": float(leverage.loc[holdout_from:].mean())},
               "schemes": {}}
        for name in part.columns:
            w_into = float(held.loc[worst][name][sleeve])
            w_after = float(held.loc[after[0]][name][sleeve]) if len(after) else None
            x_into = w_into * lev_into
            x_after = None if w_after is None else w_after * lev_after
            row["schemes"][name] = {
                **performance(part[name]),
                "xsmom_weight_into_worst": float(held.loc[worst][name]["xsmom"]),
                "vs_equal_weight": paired_sharpe_bootstrap(part[name].to_numpy(), ew.to_numpy()),
                "sharpe_gap": float(performance(part[name])["sharpe"] - performance(ew)["sharpe"]),
                "worst_month_return": float(part.loc[worst, name]),
                "weight_into_worst": w_into, "weight_after_worst": w_after,
                "weight_cut_share": None if w_after is None or w_into == 0 else float(1 - w_after / w_into),
                "exposure_into_worst": x_into, "exposure_after_worst": x_after,
                "exposure_cut_share": None if x_after is None or x_into == 0 else float(1 - x_after / x_into),
                "months_behind_after_worst": int((part.loc[after, name] < ew.loc[after]).sum()),
                "return_after_worst": float((1 + part.loc[after, name]).prod() - 1),
            }
        out["windows"][str(window)] = row
    return out


def sleeve_window_verdicts(sweep: dict, risk_based=RISK_BASED) -> dict:
    """The four predictions, scored on the sweep."""
    windows = sorted(int(w) for w in sweep["windows"])
    by = {int(w): v for w, v in sweep["windows"].items()}
    # a worst month that is the last month has no month after, and no cut
    own = [np.nan if by[w]["own_cut"] is None else by[w]["own_cut"] for w in windows]
    predicted = [by[w]["predicted_own_cut"] for w in windows]
    sleeve_april = [by[w]["sleeve"]["worst_month_return"] for w in windows]
    sleeve_sharpe = [by[w]["sleeve"]["sharpe"] for w in windows]
    names = list(by[windows[0]]["schemes"])
    exposure = {n: [np.nan if by[w]["schemes"][n]["exposure_cut_share"] is None
                    else by[w]["schemes"][n]["exposure_cut_share"] for w in windows] for n in names}
    weight = {n: [np.nan if by[w]["schemes"][n]["weight_cut_share"] is None
                  else by[w]["schemes"][n]["weight_cut_share"] for w in windows] for n in names}
    return {
        "windows": windows,
        # the thing none of the predictions allowed for
        "cap_binds_into_worst": [by[w]["cap_binds_into_worst"] for w in windows],
        "cap_binds_after_worst": [by[w]["cap_binds_after_worst"] for w in windows],
        "cap_binds_share": [by[w]["cap_binds_share"] for w in windows],
        "cap_binds_share_holdout": [by[w]["cap_binds_share_holdout"] for w in windows],
        # 1. the sleeve's own cut, against the ratio's prediction
        "own_cut": own, "predicted_own_cut": predicted,
        "own_cut_within_five_points": [abs(a - b) < 0.05 for a, b in zip(own, predicted)],
        "own_cut_shrinks_with_window": all(b < a for a, b in zip(own, own[1:])),
        # 2. every book's exposure fell by at least the sleeve's own cut, and
        #    the risk-based books' by more
        "equal_weight_exposure_cut_is_own_cut": [abs(exposure["equal weight"][i] - own[i]) < 1e-6
                                                 for i in range(len(windows))],
        "risk_based_exposure_cut_above_own": {n: all(e > o for e, o in zip(exposure[n], own))
                                              for n in risk_based},
        "exposure_cut": exposure,
        "exposure_cut_at_shipped": {n: by[36]["schemes"][n]["exposure_cut_share"] for n in names} if 36 in by else None,
        # 3. April largest at the shortest window, the sleeve's Sharpe rising with it
        "sleeve_april": sleeve_april,
        "sleeve_april_worst_at": windows[int(np.argmin(sleeve_april))],
        "sleeve_sharpe": sleeve_sharpe,
        "sleeve_sharpe_rises_with_window": all(b > a for a, b in zip(sleeve_sharpe, sleeve_sharpe[1:])),
        "sleeve_best_window": windows[int(np.argmax(sleeve_sharpe))],
        "leverage_into": [by[w]["leverage_into_worst"] for w in windows],
        # 4. the allocator's own cut deepest at the shortest sleeve window
        "weight_cut": weight,
        "weight_cut_deepest_at": {n: windows[int(np.argmax(weight[n]))] for n in risk_based},
        "sharpe_gap": {n: [by[w]["schemes"][n]["sharpe_gap"] for w in windows] for n in names},
        "months_behind": {n: [by[w]["schemes"][n]["months_behind_after_worst"] for w in windows] for n in names},
    }


def print_sleeve_window_sweep(sweep: dict, verdicts: dict) -> None:
    windows = verdicts["windows"]
    by = {int(w): v for w, v in sweep["windows"].items()}
    first = by[windows[0]]
    print(f"\nTHE SLEEVE'S OWN WINDOW   the {sweep['sleeve']} sleeve sized on 6 to 60 months, the "
          f"allocator on {sweep['lookback']}; worst holdout month {first['worst_month']} at "
          f"{first['sleeve']['raw_worst_month_return']:+.1%} raw")
    print(f"\n   the sleeve by itself: leverage into {first['worst_month']} -> the month after, the cut "
          f"it made on its own (and what the ratio predicts), its scaled {first['worst_month']}, "
          "and its holdout Sharpe:")
    print(f"\n{'window':>7} {'vol in':>7} {'asks':>6} {'lev in':>7} {'vol out':>8} {'asks':>6} {'lev out':>8} "
          f"{'own cut':>8} {'predicted':>10} {'cap binds':>10} {'April':>7} {'after':>7} {'Sharpe':>7}")
    for w in windows:
        r = by[w]
        print(f"{w:>5}mo {r['vol_into_worst']:>7.2%} {r['uncapped_leverage_into_worst']:>5.2f}x "
              f"{r['leverage_into_worst']:>6.2f}x {r['vol_after_worst']:>8.2%} "
              f"{r['uncapped_leverage_after_worst']:>5.2f}x {r['leverage_after_worst']:>7.2f}x "
              f"{r['own_cut']:>8.0%} {r['predicted_own_cut']:>10.0%} "
              f"{r['cap_binds_share']:>4.0%}/{r['cap_binds_share_holdout']:>4.0%} "
              f"{r['sleeve']['worst_month_return']:>+7.1%} {r['sleeve']['return_after_worst']:>+7.1%} "
              f"{r['sleeve']['sharpe']:>+7.2f}")
    print(f"\n   (asks = target / vol, before the {LEVERAGE_CAP:.0f}x cap; cap binds = share of panel "
          "months / holdout months the sleeve asks for more than the cap)")
    names = list(first["schemes"])
    print("\n   each book's exposure to the raw strategy (weight x leverage) going in -> after, "
          "and the cut as a share:")
    print(f"\n{'window':>7} " + " ".join(f"{n[:12]:>22}" for n in names))
    for w in windows:
        print(f"{w:>5}mo " + " ".join(
            f"{by[w]['schemes'][n]['exposure_into_worst']:>5.2f} -> {by[w]['schemes'][n]['exposure_after_worst']:>4.2f} "
            f"({by[w]['schemes'][n]['exposure_cut_share']:>4.0%})" for n in names))
    print("\n   the allocator's own cut as a share of its weight, months behind 1/N of the "
          f"{len(by[windows[0]]['schemes'][names[0]]) and 8} after, and the holdout Sharpe gap [bootstrap 90%]:")
    print(f"\n{'window':>7} " + " ".join(f"{n[:12]:>26}" for n in names))
    for w in windows:
        cells = []
        for n in names:
            s = by[w]["schemes"][n]
            b = s["vs_equal_weight"]
            cut = "   -" if s["weight_cut_share"] is None else f"{s['weight_cut_share']:>4.0%}"
            cells.append(f"{cut} {s['months_behind_after_worst']:>1}/8 {s['sharpe_gap']:>+5.2f} "
                         f"[{b['low']:>+5.2f},{b['high']:>+5.2f}]")
        print(f"{w:>5}mo " + " ".join(f"{c:>26}" for c in cells))
    v = verdicts
    print("\n   the predictions:")
    print(f"   0. the cap binds going into {first['worst_month']} at "
          f"{sum(v['cap_binds_into_worst'])} of {len(windows)} windows, and the month after at "
          f"{sum(v['cap_binds_after_worst'])}")
    print("   1. own cut within five points of the ratio's: "
          f"{sum(v['own_cut_within_five_points'])} of {len(windows)} windows; shrinks with the window "
          f"{v['own_cut_shrinks_with_window']}")
    print("   2. equal weight's exposure cut is the sleeve's own cut at every window: "
          f"{all(v['equal_weight_exposure_cut_is_own_cut'])}; risk-based books cut more than that at every "
          "window: " + ", ".join(f"{n} {ok}" for n, ok in v["risk_based_exposure_cut_above_own"].items()))
    print(f"   3. the sleeve's April is worst at {v['sleeve_april_worst_at']}mo; its Sharpe rises with the "
          f"window {v['sleeve_sharpe_rises_with_window']}, best at {v['sleeve_best_window']}mo")
    print("   4. the allocator's cut is deepest at: " + ", ".join(
        f"{n} {w}mo" for n, w in v["weight_cut_deepest_at"].items()))


# ---------- section 22: unpin the dial ----------

UNPINNED = (("10% / 5x", 0.10, 5.0), ("10% / 10x", 0.10, 10.0), ("10% / uncapped", 0.10, np.inf),
            ("5% / 5x", 0.05, 5.0), ("5% / 10x", 0.05, 10.0))


def unpinned_sweep(volcarry: pd.Series, settings=UNPINNED, windows=SLEEVE_WINDOWS,
                   lookback: int = LOOKBACK_MONTHS, holdout_from: str = HOLDOUT_FROM) -> dict:
    """Section 21 again, at settings where the cap is not the leverage.

    Section 21 swept the vol sleeve's own window and found it set nothing,
    because a 10% target on a sleeve that makes under 2% of vol asks for
    five to eight times and the 5x cap gave five whatever the window. This
    runs the same sweep with the dial unpinned two ways: a higher cap at
    the same target, and the shipped cap at half the target. Both are the
    book's settings and move every sleeve, so the comparison stays a book
    against a book.

    Written before it ran:

    1. Unpinned, the window does what section 20's ratio says. With the
       cap off the leverage going into April, the sleeve's own cut after it
       is one minus the inverse of the vol multiplier, within five points,
       at every window - the 56/43/30/23/16% section 21 predicted and could
       not see. At 10x the cap should still bind at the two shortest
       windows going in (the calm of late 2024 asks for more than ten), so
       the clean reading is the 5% target.
    2. The hump goes. Section 21 found the sleeve's holdout Sharpe best at
       36 months because 36 was where the cap never let go, so a fixed 5x
       took the whole recovery. With the cap off, the sleeve's Sharpe
       should rise with the window, as section 21's prediction 3 said:
       the long window took less into April and gives less back after.
    3. The April is worse at 10x. The sleeve goes in at 7.9x instead of 5x
       at the shipped window, so the scaled April is about -17% against
       -11%, and the allocator's cut is deeper than section 21's at every
       window - the April the 24-month variance sees is the scaled one.
    4. Nothing here rescues the risk-based books. The Sharpe gap to 1/N
       stays negative for all four at the shipped lookback in every
       setting; unpinning the dial changes how the sleeve sizes itself,
       not whether the allocator should have cut it.
    """
    out = {"holdout_from": holdout_from, "lookback": lookback, "settings": {}}
    for label, target, cap in settings:
        out["settings"][label] = sleeve_window_sweep(volcarry, windows, lookback, holdout_from,
                                                     cap=cap, target=target)
    return out


def unpinned_verdicts(sweep: dict, risk_based=RISK_BASED) -> dict:
    """The four predictions, scored across the settings."""
    labels = list(sweep["settings"])
    per = {label: sleeve_window_verdicts(sweep["settings"][label], risk_based) for label in labels}
    shipped = per[labels[0]]
    windows = shipped["windows"]

    def cap_free(label):
        v = per[label]
        return [not (a or b) for a, b in zip(v["cap_binds_into_worst"], v["cap_binds_after_worst"])]

    def within(label):
        v = per[label]
        return [ok for ok, free in zip(v["own_cut_within_five_points"], cap_free(label)) if free]

    # 3. the allocator's cut against the shipped setting's, by scheme and window
    deeper = {}
    for label in labels[1:]:
        deeper[label] = {n: [a > b for a, b in zip(per[label]["weight_cut"][n], shipped["weight_cut"][n])]
                         for n in risk_based}
    return {
        "settings": labels, "windows": windows,
        "cap_binds_into_worst": {label: per[label]["cap_binds_into_worst"] for label in labels},
        "cap_binds_share": {label: per[label]["cap_binds_share"] for label in labels},
        "cap_free_windows": {label: cap_free(label) for label in labels},
        # 1. where the cap is off both going in and coming out, the ratio predicts the cut
        "own_cut": {label: per[label]["own_cut"] for label in labels},
        "predicted_own_cut": shipped["predicted_own_cut"],
        "ratio_within_five_points_where_cap_free": {label: within(label) for label in labels},
        "ratio_holds_where_cap_free": {label: bool(within(label)) and all(within(label)) for label in labels},
        # 2. the hump
        "sleeve_sharpe": {label: per[label]["sleeve_sharpe"] for label in labels},
        "sleeve_best_window": {label: per[label]["sleeve_best_window"] for label in labels},
        "sleeve_sharpe_rises_with_window": {label: per[label]["sleeve_sharpe_rises_with_window"]
                                            for label in labels},
        # 3. the April and the allocator's cut
        "sleeve_april": {label: per[label]["sleeve_april"] for label in labels},
        "leverage_into": {label: per[label]["leverage_into"] for label in labels},
        "weight_cut": {label: per[label]["weight_cut"] for label in labels},
        "allocator_cuts_deeper_than_shipped": {label: {n: all(d) for n, d in deeper[label].items()}
                                               for label in labels[1:]},
        # 4. the gap to 1/N
        "sharpe_gap": {label: per[label]["sharpe_gap"] for label in labels},
        "risk_based_behind_equal_weight_everywhere": {
            label: all(g < 0 for n in risk_based for g in per[label]["sharpe_gap"][n]) for label in labels},
    }


def print_unpinned(sweep: dict, verdicts: dict) -> None:
    v = verdicts
    windows = v["windows"]
    print("\nUNPIN THE DIAL   section 21's sweep at settings where the cap is not the leverage")
    print("\n   the sleeve by itself at each setting: leverage into the worst month -> after, the cut it "
          "made on its own\n   (the ratio predicts " + ", ".join(f"{p:.0%}" for p in v["predicted_own_cut"])
          + f" at {', '.join(f'{w}mo' for w in windows)}), its scaled April, and its holdout Sharpe:")
    for label, s in sweep["settings"].items():
        by = {int(w): r for w, r in s["windows"].items()}
        binds = ", ".join(f"{by[w]['cap_binds_share']:.0%}" for w in windows)
        print(f"\n   {label}   (cap binds in {binds} of panel months)")
        print(f"{'window':>7} {'lev in':>7} {'lev out':>8} {'own cut':>8} {'April':>7} {'after':>7} {'Sharpe':>7}")
        for w in windows:
            r = by[w]
            cut = "   -" if r["own_cut"] is None else f"{r['own_cut']:>4.0%}"
            print(f"{w:>5}mo {r['leverage_into_worst']:>6.2f}x {r['leverage_after_worst']:>7.2f}x "
                  f"{cut:>8} {r['sleeve']['worst_month_return']:>+7.1%} "
                  f"{r['sleeve']['return_after_worst']:>+7.1%} {r['sleeve']['sharpe']:>+7.2f}")
    print("\n   the allocator's own cut as a share of its weight, HRP and min variance, and the Sharpe gap to 1/N:")
    print(f"\n{'setting':>15} " + " ".join(f"{w:>5}mo" for w in windows) + "   " + " ".join(f"{w:>5}mo" for w in windows))
    for label in v["settings"]:
        for n in ("HRP", "min variance"):
            cuts = " ".join("    -" if c != c else f"{c:>6.0%}" for c in v["weight_cut"][label][n])
            gaps = " ".join(f"{g:>+6.2f}" for g in v["sharpe_gap"][label][n])
            print(f"{label:>15} {cuts}   {gaps}   {n}")
    print("\n   the predictions:")
    print("   1. where the cap is off going in and coming out, the own cut is within five points of the ratio: "
          + ", ".join(f"{label} {sum(ok)}/{len(ok)}" for label, ok in v["ratio_within_five_points_where_cap_free"].items()))
    print("   2. the sleeve's Sharpe rises with the window: " + ", ".join(
        f"{label} {'yes' if ok else 'no'} (best {v['sleeve_best_window'][label]}mo)"
        for label, ok in v["sleeve_sharpe_rises_with_window"].items()))
    print("   3. the allocator cuts deeper than at the shipped setting, every window: " + ", ".join(
        f"{label} " + "/".join("yes" if ok else "no" for ok in d.values())
        for label, d in v["allocator_cuts_deeper_than_shipped"].items()))
    print("   4. every risk-based book behind 1/N at every window: " + ", ".join(
        f"{label} {'yes' if ok else 'no'}" for label, ok in v["risk_based_behind_equal_weight_everywhere"].items()))



# ---------- section 23: keep the mean ----------

# The two settings from section 22 where the cap is off the leverage going
# into April: the shipped target at twice the cap, and half the target at
# twice the cap (which is 10% / uncapped everywhere but 6 months).
KEPT_MEAN = (("10% / 10x", 0.10, 10.0), ("5% / 10x", 0.05, 10.0))
ESTIMATOR_ORDER = ("std", "rms", "ewma")


def estimator_sweep(volcarry: pd.Series, settings=KEPT_MEAN, estimators=ESTIMATOR_ORDER,
                    windows=SLEEVE_WINDOWS, lookback: int = LOOKBACK_MONTHS,
                    holdout_from: str = HOLDOUT_FROM) -> dict:
    """Section 22 again, with the sleeve sizing on an estimator that keeps
    the mean.

    Section 22 found the ratio that predicts the sleeve's own cut after
    April was written on the mean square while the sleeve sizes on a sample
    standard deviation, which subtracts the mean first, and that a Sharpe-2
    sleeve keeps a third of its variance there. Put the demeaned k in the
    formula and it lands on the measured multiplier at every window but
    six months. This runs the same sweep three ways: the sample std that
    shipped, a root mean square over the same window, and a RiskMetrics
    EWMA with the newest month weighted 1/window so April enters each
    estimate with the same weight it has in the window.

    Written before it ran:

    1. On the rms estimator the original ratio is right. Its k is the
       mean-square k the ratio was written on, so the sleeve's own cut is
       within three points of section 20's 46/36/28/24/12% at every window,
       six months included - the six-month overshoot in section 22 was the
       window's mean moving when April entered it, and this estimator has
       no mean to move.
    2. The rms sleeve is a smaller sleeve. Keeping the mean adds a third to
       the variance, so the vol is 15% higher and the leverage 13% lower at
       every window going into April: 6.9x at the shipped 36 months against
       7.9x, a scaled April near -15% against -17%, the cap binding less
       often, and the holdout Sharpe within 0.10 of the std row because the
       two estimates differ by a factor that moves slowly.
    3. The EWMA cuts what the window cuts. With the newest month at 1/w in
       both, April moves the two estimates by the same amount, so the EWMA's
       own cut is within two points of the rms window's at every w.
    4. And then it holds on. The window drops April after w months; the
       EWMA never does, it only decays it, and at the 6- and 12-month
       equivalents the window has forgotten April before the holdout ends
       while the EWMA still carries a quarter of it. So the EWMA re-levers
       less into the recovery and its holdout Sharpe is below the rms
       window's at 6 and 12, and within 0.05 of it at 24, 36 and 60, where
       neither has dropped the month yet.
    5. The allocator barely notices. Its HRP cut as a share of its weight is
       within five points of the std row at every window on both
       estimators: the series it is handed is the same raw sleeve at a
       slightly different leverage, and section 22's shallow cut at 6 and
       12 months was about the leverage swinging with each half-year's
       calm, which keeping the mean does not change.
    """
    out = {"holdout_from": holdout_from, "lookback": lookback, "settings": {}}
    for label, target, cap in settings:
        out["settings"][label] = {
            estimator: sleeve_window_sweep(volcarry, windows, lookback, holdout_from,
                                           cap=cap, target=target, estimator=estimator)
            for estimator in estimators}
    return out


def estimator_verdicts(sweep: dict, risk_based=RISK_BASED) -> dict:
    """The five predictions, scored at each setting."""
    out = {"settings": list(sweep["settings"]), "by_setting": {}}
    for label, by_est in sweep["settings"].items():
        per = {est: sleeve_window_verdicts(s, risk_based) for est, s in by_est.items()}
        windows = per["std"]["windows"]
        rows = {est: {int(w): r for w, r in by_est[est]["windows"].items()} for est in by_est}
        own = {est: per[est]["own_cut"] for est in per}
        # the ratio on the mean square, which is what the rms estimator uses,
        # and section 22's demeaned correction, which is what the std does
        mean_square = [rows["std"][w]["predicted_own_cut"] for w in windows]
        demeaned = [rows["std"][w]["predicted_own_cut_demeaned"] for w in windows]
        lev_in = {est: [rows[est][w]["leverage_into_worst"] for w in windows] for est in per}
        sharpe = {est: per[est]["sleeve_sharpe"] for est in per}
        hrp = {est: per[est]["weight_cut"]["HRP"] for est in per}
        v = {
            "windows": windows,
            "own_cut": own, "ratio_mean_square": mean_square, "ratio_demeaned": demeaned,
            # 1. the original ratio on the rms estimator
            "rms_within_three_points_of_ratio": [abs(a - b) < 0.03 for a, b in zip(own["rms"], mean_square)],
            "std_within_three_points_of_demeaned": [abs(a - b) < 0.03 for a, b in zip(own["std"], demeaned)],
            "vol_multiplier": {est: [rows[est][w]["vol_multiplier"] for w in windows] for est in per},
            "predicted_multiplier": [rows["std"][w]["predicted_multiplier"] for w in windows],
            "predicted_multiplier_demeaned": [rows["std"][w]["predicted_multiplier_demeaned"] for w in windows],
            "predicted_multiplier_exact": {est: [rows[est][w]["predicted_multiplier_exact"] for w in windows]
                                           for est in per if est != "std"},
            # the month going out, against the window's mean square (the rms row)
            "month_dropped": [rows["rms"][w]["month_dropped"] for w in windows],
            "month_dropped_return": [rows["rms"][w]["month_dropped_return"] for w in windows],
            "month_dropped_in_ordinary_months": [rows["rms"][w]["month_dropped_in_ordinary_months"] for w in windows],
            "k_on_own_estimate": {est: [rows[est][w]["worst_in_ordinary_months_own_estimate"] for w in windows]
                                  for est in per},
            # 2. the rms sleeve is smaller
            "leverage_into": lev_in,
            "rms_leverage_over_std": [a / b for a, b in zip(lev_in["rms"], lev_in["std"])],
            "rms_leverage_lower_everywhere": all(a < b for a, b in zip(lev_in["rms"], lev_in["std"])),
            "cap_binds_share": {est: per[est]["cap_binds_share"] for est in per},
            "sleeve_april": {est: per[est]["sleeve_april"] for est in per},
            "sleeve_sharpe": sharpe,
            "rms_sharpe_within_tenth_of_std": [abs(a - b) < 0.10 for a, b in zip(sharpe["rms"], sharpe["std"])],
            # 3. the ewma cuts what the rms window cuts
            "ewma_within_two_points_of_rms": [abs(a - b) < 0.02 for a, b in zip(own["ewma"], own["rms"])],
            # 4. and holds on: below the window at 6 and 12, level at 24+
            "ewma_sharpe_minus_rms": [a - b for a, b in zip(sharpe["ewma"], sharpe["rms"])],
            "ewma_below_rms_at_short_windows": all(sharpe["ewma"][i] < sharpe["rms"][i]
                                                   for i, w in enumerate(windows) if w <= 12),
            "ewma_level_with_rms_at_long_windows": all(abs(sharpe["ewma"][i] - sharpe["rms"][i]) < 0.05
                                                       for i, w in enumerate(windows) if w >= 24),
            "leverage_at_end": {est: [rows[est][w]["sleeve"]["mean_leverage_holdout"] for w in windows]
                                for est in per},
            # 5. the allocator's HRP cut within five points of the std row
            "hrp_cut": hrp,
            "scaled_april_in_allocator_months": {est: [rows[est][w]["scaled_worst_in_ordinary_months"] for w in windows]
                                                 for est in per},
            "hrp_weight_into": {est: [rows[est][w]["schemes"]["HRP"]["weight_into_worst"] for w in windows]
                                for est in per},
            "hrp_within_five_points_of_std": {est: [abs(a - b) < 0.05 for a, b in zip(hrp[est], hrp["std"])]
                                              for est in per if est != "std"},
            "sharpe_gap": {est: per[est]["sharpe_gap"] for est in per},
            "risk_based_behind_equal_weight_everywhere": {
                est: all(g < 0 for n in risk_based for g in per[est]["sharpe_gap"][n]) for est in per},
        }
        out["by_setting"][label] = v
    return out


def print_estimator(sweep: dict, verdicts: dict) -> None:
    print("\nKEEP THE MEAN   section 22's sweep with the sleeve sizing on the sample std, "
          "a root mean square, and an EWMA weighted 1/window on the newest month")
    for label, v in verdicts["by_setting"].items():
        windows = v["windows"]
        print(f"\n   {label}")
        print(f"{'window':>7} {'ratio':>6} {'demeaned':>9} " + " ".join(
            f"{est + ' cut':>9} {est + ' x':>7}" for est in ESTIMATOR_ORDER)
              + "   " + " ".join(f"{est + ' lev in':>12}" for est in ESTIMATOR_ORDER))
        for i, w in enumerate(windows):
            cuts = " ".join(f"{v['own_cut'][est][i]:>8.0%} {v['vol_multiplier'][est][i]:>7.2f}"
                            for est in ESTIMATOR_ORDER)
            levs = " ".join(f"{v['leverage_into'][est][i]:>11.2f}x" for est in ESTIMATOR_ORDER)
            print(f"{w:>5}mo {v['ratio_mean_square'][i]:>6.0%} {v['ratio_demeaned'][i]:>9.0%} {cuts}   {levs}")
        print(f"\n{'window':>7} " + " ".join(f"{est + ' April':>11} {est + ' Sharpe':>12}" for est in ESTIMATOR_ORDER)
              + "   " + " ".join(f"{est + ' HRP cut':>12}" for est in ESTIMATOR_ORDER))
        for i, w in enumerate(windows):
            cells = " ".join(f"{v['sleeve_april'][est][i]:>+11.1%} {v['sleeve_sharpe'][est][i]:>+12.2f}"
                             for est in ESTIMATOR_ORDER)
            hrp = " ".join(f"{v['hrp_cut'][est][i]:>12.0%}" for est in ESTIMATOR_ORDER)
            print(f"{w:>5}mo {cells}   {hrp}")
        print("   the month each window drops when April enters, in ordinary months of its mean square: " + ", ".join(
            f"{w}mo {m} ({k:.1f})" for w, m, k in zip(windows, v["month_dropped"], v["month_dropped_in_ordinary_months"])))
        print("   exact multiplier, rms 1 + (k - k_out)/w and ewma on its own k: rms "
              + "/".join(f"{m:.2f}" for m in v["predicted_multiplier_exact"]["rms"]) + ", ewma "
              + "/".join(f"{m:.2f}" for m in v["predicted_multiplier_exact"]["ewma"])
              + "; April on the ewma's own estimate " + "/".join(f"{k:.0f}" for k in v["k_on_own_estimate"]["ewma"]) + " months")
        print("   scaled April in ordinary months of the allocator's 24-month mean square: " + "; ".join(
            f"{est} " + "/".join(f"{k:.0f}" for k in v["scaled_april_in_allocator_months"][est]) for est in ESTIMATOR_ORDER))
        print("   cap binds in " + "; ".join(
            f"{est} " + "/".join(f"{s:.0%}" for s in v["cap_binds_share"][est]) for est in ESTIMATOR_ORDER)
              + " of panel months")
        print("\n   the predictions:")
        print(f"   1. rms cut within three points of the mean-square ratio: "
              f"{sum(v['rms_within_three_points_of_ratio'])} of {len(windows)} windows "
              f"(std within three of the demeaned one: {sum(v['std_within_three_points_of_demeaned'])})")
        print(f"   2. rms leverage lower at every window: {v['rms_leverage_lower_everywhere']}, "
              "ratio " + "/".join(f"{r:.2f}" for r in v["rms_leverage_over_std"])
              + f"; Sharpe within 0.10 of std at {sum(v['rms_sharpe_within_tenth_of_std'])} of {len(windows)}")
        print(f"   3. ewma cut within two points of rms: {sum(v['ewma_within_two_points_of_rms'])} of {len(windows)}")
        print(f"   4. ewma Sharpe below rms at 6 and 12: {v['ewma_below_rms_at_short_windows']}; "
              f"within 0.05 at 24+: {v['ewma_level_with_rms_at_long_windows']} "
              "(ewma - rms: " + "/".join(f"{d:+.2f}" for d in v["ewma_sharpe_minus_rms"]) + ")")
        print("   5. HRP cut within five points of std: " + ", ".join(
            f"{est} {sum(ok)}/{len(ok)}" for est, ok in v["hrp_within_five_points_of_std"].items())
              + "; risk-based behind 1/N everywhere: " + ", ".join(
            f"{est} {'yes' if ok else 'no'}" for est, ok in v["risk_based_behind_equal_weight_everywhere"].items()))



# ---------- section 24: match the age, and size the momentum sleeve the same way ----------

AGE_ORDER = ("rms", "ewma", "ewma_age")


def age_sweep(volcarry: pd.Series, settings=KEPT_MEAN, windows=SLEEVE_WINDOWS,
              lookback: int = LOOKBACK_MONTHS, holdout_from: str = HOLDOUT_FROM) -> dict:
    """Section 23 closed by saying an EWMA whose lambda is set by the mean
    age instead of the newest month's weight - lambda = 1 - 2/(w + 1), a
    half-life of twelve and a half months at the shipped 36 - "would
    behave like the rms window, not like this". This runs that row beside
    the two kept-mean rows of section 23 (which are re-run here and
    checked against the saved ones), and in a second pass sizes the
    momentum sleeve on the same estimator as the vol sleeve instead of
    leaving it on the sample std, which every section since 11 has done.

    Written before it ran:

    1. The mean-age EWMA is not the window with soft edges either. An
       exponential can match the window's mean age or its weight on the
       newest month, not both, and matching the age puts 2/(w + 1) on the
       month coming in - twice the window's 1/w. So its cut is
       sqrt((w - 1 + 2k) / (w + 1)) on its own k, exact by construction,
       and deeper than the rms window's at every w: with the window's k
       in it, 55 / 48 / 40 / 36 / 13% against 42 / 37 / 26 / 25 / 7 -
       within five points of the sample std's 57 / 43 / 37 / 33 / 16,
       which it reaches by a different road.
    2. Its estimate going into April is the window's. Same mean age, same
       level: leverage into April within 10% of the rms window's at every
       w, and April in ordinary months of its own estimate within three
       of the rms window's k.
    3. Its holdout Sharpe sits between the rms window and the newest-
       weight EWMA at 24 and 36 months - it cuts deeper than that EWMA
       and then re-levers on a 12.5-month half-life instead of carrying
       April for three years - and within 0.10 of the rms window at 6,
       where its half-life is two months and both have forgotten April by
       the summer.
    4. Sizing the momentum sleeve on the rms moves nothing. Its mean is
       under 1% of its mean square (a Sharpe-0.3 sleeve keeps s^2 / 12 of
       its variance there), so its leverage changes by under half a
       percent at every window, the allocator's HRP weight on it by under
       a point, and every book's holdout Sharpe by under 0.02. On the two
       EWMAs it moves more, because what they remember of the sleeve's
       own 2020 differs from the window's, but the sleeve runs de-levered
       at about 0.55x of a 10% target and its leverage into April stays
       within 10% of the std's; the book's Sharpe moves under 0.05.
    5. The allocator's HRP cut on the mean-age row is within five points
       of the rms row's 24 / 31 / 46 / 57 / 45%, because the series it is
       handed into April is the window's series.
    """
    out = {"holdout_from": holdout_from, "lookback": lookback, "settings": {}}
    for label, target, cap in settings:
        out["settings"][label] = {
            "vol_sleeve_only": {est: sleeve_window_sweep(volcarry, windows, lookback, holdout_from,
                                                         cap=cap, target=target, estimator=est)
                                for est in AGE_ORDER},
            "both_sleeves": {est: sleeve_window_sweep(volcarry, windows, lookback, holdout_from,
                                                      cap=cap, target=target, estimator=est,
                                                      xsmom_estimator=est)
                             for est in AGE_ORDER}}
    return out


def age_verdicts(sweep: dict, saved: dict | None = None, risk_based=RISK_BASED) -> dict:
    """The five predictions, scored at each setting. `saved` is section
    23's estimator_sweep, if the file has it, so the re-run rms and ewma
    rows can be checked against the ones already written down."""
    out = {"settings": list(sweep["settings"]), "by_setting": {}}
    for label, arms in sweep["settings"].items():
        solo, both = arms["vol_sleeve_only"], arms["both_sleeves"]
        per = {est: sleeve_window_verdicts(s, risk_based) for est, s in solo.items()}
        per_both = {est: sleeve_window_verdicts(s, risk_based) for est, s in both.items()}
        windows = per["rms"]["windows"]
        rows = {est: {int(w): r for w, r in solo[est]["windows"].items()} for est in solo}
        rows_both = {est: {int(w): r for w, r in both[est]["windows"].items()} for est in both}
        own = {est: per[est]["own_cut"] for est in per}
        sharpe = {est: per[est]["sleeve_sharpe"] for est in per}
        lev_in = {est: [rows[est][w]["leverage_into_worst"] for w in windows] for est in per}
        k_own = {est: [rows[est][w]["worst_in_ordinary_months_own_estimate"] for w in windows] for est in per}
        hrp = {est: per[est]["weight_cut"]["HRP"] for est in per}
        # the window's own cut with the mean-age EWMA's weight on April: what
        # prediction 1 said the row would be, before the estimate moved
        age_cut_on_window_k = [1 - 1 / np.sqrt((w - 1 + 2 * rows["rms"][w]["worst_in_ordinary_months_own_estimate"])
                                               / (w + 1)) for w in windows]
        saved_std = None
        if saved is not None and label in saved.get("settings", {}):
            std_rows = {int(w): r for w, r in saved["settings"][label]["std"]["windows"].items()}
            saved_std = {"own_cut": [std_rows[w]["own_cut"] for w in windows],
                         "sharpe": [std_rows[w]["sleeve"]["sharpe"] for w in windows],
                         "hrp_cut": [std_rows[w]["schemes"]["HRP"]["weight_cut_share"] for w in windows],
                         "xsmom_leverage_into": [std_rows[w]["xsmom"]["leverage_into_worst"]
                                                 if "xsmom" in std_rows[w] else None for w in windows]}
            match = {est: all(abs(rows[est][w]["own_cut"]
                                  - saved["settings"][label][est]["windows"][str(w)]["own_cut"]) < 1e-9
                              and abs(rows[est][w]["sleeve"]["sharpe"]
                                      - saved["settings"][label][est]["windows"][str(w)]["sleeve"]["sharpe"]) < 1e-9
                              for w in windows) for est in ("rms", "ewma")}
        else:
            match = None
        # 4. the momentum sleeve on the same estimator
        xs_lev = {est: {"std": [rows[est][w]["xsmom"]["leverage_into_worst"] for w in windows],
                        "same": [rows_both[est][w]["xsmom"]["leverage_into_worst"] for w in windows]}
                  for est in per}
        xs_ratio = {est: [a / b for a, b in zip(xs_lev[est]["same"], xs_lev[est]["std"])] for est in per}
        xs_hrp = {est: {"std": [rows[est][w]["schemes"]["HRP"]["xsmom_weight_into_worst"] for w in windows],
                        "same": [rows_both[est][w]["schemes"]["HRP"]["xsmom_weight_into_worst"] for w in windows]}
                  for est in per}
        names = list(rows["rms"][windows[0]]["schemes"])
        book_gap = {est: {n: [rows_both[est][w]["schemes"][n]["sharpe"] - rows[est][w]["schemes"][n]["sharpe"]
                              for w in windows] for n in names} for est in per}
        v = {
            "windows": windows,
            "section_23_rows_reproduced": match,
            "own_cut": own, "k_on_own_estimate": k_own,
            "vol_multiplier": {est: [rows[est][w]["vol_multiplier"] for w in windows] for est in per},
            "predicted_multiplier_exact": {est: [rows[est][w]["predicted_multiplier_exact"] for w in windows]
                                           for est in per},
            "newest_month_weight": {"window": [1 / w for w in windows],
                                    "ewma": [1 - ewma_lambda(w, "newest") for w in windows],
                                    "ewma_age": [1 - ewma_lambda(w, "age") for w in windows]},
            "half_life_months": {"ewma": [-np.log(2) / np.log(ewma_lambda(w, "newest")) for w in windows],
                                 "ewma_age": [-np.log(2) / np.log(ewma_lambda(w, "age")) for w in windows]},
            # 1. deeper than the rms window everywhere, near the std's cuts
            "age_cut_on_window_k": age_cut_on_window_k,
            "age_deeper_than_rms_everywhere": all(a > b for a, b in zip(own["ewma_age"], own["rms"])),
            "age_within_five_points_of_std": None if saved_std is None else
                [abs(a - b) < 0.05 for a, b in zip(own["ewma_age"], saved_std["own_cut"])],
            "std_own_cut": None if saved_std is None else saved_std["own_cut"],
            # 2. the window's estimate going in
            "leverage_into": lev_in,
            "age_leverage_over_rms": [a / b for a, b in zip(lev_in["ewma_age"], lev_in["rms"])],
            "age_leverage_within_tenth_of_rms": [abs(a / b - 1) < 0.10 for a, b in zip(lev_in["ewma_age"], lev_in["rms"])],
            "age_k_within_three_of_rms": [abs(a - b) < 3 for a, b in zip(k_own["ewma_age"], k_own["rms"])],
            # 3. the Sharpe between the two at 24 and 36, near the window at 6
            "sleeve_sharpe": sharpe,
            "std_sleeve_sharpe": None if saved_std is None else saved_std["sharpe"],
            "sleeve_april": {est: per[est]["sleeve_april"] for est in per},
            "leverage_holdout_mean": {est: [rows[est][w]["sleeve"]["mean_leverage_holdout"] for w in windows]
                                      for est in per},
            "age_between_rms_and_ewma_at_long_windows": all(
                min(sharpe["rms"][i], sharpe["ewma"][i]) <= sharpe["ewma_age"][i] <= max(sharpe["rms"][i], sharpe["ewma"][i])
                for i, w in enumerate(windows) if w in (24, 36)),
            "age_within_tenth_of_rms_at_six": all(abs(sharpe["ewma_age"][i] - sharpe["rms"][i]) < 0.10
                                                  for i, w in enumerate(windows) if w == 6),
            "age_sharpe_minus_rms": [a - b for a, b in zip(sharpe["ewma_age"], sharpe["rms"])],
            "age_sharpe_minus_ewma": [a - b for a, b in zip(sharpe["ewma_age"], sharpe["ewma"])],
            # 4. the momentum sleeve on the same estimator
            "xsmom_mean_share_of_mean_square": float(rows["rms"][windows[0]]["xsmom"]["mean_share_of_mean_square"]),
            "xsmom_leverage_into": xs_lev,
            "xsmom_leverage_ratio_same_over_std": xs_ratio,
            "xsmom_rms_moves_under_half_a_percent": all(abs(r - 1) < 0.005 for r in xs_ratio["rms"]),
            "xsmom_ewma_within_ten_percent": {est: all(abs(r - 1) < 0.10 for r in xs_ratio[est])
                                              for est in ("ewma", "ewma_age")},
            "xsmom_hrp_weight_into": xs_hrp,
            "xsmom_hrp_weight_moves_under_a_point_on_rms": all(
                abs(a - b) < 0.01 for a, b in zip(xs_hrp["rms"]["same"], xs_hrp["rms"]["std"])),
            "book_sharpe_change": book_gap,
            "book_sharpe_within_two_hundredths_on_rms": all(abs(g) < 0.02 for n in names for g in book_gap["rms"][n]),
            "book_sharpe_within_five_hundredths_on_ewmas": {est: all(abs(g) < 0.05 for n in names for g in book_gap[est][n])
                                                            for est in ("ewma", "ewma_age")},
            "xsmom_holdout_sharpe": {est: {"std": [rows[est][w]["xsmom"]["holdout_sharpe"] for w in windows],
                                           "same": [rows_both[est][w]["xsmom"]["holdout_sharpe"] for w in windows]}
                                     for est in per},
            # 5. the allocator's HRP cut on the mean-age row
            "hrp_cut": hrp,
            "hrp_cut_both": {est: per_both[est]["weight_cut"]["HRP"] for est in per_both},
            "age_hrp_within_five_points_of_rms": [abs(a - b) < 0.05 for a, b in zip(hrp["ewma_age"], hrp["rms"])],
            "scaled_april_in_allocator_months": {est: [rows[est][w]["scaled_worst_in_ordinary_months"] for w in windows]
                                                 for est in per},
            "hrp_weight_into": {est: [rows[est][w]["schemes"]["HRP"]["weight_into_worst"] for w in windows]
                                for est in per},
            "sharpe_gap": {est: per[est]["sharpe_gap"] for est in per},
            "risk_based_behind_equal_weight_everywhere": {
                est: all(g < 0 for n in risk_based for g in per_both[est]["sharpe_gap"][n]) for est in per_both},
        }
        out["by_setting"][label] = v
    return out


def print_age(sweep: dict, verdicts: dict) -> None:
    print("\nMATCH THE AGE   section 23's kept-mean rows beside an EWMA whose lambda is set by the "
          "mean age, 1 - 2/(w + 1), and then the momentum sleeve sized on the same estimator")
    for label, v in verdicts["by_setting"].items():
        windows = v["windows"]
        print(f"\n   {label}")
        if v["section_23_rows_reproduced"] is not None:
            print("   section 23's rms and ewma rows reproduced: " + ", ".join(
                f"{est} {'yes' if ok else 'NO'}" for est, ok in v["section_23_rows_reproduced"].items()))
        print(f"{'window':>7} {'w(new) win':>10} {'ewma':>6} {'age':>6} {'t1/2 ewma':>10} {'age':>6}   "
              + " ".join(f"{est + ' cut':>9} {'x':>5} {'k':>5}" for est in AGE_ORDER) + f" {'std cut':>8}")
        for i, w in enumerate(windows):
            cells = " ".join(f"{v['own_cut'][est][i]:>8.0%} {v['vol_multiplier'][est][i]:>5.2f} "
                             f"{v['k_on_own_estimate'][est][i]:>5.0f}" for est in AGE_ORDER)
            std = "" if v["std_own_cut"] is None else f"{v['std_own_cut'][i]:>8.0%}"
            print(f"{w:>5}mo {v['newest_month_weight']['window'][i]:>10.3f} {v['newest_month_weight']['ewma'][i]:>6.3f} "
                  f"{v['newest_month_weight']['ewma_age'][i]:>6.3f} {v['half_life_months']['ewma'][i]:>10.1f} "
                  f"{v['half_life_months']['ewma_age'][i]:>6.1f}   {cells} {std}")
        print(f"\n{'window':>7} " + " ".join(f"{est + ' in':>9} {est + ' Apr':>10} {est + ' Sh':>9}" for est in AGE_ORDER)
              + f" {'std Sh':>7}   " + " ".join(f"{est + ' HRP':>9}" for est in AGE_ORDER))
        for i, w in enumerate(windows):
            cells = " ".join(f"{v['leverage_into'][est][i]:>8.2f}x {v['sleeve_april'][est][i]:>+10.1%} "
                             f"{v['sleeve_sharpe'][est][i]:>+9.2f}" for est in AGE_ORDER)
            std = "" if v["std_sleeve_sharpe"] is None else f"{v['std_sleeve_sharpe'][i]:>+7.2f}"
            hrp = " ".join(f"{v['hrp_cut'][est][i]:>9.0%}" for est in AGE_ORDER)
            print(f"{w:>5}mo {cells} {std}   {hrp}")
        print("   the mean-age cut the window's own k would give: "
              + "/".join(f"{c:.0%}" for c in v["age_cut_on_window_k"]))
        print("   mean holdout leverage: " + "; ".join(
            f"{est} " + "/".join(f"{x:.1f}" for x in v["leverage_holdout_mean"][est]) for est in AGE_ORDER))
        print(f"\n   the momentum sleeve on the same estimator (its mean is "
              f"{v['xsmom_mean_share_of_mean_square']:.2%} of its mean square):")
        print(f"{'window':>7} " + " ".join(f"{est + ' lev':>10} {'same':>6} {'HRP w':>6} {'same':>6}" for est in AGE_ORDER))
        for i, w in enumerate(windows):
            cells = " ".join(f"{v['xsmom_leverage_into'][est]['std'][i]:>9.3f}x {v['xsmom_leverage_into'][est]['same'][i]:>5.3f}x "
                             f"{v['xsmom_hrp_weight_into'][est]['std'][i]:>6.2f} {v['xsmom_hrp_weight_into'][est]['same'][i]:>6.2f}"
                             for est in AGE_ORDER)
            print(f"{w:>5}mo {cells}")
        print("   largest book Sharpe change from re-sizing momentum: " + "; ".join(
            f"{est} {max(abs(g) for n in v['book_sharpe_change'][est] for g in v['book_sharpe_change'][est][n]):.3f}"
            for est in AGE_ORDER))
        print("\n   the predictions:")
        print(f"   1. age cut deeper than rms everywhere: {v['age_deeper_than_rms_everywhere']}; "
              + ("" if v["age_within_five_points_of_std"] is None else
                 f"within five points of std at {sum(v['age_within_five_points_of_std'])} of {len(windows)}"))
        print(f"   2. age leverage within 10% of rms at {sum(v['age_leverage_within_tenth_of_rms'])} of {len(windows)} "
              "(ratio " + "/".join(f"{r:.2f}" for r in v["age_leverage_over_rms"]) + "); "
              f"k within three at {sum(v['age_k_within_three_of_rms'])}")
        print(f"   3. age Sharpe between rms and ewma at 24 and 36: {v['age_between_rms_and_ewma_at_long_windows']}; "
              f"within 0.10 of rms at 6: {v['age_within_tenth_of_rms_at_six']} "
              "(age - rms " + "/".join(f"{d:+.2f}" for d in v["age_sharpe_minus_rms"])
              + ", age - ewma " + "/".join(f"{d:+.2f}" for d in v["age_sharpe_minus_ewma"]) + ")")
        print(f"   4. momentum on rms moves leverage under 0.5%: {v['xsmom_rms_moves_under_half_a_percent']}, "
              f"HRP weight under a point: {v['xsmom_hrp_weight_moves_under_a_point_on_rms']}, "
              f"book Sharpe under 0.02: {v['book_sharpe_within_two_hundredths_on_rms']}; on the EWMAs leverage within 10%: "
              + ", ".join(f"{e} {ok}" for e, ok in v["xsmom_ewma_within_ten_percent"].items())
              + ", book Sharpe under 0.05: " + ", ".join(f"{e} {ok}" for e, ok in v["book_sharpe_within_five_hundredths_on_ewmas"].items()))
        print(f"   5. age HRP cut within five points of rms at {sum(v['age_hrp_within_five_points_of_rms'])} of {len(windows)}; "
              "risk-based behind 1/N everywhere with both sleeves re-sized: " + ", ".join(
            f"{est} {'yes' if ok else 'no'}" for est, ok in v["risk_based_behind_equal_weight_everywhere"].items()))


# ---------- section 25: set the decay by the weight on a chosen month, and run the other years ----------

MONTH_LAG = 60                    # March 2020, counted back from the close of March 2025 - the April 2025 estimate
MONTH_WEIGHTS = (0.0005, 0.001, 0.003, 0.004)   # the weight on that month, beside the three the file already names
MONTH_WINDOW = VOL_WINDOW_MONTHS  # seeds the recursion only; the decay ignores it
STRESS_ORDER = ("std", "rms", "ewma", "ewma_age")
# the years the sleeve has that are not 2025: 2020 holds its worst month,
# 2022 is the year it made nothing, and the holdout is the check
STRESS_SPANS = (("2020", "2020-01-01", "2020-12-31"), ("2022", "2022-01-01", "2022-12-31"),
                ("2025 holdout", None, None))   # None: from HOLDOUT_FROM, to the end


def month_weights(lag: int = MONTH_LAG, window: int = MONTH_WINDOW, weights=MONTH_WEIGHTS) -> list[dict]:
    """The rows of the month sweep: the weights asked for, the two weights
    sections 23 and 24 put on the month without naming it, the ceiling,
    and the second decay that reaches section 24's weight from the flat
    side - each with the decay it solves to."""
    ceiling, _ = ewma_weight_ceiling(lag)
    named = [(ewma_month_weight(ewma_lambda(window, "newest"), lag), "newest at %d" % window, "steep"),
             (ewma_month_weight(ewma_lambda(window, "age"), lag), "mean-age at %d" % window, "steep"),
             (ceiling, "ceiling", "steep")]
    rows = [(w, f"{w:.2%}", "steep") for w in weights] + named
    rows.append((named[1][0], "mean-age at %d, flat" % window, "flat"))
    out = []
    for weight, label, branch in sorted(rows, key=lambda r: (r[2] == "flat", r[0])):
        lam = ewma_lambda(window, "month", lag=lag, weight=weight, branch=branch)
        out.append({"label": label, "weight": float(weight), "branch": branch, "lam": float(lam),
                    "newest_weight": float(1 - lam), "half_life_months": float(-np.log(2) / np.log(lam))})
    return out


def month_sweep(volcarry: pd.Series, lag: int = MONTH_LAG, window: int = MONTH_WINDOW,
                weights=MONTH_WEIGHTS, setting=KEPT_MEAN[0], lookback: int = LOOKBACK_MONTHS,
                holdout_from: str = HOLDOUT_FROM) -> dict:
    """Section 24 closed on the third thing an exponential could be set by:
    the weight it puts on a chosen month. This names the month - March
    2020, sixty months back from the estimate that went into April 2025 -
    and runs the sleeve at a sweep of weights on it, at the 10% / 10x
    setting of sections 23 and 24, with the allocator behind it. The
    decay is solved from the weight, so the sweep is a sweep of lambda
    with an honest label, and what the label adds is a ceiling and a
    second root.

    Written before it ran:

    1. No exponential puts more than lag^lag / (lag + 1)^(lag + 1) on the
       month `lag` back - 0.61% at 60, at lambda = 60/61 - a third of the
       1/60 a 60-month window gives its oldest month. That lambda is
       section 23's 60-month EWMA's 59/60 to the third decimal, so the
       ceiling row is that row: leverage into April within 0.1x, cut
       within two points, holdout Sharpe within 0.05. And every weight
       under the ceiling has a second decay on the flat side: for the
       mean-age EWMA's 0.19% it is above 0.997, a half-life over twenty
       years, so the weight on a chosen month does not pin an estimator.
    2. On the steep side the weight is lambda with a different name, so
       the rows move one way along it: leverage into April falls with the
       weight, the sleeve's own cut falls, and its holdout Sharpe rises,
       at every step of the sweep. The two weights sections 23 and 24 set
       by accident, 0.51% and 0.19%, give back their 36-month rows to the
       digit, and 0.05% lands within 0.3x, five points and 0.10 of
       section 24's mean-age row at 24 months, whose lambda it is to the
       third decimal.
    """
    rows = month_weights(lag, window, weights)
    label, target, cap = setting
    out = {"holdout_from": holdout_from, "lookback": lookback, "lag": lag, "window": window,
           "setting": label, "target": target, "cap": cap,
           "ceiling": dict(zip(("weight", "lam"), ewma_weight_ceiling(lag))), "rows": []}
    for r in rows:
        sweep = sleeve_window_sweep(volcarry, (window,), lookback, holdout_from, cap=cap, target=target,
                                    estimator="ewma_month",
                                    estimator_kwargs={"lag": lag, "weight": r["weight"], "branch": r["branch"]})
        out["rows"].append({**r, "row": sweep["windows"][str(window)]})
    return out


def stress_sweep(volcarry: pd.Series, spans=STRESS_SPANS, windows=SLEEVE_WINDOWS,
                 estimators=STRESS_ORDER, cap: float = KEPT_MEAN[0][2],
                 target: float = KEPT_MEAN[0][1]) -> dict:
    """The four estimators of sections 23 and 24 through the sleeve's other
    years, read the way those sections read April 2025: the worst month of
    the span, the leverage into it, the cut after it, and the Sharpe over
    the span. The sleeve alone - the pairs book starts in 2021 and the
    allocator's 24-month window closes in 2023, so no book existed in 2020
    or 2022 to cut anything. The holdout span is the check: its numbers
    are sections 23 and 24's sleeve rows, and are tested against them.

    Written before it ran:

    3. 2020 is the sleeve's other V - one month and nine up months after
       it - so it keeps the 2025 ranking at 24 and 36: the newest-weight
       EWMA has the highest 2020 Sharpe of the three kept-mean rows and
       the mean-age the lowest. The mean-age cuts deepest after March at
       every window and the newest-weight least, and at 36 the
       newest-weight goes into March lowest, because it still has 2015
       and 2011.
    4. 2022 is not a stress year for this sleeve. Its worst month, June at
       -0.48%, is under one ordinary month of every estimator's estimate
       going in (k < 1 at all five windows on all four), so the cut after
       it is under three points everywhere. What separates the rows in
       2022 is what they remember of March 2020: the 36-month window
       carries it at a full 1/36 all year and runs the lowest mean
       leverage of the three kept-mean rows at that window, both EWMAs
       above it by more than 10%, and within 10% of each other.
    5. A flat year is a flat year at any leverage. The raw 2022 is +1.5%
       over twelve months at a 0.4% monthly std, a Sharpe near 1.1, half
       the sleeve's history; at 24, 36 and 60 every estimator's 2022
       Sharpe is within 0.3 of it. At 12 months the sample std's leverage
       is within 30% of flat across the year (max over min under 1.3)
       while the rms sleeve's more than doubles, because 2021's twelve
       similar wins had a mean the std never saw and a dispersion like
       2022's - so the std's 2022 Sharpe at 12 is within 0.1 of the raw.
    """
    out = {"cap": cap, "target": target, "spans": {}}
    full = volcarry.copy()
    full.index = full.index.to_period("M").to_timestamp("M")
    for label, start, end in spans:
        start = HOLDOUT_FROM if start is None else start
        span = {"from": start, "to": end, "raw": None, "windows": {}}
        for window in windows:
            span["windows"][str(window)] = {}
            for est in estimators:
                own = frames(volcarry, target=target, volcarry_window=window, estimator=est)["volcarry"]
                leverage = own["leverage"].clip(upper=cap)
                scaled = (own["raw"] * leverage).loc[start:end]
                raw = own["raw"].loc[start:end]
                if span["raw"] is None:
                    span["raw"] = {**performance(raw), "months": int(len(raw)),
                                   "first": f"{raw.index[0]:%Y-%m}", "last": f"{raw.index[-1]:%Y-%m}"}
                worst = raw.idxmin()
                after = raw.index[raw.index > worst]
                # the month the window drops is `window` back on the sleeve's
                # whole tape, which reaches further back than the sized frame
                history = full.loc[:worst].iloc[:-1]
                var_in = own.loc[worst, "vol"] ** 2 / MONTHS_PER_YEAR
                k_own = float(raw.loc[worst] ** 2 / var_in)
                k_out = float(history.iloc[-window] ** 2 / var_in)
                lev_in = float(leverage.loc[worst])
                lev_after = float(leverage.loc[after[0]]) if len(after) else None
                lev_span = leverage.loc[start:end]
                span["windows"][str(window)][est] = {
                    "worst_month_name": f"{worst:%Y-%m}", "raw_worst_month_return": float(raw.loc[worst]),
                    "worst_in_ordinary_months_own_estimate": k_own,
                    "month_dropped": f"{history.index[-window]:%Y-%m}",
                    "month_dropped_in_ordinary_months": k_out,
                    "predicted_multiplier_exact": exact_multiplier(est, window, k_own, k_out),
                    "vol_multiplier": float(own.loc[after[0], "vol"] / own.loc[worst, "vol"]) if len(after) else None,
                    "vol_into_worst": float(own.loc[worst, "vol"]),
                    "leverage_into_worst": lev_in, "leverage_after_worst": lev_after,
                    "uncapped_leverage_into_worst": float(own.loc[worst, "leverage"]),
                    "cap_binds_share": float((own.loc[start:end, "leverage"] > cap).mean()),
                    "own_cut": None if lev_after is None else float(1 - lev_after / lev_in),
                    "worst_month_return": float(scaled.loc[worst]),
                    "return_after_worst": float((1 + scaled.loc[after]).prod() - 1),
                    "raw_return_after_worst": float((1 + raw.loc[after]).prod() - 1),
                    "mean_leverage": float(lev_span.mean()),
                    "leverage_first": float(lev_span.iloc[0]), "leverage_last": float(lev_span.iloc[-1]),
                    "leverage_range": float(lev_span.max() / lev_span.min()),
                    **performance(scaled)}
        out["spans"][label] = span
    return out


def month_verdicts(month: dict, stress: dict, saved: dict | None = None) -> dict:
    """The five predictions. `saved` is the results file, if it has
    sections 23 and 24, so the rows that should be theirs can be checked
    against the ones written down."""
    window, label = month["window"], month["setting"]
    rows = [r for r in month["rows"] if r["branch"] == "steep"]
    flat = [r for r in month["rows"] if r["branch"] == "flat"]
    by_label = {r["label"]: r for r in month["rows"]}
    lev = [r["row"]["leverage_into_worst"] for r in rows]
    cut = [r["row"]["own_cut"] for r in rows]
    sharpe = [r["row"]["sleeve"]["sharpe"] for r in rows]
    hrp = [r["row"]["schemes"]["HRP"]["weight_cut_share"] for r in rows]

    def saved_row(section: str, est: str, w: int) -> dict | None:
        if saved is None or section not in saved or label not in saved[section].get("settings", {}):
            return None
        arms = saved[section]["settings"][label]
        arms = arms["vol_sleeve_only"] if "vol_sleeve_only" in arms else arms
        return arms.get(est, {}).get("windows", {}).get(str(w))

    def close(a, b, tol: float = 1e-9) -> bool:
        # a worst month with no month after it has no cut and no multiplier
        return (a is None and b is None) or (a is not None and b is not None and abs(a - b) < tol)

    def same(a: dict | None, b: dict | None) -> bool | None:
        if a is None or b is None:
            return None
        return bool(all(close(a[k], b[k]) for k in ("own_cut", "leverage_into_worst", "vol_multiplier"))
                    and close(a["sleeve"]["sharpe"], b["sleeve"]["sharpe"]))

    def near(a: dict | None, b: dict | None) -> dict | None:
        if a is None or b is None:
            return None
        return {"leverage_into_within_tenth": bool(abs(a["leverage_into_worst"] - b["leverage_into_worst"]) < 0.1),
                "own_cut_within_two_points": close(a["own_cut"], b["own_cut"], 0.02),
                "sharpe_within_five_hundredths": bool(abs(a["sleeve"]["sharpe"] - b["sleeve"]["sharpe"]) < 0.05)}

    ceiling_vs_60 = near(by_label["ceiling"]["row"], saved_row("estimator_sweep", "ewma", 60))
    lowest = near(rows[0]["row"], saved_row("age_sweep", "ewma_age", 24))
    if lowest is not None:
        age_24 = saved_row("age_sweep", "ewma_age", 24)
        lowest = {"leverage_into_within_0.3": bool(abs(rows[0]["row"]["leverage_into_worst"]
                                                       - age_24["leverage_into_worst"]) < 0.3),
                  "own_cut_within_five_points": close(rows[0]["row"]["own_cut"], age_24["own_cut"], 0.05),
                  "sharpe_within_tenth": bool(abs(rows[0]["row"]["sleeve"]["sharpe"]
                                                  - age_24["sleeve"]["sharpe"]) < 0.10)}
    # the stress spans
    spans = stress["spans"]
    windows = sorted(int(w) for w in next(iter(spans.values()))["windows"])
    ests = list(spans[next(iter(spans))]["windows"][str(windows[0])])
    kept = [e for e in ests if e != "std"]

    def cell(span, w, est, key):
        return spans[span]["windows"][str(w)][est][key]

    reproduced = None
    if "2025 holdout" in spans and saved is not None:
        reproduced = {}
        for est in ests:
            section = "age_sweep" if est == "ewma_age" else "estimator_sweep"
            checks = []
            for w in windows:
                s = saved_row(section, est, w)
                mine = spans["2025 holdout"]["windows"][str(w)][est]
                checks.append(None if s is None else all(
                    close(mine[k], s[k]) for k in ("own_cut", "leverage_into_worst", "vol_multiplier"))
                    and close(mine["sharpe"], s["sleeve"]["sharpe"]))
            reproduced[est] = None if any(c is None for c in checks) else all(checks)
    v = {"window": window, "setting": label, "windows": windows, "estimators": ests,
         "labels": [r["label"] for r in rows], "weights": [r["weight"] for r in rows],
         "lam": [r["lam"] for r in rows], "half_life_months": [r["half_life_months"] for r in rows],
         "leverage_into": lev, "own_cut": cut, "sleeve_sharpe": sharpe, "hrp_cut": hrp,
         "sleeve_april": [r["row"]["sleeve"]["worst_month_return"] for r in rows],
         "predicted_multiplier_exact": [r["row"]["predicted_multiplier_exact"] for r in rows],
         "vol_multiplier": [r["row"]["vol_multiplier"] for r in rows],
         "k_on_own_estimate": [r["row"]["worst_in_ordinary_months_own_estimate"] for r in rows],
         "sections_23_24_rows_reproduced": reproduced,
         # 1. the ceiling and the second root
         "ceiling": month["ceiling"],
         "ceiling_is_section_23s_60_month_ewma": ceiling_vs_60,
         "flat_rows": [{"label": r["label"], "lam": r["lam"], "half_life_months": r["half_life_months"],
                        "newest_weight": r["newest_weight"],
                        "leverage_into": r["row"]["leverage_into_worst"], "own_cut": r["row"]["own_cut"],
                        "sleeve_sharpe": r["row"]["sleeve"]["sharpe"],
                        "mean_leverage_holdout": r["row"]["sleeve"]["mean_leverage_holdout"],
                        "cap_binds_share": r["row"]["cap_binds_share"]} for r in flat],
         "flat_root_half_life_over_twenty_years": all(r["half_life_months"] > 240 for r in flat),
         # 2. one way along the weight, and the accidental rows given back
         "leverage_falls_with_weight": all(b < a for a, b in zip(lev, lev[1:])),
         "cut_falls_with_weight": all(b < a for a, b in zip(cut, cut[1:])),
         "sharpe_rises_with_weight": all(b > a for a, b in zip(sharpe, sharpe[1:])),
         "newest_row_is_section_23s": same(by_label[f"newest at {window}"]["row"],
                                           saved_row("estimator_sweep", "ewma", window)),
         "age_row_is_section_24s": same(by_label[f"mean-age at {window}"]["row"],
                                        saved_row("age_sweep", "ewma_age", window)),
         "lowest_weight_near_mean_age_at_24": lowest,
         # 3. 2020 keeps the ranking
         "stress": {span: {key: {est: [cell(span, w, est, key) for w in windows] for est in ests}
                          for key in ("leverage_into_worst", "own_cut", "sharpe", "worst_month_return",
                                      "return_after_worst", "mean_leverage", "leverage_range",
                                      "worst_in_ordinary_months_own_estimate", "vol_multiplier",
                                      "predicted_multiplier_exact", "cap_binds_share")}
                    for span in spans},
         "raw": {span: spans[span]["raw"] for span in spans},
         "worst_month": {span: cell(span, windows[0], ests[0], "worst_month_name") for span in spans}}
    if "2020" in spans:
        v.update({
            "ewma_best_and_age_worst_in_2020_at_long_windows": all(
                cell("2020", w, "ewma", "sharpe") > max(cell("2020", w, e, "sharpe") for e in kept if e != "ewma")
                and cell("2020", w, "ewma_age", "sharpe") < min(cell("2020", w, e, "sharpe") for e in kept if e != "ewma_age")
                for w in windows if w in (24, 36)),
            "age_cuts_deepest_in_2020_everywhere": all(
                cell("2020", w, "ewma_age", "own_cut") > max(cell("2020", w, e, "own_cut") for e in kept if e != "ewma_age")
                for w in windows),
            "ewma_cuts_least_in_2020_everywhere": all(
                cell("2020", w, "ewma", "own_cut") < min(cell("2020", w, e, "own_cut") for e in kept if e != "ewma")
                for w in windows),
            "ewma_lowest_into_march_2020_at_36": (cell("2020", 36, "ewma", "leverage_into_worst")
                                                  < min(cell("2020", 36, e, "leverage_into_worst") for e in kept if e != "ewma"))
            if 36 in windows else None})
    if "2022" in spans:
        raw22 = spans["2022"]["raw"]["sharpe"]
        v.update({
            "no_stress_month_in_2022": all(cell("2022", w, e, "worst_in_ordinary_months_own_estimate") < 1
                                           for w in windows for e in ests),
            "cut_under_three_points_in_2022": all(abs(cell("2022", w, e, "own_cut")) < 0.03
                                                  for w in windows for e in ests),
            "window_lowest_in_2022_at_36": (cell("2022", 36, "rms", "mean_leverage")
                                            < min(cell("2022", 36, e, "mean_leverage") for e in ("ewma", "ewma_age")))
            if 36 in windows else None,
            "ewmas_over_window_in_2022_at_36": {e: cell("2022", 36, e, "mean_leverage") / cell("2022", 36, "rms", "mean_leverage")
                                                for e in ("ewma", "ewma_age")} if 36 in windows else None,
            "ewmas_within_tenth_in_2022_at_36": abs(cell("2022", 36, "ewma", "mean_leverage")
                                                    / cell("2022", 36, "ewma_age", "mean_leverage") - 1) < 0.10
            if 36 in windows else None,
            "raw_2022_sharpe": raw22,
            "sharpe_within_0.3_of_raw_in_2022_at_long_windows": all(
                abs(cell("2022", w, e, "sharpe") - raw22) < 0.3 for w in windows if w >= 24 for e in ests),
            "std_leverage_flat_in_2022_at_12": cell("2022", 12, "std", "leverage_range") < 1.3 if 12 in windows else None,
            "rms_leverage_doubles_in_2022_at_12": cell("2022", 12, "rms", "leverage_range") > 2 if 12 in windows else None,
            "std_sharpe_within_tenth_of_raw_in_2022_at_12": abs(cell("2022", 12, "std", "sharpe") - raw22) < 0.1
            if 12 in windows else None})
    return v


def print_month(month: dict, stress: dict, v: dict) -> None:
    print(f"\nSET THE DECAY BY ONE MONTH   lambda solved from the weight on the month {month['lag']} back "
          f"(March 2020 in the April 2025 estimate), {month['setting']}, allocator at {month['lookback']} months")
    print(f"   ceiling: {v['ceiling']['weight']:.3%} at lambda {v['ceiling']['lam']:.4f}; "
          f"the 60-month window gives its oldest month {1 / 60:.3%}")
    if v["sections_23_24_rows_reproduced"] is not None:
        print("   sections 23-24's sleeve rows reproduced on the holdout span: " + ", ".join(
            f"{e} {'yes' if ok else 'NO'}" for e, ok in v["sections_23_24_rows_reproduced"].items()))
    print(f"\n{'row':>18} {'weight':>7} {'lambda':>7} {'t1/2':>6} {'in':>6} {'April':>7} {'cut':>5} {'x':>5} {'k':>4} "
          f"{'Sharpe':>7} {'HRP cut':>8}")
    for i, lab in enumerate(v["labels"]):
        print(f"{lab:>18} {v['weights'][i]:>7.3%} {v['lam'][i]:>7.4f} {v['half_life_months'][i]:>6.1f} "
              f"{v['leverage_into'][i]:>5.1f}x {v['sleeve_april'][i]:>+7.1%} {v['own_cut'][i]:>5.0%} "
              f"{v['vol_multiplier'][i]:>5.2f} {v['k_on_own_estimate'][i]:>4.0f} {v['sleeve_sharpe'][i]:>+7.2f} "
              f"{v['hrp_cut'][i]:>8.0%}")
    for r in v["flat_rows"]:
        print(f"{r['label']:>18} {'':>7} {r['lam']:>7.4f} {r['half_life_months']:>6.0f} {r['leverage_into']:>5.1f}x "
              f"{'':>7} {r['own_cut']:>5.0%} {'':>5} {'':>4} {r['sleeve_sharpe']:>+7.2f}   "
              f"newest month at {r['newest_weight']:.2%}, cap binds {r['cap_binds_share']:.0%} of months")
    for span, st in v["stress"].items():
        raw = v["raw"][span]
        print(f"\n   {span}: {raw['first']} to {raw['last']}, raw Sharpe {raw['sharpe']:+.2f}, "
              f"worst {v['worst_month'][span]} at {raw['worst_month']:+.2%}")
        print(f"{'window':>7} " + " ".join(f"{e + ' in':>8} {'cut':>5} {'k':>4} {'Sh':>6} {'mean':>5} {'rng':>4}"
                                           for e in v["estimators"]))
        for i, w in enumerate(v["windows"]):
            print(f"{w:>5}mo " + " ".join(
                f"{st['leverage_into_worst'][e][i]:>7.1f}x {st['own_cut'][e][i]:>5.0%} "
                f"{st['worst_in_ordinary_months_own_estimate'][e][i]:>4.0f} {st['sharpe'][e][i]:>+6.2f} "
                f"{st['mean_leverage'][e][i]:>5.1f} {st['leverage_range'][e][i]:>4.2f}" for e in v["estimators"]))
    print("\n   the predictions:")
    print(f"   1. ceiling row is section 23's 60-month EWMA: {v['ceiling_is_section_23s_60_month_ewma']}; "
          f"flat root's half-life over twenty years: {v['flat_root_half_life_over_twenty_years']}")
    print(f"   2. leverage falls with the weight: {v['leverage_falls_with_weight']}, cut falls: {v['cut_falls_with_weight']}, "
          f"Sharpe rises: {v['sharpe_rises_with_weight']}; section 23's row given back: {v['newest_row_is_section_23s']}, "
          f"section 24's: {v['age_row_is_section_24s']}; lowest weight near mean-age at 24: {v['lowest_weight_near_mean_age_at_24']}")
    if "2020" in v["stress"]:
        print(f"   3. 2020 keeps the ranking at 24 and 36: {v['ewma_best_and_age_worst_in_2020_at_long_windows']}; "
              f"mean-age cuts deepest everywhere: {v['age_cuts_deepest_in_2020_everywhere']}, newest least: "
              f"{v['ewma_cuts_least_in_2020_everywhere']}, newest lowest into March at 36: {v['ewma_lowest_into_march_2020_at_36']}")
    if "2022" in v["stress"]:
        print(f"   4. no stress month in 2022: {v['no_stress_month_in_2022']}, cut under three points: "
              f"{v['cut_under_three_points_in_2022']}; window lowest at 36: {v['window_lowest_in_2022_at_36']}, EWMAs over it "
              + ", ".join(f"{e} {r:.2f}" for e, r in (v["ewmas_over_window_in_2022_at_36"] or {}).items())
              + f", within a tenth of each other: {v['ewmas_within_tenth_in_2022_at_36']}")
        print(f"   5. raw 2022 Sharpe {v['raw_2022_sharpe']:+.2f}; every row within 0.3 at 24+: "
              f"{v['sharpe_within_0.3_of_raw_in_2022_at_long_windows']}; at 12 the std flat: {v['std_leverage_flat_in_2022_at_12']}, "
              f"the rms doubles: {v['rms_leverage_doubles_in_2022_at_12']}, std within 0.1 of raw: "
              f"{v['std_sharpe_within_tenth_of_raw_in_2022_at_12']}")


# ---------- section 26: three losses in a row, and a level set on the first 36 months ----------

# September, October and November 2008: -1.98%, -1.18%, -1.51%, the only
# stretch on the tape where the month after a loss was another loss. The
# tape starts in January 2007, so a 24-month window's first estimate is for
# January 2009 and only the 6- and 12-month frames were there to see it.
LOSS_RUN_SPAN = ("2008", "2008-01-01", "2008-12-31")
LOSS_RUN = ("2008-09", "2008-10", "2008-11")
LOSS_RUN_WINDOWS = (6, 12)
LOSS_RUN_ORDER = STRESS_ORDER + ("month_steep", "month_flat")
# the months the level may see: the flat root's own seed, and the shipped
# window, so the level is what the flat root's recursion started from
LEVEL_SEED_MONTHS = VOL_WINDOW_MONTHS


def loss_run_estimators(order=LOSS_RUN_ORDER, lag: int = MONTH_LAG, window: int = MONTH_WINDOW) -> dict:
    """The rows of section 26's run: section 25's four estimators, and the
    two decays that put the mean-age EWMA's weight on the month `lag`
    back - the steep root, which is the mean-age EWMA at `window`, and the
    flat root, which is the 315-month half-life. The month-matched decay
    does not depend on the frame's window, which only seeds it, so in 2008
    the steep root is a 12.5-month half-life seeded on six or twelve
    months and not section 24's 6- or 12-month mean-age row."""
    weight = ewma_month_weight(ewma_lambda(window, "age"), lag)
    rows = {"std": ("std", {}), "rms": ("rms", {}), "ewma": ("ewma", {}), "ewma_age": ("ewma_age", {}),
            "month_steep": ("ewma_month", {"lag": lag, "weight": float(weight), "branch": "steep"}),
            "month_flat": ("ewma_month", {"lag": lag, "weight": float(weight), "branch": "flat"})}
    return {name: rows[name] for name in order}


def loss_run_sweep(volcarry: pd.Series, span=LOSS_RUN_SPAN, run=LOSS_RUN, windows=LOSS_RUN_WINDOWS,
                   estimators: dict | None = None, cap: float = KEPT_MEAN[0][2],
                   target: float = KEPT_MEAN[0][1]) -> dict:
    """Section 25 ran the four estimators through 2020 and 2022 and found
    that in both V years no sized sleeve at any window beat the unsized
    one, because the month after the loss was the recovery and the cut is
    a reaction to a month that is over. It closed by naming the stretch
    the cut is built for and had not run: September to November 2008,
    three losses in a row, which only the 6- and 12-month frames reach.
    This runs them, with the four estimators and the two roots of section
    25's month-matched decay, and reads the run month by month: the
    leverage into each loss, the cut after it, what the cuts saved over
    the run against holding September's leverage, and what they gave back
    in December 2008 - +3.65%, the biggest month on the tape - which is
    the month after the run. The sleeve alone, as in section 25: nothing
    else existed in 2008.

    Written before it ran:

    1. The cuts compound. Every estimator but the flat root cuts after
       each of the three losses at both windows, and the leverage it takes
       into December is under 60% of what it took into September.
    2. The mean-age EWMA cuts deepest after September at both windows,
       saves the most over the three losses against holding September's
       leverage, and gives back the most in December - and the net of the
       two is negative for every estimator at both windows, because
       December alone is bigger than the three losses together (+3.65%
       against -4.6%) and the sleeve that cut deepest had the least on
       when it came.
    3. So no estimator beats the unsized sleeve's 2008 Sharpe at either
       window: three years, three V's, no exception. The case the cut is
       built for ends in the same month the other two do, one month
       later.
    4. The flat root is a constant through 2008 at either seed: its
       leverage moves by under 3% across the year (max over min under
       1.03) and its 2008 Sharpe is within 0.02 of the raw.
    """
    estimators = loss_run_estimators() if estimators is None else estimators
    label, start, end = span
    full = volcarry.copy()
    full.index = full.index.to_period("M").to_timestamp("M")
    run_idx = [pd.Period(m, "M").to_timestamp("M") for m in run]
    for a, b in zip(run_idx, run_idx[1:]):
        if (b.to_period("M") - a.to_period("M")).n != 1:
            raise ValueError(f"the run is consecutive months, and {a:%Y-%m} to {b:%Y-%m} is not")
    if not all(full.loc[m] < 0 for m in run_idx):
        raise ValueError("every month of the run is a loss on the raw tape")
    after = full.index[full.index > run_idx[-1]][0]
    months = run_idx + [after]
    raw_span = full.loc[start:end]
    out = {"span": label, "from": start, "to": end, "run": list(run), "after": f"{after:%Y-%m}",
           "cap": cap, "target": target, "windows": {},
           "raw": {**performance(raw_span), "max_drawdown": max_drawdown(raw_span),
                   "months": int(len(raw_span)),
                   "run_sum": float(full.loc[run_idx].sum()),
                   "run_compounded": float((1 + full.loc[run_idx]).prod() - 1),
                   "after_return": float(full.loc[after]),
                   "after_bigger_than_run": bool(full.loc[after] > -full.loc[run_idx].sum()),
                   "after_is_biggest_month_on_tape": bool(full.loc[after] >= full.max()),
                   "run_and_after": performance(full.loc[months])}}
    for window in windows:
        out["windows"][str(window)] = {}
        for name, (est, kwargs) in estimators.items():
            own = frames(volcarry, target=target, volcarry_window=window, estimator=est,
                         estimator_kwargs=kwargs or None)["volcarry"]
            if own.index[0] > run_idx[0]:
                raise ValueError(f"the {window}-month frame starts {own.index[0]:%Y-%m}, after the run")
            leverage = own["leverage"].clip(upper=cap)
            scaled = own["raw"] * leverage
            lev = leverage.loc[months]
            path = []
            for m in months:
                nxt = own.index[own.index > m][0]
                var_in = own.loc[m, "vol"] ** 2 / MONTHS_PER_YEAR
                path.append({"month": f"{m:%Y-%m}", "raw": float(own.loc[m, "raw"]),
                             "leverage_into": float(leverage.loc[m]), "scaled": float(scaled.loc[m]),
                             "in_ordinary_months": float(own.loc[m, "raw"] ** 2 / var_in),
                             "vol_into": float(own.loc[m, "vol"]),
                             "cut_after": float(1 - leverage.loc[nxt] / leverage.loc[m])})
            lev_first, lev_after = float(lev.iloc[0]), float(lev.iloc[-1])
            raw_run, scaled_run = full.loc[run_idx], scaled.loc[run_idx]
            # what the cuts did, in return points, against holding the
            # leverage the sleeve took into the first loss: over the run
            # (a cut saves, since every month is a loss) and in the month
            # after (a cut costs, since that month is a gain). Simple sums,
            # so the two add up to the four-month difference exactly.
            saved = float(scaled_run.sum() - lev_first * raw_run.sum())
            given_back = float((lev_first - lev_after) * full.loc[after])
            span_scaled = scaled.loc[start:end]
            lev_span = leverage.loc[start:end]
            out["windows"][str(window)][name] = {
                "estimator": est, "estimator_kwargs": dict(kwargs),
                "path": path,
                "leverage_into_first": lev_first, "leverage_into_after": lev_after,
                "left_on_into_after": lev_after / lev_first,
                "cuts_after_each_loss": [p["cut_after"] for p in path[:-1]],
                "run_scaled_sum": float(scaled_run.sum()), "run_raw_sum": float(raw_run.sum()),
                "run_scaled_compounded": float((1 + scaled_run).prod() - 1),
                "saved_over_run": saved, "given_back_after": given_back,
                "net_of_cutting": saved - given_back,
                "scaled_after": float(scaled.loc[after]),
                "mean_leverage": float(lev_span.mean()),
                "leverage_range": float(lev_span.max() / lev_span.min()),
                "cap_binds_share": float((own.loc[start:end, "leverage"] > cap).mean()),
                "run_and_after": performance(scaled.loc[months]),
                "max_drawdown": max_drawdown(span_scaled),
                **performance(span_scaled)}
    return out


def honest_level_study(volcarry: pd.Series, seed: int = LEVEL_SEED_MONTHS, lag: int = MONTH_LAG,
                       window: int = MONTH_WINDOW, cap: float = KEPT_MEAN[0][2],
                       target: float = KEPT_MEAN[0][1], holdout_from: str = HOLDOUT_FROM) -> dict:
    """Section 25's flat root ran the holdout at 3.0x and was the best
    sleeve in the file, a hundredth under the sleeve unsized, and the
    section said so: 3x is a level read off the whole tape, a choice and
    not an estimate. This scores a level the way sections 21 to 25 set
    one - the 10% target over the sleeve's root mean square, capped at
    10x - on the only months a desk had at the start: the first 36, which
    are the months the flat root's own recursion seeds on. So the honest
    level is the flat root's first estimate held forever, and the flat
    root is that level with a 315-month tilt toward every month since.
    Three levels run forward from January 2010 through the holdout beside
    the sleeve unsized: the first-36 level, the flat root's path, and the
    whole tape's rms, which is what 3x was.

    Written before it ran:

    5. The first 36 months are the noisier ones - they hold September to
       December 2008, and December alone is 3.65% squared - so the level
       they set is at least 10% under the whole tape's.
    6. Sharpe does not see a constant: at the first-36 level the holdout
       Sharpe is the raw +1.29 to the digit, above the flat root's +1.28
       by exactly the tilt, and the comparison between levels is not a
       Sharpe comparison. The flat root's leverage stays within 20% of
       the first-36 level in every month from 2010 to 2025, because a
       315-month half-life has forgotten nothing it seeded on.
    7. What a level decides is the vol it delivers: at the first-36 level
       the realized vol over 2010 to 2025 is under 9% against the 10%
       target, and over the holdout under the flat root's by the same
       ratio as the levels.
    """
    full = volcarry.copy()
    full.index = full.index.to_period("M").to_timestamp("M")
    weight = ewma_month_weight(ewma_lambda(window, "age"), lag)
    flat = vol_targeted(full, ewma_month_vol(full, seed, lag=lag, weight=weight, branch="flat"), target)
    flat_lev = flat["leverage"].clip(upper=cap)
    level_first = level_from_first_months(full, seed, target, cap)
    level_full = level_from_first_months(full, len(full), target, cap)
    since = flat.index[0]
    raw = full.loc[since:]
    levels = {"unsized": pd.Series(1.0, index=raw.index),
              f"first {seed} months": pd.Series(level_first, index=raw.index),
              "flat root": flat_lev.loc[since:],
              "whole tape": pd.Series(level_full, index=raw.index)}
    spans = {"seen": (None, (pd.Timestamp(holdout_from) - pd.offsets.Day(1))),
             "holdout": (holdout_from, None), "all": (None, None)}
    out = {"seed_months": seed, "target": target, "cap": cap, "since": f"{since:%Y-%m}",
           "holdout_from": holdout_from, "lam_flat": float(ewma_lambda(window, "month", lag=lag, weight=weight, branch="flat")),
           "level_first": level_first, "level_full": level_full,
           "level_first_over_full": level_first / level_full,
           "seed_rms": target / level_first, "tape_rms": target / level_full,
           "flat_root_first_leverage": float(flat_lev.iloc[0]), "flat_root_last_leverage": float(flat_lev.iloc[-1]),
           "flat_root_over_first_level": {"min": float((flat_lev / level_first).min()),
                                          "max": float((flat_lev / level_first).max()),
                                          "share_within_twenty_percent": float(
                                              ((flat_lev / level_first - 1).abs() < 0.2).mean())},
           "seed_in_ordinary_months": {},
           "rows": {}}
    # the seed's biggest months against the rest of the tape's mean square:
    # how much of the seed is 2008
    rest = full.iloc[seed:]
    for m in full.iloc[:seed].abs().nlargest(4).index:
        out["seed_in_ordinary_months"][f"{m:%Y-%m}"] = float(full.loc[m] ** 2 / (rest ** 2).mean())
    for name, lev in levels.items():
        scaled = raw * lev
        row = {"spans": {}}
        for span, (a, b) in spans.items():
            part = scaled.loc[a:b]
            lev_part = lev.loc[a:b]
            row["spans"][span] = {**performance(part), "max_drawdown": max_drawdown(part),
                                  "months": int(len(part)), "first": f"{part.index[0]:%Y-%m}",
                                  "last": f"{part.index[-1]:%Y-%m}",
                                  "mean_leverage": float(lev_part.mean()),
                                  "min_leverage": float(lev_part.min()), "max_leverage": float(lev_part.max()),
                                  "vol_over_target": performance(part)["ann_vol"] / target,
                                  "worst_month_name": f"{part.idxmin():%Y-%m}"}
        out["rows"][name] = row
    return out


def loss_run_verdicts(run: dict, level: dict, saved: dict | None = None) -> dict:
    """The seven predictions. `saved` is the results file, if it has
    section 25, so the flat root's holdout row can be checked against
    the one written down."""
    windows = sorted(int(w) for w in run["windows"])
    ests = list(run["windows"][str(windows[0])])
    sizing = [e for e in ests if e != "month_flat"]

    def cell(w, est, key):
        return run["windows"][str(w)][est][key]

    raw_sharpe = run["raw"]["sharpe"]
    seed_label = f"first {level['seed_months']} months"
    rows = level["rows"]
    flat_saved = None
    if saved is not None and "month_verdicts" in saved:
        flat_rows = [r for r in saved["month_verdicts"].get("flat_rows", []) if r["label"].endswith("flat")]
        if flat_rows:
            mine = rows["flat root"]["spans"]["holdout"]
            flat_saved = bool(abs(mine["sharpe"] - flat_rows[0]["sleeve_sharpe"]) < 1e-9
                              and abs(mine["mean_leverage"] - flat_rows[0]["mean_leverage_holdout"]) < 1e-9)
    v = {"windows": windows, "estimators": ests, "run": run["run"], "after": run["after"],
         "raw_2008_sharpe": raw_sharpe,
         "after_bigger_than_run": run["raw"]["after_bigger_than_run"],
         "after_is_biggest_month_on_tape": run["raw"]["after_is_biggest_month_on_tape"],
         "section_25_flat_row_reproduced": flat_saved,
         "table": {w: {e: {k: cell(w, e, k) for k in ("leverage_into_first", "leverage_into_after", "left_on_into_after",
                                                        "cuts_after_each_loss", "saved_over_run", "given_back_after",
                                                        "net_of_cutting", "sharpe", "max_drawdown", "mean_leverage",
                                                        "leverage_range", "run_scaled_sum", "scaled_after")}
                       for e in ests} for w in windows},
         "k_into_each": {w: {e: [p["in_ordinary_months"] for p in cell(w, e, "path")] for e in ests} for w in windows},
         # 1. the cuts compound
         "every_sizing_row_cuts_after_each_loss": all(c > 0 for w in windows for e in sizing
                                                     for c in cell(w, e, "cuts_after_each_loss")),
         "left_on_under_sixty_percent": {e: [cell(w, e, "left_on_into_after") < 0.6 for w in windows] for e in sizing},
         "left_on_under_sixty_percent_everywhere": all(cell(w, e, "left_on_into_after") < 0.6
                                                       for w in windows for e in sizing),
         # 2. the mean-age saves most and gives back most, and nobody nets positive
         "age_cuts_deepest_after_first": [cell(w, "ewma_age", "cuts_after_each_loss")[0]
                                          > max(cell(w, e, "cuts_after_each_loss")[0] for e in sizing if e != "ewma_age")
                                          for w in windows],
         "age_saves_most": [cell(w, "ewma_age", "saved_over_run") > max(cell(w, e, "saved_over_run")
                                                                        for e in sizing if e != "ewma_age") for w in windows],
         "age_gives_back_most": [cell(w, "ewma_age", "given_back_after") > max(cell(w, e, "given_back_after")
                                                                               for e in sizing if e != "ewma_age") for w in windows],
         "saved_positive_everywhere": all(cell(w, e, "saved_over_run") > 0 for w in windows for e in sizing),
         "net_negative_everywhere": all(cell(w, e, "net_of_cutting") < 0 for w in windows for e in sizing),
         # 3. the raw year is still the best year
         "no_sized_row_above_raw_sharpe": all(cell(w, e, "sharpe") < raw_sharpe for w in windows for e in sizing),
         "best_sized_row": max(((w, e, cell(w, e, "sharpe")) for w in windows for e in ests), key=lambda t: t[2]),
         # 4. the flat root is a constant
         "flat_root_range_under_1.03": [cell(w, "month_flat", "leverage_range") < 1.03 for w in windows],
         "flat_root_sharpe_within_0.02_of_raw": [bool(abs(cell(w, "month_flat", "sharpe") - raw_sharpe) < 0.02) for w in windows],
         # 5. the first 36 months set a lower level
         "level_first": level["level_first"], "level_full": level["level_full"],
         "level_first_over_full": level["level_first_over_full"],
         "first_level_at_least_ten_percent_under": bool(level["level_first_over_full"] < 0.9),
         "seed_in_ordinary_months": level["seed_in_ordinary_months"],
         # 6. a constant has the raw Sharpe, and the flat root never leaves the seed
         "holdout_sharpe": {name: r["spans"]["holdout"]["sharpe"] for name, r in rows.items()},
         "all_sharpe": {name: r["spans"]["all"]["sharpe"] for name, r in rows.items()},
         "first_level_holdout_sharpe_is_raw": bool(abs(rows[seed_label]["spans"]["holdout"]["sharpe"]
                                                       - rows["unsized"]["spans"]["holdout"]["sharpe"]) < 1e-9),
         "first_level_above_flat_root_on_holdout": bool(rows[seed_label]["spans"]["holdout"]["sharpe"]
                                                    > rows["flat root"]["spans"]["holdout"]["sharpe"]),
         "flat_root_over_first_level": level["flat_root_over_first_level"],
         "flat_root_within_twenty_percent_of_first_level_always": bool(level["flat_root_over_first_level"]["share_within_twenty_percent"] == 1.0),
         # 7. the vol a level delivers
         "vol_over_target": {name: {span: r["spans"][span]["vol_over_target"] for span in r["spans"]} for name, r in rows.items()},
         "first_level_all_vol_under_nine_percent": bool(rows[seed_label]["spans"]["all"]["ann_vol"] < 0.09),
         "holdout_vol_ratio_first_over_flat": rows[seed_label]["spans"]["holdout"]["ann_vol"] / rows["flat root"]["spans"]["holdout"]["ann_vol"],
         "holdout_vol_ratio_matches_levels": bool(abs(rows[seed_label]["spans"]["holdout"]["ann_vol"] / rows["flat root"]["spans"]["holdout"]["ann_vol"]
                                                      - level["level_first"] / rows["flat root"]["spans"]["holdout"]["mean_leverage"]) < 0.02),
         "max_drawdown": {name: {span: r["spans"][span]["max_drawdown"] for span in r["spans"]} for name, r in rows.items()},
         "ann_return": {name: {span: r["spans"][span]["ann_return"] for span in r["spans"]} for name, r in rows.items()}}
    return v


def print_loss_run(run: dict, level: dict, v: dict) -> None:
    raw = run["raw"]
    print(f"\nTHREE LOSSES IN A ROW   {run['span']}: the sleeve alone at {run['target']:.0%} / {run['cap']:.0f}x through "
          f"{', '.join(run['run'])} and the month after, {run['after']} at {raw['after_return']:+.2%}; "
          f"raw {run['span']} Sharpe {raw['sharpe']:+.2f}, the run {raw['run_sum']:+.2%} summed")
    if v["section_25_flat_row_reproduced"] is not None:
        print(f"   section 25's flat root row reproduced on the holdout: {'yes' if v['section_25_flat_row_reproduced'] else 'NO'}")
    for w in v["windows"]:
        print(f"\n   {w}-month frame: leverage into each month and the cut after it; what the cuts saved over the "
              "run and gave back in December; the year's Sharpe")
        print(f"{'row':>12} " + " ".join(f"{m:>7} {'cut':>4}" for m in run["run"] + [run["after"]])
              + f" {'saved':>7} {'back':>7} {'net':>7} {'Sharpe':>7} {'maxDD':>7} {'rng':>5}")
        for e in v["estimators"]:
            r = run["windows"][str(w)][e]
            print(f"{e:>12} " + " ".join(f"{p['leverage_into']:>6.1f}x {p['cut_after']:>4.0%}" for p in r["path"])
                  + f" {r['saved_over_run']:>+7.1%} {r['given_back_after']:>+7.1%} {r['net_of_cutting']:>+7.1%} "
                  f"{r['sharpe']:>+7.2f} {r['max_drawdown']:>7.1%} {r['leverage_range']:>5.2f}")
    print(f"\nTHE LEVEL SET ON THE FIRST {level['seed_months']} MONTHS   {level['target']:.0%} over the rms of "
          f"{level['since']}'s seed: {level['level_first']:.2f}x; the whole tape's: {level['level_full']:.2f}x; "
          f"the flat root ran {level['flat_root_first_leverage']:.2f}x to {level['flat_root_last_leverage']:.2f}x")
    print("   the seed's biggest months in ordinary months of the rest of the tape: "
          + ", ".join(f"{m} {k:.0f}" for m, k in level["seed_in_ordinary_months"].items()))
    for span in ("seen", "holdout", "all"):
        first = next(iter(level["rows"].values()))["spans"][span]
        print(f"\n   {span}: {first['first']} to {first['last']}, {first['months']} months")
        print(f"{'row':>16} {'ann ret':>8} {'vol':>7} {'vol/tgt':>8} {'Sharpe':>7} {'worst':>7} {'maxDD':>7} {'lev':>12}")
        for name, r in level["rows"].items():
            s = r["spans"][span]
            print(f"{name:>16} {s['ann_return']:>+8.1%} {s['ann_vol']:>7.1%} {s['vol_over_target']:>8.2f} "
                  f"{s['sharpe']:>+7.2f} {s['worst_month']:>+7.1%} {s['max_drawdown']:>7.1%} "
                  f"{s['min_leverage']:>4.2f}-{s['max_leverage']:<4.2f}x")
    print("\n   the predictions:")
    print(f"   1. every sizing row cuts after each loss: {v['every_sizing_row_cuts_after_each_loss']}; into December "
          f"under 60% of September at every row and window: {v['left_on_under_sixty_percent_everywhere']}")
    print(f"   2. mean-age cuts deepest after September: {v['age_cuts_deepest_after_first']}, saves most: {v['age_saves_most']}, "
          f"gives back most: {v['age_gives_back_most']}; saved > 0 everywhere: {v['saved_positive_everywhere']}, "
          f"net < 0 everywhere: {v['net_negative_everywhere']}")
    best = v["best_sized_row"]
    print(f"   3. no sized row above the raw {v['raw_2008_sharpe']:+.2f}: {v['no_sized_row_above_raw_sharpe']} "
          f"(best {best[1]} at {best[0]}mo, {best[2]:+.2f})")
    print(f"   4. flat root range under 1.03: {v['flat_root_range_under_1.03']}, Sharpe within 0.02 of raw: "
          f"{v['flat_root_sharpe_within_0.02_of_raw']}")
    print(f"   5. first-{level['seed_months']} level {v['level_first']:.2f}x over the whole tape's {v['level_full']:.2f}x is "
          f"{v['level_first_over_full']:.2f}; at least 10% under: {v['first_level_at_least_ten_percent_under']}")
    print(f"   6. first-level holdout Sharpe is the raw to the digit: {v['first_level_holdout_sharpe_is_raw']}, above the flat "
          f"root's: {v['first_level_above_flat_root_on_holdout']}; flat root within 20% of the level in every month: "
          f"{v['flat_root_within_twenty_percent_of_first_level_always']} "
          f"({v['flat_root_over_first_level']['min']:.2f} to {v['flat_root_over_first_level']['max']:.2f})")
    print(f"   7. first-level vol since {level['since']} under 9%: {v['first_level_all_vol_under_nine_percent']} "
          f"({v['vol_over_target']['first %d months' % level['seed_months']]['all']:.2f} of target); holdout vol over the "
          f"flat root's {v['holdout_vol_ratio_first_over_flat']:.2f}, the levels' ratio: {v['holdout_vol_ratio_matches_levels']}")


# ---------- reporting ----------

def print_holdout(study: dict) -> None:
    s = study["sleeve"]
    a = study["sleeve_agreement"]
    print(f"\nTHE 2025 HOLDOUT   vol sleeve re-run to {s['extended_last']} (main study stops {s['shipped_last']})")
    print(f"\n   the re-run against the shipped series on the {a['months_compared']} months both have: "
          f"max |diff| {a['max_abs_diff'] * 1e4:.1f} bps ({a['max_abs_diff_month']}), "
          f"{a['sign_flips']} sign flips, corr {a['correlation']:.4f}")
    print(f"\n   the sleeve's {s['new_months']} new months: Sharpe {s['holdout']['sharpe']:+.2f} "
          f"against {s['seen']['sharpe']:+.2f} on the {len(study['sleeve_agreement']) and 'seen'} history; "
          f"worst {s['worst_new_month']} at {s['worst_new_month_return']:+.2%}, "
          f"which {s['months_worse_in_history']} months of the history beat on the downside")
    print(f"\n{'month':>8} {'ret':>8}")
    for d, v in s["path"]:
        print(f"{d:>8} {v:>+8.2%}")
    for lookback, lb in study["lookbacks"].items():
        print(f"\n   {lookback}-month window, capped 5x - Sharpe, and the bootstrap gap to equal weight:")
        print(f"\n{'scheme':>14} " + " ".join(f"{k:>30}" for k in ("seen", "holdout", "all")))
        print(f"{'':>14} " + " ".join(f"{lb[k]['months']:>5} mo {lb[k]['first']}..{lb[k]['last']:<10}" for k in ("seen", "holdout", "all")))
        for name in lb["all"]["schemes"]:
            cells = []
            for k in ("seen", "holdout", "all"):
                sc = lb[k]["schemes"][name]
                b = sc["vs_equal_weight"]
                cells.append(f"{sc['sharpe']:>+6.2f}  [{b['low']:>+5.2f},{b['high']:>+5.2f}] p{b['p_not_ahead']:.2f}")
            print(f"{name:>14} " + " ".join(f"{c:>30}" for c in cells))
        print("\n   worst holdout month: " + ", ".join(f"{n} {d}" for n, d in lb["worst_holdout_month"].items()))
        print("\n   the holdout month by month, and the weight on the vol sleeve going into it:")
        names = list(lb["holdout_path"])
        print(f"\n{'month':>8} " + " ".join(f"{n[:12]:>19}" for n in names))
        for k, (d, _) in enumerate(lb["holdout_path"][names[0]]):
            print(f"{d:>8} " + " ".join(
                f"{lb['holdout_path'][n][k][1]:>+8.2%} @{lb['volcarry_weight_path'][n][k][1]:>5.0%}" for n in names))


def main() -> None:
    study = holdout_study(LOOKBACKS, HOLDOUT_FROM)
    print_holdout(study)
    panel = capped_panel(frames(volcarry_extended()))
    study["window_sweep"] = window_sweep(panel, WINDOWS, HOLDOUT_FROM)
    study["window_verdicts"] = window_verdicts(study["window_sweep"])
    print_window_sweep(study["window_sweep"], study["window_verdicts"])
    study["sleeve_window_sweep"] = sleeve_window_sweep(volcarry_extended(), SLEEVE_WINDOWS,
                                                       LOOKBACK_MONTHS, HOLDOUT_FROM)
    study["sleeve_window_verdicts"] = sleeve_window_verdicts(study["sleeve_window_sweep"])
    print_sleeve_window_sweep(study["sleeve_window_sweep"], study["sleeve_window_verdicts"])
    study["unpinned_sweep"] = unpinned_sweep(volcarry_extended(), UNPINNED, SLEEVE_WINDOWS,
                                             LOOKBACK_MONTHS, HOLDOUT_FROM)
    study["unpinned_verdicts"] = unpinned_verdicts(study["unpinned_sweep"])
    print_unpinned(study["unpinned_sweep"], study["unpinned_verdicts"])
    study.update(estimator_section())
    study.update(age_section(study))
    study.update(month_section(study))
    study.update(loss_run_section(study))
    os.makedirs("results", exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(study, fh, indent=1, default=float)
    print(f"\nwrote {OUT}")


def estimator_section() -> dict:
    sweep = estimator_sweep(volcarry_extended(), KEPT_MEAN, ESTIMATOR_ORDER, SLEEVE_WINDOWS,
                            LOOKBACK_MONTHS, HOLDOUT_FROM)
    verdicts = estimator_verdicts(sweep)
    print_estimator(sweep, verdicts)
    return {"estimator_sweep": sweep, "estimator_verdicts": verdicts}


def age_section(study: dict | None = None) -> dict:
    sweep = age_sweep(volcarry_extended(), KEPT_MEAN, SLEEVE_WINDOWS, LOOKBACK_MONTHS, HOLDOUT_FROM)
    verdicts = age_verdicts(sweep, None if study is None else study.get("estimator_sweep"))
    print_age(sweep, verdicts)
    return {"age_sweep": sweep, "age_verdicts": verdicts}


def month_section(study: dict | None = None) -> dict:
    volcarry = volcarry_extended()
    month = month_sweep(volcarry, MONTH_LAG, MONTH_WINDOW, MONTH_WEIGHTS, KEPT_MEAN[0], LOOKBACK_MONTHS, HOLDOUT_FROM)
    stress = stress_sweep(volcarry, STRESS_SPANS, SLEEVE_WINDOWS, STRESS_ORDER, KEPT_MEAN[0][2], KEPT_MEAN[0][1])
    verdicts = month_verdicts(month, stress, study)
    print_month(month, stress, verdicts)
    return {"month_sweep": month, "stress_sweep": stress, "month_verdicts": verdicts}


def loss_run_section(study: dict | None = None) -> dict:
    volcarry = volcarry_extended()
    run = loss_run_sweep(volcarry, LOSS_RUN_SPAN, LOSS_RUN, LOSS_RUN_WINDOWS, loss_run_estimators(),
                         KEPT_MEAN[0][2], KEPT_MEAN[0][1])
    level = honest_level_study(volcarry, LEVEL_SEED_MONTHS, MONTH_LAG, MONTH_WINDOW,
                               KEPT_MEAN[0][2], KEPT_MEAN[0][1], HOLDOUT_FROM)
    verdicts = loss_run_verdicts(run, level, study)
    print_loss_run(run, level, verdicts)
    return {"loss_run_sweep": run, "honest_level": level, "loss_run_verdicts": verdicts}


def main_loss_run_only() -> None:
    """Section 26 on its own, beside sections 19-25."""
    with open(OUT) as fh:
        study = json.load(fh)
    study.update(loss_run_section(study))
    with open(OUT, "w") as fh:
        json.dump(study, fh, indent=1, default=float)
    print(f"\nwrote {OUT}")


def main_month_only() -> None:
    """Section 25 on its own, beside sections 19-24."""
    with open(OUT) as fh:
        study = json.load(fh)
    study.update(month_section(study))
    with open(OUT, "w") as fh:
        json.dump(study, fh, indent=1, default=float)
    print(f"\nwrote {OUT}")


def main_age_only() -> None:
    """Section 24 on its own, beside sections 19-23."""
    with open(OUT) as fh:
        study = json.load(fh)
    study.update(age_section(study))
    with open(OUT, "w") as fh:
        json.dump(study, fh, indent=1, default=float)
    print(f"\nwrote {OUT}")


def main_estimator_only() -> None:
    """Section 23 on its own, written beside the sections already in the
    file instead of over them, so a new row does not re-run (and re-round)
    four sections that have not changed."""
    with open(OUT) as fh:
        study = json.load(fh)
    study.update(estimator_section())
    with open(OUT, "w") as fh:
        json.dump(study, fh, indent=1, default=float)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    import sys
    if "--stress-2008" in sys.argv[1:]:
        main_loss_run_only()
    elif "--month" in sys.argv[1:]:
        main_month_only()
    elif "--age" in sys.argv[1:]:
        main_age_only()
    elif "--estimator" in sys.argv[1:]:
        main_estimator_only()
    else:
        main()
