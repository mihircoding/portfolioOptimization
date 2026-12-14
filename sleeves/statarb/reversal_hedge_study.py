"""Hedge every spread against the cross-section's own reversal, and sweep the sector cap.

Usage:  python -m sleeves.statarb.reversal_hedge_study     (reads results/, no network)

book_hedge_study.py hedged every pair against the rest of its book and found
the hedge is a scalar: the mean beta is 0.60, the per-pair hedge correlates
at 0.9994 with "multiply the book by 0.4", and a scalar on the book cannot
change what the book correlates with, so the correlation with the 60-day
reversal portfolio went from +0.75 to +0.72 and the April 2025 days got
louder, not quieter. It closed on two things it had not run. The hedge that
could tell the loud days from the quiet ones is the cross-section's own
reversal, built from the hundred names' 60-day returns and not from the
book, which is factor_study.py's hedge with the right factor. And the
sector cap was one cap, four pairs a sector; a sweep from 2 to 9 would say
whether the cross book's fall under it is the names or the count.

Both run on the same P&L cache: every pair once under the shipped rules
(60-day z-score, enter at 2, exit at 0.5, 5bps a side), and a draw is a
column selection, in the disjoint study's random sequence so the raw
numbers are the book-hedge section's to the digit.

(a) The reversal hedge. The factor is the long-worst-ten short-best-ten
60-day portfolio of factor_study.reversal_factor, equal weight, known the
day before: +1/10 on ten names and -1/10 on ten, gross notional 2, rebuilt
every day. For every pair in a draw, its gross P&L is regressed on that
portfolio's return over the trailing 250 days ending the day before, refit
monthly, and what is traded is the residual. The hedge is a position of
-beta in the reversal portfolio, so it pays 5bps on its own changes like
any other leg, and most of its changes are the portfolio's own: the deciles
turn over about half their notional a day. The hedge is on from the first
day with 250 days of traded P&L behind it, 28 March 2022, the book-hedge
section's 944 days. One identity before the run: with a single regressor,
the mean of fifty residuals is the book less the mean beta times the
factor, so the per-pair hedge and a hedge on the book at beta_bar have the
same gross P&L and differ only in tickets. The *netted* arm is that hedge,
with the fifty positions in the one portfolio netted before they are
charged.

(b) The cap sweep. For every cap from 2 to 9 pairs a sector, a same-sector
matching that takes at most that many pairs from any sector, a cross-sector
matching on the names it uses, and a cross-sector matching on as many names
drawn at random (the control for the count). The eight caps share each
draw's within-sector permutation, so cap c+1's book is cap c's with one
more pair in every sector that has one to give. Cap 9 is the uniform
matching, 47 pairs; cap 4 is the last section's 31.

Seven predictions, written before the run:

  1. A pair's beta on the reversal portfolio averages between 0.05 and
     0.12 across pairs and time (for reference, the book's correlation of
     +0.75 with the portfolio on a daily vol of 0.175% against the
     portfolio's 1.62% implies 0.08), and the cross-sectional std of the
     fifty betas in a draw is above 0.05: a single pair is a sparse P&L
     and 250 days do not pin its loading on anything.
  2. Hedged, the random draws' mean correlation with the reversal portfolio
     is between -0.20 and +0.20 on the same days (from +0.75): this hedge
     is the factor, and the book hedge was not.
  3. The hedged daily vol is between 25% and 45% under the raw (the book
     hedge took 58%): what is left is sqrt(1 - 0.75^2) of the raw.
  4. 9 April 2025 is the best day in fewer than half of the hedged random
     draws, and 3 April 2025 the worst in fewer than half (raw: 86% and
     68%; book-hedged: 94% and 54%).
  5. The hedged gross Sharpe is within 0.10 of the raw on the same days,
     since the reversal portfolio's own Sharpe is near zero on the span;
     the hedged net Sharpe is at least 0.20 under the raw net; and the
     per-pair hedge's tickets over the span exceed the book's own 1.65%,
     because the deciles rebalance daily.
  6. The same-minus-cross gross Sharpe gap is negative at every cap from
     2 to 9, same is lower in more than half of paired draws at every cap,
     and the cap-9 gap is within 0.03 of the uniform -0.134.
  7. The cross book on the capped names rises with the cap (Spearman
     correlation between cap and mean cross Sharpe above 0.7 over the
     eight caps), and at every cap from 2 to 6 it is below the cross book
     on as many random names: the fall is the names, not the count.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sleeves.statarb import book_hedge_study as bh
from sleeves.statarb import disjoint_study as ds
from sleeves.statarb.factor_study import reversal_factor
from sleeves.statarb.scan import COST_BPS, ZSCORE_WINDOW, sharpe

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = RESULTS / "reversal_hedge_study.json"
BOOK_HEDGE = RESULTS / "book_hedge_study.json"

N_DRAWS = 200
HEDGE_WINDOW = bh.HEDGE_WINDOW   # 250
REFIT_EVERY = bh.REFIT_EVERY     # 21
LOOKBACK, DECILE = 60, 10        # the reversal portfolio, as factor_study defines it
CAPS = tuple(range(2, 10))
SMALL_SECTOR = 4                 # names; a sector under this gives a cap nothing to cut


def reversal_weights(trading: pd.DataFrame, lookback: int = LOOKBACK, decile: int = DECILE) -> pd.DataFrame:
    """The reversal portfolio as name weights: +1/decile on the names with
    the worst trailing `lookback`-day return, -1/decile on the best, known
    the day before. Rows times the day's returns are reversal_factor."""
    past = trading.pct_change(lookback).shift(1)
    w = pd.DataFrame(0.0, index=trading.index, columns=trading.columns)
    cols = trading.columns
    for t in range(lookback + 1, len(trading)):
        m = past.iloc[t].dropna()
        if len(m) < 2 * decile:
            continue
        w.iloc[t, cols.get_indexer(m.nsmallest(decile).index)] = 1.0 / decile
        w.iloc[t, cols.get_indexer(m.nlargest(decile).index)] = -1.0 / decile
    return w


def factor_betas(gross: np.ndarray, factor: np.ndarray, window: int = HEDGE_WINDOW,
                 refit_every: int = REFIT_EVERY) -> np.ndarray:
    """Each pair's beta on the one factor, read on the trailing `window`
    days ending the day before and held `refit_every` days; nan before the
    first fit. The book-hedge fit with the same regressor in every column."""
    rest = np.repeat(np.nan_to_num(factor, nan=0.0)[:, None], gross.shape[1], axis=1)
    return bh.rolling_betas(gross, rest, window, refit_every)


def factor_turnover(betas: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """What each pair's hedge trades each day, in the units the pairs' own
    costs are charged in: the change in its notional in every name, summed.
    Pair i holds beta_i times the portfolio's weights, so the portfolio's
    own rebalancing is a trade, and so is the beta's monthly step."""
    b = np.nan_to_num(betas)
    notional = b[:, :, None] * weights[:, None, :]                   # (days, pair, name)
    change = np.abs(np.diff(notional, axis=0, prepend=np.zeros((1,) + notional.shape[1:])))
    return change.sum(axis=2)


def netted_turnover(beta_bar: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """The same hedge with the fifty positions netted into one, at the mean
    beta, before anything is charged."""
    notional = np.nan_to_num(beta_bar)[:, None] * weights
    return np.abs(np.diff(notional, axis=0, prepend=np.zeros((1, weights.shape[1])))).sum(axis=1)


def hedge_a_draw(rows: np.ndarray, panels: dict, factor: pd.Series, weights: np.ndarray,
                 window: int = HEDGE_WINDOW, refit_every: int = REFIT_EVERY,
                 cost_bps: float = COST_BPS) -> dict:
    """One draw raw, hedged pair by pair against the reversal portfolio, and
    hedged at the netted book level, all read on the days the hedge is on."""
    idx = panels["gross"].index
    g = panels["gross"].iloc[:, rows].to_numpy()
    n = panels["net"].iloc[:, rows].to_numpy()
    f = np.nan_to_num(factor.to_numpy(dtype=float), nan=0.0)
    betas = factor_betas(g, f, window, refit_every)
    on = ~np.isnan(betas[:, 0])
    first = int(np.argmax(on))
    b = np.nan_to_num(betas)
    costs = g - n
    hedged = g - b * f[:, None]
    rate = cost_bps / 10_000.0
    net_hedged = hedged - costs - factor_turnover(betas, weights) * rate
    beta_bar = np.where(on, b.mean(axis=1), np.nan)
    book_raw = g.mean(axis=1)
    book_hedged = hedged.mean(axis=1)
    net_netted = book_hedged - costs.mean(axis=1) - netted_turnover(beta_bar, weights) * rate
    books = {"raw": (book_raw, n.mean(axis=1)), "hedged": (book_hedged, net_hedged.mean(axis=1)),
             "netted": (book_hedged, net_netted)}
    series = {k: (pd.Series(gb, index=idx), pd.Series(nb, index=idx)) for k, (gb, nb) in books.items()}
    stats = {k: bh.book_stats(gb.iloc[first:], nb.iloc[first:], factor.iloc[first:])
             for k, (gb, nb) in series.items()}
    raw_on, f_on = book_raw[on], f[on]
    loud = np.abs(f_on) >= np.percentile(np.abs(f_on), 95)      # the factor's loudest 5% of days
    stats["hedge"] = {
        "first_day": str(idx[first].date()), "days_on": int(on.sum()),
        "mean_beta": float(b[on].mean()), "mean_abs_beta": float(np.abs(b[on]).mean()),
        "beta_dispersion": float(b[on].std(axis=1, ddof=1).mean()),
        "share_beta_negative": float((b[on] < 0).mean()),
        "beta_bar_min": float(np.nanmin(beta_bar)), "beta_bar_max": float(np.nanmax(beta_bar)),
        "ex_post_beta": float(np.cov(raw_on, f_on)[0, 1] / f_on.var(ddof=1)),
        "ex_post_beta_loud": float(np.cov(raw_on[loud], f_on[loud])[0, 1] / f_on[loud].var(ddof=1)),
        "ex_post_beta_quiet": float(np.cov(raw_on[~loud], f_on[~loud])[0, 1] / f_on[~loud].var(ddof=1)),
        "hedged_corr_loud": float(np.corrcoef(book_hedged[on][loud], f_on[loud])[0, 1]),
        "hedged_var_share_loud": float((book_hedged[on][loud] ** 2).sum() / (book_hedged[on] ** 2).sum()),
        "raw_var_share_loud": float((raw_on[loud] ** 2).sum() / (raw_on ** 2).sum()),
        "factor_sharpe": sharpe(factor.iloc[first:]), "factor_vol": float(f_on.std(ddof=1)),
        "vol_ratio": stats["hedged"]["daily_vol"] / stats["raw"]["daily_vol"],
        "hedge_cost_total": float((series["hedged"][0] - series["hedged"][1]
                                   - (series["raw"][0] - series["raw"][1])).iloc[first:].sum()),
        "netted_cost_total": float((series["netted"][0] - series["netted"][1]
                                    - (series["raw"][0] - series["raw"][1])).iloc[first:].sum()),
        "own_cost_total": float((series["raw"][0] - series["raw"][1]).iloc[first:].sum()),
    }
    by_year = pd.Series(beta_bar[on], index=idx[on]).groupby(idx[on].year).mean()
    stats["beta_bar_by_year"] = {str(y): float(v) for y, v in by_year.items()}
    return stats


def hedge_draws(scan: pd.DataFrame, trading: pd.DataFrame, panels: dict, factor: pd.Series,
                weights: np.ndarray, n_draws: int = N_DRAWS, seed: int = 0,
                window: int = HEDGE_WINDOW, refit_every: int = REFIT_EVERY) -> dict:
    """The random and cross matchings of the disjoint study, in its sequence,
    so the raw arm is the book-hedge section's raw arm to the digit."""
    rng = np.random.default_rng(seed)
    names = list(trading.columns)
    index = ds.pair_index(scan)
    sector = {**dict(zip(scan["a"], scan["sector_a"])), **dict(zip(scan["b"], scan["sector_b"]))}
    draws = {"random": [], "cross": []}
    for _ in range(n_draws):
        random = ds.draw_random(rng, names, index)
        cross = ds.draw_cross(rng, names, index, sector)
        ds.draw_same(rng, names, index, sector)
        ds.draw_overlap(rng, len(scan))
        draws["random"].append(hedge_a_draw(random, panels, factor, weights, window, refit_every))
        draws["cross"].append(hedge_a_draw(cross, panels, factor, weights, window, refit_every))
    out = {}
    for kind, rows in draws.items():
        out[kind] = {arm: ds.summarise(pd.DataFrame([d[arm] for d in rows]))
                     for arm in ("raw", "hedged", "netted", "hedge")}
        meta = out[kind]["hedge"]
        meta["first_day"] = rows[0]["hedge"]["first_day"]
        meta["beta_bar_by_year"] = pd.DataFrame([d["beta_bar_by_year"] for d in rows]).mean().round(4).to_dict()
        for arm in ("raw", "hedged"):
            for col in ("best_day", "worst_day"):
                days = pd.Series([d[arm][col] for d in rows]).value_counts(normalize=True)
                out[kind][arm][f"{col}_top3"] = {str(k): float(v) for k, v in days.iloc[:3].items()}
    return out


def sector_permutations(rng: np.random.Generator, names: list[str], sector: dict) -> dict:
    """One random order of every sector's names, which every cap of a draw
    takes its pairs from the front of."""
    return {s: list(rng.permutation([n for n in names if sector[n] == s])) for s in sorted(set(sector.values()))}


def draw_same_nested(perms: dict, index: dict, cap: int) -> tuple[np.ndarray, list[str]]:
    """The first min(cap, floor(n/2)) pairs of every sector's permutation,
    and the names they use. Cap c's pairs are a subset of cap c+1's."""
    rows, used = [], []
    for members in perms.values():
        take = members[:2 * min(cap, len(members) // 2)]
        rows.extend(ds.matching_rows(take, index))
        used.extend(take)
    return np.array(rows, dtype=int), used


def same_pairs_by_sector(scan: pd.DataFrame, panels: dict) -> list[dict]:
    """Every sector's same-sector pairs on the whole span: how many, their
    mean gross Sharpe pair by pair, and the equal-weight book of all of
    them. What a cap re-weights."""
    same = scan["same_sector"].to_numpy()
    gross = panels["gross"]
    per_pair = np.array([sharpe(gross[i]) for i in range(len(scan))])
    names = pd.Series({**dict(zip(scan["a"], scan["sector_a"])), **dict(zip(scan["b"], scan["sector_b"]))})
    out = []
    for s, n in names.value_counts().items():
        m = (scan["sector_a"] == s).to_numpy() & same
        rows = np.flatnonzero(m)
        out.append({"sector": s, "names": int(n), "same_pairs": int(m.sum()),
                    "per_pair_sharpe": float(per_pair[m].mean()) if m.any() else None,
                    "book_sharpe": sharpe(gross.iloc[:, rows].mean(axis=1)) if m.any() else None,
                    "pairs_at_cap": {str(c): int(min(c, n // 2)) for c in CAPS}})
    return out


def cap_sweep(scan: pd.DataFrame, trading: pd.DataFrame, panels: dict, caps: tuple = CAPS,
              n_draws: int = N_DRAWS, seed: int = 0, small: int = SMALL_SECTOR) -> dict:
    """For every cap, the same-sector book, the cross book on its names and
    the cross book on as many random names, over the whole span like the
    last section's stratified draws, and the gaps between them. Also the
    same book with the pairs of sectors under `small` names left out, since
    a cap cannot touch those and so re-weights them."""
    rng_same = np.random.default_rng(seed + 2)
    rng_cross = np.random.default_rng(seed + 3)
    names = list(trading.columns)
    index = ds.pair_index(scan)
    sector = {**dict(zip(scan["a"], scan["sector_a"])), **dict(zip(scan["b"], scan["sector_b"]))}
    size = pd.Series(sector).value_counts()
    big = np.array([size[s] >= small for s in scan["sector_a"]])
    gross = panels["gross"].to_numpy()
    idx = trading.index

    def book_sharpe(rows: np.ndarray) -> float:
        return sharpe(pd.Series(gross[:, rows].mean(axis=1), index=idx))

    frames = {c: [] for c in caps}
    for _ in range(n_draws):
        perms = sector_permutations(rng_same, names, sector)
        for c in caps:
            same, used = draw_same_nested(perms, index, c)
            cross_names = ds.draw_cross(rng_cross, used, index, sector)
            subset = list(rng_cross.choice(names, size=len(used), replace=False))
            cross_subset = ds.draw_cross(rng_cross, subset, index, sector)
            s_same, s_names, s_subset = book_sharpe(same), book_sharpe(cross_names), book_sharpe(cross_subset)
            s_big = book_sharpe(same[big[same]])
            frames[c].append({"same_gross_sharpe": s_same, "cross_names_gross_sharpe": s_names,
                              "cross_subset_gross_sharpe": s_subset, "same_big_gross_sharpe": s_big,
                              "gap": s_same - s_names, "big_gap": s_big - s_names,
                              "names_minus_count": s_names - s_subset, "pairs": int(len(same)),
                              "big_pairs": int(big[same].sum()), "names": int(len(used))})
    out = {}
    for c, rows in frames.items():
        frame = pd.DataFrame(rows)
        summary = ds.summarise(frame)
        summary["share_same_lower"] = float((frame["gap"] < 0).mean())
        summary["share_big_lower"] = float((frame["big_gap"] < 0).mean())
        summary["share_names_lower"] = float((frame["names_minus_count"] < 0).mean())
        out[str(c)] = summary
    return out


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def verdicts(hedge: dict, sweep: dict, uniform_gap: float = -0.1344570955189414) -> list[dict]:
    """Seven predictions scored. `uniform_gap` is the book-hedge section's
    uniform same-minus-cross gap, which cap 9 should reproduce."""
    h = hedge["random"]
    raw, hed, meta = h["raw"], h["hedged"], h["hedge"]
    caps = sorted(int(c) for c in sweep)
    gaps = np.array([sweep[str(c)]["gap"]["mean"] for c in caps])
    lower = np.array([sweep[str(c)]["share_same_lower"] for c in caps])
    cross_names = np.array([sweep[str(c)]["cross_names_gross_sharpe"]["mean"] for c in caps])
    cross_subset = np.array([sweep[str(c)]["cross_subset_gross_sharpe"]["mean"] for c in caps])
    rho = spearman(np.array(caps, dtype=float), cross_names)
    small = [c for c in caps if c <= 6]
    below = all(cross_names[caps.index(c)] < cross_subset[caps.index(c)] for c in small)
    d_corr = hed["corr_with_reversal_decile"]["mean"]
    d_vol = 1.0 - hed["daily_vol"]["mean"] / raw["daily_vol"]["mean"]
    d_gross = hed["gross_sharpe"]["mean"] - raw["gross_sharpe"]["mean"]
    d_net = hed["sharpe"]["mean"] - raw["sharpe"]["mean"]
    top = str(max(caps))
    return [
        {"claim": "mean beta on the reversal portfolio in [0.05, 0.12], cross-sectional std above 0.05",
         "measured": f"mean beta {meta['mean_beta']['mean']:.3f} (ex post book beta "
                     f"{meta['ex_post_beta']['mean']:.3f}); dispersion {meta['beta_dispersion']['mean']:.3f}; "
                     f"{meta['share_beta_negative']['mean']:.0%} of pair-days negative",
         "held": 0.05 <= meta["mean_beta"]["mean"] <= 0.12 and meta["beta_dispersion"]["mean"] > 0.05},
        {"claim": "hedged, corr with the reversal portfolio in [-0.20, +0.20] on the same days",
         "measured": f"raw {raw['corr_with_reversal_decile']['mean']:+.3f}, hedged {d_corr:+.3f} "
                     f"(p05 {hed['corr_with_reversal_decile']['p05']:+.2f}, p95 "
                     f"{hed['corr_with_reversal_decile']['p95']:+.2f})",
         "held": -0.20 <= d_corr <= 0.20},
        {"claim": "hedged daily vol 25% to 45% under the raw",
         "measured": f"raw {raw['daily_vol']['mean']:.3%}, hedged {hed['daily_vol']['mean']:.3%}, "
                     f"down {d_vol:.0%}",
         "held": 0.25 <= d_vol <= 0.45},
        {"claim": "2025-04-09 the best day in under half of hedged draws, 2025-04-03 the worst in under half",
         "measured": f"best {hed['best_day']['most_common']} in {hed['best_day']['share']:.0%}, worst "
                     f"{hed['worst_day']['most_common']} in {hed['worst_day']['share']:.0%}; 2025-04-09 best in "
                     f"{hed['best_day_top3'].get('2025-04-09', 0.0):.0%}, 2025-04-03 worst in "
                     f"{hed['worst_day_top3'].get('2025-04-03', 0.0):.0%} (raw {raw['best_day']['share']:.0%} / "
                     f"{raw['worst_day']['share']:.0%})",
         "held": (hed["best_day_top3"].get("2025-04-09", 0.0) < 0.5
                  and hed["worst_day_top3"].get("2025-04-03", 0.0) < 0.5)},
        {"claim": "hedged gross Sharpe within 0.10 of raw; net at least 0.20 under raw net; hedge tickets "
                  "over the book's own",
         "measured": f"gross {raw['gross_sharpe']['mean']:+.3f} -> {hed['gross_sharpe']['mean']:+.3f}; net "
                     f"{raw['sharpe']['mean']:+.3f} -> {hed['sharpe']['mean']:+.3f}; tickets "
                     f"{meta['hedge_cost_total']['mean']:.2%} (netted {meta['netted_cost_total']['mean']:.2%}) "
                     f"against the book's own {meta['own_cost_total']['mean']:.2%}",
         "held": (abs(d_gross) <= 0.10 and d_net <= -0.20
                  and meta["hedge_cost_total"]["mean"] > meta["own_cost_total"]["mean"])},
        {"claim": "same-minus-cross gap negative at every cap 2-9, same lower in over half at every cap, "
                  "cap-9 gap within 0.03 of the uniform -0.134",
         "measured": "gaps " + ", ".join(f"{c}: {g:+.3f} ({l:.0%})" for c, g, l in zip(caps, gaps, lower))
                     + f"; cap {top} vs uniform {uniform_gap:+.3f}",
         "held": bool((gaps < 0).all() and (lower > 0.5).all()
                      and abs(sweep[top]["gap"]["mean"] - uniform_gap) <= 0.03)},
        {"claim": "cross book on the capped names rises with the cap (Spearman > 0.7) and is below the cross "
                  "book on as many random names at every cap 2-6",
         "measured": f"Spearman {rho:+.2f}; names vs count: " + ", ".join(
             f"{c}: {a:+.3f} vs {b:+.3f}" for c, a, b in zip(caps, cross_names, cross_subset)),
         "held": bool(rho > 0.7 and below)},
    ]


def saved_book_hedge(path: Path = BOOK_HEDGE) -> dict | None:
    if not path.exists():
        return None
    with open(path) as fh:
        return json.load(fh)


def main(n_draws: int = N_DRAWS, window: int = HEDGE_WINDOW, refit_every: int = REFIT_EVERY,
         seed: int = 0, out: Path = OUT) -> None:
    scan = pd.read_parquet(RESULTS / "scan.parquet")
    trading = pd.read_parquet(RESULTS / "trading.parquet")
    print(f"{len(scan):,} pairs on {trading.shape[1]} names, every pair once under the shipped rules...")
    panels = ds.pair_panels(scan, trading)
    panels["names"] = trading.columns
    factor = reversal_factor(trading, LOOKBACK, DECILE)
    weights = reversal_weights(trading, LOOKBACK, DECILE).to_numpy()
    check = (weights * trading.pct_change().fillna(0.0).to_numpy()).sum(axis=1)
    assert np.allclose(check[~factor.isna()], factor.dropna().to_numpy()), "weights do not rebuild the factor"
    turnover = np.abs(np.diff(weights, axis=0)).sum(axis=1)

    print(f"{n_draws} draws, each pair hedged against the {LOOKBACK}-day reversal decile portfolio "
          f"({window}-day beta, refit every {refit_every})...")
    hedge = hedge_draws(scan, trading, panels, factor, weights, n_draws, seed, window, refit_every)
    saved = saved_book_hedge()
    first = hedge["random"]["hedge"]["first_day"]
    on = trading.index >= pd.Timestamp(first)
    reproduced = {"raw_random_gross_sharpe": hedge["random"]["raw"]["gross_sharpe"]["mean"],
                  "decile_turnover_per_day": float(turnover[on[1:]].mean())}
    if saved is not None:
        reproduced["book_hedge_saved_raw_random_gross_sharpe"] = saved["hedge"]["random"]["raw"]["gross_sharpe"]["mean"]
        reproduced["matches_saved"] = bool(abs(reproduced["raw_random_gross_sharpe"]
                                               - reproduced["book_hedge_saved_raw_random_gross_sharpe"]) < 1e-9)
        print(f"raw random gross Sharpe on the {hedge['random']['hedge']['days_on']['mean']:.0f} days from {first}: "
              f"{reproduced['raw_random_gross_sharpe']:+.6f} here, "
              f"{reproduced['book_hedge_saved_raw_random_gross_sharpe']:+.6f} in book_hedge_study.json "
              f"({'match' if reproduced['matches_saved'] else 'DIFFER'})")

    cols = ("gross_sharpe", "sharpe", "gross_return", "daily_vol", "excess_kurtosis", "corr_with_reversal_decile")
    print(f"\n{'book':<34} {'gross Sh':>9} {'net Sh':>8} {'gross ret':>10} {'vol':>7} {'kurt':>6} {'rev corr':>9} "
          f"{'best day':>11} {'worst day':>11}")
    for kind, label in (("random", "random"), ("cross", "cross sector")):
        arms = [("raw", hedge[kind]["raw"]), ("reversal-hedged", hedge[kind]["hedged"]),
                ("netted", hedge[kind]["netted"])]
        if saved is not None and kind in saved["hedge"]:
            arms.insert(1, ("book-hedged (saved)", saved["hedge"][kind]["hedged"]))
        for arm, s in arms:
            m = {c: s[c]["mean"] for c in cols}
            print(f"{label + ', ' + arm:<34} {m['gross_sharpe']:>+9.2f} {m['sharpe']:>+8.2f} {m['gross_return']:>+10.2%} "
                  f"{m['daily_vol']:>7.3%} {m['excess_kurtosis']:>6.1f} {m['corr_with_reversal_decile']:>+9.2f} "
                  f"{s['best_day']['most_common']} {s['best_day']['share']:>3.0%} "
                  f"{s['worst_day']['most_common']} {s['worst_day']['share']:>3.0%}")
            print(f"{'   5th-95th pct':<34} {s['gross_sharpe']['p05']:>+4.2f}/{s['gross_sharpe']['p95']:<+4.2f} "
                  f"{s['sharpe']['p05']:>+4.2f}/{s['sharpe']['p95']:<+4.2f}")
        meta = hedge[kind]["hedge"]
        print(f"   hedge on from {meta['first_day']}: mean beta {meta['mean_beta']['mean']:.3f} "
              f"(p05 {meta['mean_beta']['p05']:.3f}, p95 {meta['mean_beta']['p95']:.3f}; ex post book beta "
              f"{meta['ex_post_beta']['mean']:.3f}), mean |beta| {meta['mean_abs_beta']['mean']:.3f}, dispersion "
              f"{meta['beta_dispersion']['mean']:.3f}, {meta['share_beta_negative']['mean']:.0%} of pair-days "
              f"negative; beta_bar from {meta['beta_bar_min']['mean']:.3f} to {meta['beta_bar_max']['mean']:.3f}; "
              f"vol ratio {meta['vol_ratio']['mean']:.2f}; factor Sharpe {meta['factor_sharpe']['mean']:+.2f} "
              f"on a vol of {meta['factor_vol']['mean']:.2%}")
        print(f"   ex post, the book's beta on the factor's loudest 5% of days is {meta['ex_post_beta_loud']['mean']:.3f} "
              f"against {meta['ex_post_beta_quiet']['mean']:.3f} on the rest; hedged, those days correlate at "
              f"{meta['hedged_corr_loud']['mean']:+.2f} with the factor and hold {meta['hedged_var_share_loud']['mean']:.0%} "
              f"of the hedged book's squared P&L ({meta['raw_var_share_loud']['mean']:.0%} of the raw's)")
        print(f"   tickets: hedge {meta['hedge_cost_total']['mean']:.2%}, netted "
              f"{meta['netted_cost_total']['mean']:.2%}, the book's own {meta['own_cost_total']['mean']:.2%}; "
              f"beta_bar by year: " + ", ".join(f"{y} {v:.3f}" for y, v in meta["beta_bar_by_year"].items()))
        print("   hedged best day: " + ", ".join(f"{d} {v:.0%}" for d, v in hedge[kind]["hedged"]["best_day_top3"].items())
              + "; worst: " + ", ".join(f"{d} {v:.0%}" for d, v in hedge[kind]["hedged"]["worst_day_top3"].items()))
    print(f"   reversal decile portfolio turns over {reproduced['decile_turnover_per_day']:.2f} of notional a day")

    print(f"\n{n_draws} same-sector draws at every cap from {CAPS[0]} to {CAPS[-1]} pairs a sector...")
    sweep = cap_sweep(scan, trading, panels, CAPS, n_draws, seed)
    sectors = same_pairs_by_sector(scan, panels)
    print(f"\n{'sector':<24} {'names':>5} {'same pairs':>10} {'per-pair Sh':>11} {'book Sh':>8}   pairs at cap "
          + " ".join(f"{c:>3}" for c in CAPS))
    for row in sectors:
        if row["same_pairs"] == 0:
            continue
        print(f"{row['sector']:<24} {row['names']:>5} {row['same_pairs']:>10} {row['per_pair_sharpe']:>+11.3f} "
              f"{row['book_sharpe']:>+8.3f}   {'':<12} " + " ".join(f"{row['pairs_at_cap'][str(c)]:>3}" for c in CAPS))
    print(f"\n{'cap':>4} {'pairs':>5} {'names':>5} {'same Sh':>8} {'cross, names':>12} {'cross, count':>12} "
          f"{'gap':>7} {'gap std':>8} {'same lower':>10} {'names-count':>11} {'names lower':>11} "
          f"{'same, big only':>14} {'gap':>7} {'lower':>6}")
    for c in CAPS:
        s = sweep[str(c)]
        print(f"{c:>4} {s['pairs']['mean']:>5.0f} {s['names']['mean']:>5.0f} {s['same_gross_sharpe']['mean']:>+8.3f} "
              f"{s['cross_names_gross_sharpe']['mean']:>+12.3f} {s['cross_subset_gross_sharpe']['mean']:>+12.3f} "
              f"{s['gap']['mean']:>+7.3f} {s['gap']['std']:>8.3f} {s['share_same_lower']:>10.0%} "
              f"{s['names_minus_count']['mean']:>+11.3f} {s['share_names_lower']:>11.0%} "
              f"{s['same_big_gross_sharpe']['mean']:>+8.3f} ({s['big_pairs']['mean']:>2.0f}) {s['big_gap']['mean']:>+7.3f} "
              f"{s['share_big_lower']:>6.0%}")
    uniform_gap = (saved["stratified"]["summary"]["uniform_gap"]["mean"] if saved is not None
                   else -0.1344570955189414)
    if saved is not None:
        s4 = saved["stratified"]["summary"]
        print(f"   last section: uniform gap {s4['uniform_gap']['mean']:+.3f} ({s4['share_same_lower_uniform']:.0%}), "
              f"cap 4 {s4['capped_gap']['mean']:+.3f} ({s4['share_same_lower_capped']:.0%}), "
              f"cross on the capped names {s4['cross_capped_gross_sharpe']['mean']:+.3f}, "
              f"on as many random names {s4['cross_subset_gross_sharpe']['mean']:+.3f}")

    scored = verdicts(hedge, sweep, uniform_gap)
    print("\nPredictions, scored:")
    for v in scored:
        print(f"  [{'held' if v['held'] else 'FAILED'}] {v['claim']}\n         measured: {v['measured']}")

    payload = {"settings": {"draws": n_draws, "pairs_per_draw": ds.PAIRS_PER_DRAW, "cost_bps": COST_BPS,
                            "zscore_window": ZSCORE_WINDOW, "hedge_window": window, "refit_every": refit_every,
                            "lookback": LOOKBACK, "decile": DECILE, "caps": list(CAPS),
                            "small_sector": SMALL_SECTOR, "seed": seed},
               "reproduced": reproduced, "hedge": hedge,
               "book_hedge_saved": ({kind: {"hedged": saved["hedge"][kind]["hedged"],
                                            "mean_beta": saved["hedge"][kind]["hedge"]["mean_beta"]}
                                     for kind in ("random", "cross")} if saved is not None else None),
               "cap_sweep": sweep, "sectors": sectors, "verdicts": scored}
    with open(out, "w") as fh:
        json.dump(payload, fh, indent=1)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--draws", type=int, default=N_DRAWS)
    parser.add_argument("--window", type=int, default=HEDGE_WINDOW, help="days behind a beta")
    parser.add_argument("--refit", type=int, default=REFIT_EVERY, help="days a beta is held")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    main(args.draws, args.window, args.refit, args.seed, args.out)
