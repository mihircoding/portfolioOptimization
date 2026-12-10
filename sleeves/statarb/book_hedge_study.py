"""Hedge every spread against the rest of its book, and give every sector the same count.

Usage:  python -m sleeves.statarb.book_hedge_study     (reads results/, no network)

disjoint_study.py took the partners away: 50 pairs with every name in exactly
one, drawn 200 times, hold half the reversal tilt of the full book and their
P&L still correlates at +0.74 with a plain 60-day reversal portfolio, and
the same-sector continuation and cross-sector reverting books, sharing a
third of the names they shared, still correlate at -0.63. It read that as
the books sharing the days and not the names: the handful of days the whole
cross-section reverses. It closed on two things it did not run. A spread
hedged against the rest of the book rather than against the market, which
is the other half of what factor_study.py asked for; and the sector mix of
the same-sector matching, which holds Financials at 9 of its 47 pairs and
Utilities at 1.

This runs both on the same P&L cache: every pair once under the shipped
rules (60-day z-score, enter at 2, exit at 0.5, 5bps a side), and a draw is
a column selection.

(a) The book hedge. For every pair in a draw, its gross P&L is regressed on
the equal-weight gross P&L of the other 49 pairs over the trailing 250 days
ending the day before, refit monthly, and what is traded is the residual:
the pair less its beta times the rest. The hedge is a position in the other
49 pairs, beta/49 of each, and its changes are charged 5bps like any other
leg. The hedge is on from the first day with 250 days of traded P&L behind
it, and raw and hedged are compared on those days. One piece of algebra
before the run, because it decides what the hedge can be. With R_i the mean
of the other 49 and S the sum of all 50,

    R_i = (S - G_i) / 49,  so  sum_i beta_i R_i = beta_bar S - sum_i (beta_i - beta_bar) G_i / 49,

and the hedged book is (1 - beta_bar) times the raw book, less a term that
is 1/2450 of a sum of 50 pair P&Ls weighted by their beta's distance from
the mean. Unless the betas spread very wide, the hedge is a scalar on the
book, refit monthly. So there are three arms: the hedge as described, the
same at a 120-day window, and a shared arm where every pair is hedged at
the cross-sectional mean beta, which is the scalar on its own.

(b) The sector mix. In a uniform same-sector matching each sector gives
floor(n/2) pairs, so Financials' 9 of 47 is its 18 of 100 names, and
stratifying by share of names changes nothing. What changes something is
a cap: every sector with eight or more names gives exactly four pairs, the
three small ones what they have, 31 pairs on 62 names, Financials at 13% of
the pairs instead of 19%. The paired cross draw is a matching of the same
62 names with no same-sector pair. And from the uniform draws, the same
book with its Financials pairs removed, against the same cross book.

Seven predictions, written before the run:

  1. A pair's beta on the rest of its book averages between 0.40 and 0.80
     across pairs and time, and its cross-sectional std across the 50 pairs
     of a draw is above 0.20: the pairs share the days, so each one loads on
     the rest, and 250 days of a sparse P&L cannot pin that loading to
     better than a fifth. For reference, 50 pairs at a common pairwise
     correlation rho have beta = 49 rho / (1 + 48 rho).
  2. Hedged, the random draws' mean correlation with the reversal portfolio
     is within 0.10 of the raw book's on the same days (from +0.74): a
     scalar on the book does not change what it correlates with.
  3. The hedged gross Sharpe is within 0.10 of the raw's on the same days,
     mean over draws; the hedged net Sharpe is at least 0.20 under the raw
     net, because the hedge pays beta_bar of the book's tickets again on a
     book that is (1 - beta_bar) of its size.
  4. 9 April 2025 is still the best day and 3 April 2025 still the worst
     in more than half of the hedged random draws.
  5. The shared arm reproduces the hedge: the two books correlate above
     +0.99 across days in every draw, and (1 - beta_bar) times the raw book
     explains more than 95% of the hedged book's daily variance.
  6. Capping every sector at four pairs moves the same-minus-cross gross
     Sharpe gap (0.13, same lower in 68% of paired draws) by less than
     0.05, and same is still lower in 55% to 75% of paired draws.
  7. Dropping the Financials pairs from the uniform same-sector draw moves
     the gap by less than 0.05: the gap is not one sector's.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sleeves.statarb import disjoint_study as ds
from sleeves.statarb.continuation_study import lumpiness
from sleeves.statarb.factor_study import reversal_factor
from sleeves.statarb.scan import COST_BPS, ZSCORE_WINDOW, sharpe

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = RESULTS / "book_hedge_study.json"

N_DRAWS = 200
HEDGE_WINDOW = 250     # trading days behind a beta, as factor_study's fit
SHORT_WINDOW = 120
REFIT_EVERY = 21       # a month
SECTOR_CAP = 4         # pairs a sector may give the capped same-sector draw
BIG_SECTOR = "Financials"


def rest_of_book(gross: np.ndarray) -> np.ndarray:
    """For every pair, the equal-weight gross P&L of the other pairs in the
    draw. (days x pairs), same shape as the input."""
    n = gross.shape[1]
    return (gross.sum(axis=1, keepdims=True) - gross) / (n - 1)


def rolling_betas(gross: np.ndarray, rest: np.ndarray, window: int = HEDGE_WINDOW,
                  refit_every: int = REFIT_EVERY, first: int | None = None) -> np.ndarray:
    """Each pair's beta on the rest of its book, read on the trailing
    `window` days ending the day before and held for `refit_every` days.
    Nan before the first fit, so a day with a nan beta is a day with no
    hedge. `first` is the first day a beta is wanted; by default the first
    day with `window` days of non-empty P&L behind it, which skips the
    z-score's warm-up where every pair is flat."""
    t_len, n = gross.shape
    if first is None:
        live = np.flatnonzero(np.abs(gross).sum(axis=1) > 0)
        first = int(live[0]) + window if len(live) else t_len
    betas = np.full((t_len, n), np.nan)
    b = None
    for t in range(first, t_len):
        if b is None or (t - first) % refit_every == 0:
            g = gross[t - window:t]
            r = rest[t - window:t]
            g = g - g.mean(axis=0)
            r = r - r.mean(axis=0)
            den = (r * r).sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                b = np.where(den > 0, (g * r).sum(axis=0) / den, 0.0)
        betas[t] = b
    return betas


def hedge_turnover(betas: np.ndarray, lagged: np.ndarray) -> np.ndarray:
    """What the hedges trade each day, in the units the pairs' own costs are
    charged in. Pair i's hedge holds beta_i/(n-1) of every other pair's
    position, so its turnover is the change in that notional summed over
    the other pairs; the beta's monthly step is a trade like any other."""
    t_len, n = betas.shape
    b = np.nan_to_num(betas)
    notional = b[:, :, None] * lagged[:, None, :] / (n - 1)      # (days, hedger, hedged)
    notional[:, np.arange(n), np.arange(n)] = 0.0                 # a pair does not hedge itself
    change = np.abs(np.diff(notional, axis=0, prepend=np.zeros((1, n, n))))
    return change.sum(axis=2)


def hedged_panels(gross: np.ndarray, net: np.ndarray, lagged: np.ndarray, betas: np.ndarray,
                  cost_bps: float = COST_BPS) -> dict:
    """Every pair less its beta times the rest of the book, gross and net.
    The pair's own costs are kept and the hedge's are added."""
    rest = rest_of_book(gross)
    b = np.nan_to_num(betas)
    hedged = gross - b * rest
    costs = gross - net
    net_hedged = hedged - costs - hedge_turnover(betas, lagged) * (cost_bps / 10_000.0)
    return {"gross": hedged, "net": net_hedged}


def shared_betas(betas: np.ndarray) -> np.ndarray:
    """Every pair hedged at the cross-sectional mean beta of its day: the
    scalar the identity in the docstring says the hedge mostly is."""
    on = ~np.isnan(betas[:, 0])
    out = np.full_like(betas, np.nan)
    out[on] = betas[on].mean(axis=1, keepdims=True)
    return out


def book_stats(gross: pd.Series, net: pd.Series, reversal: pd.Series) -> dict:
    """The disjoint section's numbers for a book, without the name weights,
    which a hedge in pair space does not have a clean version of."""
    lumps = lumpiness(gross)
    return {"gross_sharpe": sharpe(gross), "sharpe": sharpe(net), "daily_vol": float(gross.std(ddof=1)),
            "gross_return": float((1 + gross).prod() - 1), "total_return": float((1 + net).prod() - 1),
            "excess_kurtosis": lumps["excess_kurtosis"],
            "top5pct_share_of_gains": lumps["top5pct_share_of_gains"],
            "corr_with_reversal_decile": float(gross.corr(reversal)),
            "best_day": str(gross.idxmax().date()), "worst_day": str(gross.idxmin().date())}


def mean_pairwise_corr(gross: np.ndarray) -> float:
    c = np.corrcoef(gross, rowvar=False)
    n = c.shape[0]
    return float(c[np.triu_indices(n, 1)].mean())


def implied_beta(rho: float, n: int = ds.PAIRS_PER_DRAW) -> float:
    """The beta of one pair on the equal-weight mean of the other n-1 when
    every pair has the same vol and every two correlate at rho."""
    return (n - 1) * rho / (1 + (n - 2) * rho)


def hedge_a_draw(rows: np.ndarray, panels: dict, reversal: pd.Series, window: int = HEDGE_WINDOW,
                 refit_every: int = REFIT_EVERY, cost_bps: float = COST_BPS) -> dict:
    """One draw raw, hedged, and hedged at the shared beta, all read on the
    days the hedge is on."""
    idx = panels["gross"].index
    g = panels["gross"].iloc[:, rows].to_numpy()
    n = panels["net"].iloc[:, rows].to_numpy()
    lag = panels["lagged"].iloc[:, rows].to_numpy(dtype=float)
    rest = rest_of_book(g)
    betas = rolling_betas(g, rest, window, refit_every)
    on = ~np.isnan(betas[:, 0])
    first = int(np.argmax(on))
    arms = {"hedged": hedged_panels(g, n, lag, betas, cost_bps),
            "shared": hedged_panels(g, n, lag, shared_betas(betas), cost_bps)}
    books = {"raw": (pd.Series(g.mean(axis=1), index=idx), pd.Series(n.mean(axis=1), index=idx))}
    for k, p in arms.items():
        books[k] = (pd.Series(p["gross"].mean(axis=1), index=idx), pd.Series(p["net"].mean(axis=1), index=idx))
    stats = {k: book_stats(gb.iloc[first:], nb.iloc[first:], reversal.iloc[first:]) for k, (gb, nb) in books.items()}

    beta_bar = np.nanmean(betas[on], axis=1)
    scalar = (1.0 - beta_bar) * books["raw"][0].to_numpy()[on]
    hedged = books["hedged"][0].to_numpy()[on]
    stats["hedge"] = {
        "first_day": str(idx[first].date()), "days_on": int(on.sum()),
        "mean_beta": float(np.nanmean(betas[on])),
        "beta_dispersion": float(np.nanstd(betas[on], axis=1, ddof=1).mean()),
        "share_beta_bar_over_1": float((beta_bar > 1.0).mean()),
        "beta_bar_min": float(beta_bar.min()), "beta_bar_max": float(beta_bar.max()),
        "pairwise_corr": mean_pairwise_corr(g[first:]),
        "hedged_vs_shared_corr": float(np.corrcoef(hedged, books["shared"][0].to_numpy()[on])[0, 1]),
        "scalar_var_share": float(1.0 - np.var(hedged - scalar) / np.var(hedged)),
        "hedge_cost_total": float((books["hedged"][0] - books["hedged"][1] - (books["raw"][0] - books["raw"][1]))
                                  .iloc[first:].sum()),
        "own_cost_total": float((books["raw"][0] - books["raw"][1]).iloc[first:].sum()),
    }
    stats["hedge"]["implied_beta"] = implied_beta(stats["hedge"]["pairwise_corr"], len(rows))
    # the scalar's path: what the book is levered at, year by year
    by_year = pd.Series(beta_bar, index=idx[on]).groupby(idx[on].year).mean()
    stats["beta_bar_by_year"] = {str(y): float(v) for y, v in by_year.items()}
    return stats


def draw_same_capped(rng: np.random.Generator, names: list[str], index: dict, sector: dict,
                     cap: int = SECTOR_CAP) -> tuple[np.ndarray, list[str]]:
    """A random matching inside each sector that takes at most `cap` pairs
    from any one of them, and the names those pairs use, so a cross draw can
    be made on the same names."""
    rows, used = [], []
    for s in sorted(set(sector.values())):
        members = list(rng.permutation([n for n in names if sector[n] == s]))
        take = members[:2 * min(cap, len(members) // 2)]
        rows.extend(ds.matching_rows(take, index))
        used.extend(take)
    return np.array(rows, dtype=int), used


def sector_shares(rows: np.ndarray, scan: pd.DataFrame) -> dict:
    """Pairs per sector in a same-sector draw."""
    return scan["sector_a"].iloc[rows].value_counts().to_dict()


def cross_pairs_by_leg(scan: pd.DataFrame, panels: dict) -> dict:
    """Per pair, the mean gross Sharpe of the cross-sector pairs with a leg
    in each sector against those without one: which sectors the cross
    book's edge sits in, read on the pairs and not on a draw."""
    cross = ~scan["same_sector"].to_numpy()
    per_pair = np.array([sharpe(panels["gross"][i]) for i in range(len(scan))])
    out = {}
    for s in sorted(set(scan["sector_a"]) | set(scan["sector_b"])):
        with_leg = ((scan["sector_a"] == s) | (scan["sector_b"] == s)).to_numpy() & cross
        out[s] = {"pairs": int(with_leg.sum()), "with": float(per_pair[with_leg].mean()),
                  "without": float(per_pair[cross & ~with_leg].mean())}
    return out


def leg_books(rows: np.ndarray, scan: pd.DataFrame, gross: np.ndarray, idx: pd.Index) -> dict:
    """A cross-sector draw split by sector: the sub-book of its pairs with
    a leg in each sector, its gross Sharpe and how many pairs it has. Which
    sector's names the cross book's edge is attached to, draw by draw."""
    a, b = scan["sector_a"].to_numpy()[rows], scan["sector_b"].to_numpy()[rows]
    out = {}
    for s in sorted(set(a) | set(b)):
        m = (a == s) | (b == s)
        out[s] = {"pairs": int(m.sum()),
                  "gross_sharpe": sharpe(pd.Series(gross[:, rows[m]].mean(axis=1), index=idx)) if m.any() else np.nan}
    return out


def stratified_draws(scan: pd.DataFrame, trading: pd.DataFrame, panels: dict, n_draws: int = N_DRAWS,
                     seed: int = 0, cap: int = SECTOR_CAP) -> dict:
    """The disjoint section's uniform same and cross draws, in its own
    random sequence so the baseline gap is its number exactly, plus the
    capped same draw with a cross draw on its names, a cross draw on as
    many names chosen with no cap (the control for the count), and the
    uniform same draw with one sector's pairs taken out."""
    rng = np.random.default_rng(seed)          # the disjoint study's sequence
    rng_cap = np.random.default_rng(seed + 1)  # the capped draws, on their own
    names = list(trading.columns)
    index = ds.pair_index(scan)
    sector = {**dict(zip(scan["a"], scan["sector_a"])), **dict(zip(scan["b"], scan["sector_b"]))}
    gross = panels["gross"].to_numpy()
    out = []
    counts = {"uniform": [], "capped": []}
    legs = {"capped": [], "subset": []}
    for _ in range(n_draws):
        ds.draw_random(rng, names, index)
        cross = ds.draw_cross(rng, names, index, sector)
        same = ds.draw_same(rng, names, index, sector)
        ds.draw_overlap(rng, len(scan))
        same_cap, used = draw_same_capped(rng_cap, names, index, sector, cap)
        cross_cap = ds.draw_cross(rng_cap, used, index, sector)
        subset = list(rng_cap.choice(names, size=len(used), replace=False))
        cross_sub = ds.draw_cross(rng_cap, subset, index, sector)
        without = same[scan["sector_a"].to_numpy()[same] != BIG_SECTOR]
        sh = {k: sharpe(pd.Series(gross[:, r].mean(axis=1), index=trading.index))
              for k, r in (("same", same), ("cross", cross), ("same_capped", same_cap),
                           ("cross_capped", cross_cap), ("cross_subset", cross_sub), ("same_without", without))}
        out.append({**{f"{k}_gross_sharpe": v for k, v in sh.items()},
                    "uniform_gap": sh["same"] - sh["cross"],
                    "capped_gap": sh["same_capped"] - sh["cross_capped"],
                    "without_gap": sh["same_without"] - sh["cross"],
                    "capped_pairs": int(len(same_cap)), "without_pairs": int(len(without))})
        counts["uniform"].append(sector_shares(same, scan))
        counts["capped"].append(sector_shares(same_cap, scan))
        legs["capped"].append(leg_books(cross_cap, scan, gross, trading.index))
        legs["subset"].append(leg_books(cross_sub, scan, gross, trading.index))
    frame = pd.DataFrame(out)
    summary = ds.summarise(frame)
    for k in ("uniform", "capped", "without"):
        summary[f"share_same_lower_{k}"] = float((frame[f"{k}_gap"] < 0).mean())
    names_per = pd.Series(sector).value_counts()
    total = {k: np.mean([sum(x.values()) for x in v]) for k, v in counts.items()}
    by_leg = cross_pairs_by_leg(scan, panels)
    table = []
    for s in names_per.index:
        u = np.mean([x.get(s, 0) for x in counts["uniform"]])
        c = np.mean([x.get(s, 0) for x in counts["capped"]])
        row = {"sector": s, "names": int(names_per[s]), "share_of_names": float(names_per[s] / len(names)),
               "uniform_pairs": float(u), "uniform_share": float(u / total["uniform"]),
               "capped_pairs": float(c), "capped_share": float(c / total["capped"]),
               "cross_pair_sharpe_with_leg": by_leg[s]["with"],
               "cross_pair_sharpe_without": by_leg[s]["without"]}
        for k in ("subset", "capped"):
            row[f"cross_{k}_legs"] = float(np.mean([x[s]["pairs"] for x in legs[k]]))
            row[f"cross_{k}_leg_sharpe"] = float(np.nanmean([x[s]["gross_sharpe"] for x in legs[k]]))
        table.append(row)
    return {"summary": summary, "sectors": table, "frame": frame}


def hedge_draws(scan: pd.DataFrame, trading: pd.DataFrame, panels: dict, reversal: pd.Series,
                n_draws: int = N_DRAWS, seed: int = 0) -> dict:
    """The random and cross matchings of the disjoint study, in its sequence,
    hedged at the 250-day window, and the random ones at 120 days too."""
    rng = np.random.default_rng(seed)
    names = list(trading.columns)
    index = ds.pair_index(scan)
    sector = {**dict(zip(scan["a"], scan["sector_a"])), **dict(zip(scan["b"], scan["sector_b"]))}
    rows_out = {"random": [], "cross": [], "random_short": []}
    for _ in range(n_draws):
        random = ds.draw_random(rng, names, index)
        cross = ds.draw_cross(rng, names, index, sector)
        ds.draw_same(rng, names, index, sector)
        ds.draw_overlap(rng, len(scan))
        rows_out["random"].append(hedge_a_draw(random, panels, reversal))
        rows_out["cross"].append(hedge_a_draw(cross, panels, reversal))
        rows_out["random_short"].append(hedge_a_draw(random, panels, reversal, window=SHORT_WINDOW))
    out = {}
    for kind, draws in rows_out.items():
        out[kind] = {arm: ds.summarise(pd.DataFrame([d[arm] for d in draws]))
                     for arm in ("raw", "hedged", "shared", "hedge")}
        meta = out[kind]["hedge"]
        meta["first_day"] = draws[0]["hedge"]["first_day"]
        meta["share_shared_corr_over_0p99"] = float(
            np.mean([d["hedge"]["hedged_vs_shared_corr"] > 0.99 for d in draws]))
        meta["share_scalar_var_over_0p95"] = float(
            np.mean([d["hedge"]["scalar_var_share"] > 0.95 for d in draws]))
        meta["beta_bar_by_year"] = pd.DataFrame([d["beta_bar_by_year"] for d in draws]).mean().round(3).to_dict()
        for arm in ("raw", "hedged"):
            days = pd.Series([d[arm]["worst_day"] for d in draws]).value_counts(normalize=True)
            out[kind][arm]["worst_day_top3"] = {str(k): float(v) for k, v in days.iloc[:3].items()}
    return out


def verdicts(hedge: dict, strat: dict) -> list[dict]:
    h = hedge["random"]
    raw, hed, meta = h["raw"], h["hedged"], h["hedge"]
    s = strat["summary"]
    d_corr = hed["corr_with_reversal_decile"]["mean"] - raw["corr_with_reversal_decile"]["mean"]
    d_gross = hed["gross_sharpe"]["mean"] - raw["gross_sharpe"]["mean"]
    d_net = hed["sharpe"]["mean"] - raw["sharpe"]["mean"]
    return [
        {"claim": "mean beta on the rest of the book in [0.40, 0.80], cross-sectional std above 0.20",
         "measured": f"mean beta {meta['mean_beta']['mean']:.2f} (implied by pairwise corr "
                     f"{meta['pairwise_corr']['mean']:.3f}: {meta['implied_beta']['mean']:.2f}); "
                     f"dispersion {meta['beta_dispersion']['mean']:.2f}",
         "held": 0.40 <= meta["mean_beta"]["mean"] <= 0.80 and meta["beta_dispersion"]["mean"] > 0.20},
        {"claim": "hedged, corr with the reversal decile within 0.10 of raw on the same days",
         "measured": f"raw {raw['corr_with_reversal_decile']['mean']:+.2f}, hedged "
                     f"{hed['corr_with_reversal_decile']['mean']:+.2f}",
         "held": abs(d_corr) <= 0.10},
        {"claim": "hedged gross Sharpe within 0.10 of raw; hedged net at least 0.20 under raw net",
         "measured": f"gross {raw['gross_sharpe']['mean']:+.3f} -> {hed['gross_sharpe']['mean']:+.3f}; "
                     f"net {raw['sharpe']['mean']:+.3f} -> {hed['sharpe']['mean']:+.3f}",
         "held": abs(d_gross) <= 0.10 and d_net <= -0.20},
        {"claim": "2025-04-09 still the best day and 2025-04-03 still the worst in over half of hedged draws",
         "measured": f"best {hed['best_day']['most_common']} in {hed['best_day']['share']:.0%}, worst "
                     f"{hed['worst_day']['most_common']} in {hed['worst_day']['share']:.0%} "
                     f"(raw: {raw['best_day']['share']:.0%} / {raw['worst_day']['share']:.0%})",
         "held": (hed["best_day"]["most_common"] == "2025-04-09" and hed["best_day"]["share"] > 0.5
                  and hed["worst_day"]["most_common"] == "2025-04-03" and hed["worst_day"]["share"] > 0.5)},
        {"claim": "shared-beta arm correlates above +0.99 with the hedge in every draw, and "
                  "(1 - beta_bar) x raw explains over 95% of the hedged variance",
         "measured": f"corr {meta['hedged_vs_shared_corr']['mean']:.4f} (min "
                     f"{meta['hedged_vs_shared_corr']['p05']:.4f} at p05; above 0.99 in "
                     f"{meta['share_shared_corr_over_0p99']:.0%}); scalar share of variance "
                     f"{meta['scalar_var_share']['mean']:.1%}",
         "held": meta["share_shared_corr_over_0p99"] == 1.0 and meta["scalar_var_share"]["mean"] > 0.95},
        {"claim": "capping every sector at four pairs moves the same-minus-cross gap by under 0.05, "
                  "same lower in 55%-75%",
         "measured": f"uniform gap {s['uniform_gap']['mean']:+.3f} (same lower in "
                     f"{s['share_same_lower_uniform']:.0%}); capped gap {s['capped_gap']['mean']:+.3f} "
                     f"(same lower in {s['share_same_lower_capped']:.0%})",
         "held": (abs(s["capped_gap"]["mean"] - s["uniform_gap"]["mean"]) < 0.05
                  and 0.55 <= s["share_same_lower_capped"] <= 0.75)},
        {"claim": f"dropping the {BIG_SECTOR} pairs moves the gap by under 0.05",
         "measured": f"without {BIG_SECTOR} {s['without_gap']['mean']:+.3f} (same lower in "
                     f"{s['share_same_lower_without']:.0%}) vs uniform {s['uniform_gap']['mean']:+.3f}",
         "held": abs(s["without_gap"]["mean"] - s["uniform_gap"]["mean"]) < 0.05},
    ]


def main() -> None:
    scan = pd.read_parquet(RESULTS / "scan.parquet")
    trading = pd.read_parquet(RESULTS / "trading.parquet")
    print(f"{len(scan):,} pairs on {trading.shape[1]} names, every pair once under the shipped rules...")
    panels = ds.pair_panels(scan, trading)
    panels["names"] = trading.columns
    reversal = reversal_factor(trading)

    print(f"{N_DRAWS} draws, each pair hedged against the other 49 ({HEDGE_WINDOW}-day beta, refit every "
          f"{REFIT_EVERY}), then at {SHORT_WINDOW} days, then at the shared beta...")
    hedge = hedge_draws(scan, trading, panels, reversal, N_DRAWS)
    cols = ("gross_sharpe", "sharpe", "gross_return", "daily_vol", "excess_kurtosis", "corr_with_reversal_decile")
    print(f"\n{'book':<34} {'gross Sh':>9} {'net Sh':>8} {'gross ret':>10} {'vol':>7} {'kurt':>6} {'rev corr':>9} "
          f"{'best day':>11} {'worst day':>11}")
    for kind, label in (("random", "random"), ("cross", "cross sector"), ("random_short", f"random, {SHORT_WINDOW}d")):
        for arm in ("raw", "hedged", "shared"):
            if kind == "random_short" and arm == "shared":
                continue
            s = hedge[kind][arm]
            m = {c: s[c]["mean"] for c in cols}
            print(f"{label + ', ' + arm:<34} {m['gross_sharpe']:>+9.2f} {m['sharpe']:>+8.2f} {m['gross_return']:>+10.2%} "
                  f"{m['daily_vol']:>7.3%} {m['excess_kurtosis']:>6.1f} {m['corr_with_reversal_decile']:>+9.2f} "
                  f"{s['best_day']['most_common']} {s['best_day']['share']:>3.0%} "
                  f"{s['worst_day']['most_common']} {s['worst_day']['share']:>3.0%}")
            print(f"{'   5th-95th pct':<34} {s['gross_sharpe']['p05']:>+4.2f}/{s['gross_sharpe']['p95']:<+4.2f} "
                  f"{s['sharpe']['p05']:>+4.2f}/{s['sharpe']['p95']:<+4.2f}")
        meta = hedge[kind]["hedge"]
        print(f"   hedge on from {meta['first_day']}: mean beta {meta['mean_beta']['mean']:.2f} "
              f"(pairwise corr {meta['pairwise_corr']['mean']:.3f} implies {meta['implied_beta']['mean']:.2f}), "
              f"dispersion across pairs {meta['beta_dispersion']['mean']:.2f}, beta_bar from "
              f"{meta['beta_bar_min']['mean']:.2f} to {meta['beta_bar_max']['mean']:.2f}; hedged vs shared corr "
              f"{meta['hedged_vs_shared_corr']['mean']:.4f}, scalar share of variance "
              f"{meta['scalar_var_share']['mean']:.1%}; hedge tickets {meta['hedge_cost_total']['mean']:.2%} "
              f"against the book's own {meta['own_cost_total']['mean']:.2%}")
        print(f"   beta_bar by year: " + ", ".join(f"{y} {v:.2f}" for y, v in meta["beta_bar_by_year"].items())
              + "; hedged worst day: " + ", ".join(f"{d} {v:.0%}" for d, v in hedge[kind]["hedged"]["worst_day_top3"].items()))

    print(f"\n{N_DRAWS} same-sector draws, uniform and capped at {SECTOR_CAP} pairs a sector...")
    strat = stratified_draws(scan, trading, panels, N_DRAWS)
    s = strat["summary"]
    print(f"\n{'sector':<24} {'names':>5} {'share':>6} {'uniform pairs':>13} {'share':>6} {'capped pairs':>12} {'share':>6} "
          f"{'cross pair Sh, leg in':>21} {'no leg':>7} {'legs: random':>13} {'Sh':>6} {'capped':>7} {'Sh':>6}")
    for row in strat["sectors"]:
        print(f"{row['sector']:<24} {row['names']:>5} {row['share_of_names']:>6.0%} {row['uniform_pairs']:>13.1f} "
              f"{row['uniform_share']:>6.0%} {row['capped_pairs']:>12.1f} {row['capped_share']:>6.0%} "
              f"{row['cross_pair_sharpe_with_leg']:>+21.3f} {row['cross_pair_sharpe_without']:>+7.3f} "
              f"{row['cross_subset_legs']:>13.1f} {row['cross_subset_leg_sharpe']:>+6.2f} "
              f"{row['cross_capped_legs']:>7.1f} {row['cross_capped_leg_sharpe']:>+6.2f}")
    print(f"\n{'book, mean of draws':<40} {'gross Sh':>9} {'5th-95th':>13}")
    for k, label in (("same", "same sector, uniform (47)"), ("cross", "cross sector, uniform (50)"),
                     ("same_capped", f"same sector, capped ({int(s['capped_pairs']['mean'])})"),
                     ("cross_capped", "cross sector, on the capped names"),
                     ("cross_subset", "cross sector, on as many random names"),
                     ("same_without", f"same sector without {BIG_SECTOR} ({int(s['without_pairs']['mean'])})")):
        v = s[k + "_gross_sharpe"]
        print(f"{label:<40} {v['mean']:>+9.3f} {v['p05']:>+6.2f}/{v['p95']:<+6.2f}")
    for k, label in (("uniform", "uniform"), ("capped", "capped, on the same names"),
                     ("without", f"without {BIG_SECTOR}, vs uniform cross")):
        print(f"same minus cross gross Sharpe, {label:<36} {s[k + '_gap']['mean']:+.3f} "
              f"(p05 {s[k + '_gap']['p05']:+.2f}, p95 {s[k + '_gap']['p95']:+.2f}), same lower in "
              f"{s['share_same_lower_' + k]:.0%}")

    scored = verdicts(hedge, strat)
    print("\nPredictions, scored:")
    for v in scored:
        print(f"  [{'held' if v['held'] else 'FAILED'}] {v['claim']}\n         measured: {v['measured']}")

    payload = {"settings": {"draws": N_DRAWS, "pairs_per_draw": ds.PAIRS_PER_DRAW, "cost_bps": COST_BPS,
                            "zscore_window": ZSCORE_WINDOW, "hedge_window": HEDGE_WINDOW,
                            "short_window": SHORT_WINDOW, "refit_every": REFIT_EVERY, "sector_cap": SECTOR_CAP,
                            "seed": 0},
               "hedge": hedge, "stratified": {"summary": s, "sectors": strat["sectors"]},
               "verdicts": scored}
    with open(OUT, "w") as fh:
        json.dump(payload, fh, indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
