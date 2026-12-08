"""Trade pairs that share no names, many times over, and read the distribution.

Usage:  python -m sleeves.statarb.disjoint_study     (reads results/, no network)

factor_study.py ended on the names: 4,950 pairs on a hundred names with a
shared 60-day window are one cross-sectional reversal portfolio, because a
name in 99 pairs is held 99 times and its partners average out, leaving the
name's own move against its own window. The sector reading - same-sector
pairs continue, cross-sector pairs revert - was never tested on pairs at
all, only on two sizes of that one portfolio.

So this takes the partners away. A draw is a perfect matching of the hundred
names: 50 pairs, every name in exactly one of them. The book of a draw is
the equal-weight book of its 50 pairs under the shipped rules (60-day
z-score, enter at 2, exit at 0.5, 5bps a side), and a draw is repeated many
times with a fresh matching so the answer is a distribution and not a
number. Four kinds of draw:

  random      a uniform random matching, sectors ignored (about six of the
              fifty pairs land in the same sector by chance)
  cross       a uniform random matching with no same-sector pair in it
  same        a random matching inside every sector; 47 pairs on 94 names,
              since Materials has one name and five sectors have an odd count
  overlap     50 pairs drawn from the 4,950 with no constraint at all, as a
              control: is it the overlap that makes the full book a reversal
              portfolio, or just the count?

Every pair's daily P&L is computed once and the draws are column selections,
so 200 draws of each kind cost about as much as one run of the full book.
Every pair is in a uniform random matching with probability 1/99, so the
mean of the random draws' return is the full book's return in expectation;
what is new is the vol around it and what the book holds.

Seven predictions, written before the run:

  1. Across the random draws the mean gross return is within 0.30% of the
     full book's +0.62%, the mean gross Sharpe is under the full book's
     +0.07, and the mean net Sharpe is above its -0.12: the same expected
     P&L on a bigger vol, with the same tickets.
  2. The draws disagree: the 5th-95th percentile range of gross Sharpe
     across random draws is wider than 0.50.
  3. A disjoint book is less of a reversal portfolio. Its mean correlation
     with the long-worst-ten short-best-ten 60-day portfolio is between
     +0.25 and +0.55 (from +0.86), and the mean correlation of its weight
     on a name with the name's trailing 60-day return is between -0.35 and
     -0.60 (from -0.73): with one partner, the partner's move counts as
     much as the name's own.
  4. The same-sector continuation book and the cross-sector reverting book,
     drawn independently, correlate between -0.50 and -0.20 (from -0.89).
  5. Same-sector disjoint reverting books have the lower gross Sharpe in
     55% to 75% of paired draws, and the mean gap is between 0.05 and 0.20.
  6. The reversal days are still the extremes: mean excess kurtosis across
     random draws is between 4 and 8 (from 9.1), and 9 April 2025 is the
     best day in more than half of them.
  7. The overlap control is within 0.10 of the disjoint random book on
     correlation with the reversal portfolio: it is the number of partners
     per name that makes the full book a reversal trade, not the overlap.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sleeves.statarb.continuation_study import lumpiness
from sleeves.statarb.factor_study import reversal_factor
from sleeves.statarb.scan import (COST_BPS, ZSCORE_WINDOW, backtest, generate_positions,
                                  rolling_zscore, sharpe)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = RESULTS / "disjoint_study.json"

N_DRAWS = 200
PAIRS_PER_DRAW = 50
MAX_TRIES = 20_000     # for a matching with no same-sector pair; about 1 in 350 random ones qualifies
KINDS = ("random", "cross", "same", "overlap")


def pair_panels(scan: pd.DataFrame, trading: pd.DataFrame, cost_bps: float = COST_BPS) -> dict:
    """Every pair once, under the shipped rules: gross and net daily returns
    and the lagged position, as (days x pairs) frames in scan order."""
    gross, net, lagged = {}, {}, {}
    for i, row in enumerate(scan.itertuples()):
        y, x = trading[row.a], trading[row.b]
        pos = generate_positions(rolling_zscore(y - row.beta * x, ZSCORE_WINDOW))
        r = backtest(y, x, pos, cost_bps)
        gross[i], net[i], lagged[i] = r["ret"], r["ret_net"], pos.shift(1).fillna(0).astype(int)
    return {"gross": pd.DataFrame(gross), "net": pd.DataFrame(net), "lagged": pd.DataFrame(lagged)}


def pair_index(scan: pd.DataFrame) -> dict:
    """Row number of every unordered pair, by frozenset of its two names."""
    return {frozenset((a, b)): i for i, (a, b) in enumerate(zip(scan["a"], scan["b"]))}


def matching_rows(names: list[str], index: dict) -> np.ndarray:
    """Pair the names in the order given, two at a time, and return the
    scan rows of those pairs. An odd name at the end is left out."""
    return np.array([index[frozenset((names[i], names[i + 1]))]
                     for i in range(0, len(names) - 1, 2)], dtype=int)


def draw_random(rng: np.random.Generator, names: list[str], index: dict) -> np.ndarray:
    return matching_rows(list(rng.permutation(names)), index)


def draw_cross(rng: np.random.Generator, names: list[str], index: dict, sector: dict,
               max_tries: int = MAX_TRIES) -> np.ndarray:
    """A uniform random matching with no same-sector pair, by rejection, so
    it is uniform over the matchings that qualify and not a greedy one."""
    for _ in range(max_tries):
        order = list(rng.permutation(names))
        if all(sector[order[i]] != sector[order[i + 1]] for i in range(0, len(order) - 1, 2)):
            return matching_rows(order, index)
    raise RuntimeError("no cross-sector matching found")


def draw_same(rng: np.random.Generator, names: list[str], index: dict, sector: dict) -> np.ndarray:
    """A random matching inside each sector. A sector with an odd count
    leaves one name out, a different one each draw."""
    rows = []
    for s in sorted(set(sector.values())):
        members = [n for n in names if sector[n] == s]
        rows.extend(matching_rows(list(rng.permutation(members)), index))
    return np.array(rows, dtype=int)


def draw_overlap(rng: np.random.Generator, n_pairs: int, size: int = PAIRS_PER_DRAW) -> np.ndarray:
    return np.sort(rng.choice(n_pairs, size=size, replace=False))


def name_weights_of(rows: np.ndarray, scan: pd.DataFrame, lagged: pd.DataFrame,
                    names: pd.Index) -> pd.DataFrame:
    """What the book of these pairs holds, name by name: +1/2 of each pair's
    lagged position on its first leg and -1/2 on its second, over the number
    of pairs. The book's gross return is these weights on the names' returns."""
    w = pd.DataFrame(0.0, index=lagged.index, columns=names)
    for i in rows:
        pos = lagged[i].to_numpy() / 2.0
        w[scan["a"].iat[i]] += pos
        w[scan["b"].iat[i]] -= pos
    return w / max(len(rows), 1)


def rowwise_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Correlation across columns, one number per row; nan where either
    row has no spread (a flat book, or a window that has not filled)."""
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    num = (a * b).sum(axis=1)
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def book_of(rows: np.ndarray, panels: dict, scan: pd.DataFrame, past: np.ndarray,
            reversal: pd.Series, mirrored: bool = False) -> dict:
    """One draw as a book. `mirrored` flips the sign of every pair and keeps
    the costs, which is the continuation trade."""
    g = panels["gross"].iloc[:, rows].mean(axis=1)
    costs = g - panels["net"].iloc[:, rows].mean(axis=1)
    if mirrored:
        g = -g
    n = g - costs
    w = name_weights_of(rows, scan, panels["lagged"], panels["names"])
    if mirrored:
        w = -w
    tilt = rowwise_corr(w.to_numpy(), past)
    lumps = lumpiness(g)
    return {"gross": g, "net": n, "weights": w,
            "stats": {"pairs": int(len(rows)), "same_pairs": int(scan["same_sector"].to_numpy()[rows].sum()),
                      "gross_sharpe": sharpe(g), "sharpe": sharpe(n), "daily_vol": float(g.std(ddof=1)),
                      "gross_return": float((1 + g).prod() - 1), "total_return": float((1 + n).prod() - 1),
                      "excess_kurtosis": lumps["excess_kurtosis"],
                      "top5pct_share_of_gains": lumps["top5pct_share_of_gains"],
                      "corr_with_reversal_decile": float(g.corr(reversal)),
                      "weight_vs_trailing_return": float(np.nanmean(tilt)),
                      "best_day": str(g.idxmax().date()), "worst_day": str(g.idxmin().date())}}


def run_draws(scan: pd.DataFrame, trading: pd.DataFrame, panels: dict, n_draws: int = N_DRAWS,
              seed: int = 0) -> dict:
    """Every kind of draw, `n_draws` times each, and for each draw of the
    same kind the pairing with the cross draw of the same number."""
    rng = np.random.default_rng(seed)
    names = list(trading.columns)
    index = pair_index(scan)
    sector = {**dict(zip(scan["a"], scan["sector_a"])), **dict(zip(scan["b"], scan["sector_b"]))}
    past = trading.pct_change(ZSCORE_WINDOW).shift(1).to_numpy()
    reversal = reversal_factor(trading)
    draws = {k: [] for k in KINDS}
    draws["same, mirrored"] = []
    pairing = []
    for d in range(n_draws):
        rows = {"random": draw_random(rng, names, index),
                "cross": draw_cross(rng, names, index, sector),
                "same": draw_same(rng, names, index, sector),
                "overlap": draw_overlap(rng, len(scan))}
        books = {k: book_of(r, panels, scan, past, reversal) for k, r in rows.items()}
        books["same, mirrored"] = book_of(rows["same"], panels, scan, past, reversal, mirrored=True)
        for k, b in books.items():
            draws[k].append(b["stats"])
        cont, rev = books["same, mirrored"], books["cross"]
        pairing.append({"pnl_corr": float(cont["gross"].corr(rev["gross"])),
                        "weights_corr": float(np.nanmean(rowwise_corr(cont["weights"].to_numpy(),
                                                                      rev["weights"].to_numpy()))),
                        "same_minus_cross_gross_sharpe": books["same"]["stats"]["gross_sharpe"]
                        - rev["stats"]["gross_sharpe"]})
    return {"draws": {k: pd.DataFrame(v) for k, v in draws.items()},
            "pairing": pd.DataFrame(pairing), "reversal": reversal, "past": past}


def summarise(frame: pd.DataFrame) -> dict:
    """Mean, std and the 5th/50th/95th percentiles of every numeric column
    across the draws, plus which days were the extremes most often."""
    out = {}
    for col in frame.columns:
        if frame[col].dtype.kind in "fi":
            v = frame[col].to_numpy(dtype=float)
            out[col] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                        "p05": float(np.percentile(v, 5)), "p50": float(np.percentile(v, 50)),
                        "p95": float(np.percentile(v, 95))}
    for col in ("best_day", "worst_day"):
        if col in frame:
            top = frame[col].value_counts()
            out[col] = {"most_common": str(top.index[0]), "share": float(top.iloc[0] / len(frame))}
    out["draws"] = int(len(frame))
    return out


def full_books(panels: dict, same: np.ndarray, past: np.ndarray, reversal: pd.Series,
               scan: pd.DataFrame) -> dict:
    """The 4,950-pair books from the same panels, for the comparison column."""
    everything = np.arange(len(same))
    out = {}
    for label, rows, mirrored in (("everything, reverting", everything, False),
                                  ("cross sector, reverting", np.flatnonzero(~same), False),
                                  ("same sector, reverting", np.flatnonzero(same), False),
                                  ("same sector, mirrored", np.flatnonzero(same), True)):
        out[label] = book_of(rows, panels, scan, past, reversal, mirrored)["stats"]
    return out


def verdicts(summary: dict, full: dict, pairing: dict) -> list[dict]:
    rnd, cross, same, overlap = (summary[k] for k in KINDS)
    full_all = full["everything, reverting"]
    gap = pairing["same_minus_cross_gross_sharpe"]
    return [
        {"claim": "random draws: mean gross return within 0.30% of the full book's, mean gross Sharpe "
                  "under the full book's, mean net Sharpe above it",
         "measured": f"gross return {rnd['gross_return']['mean']:+.2%} vs {full_all['gross_return']:+.2%}; "
                     f"gross Sharpe {rnd['gross_sharpe']['mean']:+.3f} vs {full_all['gross_sharpe']:+.3f}; "
                     f"net {rnd['sharpe']['mean']:+.3f} vs {full_all['sharpe']:+.3f}",
         "held": (abs(rnd["gross_return"]["mean"] - full_all["gross_return"]) <= 0.003
                  and rnd["gross_sharpe"]["mean"] < full_all["gross_sharpe"]
                  and rnd["sharpe"]["mean"] > full_all["sharpe"])},
        {"claim": "random draws: 5th-95th percentile range of gross Sharpe wider than 0.50",
         "measured": f"p05 {rnd['gross_sharpe']['p05']:+.2f}, p95 {rnd['gross_sharpe']['p95']:+.2f}, "
                     f"range {rnd['gross_sharpe']['p95'] - rnd['gross_sharpe']['p05']:.2f}",
         "held": rnd["gross_sharpe"]["p95"] - rnd["gross_sharpe"]["p05"] > 0.50},
        {"claim": "random draws: corr with the reversal decile in [+0.25, +0.55], weight-vs-trailing-return "
                  "in [-0.60, -0.35]",
         "measured": f"reversal corr {rnd['corr_with_reversal_decile']['mean']:+.2f} "
                     f"(full {full_all['corr_with_reversal_decile']:+.2f}); tilt "
                     f"{rnd['weight_vs_trailing_return']['mean']:+.2f} (full {full_all['weight_vs_trailing_return']:+.2f})",
         "held": (0.25 <= rnd["corr_with_reversal_decile"]["mean"] <= 0.55
                  and -0.60 <= rnd["weight_vs_trailing_return"]["mean"] <= -0.35)},
        {"claim": "same-sector continuation vs cross-sector reverting, disjoint and drawn independently: "
                  "corr in [-0.50, -0.20]",
         "measured": f"P&L corr {pairing['pnl_corr']['mean']:+.2f} (p05 {pairing['pnl_corr']['p05']:+.2f}, "
                     f"p95 {pairing['pnl_corr']['p95']:+.2f}); weights corr {pairing['weights_corr']['mean']:+.2f}",
         "held": -0.50 <= pairing["pnl_corr"]["mean"] <= -0.20},
        {"claim": "same-sector disjoint reverting has the lower gross Sharpe in 55%-75% of paired draws, "
                  "mean gap in [0.05, 0.20]",
         "measured": f"lower in {pairing['share_same_lower']:.0%} of draws; mean gap {-gap['mean']:+.3f} "
                     f"(same {same['gross_sharpe']['mean']:+.3f}, cross {cross['gross_sharpe']['mean']:+.3f})",
         "held": 0.55 <= pairing["share_same_lower"] <= 0.75 and 0.05 <= -gap["mean"] <= 0.20},
        {"claim": "random draws: mean excess kurtosis in [4, 8], and 2025-04-09 the best day in over half",
         "measured": f"kurtosis {rnd['excess_kurtosis']['mean']:.1f} (full {full_all['excess_kurtosis']:.1f}); "
                     f"best day most often {rnd['best_day']['most_common']} in {rnd['best_day']['share']:.0%}",
         "held": (4 <= rnd["excess_kurtosis"]["mean"] <= 8 and rnd["best_day"]["most_common"] == "2025-04-09"
                  and rnd["best_day"]["share"] > 0.5)},
        {"claim": "overlap control within 0.10 of the disjoint random book on corr with the reversal decile",
         "measured": f"overlap {overlap['corr_with_reversal_decile']['mean']:+.2f} vs disjoint "
                     f"{rnd['corr_with_reversal_decile']['mean']:+.2f}",
         "held": abs(overlap["corr_with_reversal_decile"]["mean"]
                     - rnd["corr_with_reversal_decile"]["mean"]) <= 0.10},
    ]


def main() -> None:
    scan = pd.read_parquet(RESULTS / "scan.parquet")
    trading = pd.read_parquet(RESULTS / "trading.parquet")
    same = scan["same_sector"].to_numpy()
    print(f"{len(scan):,} pairs on {trading.shape[1]} names, every pair once under the shipped rules...")
    panels = pair_panels(scan, trading)
    panels["names"] = trading.columns
    print(f"{N_DRAWS} draws of each kind: {', '.join(KINDS)} ...")
    run = run_draws(scan, trading, panels, N_DRAWS)
    draws, pairing = run["draws"], run["pairing"]
    full = full_books(panels, same, run["past"], run["reversal"], scan)

    summary = {k: summarise(v) for k, v in draws.items()}
    pair_summary = summarise(pairing)
    pair_summary["share_same_lower"] = float((pairing["same_minus_cross_gross_sharpe"] < 0).mean())

    cols = ("gross_sharpe", "sharpe", "gross_return", "daily_vol", "excess_kurtosis",
            "corr_with_reversal_decile", "weight_vs_trailing_return")
    print(f"\n{'book':<30} {'pairs':>5} {'gross Sh':>9} {'net Sh':>8} {'gross ret':>10} {'vol':>6} {'kurt':>6} "
          f"{'rev corr':>9} {'tilt':>6}")
    for label, b in full.items():
        print(f"{label:<30} {b['pairs']:>5,} {b['gross_sharpe']:>+9.2f} {b['sharpe']:>+8.2f} "
              f"{b['gross_return']:>+10.2%} {b['daily_vol']:>6.3%} {b['excess_kurtosis']:>6.1f} "
              f"{b['corr_with_reversal_decile']:>+9.2f} {b['weight_vs_trailing_return']:>+6.2f}")
    for k, s in summary.items():
        m = {c: s[c]["mean"] for c in cols}
        print(f"{k + ', mean of draws':<30} {int(s['pairs']['mean']):>5} {m['gross_sharpe']:>+9.2f} "
              f"{m['sharpe']:>+8.2f} {m['gross_return']:>+10.2%} {m['daily_vol']:>6.3%} {m['excess_kurtosis']:>6.1f} "
              f"{m['corr_with_reversal_decile']:>+9.2f} {m['weight_vs_trailing_return']:>+6.2f}")
        print(f"{'   5th-95th pct':<30} {'':>5} {s['gross_sharpe']['p05']:>+4.2f}/{s['gross_sharpe']['p95']:<+4.2f} "
              f"{s['sharpe']['p05']:>+4.2f}/{s['sharpe']['p95']:<+4.2f} "
              f"{s['gross_return']['p05']:>+5.1%}/{s['gross_return']['p95']:<+5.1%} "
              f"{s['excess_kurtosis']['p05']:>4.1f}/{s['excess_kurtosis']['p95']:<4.1f}")
    for k in ("random", "cross", "same"):
        s = summary[k]
        print(f"\n{k}: best day {s['best_day']['most_common']} in {s['best_day']['share']:.0%} of draws, "
              f"worst day {s['worst_day']['most_common']} in {s['worst_day']['share']:.0%}; "
              f"net Sharpe positive in {(draws[k]['sharpe'] > 0).mean():.0%} of draws")
    print(f"\nSame-sector continuation vs cross-sector reverting, disjoint, drawn independently: "
          f"gross P&L corr {pair_summary['pnl_corr']['mean']:+.2f} "
          f"({pair_summary['pnl_corr']['p05']:+.2f} to {pair_summary['pnl_corr']['p95']:+.2f}); "
          f"their name weights correlate at {pair_summary['weights_corr']['mean']:+.2f} on an average day. "
          f"Same-sector reverting has the lower gross Sharpe in {pair_summary['share_same_lower']:.0%} "
          f"of paired draws.")

    scored = verdicts(summary, full, pair_summary)
    print("\nPredictions, scored:")
    for v in scored:
        print(f"  [{'held' if v['held'] else 'FAILED'}] {v['claim']}\n         measured: {v['measured']}")

    payload = {"settings": {"draws": N_DRAWS, "pairs_per_draw": PAIRS_PER_DRAW, "cost_bps": COST_BPS,
                            "zscore_window": ZSCORE_WINDOW, "seed": 0},
               "full_books": full, "draws": summary, "pairing": pair_summary,
               "share_net_positive": {k: float((v["sharpe"] > 0).mean()) for k, v in draws.items()},
               "verdicts": scored}
    with open(OUT, "w") as fh:
        json.dump(payload, fh, indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
