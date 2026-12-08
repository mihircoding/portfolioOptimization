"""Checks on disjoint_study.py, which trades books of pairs that share no
names and reads the distribution across draws.

The result is a distribution, so what is checked is the machinery: that a
draw is a matching (every name once), that the cross draw has no
same-sector pair and the same draw nothing else, that a book's name weights
reproduce its gross return, that the mirror keeps the costs, and that the
average over every matching of a small universe is the full book exactly,
which is the symmetry the first prediction rests on.
"""
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from sleeves.statarb import disjoint_study as ds


@pytest.fixture
def small_universe():
    """Six names in two sectors of three, all fifteen pairs, 300 days."""
    rng = np.random.default_rng(11)
    idx = pd.bdate_range("2021-01-01", periods=300)
    names = ["A", "B", "C", "D", "E", "F"]
    sector = {n: ("Tech" if n in "ABC" else "Energy") for n in names}
    prices = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (len(idx), 6)), axis=0)),
                          index=idx, columns=names)
    rows = [{"a": a, "b": b, "beta": 1.0, "pvalue": 0.5, "same_sector": sector[a] == sector[b],
             "sector_a": sector[a], "sector_b": sector[b]} for a, b in combinations(names, 2)]
    scan = pd.DataFrame(rows)
    panels = ds.pair_panels(scan, prices)
    panels["names"] = prices.columns
    return scan, prices, panels, sector


def test_a_draw_is_a_matching_and_the_sector_draws_respect_the_sector(small_universe):
    scan, prices, panels, sector = small_universe
    rng = np.random.default_rng(0)
    names = list(prices.columns)
    index = ds.pair_index(scan)
    assert index[frozenset(("A", "B"))] == index[frozenset(("B", "A"))] == 0
    for _ in range(20):
        rows = ds.draw_random(rng, names, index)
        held = list(scan["a"].iloc[rows]) + list(scan["b"].iloc[rows])
        assert len(rows) == 3 and sorted(held) == names
        cross = ds.draw_cross(rng, names, index, sector)
        assert len(cross) == 3 and not scan["same_sector"].iloc[cross].any()
        same = ds.draw_same(rng, names, index, sector)
        # three names a sector: one pair each, one name left out, two pairs in all
        assert len(same) == 2 and scan["same_sector"].iloc[same].all()
        overlap = ds.draw_overlap(rng, len(scan), size=4)
        assert len(set(overlap)) == 4 and overlap.max() < len(scan)


def test_cross_draw_gives_up_when_no_matching_exists(small_universe):
    scan, prices, panels, _ = small_universe
    one_sector = {n: "Tech" for n in prices.columns}
    with pytest.raises(RuntimeError):
        ds.draw_cross(np.random.default_rng(0), list(prices.columns), ds.pair_index(scan),
                      one_sector, max_tries=50)


def test_name_weights_reproduce_the_gross_return(small_universe):
    scan, prices, panels, _ = small_universe
    rows = np.array([0, 10, 14])         # A/B, C/E, E/F: a name can be in two pairs here
    w = ds.name_weights_of(rows, scan, panels["lagged"], prices.columns)
    from_weights = (w * prices.pct_change().fillna(0.0)).sum(axis=1)
    book = panels["gross"].iloc[:, rows].mean(axis=1)
    assert (from_weights - book).abs().max() < 1e-12
    assert (w.abs().sum(axis=1) <= 1.0 + 1e-12).all() and w.abs().sum(axis=1).max() > 0


def test_rowwise_corr_matches_numpy_and_is_nan_on_a_flat_row():
    rng = np.random.default_rng(4)
    a, b = rng.normal(size=(5, 12)), rng.normal(size=(5, 12))
    a[2] = 0.0
    out = ds.rowwise_corr(a, b)
    for i in (0, 1, 3, 4):
        assert out[i] == pytest.approx(np.corrcoef(a[i], b[i])[0, 1])
    assert np.isnan(out[2])


def test_mirrored_book_is_the_negative_gross_with_the_same_costs(small_universe):
    scan, prices, panels, _ = small_universe
    rows = np.array([0, 10, 14])
    past = prices.pct_change(60).shift(1).to_numpy()
    reversal = pd.Series(np.random.default_rng(5).normal(size=len(prices)), index=prices.index)
    plain = ds.book_of(rows, panels, scan, past, reversal)
    flipped = ds.book_of(rows, panels, scan, past, reversal, mirrored=True)
    pd.testing.assert_series_equal(flipped["gross"], -plain["gross"])
    costs = plain["gross"] - plain["net"]
    assert (costs >= 0).all() and costs.sum() > 0
    assert ((flipped["gross"] - flipped["net"]) - costs).abs().max() < 1e-15
    pd.testing.assert_frame_equal(flipped["weights"], -plain["weights"])
    assert flipped["stats"]["corr_with_reversal_decile"] == pytest.approx(
        -plain["stats"]["corr_with_reversal_decile"])
    assert flipped["stats"]["pairs"] == 3 and flipped["stats"]["same_pairs"] == 2


def test_the_average_over_every_matching_is_the_full_book(small_universe):
    """Every pair sits in exactly 1/(n-1) of the perfect matchings of n names,
    so the mean of the matchings' books is the book of all the pairs."""
    scan, prices, panels, _ = small_universe
    index = ds.pair_index(scan)
    names = list(prices.columns)

    def matchings(rest):
        if not rest:
            yield []
            return
        first = rest[0]
        for j in range(1, len(rest)):
            for tail in matchings(rest[1:j] + rest[j + 1:]):
                yield [first, rest[j]] + tail

    all_books = []
    for order in matchings(names):
        rows = ds.matching_rows(order, index)
        assert len(rows) == 3
        all_books.append(panels["gross"].iloc[:, rows].mean(axis=1))
    assert len(all_books) == 15
    full = panels["gross"].mean(axis=1)
    assert (pd.concat(all_books, axis=1).mean(axis=1) - full).abs().max() < 1e-14


def test_summarise_reports_the_spread_and_the_most_common_day():
    frame = pd.DataFrame({"gross_sharpe": [0.1, 0.3, -0.2, 0.0],
                          "best_day": ["2025-04-09", "2025-04-09", "2024-11-06", "2025-04-09"],
                          "worst_day": ["2025-04-03"] * 4})
    s = ds.summarise(frame)
    assert s["draws"] == 4 and s["gross_sharpe"]["mean"] == pytest.approx(0.05)
    assert s["gross_sharpe"]["p05"] < s["gross_sharpe"]["p50"] < s["gross_sharpe"]["p95"]
    assert s["best_day"] == {"most_common": "2025-04-09", "share": 0.75}
    assert s["worst_day"]["share"] == 1.0
