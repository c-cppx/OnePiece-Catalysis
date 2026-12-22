import pandas as pd
import pytest

from onepiece.phase_diagrams import (
    h2o_h2_ratio_from_co2_conversion_percent,
    summarize_phase_conversion_window,
)


def interval(path, start, end, system="CuGa", source="normal500"):
    return {
        "system": system, "source_interval_table": source, "phase_set": "211",
        "phase_path": path,
        "ratio_start": h2o_h2_ratio_from_co2_conversion_percent(start),
        "ratio_end": h2o_h2_ratio_from_co2_conversion_percent(end),
    }


def test_shared_paths_and_different_sources_do_not_pool():
    rows = [interval("clean", .001, 5), interval("alloy", 5, 20),
            interval("clean", .001, 20, system="CuZn"),
            interval("clean", .001, 20, source="permod500")]
    summary, audit = summarize_phase_conversion_window(pd.DataFrame(rows))
    assert len(audit) == 3
    assert audit.covered_share_percent.tolist() == pytest.approx([100, 100, 100])
    clean = summary[summary.phase_path.eq("clean")]
    assert sorted(clean.co2_window_stable_share_percent) == pytest.approx([24.99624981249, 100, 100])


def test_reentrant_phase_sums_disjoint_intervals_without_filling_gap():
    summary, audit = summarize_phase_conversion_window(pd.DataFrame([
        interval("a", .001, 5), interval("b", 5, 10), interval("a", 10, 20),
    ]))
    a = summary[summary.phase_path.eq("a")].iloc[0]
    assert len(a.co2_window_intervals_percent) == 2
    assert a.co2_window_stable_width_percent_points == pytest.approx(14.999)
    assert audit.iloc[0].unassessed_share_percent == pytest.approx(0)


def test_overlapping_distinct_phases_fail():
    with pytest.raises(ValueError, match="Overlapping"):
        summarize_phase_conversion_window(pd.DataFrame([
            interval("a", .001, 20), interval("b", .001, 20),
        ]))


def test_source_display_truncation_is_unassessed_not_renormalized():
    summary, audit = summarize_phase_conversion_window(pd.DataFrame([
        interval("a", .001, 7.436478), interval("outside", 30, 40),
    ]))
    assert summary.iloc[0].co2_window_stable_share_percent < 38
    assert summary.iloc[1].co2_window_stable_share_percent == 0
    assert audit.iloc[0].unassessed_share_percent > 62


def test_exact_duplicate_interval_does_not_double_count():
    row = interval("a", .001, 20)
    summary, _ = summarize_phase_conversion_window(pd.DataFrame([row, row]))
    assert summary.iloc[0].co2_window_stable_share_percent == pytest.approx(100)
