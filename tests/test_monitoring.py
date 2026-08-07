"""Tests for Milestone 9 drift monitoring.

The key thing to prove isn't just "the code runs" — it's that the
drift check actually discriminates: an unshifted current batch should
NOT trigger, and a deliberately shifted one SHOULD. Both directions
are tested; a detector that always says "drifted" (or never does)
would pass a runs-without-error test but be worthless.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.monitoring.drift import run_drift_report, should_trigger_retrain, summarize_drift


def test_no_drift_on_resampled_same_distribution():
    rng = np.random.default_rng(0)
    reference = pd.DataFrame(
        {"amount": rng.normal(50, 10, 500), "count": rng.poisson(3, 500).astype(float)}
    )
    # current is a fresh draw from the SAME distribution, not a shifted one
    current = pd.DataFrame(
        {"amount": rng.normal(50, 10, 500), "count": rng.poisson(3, 500).astype(float)}
    )

    result = run_drift_report(reference, current, columns=["amount", "count"])
    summary = summarize_drift(result)

    assert summary.n_columns_checked == 2
    assert summary.share_drifted < 0.5
    assert not should_trigger_retrain(summary, share_threshold=0.3)


def test_drift_detected_on_deliberately_shifted_column():
    rng = np.random.default_rng(1)
    reference = pd.DataFrame(
        {"amount": rng.normal(50, 10, 500), "count": rng.poisson(3, 500).astype(float)}
    )
    current = pd.DataFrame(
        {
            # amount shifted by 5 standard deviations — unmistakable drift
            "amount": rng.normal(100, 10, 500),
            "count": rng.poisson(3, 500).astype(float),
        }
    )

    result = run_drift_report(reference, current, columns=["amount", "count"])
    summary = summarize_drift(result)

    assert "amount" in summary.drifted_columns
    assert summary.n_columns_drifted >= 1
    assert should_trigger_retrain(summary, share_threshold=0.3)


def test_run_drift_report_defaults_to_shared_numeric_columns():
    rng = np.random.default_rng(2)
    reference = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200), "cat": ["x"] * 200})
    current = pd.DataFrame({"a": rng.normal(size=200), "extra_col": rng.normal(size=200)})

    # only "a" is numeric and present in both — should not raise on the
    # mismatched column sets
    result = run_drift_report(reference, current)
    summary = summarize_drift(result)
    assert summary.n_columns_checked == 1
