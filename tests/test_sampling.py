"""Conditional multi-sample: the resample trigger is derived from the verdict
thresholds (no free knob), and aggregation collapses sampled reads into one
canonical prediction plus a measured spread."""
import pytest

from predict import sampling

DEFAULT_CFG = {"call_min_prob": 0.60, "put_max_prob": 0.40}


# ---------------------------------------------------------------- trigger

def test_resample_margin_is_derived_not_tuned():
    # quarter of the coin-flip band width; scales with the band
    assert sampling.resample_margin(DEFAULT_CFG) == pytest.approx(0.05)
    wide = {"call_min_prob": 0.70, "put_max_prob": 0.30}
    assert sampling.resample_margin(wide) == pytest.approx(0.10)


def test_resample_fires_near_boundaries():
    assert sampling.should_resample(0.60, DEFAULT_CFG) is True   # on CALL edge
    assert sampling.should_resample(0.63, DEFAULT_CFG) is True   # within margin
    assert sampling.should_resample(0.40, DEFAULT_CFG) is True   # on PUT edge
    assert sampling.should_resample(0.37, DEFAULT_CFG) is True


def test_no_resample_when_decisive():
    assert sampling.should_resample(0.70, DEFAULT_CFG) is False  # clear CALL
    assert sampling.should_resample(0.30, DEFAULT_CFG) is False  # clear PUT
    assert sampling.should_resample(0.66, DEFAULT_CFG) is False  # past margin


def test_no_resample_deep_coinflip():
    # verdict is SKIP regardless of the draw — re-reading cannot change the
    # category, so it pays one sample
    assert sampling.should_resample(0.50, DEFAULT_CFG) is False


# ---------------------------------------------------------------- aggregation

def test_aggregate_picks_median_read_and_spread():
    reads = [{"prob_up": 0.58}, {"prob_up": 0.62}, {"prob_up": 0.60}]
    agg = sampling.aggregate_reads(reads)
    assert agg["median"] == pytest.approx(0.60)
    assert agg["spread"] == pytest.approx(0.04)
    assert agg["canonical"]["prob_up"] == 0.60   # nearest the median


def test_aggregate_filters_unparsed_reads():
    reads = [{"prob_up": 0.55}, {"direction": "up"}, {"prob_up": 0.65}]
    agg = sampling.aggregate_reads(reads)
    assert agg["probs"] == [0.55, 0.65]
    assert agg["spread"] == pytest.approx(0.10)


def test_aggregate_all_unparsed_is_safe():
    agg = sampling.aggregate_reads([{"direction": "up"}])
    assert agg["canonical"] is None
    assert agg["spread"] is None
    assert agg["probs"] == []
