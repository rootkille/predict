"""Tests for the error-attribution engine."""
from predict import diagnose


def _rec(**overrides):
    rec = {
        "prediction": {"point_prediction": 734.0, "prob_up": 0.7},
        "features": {"horizon_sigma_pct": 0.46},
        "quality_report": {"feed": {"lagging": False, "lag_min": 0.5}},
        "quality_warnings": [],
        "news_velocity": {"burst": False},
    }
    rec.update(overrides)
    return rec


def _score(**overrides):
    s = {"actual": 734.0, "spot_at_analysis": 733.5, "actual_method": "direct feed",
         "residual_pct": 0.07, "in_85": True}
    s.update(overrides)
    return s


def test_clean_prediction_no_diagnosis(monkeypatch):
    # no systematic bias sources -> empty diagnosis
    import predict.scoring as scoring
    monkeypatch.setattr(scoring, "load_scorecard", lambda: [])
    causes = diagnose.diagnose(_score(), _rec())
    assert causes == []


def test_vol_underpriced_detected(monkeypatch):
    import predict.scoring as scoring
    monkeypatch.setattr(scoring, "load_scorecard", lambda: [])
    # spot 733.5, actual 741.5 -> realized ~1.09% vs sigma 0.46% => ratio > 1.6, outside 85
    s = _score(actual=741.5, in_85=False, residual_pct=0.68)
    causes = diagnose.diagnose(s, _rec())
    assert any(c["cause"] == "vol_underpriced" for c in causes)


def test_unpriced_news_attributed(monkeypatch):
    import predict.scoring as scoring
    monkeypatch.setattr(scoring, "load_scorecard", lambda: [])
    rec = _rec(news_velocity={"burst": True}, features={"horizon_sigma_pct": 2.0})
    s = _score(actual=745.0, in_85=False, residual_pct=1.5)  # realized ~1.6% vs sigma 2% -> no vol cause
    causes = diagnose.diagnose(s, rec)
    assert any(c["cause"] == "unpriced_news" for c in causes)


def test_stale_data_flagged(monkeypatch):
    import predict.scoring as scoring
    monkeypatch.setattr(scoring, "load_scorecard", lambda: [])
    rec = _rec(quality_report={"feed": {"lagging": True, "lag_min": 15.0}},
               features={"horizon_sigma_pct": 2.0})
    s = _score(actual=740.0, in_85=True, residual_pct=0.5, actual_method="direct feed")
    causes = diagnose.diagnose(s, rec)
    assert any(c["cause"] == "stale_data" for c in causes)


def test_bridge_suspect_discounts_grade():
    s = _score(actual_method="bridge via SPY")
    causes = diagnose.diagnose(s, _rec())
    assert any(c["cause"] == "bridge_suspect" for c in causes)


def test_systematic_bias_sign_pattern(monkeypatch):
    import predict.scoring as scoring
    # 5 recent residuals all positive, current one positive too
    monkeypatch.setattr(scoring, "load_scorecard",
                        lambda: [{"residual_pct": 0.3} for _ in range(5)])
    rec = _rec(features={"horizon_sigma_pct": 2.0})
    s = _score(actual=737.5, in_85=True, residual_pct=0.55)
    causes = diagnose.diagnose(s, rec)
    assert any(c["cause"] == "systematic_bias" for c in causes)


def test_coin_flip_when_unexplained(monkeypatch):
    import predict.scoring as scoring
    # isolate from the live scorecard: the bias branch reads it, and today's
    # real residuals are all same-sign (a flat up-tape), which would
    # legitimately fire systematic_bias and mask the coin_flip path under test
    monkeypatch.setattr(scoring, "load_scorecard", lambda: [])
    # moderate error, no vol/news/quality explanation available
    causes = diagnose.diagnose(
        _score(actual=735.2, in_85=True, residual_pct=0.23),
        _rec(features={"horizon_sigma_pct": 2.0}))
    assert any(c["cause"] == "coin_flip" for c in causes)


def test_summarize_picks_top_weight():
    causes = [{"cause": "a", "weight": 0.3, "evidence": "x"},
              {"cause": "b", "weight": 0.9, "evidence": "y"}]
    assert diagnose.summarize(causes).startswith("b")
    assert "clean" in diagnose.summarize([])
