"""The paper-only 3:30 PM signal."""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from predict import data, lateday, optionflow, ranges, scoring, ticket
from predict.app import scheduler_due

ET = ZoneInfo("America/New_York")
DAY = "2026-12-29"
AT = datetime(2026, 12, 29, 15, 31, 20, tzinfo=ET)


def rows(side, short, bid, ask, long_, lbid, lask):
    return [{"side": side, "strike": short, "bid": bid, "ask": ask},
            {"side": side, "strike": long_, "bid": lbid, "ask": lask}]


def chain(r, expiry=DAY):
    return {"expiry": expiry, "fetched_at": AT.isoformat(), "rows": r}


@pytest.fixture
def desk(monkeypatch, tmp_path):
    """A working 15:31 with the forecast and the option prices under control."""
    monkeypatch.setattr(lateday, "BOOK_FILE", tmp_path / "lateday.json")
    monkeypatch.setattr(ranges, "day_sigma_pct", lambda d: 0.65)
    monkeypatch.setattr(ticket, "_live_spot", lambda s, f, now=None: (742.0, "live"))
    spy = pd.DataFrame({"c": [738.6]}, index=[AT])
    monkeypatch.setattr(lateday, "live_inputs", lambda now: ({"SPY": spy}, None))
    monkeypatch.setattr(lateday, "features", lambda b, v, fill=False: pd.DataFrame({"x": [0]}, index=[AT.date()]))

    monkeypatch.setattr(optionflow, "live_inputs", lambda now: pd.Series({"x": 0.0}))

    def run(p, chains, q=.5):
        monkeypatch.setattr(optionflow, "predict", lambda row, blend: q)
        monkeypatch.setattr(lateday, "predict", lambda row: p)
        monkeypatch.setattr(data, "fetch_chain_slice", lambda s, spot, b=None: chains.get(s))
        return lateday.record(AT)
    return run


# 0.5 sigma of the last half hour is 0.67 points, so up from 738.6 sells the 737 put
PUTS = {"SPY": chain(rows("put", 737, .20, .22, 734, .02, .03))}


def test_an_up_call_sells_puts_below_at_the_bid_and_buys_at_the_ask(desk):
    r = desk(.60, PUTS)
    t = r["trades"][0]
    assert (r["call"], t["side"], t["short"], t["long"]) == ("up", "put", 737, 734)
    assert t["credit"] == .17 and t["mid_credit"] == pytest.approx(.185)
    assert t["max_loss_usd"] == pytest.approx(284.30) and t["status"] == "open"
    assert r["trades"][1]["status"] == "no quote"          # ^XSP had no chain


def test_a_down_call_sells_calls_above(desk):
    t = desk(.40, {"SPY": chain(rows("call", 740, .20, .22, 743, .02, .03))})["trades"][0]
    assert (t["side"], t["short"], t["long"]) == ("call", 740, 743)


def test_close_to_even_is_recorded_as_no_call(desk):
    r = desk(.54, PUTS)
    assert r["call"] == "none" and r["trades"] == [] and r["prob_up"] == .54


def test_a_gap_that_eats_the_credit_is_not_a_trade(desk):
    t = desk(.60, {"SPY": chain(rows("put", 737, .05, .15, 734, .0, .06))})["trades"][0]
    assert t["status"] == "no credit"


def test_tomorrows_contract_is_never_used(desk):
    assert desk(.60, {"SPY": chain(PUTS["SPY"]["rows"], "2026-12-30")})["trades"][0]["status"] == "no quote"


def test_once_a_day_and_only_inside_the_window(desk):
    assert desk(.60, PUTS) and desk(.40, PUTS) is None
    assert len(lateday.book()) == 1 and lateday.book()[0]["call"] == "up"
    for t in (AT.replace(minute=30), AT.replace(minute=41), AT.replace(year=2026, month=12, day=24)):
        assert lateday.record(t) is None


def test_a_failure_is_written_down_not_hidden(desk, monkeypatch):
    def boom(now):
        raise ValueError("SPY prices stop at 14:45")
    monkeypatch.setattr(lateday, "live_inputs", boom)
    r = lateday.record(AT)
    assert r["call"] == "error" and "14:45" in r["error"]
    assert lateday.summary(AT)["missed"] == 1


@pytest.mark.parametrize("close,pnl", [(738.0, 15.70), (736.5, -34.30), (700.0, -284.30)])
def test_settlement(desk, monkeypatch, close, pnl):
    desk(.60, PUTS)
    monkeypatch.setattr(scoring, "_daily_close", lambda s, t: close)
    assert lateday.grade(AT) == 0                          # not before the official close
    assert lateday.grade(AT.replace(hour=16, minute=20)) == 1
    t = lateday.book()[0]["trades"][0]
    assert t["status"] == "closed" and t["pnl_usd"] == pytest.approx(pnl)
    assert lateday.grade(AT.replace(hour=17)) == 0         # settled once
    m = lateday.summary(AT)["markets"][0]
    assert m["n"] == 1 and m["avg_usd"] == pytest.approx(pnl) and m["label"] == "Not proven"


def test_a_day_the_app_was_off_is_marked_missed(monkeypatch, tmp_path):
    monkeypatch.setattr(lateday, "BOOK_FILE", tmp_path / "b.json")
    lateday.grade(AT.replace(hour=16, minute=25))
    assert lateday.book() == []                                 # the record has not begun
    lateday._add({"date": "2026-12-23", "call": "none", "trades": []})
    lateday.grade(datetime(2026, 12, 24, 16, 25, tzinfo=ET))    # half day: never tested
    assert len(lateday.book()) == 1
    lateday.grade(AT.replace(hour=16, minute=25))
    assert lateday.book()[1]["call"] == "missed"


def test_the_verdict_needs_a_hundred_trades(monkeypatch, tmp_path):
    monkeypatch.setattr(lateday, "BOOK_FILE", tmp_path / "b.json")
    def fill(n, pnl):
        lateday.atomicio.write_json(lateday.BOOK_FILE, [
            {"date": f"d{i}", "call": "up", "trades": [{"symbol": "SPY", "status": "closed", "pnl_usd": pnl(i)}]}
            for i in range(n)])
        return lateday.summary(AT)["markets"][0]["label"]
    assert fill(99, lambda i: 10 + i % 3) == "Not proven"
    assert fill(100, lambda i: 10 + i % 3) == "Promising"
    assert fill(100, lambda i: -10 - i % 3) == "Did not work"
    assert fill(100, lambda i: 300 if i % 2 else -298) == "Not proven"


def test_the_model_file_is_complete():
    m = lateday.model()
    n = len(m["features"])
    assert n == len(m["mean"]) == len(m["scale"]) == len(m["logit"]["w"]) == len(m["ridge"]["w"])
    assert len(m["boost"]["trees"]) == 80 and len(m["trees"]) == 400
    typical = pd.Series(m["mean"], index=m["features"])
    assert .4 < lateday.predict(typical) < .6
    typical["vix"] = float("nan")
    with pytest.raises(ValueError, match="vix"):
        lateday.predict(typical)


def test_nothing_after_1530_can_reach_the_inputs():
    i = pd.date_range("2026-01-02 04:00", "2026-12-29 19:45", freq="15min", tz=ET)
    i = i[(i.dayofweek < 5) & (i.hour >= 4) & (i.hour < 20)]
    base = pd.DataFrame({"o": 100.0, "h": 100.5, "l": 99.5, "c": 100.0, "v": 2e5}, index=i)
    base["c"] += (pd.Series(range(len(i)), index=i) * 7919 % 101) / 100
    vix = pd.Series(15.0, index=sorted(set(i.date)))
    later = base.copy()
    cut = i >= pd.Timestamp("2026-12-29 15:30", tz=ET)
    later.loc[cut, ["o", "h", "l", "c"]] = 500.0
    a, b = (lateday.features({s: x for s in lateday.SYMBOLS}, vix, fill=True).iloc[-1] for x in (base, later))
    pd.testing.assert_series_equal(a, b)
    live = base[~cut]
    c = lateday.features({s: live for s in lateday.SYMBOLS}, vix, fill=True).iloc[-1]
    pd.testing.assert_series_equal(a, c)


def test_yahoo_only_fills_the_newest_bars():
    i = pd.date_range("2026-12-29 14:30", periods=4, freq="15min", tz=ET)
    old, new = pd.DataFrame({"c": 1.0}, index=i), pd.DataFrame({"c": 2.0}, index=i)
    out = lateday.join(old, new, AT - timedelta(minutes=16))   # ready at 15:15:20
    assert list(out["c"]) == [1, 1, 1, 2]


def test_the_schedule():
    def jobs(h, m, last=None):
        return dict(scheduler_due(datetime(2026, 12, 29, h, m, tzinfo=ET), last or {}))
    assert "late" not in jobs(15, 30) and "late" in jobs(15, 31) and "late" not in jobs(15, 41)
    assert "late" not in jobs(15, 32, {"late": DAY})
    assert "lategrade" not in jobs(16, 19) and "lategrade" in jobs(16, 20)


def test_a_blank_close_is_not_a_price(desk, monkeypatch):
    import yfinance as yf
    blank = pd.DataFrame({"Close": [float("nan")]}, index=[pd.Timestamp(DAY, tz=ET)])
    monkeypatch.setattr(yf, "Ticker", lambda s: type("T", (), {"history": lambda self, **k: blank})())
    evening = AT.replace(hour=16, minute=0, second=0)
    assert scoring._daily_close("SPY", evening) is None
    desk(.60, PUTS)
    monkeypatch.setattr(scoring, "actual_price_at", lambda s, t: (None, "unavailable"))
    assert lateday.grade(AT.replace(hour=16, minute=25)) == 0
    assert lateday.book()[0]["trades"][0]["status"] == "open"      # tried again next time


# --- the version with option activity
def test_both_versions_trade_at_the_same_quotes_and_settle_apart(desk, monkeypatch):
    asked = []
    both = {"SPY": chain(PUTS["SPY"]["rows"] + rows("call", 740, .20, .22, 743, .02, .03))}
    r = desk(.60, both, q=.40)
    assert (r["call"], r["options"]["call"]) == ("up", "down")
    monkeypatch.setattr(data, "fetch_chain_slice", lambda s, spot, b=None: asked.append(s) or both.get(s))
    lateday.BOOK_FILE.unlink()
    lateday.record(AT)
    assert asked == ["SPY", "^XSP"]                        # one quote each, shared
    monkeypatch.setattr(scoring, "_daily_close", lambda s, t: 741.0)
    assert lateday.grade(AT.replace(hour=16, minute=20)) == 1
    s = lateday.summary(AT)
    assert s["markets"][0]["avg_usd"] == pytest.approx(15.70)
    assert s["options"][0]["avg_usd"] == pytest.approx(-84.30)


def test_an_option_failure_leaves_the_first_version_alone(desk, monkeypatch):
    def boom(now):
        raise ValueError("too few option trades")
    monkeypatch.setattr(optionflow, "live_inputs", boom)
    r = desk(.60, PUTS)
    assert r["call"] == "up" and r["trades"][0]["status"] == "open"
    assert r["options"]["call"] == "error" and "too few" in r["options"]["error"]
    assert lateday.summary(AT)["options"][0]["n"] == 0


def option_bars(extra=()):
    r = [(s, float(k), m, 1.0, 1.1, 100 + k - 730) for s in "CP" for k in range(733, 746)
         for m in range(570, 915, 15)]
    return pd.DataFrame(r + list(extra), columns=["side", "strike", "m", "o", "c", "v"])


def test_option_inputs_ignore_later_trades_and_far_strikes():
    base = optionflow.day_inputs(option_bars(), 739.2)
    noise = [("C", 739.0, 915, 9.0, 9.9, 1e6), ("P", 739.0, 945, 9.0, 9.9, 1e6), ("C", 750.0, 900, 9.0, 9.9, 1e6)]
    assert optionflow.day_inputs(option_bars(noise), 739.2) == base
    assert optionflow.day_inputs(option_bars(), float("nan")) is None


def test_the_option_model_file_is_complete():
    m = optionflow.model()
    assert m["features"][0] == "blend" and len(m["trees"]) == 200
    assert len(m["features"]) == len(m["mean"]) == len(m["scale"]) == len(m["logit"]["w"])
    row = pd.Series(m["mean"], index=m["features"]).drop("blend")
    assert .4 < optionflow.predict(row, .5) < .6
    row["skew"] = float("nan")
    with pytest.raises(ValueError, match="skew"):
        optionflow.predict(row, .5)
