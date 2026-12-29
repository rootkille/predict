"""The trade plan, the time-based ranges and the cost check on the main card."""
from datetime import date, datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from predict import plan, ranges, settings, signals

ET = ZoneInfo("America/New_York")
NOON = datetime(2026, 12, 28, 12, 10, tzinfo=ET)
CFG = settings.DEFAULTS["options"]
ROWS = [{"side": "call", "strike": 741.0, "bid": 0.85, "ask": 0.87},
        {"side": "put", "strike": 741.0, "bid": 0.55, "ask": 0.57}]


def chain(expiry="2026-12-28"):
    return {"expiry": expiry, "fetched_at": NOON.isoformat(), "rows": ROWS}


def look(start=160.0, close=390, price=741.0):
    return ranges.Outlook(price, 0.65, start, close)


# --- the measured table
def test_the_table_is_well_formed():
    t = ranges.table()
    n = len(ranges.NODES)
    for i in range(n):
        for j in range(n):
            assert (t["r85"][i][j] == 0) == (j <= i)
            assert t["r97"][i][j] >= t["r85"][i][j]
    for key in ("touch", "finish"):
        assert t[key + "_p"] == sorted(t[key + "_p"], reverse=True)
        assert all(row == sorted(row) and len(row) == len(t[key + "_p"]) for row in t[key])


def test_width_matches_the_table_at_its_own_marks_and_grows_with_time():
    t = ranges.table()
    assert ranges.width(t, "r85", 0, 390) == pytest.approx(t["r85"][0][7])
    assert ranges.width(t, "r85", 180, 300) == pytest.approx(t["r85"][3][5])
    w = [ranges.width(t, "r85", 0, m) for m in range(30, 391, 30)]
    assert w == sorted(w)


def test_less_time_left_means_a_narrower_range():
    a, b = look(60).ladder()[-1], look(330).ladder()[-1]
    assert a["by"] == b["by"] == "16:00" and a["points"] > b["points"] > 0


def test_ladder_drops_times_that_have_passed_or_are_too_close():
    assert [r["by"] for r in look(0).ladder()] == ["10:30", "12:00", "14:00", "16:00"]
    assert [r["by"] for r in look(145).ladder()] == ["14:00", "16:00"]
    assert look(380).ladder() == []
    assert [r["by"] for r in look(0, close=210).ladder()] == ["10:30", "12:00", "13:00"]


def test_chances_behave():
    k = look()
    assert k.chance_touch(741.0) == 1.0
    near, far = k.chance_touch(742.0), k.chance_touch(745.0)
    assert 1 > near > far > 0
    assert k.chance_finish(742.0, True) < near          # finishing is harder than touching
    up, down = k.chance_finish(740.0, True), k.chance_finish(740.0, False)
    assert up + down == pytest.approx(1.0) and up > 0.5
    assert look(0, close=210).chance_touch(742.0) is None   # never measured on half days


# --- its one input
def vix(monkeypatch, days):
    f = pd.DataFrame({"Close": [v for _, v in days]},
                     index=pd.DatetimeIndex([d for d, _ in days], tz=ET))
    monkeypatch.setattr(signals, "_bars", lambda *a: f)


def test_the_day_uses_the_prior_close_never_todays(monkeypatch):
    vix(monkeypatch, [("2026-12-24", 10.0), ("2026-12-28", 30.0)])
    assert ranges.day_sigma_pct(date(2026, 12, 28)) == pytest.approx(10 / 252 ** 0.5)


def test_an_old_or_missing_input_gives_no_range(monkeypatch):
    vix(monkeypatch, [("2026-12-01", 10.0)])
    assert ranges.day_sigma_pct(date(2026, 12, 28)) is None
    assert ranges.outlook("^XSP", 741.0, date(2026, 12, 28), NOON) is None
    vix(monkeypatch, [("2026-12-24", 10.0)])
    assert ranges.outlook("NVDA", 141.0, date(2026, 12, 28), NOON) is None
    assert ranges.outlook("^XSP", 741.0, date(2026, 12, 28), NOON).start == 160


# --- the plan
def test_a_skip_says_what_a_trade_needs_and_prices_both_sides():
    p = plan.build({}, None, 0.55, ["The forecast is too close to 50/50",
                                    "Volatility is too high"], 741.3, NOON, CFG, chain(), look())
    assert p["action"] == "SKIP" and "buy_limit" not in p
    assert "60%" in p["needs"][0] and "55% now" in p["needs"][0]
    assert p["needs"][1] == "This to clear: volatility is too high"
    call, put = p["cost_check"]
    assert call["break_even"] == pytest.approx(741.88, abs=0.01)   # ask plus commission
    assert put["break_even"] == pytest.approx(740.42, abs=0.01)
    assert 0 < call["chance"] < 0.5 and 0 < put["chance"] < 0.5


def test_no_cost_check_for_a_contract_that_does_not_expire_today():
    assert plan.cost_check(chain("2026-12-29"), 741.3, 130, NOON, look()) == []


def test_a_trade_repeats_the_tickets_numbers():
    tk = {"qty_affordable": 2,
          "bid": {"strike": 741.0, "expiry": "2026-12-28", "limit_x100": 86, "ask_x100": 87},
          "exit": {"take_profit": 744.0, "cut": 739.8, "out_by": "16:00", "tp_value_x100": 236,
                   "cut_value_x100": 26, "profit_x100": 147, "loss_x100": 63, "max_loss_x100": 88}}
    p = plan.build(tk, "CALL", 0.65, [], 741.0, NOON, CFG, chain(), look())
    assert (p["buy_limit"], p["never_above"], p["max_loss_usd"]) == (0.86, 0.87, 88)
    assert p["target"]["index"] == 744.0 and p["stop"]["index"] == 739.8
    assert p["target"]["chance"] < p["stop"]["chance"]             # the target is farther away
    assert [c["side"] for c in p["cost_check"]] == ["CALL"]


# --- the last-hour correction
def test_a_busy_hour_widens_and_a_quiet_one_narrows():
    t = ranges.table()
    usual = t["pace"]["typical"][3]
    f = [ranges.pace_factor(t, 180, usual * k) for k in (0.5, 1, 2)]
    assert f[0] < f[1] == pytest.approx(1.0) and f[1] < f[2]
    assert ranges.pace_factor(t, 180, usual * 50) == ranges.pace_factor(t, 180, usual * 3)
    assert ranges.pace_factor(t, 30, 5.0) == 1.0          # no full hour has passed yet
    assert ranges.pace_factor(t, 180, None) == 1.0


def test_a_half_missing_hour_is_not_read_as_a_quiet_one(monkeypatch):
    from predict import quality
    def bars(n):
        i = pd.date_range(end=NOON, periods=n, freq="min")
        return pd.DataFrame({"High": 742.0, "Low": 740.5}, index=i), "native"
    monkeypatch.setattr(quality, "effective_bars", lambda s: bars(20))
    assert ranges.last_hour_range("^XSP", NOON) is None
    monkeypatch.setattr(quality, "effective_bars", lambda s: bars(90))
    assert ranges.last_hour_range("^XSP", NOON) == 1.5


# --- Fed days
def test_a_fed_day_widens_only_what_runs_past_the_decision():
    plain, fed = look(0), ranges.Outlook(741.0, 0.65, 0.0, 390, None, True)
    a, b = plain.ladder(), fed.ladder()
    assert a[:3] == b[:3] and b[3]["points"] > a[3]["points"]
    late, late_fed = look(275), ranges.Outlook(741.0, 0.65, 275.0, 390, None, True)
    assert late_fed.ladder()[-1]["points"] > 1.9 * late.ladder()[-1]["points"]
    assert late_fed.chance_finish(744.0, True) > late.chance_finish(744.0, True)
    assert late_fed.chance_touch(744.0) > late.chance_touch(744.0)


def test_the_app_knows_fed_days_and_admits_when_it_does_not(monkeypatch):
    from predict import events
    assert events.fed_day(date(2027, 1, 27)) is True
    assert events.fed_day(date(2027, 1, 28)) is False and events.fed_day(date(2026, 12, 29)) is False
    assert events.fed_day(date(2028, 1, 26)) is None
    vix(monkeypatch, [("2027-01-26", 10.0)])
    at = datetime(2027, 1, 27, 9, 0, tzinfo=ET)
    assert ranges.outlook("^XSP", 741.0, date(2027, 1, 27), at).fed_unit
