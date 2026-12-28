"""The bot as the app runs it — signalbot/run.py and its settings plumbing.

The question these tests exist for is narrow and it is the dangerous one:
**can this code send a Telegram message to a real chat without the operator
having asked it to?** The answer has to be no, twice over — `enabled` has to
be on AND `notify` has to be on — and the test suite has to prove both gates
independently, because a single test that turns both on proves neither.

Every test here records sends rather than making them: `telegram.send` is
patched to a list, so a regression that wires the sender up when it should be
a dry run fails the test instead of paging a real phone.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from predict import settings, telegram
from predict.signalbot import config as cfg_mod
from predict.signalbot import run, store
from predict.signalbot.config import ConfigError

ET = ZoneInfo("America/New_York")
DAY = "2026-12-29"                       # a Tuesday, and not a holiday


# ------------------------------------------------------------------ fixtures


@pytest.fixture
def settings_file(tmp_path, monkeypatch):
    """A settings.json of the test's own, never the app's."""
    p = tmp_path / "settings.json"
    monkeypatch.setattr(settings, "SETTINGS_FILE", p)
    return p


@pytest.fixture
def db(tmp_path, monkeypatch):
    """The bot's own SQLite, never the live predictions/ directory."""
    monkeypatch.setattr(store, "DB_FILE", tmp_path / "signalbot.db")
    return store


@pytest.fixture
def sent(monkeypatch):
    """Every Telegram send becomes a line in this list."""
    out: list[tuple] = []
    monkeypatch.setattr(telegram, "send",
                        lambda text, chat_id=None, **kw: out.append((chat_id, text)) or True)
    return out


class Feed:
    """The smallest provider that lets a beat run: a trading day, an opening
    range, and a quote. No prices are interesting here."""

    def __init__(self, *, trading_day=True):
        self.trading_day = trading_day
        self.now = datetime.combine(datetime(2026, 12, 28).date(),
                                    datetime.min.time()).replace(
            hour=9, minute=30, tzinfo=ET)

    def is_trading_day(self, when):
        return self.trading_day

    def is_open(self, when=None):
        return self.trading_day

    def range_bars(self, start, minutes):
        return [(self.now, 736.0, 739.0)]

    def quote(self):
        return {"last": 737.2, "bid": None, "ask": None,
                "ts": datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds"),
                "source": "test"}

    def candles(self, minutes=5, bars=40):
        return []

    def prev_close(self):
        return 734.1

    def vix1d(self):
        return 13.0, "VIX1D"


def at(hhmm: str, day: str = DAY) -> datetime:
    h, m = (int(x) for x in hhmm.split(":"))
    y, mo, d = (int(x) for x in day.split("-"))
    return datetime(y, mo, d, h, m, tzinfo=ET)


@pytest.fixture
def on():
    """Settings with the bot switched on and the dry run still in place."""
    return {"enabled": True, "notify": False}


# ------------------------------------------------------------------ the gates


def test_an_off_bot_does_nothing_at_all(db, sent, on):
    """`enabled` off is the default on a fresh install, and it has to mean
    off: no day row, no state, no message, no Telegram call."""
    st = dict(on, enabled=False)
    assert run.tick(at("10:05"), feed=Feed(), settings=st) == []
    assert store.state_for(DAY) is None
    assert sent == []


def test_enabled_but_not_notify_builds_messages_and_sends_none(db, sent, on):
    """The dry run. The bot runs its day, records the day, and the messages
    go to the log — not to a phone. This is the state a first day of a new
    engine should be in, and it is the default even with `enabled` on."""
    lines = run.tick(at("10:05"), feed=Feed(), settings=on)
    assert store.state_for(DAY) is not None       # the day really did open
    assert sent == []                             # and nothing was said out loud


def test_both_switches_are_needed_before_anything_is_sent(db, sent, on, monkeypatch):
    """Each gate on its own. Turning one on and not the other must be silent —
    a test that switched both on would prove neither."""
    monkeypatch.setattr(settings, "tg_default_chat", lambda: "TESTCHAT")
    assert run.tick(at("10:05"), feed=Feed(), settings=dict(on, notify=False))
    assert sent == [], "notify off still sent"

    run.tick(at("10:06"), feed=Feed(), settings=dict(on, notify=True))
    # by now the day is open and the entry window is live; if a message was
    # produced at all it went to TESTCHAT and nowhere else
    for chat_id, _text in sent:
        assert chat_id == "TESTCHAT"


def test_no_chat_means_no_sender_rather_than_a_broadcast(db, sent, on, monkeypatch):
    """With notify on but no chat configured the bot must go quiet, not pick a
    chat up from somewhere else."""
    monkeypatch.setattr(settings, "tg_default_chat", lambda: "")
    run.tick(at("10:05"), feed=Feed(), settings=dict(on, notify=True))
    assert sent == []


def test_sender_for_posts_to_the_chat_it_was_given(sent):
    fn = run.sender_for("TESTCHAT")
    assert fn is not None
    fn("hello", "ENTRY")
    assert sent == [("TESTCHAT", "hello")]


def test_sender_for_no_chat_is_none(sent):
    assert run.sender_for(None) is None
    assert run.sender_for("") is None


# ------------------------------------------------------------------- the day


def test_a_holiday_opens_no_day_and_says_nothing_to_anyone(db, sent, on):
    """§10 test 8. A closed market is not a slow market: there is nothing to
    open, so there should be no row to find afterwards either.

    The one line it does return is for the container log, not for the trader —
    "why did the bot do nothing today" is otherwise unanswerable without
    reading the calendar. It never reaches a sender."""
    lines = run.tick(at("10:05"), feed=Feed(trading_day=False), settings=on)
    assert lines == [f"[signalbot] {DAY}: no trading day"]
    assert store.state_for(DAY) is None
    assert sent == []


def test_the_day_opens_once_and_a_second_beat_resumes_it(db, sent, on):
    """pre_open runs on every beat, which is what makes a restart mid-day
    resume rather than re-open. The second beat must not raise and must not
    overwrite the levels the first one set."""
    feed = Feed()
    run.tick(at("10:00"), feed=feed, settings=on)
    first = store.trade_for(DAY)
    run.tick(at("10:01"), feed=feed, settings=on)
    assert store.trade_for(DAY)["put_level"] == first["put_level"]


def test_a_threshold_that_cannot_run_stops_the_beat(db, on):
    """A time string that only fails to parse at 09:59 costs the whole day, so
    build() refuses at the top instead. The thread catches this and tries
    again next beat — fixing settings.json is enough to resume."""
    with pytest.raises(ConfigError):
        run.tick(at("10:05"), feed=Feed(),
                 settings=dict(on, entry_start="not-a-time"))


# ------------------------------------------------------------------- status


def test_status_reports_the_switches_and_the_day(db, on, monkeypatch):
    monkeypatch.setattr(settings, "tg_default_chat", lambda: "TESTCHAT")
    run.tick(at("10:00"), feed=Feed(), settings=on)
    # status() reads settings itself, so patch the whole section
    import predict.signalbot.run as r
    monkeypatch.setattr("predict.settings.signalbot", lambda: on)
    st = r.status(at("10:05"))
    assert st["enabled"] is True
    assert st["notify"] is False
    assert st["paper_only"] is True
    assert st["date"] == DAY
    assert st["state"] is not None


def test_status_reads_the_section_it_was_given(db, on):
    """status() takes settings for the same reason tick() does. Without it the
    only way to ask what a proposed section would resolve to is to write it to
    settings.json first — which is how a dry run stops being one."""
    st = run.status(at("10:05"), settings=dict(on, stop_pct=-25.0))
    assert st["enabled"] is True
    assert st["config"]["stop_pct"] == -25.0


def test_status_carries_no_secret(db, on, monkeypatch):
    """The endpoint is behind the API token, but a token is not a reason to
    put a bot token in a payload it can be read from."""
    monkeypatch.setattr(settings, "tg_default_chat", lambda: "TESTCHAT")
    monkeypatch.setattr("predict.settings.signalbot", lambda: on)
    blob = repr(run.status())
    assert "bot_token" not in blob
    assert "TESTCHAT" not in blob


def test_the_recent_log_is_capped(db, on):
    """The cap is a literal here, not run.RECENT: a test that reads the constant
    it is meant to bound passes whatever the constant is set to."""
    for i in range(run.RECENT + 25):
        run._log(f"line {i}")
    assert len(run.recent()) == 40
    assert run.recent()[-1]["line"] == "line 64"


# ---------------------------------------------------------- settings plumbing


def test_the_signalbot_section_carries_the_thresholds(settings_file):
    """One copy of the thresholds, in signalbot.config, spliced into DEFAULTS.
    If this drifts the Settings page shows numbers the bot does not use."""
    st = settings.load()
    assert st["signalbot"]["stop_pct"] == cfg_mod.DEFAULTS["stop_pct"]
    assert st["signalbot"]["confirm_candles"] == cfg_mod.DEFAULTS["confirm_candles"]
    assert st["signalbot"]["enabled"] is False
    assert st["signalbot"]["notify"] is False


def test_a_switch_can_be_flipped_without_wiping_the_thresholds(settings_file):
    settings.save({"signalbot": {"enabled": True}})
    st = settings.load()
    assert st["signalbot"]["enabled"] is True
    assert st["signalbot"]["stop_pct"] == cfg_mod.DEFAULTS["stop_pct"]


def test_the_thresholds_survive_a_round_trip_through_build(settings_file):
    """The section settings.json holds has to be something build() accepts,
    or every edited threshold is a ConfigError at the next beat."""
    settings.save({"signalbot": {"max_chase_points": 1.5}})
    cfg, switches = cfg_mod.from_settings(settings.signalbot())
    assert cfg.max_chase_points == 1.5
    assert switches == {"enabled": False, "notify": False}


def test_from_settings_splits_switches_from_thresholds():
    cfg, sw = cfg_mod.from_settings({"enabled": True, "notify": True,
                                     "max_spread_usd": 0.05})
    assert sw == {"enabled": True, "notify": True}
    assert cfg.max_spread_usd == 0.05
    # the switches are not thresholds and must not be validated as if they were
    assert "enabled" not in cfg.as_dict()


def test_from_settings_with_nothing_is_off_and_silent():
    cfg, sw = cfg_mod.from_settings(None)
    assert sw == {"enabled": False, "notify": False}
    assert cfg.mode == "paper"
    # an empty section is the same answer as no section: a settings.json that
    # names the bot but says nothing about it must not switch it on
    cfg, sw = cfg_mod.from_settings({})
    assert sw == {"enabled": False, "notify": False}


def test_a_truthy_switch_becomes_a_real_boolean():
    """/api/signalbot serialises these. A 1 from a hand-edited settings.json
    would reach the page as 1 and read as "not on" to anything strict about it,
    so the switch is normalised at the door rather than at every use."""
    _cfg, sw = cfg_mod.from_settings({"enabled": 1, "notify": ""})
    assert sw == {"enabled": True, "notify": False}
    assert all(isinstance(v, bool) for v in sw.values())


def test_supplied_names_what_the_trader_set_and_not_the_spec_defaults(settings_file):
    """Config.supplied is the only way an operator can see, from the status
    page, which thresholds are theirs.

    settings.save() persists the whole merged state, so the section read back
    out of settings.json carries every threshold whether or not anyone typed
    it. That rules out the obvious implementation — "whichever keys the file
    had" — because the file always has all of them. The comparison has to be
    by value."""
    settings.save({"signalbot": {"stop_pct": -25.0}})

    st = settings.signalbot()
    # every threshold is present in the file's view; nothing marks the one line
    assert set(st) - set(cfg_mod.SWITCHES) == set(cfg_mod.DEFAULTS)
    assert st["stop_pct"] == -25.0
    assert st["target_pct"] == cfg_mod.DEFAULTS["target_pct"]

    cfg, _sw = cfg_mod.from_settings(st)
    assert cfg.supplied == ["stop_pct"]


def test_a_threshold_typed_back_to_the_spec_value_is_not_supplied():
    """The other half of the same decision, and the one an origin-based list
    gets wrong. An operator who opens settings.json and retypes the stop that
    is already there has changed nothing; the status page must not start
    claiming it as theirs."""
    cfg, _sw = cfg_mod.from_settings({"stop_pct": -30.0, "target_pct": 40.0})
    assert cfg.get("stop_pct") == -30.0
    assert cfg.supplied == []


def test_the_manual_levels_are_not_writable(settings_file):
    """They default to null and _type_ok has no type for null, so a write
    through the API would be dropped rather than stored. Left out of WRITABLE
    so that is a fact about the whitelist rather than a silent no-op."""
    assert "manual_put_level" not in settings.WRITABLE["signalbot"]
    settings.save({"signalbot": {"manual_put_level": 735.5}})
    assert settings.load()["signalbot"].get("manual_put_level") is None