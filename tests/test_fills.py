"""Per-user fill tracking + live exit watch (fills.py).

Self-contained fixtures (no conftest in this repo): settings_file /
paper_file / db_file each monkeypatch the module-level path constant, so
every test runs against tmp files and no test touches the real store.

Contract under test:
  - commands are parsed leniently on connectors, strictly on what matters
    (a fill without a price is a REJECT, never a guess);
  - each trader is tracked under their own Telegram identity; their sell/cut
    numbers use THEIR strike's solved delta when the chain allows it, and
    the labelled ATM 0.5 fallback otherwise — an OTM fill never inherits
    the ATM basis;
  - P&L is REFERENCE (system exit value − their real entry) until they
    report `sell`; then REALIZED at their price;
  - the poller is offset-acked and persisted (restart never reprocesses)
    and skips commands older than 24h (a bot that was down must not act on
    them as fresh);
  - settlement pushes are deduped cross-process (claim_push): the live
    watch and the :00/:30 score pass push exactly once;
  - nothing here ever raises into the server or the scheduler.
"""
import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from predict import data, fills, options, settings


@pytest.fixture(autouse=True)
def _no_chain_network(monkeypatch):
    """No test reaches Yahoo: the chain is an enhancement, and the delta
    fallback path is the default in tests."""
    monkeypatch.setattr(data, "fetch_chain_slice", lambda *a, **k: None)


@pytest.fixture
def settings_file(tmp_path, monkeypatch):
    p = tmp_path / "settings.json"
    monkeypatch.setattr(settings, "SETTINGS_FILE", p)
    return p


@pytest.fixture
def paper_file(tmp_path, monkeypatch):
    p = tmp_path / "paper_positions.json"
    monkeypatch.setattr(options, "PAPER_FILE", p)
    return p


@pytest.fixture
def db_file(tmp_path, monkeypatch):
    p = tmp_path / "user_fills.db"
    monkeypatch.setattr(fills, "DB_FILE", p)
    return p


USER = {"chat_id": "111", "from_id": "222", "from_name": "alice"}
OTHER = {"chat_id": "333", "from_id": "444", "from_name": "bob"}


def _pos(side="CALL", strike=742.0, spot=742.0, sigma=0.75,
         target="2026-12-28T10:30:00-05:00",
         created="2026-12-28T10:00:00"):
    return {"side": side, "symbol": "^XSP", "strike": strike, "status": "open",
            "spot": spot, "sigma_pct": sigma, "target_et": target,
            "created_at": created, "opened_at": created, "premium": 2.08,
            "cost_pct": 20.0, "exit_target": 747.57, "exit_stop": 739.87}


def _write_pos(paper_file, *positions):
    paper_file.write_text(json.dumps({"positions": list(positions)}))


# ---------------------------------------------------------------- parser

def test_parse_fill_grammar():
    c = fills.parse("fill CALL 744 @1.75 3ct")
    assert c["cmd"] == "fill" and c["side"] == "call"
    assert c["strike"] == 744.0 and c["entry"] == 1.75 and c["ct"] == 3
    c = fills.parse("Sold put 740 @0.95")
    assert c["cmd"] == "sell" and c["side"] == "put"
    assert c["exit"] == 0.95
    # no count stated -> no count reported. Defaulting it to 1 made an
    # unqualified "sell" mean "sell one of the four I hold".
    assert "ct" not in c
    c = fills.parse("/fill CALL 744 @1.75 x2")   # group privacy-mode form
    assert c["cmd"] == "fill" and c["ct"] == 2
    c = fills.parse("fill ^SPY CALL 500 @2.50 2ct")
    assert c["symbol"] == "^SPY" and c["strike"] == 500.0
    assert fills.parse("pos")["cmd"] == "pos"
    assert fills.parse("positions")["cmd"] == "pos"
    assert fills.parse("")["cmd"] == "help"
    assert fills.parse("help")["cmd"] == "help"
    assert fills.parse("what commands?")["cmd"] == "help"


def test_parse_rejects_missing_or_bogus_price():
    c = fills.parse("fill CALL 744")
    assert c["cmd"] == "reject" and "no price" in c["why"]
    c = fills.parse("sell CALL 744")
    assert c["cmd"] == "reject" and "no price" in c["why"]


def test_parse_price_wants_decimals_or_under_50():
    # an integer >= 50 is a strike, never a price: "fill CALL 744 @744"
    # has no price-shaped number -> reject, not a $744/share guess
    c = fills.parse("fill CALL 744 744")
    assert c["cmd"] == "reject"


# ---------------------------------------------------------------- numbers

def test_user_numbers_atm_basis_and_strike_delta():
    pos = _pos()
    n = fills.user_numbers(pos, 1.75)               # no chain delta -> ATM basis
    assert n["atm_basis"] is True and n["delta"] == 0.5
    assert n["gain"] == pytest.approx(0.5 * 0.0075 * 742.0)   # 2.7825
    assert n["sell"] == pytest.approx(1.75 + 2.7825)
    assert n["cut"] == pytest.approx(1.75 - 0.4 * 2.7825)
    n = fills.user_numbers(pos, 1.18, delta=0.37)   # OTM fill: its own delta
    assert n["atm_basis"] is False and n["delta"] == 0.37
    assert n["gain"] == pytest.approx(0.37 * 0.0075 * 742.0)
    assert fills.user_numbers({"spot": None}, 1.0) is None
    assert fills.user_numbers({"spot": 742.0}, 1.0) is None   # no sigma


def test_strike_delta_solved_from_mid():
    chain = {"expiry": "2026-12-28", "rows": [
        {"strike": 744.0, "side": "call", "bid": 1.15, "ask": 1.25, "iv": 5.0}]}
    now = datetime(2026, 12, 24, 15, 0, tzinfo=options.ET)
    d = options.strike_delta(chain, 742.0, "call", 744.0, now=now)
    assert d is not None and 0.2 < d < 0.5          # OTM: under the ATM 0.5
    assert options.strike_delta(None, 742.0, "call", 744.0) is None
    assert options.strike_delta(chain, 742.0, "call", 999.0) is None  # no row
    chain["expiry"] = "2026-12-20"                  # expired
    assert options.strike_delta(chain, 742.0, "call", 744.0, now=now) is None


# ---------------------------------------------------------------- record_fill

def test_record_fill_matches_open_rec(db_file, paper_file):
    _write_pos(paper_file, _pos())
    res = fills.record_fill(USER, {"cmd": "fill", "side": "call",
                                   "strike": 742.0, "entry": 1.75, "ct": 3,
                                   "symbol": None})
    assert res["ok"] is True
    f = res["fill"]
    assert f["side"] == "CALL" and f["entry"] == 1.75 and f["ct"] == 3
    assert f["chat_id"] == "111" and f["from_id"] == "222"
    assert f["from_name"] == "alice"
    assert res["pos"]["target_et"] == _pos()["target_et"]
    assert res["numbers"]["atm_basis"] is True      # no chain -> labelled fallback


def test_record_fill_rejects_without_open_rec(db_file, paper_file):
    _write_pos(paper_file)
    res = fills.record_fill(USER, {"cmd": "fill", "side": "call",
                                   "strike": None, "entry": 1.75, "ct": 1,
                                   "symbol": None})
    assert res["ok"] is False and "no open" in res["why"]


def test_record_fill_ambiguous_side_rejected(db_file, paper_file):
    _write_pos(paper_file, _pos("CALL"), _pos("PUT"))
    res = fills.record_fill(USER, {"cmd": "fill", "side": None, "strike": None,
                                   "entry": 1.75, "ct": 1, "symbol": None})
    assert res["ok"] is False and "name the side" in res["why"]
    res = fills.record_fill(USER, {"cmd": "fill", "side": "put", "strike": None,
                                   "entry": 1.75, "ct": 1, "symbol": None})
    assert res["ok"] is True and res["fill"]["side"] == "PUT"


def test_record_fill_saves_strike_delta(db_file, paper_file, monkeypatch):
    monkeypatch.setattr(data, "fetch_chain_slice",
                        lambda *a, **k: {"rows": [], "expiry": "2026-12-28"})
    monkeypatch.setattr(options, "strike_delta", lambda *a, **k: 0.37)
    _write_pos(paper_file, _pos(strike=744.0))
    res = fills.record_fill(USER, {"cmd": "fill", "side": "call",
                                   "strike": 744.0, "entry": 1.18, "ct": 1,
                                   "symbol": None})
    assert res["ok"] is True
    assert res["fill"]["delta"] == 0.37
    assert res["numbers"]["delta"] == 0.37
    assert res["numbers"]["atm_basis"] is False
    # persisted: the row carries it for the ledger/snapshot
    rows = fills._query("SELECT delta FROM fills WHERE id=?", (res["fill"]["id"],))
    assert rows[0]["delta"] == 0.37


# ---------------------------------------------------------------- record_exit

def test_record_exit_realizes_pnl(db_file, paper_file):
    _write_pos(paper_file, _pos())
    fills.record_fill(USER, {"cmd": "fill", "side": "call", "strike": 742.0,
                             "entry": 1.75, "ct": 3, "symbol": None})
    res = fills.record_exit(USER, {"cmd": "sell", "side": "call",
                                   "exit": 2.60, "symbol": None})
    assert res["ok"] is True and len(res["closed"]) == 1
    # (2.60 − 1.75) × 3 × 100 = 255.0 — REALIZED at their price
    assert res["closed"][0]["realized_pnl"] == 255.0
    assert res["total_pnl"] == 255.0
    # closed: a second sell finds nothing open
    res2 = fills.record_exit(USER, {"cmd": "sell", "side": "call",
                                    "exit": 2.60, "symbol": None})
    assert res2["ok"] is False


def test_record_exit_isolated_per_user(db_file, paper_file):
    _write_pos(paper_file, _pos())
    fills.record_fill(USER, {"cmd": "fill", "side": "call", "strike": 742.0,
                             "entry": 1.75, "ct": 1, "symbol": None})
    # bob has no fills: his sell rejects, alice's stay open
    res = fills.record_exit(OTHER, {"cmd": "sell", "side": "call",
                                    "exit": 2.60, "symbol": None})
    assert res["ok"] is False
    snap = fills.position_snapshot(USER)
    assert len(snap["fills"]) == 1


# ---------------------------------------------------------------- P&L kinds

def test_user_pnl_rows_reference_vs_realized(db_file, paper_file):
    closed_pos = dict(_pos(), status="closed", mark=2.50, settle=2.50)
    _write_pos(paper_file, _pos())   # open twin: record_fill matches it
    fills.record_fill(USER, {"cmd": "fill", "side": "call", "strike": 742.0,
                             "entry": 1.75, "ct": 3, "symbol": None})
    rows = fills.user_pnl_rows(closed_pos)
    assert rows[0]["kind"] == "reference"
    # (2.50 − 1.75) × 3 × 100 = 225.0 — system exit value − THEIR entry
    assert rows[0]["pnl"] == 225.0
    fills.record_exit(USER, {"cmd": "sell", "side": "call",
                             "exit": 2.60, "symbol": None})
    rows = fills.user_pnl_rows(closed_pos)
    assert rows[0]["kind"] == "realized" and rows[0]["realized_pnl"] == 255.0
    assert fills.user_pnl_rows({"symbol": "nope"}) == []


def test_ledger_today(db_file, paper_file):
    today = datetime.now(fills.ET).date().isoformat()
    _write_pos(paper_file, _pos())
    fills.record_fill(USER, {"cmd": "fill", "side": "call", "strike": 742.0,
                             "entry": 1.75, "ct": 1, "symbol": None})
    rows = fills.ledger_today(today)
    assert len(rows) == 1 and rows[0]["kind"] == "open"
    assert rows[0]["numbers"]["sell"] > 1.75        # live levels beside it
    assert fills.ledger_today("2020-01-01") == []


# ---------------------------------------------------------------- push dedup

def test_claim_push_dedupes(db_file):
    pos = _pos()
    assert fills.claim_push(pos, "mature") is True
    assert fills.claim_push(pos, "mature") is False   # same settlement
    assert fills.claim_push(pos, "early") is True     # different kind


# ---------------------------------------------------------------- poll_fills

def _update(uid, text, user=USER, age_h=0.0):
    return {"update_id": uid, "message": {
        "message_id": uid, "text": text,
        "date": (datetime.now(fills.ET) - timedelta(hours=age_h)).timestamp(),
        "chat": {"id": int(user["chat_id"])},
        "from": {"id": int(user["from_id"]), "first_name": user["from_name"]}}}


def test_poll_fills_records_and_acks(db_file, paper_file, monkeypatch):
    from predict import telegram
    sent = []
    monkeypatch.setattr(telegram, "send", lambda msg, **k: sent.append(msg) or True)
    updates = [_update(10, "fill CALL 744 @1.75 1ct"),
               _update(11, "pos")]

    def fake_fetch(offset=None, **k):
        return [u for u in updates if u["update_id"] > (offset or 0)]

    monkeypatch.setattr(telegram, "fetch_updates", fake_fetch)
    _write_pos(paper_file, _pos(strike=744.0))
    assert fills.poll_fills() == 2                   # fill ack + pos answer
    assert len(sent) == 2
    assert "fill recorded" in sent[0] and "your numbers" in sent[0]
    assert "positions" in sent[1]
    assert fills._state_get("last_update_id") == 11  # offset acked
    assert fills.poll_fills() == 0                   # nothing reprocessed
    assert len(sent) == 2


def test_poll_fills_replies_to_reject(db_file, paper_file, monkeypatch):
    from predict import telegram
    sent = []
    monkeypatch.setattr(telegram, "send", lambda msg, **k: sent.append(msg))
    monkeypatch.setattr(telegram, "fetch_updates",
                        lambda **k: [_update(5, "fill CALL 744 @1.75 1ct")])
    _write_pos(paper_file)                           # no open recs
    assert fills.poll_fills() == 1
    assert len(sent) == 1 and "not recorded" in sent[0]
    assert "help" in sent[0].lower()                 # the reject teaches


def test_poll_fills_skips_stale_commands(db_file, paper_file, monkeypatch):
    from predict import telegram
    sent = []
    monkeypatch.setattr(telegram, "send", lambda msg, **k: sent.append(msg))
    monkeypatch.setattr(telegram, "fetch_updates",
                        lambda **k: [_update(99, "fill CALL 744 @1.75",
                                             age_h=25.0)])
    _write_pos(paper_file, _pos())
    assert fills.poll_fills() == 0                   # not acted on...
    assert sent == []
    assert fills._state_get("last_update_id") == 99  # ...but acked (no loop)


def test_poll_fills_never_raises(db_file, paper_file, monkeypatch):
    from predict import telegram
    def boom(**k):
        raise RuntimeError("telegram down")
    monkeypatch.setattr(telegram, "fetch_updates", boom)
    assert fills.poll_fills() == 0                   # swallowed, not raised


# ---------------------------------------------------------------- watch_exits

def test_watch_exits_pushes_sell_alert_once(db_file, paper_file, monkeypatch):
    from predict import telegram
    sent = []
    monkeypatch.setattr(telegram, "send", lambda msg, **k: sent.append(msg) or True)
    monkeypatch.setattr(telegram, "lookup_message_id", lambda *a, **k: (None, "111"))
    pos = dict(_pos(), status="closed", exit_reason="TAKE_PROFIT",
               mark=2.9, actual=747.6, ret_pct=39.4, premium=2.08)
    monkeypatch.setattr(options, "check_exits", lambda now=None: [pos])
    monkeypatch.setattr(options, "grade_open", lambda now=None: [])
    res = fills.watch_exits()
    assert len(res["exited"]) == 1 and res["matured"] == []
    assert len(sent) == 1
    assert "SELL" in sent[0] and "TAKE-PROFIT" in sent[0]
    # the same settlement seen again (live thread + score pass race):
    # claim_push keeps it to exactly one push
    sent.clear()
    fills.watch_exits()
    assert sent == []


def test_watch_exits_maturity_push_carries_reporter_rows(db_file, paper_file,
                                                         monkeypatch):
    from predict import telegram
    sent = []
    monkeypatch.setattr(telegram, "send", lambda msg, **k: sent.append(msg) or True)
    monkeypatch.setattr(telegram, "lookup_message_id", lambda *a, **k: (None, "111"))
    pos = dict(_pos(), status="closed", settle=2.50, mark=2.50, ret_pct=20.2)
    monkeypatch.setattr(options, "check_exits", lambda now=None: [])
    monkeypatch.setattr(options, "grade_open", lambda now=None: [pos])
    _write_pos(paper_file, _pos())   # open twin: record_fill matches it
    fills.record_fill(USER, {"cmd": "fill", "side": "call", "strike": 742.0,
                             "entry": 1.75, "ct": 2, "symbol": None})
    res = fills.watch_exits()
    assert len(res["matured"]) == 1
    assert len(sent) == 1
    assert "paper" in sent[0]                        # the 📗 settlement line
    assert "reporters" in sent[0]                    # ...with alice's line
    assert "+150" in sent[0]                         # (2.50−1.75)×2×100 reference


# ---------------------------------------------------------------- snapshot

def test_position_snapshot(db_file, paper_file):
    _write_pos(paper_file, _pos())
    fills.record_fill(USER, {"cmd": "fill", "side": "call", "strike": 742.0,
                             "entry": 1.75, "ct": 1, "symbol": None})
    snap = fills.position_snapshot(USER)
    assert len(snap["recs"]) == 1 and snap["recs"][0]["side"] == "CALL"
    assert len(snap["fills"]) == 1
    assert snap["fills"][0]["numbers"]["sell"] > 1.75
    other = fills.position_snapshot(OTHER)
    assert other["fills"] == []                      # per-user isolation


# ---------------------------------------------------------------- migration

def test_db_migrates_adding_delta_column(db_file):
    con = sqlite3.connect(db_file)
    con.executescript(
        "CREATE TABLE fills (id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id TEXT,"
        " from_id TEXT, from_name TEXT, symbol TEXT, side TEXT, strike REAL,"
        " entry REAL, ct INTEGER, filled_at TEXT, pos_symbol TEXT, pos_target"
        " TEXT, pos_created TEXT, status TEXT, exit_price REAL, exited_at TEXT,"
        " realized_pnl REAL);")
    con.commit()
    con.close()
    fills._db().close()                              # migration runs here
    cols = {r[1] for r in sqlite3.connect(db_file).execute(
        "PRAGMA table_info(fills)")}
    assert "delta" in cols


# ---------------------------------------------------------------- parser honesty
#
# These are the misreads that put the wrong money in the books: a decimal
# strike taken as the premium, and a bare ticker silently booked against
# whatever the default symbol happens to be.

def test_decimal_strike_is_not_the_premium():
    """"bought SPX 74.4 2.10" used to record entry=74.4 — 35x the real
    premium, and it passed the 0 < price < 100000 gate."""
    c = fills.parse("bought SPX 74.4 2.10 3ct")
    assert c["entry"] == 2.10
    assert c["strike"] == 74.4


def test_bare_ticker_is_not_silently_the_default_symbol():
    """The symbol pattern required a leading caret, so every non-index
    command fell back to ^XSP and the P&L was attributed to an instrument
    the trader never named."""
    assert fills.parse("fill ^SPY CALL 500 @2.50 2ct")["symbol"] == "^SPY"
    assert fills.parse("bought SPY 400C 3.55 1ct")["symbol"] == "SPY"
    assert fills.parse("fill XSP 5900C 3.55 2ct")["symbol"] == "XSP"


def test_strike_glued_to_its_option_letter_is_seen():
    """The number lookahead refused anything followed by a word character, so
    the strike in "5900C 3.55" was never parsed at all."""
    c = fills.parse("fill XSP 5900C 3.55 2ct")
    assert c["strike"] == 5900.0 and c["entry"] == 3.55
    assert fills.parse("fill XSP 744P 1.20 1ct")["strike"] == 744.0


def test_marked_price_wins_over_every_other_number():
    c = fills.parse("fill ^XSP CALL 744 at 1.75 x2")
    assert c["entry"] == 1.75 and c["strike"] == 744.0 and c["ct"] == 2


def test_side_and_connector_words_are_not_read_as_tickers():
    assert fills.parse("fill CALL 744 @1.75 3ct")["symbol"] is None
    assert fills.parse("sell PUT 740 @0.95")["symbol"] is None


# ---------------------------------------------------------------- duplicate fills

def test_a_redelivered_fill_is_recorded_once(db_file, paper_file):
    """Telegram re-sends an update it got no ack for. Each delivery used to
    insert another fill and double the trader's realized P&L."""
    _write_pos(paper_file, _pos())
    cmd = fills.parse("fill CALL 744 @1.75 3ct")
    first = fills.record_fill(USER, cmd)
    assert first["ok"] is True
    again = fills.record_fill(USER, cmd)
    assert again["ok"] is False and again.get("duplicate") is True
    assert len(fills.user_pnl_rows(_pos())) == 1


def test_a_genuine_second_entry_still_records(db_file, paper_file):
    """Dedup keys on the substance of the fill, not on the sender alone."""
    _write_pos(paper_file, _pos())
    assert fills.record_fill(USER, fills.parse("fill CALL 744 @1.75 3ct"))["ok"]
    second = fills.record_fill(USER, fills.parse("fill CALL 744 @1.80 3ct"))
    assert second["ok"] is True


# ---------------------------------------------------------------- partial exits

def test_exit_closes_only_the_reported_contracts(db_file, paper_file):
    """One "sell" message used to close EVERY open fill for the symbol, so a
    scaled-in position was wiped out and banked P&L the trader never realised."""
    _write_pos(paper_file, _pos())
    fills.record_fill(USER, fills.parse("fill CALL 744 @1.75 2ct"))
    fills.record_fill(USER, fills.parse("fill CALL 744 @1.85 2ct"))
    out = fills.record_exit(USER, fills.parse("sell CALL 744 @2.10 2ct"))
    assert out["ok"] and out["closed_ct"] == 2
    assert "2 of 4" in out["note"]
    assert out["total_pnl"] == round((2.10 - 1.85) * 2 * 100, 2)   # newest first
    open_rows = [r for r in fills._query(
        "SELECT * FROM fills WHERE status='open'")]
    assert len(open_rows) == 1 and open_rows[0]["entry"] == 1.75


def test_exit_without_a_count_still_closes_everything(db_file, paper_file):
    _write_pos(paper_file, _pos())
    fills.record_fill(USER, fills.parse("fill CALL 744 @1.75 2ct"))
    fills.record_fill(USER, fills.parse("fill CALL 744 @1.85 2ct"))
    out = fills.record_exit(USER, fills.parse("sell CALL 744 @2.10"))
    assert out["closed_ct"] == 4 and "note" not in out
