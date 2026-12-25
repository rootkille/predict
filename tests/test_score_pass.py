"""The scheduled scoring pass, run end to end against stubs.

This script is the only thing that turns a graded prediction into a message
and a paper settlement into a reported P&L, and it runs as a subprocess in a
container — so a mistake in it is invisible until a grade silently stops
arriving. It had two of those:

  - the paper loop was a hand-copy of fills.watch_exits that had drifted. The
    copy called telegram.send(msg) with no chat_id and no reply_to, so a
    settlement this pass won the dedupe race for went to the default chat,
    unthreaded, instead of replying to the 🎯 in the chat the prediction was
    posted to. It also formatted an early TP/stop exit as a 📗 paper close
    rather than the 📟 SELL directive fills sends.
  - every push error was swallowed by a bare `except: pass`, so a grade that
    never posted left no trace anywhere.

The test runs main() with the network stubbed and asserts on what was sent
and to whom — not on the source text.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def score_pass():
    """Import scripts/score_pass.py fresh. It is not a package module, and it
    binds LOG at import time from config.DATA_DIR, so it has to be loaded
    after the data dir is pointed somewhere writable."""
    path = ROOT / "scripts" / "score_pass.py"
    spec = importlib.util.spec_from_file_location("score_pass_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def stubbed(monkeypatch, score_pass, tmp_path):
    """Every I/O the pass touches, replaced. Returns what telegram.send saw."""
    from predict import adaptive, config, fills, scoring, telegram, tuning

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(score_pass, "LOG", tmp_path / "accuracy_log.csv")

    sent: list[dict] = []
    monkeypatch.setattr(
        telegram, "send",
        lambda msg, chat_id=None, reply_to=None, **kw: sent.append(
            {"msg": msg, "chat_id": chat_id, "reply_to": reply_to}))
    monkeypatch.setattr(
        telegram, "lookup_message_id",
        lambda sym, tgt: (f"rt-{sym}", f"chat-{sym}"))
    monkeypatch.setattr(telegram, "fmt_grade", lambda s, stats: f"grade {s['symbol']}")

    scored = [{"symbol": "^XSP", "horizon": "close", "target_et": "2026-12-28T16:00:00",
               "actual": 744.1, "point_error_pct": 0.1, "naive_error_pct": 0.4}]
    monkeypatch.setattr(scoring, "score_all", lambda: scored)
    monkeypatch.setattr(scoring, "calibration_stats",
                        lambda: {"n": 4, "mae_pct": 0.2, "skill_vs_naive": 0.5,
                                 "direction_accuracy": 0.75, "band85_hit_rate": 1.0,
                                 "mean_brier": 0.1, "correction_hints": []})

    exited = [{"side": "put", "symbol": "^XSP", "exit_reason": "TAKE PROFIT",
               "actual": 739.1, "ret_pct": 12.0, "mark": 1.9, "premium": 1.65}]
    matured = [{"side": "put", "symbol": "^XSP", "ret_pct": -40.0,
                "settle": 0.99, "premium": 1.65, "cost_pct": 20.0}]
    calls: list[dict] = []

    def fake_watch_exits(now=None):
        calls.append({"exited": list(exited), "matured": list(matured)})
        return {"exited": exited, "matured": matured}

    monkeypatch.setattr(fills, "watch_exits", fake_watch_exits)
    # nothing may reach the real network or the real ledger
    monkeypatch.setattr(fills, "claim_push",
                        lambda *a, **k: pytest.fail("the paper loop must not "
                                                    "push directly any more"))
    monkeypatch.setattr(adaptive, "all_summaries", lambda: {})
    monkeypatch.setattr(tuning, "summary", lambda: {"n": 0})
    return {"sent": sent, "calls": calls, "exited": exited, "matured": matured}


def test_the_pass_delegates_the_paper_loop_to_fills(stubbed, score_pass):
    """One place decides what a settlement message looks like. The copy used
    to drift from fills.watch_exits and send to the wrong chat."""
    assert score_pass.main() == 0
    assert stubbed["calls"], "the paper loop never ran"


def test_a_grade_is_posted_threaded_to_its_own_prediction(stubbed, score_pass):
    """The grade replies to the 🎯 in the chat the prediction went to. A
    send() with no chat_id lands in the default chat, unthreaded."""
    assert score_pass.main() == 0
    grades = [s for s in stubbed["sent"] if str(s["msg"]).startswith("grade ")]
    assert grades, "no grade was posted"
    for g in grades:
        assert g["chat_id"], "grade posted without a chat_id"
        assert g["reply_to"], "grade posted without threading to its prediction"
        assert g["chat_id"] == "chat-^XSP"


def test_a_push_failure_is_logged_not_swallowed(stubbed, score_pass, monkeypatch,
                                                capsys):
    """A bare `except: pass` around the send meant a grade that never posted
    left no trace — the accuracy log grew a row for a message nobody got."""
    from predict import telegram

    def boom(*a, **k):
        raise RuntimeError("telegram 429")

    monkeypatch.setattr(telegram, "send", boom)
    assert score_pass.main() == 0          # the pass still succeeds
    assert "grade push failed" in capsys.readouterr().out


def test_a_broken_paper_loop_is_reported(stubbed, score_pass, monkeypatch, capsys):
    from predict import fills

    def boom(now=None):
        raise RuntimeError("ledger locked")

    monkeypatch.setattr(fills, "watch_exits", boom)
    assert score_pass.main() == 0
    out = capsys.readouterr().out
    assert "paper exit/settle pass FAILED" in out
    assert "ledger locked" in out


def test_the_pass_writes_one_accuracy_row_per_run(stubbed, score_pass, tmp_path):
    log = tmp_path / "accuracy_log.csv"
    assert score_pass.main() == 0
    assert score_pass.main() == 0
    lines = log.read_text().strip().splitlines()
    assert len(lines) == 3                 # header + one row per run
    assert lines[0].startswith("timestamp_et,newly_scored,n_scored")