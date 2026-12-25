"""Suite-wide fixtures.

There was no conftest, and two things the suite depends on were left to
whatever the machine happened to be set to.

TIME ZONE. The application is New York throughout: session.py, autorefresh.py
and scoring.record_path all name and date records in ET, created_at is stored
naive but *meant* as ET wall clock, and the container sets
TZ=America/New_York. Nothing in the tests said so. Run the suite on a laptop
in another zone and every test that compares a naive timestamp against an ET
one is testing something other than what it appears to — and passing or
failing for reasons that have nothing to do with the code. The zone is pinned
here so the suite runs on the clock the container runs on, wherever it runs.

THE REAL PREDICTIONS DIRECTORY. config.DATA_DIR holds every record, the paper
ledger, the accuracy log and the scheduler state — the evidence base the whole
calibration story rests on. A test that forgets to redirect it writes into the
live one. None do today, and the tests that care use tmp_path plus a
monkeypatched DATA_DIR or PAPER_FILE; that is a convention, not a guarantee.
This makes it one: the session's file list is snapshotted before the first
test and compared after the last, and anything the suite created in the real
directory fails the run.
"""
from __future__ import annotations

import os
import time

# Before anything imports module state that reads the local zone. The
# application reads zoneinfo at call time, so this is early enough; tzset()
# is what makes time.localtime() and datetime.now() honour it in CPython.
os.environ.setdefault("TZ", "America/New_York")
try:
    time.tzset()
except AttributeError:  # pragma: no cover — Windows has no tzset
    pass

import pytest  # noqa: E402


def _snapshot():
    from predict import config
    d = config.DATA_DIR
    if not d or not d.exists():
        return frozenset()
    return frozenset(p.name for p in d.iterdir())


@pytest.fixture(scope="session", autouse=True)
def _no_writes_into_the_real_predictions_dir():
    """Fail the run if any test left a file in the live DATA_DIR.

    Checked at teardown, not setup: collection has already happened by then
    and importing a test module reads config.DATA_DIR without writing, so the
    first snapshot is a fair baseline."""
    before = _snapshot()
    yield
    after = _snapshot()
    added = sorted(after - before)
    assert not added, (
        f"the test suite wrote {len(added)} file(s) into the real DATA_DIR "
        f"({before or '{}'}): {added[:8]}. Point the test at tmp_path — the "
        f"live directory is the paper ledger and the accuracy record, and a "
        f"test-written row in either is indistinguishable from a real one.")