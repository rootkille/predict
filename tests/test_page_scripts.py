"""The UI is one HTML file with one inline <script>. Nothing in the Python
test suite or the running app can tell whether that script parses: the server
serves it happily, the page renders, and every number stays empty because no
function was ever defined.

That is not hypothetical. Commit 1e045b6 left an `} else { ... } else {` in
the health poller — one stray brace, four commits shipped, and the dashboard
was dead in a browser the whole time while `GET /` returned 200 and the test
suite stayed green. A syntax error is a parse-time failure, so it needs a
parser, not more assertions about Python.

node is the parser. It is not in the container and is not a project
dependency, so the test skips where it is absent — but it RUNS in the
environment this suite is developed and run in, which is where the regression
would have been caught.
"""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[1] / "src" / "predict" / "static" / "index.html"

NODE = shutil.which("node") or ("/opt/homebrew/bin/node"
                                if Path("/opt/homebrew/bin/node").exists() else None)


def _script_blocks(html: str) -> list[str]:
    # no src= on any block in this page; an external one has nothing inline
    return re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html, re.S)


@pytest.mark.skipif(NODE is None, reason="node not available to parse the script")
def test_every_inline_script_block_parses():
    html = PAGE.read_text()
    blocks = _script_blocks(html)
    assert blocks, "no inline script found — the page moved or the regex broke"
    for i, block in enumerate(blocks):
        # node --check parses without executing; a SyntaxError here means the
        # whole block is dropped by the browser and the page is inert
        r = subprocess.run([NODE, "--check", "-"], input=block,
                           capture_output=True, text=True)
        assert r.returncode == 0, (
            f"script block {i} does not parse — the browser drops it entirely "
            f"and the dashboard renders empty:\n{r.stderr.strip()[:600]}")


@pytest.mark.skipif(NODE is None, reason="node not available to parse the script")
def test_inline_handlers_reference_defined_functions():
    """onclick="foo()" with no `function foo` is a silent no-op click."""
    html = PAGE.read_text()
    # `onclick="if (x) foo()"` is a statement, not a function name — filtering
    # on the first identifier alone looks for `function if`
    keywords = {"if", "for", "while", "switch", "return", "typeof", "this"}
    handlers = {h for h in re.findall(
        r'on(?:click|change|input|submit)="([A-Za-z_$][\w$]*)\s*\(', html)
        if h not in keywords}
    if not handlers:
        pytest.skip("no named inline handlers on this page")
    js = "\n".join(_script_blocks(html))
    missing = sorted(
        h for h in handlers
        if not re.search(rf"(function\s+{re.escape(h)}\s*\(|"
                         rf"(?:const|let|var)\s+{re.escape(h)}\s*=)", js))
    assert not missing, f"inline handlers with no definition: {missing}"


def test_page_has_no_unclosed_script_tags():
    """Cheap, parser-free guard: the block count has to match the tags."""
    html = PAGE.read_text()
    assert html.count("<script") == html.count("</script>"), "unbalanced <script>"
    assert html.count("<style") == html.count("</style>"), "unbalanced <style>"


# ---------------------------------------------------------------- driving it
#
# --check proves the script parses. It says nothing about whether a renderer
# RUNS: a misspelled variable inside renderTicket is invisible to a parser and
# surfaces in the browser as a panel that stays blank, which is the same
# symptom that shipped for four commits in 1e045b6 — arrived at differently,
# caught by nothing. So the renderers are executed here against real payloads
# on a stub DOM, and what they DRAW is asserted, not just that they survived.

_HARNESS = r"""
const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[2], 'utf8');
const script = html.match(/<script[^>]*>([\s\S]*?)<\/script>/)[1];

const ids = new Set([...html.matchAll(/id="([^"]+)"/g)].map(x => x[1]));
const store = {};
function el(id) {
  if (!store[id]) store[id] = {
    id, innerHTML: '', textContent: '', className: '', title: '', hidden: false,
    style: {}, dataset: {}, value: '',
    classList: { add(){}, remove(){}, toggle(){}, contains(){ return false; } },
    appendChild(){}, addEventListener(){}, remove(){}, scrollIntoView(){},
    focus(){}, querySelector(){ return el('q'); }, querySelectorAll(){ return []; },
  };
  return store[id];
}
global.document = {
  getElementById: id => (ids.has(id) ? el(id) : null),
  querySelector: sel => el(String(sel).replace(/[^a-z0-9]/gi, '')),
  querySelectorAll: () => [], addEventListener(){},
  body: el('body'), documentElement: el('html'), createElement: () => el('n'),
};
global.window = global;
global.location = { search: '', href: 'http://x/', reload(){} };
global.navigator = { userAgent: 'node' };
global.localStorage = { getItem: () => null, setItem(){}, removeItem(){} };
global.setInterval = () => 0;
global.setTimeout = () => 0;
global.clearTimeout = () => {};
global.fetch = () => Promise.resolve({ ok: false, json: () => Promise.resolve({}) });
global.EventSource = function () { return { addEventListener(){}, close(){} }; };

vm.runInThisContext(script, { filename: 'page.js' });

const EXIT = { action: 'plan', limit_x100: 165, tp_value_x100: 320,
  cut_value_x100: 80, take_profit: 739.4, cut: 746.8, out_by: '16:00',
  profit_x100: 320, loss_x100: 80, max_loss_x100: 253, reward_risk: 1.3,
  breakeven_move: 0.88, friction_x100: 138 };
const POS = { side: 'put', strike: 743, premium: 1.65, premium_source: 'chain',
  target_et: '2026-12-28T16:00:00', opened_at: '2026-12-28T10:15:00',
  exit_target: 739.4, exit_stop: 746.8, expiry: '2026-12-28' };
const strip = h => String(h || '').replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();

const cases = {
  same_side: { payload: {
    symbol: '^XSP', tradable: true, spot: 743.21, spot_source: 'live',
    direction: { side: 'PUT', prob_up: 0.22, source: 'day model', slots: {}, reasons: [] },
    bid: { action: 'quote', expiry: '2026-12-28', strike: 743, limit_x100: 165,
           never_above_x100: 180, spread_pct: 4.2, quoted_hhmm: '13:05',
           swing_pct: 124 },
    exit: EXIT, position: POS, reasons: [] }, side: 'PUT' },
  reversal: { payload: {
    symbol: '^XSP', tradable: true, spot: 743.21, spot_source: 'daily_close',
    direction: { side: 'CALL', prob_up: 0.71, source: 'day model', slots: {}, reasons: [] },
    bid: { action: 'quote', expiry: '2026-12-28', strike: 744, limit_x100: 150,
           never_above_x100: 170, spread_pct: 5.1, quoted_hhmm: '13:05' },
    exit: EXIT, position: POS, reasons: [] }, side: 'CALL' },
  no_position: { payload: {
    symbol: '^XSP', tradable: false, spot: 743.21, spot_source: 'record',
    direction: { action: 'SKIP', side: null, prob_up: 0.51, source: 'day model', reasons: [] },
    bid: { action: 'no-quote', reasons: ['no direction or no spot'] },
    exit: { action: 'no-plan', reasons: ['nothing to plan'] },
    reasons: ['Friday 25 Dec is not a trading day'] }, side: null },
  bridged: { payload: {
    symbol: '^XSP', tradable: true, spot: 738.56, spot_source: 'bridged',
    direction: { side: 'PUT', prob_up: 0.22, source: 'day model', slots: {}, reasons: [] },
    bid: { action: 'quote', expiry: '2026-12-28', strike: 739, limit_x100: 165,
           never_above_x100: 180, spread_pct: 4.2, quoted_hhmm: '13:05' },
    exit: EXIT, position: POS, reasons: [] }, side: 'PUT' },
  prior_close: { payload: {
    symbol: '^XSP', tradable: true, spot: 743.09, spot_source: 'prior_close',
    direction: { side: 'PUT', prob_up: 0.22, source: 'day model', slots: {}, reasons: [] },
    bid: { action: 'quote', expiry: '2026-12-28', strike: 743, limit_x100: 165,
           never_above_x100: 180, spread_pct: 4.2, quoted_hhmm: '13:05' },
    exit: EXIT, position: POS, reasons: [] }, side: 'PUT' },
};

const out = { cases: {}, errors: [] };
for (const [name, c] of Object.entries(cases)) {
  try {
    renderTicket(c.payload);
    out.cases[name] = {
      open_display: store['tk-open'].style.display,
      open_text: strip(store['tk-open'].innerHTML),
      what: strip(store['tk-what'].innerHTML),
      side: strip(store['tk-side'].innerHTML),
      step2: strip(store['tk-2d'].innerHTML),
    };
  } catch (e) { out.errors.push(name + ': ' + e.message); }
}
// the market-charge strip: what it prints with a chain, and with none
const AN = {
  symbol: '^XSP', stance: 'priced_no_edge', edge_proven: false,
  stance_note: "the market's price is shown in full; nothing here establishes an edge",
  vol: { app_annualized_pct: 10.75, gap_pp: 3.31, side: 'CALL',
         sides: { CALL: { market_iv_pct: 7.44, gap_pp: 3.31 } } },
  charge: { CALL: { side: 'CALL', strike: 739, mid_x100: 110,
                    quoted_spread_pct: 2.7, market_iv_pct: 7.44 } },
};
try {
  renderAnalysis(AN);
  out.analysis = { display: store['tk-charge'].style.display,
                   text: strip(store['tk-charge'].innerHTML) };
} catch (e) { out.errors.push('analysis: ' + e.message); }
try {
  renderAnalysis({ symbol: '^XSP', stance: 'unpriceable',
                   stance_note: 'the chain is unreachable',
                   charge: null, vol: {} });
  out.analysis_no_chain = { text: strip(store['tk-charge'].innerHTML) };
} catch (e) { out.errors.push('analysis_no_chain: ' + e.message); }

// the tracking card's position line, with and without a bet on the table
try {
  renderTrackPosition(Object.assign({ position: POS }, cases.same_side.payload));
  out.track_with = { display: store['tr-pos'].style.display,
                     text: strip(store['tr-pos'].innerHTML) };
  renderTrackPosition({ prediction: null });
  out.track_without = { display: store['tr-pos'].style.display };
} catch (e) { out.errors.push('renderTrackPosition: ' + e.message); }
process.stdout.write(JSON.stringify(out));
"""


@pytest.mark.skipif(NODE is None, reason="node not available to run the renderers")
def test_the_ticket_renderers_run_and_say_what_they_mean(tmp_path):
    """The open-position banner is the only thing on the page that tells a
    trader he is already in a bet. It has to render, and it has to say
    different things for "same direction again" and "this reverses you"."""
    import json

    js = tmp_path / "harness.js"
    js.write_text(_HARNESS)
    r = subprocess.run([NODE, str(js), str(PAGE)], capture_output=True, text=True)
    assert r.returncode == 0, f"harness failed to run:\n{r.stderr.strip()[:800]}"
    out = json.loads(r.stdout)
    assert not out["errors"], f"a renderer threw: {out['errors']}"

    c = out["cases"]
    assert c["same_side"]["open_display"] == "flex"
    assert "PUT already open" in c["same_side"]["open_text"]
    assert "739.40" in c["same_side"]["open_text"]        # the take level
    assert "746.80" in c["same_side"]["open_text"]        # the cut level
    assert "hold/roll" in c["same_side"]["open_text"]

    # the reversal is the case that matters: it must not read like an alert
    assert "OPPOSITE" in c["reversal"]["open_text"]
    assert "wobble" in c["reversal"]["open_text"]

    assert c["no_position"]["open_display"] == "none"
    assert c["no_position"]["side"].endswith("NO DIRECTION")

    # and the spot's provenance is printed next to the digits, differently
    # for a live quote and for the two stale sources
    assert "live quote" in c["same_side"]["what"]
    assert "last DAILY close" in c["reversal"]["what"]
    assert "model record" in c["no_position"]["what"]

    # step 2 must carry the premium's own 1-sigma swing, not only the spread:
    # the 743 call ranged 76-115% of its close across five real sessions while
    # quoting a 5% spread, so the spread alone understates the fill risk ~20x
    assert "swings it ~124% of the premium" in c["same_side"]["step2"]

    # the market-charge strip prints the price AND the vol gap, and must never
    # read as a recommendation — the app has not demonstrated an edge
    a = out["analysis"]
    assert a["display"] == "block"
    assert "market charge" in a["text"]
    assert "CALL 739" in a["text"]
    assert "$1.10 mid" in a["text"]
    assert "market IV 7.4%" in a["text"]
    assert "app vol 10.75% annualized, 3.31pp above the market" in a["text"]
    # no chain: it says the price is unknown rather than printing a model number
    assert "what the market charges is unknown" in out["analysis_no_chain"]["text"]

    # a bridge is live but derived, so it is marked and NOT styled as stale —
    # while a prior session's close is the worst case and must shout. 743.09 on
    # 2026-12-28 was Thursday's close printed as "live quote" three and a half
    # points from the market.
    assert "bridged" in c["bridged"]["what"]
    assert "PRIOR SESSION" in c["prior_close"]["what"]
    assert "live quote" not in c["prior_close"]["what"]

    assert out["track_with"]["display"] == "flex"
    assert "holding PUT" in out["track_with"]["text"]
    assert out["track_without"]["display"] == "none"