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