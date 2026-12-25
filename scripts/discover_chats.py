"""One-shot: discover Telegram chat IDs.

Run AFTER (a) messaging the bot /start in DM and (b) adding the bot as
channel admin. Prints every chat the bot can see so the IDs can be saved
into .env.

WARNING: getUpdates CONFIRMS and removes every pending update. The live app's
fill poller (fills.poll_fills) reads those same updates, so running this while
it is up silently drops any fill that arrived in the meantime. Stop the app
first, or accept that unprocessed fills are gone.
"""
import json
import sys
import urllib.request

sys.path.insert(0, "src")
from predict import config  # loads .env

token = config.TELEGRAM_BOT_TOKEN
if not token:
    print("no TELEGRAM_BOT_TOKEN in .env"); sys.exit(1)

url = (f"https://api.telegram.org/bot{token}/getUpdates"
       "?allowed_updates=%5B%22message%22%2C%22my_chat_member%22%2C%22channel_post%22%5D")


def _redact(text: str) -> str:
    """The token is IN the URL, so an unhandled urllib error would print it to
    the console and into any log the script is redirected to."""
    return text.replace(token, "<bot-token>") if token else text


try:
    with urllib.request.urlopen(url, timeout=15) as r:
        data = json.loads(r.read())
except Exception as e:
    # urllib's HTTPError repr carries the full request URL, token included
    print(f"getUpdates failed: {_redact(str(e))}")
    sys.exit(1)

updates = data.get("result", [])
if not updates:
    print("No pending updates. In Telegram:")
    print("  1) open t.me/predict_calibration_bot and press START")
    print("  2) in the channel: Administrators -> remove the bot -> add it back")
    print("Then re-run this script.")
    sys.exit(0)

seen = {}
for u in updates:
    for kind in ("message", "my_chat_member", "channel_post"):
        if kind not in u:
            continue
        chat = u[kind].get("chat", {})
        cid, ctype = chat.get("id"), chat.get("type")
        if cid is None:
            continue
        seen[cid] = {
            "type": ctype,
            "title": chat.get("title") or chat.get("username") or chat.get("first_name"),
            "sample_update": kind,
        }

print("\nChats visible to the bot:")
for cid, info in seen.items():
    print(f"  chat_id: {cid:>16}  type: {info['type']:<7}  name: {info['title']}  (via {info['sample_update']})")
print("\nAdd the channel one as TELEGRAM_CHAT_ID and your DM as TELEGRAM_DM_CHAT_ID in .env")
