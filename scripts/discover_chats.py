"""One-shot: discover Telegram chat IDs.

Run AFTER (a) messaging the bot /start in DM and (b) adding the bot as
channel admin. Prints every chat the bot can see so the IDs can be saved
into .env. Consumes pending updates — run once, note the IDs.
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
with urllib.request.urlopen(url, timeout=15) as r:
    data = json.loads(r.read())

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
