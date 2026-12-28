"""XSP paper-trade signal bot — spec v1.

One same-day (0DTE) rule on XSP: an opening-range trigger, two confirming
5-minute closes, a premium stop and target, paper fills at the ask and the
bid. It posts Telegram messages and records every trade, including every
skipped trigger and why.

Deliberately NOT in the app's other direction of travel: no AI model picks
the direction here. The rule decides, and the rule is checkable.

Modules follow spec §9. `scheduler` holds the timetable as pure functions
rather than pulling APScheduler, because the repo already has a slot scheduler
with file locks and a tested tick loop — a second scheduling library would be
a second thing to get wrong. Everything here is a pure function of
(candles, quote, chain, config), which is what makes spec §10's acceptance
tests playable against recorded or made-up candles.
"""