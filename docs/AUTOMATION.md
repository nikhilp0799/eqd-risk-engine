# Daily data-pull automation

The whole pipeline (`ingest` → `curves` → `iv` → `calibrate` per underlying → `price` → `varswap` →
`riskfactors` → `portfolio` → `explainpnl`) used to be run by hand — which is exactly why real
calibrated history stopped accumulating for 4+ days at a stretch (see `planning/decisions.md`,
2026-08-25/28). This is now automated via a macOS `launchd` agent so it runs whether or not anyone
remembers to trigger it. `portfolio` and `explainpnl` (day-over-day, against the previous trading
day via `last_n_trading_days`) were added on 2026-09-05 alongside Step 14's dashboard — without
them, `portfolio_marks` and `pnl_explain` went stale even though everything upstream kept
accumulating (a real gap the dashboard's Exposure and P&L-explain tabs would otherwise have shown
as stale data). A real residual-alert threshold check was added on 2026-09-10 (Step 13's incident
report had flagged the lack of one): `explainpnl`'s own output now includes `ALERT:` lines whenever
the total or any single position's residual exceeds 5bp of NAV (README 12.3's own suggested
number), and `daily_ingest.sh` greps for that marker after each run, logging a distinct
`RESIDUAL ALERT` line if found — without changing the script's exit code, since a breach is a real
finding to review, not a crash.

**Expiries and observations are applied automatically (since 2026-10-20).** `eqdrisk portfolio`
settles expired options at their expiry close, applies barrier knock-ins and autocall observations
from stored closes (`portfolio/lifecycle.py`), and prints `UPCOMING:` lines for any expiry or
autocall observation in the next 7 days. If a due fixing is missing from the stored closes, the
position is skipped with a reason rather than settled on a guess. Rolls are added by hand to
`configs/portfolio.yaml` with an `active_from` date.

**A frozen feed is re-fetched, not stored (since 2026-10-31).** On 2026-10-30 the 16:30 pull got
an SPX chain whose latest trade was 14:59 ET (16:15 on a normal day), so every quote failed the
30-minute staleness filter and the day had no SPX surface or P&L explain. A weekend re-pull could
not rebuild it: it had Friday's trades but only 984 of 17,337 quotes still carried a bid. `ingest`
now checks each chain's latest trade against the same staleness reference `iv` uses; if no quote
could pass, it logs a retry and re-fetches after 1, 5 and 10 minutes. If the feed is still frozen
the raw payload is kept but the curated chain is not written, so a later re-run the same evening
(without `--force`) fetches that name again.

**A half-day is measured from its own close (since 2026-11-29).** On 2026-11-27, the day after
Thanksgiving, the NYSE closed at 13:00. The 16:30 run compared every chain's latest trade
(12:59-13:18 ET) with 16:00, rejected all five names as frozen through every retry and the
catch-up, and the day had no chains. The close is now the earlier of `canonical_snap_time` and
the exchange's scheduled close (`calendar.session_close`, from `pandas_market_calendars`), for
the frozen-feed check, the quote filter and the index forward fit alike. The next half-day is
2026-12-24.

**Rebuilding a day from its saved raw chains.** `eqdrisk ingest --date YYYY-MM-DD --from-raw`
builds the curated chains from `data/raw/chains/asof_date=.../` instead of fetching, through the
same frozen-feed check (measured from each chain's own capture time), cleaning and validation as
a live pull; spot, rates and vol indices are fetched as usual. Add `--force` to replace chains
already stored. Then `eqdrisk run --date YYYY-MM-DD` runs the rest of the day. 2026-11-27 was
rebuilt this way after checking its raw chains against a normal day (two-sided quotes 70-93% by
name against 69-92% on 11-25), but only SPX and NVDA came back. Each catch-up retry overwrites the
name's raw chain, so the single names' saved chains were the last retries, captured 20:12-21:01,
when Yahoo had zeroed open interest on about 40% of contracts (about 8% at 16:40 on a normal day).
The quote filter drops those as `LOW_OI`, leaving AAPL 31 matched call-put pairs and JPM 2 (78 and
21 on 11-25), too few to fit any forward. 11-27 is kept partial and the explain skips it. So the
single names' 21:00 catch-up cutoff holds for quotes, not for open interest.

**VaR runs last, every day (since 2026-11-01).** After the AI investigation, `eqdrisk var` computes
the day's VaR and ES (README Step 9, `risk/var.py`): about 3,000 scenario revaluations across a
process pool, a few minutes. It needs the day's SPX, AAPL and NVDA surfaces and at least 20 stored
consecutive-day changes per name for the vol proxy, and refuses (logged as `SKIPPED _all_`) rather
than computing a VaR that leaves a name's vol risk out. It fetches spot history from yfinance and
vol-index history from FRED; FRED posts a close the next day, so the same evening's VIX, VXAPL and
VXN close comes from yfinance. Each day's stored VaR is the record the Step 10 backtest will test
against the P&L that followed. `eqdrisk varbackfill --start X --end Y` fills days without one (1-day
VaR only) and leaves days that have one alone.

**Re-running a past day is safe for the option chains (since 2026-10-14).** `eqdrisk ingest` keeps
an existing chain snapshot for a date and fetches only the underlyings that are missing; pass
`--force` to replace one on purpose. Before this, an after-hours re-run of the pipeline overwrote
the real 16:30 SPX snapshots of 2026-09-09 and 2026-09-14 with stale after-hours quotes, and the
originals could not be recovered (both days now mark only the non-SPX positions).
`eqdrisk missingchains --date X` prints the universe names with no chain snapshot for that day
(2026-11-04 prints `AAPL NVDA`, both lost to a Yahoo outage), so you can see what a re-run would
fetch before running it.

**A missing chain is retried until its cutoff (since 2026-11-07).** Yahoo outages lost chains on
2026-10-23 (SPX, AAPL), 10-30 (SPX) and 11-04 (AAPL, NVDA), each lasting longer than the ingest's
own retries. After `ingest`, `eqdrisk catchup` re-runs the ingest for the missing names only: SPX
every 10 minutes with a last try just before 17:00, single names until 21:00 (every 30 minutes
once SPX is done). The rest of the pipeline waits for it, so an outage day finishes late but
complete. The cutoffs (`chain_catch_up` in `configs/base.yaml`) come from sampling chains after
the close on 2026-11-06 and scoring them against the 16:30 snapshot: SPX had 3,206 quotes passing
the filters at 17:00 (3,240 at 16:30, mids about 1% apart) and 1 at 17:30, with the bids pulled;
AAPL and NVDA quotes were unchanged to 21:00. The wait checks the wall clock every 30 seconds, so
a Mac that sleeps through a cutoff skips that name rather than fetching it late. A name still
missing at the end is logged as `*** CHAINS MISSING ***`. On a past date every cutoff has passed,
so `catchup` fetches nothing.

**Rates are the same evening's (since 2026-11-13).** The curve's Treasury yields come from the
Treasury's own daily par yield CSV, which had 2026-11-13's curve by 16:11 ET; FRED, the only source
before, posts the same numbers a day or two later (equal on all 490 points compared), so every
run's curve was 1-2 days old and the P&L explain's rates step was usually exactly zero. SOFR still
comes from FRED, published the next morning, so today's curve carries yesterday's SOFR (source
`FRED SOFR carried`) until a later run re-fetches it. The curves stage logs the curve it used,
`discount curve: <date> rates (<sources>)`. If today's curve is not there on a bond-market day, the
line reads `*** RATES STALE ... ***` and `catchup` re-fetches rates every 10 minutes until 17:00. On
a bond-market holiday the NYSE trades through (Columbus Day, Veterans Day) no curve is due, and the
line says `bond market closed`.
A curve date is stored only once it has every Treasury tenor (since 2026-11-15): FRED posts SOFR in
the morning and its Treasury yields in the afternoon, and on 2026-11-06 the run stored 11-05 with SOFR
alone, so that day's single-name forwards were fitted against one overnight rate (P008's mark came
out $210K too high; the day was rebuilt). An incomplete date is now left out, and every reader takes
the latest complete curve until a later run has it.

**The P&L explain prints the forward basis (since 2026-11-14).** For each underlying held in
vanillas, `explainpnl` logs `basis <underlying>: front forward vs close <day0>bp -> <day1>bp; ...`,
the option-implied spot (the forward at the front expiry) against the 16:00 close on both days, and
what reading the vanillas' spot step through the forward added. SPX options trade to 16:15, after the
cash close, so on SPX it swings between -45bp and +24bp. The vanillas are priced off the forward, so
their spot step is explained through it and the basis no longer shows as residual; this line is
where a large basis day is seen.

## What's set up

- **`scripts/daily_ingest.sh`** — runs the full daily pipeline for "today," skipping outright (not
  silently corrupting anything) on non-trading days via `marketdata.calendar.is_trading_day`.
  Logs to `logs/daily_ingest_YYYY-MM-DD.log` (gitignored — these are local run records, not
  project deliverables).
- **`~/Library/LaunchAgents/com.eqdrisk.daily-ingest.plist`** — a launchd agent that runs the script
  Mon-Fri at 16:30 local time (30 minutes after the 16:00 ET close, matching `canonical_snap_time`
  in `configs/base.yaml`). Loaded via `launchctl load ~/Library/LaunchAgents/com.eqdrisk.daily-ingest.plist`.
  `snap_tolerance_minutes` is 45 so this planned 30-minute lag does not raise the capture-time
  alert every day (it did at 15); the alert still fires for genuinely late runs.
  launchd's own behavior: if the Mac is asleep at 16:30, it runs the job as soon as the machine
  wakes up next (not silently skipped, unlike plain cron) — but it still won't run if the Mac was
  fully shut down the whole time.

## The one manual step: auto-wake

To have the job actually fire near 16:30 even with the lid closed (not just "whenever you next open
it"), run this once yourself (needs `sudo`, so not something to run on your behalf without you
present):

```
sudo pmset repeat wakeorpoweron MTWRF 16:25:00
```

This tells macOS to wake the machine (from sleep; won't power on from a full shutdown) at 16:25
Monday-Friday, five minutes before the launchd job fires. **Note:** `pmset repeat` only supports one
repeating schedule at a time — running this replaces any other repeating wake/sleep schedule already
set on this machine. Check first with `pmset -g sched` if you're not sure whether one already exists.

**With the lid closed on battery this is not enough (found 2026-11-10).** The wake fired at
16:25:00 and macOS went back to sleep 6 seconds later; with the lid closed it only allows short
maintenance wakes (2-20 seconds every 10-17 minutes, `pmset -g log`). The run started in one at
16:42 and moved only in them: one SPX request "timed out after 622,623 ms" against a 30-second
timeout, the ingest ended past SPX's 17:00 cutoff, and the day had no SPX. `caffeinate` cannot
hold a closed laptop on battery either. Keep the lid open, or the Mac on power, from 16:25 to
17:00 on trading days. The run log now says when this happens: `*** ASLEEP: the Mac slept 2h31m
of the 2h43m since the run started ... ***`, from the gap between the wall clock and the monotonic
clock, which stops during sleep (`src/eqdrisk/io/runclock.py`). A snapshot from GitHub's servers,
which do not sleep, runs on weekdays at 16:32 ET (`.github/workflows/cloud_snapshot.yml`): a first
step lets a scheduled run continue only between 16:20 and 17:20 ET, NYSE holidays are skipped, and
the chains are kept 3 days as the run artifact `cloud-snapshot-YYYY-MM-DD`. Its first runs also
test whether Yahoo answers GitHub's servers; the daily run does not use the artifact yet.
`gh run list --workflow cloud_snapshot.yml` shows the runs.

**The schedule is external, because GitHub's cron was hours late.** From 2026-11-24 the workflow
had two UTC crons for 16:32 ET. Every one of them started 6-7 hours late (22:00-22:42 ET), past
the window, and the gate skipped them all; GitHub does not promise when a scheduled workflow
starts. Since 2026-11-29 an outside scheduler calls GitHub's API to start the workflow instead.
One-time setup, done by hand:

1. On GitHub, Settings, Developer settings, Fine-grained tokens, generate a token with access to
   this repository only and one permission, Actions: Read and write. Nothing else. Note when it
   expires.
2. On a free scheduler (for example cron-job.org), create a job that runs Monday-Friday at 16:32,
   time zone America/New_York, and sends:

```
POST https://api.github.com/repos/nikhilp0799/eqd-risk-engine/actions/workflows/cloud_snapshot.yml/dispatches
Accept: application/vnd.github+json
Authorization: Bearer <the token>
X-GitHub-Api-Version: 2022-11-28

{"ref": "main", "inputs": {"scheduled": "true"}}
```

   GitHub answers 204 with no body when the run is queued.
3. Check the next weekday: `gh run list --workflow cloud_snapshot.yml` should show a
   `workflow_dispatch` run that started around 16:32 ET and did not stop at the gate.

The token can only start, cancel and read this repository's workflows. If it leaks, revoke it on
the same GitHub page; renew it before it expires, or the snapshot stops silently.

## Checking on it

- `launchctl list | grep eqdrisk` — confirms the agent is loaded (exit status `0` in the listing
  means the last run succeeded, or it just hasn't run yet).
- `tail logs/daily_ingest_$(date +%Y-%m-%d).log` — the day's run log.
- `cat logs/launchd_stderr.log` — launchd-level failures (e.g. the script itself failing to start),
  separate from the pipeline's own per-step logging inside the daily log.

## Undoing it

```
launchctl unload ~/Library/LaunchAgents/com.eqdrisk.daily-ingest.plist
rm ~/Library/LaunchAgents/com.eqdrisk.daily-ingest.plist
sudo pmset repeat cancel   # only if you want to remove the auto-wake schedule too
```
